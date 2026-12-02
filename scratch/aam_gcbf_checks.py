# %% [markdown]
# Checks for the AAM GCBF+ build-out (sensors, then env plumbing, LQR nominal, trajectories, training as they land).
# Everything is in ft. Each check prints PASS/FAIL; the script raises at the end if any failed.
# Section 1: the truth sensor (sensors/), its LLA hand-off, and the hand-off into the ADS-B encoder.
# Section 2: AAMTerrain builds its graph from the sensor's perception; truth drives motion and safety.
# Section 3: the nominal LQR tracker (gains, holding a goal point, following a moving reference).
# Section 4: straight-line references, start / goal sampling (AGL, safe set, climb gradient), tracking them.
# Section 5: references start near cruise, normalized actions, scaled edges, AAMCity (the training env), make_env.

# %%
import jax
import jax.lax as lax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from gcbfplus.env.aam_dynamics import CoordinatedTurn3D, DoubleIntegrator3D, SingleIntegrator3D
from gcbfplus.env.lla_map import M_PER_FT, MapFrame
from sensors import Perception, TruthSensor, to_lla
from sensors.adsb_sensor import ADSBSensor

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


N = 8
FRAME = MapFrame(lat0=40.33, lon0=-74.5, lat_ref=40.665)  # the NYC map's frame (SW corner, center latitude)
EXTENT = np.array([223000.0, 244000.0])  # ft, the NYC map's size: positions as large as training ever sees
DYNS = (DoubleIntegrator3D(), SingleIntegrator3D(), CoordinatedTurn3D())


def random_states(dyn, key, n=N):
    """(n, state_dim) float32 states anywhere on the NYC map, 0-2000 ft MSL, with in-envelope velocities."""
    kp, kv, kc = jr.split(key, 3)
    pos = jr.uniform(kp, (n, 3)) * jnp.array([*EXTENT, 2000.0])
    if isinstance(dyn, CoordinatedTurn3D):  # speed in [v_min, v_max], climb within gamma_max
        u = jr.uniform(kv, (n, 3))
        v = dyn.v_min + u[:, 0] * (dyn.v_max - dyn.v_min)
        psi, gam = (2 * u[:, 1] - 1) * jnp.pi, (2 * u[:, 2] - 1) * dyn.gamma_max
        vel = v[:, None] * CoordinatedTurn3D._dir(psi, gam)
    else:
        vel = (2 * jr.uniform(kv, (n, 3)) - 1) * jnp.array([130.0, 130.0, 16.0])
    return dyn.state_from_pos(pos, vel).astype(jnp.float32)



def light_rollout(env, key, T):
    """u_ref rollout keeping only the true positions (T+1, n, 3), the goals (n, 3) and the reference. Storing every
    step's full graph (thousands of map nodes each) costs GBs over a batch of episodes."""
    g0 = env.reset(key)

    def body(g, _):
        g1, *_ = env.step(g, env.u_ref(g))
        return g1, env.pos(g1.env_states.agent)

    _, P = lax.scan(body, g0, None, length=T)
    es0 = g0.env_states
    return jnp.concatenate([env.pos(es0.agent)[None], P]), env.pos(es0.goal), es0.ref


# %% 1. TruthSensor: exact own state, exact broadcast kinematics, everyone hears everyone else
sensor = TruthSensor()
for dyn in DYNS:
    name = type(dyn).__name__
    x = random_states(dyn, jr.PRNGKey(0))
    s0 = sensor.init(jr.PRNGKey(1), x, dyn)
    perc, s1 = jax.jit(lambda s, k, x_: sensor.measure(s, k, x_, dyn, 0.0))(s0, jr.PRNGKey(2), x)
    check(f"{name}: own == true state (bit-exact)", bool(jnp.array_equal(perc.own, x)))
    check(f"{name}: traffic == dyn.kin(true state)", bool(jnp.array_equal(perc.traffic, dyn.kin(x))),
          f"traffic {perc.traffic.shape}")
    check(f"{name}: heard = every other agent, not itself",
          perc.heard.dtype == jnp.bool_ and bool(jnp.array_equal(perc.heard, ~jnp.eye(N, dtype=bool))))
    check(f"{name}: stateless (sensor state None)", s0 is None and s1 is None)

    # vmap over a batch of environments (how the trainer runs it)
    B = 4
    xb = jax.vmap(lambda k: random_states(dyn, k))(jr.split(jr.PRNGKey(3), B))
    pb, _ = jax.jit(jax.vmap(lambda x_, k: sensor.measure(None, k, x_, dyn, 0.0)))(xb, jr.split(jr.PRNGKey(4), B))
    ok = (pb.own.shape == (B, N, dyn.state_dim) and pb.traffic.shape == (B, N, 6) and pb.heard.shape == (B, N, N)
          and bool(jnp.array_equal(pb.own, xb)) and bool(jnp.array_equal(pb.traffic, dyn.kin(xb))))
    check(f"{name}: jit + vmap over {B} envs", ok)

    # as a lax.scan carry (how the env will step it): the state rides along, the perception tracks the truth
    def body(carry, k):
        x_, s_, t_ = carry
        p_, s_ = sensor.measure(s_, k, x_, dyn, t_)
        x_next = dyn.step(x_, jnp.zeros((N, dyn.action_dim)), 0.1)
        return (x_next, s_, t_ + 0.1), (p_, x_)

    (_, s_end, t_end), (T_perc, T_x) = jax.jit(lambda c, ks: lax.scan(body, c, ks))(
        (x, s0, jnp.float32(0.0)), jr.split(jr.PRNGKey(5), 20))
    ok = (s_end is None and isinstance(T_perc, Perception) and bool(jnp.array_equal(T_perc.own, T_x))
          and bool(jnp.array_equal(T_perc.traffic, dyn.kin(T_x))))
    check(f"{name}: lax.scan carry over 20 steps", ok, f"t_end {float(t_end):.1f} s")

# %% 2. to_lla: exact LLA at the edges (float64), and why the sensor itself stays in the map frame
dyn = DoubleIntegrator3D()
x = random_states(dyn, jr.PRNGKey(10))
perc, _ = sensor.measure(None, None, x, dyn, 0.0)
own_r, trf_r = to_lla(FRAME, perc, dyn)
kin64 = np.asarray(dyn.kin(x), dtype=np.float64)
check("to_lla: ownship and traffic positions = frame.xyz_to_lla(true position)",
      np.array_equal(own_r.lla, FRAME.xyz_to_lla(kin64[:, :3])) and np.array_equal(trf_r.lla, own_r.lla))
rt = np.abs(FRAME.lla_to_xyz(trf_r.lla) - kin64[:, :3]).max()
check("to_lla: LLA -> map frame round trip < 1e-6 ft", rt < 1e-6, f"max {rt:.1e} ft")
ned = kin64[:, [4, 3, 5]] * np.array([1.0, 1.0, -1.0])
check("to_lla: velocity NED = (north, east, -up) of the true ENU velocity",
      np.array_equal(trf_r.vel_ned, ned) and np.array_equal(own_r.vel_ned, ned))
# ownship of CT goes through dyn.kin (its state is [p, v, psi, gamma], not [p, v])
ct = CoordinatedTurn3D()
x_ct = random_states(ct, jr.PRNGKey(11))
own_ct, _ = to_lla(FRAME, sensor.measure(None, None, x_ct, ct, 0.0)[0], ct)
check("to_lla: CT ownship velocity comes from kin (speed, heading, flight-path angle)",
      np.allclose(own_ct.vel_ned, FRAME.enu_to_ned(np.asarray(ct.kin(x_ct), np.float64)[:, 3:]), atol=1e-9))
# leading dims: a rollout's (T, n, ...)
T_own, T_trf = to_lla(FRAME, Perception(jnp.stack([x, x]), jnp.stack([dyn.kin(x)] * 2), None), dyn)
check("to_lla: works on (T, n, ...) rollouts", T_own.lla.shape == (2, N, 3) and T_trf.vel_ned.shape == (2, N, 3))
# what LLA in float32 would cost (the reason the sensor reports the map frame)
lla32 = trf_r.lla.astype(np.float32).astype(np.float64)
err32 = np.linalg.norm(FRAME.lla_to_xyz(lla32)[:, :2] - kin64[:, :2], axis=-1).max()
print(f"(info) the same positions as float32 lat/lon would be off by up to {err32:.2f} ft horizontally")

# %% 3. hand-off to the ADS-B encoder (m, m/s): a zero-noise report carries back the same position and velocity
adsb = ADSBSensor(icao=0xA1B2C3, horiz_pos_std=0.0, vert_pos_std=0.0, vel_std=0.0, seed=0)
k = 3
lat, lon, alt_ft = trf_r.lla[k]
st = adsb.sample(0.0, (lat, lon, alt_ft * M_PER_FT), trf_r.vel_ned[k] * M_PER_FT)
back = np.array([st.Latitude, st.Longitude, st.Altitude / M_PER_FT])
vel_back = np.array([st.Vnorth, st.Veast, -st.ClimbRate]) / M_PER_FT
check("ADS-B hand-off: zero-noise report = same lat / lon / alt (ft)", np.allclose(back, trf_r.lla[k], rtol=0, atol=1e-9),
      f"{lat:.6f}, {lon:.6f}, {alt_ft:.1f} ft")
check("ADS-B hand-off: same velocity (ft/s NED)", np.allclose(vel_back, trf_r.vel_ned[k], rtol=0, atol=1e-9))
msgs = adsb(0.0, (lat, lon, alt_ft * M_PER_FT), trf_r.vel_ned[k] * M_PER_FT)
check("ADS-B hand-off: encoder emits pos / vel / ident messages", [m.kind for m in msgs] == ["pos", "vel", "ident"],
      ", ".join(m.hex for m in msgs))

# %% 4. AAMTerrain + TruthSensor: the graph built from the perception is the graph of the truth
from gcbfplus.algo import make_algo
from gcbfplus.env.aam_terrain import AAMTerrain
from gcbfplus.env.city_gen import generate_city
from sensors import Sensor

CITY = generate_city(3)
NA = 6


def real_edges(g):
    return np.asarray(g.receivers) != g.nodes.shape[0] - 1  # padding edges point at the padding node


def edge_kinds(g):
    recv, send, nt = np.asarray(g.receivers), np.asarray(g.senders), np.asarray(g.node_type)
    re = real_edges(g)
    return recv, send, re & (nt[send] == AAMTerrain.AGENT), re & (nt[send] == AAMTerrain.OBS), re


def cluster_state(env, key=jr.PRNGKey(20)):
    """NA agents on a 1500 ft ring over the city center at 1200-1700 ft MSL (all within comm range), goals 3000 ft
    east."""
    c = np.array([CITY.x_edges[[0, -1]].mean(), CITY.y_edges[[0, -1]].mean()])
    ang = np.linspace(0, 2 * np.pi, NA, endpoint=False)
    pos = np.c_[c[0] + 750 * np.cos(ang), c[1] + 750 * np.sin(ang), 1200 + 100 * np.arange(NA)]
    vel = np.c_[100 * np.cos(ang + 1.0), 100 * np.sin(ang + 1.0), np.zeros(NA)]
    agent = env.dyn.state_from_pos(jnp.asarray(pos, jnp.float32), jnp.asarray(vel, jnp.float32))
    goal = env.dyn.state_from_pos(jnp.asarray(pos + [3000.0, 0.0, 0.0], jnp.float32))
    return env.make_state(agent, goal, key=key)


env_t = AAMTerrain(num_agents=NA, dt=0.1, grid=CITY)
check("default sensor is TruthSensor", isinstance(env_t.sensor, TruthSensor))
st = cluster_state(env_t)
g = env_t.get_graph(st)
recv, send, aa, mp, re = edge_kinds(g)
check("truth: agent nodes = true states = perceived own states",
      np.array_equal(g.states[:NA], st.agent) and np.array_equal(st.perception.own, st.agent))
e2 = np.asarray(env_t.add_edge_feats(g, g.states).edges)
check("truth: add_edge_feats(graph, graph.states) reproduces the graph's edges", np.array_equal(e2[re], np.asarray(g.edges)[re]),
      f"{re.sum()} real edges")
A = np.zeros((NA, NA), bool)
A[recv[aa], send[aa]] = True
p_t = np.asarray(env_t.pos(st.agent))
D = np.linalg.norm(p_t[:, None] - p_t[None], axis=-1)
check("truth: agent-agent edges = every pair within comm_radius", np.array_equal(A, (D < 2000.0) & ~np.eye(NA, dtype=bool)),
      f"{aa.sum()} edges")
out = jax.jit(env_t.rollout_fn(env_t.u_ref, 20))(jr.PRNGKey(21))
check("t starts at 0 and advances by dt", np.allclose(out.Tp1_graph.env_states.t, np.arange(21) * 0.1, atol=1e-5))
check("the sensor's key changes every step", len({tuple(k) for k in np.asarray(out.Tp1_graph.env_states.key)}) == 21)


# %% 5. a biased, stateful test sensor: the graph follows the perception; motion, masks and cost follow the truth
class BiasSensor(Sensor):
    """Test sensor: nav error b_i on each agent's own position, an extra broadcast error c_i on what it sends,
    receiver 0 never hears sender 1, and a counter + the last key as sensor state."""

    def __init__(self, b, c):
        self.b, self.c = jnp.asarray(b, jnp.float32), jnp.asarray(c, jnp.float32)

    def init(self, key, x_true, dyn):
        return {"count": jnp.int32(0), "key": key}

    def measure(self, state, key, x_true, dyn, t):
        own = x_true.at[:, :3].add(self.b)
        heard = (~jnp.eye(x_true.shape[0], dtype=bool)).at[0, 1].set(False)
        return Perception(own, dyn.kin(own) + self.c, heard), {"count": state["count"] + 1, "key": key}


rng = np.random.default_rng(0)
B_NAV = np.c_[rng.uniform(-600, 600, (NA, 2)), rng.uniform(-50, 50, NA)]
C_TX = np.c_[rng.uniform(-40, 40, (NA, 3)), rng.uniform(-5, 5, (NA, 3))]
for Dyn in (DoubleIntegrator3D, CoordinatedTurn3D):
    name = Dyn.__name__
    env_b = AAMTerrain(num_agents=NA, dt=0.1, grid=CITY, dynamics=Dyn(), sensor=BiasSensor(B_NAV, C_TX))
    env_tr = AAMTerrain(num_agents=NA, dt=0.1, grid=CITY, dynamics=Dyn())
    sb, s_tr = cluster_state(env_b), cluster_state(env_tr)
    gb, g_tr = env_b.get_graph(sb), env_tr.get_graph(s_tr)
    own, kin_own = sb.perception.own, np.asarray(env_b.dyn.kin(sb.perception.own))
    check(f"{name}: env_states.agent is the truth; agent nodes are the perceived (biased) own states",
          np.array_equal(sb.agent, s_tr.agent) and np.array_equal(gb.states[:NA], own)
          and not np.array_equal(own, sb.agent))

    recv, send, aa, mp, re = edge_kinds(gb)
    traffic = kin_own + C_TX
    ES = np.asarray(env_b.edge_scale)  # edge features are kin differences / edge_scale (section 5)
    check(f"{name}: agent-agent edge = (receiver's own nav - sender's broadcast) / edge_scale",
          np.allclose(np.asarray(gb.edges)[aa], (kin_own[recv[aa]] - traffic[send[aa]]) / ES, atol=1e-5))
    A = np.zeros((NA, NA), bool)
    A[recv[aa], send[aa]] = True
    Dp = np.linalg.norm(kin_own[:, None, :3] - traffic[None, :, :3], axis=-1)
    heard = ~np.eye(NA, dtype=bool)
    heard[0, 1] = False
    check(f"{name}: agent-agent edges = heard and within comm_radius of the perceived positions",
          np.array_equal(A, (Dp < 2000.0) & heard) and not A[0, 1], f"{aa.sum()} edges, 0 <- 1 dropped")
    e2 = np.asarray(env_b.add_edge_feats(gb, gb.states).edges)
    check(f"{name}: add_edge_feats keeps the broadcast offset (reproduces the graph's edges)",
          np.allclose(e2[re], np.asarray(gb.edges)[re], atol=1e-3))
    # moving agent 2's node by d moves every edge it receives by +d and every edge it sends by -d (QP Jacobian)
    d = jnp.array([10.0, -20.0, 5.0])
    e3 = np.asarray(env_b.add_edge_feats(gb, gb.states.at[2, :3].add(d)).edges) - np.asarray(gb.edges)
    is_goal = np.asarray(gb.node_type)[send] == AAMTerrain.GOAL  # goal edges are clipped, skip
    into, out_ = re & (recv == 2) & ~is_goal, re & (send == 2)
    rest = re & ~into & ~out_ & ~(is_goal & (recv == 2))
    d_e = np.asarray(d) / ES[:3]
    check(f"{name}: node perturbation moves its edges by +-d (scaled) and nothing else",
          np.allclose(e3[into, :3], d_e, atol=1e-5) and np.allclose(e3[out_, :3], -d_e, atol=1e-5)
          and np.allclose(e3[rest], 0.0, atol=1e-5), f"{into.sum()} in, {out_.sum()} out")
    # the onboard map box is centered on the perceived position
    st_np = np.asarray(gb.states)
    off_own = np.abs(st_np[send[mp], :2] - kin_own[recv[mp], :2]).max()
    off_true = np.abs(st_np[send[mp], :2] - np.asarray(env_b.pos(sb.agent))[recv[mp], :2]).max()
    check(f"{name}: map box centered on the perceived position", off_own <= env_b.query.half + 0.1 < off_true,
          f"max {off_own:.0f} ft from the perceived pos, {off_true:.0f} ft from the true pos (half side {env_b.query.half:.0f})")
    # safety and progress are judged on the truth
    same = [np.array_equal(getattr(env_b, m)(gb), getattr(env_tr, m)(g_tr))
            for m in ("safe_mask", "unsafe_mask", "collision_mask", "finish_mask")]
    check(f"{name}: safe / unsafe / collision / finish masks and cost = the truth sensor's",
          all(same) and float(env_b.get_cost(gb)) == float(env_tr.get_cost(g_tr)))
    # step moves the truth with the commanded (normalized) action, then measures again
    u = 0.3 * jnp.ones((NA, env_b.action_dim))
    g1, *_ = env_b.step(gb, u)
    x1 = env_b.dyn.step(sb.agent, u * env_b.u_scale, 0.1)
    check(f"{name}: step moves the true state by the action x u_scale; the new perception = new truth + bias",
          np.array_equal(g1.env_states.agent, x1)
          and np.allclose(g1.env_states.perception.own[:, :3], x1[:, :3] + B_NAV, atol=1e-3)
          and int(g1.env_states.sensor["count"]) == 2 and abs(float(g1.env_states.t) - 0.1) < 1e-6)
    # jitted rollout: sensor state and key thread through every step
    ro = jax.jit(env_b.rollout_fn(env_b.u_ref, 20))(jr.PRNGKey(22))
    cnt = np.asarray(ro.Tp1_graph.env_states.sensor["count"])
    keys = {tuple(k) for k in np.asarray(ro.Tp1_graph.env_states.sensor["key"])}
    check(f"{name}: jitted rollout threads the sensor state (count 1..21) and a fresh key each step",
          np.array_equal(cnt, np.arange(1, 22)) and len(keys) == 21)

# GCBF+'s QP differentiates h through add_edge_feats: it must run on a biased graph
env_b = AAMTerrain(num_agents=NA, dt=0.1, grid=CITY, sensor=BiasSensor(B_NAV, C_TX))
gb = env_b.get_graph(cluster_state(env_b))
algo = make_algo(algo="gcbf+", env=env_b, node_dim=env_b.node_dim, edge_dim=env_b.edge_dim,
                 state_dim=env_b.state_dim, action_dim=env_b.action_dim, n_agents=NA, gnn_layers=1, batch_size=64,
                 buffer_size=512, horizon=8, lr_actor=1e-5, lr_cbf=1e-5, alpha=1.0, eps=0.02, inner_epoch=1,
                 loss_action_coef=1e-4, loss_unsafe_coef=1.0, loss_safe_coef=1.0, loss_h_dot_coef=0.2,
                 max_grad_norm=2.0, seed=0)
u_qp, relax = jax.jit(lambda g_: algo.get_qp_action(g_))(gb)
check("GCBF+ QP action on a biased-sensor graph is finite", bool(np.isfinite(u_qp).all() and np.isfinite(relax).all()),
      f"u_qp {u_qp.shape}")

# %% 6. nominal LQR: gains vs an independent Riccati iteration
from gcbfplus.env.city_gen import CityParams


def riccati_iter(A, B, Q, R, n=20000):
    """Gain from iterating the discrete Riccati recursion to convergence (independent of scipy's solver)."""
    P = Q.copy()
    for _ in range(n):
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        P = Q + A.T @ P @ (A - B @ K)
    return K


DT = 0.1
FLAT = generate_city(0, CityParams(hills=False, water=False, highways=False, parks=False, buildings=False))
env_di = AAMTerrain(num_agents=1, dt=DT, grid=FLAT)
w_h, w_v = env_di.params["lqr_h"], env_di.params["lqr_v"]
A2, B2 = np.array([[1.0, DT], [0.0, 1.0]]), np.array([[0.0], [DT]])
for ax, w in ((0, w_h), (2, w_v)):
    K = riccati_iter(A2, B2, np.diag([1 / w[0] ** 2, 1 / w[1] ** 2]), np.array([[1 / w[2] ** 2]]))
    got = np.array([env_di.gains.k_p[ax], env_di.gains.k_d[ax]])
    eig = np.abs(np.linalg.eigvals(A2 - B2 @ got[None])).max()
    check(f"DI/CT {'horizontal' if ax == 0 else 'vertical'} gains = Riccati iteration; closed loop stable",
          np.allclose(got, K[0], rtol=1e-4) and eig < 1,
          f"k_p {got[0]:.4f} 1/s^2, k_d {got[1]:.3f} 1/s (wn {np.sqrt(got[0]):.2f} rad/s, zeta {got[1] / 2 / np.sqrt(got[0]):.2f})")
env_si = AAMTerrain(num_agents=1, dt=DT, grid=FLAT, dynamics=SingleIntegrator3D())
K1 = riccati_iter(np.eye(1), np.full((1, 1), DT), np.array([[1 / w_h[0] ** 2]]), np.array([[1 / w_h[1] ** 2]]))
check("SI gain = Riccati iteration (first order)", np.isclose(env_si.gains.k_p[0], K1[0, 0], rtol=1e-4)
      and float(jnp.abs(env_si.gains.k_d).max()) == 0.0, f"k_p {float(env_si.gains.k_p[0]):.3f} 1/s")


# %% 7. nominal LQR in the env (u_ref holds the goal point), on a flat empty map
def fly(env, p0, v0, goal, T):
    """Fly one agent with u_ref for T steps; returns true positions (T+1, 3) and velocities (T+1, 3) from finite
    differences (SI's kin has no velocity)."""
    st = env.make_state(env.dyn.state_from_pos(jnp.asarray([p0], jnp.float32), jnp.asarray([v0], jnp.float32)),
                        env.dyn.state_from_pos(jnp.asarray([goal], jnp.float32)))

    def body(g_, _):
        g1, *_ = env.step(g_, env.u_ref(g_))
        return g1, g1.env_states.agent

    _, T_x = jax.jit(lambda g_: lax.scan(body, g_, None, length=T))(env.get_graph(st))
    P = np.asarray(env.pos(jnp.concatenate([st.agent[None], T_x], 0)))[:, 0]
    return P, np.gradient(P, DT, axis=0)


c0 = np.array([FLAT.x_edges[[0, -1]].mean(), FLAT.y_edges[[0, -1]].mean(), 500.0])
start, goal = c0 - [3000.0, 2000.0, 0.0], c0 + [1000.0, 1000.0, 300.0]  # 5000 ft away, 300 ft up
for env_ in (env_di, env_si):
    name = type(env_.dyn).__name__
    P, V = fly(env_, start, [0.0, 0.0, 0.0], goal, 900)
    d_end = np.linalg.norm(P[-1] - goal)
    vh, vz = np.linalg.norm(V[:, :2], axis=-1), np.abs(V[:, 2])
    u_dir = (goal - start)[:2] / np.linalg.norm((goal - start)[:2])
    xtrack = np.abs((P[:, :2] - start[:2]) @ np.array([-u_dir[1], u_dir[0]])).max()
    check(f"{name}: holds the goal (within {d_end:.1f} ft after 90 s, at rest)", d_end < 5.0 and vh[-1] < 1.0)
    check(f"{name}: speed <= cruise, climb <= its limit, straight horizontal path",
          vh.max() <= env_.dyn.v_cruise + 1.0 and vz.max() <= env_.dyn.v_z_max + 0.5 and xtrack < 1.0,
          f"max {vh.max():.0f} ft/s horizontal, {vz.max():.1f} ft/s vertical, {xtrack:.2f} ft off the line")
g_rest = env_di.get_graph(env_di.make_state(env_di.dyn.state_from_pos(jnp.asarray([goal], jnp.float32)),
                                            env_di.dyn.state_from_pos(jnp.asarray([goal], jnp.float32))))
check("DI3D: u_ref = 0 at rest on the goal", float(jnp.abs(env_di.u_ref(g_rest)).max()) < 1e-4)

env_ct = AAMTerrain(num_agents=1, dt=DT, grid=FLAT, dynamics=CoordinatedTurn3D())
ct = env_ct.dyn
P, V = fly(env_ct, c0, [ct.v_cruise, 0.0, 0.0], c0 + [6000.0, 0.0, 200.0], 900)
d = np.linalg.norm(P - (c0 + [6000.0, 0.0, 200.0]), axis=-1)
spd = np.linalg.norm(V, axis=-1)
check("CT3D: goal ahead -> flies through it", d.min() < 100.0 and spd.min() >= ct.v_min - 0.1 and spd.max() <= ct.v_max + 0.1,
      f"closest {d.min():.0f} ft at {np.argmin(d) * DT:.0f} s, speed {spd.min():.0f}-{spd.max():.0f} ft/s")
P, V = fly(env_ct, c0, [ct.v_cruise, 0.0, 0.0], c0 - [5000.0, 0.0, 0.0], 1200)
d = np.linalg.norm(P - (c0 - [5000.0, 0.0, 0.0]), axis=-1)
hdg = np.unwrap(np.arctan2(V[:, 1], V[:, 0]))
check("CT3D: goal straight behind -> turns around and reaches it", np.abs(hdg - hdg[0]).max() > np.deg2rad(170)
      and d.min() < 330.0, f"turned {np.degrees(np.abs(hdg - hdg[0]).max()):.0f} deg, closest {d.min():.0f} ft at "
                           f"{np.argmin(d) * DT:.0f} s")


# %% 8. track() follows a moving reference (what the trajectories in section 4 will feed it)
def follow(dyn, gains, x0, p0_ref, v_ref, T=900):
    """Reference p_ref(t) = p0_ref + v_ref t (constant velocity, no acceleration); returns tracking errors (T+1, 3)."""
    v_ref = jnp.asarray(v_ref, jnp.float32)[None]

    def body(x, k):
        t = k * DT
        p_ref = jnp.asarray(p0_ref, jnp.float32)[None] + v_ref * t
        u = dyn.track(x, p_ref, v_ref, jnp.zeros_like(v_ref), gains)
        return dyn.step(x, u, DT), dyn.kin(x)[0, :3] - p_ref[0]

    _, err = jax.jit(lambda x: lax.scan(body, x, jnp.arange(T + 1)))(x0)
    return np.asarray(err)


v_line = [100.0, 0.0, 0.0]
for env_ in (env_di, env_si):
    dyn_ = env_.dyn
    x0 = dyn_.state_from_pos(jnp.asarray([[0.0, 300.0, 600.0]]), jnp.zeros((1, 3)))  # 300 ft off track, at rest
    err = follow(dyn_, env_.gains, x0, [0.0, 0.0, 500.0], v_line)
    check(f"{type(dyn_).__name__}: converges onto a moving reference", np.abs(err[-100:]).max() < 2.0,
          f"start error {np.linalg.norm(err[0]):.0f} ft, last 10 s max {np.abs(err[-100:]).max():.2f} ft")
x0 = ct.state_from_pos(jnp.asarray([[0.0, 500.0, 600.0]]), jnp.asarray([[ct.v_cruise, 0.0, 0.0]]))
err = follow(ct, env_ct.gains, x0, [0.0, 0.0, 500.0], v_line)
check("CT3D: converges onto a moving reference (500 ft off track, 100 ft high)",
      np.abs(err[-100:]).max() < 5.0, f"last 10 s max {np.abs(err[-100:]).max():.2f} ft")

# %% 9. references: trapezoid, triangle (short leg), hold, constant speed (winged)
from gcbfplus.env.aam_terrain import eval_reference, line_reference

p0 = jnp.array([[0.0, 0.0, 500.0], [0.0, 0.0, 500.0], [100.0, 100.0, 600.0]])
p1 = jnp.array([[8000.0, 6000.0, 900.0], [300.0, 0.0, 500.0], [100.0, 100.0, 600.0]])  # long, short, zero length
ref = line_reference(p0, p1, 115.0, 16.0, 5.0, 3.25)
ts = jnp.arange(0.0, 200.0, DT)
P, V, A = (np.asarray(a) for a in jax.vmap(lambda t: eval_reference(ref, t, stop=True))(ts))  # (T, 3 legs, 3)
vh, vz = np.linalg.norm(V[..., :2], axis=-1), np.abs(V[..., 2])
ah, az = np.linalg.norm(A[..., :2], axis=-1), np.abs(A[..., 2])
check("reference: starts at p0 at rest, ends at p1 at rest",
      np.allclose(P[0], p0) and np.abs(V[0]).max() == 0 and np.allclose(P[-1], p1, atol=1e-2) and np.abs(V[-1]).max() == 0)
check("reference: horizontal speed <= 115 ft/s, climb <= 16 ft/s, accel <= 5 / 3.25 ft/s^2",
      vh.max() <= 115 + 1e-3 and vz.max() <= 16 + 1e-3 and ah.max() <= 5 + 1e-3 and az.max() <= 3.25 + 1e-3,
      f"long leg peaks at {vh[:, 0].max():.1f} ft/s, arrives at {ts[np.argmax(np.linalg.norm(P[:, 0] - p1[0], axis=-1) < 1e-2)]:.1f} s")
check("reference: short leg is a triangle (peak sqrt(a L) = 38.7 ft/s); zero length holds p0",
      abs(vh[:, 1].max() - np.sqrt(5.0 * 300.0)) < 0.5 and np.allclose(P[:, 2], p0[2]) and np.abs(V[:, 2]).max() == 0)
fd = np.abs(np.gradient(P, DT, axis=0) - V).max()
check("reference: velocity is the derivative of position", fd < 0.3, f"max |dP/dt - V| {fd:.3f} ft/s")
Pc, Vc, _ = (np.asarray(a) for a in jax.vmap(lambda t: eval_reference(ref, t, stop=False))(ts))
t_pass = float(ref.L[0] / ref.v_c[0])
k_pass = int(round(t_pass / DT))
check("reference (cannot hover): constant speed, passes p1 at L / v_c, then carries on level",
      np.allclose(np.linalg.norm(Vc[:, 0], axis=-1), ref.v_c[0], rtol=1e-5)
      and np.linalg.norm(Pc[k_pass, 0] - p1[0]) < ref.v_c[0] * DT
      and np.linalg.norm(Pc[-1, 0] - p0[0]) > ref.L[0] and np.allclose(Pc[k_pass + 1:, 0, 2], p1[0, 2])
      and np.abs(Vc[k_pass + 1:, 0, 2]).max() == 0, f"passes at {t_pass:.1f} s")


# %% 10. random resets on a city: starts / goals above the surface, in the safe set, reachable
def reset_batch(env, n_keys=32, seed=30):
    G0 = jax.jit(jax.vmap(env.reset))(jr.split(jr.PRNGKey(seed), n_keys))
    return G0, np.asarray(env.pos(G0.env_states.agent)), np.asarray(env.pos(G0.env_states.goal))


env_r = AAMTerrain(num_agents=8, dt=DT, grid=CITY, max_travel=1500.0)
G0, S, Gl = reset_batch(env_r)
lo_agl, hi_agl = env_r.params["alt_agl"]
agl = np.concatenate([S[..., 2] - CITY.height_at_np(S[..., :2]), Gl[..., 2] - CITY.height_at_np(Gl[..., :2])])
check(f"reset: starts and goals {lo_agl:.0f}-{hi_agl:.0f} ft above the surface (roofs included)",
      agl.min() >= lo_agl - 1e-2 and agl.max() <= hi_agl + 1e-2, f"{agl.size} points, {agl.min():.0f}-{agl.max():.0f} ft AGL")
m2 = np.asarray(jax.jit(jax.vmap(lambda P_: env_r.map_margin(P_, 2.0)))(jnp.asarray(np.concatenate([S, Gl]))))
check("reset: every start and goal in the safe set (map buffers x2); safe_mask all True at t = 0",
      m2.min() > 0 and bool(np.asarray(jax.vmap(env_r.safe_mask)(G0)).all()), f"min margin {m2.min():.0f} ft")
d_h = np.linalg.norm(Gl[..., :2] - S[..., :2], axis=-1)
dz = np.abs(Gl[..., 2] - S[..., 2])
grad = env_r.dyn.max_climb_gradient
check("reset: goal min_travel (500) to max_travel (1500) ft from its start, within the climb gradient",
      d_h.min() >= 500 - 0.1 and d_h.max() <= 1500 + 1e-2 and (dz <= grad * d_h + 1e-2).all(),
      f"{d_h.min():.0f}-{d_h.max():.0f} ft away, |dz| <= {grad:.3f} x d_h (max ratio {(dz / d_h).max():.3f})")
_, S_n, Gl_n = reset_batch(AAMTerrain(num_agents=8, dt=DT, grid=CITY))  # no max_travel: goals anywhere in the map
d_n = np.linalg.norm(Gl_n[..., :2] - S_n[..., :2], axis=-1)
try:
    AAMTerrain(num_agents=8, dt=DT, grid=CITY, max_travel=400.0)
    rejected = False
except AssertionError:
    rejected = True
check("reset without max_travel: goals still >= min_travel away; max_travel <= min_travel is rejected",
      d_n.min() >= 500 - 0.1 and rejected, f"{d_n.min():.0f}-{d_n.max():.0f} ft away")
inside = all(((X[..., 0] >= CITY.x_edges[0]) & (X[..., 0] <= CITY.x_edges[-1]) & (X[..., 1] >= CITY.y_edges[0])
              & (X[..., 1] <= CITY.y_edges[-1])).all() for X in (S, Gl))
sep = min((np.linalg.norm(X[:, :, None] - X[:, None], axis=-1) + 1e9 * np.eye(8)).min() for X in (S, Gl))
check("reset: inside the map, starts (and goals) > 4 agent radii apart", inside and sep > 200, f"closest {sep:.0f} ft")
R0 = G0.env_states.ref
check("reset: reference runs start -> goal",
      np.allclose(R0.p0, S) and np.allclose(np.asarray(R0.p0) + np.asarray(R0.L)[..., None] * np.asarray(R0.u), Gl, atol=1e-2))
env_rc = AAMTerrain(num_agents=8, dt=DT, grid=CITY, max_travel=1500.0, dynamics=CoordinatedTurn3D())
Gc, Sc, Glc = reset_batch(env_rc)
xc = np.asarray(Gc.env_states.agent)
hdg_err = np.abs(np.angle(np.exp(1j * (xc[..., 4] - np.arctan2(Glc[..., 1] - Sc[..., 1], Glc[..., 0] - Sc[..., 0])))))
check("reset (winged): spawns at cruise, heading for its goal", hdg_err.max() < 1e-4
      and np.allclose(xc[..., 3], env_rc.dyn.v_cruise), f"max heading error {np.degrees(hdg_err.max()):.1e} deg")


# %% 11. u_ref follows the references (flat empty map, so nothing gets in the way)
for Dyn in (DoubleIntegrator3D, SingleIntegrator3D, CoordinatedTurn3D):
    name = Dyn.__name__
    env_f = AAMTerrain(num_agents=4, dt=DT, grid=FLAT, max_travel=3000.0, dynamics=Dyn())
    T = 700
    P_, goal_, ref_ = jax.jit(jax.vmap(lambda k: light_rollout(env_f, k, T)))(jr.split(jr.PRNGKey(40), 8))
    pos_ = np.asarray(P_)  # (8, T+1, 4, 3)
    t_ = jnp.arange(T + 1) * DT
    p_ref = np.asarray(jax.vmap(lambda r: jax.vmap(lambda tt: env_f.reference_at(r, tt)[0])(t_))(ref_))
    err = np.linalg.norm(pos_ - p_ref, axis=-1)
    d_goal = np.linalg.norm(pos_ - np.asarray(goal_)[:, None], axis=-1)
    if env_f.dyn.can_hover:
        ok = err.max() < 5.0 and (d_goal[:, -1] < env_f.params["goal_radius"]).all()
        detail = f"max tracking error {err.max():.2f} ft; final distance to goal <= {d_goal[:, -1].max():.1f} ft"
    else:  # up to the goal; past it the reference levels off (a kink of up to gamma_max), which takes a transient
        t_pass = np.asarray(ref_.L / ref_.v_c)  # (8, 4): the reference passes the goal
        before = np.asarray(t_)[None, :, None] <= t_pass[:, None, :]  # (8, T+1, 4)
        e_in, e_out = err[before].max(), err[~before].max()
        ok = e_in < 10.0 and e_out < 30.0 and (d_goal.min(axis=1) < env_f.params["goal_radius"]).all()
        detail = (f"max tracking error {e_in:.2f} ft to the goal, {e_out:.1f} ft after (level-off); "
                  f"closest pass of each goal <= {d_goal.min(axis=1).max():.1f} ft")
    check(f"{name}: u_ref follows its reference to the goal (8 resets x 4 agents, {T * DT:.0f} s)", ok, detail)

# reset_from_lla: the straight line by default, the goal point with hold=True
st_lla = FLAT.frame.xyz_to_lla(np.array([c0]))
gl_lla = FLAT.frame.xyz_to_lla(np.array([c0 + [2000.0, 0.0, 100.0]]))
g_line, g_hold = env_di.reset_from_lla(st_lla, gl_lla), env_di.reset_from_lla(st_lla, gl_lla, hold=True)
check("reset_from_lla: line reference by default, hold reference with hold=True",
      abs(float(g_line.env_states.ref.L[0]) - np.hypot(2000.0, 100.0)) < 1e-2 and float(g_hold.env_states.ref.L[0]) == 0.0)

# %% 12. references that start near cruise (section 5)
def eval_reference_rest(ref, t):
    """Section 4's rest-to-rest profile (before v0 existed), kept here to check v0 = 0 reproduces it exactly."""
    tau = jnp.maximum(t - ref.t0, 0.0)
    a = ref.a_c
    v_pk = jnp.minimum(ref.v_c, jnp.sqrt(a * ref.L))
    t_a = v_pk / a
    d_a = 0.5 * v_pk * t_a
    t_c = jnp.maximum(ref.L - 2 * d_a, 0.0) / jnp.maximum(v_pk, 1e-6)
    T = 2 * t_a + t_c
    tau = jnp.minimum(tau, T)
    t_r = T - tau
    acc, cru, dec = tau < t_a, tau < t_a + t_c, tau < T
    s_ = jnp.where(acc, 0.5 * a * tau ** 2, jnp.where(cru, d_a + v_pk * (tau - t_a),
                                                      jnp.where(dec, ref.L - 0.5 * a * t_r ** 2, ref.L)))
    sd = jnp.where(acc, a * tau, jnp.where(cru, v_pk, jnp.where(dec, a * t_r, 0.0)))
    sdd = jnp.where(acc, a, jnp.where(cru, 0.0, jnp.where(dec, -a, 0.0)))
    return ref.p0 + s_[:, None] * ref.u, sd[:, None] * ref.u, sdd[:, None] * ref.u


rest = line_reference(p0, p1, 115.0, 16.0, 5.0, 3.25)  # legs from section 9: long, short, zero length (v0 = 0)
same = all(np.array_equal(a_, b_) for t_ in ts[::7] for a_, b_ in zip(eval_reference(rest, t_, stop=True),
                                                                        eval_reference_rest(rest, t_)))
check("reference with v0 = 0 reproduces the rest-to-rest profile exactly", same)

q0 = jnp.zeros((3, 3)).at[:, 2].set(500.0)
q1 = q0.at[:, 0].set(jnp.array([500.0, 1000.0, 1500.0]))  # level legs of 500, 1000, 1500 ft
cr = line_reference(q0, q1, 115.0, 16.0, 5.0, 3.25, v0_frac=1.0)
Pq, Vq, Aq = (np.asarray(x) for x in jax.vmap(lambda t_: eval_reference(cr, t_, stop=True))(ts))
spd = np.linalg.norm(Vq, axis=-1)
v0_exp = np.minimum(115.0, np.sqrt(2 * 5.0 * np.array([500.0, 1000.0, 1500.0])))
t_arr = np.array([ts[np.argmax((np.linalg.norm(Pq[:, i] - q1[i], axis=-1) < 1e-2) & (spd[:, i] == 0))] for i in range(3)])
t_exp = np.array([v0_exp[0] / 5, v0_exp[1] / 5, (1500 - 115 ** 2 / 10) / 115 + 115 / 5])
check("cruise start: v0 = min(cruise, sqrt(2 a L)); starts at p0, ends at rest at p1; speed <= cruise, accel <= 5",
      np.allclose(spd[0], v0_exp, rtol=1e-5) and np.allclose(Pq[0], q0) and np.allclose(Pq[-1], q1, atol=1e-2)
      and spd.max() <= 115 + 1e-3 and np.linalg.norm(Aq, axis=-1).max() <= 5 + 1e-3,
      f"start {v0_exp[0]:.1f} / {v0_exp[1]:.1f} / {v0_exp[2]:.1f} ft/s")
check("cruise start: trip times 14.1 / 20.0 / 24.5 s for 500 / 1000 / 1500 ft (rest to rest: 20.0 / 28.3 / 34.6 s)",
      np.allclose(t_arr, t_exp, atol=DT + 1e-3), f"arrive at {t_arr[0]:.1f} / {t_arr[1]:.1f} / {t_arr[2]:.1f} s")
fdq = np.abs(np.gradient(Pq, DT, axis=0) - Vq).max()
check("cruise start: speed never rises on legs shorter than the braking distance; velocity = d(position)/dt",
      (np.diff(spd[:, :2], axis=0) <= 1e-4).all() and fdq < 0.3, f"max |dP/dt - V| {fdq:.3f} ft/s")

# %% 13. AAMCity via make_env: map, sizes, spawning on the reference, normalized actions, scaled edges
from gcbfplus.env import make_env
from gcbfplus.env.aam_terrain import AAMCity

env_c = make_env("AAMCity", num_agents=8)
check("make_env('AAMCity'): dt 0.1 s, 256 steps, trips 500-1500 ft, 6000 ft city, 117 map points per agent",
      isinstance(env_c, AAMCity) and env_c.dt == 0.1 and env_c.max_episode_steps == 256
      and env_c.max_travel == 1500.0 and env_c.params["min_travel"] == 500.0 and env_c.n_rays == 117
      and abs(env_c.area_size - 6000) < 150, f"area {env_c.area_size:.0f} ft, grid {env_c.grid.shape}")
toy = make_env("DoubleIntegrator", num_agents=8, area_size=4.0)
try:
    make_env("DoubleIntegrator", num_agents=8)
    needs_area = False
except AssertionError:
    needs_area = True
check("make_env: the original envs keep dt 0.03 and still need an area size", toy.dt == 0.03 and needs_area)

G0c = jax.jit(jax.vmap(env_c.reset))(jr.split(jr.PRNGKey(50), 64))
es0 = G0c.env_states
p_r, v_r, _ = jax.vmap(env_c.reference_at)(es0.ref, es0.t)
kin0 = np.asarray(env_c.dyn.kin(es0.agent))
check("reset: each agent spawns on its reference (same position and velocity), near cruise",
      np.allclose(kin0[..., :3], p_r, atol=1e-3) and np.allclose(kin0[..., 3:], v_r, atol=1e-3),
      f"start speeds {np.linalg.norm(kin0[..., 3:], axis=-1).min():.0f}-{np.linalg.norm(kin0[..., 3:], axis=-1).max():.0f} ft/s")

lo_, hi_ = env_c.action_lim()
check("action_lim is [-1, 1]; u_scale = the dynamics' input limits",
      np.array_equal(lo_, -np.ones(3)) and np.array_equal(hi_, np.ones(3))
      and np.array_equal(env_c.u_scale, env_c.dyn.action_lim()[1]), f"u_scale {np.asarray(env_c.u_scale)}")
g_c = jax.tree_util.tree_map(lambda x: x[0], G0c)
u_n = 2 * jr.uniform(jr.PRNGKey(51), (8, 3)) - 1
g1c, *_ = env_c.step(g_c, u_n)
check("step: normalized action u moves the truth like dyn.step with u x u_scale",
      np.array_equal(g1c.env_states.agent, env_c.dyn.step(g_c.env_states.agent, u_n * env_c.u_scale, env_c.dt)))
for Dyn in (DoubleIntegrator3D, SingleIntegrator3D, CoordinatedTurn3D):
    env_d = AAMCity(num_agents=4, dynamics=Dyn(), grid=env_c.grid)
    x_ = env_d.dyn.state_from_pos(jnp.array([[0.0, 0.0, 500.0]] * 4), jnp.array([[90.0, 40.0, 5.0]] * 4))
    u_ = 2 * jr.uniform(jr.PRNGKey(52), (4, env_d.action_dim)) - 1
    f_, g_ = env_d.control_affine_dyn(x_)
    h_ = 1e-2
    fd_ = (env_d.dyn.step(x_, u_ * env_d.u_scale, h_) - x_) / h_
    pred = f_ + jnp.einsum("nij,nj->ni", g_, u_)
    check(f"{Dyn.__name__}: control_affine_dyn (g x u_scale) matches a finite difference of the scaled step",
          np.allclose(fd_, pred, rtol=1e-2, atol=5e-2), f"max |diff| {np.abs(fd_ - pred).max():.2e}")

ur = jax.jit(jax.vmap(env_c.u_ref))(G0c)
recv, send, aa, mp, re = edge_kinds(g_c)
E = np.asarray(g_c.edges)[re]
e2c = np.asarray(env_c.add_edge_feats(g_c, g_c.states).edges)
check("u_ref is normalized (within [-1, 1]); edge features are O(1); add_edge_feats reproduces them",
      np.abs(ur).max() <= 1 + 1e-6 and np.abs(E).max() < 3.0 and np.allclose(e2c[re], E, atol=1e-5),
      f"max |u_ref| {np.abs(ur).max():.2f}, max |edge| {np.abs(E).max():.2f} (pos / 1000 ft, vel / 100 ft/s)")

# %% 14. AAMCity under nominal control: every trip fits in an episode, agents meet, some fly into buildings
N_C = 32
Pc_, Gl_c, _ = jax.jit(jax.vmap(lambda k: light_rollout(env_c, k, env_c.max_episode_steps)))(
    jr.split(jr.PRNGKey(53), N_C))
mc_ = np.asarray(jax.jit(jax.vmap(jax.vmap(lambda X: env_c.map_margin(X, 1.0))))(Pc_))
Pc_, Gl_c = np.asarray(Pc_), np.asarray(Gl_c)
fin_c = (np.linalg.norm(Pc_ - Gl_c[:, None], axis=-1) < env_c.params["goal_radius"]).any(axis=1)  # = finish_mask
dc_ = (np.linalg.norm(Pc_[:, :, :, None] - Pc_[:, :, None], axis=-1) + 1e9 * np.eye(8)).min(axis=(1, 3))
traffic_c, hit_c = (dc_ < 2000).mean(), (mc_ < 0).any(axis=1).mean()
S_c, G_c = Pc_[:, 0], Gl_c
dh_c = np.linalg.norm(G_c[..., :2] - S_c[..., :2], axis=-1)
check(f"AAMCity resets: every trip is 500-1500 ft with |dz| <= the climb gradient x distance (no sampler fallbacks)",
      dh_c.min() >= 500 - 0.1 and dh_c.max() <= 1500 + 0.1
      and (np.abs(G_c[..., 2] - S_c[..., 2]) <= env_c.dyn.max_climb_gradient * dh_c + 1e-2).all(),
      f"{dh_c.min():.0f}-{dh_c.max():.0f} ft, max |dz| / d_h {(np.abs(G_c[..., 2] - S_c[..., 2]) / dh_c).max():.3f}")
check(f"AAMCity, {N_C} resets x 8 agents, u_ref only: every agent reaches its goal within 25.6 s",
      fin_c.all(), f"reached {fin_c.mean():.1%}")
check("AAMCity: >= 85% of agents meet traffic within 2000 ft; some fly into buildings (unsafe data exists)",
      traffic_c >= 0.85 and hit_c > 0, f"traffic {traffic_c:.0%}, within 500 ft {(dc_ < 500).mean():.0%}, "
      f"map hits {hit_c:.1%}")
env_q = AAMCity(num_agents=8)
algo_c = make_algo(algo="gcbf+", env=env_q, node_dim=env_q.node_dim, edge_dim=env_q.edge_dim,
                   state_dim=env_q.state_dim, action_dim=env_q.action_dim, n_agents=8, gnn_layers=1, batch_size=64,
                   buffer_size=512, horizon=8, lr_actor=1e-5, lr_cbf=1e-5, alpha=1.0, eps=0.02, inner_epoch=1,
                   loss_action_coef=1e-4, loss_unsafe_coef=1.0, loss_safe_coef=1.0, loss_h_dot_coef=0.2,
                   max_grad_norm=2.0, seed=0)
u_qc, r_qc = jax.jit(lambda g_: algo_c.get_qp_action(g_))(g_c)
check("GCBF+ QP action on an AAMCity graph is finite and within [-1, 1]",
      bool(np.isfinite(u_qc).all() and np.isfinite(r_qc).all() and np.abs(u_qc).max() <= 1 + 1e-3),
      f"max |u_qp| {np.abs(u_qc).max():.2f}")

# %%
print("\nall checks passed" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
if FAILS:
    raise SystemExit(1)
