"""AAMTerrain: 3D multi-agent env over a real surface map (lat/lon grid), with pluggable dynamics.

Each agent ingests the map's grid points (cell centers at their surface height) inside a horizontal square centered
on it, from an onboard pre-loaded map (no LiDAR). Safety against the map is a cylinder around each grid point
(see lla_map.cylinder_margin). Graph layout follows LinearDrone:
nodes = [agents (n), goals (n), map grid points (n W)], node_type 0 / 1 / 2, edges from kin = [p, v] differences.
Units are feet and seconds in the map frame (x east, y north, z altitude MSL; speeds ft/s); see lla_map.MapFrame.

Truth vs perception: the env state keeps the TRUE agent states (they move, and they decide safety: masks, cost,
collisions). The graph is built from what a pluggable sensor (sensors/, default TruthSensor) says the agents perceive:
agent nodes are each agent's own nav solution, agent-agent edges are own - received broadcast, and the map box is
centered where the agent believes it is.

Nominal trajectories: a random reset draws each start and goal 100-1000 ft above the surface (roofs included), in the
safe set (map margin with buffers x2, as safe_mask), with the goal min_travel to max_travel away (horizontally) and
within the climb gradient of its start. Each agent gets a straight-line Reference start -> goal, starting near cruise
speed (ref_start_speed), and spawns on it; u_ref tracks it with the dynamics' LQR (`track`).

GCBF+ interface: actions are normalized to [-1, 1] per input (physical input = action x u_scale, the dynamics' input
limits), and edge features are scaled to O(1) (positions / edge_scale[0] ft, velocities / edge_scale[1] ft/s), as in
the original GCBF+ envs. AAMCity is the training env: a small generated city, short episodes.
"""
import pathlib
from typing import Any, NamedTuple, Optional, Tuple

import jax
import jax.lax as lax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from sensors import Perception, Sensor, TruthSensor

from ..utils.graph import EdgeBlock, GetGraph, GraphsTuple
from ..utils.typing import Action, Array, Cost, Done, Info, Reward, State
from .aam_dynamics import CoordinatedTurn3D, DoubleIntegrator3D, Dynamics, SingleIntegrator3D
from .base import MultiAgentEnv, RolloutResult
from .city_gen import CityParams, generate_city
from .lla_map import DEFAULT_MAP, LLAGrid, MapQuery, cylinder_margin

# Hudson River corridor, Verrazano Narrows to Alpine (lat_min, lat_max, lon_min, lon_max)
HUDSON_REGION = (40.59, 40.97, -74.10, -73.87)


class Reference(NamedTuple):
    """Straight-line nominal trajectory of each agent (map frame, ft): from p0 along the unit direction u for length L,
    starting at time t0 with speed v0. Hover-capable models speed up from v0 to the peak speed, cruise, then brake to a
    stop at the end point and hold it (a trapezoid; no cruise on short legs). Models that cannot hover fly it at
    constant speed v_c and carry on past the end, level, in the same horizontal direction. L = 0 means "hold the point
    p0"."""
    p0: Array  # (n, 3)
    u: Array  # (n, 3) unit direction (0 when L = 0)
    L: Array  # (n,) ft
    v_c: Array  # (n,) along-path cruise speed, ft/s
    a_c: Array  # (n,) along-path acceleration, ft/s^2
    t0: Array  # (n,) start time, s
    v0: Array  # (n,) along-path speed at t0, ft/s (<= v_c and <= sqrt(2 a_c L), so the end point can be reached at rest)


def line_reference(p0: Array, p1: Array, v_h: float, v_z: float, a_h: float, a_z: float, t0: float = 0.0,
                   v0_frac: float = 0.0) -> Reference:
    """Reference p0 -> p1 (n, 3) each. The along-path speed and acceleration are the largest whose horizontal part is
    <= v_h / a_h and whose vertical part is <= v_z / a_z. It starts at v0_frac x that speed (0 = at rest), or slower on
    a leg too short to brake to a stop from it."""
    d = p1 - p0
    L = jnp.linalg.norm(d, axis=-1)
    u = d / jnp.maximum(L, 1e-6)[:, None]
    u_h, u_z = jnp.linalg.norm(u[:, :2], axis=-1), jnp.abs(u[:, 2])

    def cap(h, z):
        return jnp.minimum(h / jnp.maximum(u_h, 1e-9), z / jnp.maximum(u_z, 1e-9))

    v_c, a_c = cap(v_h, v_z), cap(a_h, a_z)
    v0 = jnp.minimum(v0_frac * v_c, jnp.sqrt(2 * a_c * L))
    return Reference(p0, u, L, v_c, a_c, jnp.full(L.shape, t0, dtype=jnp.float32), v0)


def hold_reference(p: Array) -> Reference:
    """Reference that holds the points p (n, 3)."""
    n = p.shape[0]
    return Reference(p, jnp.zeros_like(p), jnp.zeros(n), jnp.ones(n), jnp.ones(n), jnp.zeros(n), jnp.zeros(n))


def eval_reference(ref: Reference, t: Array, stop: bool) -> Tuple[Array, Array, Array]:
    """Position, velocity and acceleration (n, 3) each of the reference at time t. stop (static): trapezoid from v0
    that ends at rest at p0 + L u (hover-capable); otherwise constant speed v_c along u, then level past the end."""
    tau = jnp.maximum(t - ref.t0, 0.0)
    if stop:
        a, v0 = ref.a_c, ref.v0
        v_pk = jnp.minimum(ref.v_c, jnp.sqrt(a * ref.L + 0.5 * v0 ** 2))  # peak speed (< v_c on short legs)
        t_a, t_d = (v_pk - v0) / a, v_pk / a  # accelerate v0 -> v_pk, cruise t_c, brake v_pk -> 0
        d_a, d_d = 0.5 * (v0 + v_pk) * t_a, 0.5 * v_pk * t_d
        t_c = jnp.maximum(ref.L - (d_a + d_d), 0.0) / jnp.maximum(v_pk, 1e-6)
        T = t_a + t_d + t_c
        tau = jnp.minimum(tau, T)
        t_r = T - tau
        acc, cru, dec = tau < t_a, tau < t_a + t_c, tau < T
        s = jnp.where(acc, v0 * tau + 0.5 * a * tau ** 2,
                      jnp.where(cru, d_a + v_pk * (tau - t_a), jnp.where(dec, ref.L - 0.5 * a * t_r ** 2, ref.L)))
        sd = jnp.where(acc, v0 + a * tau, jnp.where(cru, v_pk, jnp.where(dec, a * t_r, 0.0)))
        sdd = jnp.where(acc, a, jnp.where(cru, 0.0, jnp.where(dec, -a, 0.0)))
    else:  # constant speed; past the end, level at the end altitude (a descending leg must not carry on down)
        s = ref.v_c * tau
        u_h = ref.u.at[:, 2].set(0.0)
        u_lvl = u_h / jnp.maximum(jnp.linalg.norm(u_h, axis=-1, keepdims=True), 1e-9)
        past = (s > ref.L)[:, None]
        p = jnp.where(past, ref.p0 + ref.L[:, None] * ref.u + (s - ref.L)[:, None] * u_lvl, ref.p0 + s[:, None] * ref.u)
        v = ref.v_c[:, None] * jnp.where(past, u_lvl, ref.u)
        return p, v, jnp.zeros_like(p)
    return ref.p0 + s[:, None] * ref.u, sd[:, None] * ref.u, sdd[:, None] * ref.u


class AAMTerrain(MultiAgentEnv):
    AGENT = 0
    GOAL = 1
    OBS = 2

    class EnvState(NamedTuple):
        agent: State  # (n, state_dim) TRUE agent states
        goal: State  # (n, state_dim), at rest
        ref: Reference  # nominal trajectory of each agent (u_ref tracks it)
        t: Array  # () time since reset, s
        perception: Perception  # what the agents perceive of `agent` (own nav, broadcasts, who heard whom)
        sensor: Any  # sensor state (any pytree; None for TruthSensor)
        key: Array  # PRNG key for the sensor's next measurement

        @property
        def n_agent(self) -> int:
            return self.agent.shape[0]

    EnvGraphsTuple = GraphsTuple[State, EnvState]

    PARAMS = {  # all lengths in ft
        "agent_radius": 50.0,  # agent-agent collision sphere
        "comm_radius": 2000.0,  # agent-agent sensing radius (and goal-edge clip)
        "map_box_ft": 4000.0,  # side of the square around each agent whose grid points it ingests
        "map_sep_h": 50.0,  # horizontal buffer beyond a cell's half-diagonal (cylinder radius around a point)
        "map_sep_v": 50.0,  # vertical buffer above a cell's height
        "goal_radius": 100.0,
        "min_travel": 500.0,  # ft, shortest horizontal start -> goal distance on a random reset (max: max_travel)
        "alt_agl": (100.0, 1000.0),  # ft above the surface under the point (roofs included): start / goal altitudes
        "ref_accel": (5.0, 3.25),  # ft/s^2, reference acceleration (horizontal, vertical): ~half the DI3D limits
        "ref_start_speed": 1.0,  # reference speed at reset, x its cruise speed (capped so it can still stop at the goal)
        "edge_scale": (1000.0, 100.0),  # edge features are divided by these: positions (ft), velocities (ft/s)
        # nominal LQR, Bryson's rule weights (max position error ft, max velocity error ft/s, max input ft/s^2)
        "lqr_h": (200.0, 25.0, 10.0),  # horizontal axes (and CT along / cross track)
        "lqr_v": (130.0, 17.0, 6.5),  # vertical
        "region": HUDSON_REGION,  # spawn region; None = whole map
        "map_file": None,  # None = DEFAULT_MAP
        "n_obs": 0,  # unused (make_env compatibility)
    }

    def __init__(
            self,
            num_agents: int,
            area_size: float = None,
            max_step: int = 256,
            max_travel: float = None,
            dt: float = 0.1,
            params: dict = None,
            dynamics: Dynamics = None,
            grid: LLAGrid = None,
            sensor: Sensor = None,
    ):
        user_params = params or {}
        params = {**self.PARAMS, **user_params}
        if grid is not None and "region" not in user_params:
            params["region"] = None  # a passed-in map (e.g. a generated city): spawn anywhere in it
        super(AAMTerrain, self).__init__(num_agents, area_size, max_step, max_travel, dt, params)
        assert max_travel is None or max_travel > params["min_travel"], "max_travel must exceed min_travel"
        self.dyn = dynamics if dynamics is not None else DoubleIntegrator3D()
        self.sensor = sensor if sensor is not None else TruthSensor()
        self.gains = self.dyn.tracking_gains(dt, params["lqr_h"], params["lqr_v"])  # nominal LQR, per axis
        u_lo, u_hi = (np.asarray(x) for x in self.dyn.action_lim())
        assert np.allclose(u_lo, -u_hi), "normalized actions need symmetric input limits"
        self.u_scale = jnp.asarray(u_hi, dtype=jnp.float32)  # physical input = normalized action (in [-1, 1]) x u_scale
        e_p, e_v = params["edge_scale"]
        self.edge_scale = jnp.array([e_p] * 3 + [e_v] * 3, dtype=jnp.float32)
        box_side = params["map_box_ft"]
        if grid is None:
            grid = LLAGrid.load(params["map_file"] or DEFAULT_MAP, region=params["region"], margin_ft=box_side)
        self.grid = grid
        self.frame = grid.frame
        self.query = MapQuery(grid, box_side)
        self.n_rays = self.query.n_pts  # map nodes per agent (named n_rays for compatibility with the LiDAR envs)
        lo, hi = grid.region_xyz(params["region"])
        self._region_lo = jnp.asarray(lo, dtype=jnp.float32)  # xy
        self._region_hi = jnp.asarray(hi, dtype=jnp.float32)
        if area_size is None:
            self._area_size = float(np.max(hi - lo))

    @property
    def state_dim(self) -> int:
        return self.dyn.state_dim

    @property
    def node_dim(self) -> int:
        return 3  # indicator: agent: 001, goal: 010, map grid point: 100

    @property
    def edge_dim(self) -> int:
        return 6  # kin difference: p_rel (3), v_rel (3)

    @property
    def action_dim(self) -> int:
        return self.dyn.action_dim

    # ------------------------------------------------------------------ geometry helpers
    def pos(self, x: State) -> Array:
        return self.dyn.kin(x)[..., :3]

    def cylinder(self, k: float = 1.0) -> Tuple[float, float]:
        """(horizontal radius, vertical margin) of the cylinder around each grid point, buffers scaled by k."""
        return self.query.half_diag + k * self._params["map_sep_h"], k * self._params["map_sep_v"]

    def _map_margin1(self, p: Array, k: float = 1.0) -> Array:
        pts, valid = self.query.box_points(p)
        return cylinder_margin(p, pts, valid, *self.cylinder(k))[0]

    def map_margin(self, pos: Array, k: float = 1.0) -> Array:
        """(n,) separation from the map's grid-point cylinders (buffers scaled by k); < 0 = violated."""
        return jax.vmap(lambda p: self._map_margin1(p, k))(pos)

    def min_separation(self, pos: Array) -> Array:
        """(n,) distance to the nearest other agent."""
        dist = jnp.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
        return (dist + jnp.eye(pos.shape[0]) * 1e9).min(axis=1)

    def in_region(self, pos: Array) -> Array:
        return jnp.all((pos[:, :2] >= self._region_lo[:2]) & (pos[:, :2] <= self._region_hi[:2]), axis=-1)

    # ------------------------------------------------------------------ state and sensing
    def make_state(self, agent: State, goal: State, ref: Reference = None, t: float = 0.0, key: Array = None) -> EnvState:
        """Env state from true agent states and goals: initializes the sensor and takes its first measurement.
        ref = None holds the goal points."""
        key = jr.PRNGKey(0) if key is None else key
        ref = hold_reference(self.pos(goal)) if ref is None else ref
        k_init, k_meas, k_next = jr.split(key, 3)
        t = jnp.asarray(t, dtype=jnp.float32)
        s = self.sensor.init(k_init, agent, self.dyn)
        perception, s = self.sensor.measure(s, k_meas, agent, self.dyn, t)
        return self.EnvState(agent, goal, ref, t, perception, s, k_next)

    def line_reference(self, starts: Array, goals: Array, t0: float = 0.0, v0_frac: float = None) -> Reference:
        """Straight-line references starts -> goals (n, 3): horizontal speed <= cruise, climb <= the dynamics'
        limit, accelerations <= ref_accel; starting at v0_frac (default: param ref_start_speed) x cruise."""
        a_h, a_z = self._params["ref_accel"]
        v0_frac = self._params["ref_start_speed"] if v0_frac is None else v0_frac
        return line_reference(starts, goals, self.dyn.v_cruise, self.dyn.v_z_max, a_h, a_z, t0, v0_frac)

    def reference_at(self, ref: Reference, t: Array) -> Tuple[Array, Array, Array]:
        """(p, v, a) (n, 3) of the references at time t."""
        return eval_reference(ref, t, stop=self.dyn.can_hover)

    def _advance(self, state: EnvState, agent: State) -> EnvState:
        """Next env state: true agents moved to `agent`, one step later, freshly measured."""
        k_meas, k_next = jr.split(state.key)
        t = state.t + self.dt
        perception, s = self.sensor.measure(state.sensor, k_meas, agent, self.dyn, t)
        return state._replace(agent=agent, t=t, perception=perception, sensor=s, key=k_next)

    # ------------------------------------------------------------------ reset
    def _sample_trips(self, key, n: int, min_sep: float, k_map: float) -> Tuple[Array, Array]:
        """Rejection-sample n (start, goal) pairs (n, 3) each.
        Start: xy uniform in the region, altitude alt_agl above the surface under it (roofs included).
        Goal: min_travel to max_travel (if set) horizontally from its start, alt_agl above its own surface, and within
        dyn.max_climb_gradient x that distance of the start's altitude.
        Both clear of the map (margin with buffers scaled by k_map > 0), inside the region, and more than min_sep from
        the other starts / goals. A failed pair is redrawn whole, so a start with no reachable goal (e.g. high above a
        tower, with only low ground in range) is never kept."""
        lo, hi = self._region_lo, self._region_hi
        agl_lo, agl_hi = self._params["alt_agl"]
        min_travel = self._params["min_travel"]
        grad = self.dyn.max_climb_gradient
        max_iter = 4096

        def surface(xy):
            return self.query.height_at(jnp.concatenate([xy, jnp.zeros(1)]))

        def draw(k):
            k_s, k_sz, k_g, k_gz = jr.split(k, 4)
            xy_s = lo + jr.uniform(k_s, (2,)) * (hi - lo)
            z_s = surface(xy_s) + agl_lo + jr.uniform(k_sz) * (agl_hi - agl_lo)
            u = jr.uniform(k_g, (2,))
            if self.max_travel is None:
                xy_g = lo + u * (hi - lo)
            else:  # uniform (by area) in the ring min_travel..max_travel around the start
                r = jnp.sqrt(min_travel ** 2 + u[0] * (self.max_travel ** 2 - min_travel ** 2))
                th = 2 * jnp.pi * u[1]
                xy_g = xy_s + r * jnp.stack([jnp.cos(th), jnp.sin(th)])
            d_h = jnp.linalg.norm(xy_g - xy_s)
            surf_g = surface(xy_g)
            z_lo = jnp.maximum(surf_g + agl_lo, z_s - grad * d_h)  # reachable from the start within the gradient
            z_hi = jnp.minimum(surf_g + agl_hi, z_s + grad * d_h)
            z_g = z_lo + jr.uniform(k_gz) * (z_hi - z_lo)
            ok = (z_lo <= z_hi) & (d_h >= min_travel - 1e-2)  # (the ring meets min_travel; this covers max_travel None)
            return jnp.concatenate([xy_s, z_s[None]]), jnp.concatenate([xy_g, z_g[None]]), ok

        def bad_point(p, others):
            sep = jnp.linalg.norm(others - p, axis=-1).min()
            outside = jnp.any(p[:2] < lo) | jnp.any(p[:2] > hi)
            return (sep <= min_sep) | (self._map_margin1(p, k_map) <= 0) | outside

        def place(i, carry):
            key, starts, goals = carry
            key, k0 = jr.split(key)

            def cond(c):
                it, _, s, g, ok = c
                return (~ok | bad_point(s, starts) | bad_point(g, goals)) & (it < max_iter)

            def body(c):
                it, k = c[0], c[1]
                k, k1 = jr.split(k)
                return (it + 1, k) + draw(k1)

            _, key, s, g, _ = lax.while_loop(cond, body, (0, key) + draw(k0))
            return key, starts.at[i].set(s), goals.at[i].set(g)

        far = jnp.full((n, 3), 1e9, dtype=jnp.float32)
        _, starts, goals = lax.fori_loop(0, n, place, (key, far, far))
        return starts, goals

    def reset(self, key: Array) -> GraphsTuple:
        r = self._params["agent_radius"]
        starts, goals = self._sample_trips(key, self.num_agents, 4 * r, 2.0)  # x2 buffers: in the safe set
        ref = self.line_reference(starts, goals)
        if self.dyn.can_hover:  # spawn on the reference: at its start speed, along the line
            agent = self.dyn.state_from_pos(starts, self.reference_at(ref, jnp.zeros(()))[1])
        else:  # winged: at cruise, heading for the goal (its reference is flown at constant cruise)
            agent = self.dyn.initial_state(starts, goals)
        state = self.make_state(agent, self.dyn.state_from_pos(goals), ref=ref, key=jr.fold_in(key, 1))
        return self.get_graph(state)

    def reset_from_lla(self, starts_lla, goals_lla, start_vel_enu=None, key: Array = None,
                       hold: bool = False) -> GraphsTuple:
        """Fixed scenario: starts / goals as (n, 3) [lat deg, lon deg, alt ft MSL]; optional start velocity
        (east, north, up) in ft/s, else the dynamics' initial state toward the goal; key seeds the sensor (default
        PRNGKey(0)). The reference is the straight line start -> goal from rest (rest to rest for hover-capable models),
        or with hold=True the goal point itself."""
        starts = jnp.asarray(self.frame.lla_to_xyz(starts_lla), dtype=jnp.float32)
        goals = jnp.asarray(self.frame.lla_to_xyz(goals_lla), dtype=jnp.float32)
        if start_vel_enu is None:
            agent = self.dyn.initial_state(starts, goals)
        else:
            agent = self.dyn.state_from_pos(starts, jnp.asarray(start_vel_enu, dtype=jnp.float32))
        ref = hold_reference(goals) if hold else self.line_reference(starts, goals, v0_frac=0.0)
        state = self.make_state(agent, self.dyn.state_from_pos(goals), ref=ref, key=key)
        return self.get_graph(state)

    # ------------------------------------------------------------------ graph
    def _clip_pos_feats(self, feats: Array) -> Array:
        """Clip the position part of edge features to norm comm_radius (goal edges, as LinearDrone does)."""
        R = self._params["comm_radius"]
        norm = jnp.sqrt(1e-6 + jnp.sum(feats[..., :3] ** 2, axis=-1, keepdims=True))
        coef = jnp.where(norm > R, R / jnp.maximum(norm, R), 1.0)
        return feats.at[..., :3].set(feats[..., :3] * coef)

    def _scale_edges(self, feats: Array) -> Array:
        """kin difference [p ft, v ft/s] -> edge feature: divided by edge_scale (O(1) for the GNN)."""
        return feats / self.edge_scale

    def edge_blocks(self, state: EnvState, map_states: State, map_valid: Array) -> list[EdgeBlock]:
        n, W, R = self.num_agents, self.n_rays, self._params["comm_radius"]
        perc = state.perception
        a_kin = self.dyn.kin(perc.own)  # each agent's own nav solution
        g_kin = self.dyn.kin(state.goal)
        m_kin = self.dyn.kin(map_states).reshape(n, W, 6)
        id_agent = jnp.arange(n)

        # agent - agent: [i, j] = receiver i, sender j: own nav of i minus the broadcast i received from j
        dist = jnp.linalg.norm(a_kin[:, None, :3] - perc.traffic[None, :, :3], axis=-1) + jnp.eye(n) * (R + 1)
        agent_agent = EdgeBlock(self._scale_edges(a_kin[:, None, :] - perc.traffic[None, :, :]),
                                (dist < R) & perc.heard, id_agent, id_agent)

        # agent - goal, clipped to avoid too long edges
        id_goal = jnp.arange(n, 2 * n)
        goal_feats = self._scale_edges(self._clip_pos_feats(a_kin[:, None, :] - g_kin[None, :, :]))
        agent_goal = EdgeBlock(goal_feats, jnp.eye(n, dtype=bool), id_agent, id_goal)

        # agent - map grid points (each agent sees only the points in its own box)
        id_map = jnp.arange(2 * n, 2 * n + n * W)
        agent_map = [
            EdgeBlock(self._scale_edges(a_kin[i][None, :] - m_kin[i])[None], map_valid[i][None], id_agent[i][None],
                      id_map[i * W:(i + 1) * W])
            for i in range(n)
        ]
        return [agent_agent, agent_goal] + agent_map

    def get_graph(self, state: EnvState) -> GraphsTuple:
        """Graph of what the agents perceive (state.perception); the true states stay in env_states."""
        n, W = self.num_agents, self.n_rays
        own = state.perception.own
        pts, valid = jax.vmap(self.query.box_points)(self.pos(own))  # (n, W, 3), (n, W): box around the believed pos
        map_states = self.dyn.state_from_pos(pts.reshape(n * W, 3))

        n_nodes = 2 * n + n * W
        node_feats = jnp.zeros((n_nodes, 3))
        node_feats = node_feats.at[:n, 2].set(1)  # agent
        node_feats = node_feats.at[n:2 * n, 1].set(1)  # goal
        node_feats = node_feats.at[2 * n:, 0].set(1)  # map grid point
        node_type = jnp.zeros(n_nodes, dtype=jnp.int32)
        node_type = node_type.at[n:2 * n].set(AAMTerrain.GOAL)
        node_type = node_type.at[2 * n:].set(AAMTerrain.OBS)

        return GetGraph(
            nodes=node_feats,
            node_type=node_type,
            edge_blocks=self.edge_blocks(state, map_states, valid),
            env_states=state,
            states=jnp.concatenate([own, state.goal, map_states], axis=0),
        ).to_padded()

    def add_edge_feats(self, graph: GraphsTuple, state: State) -> GraphsTuple:
        """Edges for new node states (QP Jacobian, h_dot). A sender agent's broadcast can differ from its own nav
        solution (traffic - kin(own), fixed at the graph's time); that offset is kept, so at state = graph.states
        this reproduces get_graph's edges. Only agent-agent edges have an agent sender. Zero for TruthSensor."""
        assert graph.is_single
        assert state.ndim == 2
        n = self.num_agents
        kin = self.dyn.kin(state)
        perc = graph.env_states.perception
        offset = jnp.zeros_like(kin).at[:n].set(perc.traffic - self.dyn.kin(perc.own))
        edge_feats = kin[graph.receivers] - (kin[graph.senders] + offset[graph.senders])
        is_goal = (graph.node_type[graph.senders] == AAMTerrain.GOAL)[:, None]
        edge_feats = jnp.where(is_goal, self._clip_pos_feats(edge_feats), edge_feats)  # same clip as get_graph
        return graph._replace(edges=self._scale_edges(edge_feats), states=state)

    def forward_graph(self, graph: GraphsTuple, action: Action) -> GraphsTuple:
        n = self.num_agents
        agent_states = graph.type_states(type_idx=0, n_type=n)
        goal_states = graph.type_states(type_idx=1, n_type=n)
        map_states = graph.type_states(type_idx=2, n_type=n * self.n_rays)
        next_agent_states = self.dyn.step(agent_states, action * self.u_scale, self.dt)
        next_states = jnp.concatenate([next_agent_states, goal_states, map_states], axis=0)
        return self.add_edge_feats(graph, next_states)

    # ------------------------------------------------------------------ dynamics
    def step(
            self, graph: EnvGraphsTuple, action: Action, get_eval_info: bool = False
    ) -> Tuple[EnvGraphsTuple, Reward, Cost, Done, Info]:
        """Moves the TRUE agents (env_states.agent, not the perceived graph nodes), then senses again. action is
        normalized: in [-1, 1] per input (clipped), x u_scale = physical input."""
        agent_states = graph.env_states.agent
        action = self.clip_action(action)
        next_agent_states = self.dyn.step(agent_states, action * self.u_scale, self.dt)

        done = jnp.array(False)
        reward = -(jnp.linalg.norm(action - self.u_ref(graph), axis=1) ** 2).mean()
        cost = self.get_cost(graph)

        info = {}
        if get_eval_info:
            pos = self.pos(agent_states)
            info["map_collision"] = self.map_margin(pos, 1.0) < 0
            info["out_of_region"] = ~self.in_region(pos)

        next_state = self._advance(graph.env_states, next_agent_states)
        return self.get_graph(next_state), reward, cost, done, info

    def get_cost(self, graph: EnvGraphsTuple) -> Cost:
        r = self._params["agent_radius"]
        pos = self.pos(graph.env_states.agent)  # truth
        cost = (self.min_separation(pos) < 2 * r).mean()
        cost += (self.map_margin(pos, 1.0) < 0).mean()
        return cost

    def control_affine_dyn(self, state: State) -> Tuple[Array, Array]:
        """x_dot = f + g u for the normalized action u: g is the physical g with each input column x u_scale."""
        assert state.ndim == 2
        f, g = self.dyn.control_affine(state)
        return f, g * self.u_scale

    def state_lim(self, state: Optional[State] = None) -> Tuple[State, State]:
        return self.dyn.state_lim()

    def action_lim(self) -> Tuple[Action, Action]:
        """Normalized: [-1, 1] per input (physical limits: dyn.action_lim(), = +-u_scale)."""
        ones = jnp.ones(self.action_dim)
        return -ones, ones

    def u_ref(self, graph: GraphsTuple) -> Action:
        """Nominal LQR on the perceived own state, tracking each agent's reference at the current time. Ignores
        obstacles. Normalized (physical command / u_scale, in [-1, 1])."""
        agent = graph.type_states(type_idx=0, n_type=self.num_agents)  # perceived (own nav solution)
        p_ref, v_ref, a_ref = self.reference_at(graph.env_states.ref, graph.env_states.t)
        return self.dyn.track(agent, p_ref, v_ref, a_ref, self.gains) / self.u_scale

    # ------------------------------------------------------------------ masks
    # agents: r-ratios as in LinearDrone; map: cylinder buffers scaled by the same obstacle ratios (1, 1.5, 2).
    # All masks use the TRUE states (env_states), whatever the sensor reports.
    def _masks(self, graph: GraphsTuple, k_agent: float, k_map: float, less: bool) -> Array:
        r = self._params["agent_radius"]
        pos = self.pos(graph.env_states.agent)
        sep, margin = self.min_separation(pos), self.map_margin(pos, k_map)
        if less:
            return (sep < k_agent * r) | (margin < 0)
        return (sep > k_agent * r) & (margin > 0)

    def safe_mask(self, graph: GraphsTuple) -> Array:
        return self._masks(graph, 4.0, 2.0, less=False)

    def unsafe_mask(self, graph: GraphsTuple) -> Array:
        return self._masks(graph, 2.5, 1.5, less=True)

    def collision_mask(self, graph: GraphsTuple) -> Array:
        return self._masks(graph, 2.0, 1.0, less=True)

    def finish_mask(self, graph: GraphsTuple) -> Array:
        pos = self.pos(graph.env_states.agent)
        goal = self.pos(graph.env_states.goal)
        return jnp.linalg.norm(pos - goal, axis=1) < self._params["goal_radius"]

    # ------------------------------------------------------------------ rendering
    def render_video(
            self, rollout: RolloutResult, video_path: pathlib.Path, Ta_is_unsafe=None, viz_opts: dict = None,
            dpi: int = 100, **kwargs
    ) -> None:
        from .aam_viz import FlightLog, render_chase_video  # pyvista is optional; import only when rendering

        env_states = rollout.Tp1_graph.env_states
        log = FlightLog.from_states(self, env_states.agent, env_states.goal)
        render_chase_video(self, log, video_path, **(viz_opts or {}))


class AAMCity(AAMTerrain):
    """Training env: AAMTerrain in a small procedurally generated city (city_gen), short episodes.

    A 6000 ft (~1 NM) square city at 3 arcsec (26 x 20 cells), rivers 500-1500 ft wide so a small map is not mostly
    water. Each agent ingests a 2400 ft box (+-1200 ft, 117 grid points; stopping from cruise needs ~900 ft including
    the cylinder radius). Trips 500-1500 ft starting near cruise, so every agent can finish within the 25.6 s episode
    (256 steps of 0.1 s). With 8 agents, ~90% of them have traffic within sensing range during an episode."""

    PARAMS = {
        **AAMTerrain.PARAMS,
        "region": None,  # spawn anywhere in the city
        "map_box_ft": 2400.0,
        "city_seed": 0,
        "city_size_ft": 6000.0,
        "river_width": (500.0, 1500.0),
        "dynamics": "di",  # "di" / "si" / "ct"
        "max_travel": 1500.0,  # used when the max_travel argument is None
    }
    DYNAMICS = {"di": DoubleIntegrator3D, "si": SingleIntegrator3D, "ct": CoordinatedTurn3D}

    def __init__(
            self,
            num_agents: int,
            area_size: float = None,
            max_step: int = 256,
            max_travel: float = None,
            dt: float = 0.1,
            params: dict = None,
            dynamics: Dynamics = None,
            grid: LLAGrid = None,
            sensor: Sensor = None,
    ):
        p = {**self.PARAMS, **(params or {})}
        if grid is None:
            size = p["city_size_ft"]
            grid = generate_city(int(p["city_seed"]), CityParams(size_ft=(size, size), river_width=p["river_width"]))
        if dynamics is None:
            dynamics = self.DYNAMICS[p["dynamics"]]()
        max_travel = p["max_travel"] if max_travel is None else max_travel
        super(AAMCity, self).__init__(num_agents, area_size, max_step, max_travel, dt, p, dynamics, grid, sensor)
