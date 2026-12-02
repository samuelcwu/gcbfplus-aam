# %% [markdown]
# Checks for the procedural city generator (gcbfplus/env/city_gen.py) and its use in AAMTerrain. All in ft.
# Prints PASS/FAIL; exits 1 if any failed.

# %%
import functools as ft
import time

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from gcbfplus.env.aam_dynamics import DoubleIntegrator3D
from gcbfplus.env.aam_terrain import AAMTerrain
from gcbfplus.env.city_gen import CityParams, generate_city

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


# %% determinism, variety, speed
a, b, c = generate_city(7), generate_city(7), generate_city(8)
check("same seed -> identical map", np.array_equal(a.H, b.H))
check("different seed -> different map", not np.array_equal(a.H, c.H), f"mean |diff| {np.abs(a.H - c.H).mean():.1f} ft")
ms = np.mean([generate_city(s, return_info=True)[1]["seconds"] for s in range(10)]) * 1e3
check('fast: < 100 ms per 20,000 ft square map at 3"', ms < 100, f"{ms:.0f} ms")

# %% grid geometry, and the same large features at 3" and 1"
g3, i3 = generate_city(3, return_info=True)
g1, i1 = generate_city(3, CityParams(arcsec=1.0), return_info=True)
check('3" grid is 20,000 ft square of 231 x 304 ft cells', g3.shape == (66, 87) and abs(g3.dx - 230.8) < 0.3
      and abs(g3.dy - 304.4) < 0.3, f"{g3.shape}, dx {g3.dx:.1f} ft, dy {g3.dy:.1f} ft, arcsec {g3.arcsec:g}")
check('1" grid has ~3x the cells per axis', abs(g1.shape[0] / g3.shape[0] - 3) < 0.05 and abs(g1.shape[1] / g3.shape[1] - 3) < 0.05,
      f"{g1.shape}, dx {g1.dx:.1f} ft, dy {g1.dy:.1f} ft")
check("cell size matches arcsec through the frame", abs(g1.dx - g1.frame.ft_per_deg_lon / 3600) < 1e-6
      and abs(g1.dy - g1.frame.ft_per_deg_lat / 3600) < 1e-6)
for layer in ("water", "highway", "park"):
    s3, s1 = i3[layer].mean(), i1[layer].mean()
    check(f'{layer} share is the same at 3" and 1"', abs(s3 - s1) < 0.01, f"{s3:.1%} vs {s1:.1%}")
check("downtown cores identical across resolutions", i3["cores"] == i1["cores"], f"{len(i3['cores'])} cores")

# %% layer semantics
H, inf = g3.H, i3
check("water cells are exactly 0 ft", bool((H[inf["water"]] == 0).all()) and inf["water"].any(),
      f"{inf['water'].sum()} water cells")
for layer in ("highway", "park"):
    m = inf[layer]
    check(f"{layer} cells are open (height = ground)", bool(np.allclose(H[m], inf["ground"][m])) and m.any(),
          f"{m.sum()} cells")
check("no buildings on water / highways / parks", not (inf["building"] & (inf["water"] | inf["highway"] | inf["park"])).any())
dry = generate_city(3, CityParams(water=False))
check("water=False -> no water", dry.H.min() > 0, f"min height {dry.H.min():.1f} ft")
g_nb, i_nb = generate_city(3, CityParams(buildings=False), return_info=True)
check("buildings=False -> heights are just the ground", np.allclose(g_nb.H[~i_nb["water"]], i_nb["ground"][~i_nb["water"]]))
_, i_flat = generate_city(3, CityParams(hills=False), return_info=True)
check("toggling hills leaves water, highways and parks unchanged",
      all(np.array_equal(i_flat[k], inf[k]) for k in ("water", "highway", "park")))
p = CityParams()
cap = p.max_height + 6.0 + p.hill_amp[1] + p.cliff_height[1]
hmax = max(generate_city(s).H.max() for s in range(20))
check("heights <= max_height + max ground", hmax <= cap, f"max {hmax:.0f} ft <= {cap:.0f} ft over 20 seeds")
n_water = sum(generate_city(s, return_info=True)[1]["water"].any() for s in range(40))
check("water in roughly 1 - 0.3 * 0.7 = 79% of maps", 0.6 <= n_water / 40 <= 0.95, f"{n_water}/40")

# %% AAMTerrain on a generated city
for arcsec in (3.0, 1.0):
    city = generate_city(3, CityParams(arcsec=arcsec))
    env = AAMTerrain(num_agents=8, max_step=300, max_travel=5000.0, grid=city)
    g0 = jax.jit(env.reset)(jr.PRNGKey(0))
    pos = np.asarray(env.pos(g0.env_states.agent))
    inside = (pos[:, 0] >= city.x_edges[0]) & (pos[:, 0] <= city.x_edges[-1]) \
        & (pos[:, 1] >= city.y_edges[0]) & (pos[:, 1] <= city.y_edges[-1])
    clear = np.asarray(env.map_margin(jnp.asarray(pos), 2.0)) > 0
    check(f'{arcsec:g}": spawns inside the city and in the safe set (map buffers x2)', bool(inside.all() and clear.all()))
    _, valid = jax.vmap(env.query.box_points)(jnp.asarray(pos, dtype=jnp.float32))
    n_pts = np.asarray(valid).sum(1)
    expect = (2 * env.query.half / city.dx) * (2 * env.query.half / city.dy)
    check(f'{arcsec:g}": grid points per agent box match the resolution', abs(n_pts.mean() / expect - 1) < 0.1,
          f"{n_pts.min()}-{n_pts.max()} points (expected ~{expect:.0f}), {env.n_rays} slots")
    t0 = time.time()
    out = jax.block_until_ready(jax.jit(jax.vmap(env.rollout_fn(env.u_ref, 300)))(jr.split(jr.PRNGKey(1), 4)))
    check(f'{arcsec:g}": jitted, vmapped u_ref rollout runs', bool(np.isfinite(np.asarray(out.Tp1_graph.states)).all()),
          f"{time.time() - t0:.1f} s for 4 x 300 steps")

# %% GCBF+ builds, collects and updates on a generated city (3")
from gcbfplus.algo import make_algo
from gcbfplus.trainer.utils import rollout as trainer_rollout

env = AAMTerrain(num_agents=4, max_step=32, dynamics=DoubleIntegrator3D(), grid=generate_city(3))
algo = make_algo(algo="gcbf+", env=env, node_dim=env.node_dim, edge_dim=env.edge_dim, state_dim=env.state_dim,
                 action_dim=env.action_dim, n_agents=env.num_agents, gnn_layers=1, batch_size=64, buffer_size=512,
                 horizon=8, lr_actor=1e-5, lr_cbf=1e-5, alpha=1.0, eps=0.02, inner_epoch=1, loss_action_coef=1e-4,
                 loss_unsafe_coef=1.0, loss_safe_coef=1.0, loss_h_dot_coef=0.2, max_grad_norm=2.0, seed=0)
collect = jax.jit(jax.vmap(lambda p_, k: trainer_rollout(env, ft.partial(algo.step, params=p_), k), in_axes=(None, 0)))
info = algo.update(collect(algo.actor_params, jr.split(jr.PRNGKey(3), 4)), 0)
check("GCBF+ builds, collects and updates on a generated city", all(np.isfinite(float(v)) for v in info.values()))

# %%
print("\nall checks passed" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
if FAILS:
    raise SystemExit(1)
