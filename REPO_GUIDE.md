# GCBF+ Repository Guide

*A navigation guide to this codebase, cross-referenced to Zhang, So, Garg & Fan,*
*"GCBF+: A Neural Graph Control Barrier Function Framework for Distributed Safe*
*Multiagent Control," IEEE Transactions on Robotics, vol. 41, 2025.*

This guide assumes no prior JAX experience. It covers (1) the repo layout, (2) how
each piece of the paper's theory maps onto specific files/functions, (3) the
train/eval data flow, and (4) the JAX concepts you need to read the code comfortably.

---

## 1. What this project is

GCBF+ trains **decentralized** neural controllers for teams of agents (drones,
integrators, cars) that must reach goals while never colliding — with each other or
with obstacles. "Decentralized" means each agent only sees its nearby neighbors
(within sensing radius `R`), yet the paper proves (Theorem 1, Sec. III-A) that a
single barrier function trained on `N` agents certifies safety for **any** number of
agents at test time. That's why models trained with 8 agents are tested with 1024+.

Two neural networks are trained jointly:

- `h_θ` — the **GCBF** (graph control barrier function): a learned safety certificate,
  positive when an agent is safe, negative when unsafe.
- `π_φ` — the **distributed control policy**: maps each agent's local graph
  observation to an action.

Everything else in the repo exists to build the graph observations these two
networks consume, and to train them with the loss in Sec. IV-B of the paper.

---

## 2. Repository map

```
gcbfplus/
├── env/                  Simulated multi-agent environments
│   ├── base.py             Abstract MultiAgentEnv: reset/step/rollout_fn/safe_mask/...
│   ├── single_integrator.py, double_integrator.py, dubins_car.py
│   ├── linear_drone.py, crazyflie.py   3D environments
│   └── obstacle.py, utils.py           Obstacle geometry, LiDAR ray-casting
├── algo/                  Controllers
│   ├── base.py              Abstract MultiAgentController: act/step/update/save/load
│   ├── gcbf.py, gcbf_plus.py   The learning algorithms (GCBF+ extends GCBF)
│   ├── centralized_cbf.py, dec_share_cbf.py   Analytic CBF-QP baselines (no training)
│   ├── module/cbf.py         CBFNet: GNN encoder -> MLP -> tanh -> scalar h
│   ├── module/policy.py      DeterministicPolicy: π_φ = π_φ^NN + π_nom
│   └── __init__.py           make_algo() factory
├── nn/
│   ├── gnn.py                GNNLayer / GNN — graph-attention message passing
│   └── mlp.py                 Generic MLP building block
├── utils/
│   ├── graph.py               GraphsTuple, GetGraph, EdgeBlock — the core data structure
│   └── utils.py, typing.py
├── trainer/
│   ├── trainer.py             Trainer: orchestrates the training loop
│   ├── utils.py                rollout() — single-environment rollout collector
│   └── data.py                 Rollout / RolloutResult named tuples
train.py                     CLI entry point for training
test.py                      CLI entry point for evaluation / rendering
settings.yaml                Paper hyperparameters per environment
```

### Quick commands

```bash
# Train
python train.py --algo gcbf+ --env DoubleIntegrator -n 8 --area-size 4 \
  --loss-action-coef 1e-4 --n-env-train 16 --lr-actor 1e-5 --lr-cbf 1e-5 --horizon 32

# Test a trained model
python test.py --path ./logs/DoubleIntegrator/gcbf+/seed0_<timestamp> --epi 5 --area-size 4 -n 16 --obs 0

# Test an analytic baseline (no training needed)
python test.py --env SingleIntegrator -n 16 --algo dec_share_cbf --epi 1 --area-size 4 --obs 0 --alpha 1

# Debug mode: disables wandb + JIT, drops into ipdb on exception
python train.py --debug ...
```

---

## 3. Theory → code cross-reference

| Paper location | What it defines | Code |
|---|---|---|
| Sec. II, Eq. (1)–(2): `ẋ_i = f_i(x_i) + g_i(x_i)u_i` | Per-agent control-affine dynamics | Each env's `step()`, e.g. `gcbfplus/env/double_integrator.py:145` calls `agent_xdot`/`agent_accel` (lines 114–143) and integrates with `agent_step_euler` (line 128) |
| Sec. II, Problem 1 | Safety (obstacle + inter-agent) and liveness (goal-reaching) requirements | `MultiAgentEnv.collision_mask`, `safe_mask`, `unsafe_mask`, `finish_mask` — `gcbfplus/env/base.py` |
| Sec. III-A: directed graph `G=(V,E)`, neighbor set `N_i`, Eq. (5) `N_i^{<R}` | The graph structure agents observe | `GraphsTuple` / `GetGraph` in `gcbfplus/utils/graph.py:48` and `:189`; built per-step by each env's `get_graph()`, e.g. `gcbfplus/env/double_integrator.py:288`, via `edge_blocks()` (line 223) |
| **Definition 1** (GCBF), Eq. (6)–(7) | `h_θ` must satisfy `ḣ(x̄_{N_i}) + α·h(x̄_{N_i}) ≥ 0` | Trained condition enforced by the CBF loss — see loss row below. `h_θ` itself: `gcbfplus/algo/module/cbf.py` (`CBFNet`) |
| Definition 1, conditions 1–2, Eq. (8)–(9); **Remark 2**, Eq. (10) | Locality: `∂h/∂x_j = 0` outside sensing radius, realized via graph **attention** | `GNNLayer.aggregate` in `gcbfplus/nn/gnn.py` — uses `jraph.segment_softmax` as the gating/attention weight `w_ij`; attention → 0 as inter-agent distance → `R` without explicit supervision (paper's Fig. 4) |
| Sec. IV-A, Eq. (18): `q_i = Σ_j softmax(ψ_θ2(q_ij))·ψ_θ3(q_ij)` | GNN message-passing/aggregation formula | `GNNLayer.__call__` → nested `message`/`aggregate`/`update` closures, `gcbfplus/nn/gnn.py:52-78`; stacked into `GNN` (`:82`) |
| Sec. IV-A: node features one-hot `[agent, goal, LiDAR-hit]` (`ρ_v=3`) | Node feature construction | `edge_blocks`/`get_graph` in each env, e.g. `gcbfplus/env/double_integrator.py:223-320` |
| Sec. IV-C, Eq. (17): QP `min ‖u−u_nom‖² s.t. safety constraint` | `π_QP` — the closest-to-nominal *safe* controller used as the training target | `get_qp_action()`, `gcbfplus/algo/gcbf_plus.py:299-354` (uses `jaxproxqp`) |
| Sec. IV-B, Eq. (19)–(22): total loss `L = L_CBF + L_ctrl` | The full training objective | `get_loss()` inside `update_inner()`, `gcbfplus/algo/gcbf_plus.py:355-427`. Term-by-term: `loss_safe`/`loss_unsafe` (lines 377-384) ↔ Eq. (20a)'s `[γ∓h(z)]⁺` terms; `loss_h_dot` (lines 405-409) ↔ Eq. (21)'s `[γ − ḣ − α h]⁺`; `loss_action` (line 413) ↔ Eq. (22)'s `‖π_φ − π_QP‖²` |
| Fig. 3 (training architecture diagram) | Data collection → labeling → loss → backprop loop | `Trainer.train()` (`gcbfplus/trainer/trainer.py:76-143`) calls `algo.update(rollouts, step)`, which runs `update_nets`/`update_inner` in `gcbfplus/algo/gcbf_plus.py:198-441` |
| Sec. IV-C: data labeling `D_C` (control-invariant-safe) / `D_A` (unsafe) via `T`-step lookahead | The `--horizon` flag | `sample_batch`/labeling logic in `gcbfplus/algo/gcbf_plus.py` (search `safe_mask`, `unsafe_mask` around lines 161-232) |
| Sec. VI: baselines `CentralizedCBF`, `DecShareCBF` (hand-crafted, no NN) | Analytic pairwise CBF-QP controllers used for comparison | `gcbfplus/algo/centralized_cbf.py`, `gcbfplus/algo/dec_share_cbf.py` |

Fixed constants mentioned throughout the paper's experiments section and mirrored in
code: `γ = 0.02` (`eps`/margin), `α = 1.0` (`self.alpha`), `η_deriv = 0.2`
(`loss_h_dot_coef`) — see `GCBFPlus.__init__`, `gcbfplus/algo/gcbf_plus.py:50-56`.

---

## 4. Data flow: how an agent's state becomes a training example

1. **Ground truth state.** Each env stores exact simulator state in an `EnvState`
   NamedTuple (positions, velocities, goal, obstacles) inside `graph.env_states`.
2. **Observation construction.** `env.get_graph(state)` builds a `GraphsTuple`:
   node features (one-hot agent/goal/LiDAR-hit type) and edge features (relative
   position/velocity to each neighbor within `R`, computed exactly — no sensor
   noise or delay model currently exists anywhere in `step`/`get_graph`).
3. **Step.** `env.step(graph, action)` integrates dynamics, builds the next
   `EnvState`, and calls `get_graph()` again for the next observation. Both training
   rollouts and `test.py` evaluation call the exact same `step`/`get_graph` code path
   — there is no separate "sim" vs. "real" pipeline.
4. **Rollout collection (training).** `gcbfplus/trainer/utils.py:rollout()` runs one
   environment for a full episode using `jax.lax.scan`; `Trainer.train()`
   (`gcbfplus/trainer/trainer.py:81-87`) wraps this in `jax.vmap` over `n_env_train`
   parallel environments and `jax.jit`s the whole thing.
5. **Labeling.** For each collected state, the current policy is rolled out
   `--horizon` steps forward (Sec. IV-C). Collision-free the whole way → `D_C`
   (safe/control-invariant). In collision now → `D_A` (unsafe). Otherwise unlabeled
   and excluded from the loss.
6. **Loss + update.** `GCBFPlus.update()` → `update_inner()` computes the four loss
   terms (Eq. 19–22) and calls `jax.value_and_grad` to get gradients for both `h_θ`
   and `π_φ` simultaneously (`gcbfplus/algo/gcbf_plus.py:433-434`).
7. **Eval (`test.py`).** Builds a rollout function from `env.rollout_fn`/
   `rollout_fn_jitstep` (`gcbfplus/env/base.py:172`, `:191`) — same `step`/`get_graph`
   machinery, just run once per episode without gradient computation.

---

## 5. JAX for the unfamiliar

JAX is NumPy plus three things: automatic differentiation, JIT compilation to XLA,
and automatic vectorization/parallelization — all built around the constraint that
functions must be **pure** (no side effects, no in-place mutation).

### 5.1 Pure functions and immutability

You cannot write `array[i] = x` in JAX. Instead:
```python
array = array.at[i].set(x)      # returns a NEW array
type_feats = type_feats.at[idx, :].add(n_is_type[:, None] * self.nodes)  # graph.py:121
```
This is why `GraphsTuple._replace(...)` (`gcbfplus/utils/graph.py:148`) *returns a new*
`GraphsTuple` rather than mutating fields in place — the same pattern used every time
the graph is advanced one step.

### 5.2 Pytrees

A "pytree" is any nested structure of lists/dicts/tuples/NamedTuples whose leaves are
arrays — JAX's transformations (`jit`, `grad`, `vmap`) know how to flatten and
reassemble them automatically. `GraphsTuple` is a **registered custom pytree**
(`@jtu.register_pytree_with_keys_class`, `gcbfplus/utils/graph.py:47`), which is why
you can pass a whole graph — nodes, edges, states, everything — through `jit`/`vmap`/
`grad` as if it were a single array.

### 5.3 `jax.jit` — compilation

```python
rollout_fn = jax.jit(rollout_fn)   # trainer.py:87
```
The first call traces the Python function once, compiles it to an optimized XLA
program, and caches it; subsequent calls with same-shaped inputs skip Python
entirely and run the compiled program. This is what makes rolling out thousands of
timesteps fast — the whole scan/loop below gets fused into one compiled kernel.

### 5.4 `jax.lax.scan` — compiled loops

Python `for` loops over the rollout episode would be unrolled or slow to trace, so
the repo uses `lax.scan`, which is like `functools.reduce` but JIT/grad-friendly: it
carries state (here, the current `graph`) forward through `T` steps and stacks the
per-step outputs (see `rollout()` in `gcbfplus/trainer/utils.py:25` and
`rollout_fn`/`rollout_fn_jitstep` in `gcbfplus/env/base.py:172-259`). This is also why
tensors in this repo use the `T_`-prefix convention (`T_reward`, `Tp1_graph`) — that
leading axis is exactly the dimension `scan` stacks.

### 5.5 `jax.vmap` — automatic batching

```python
def rollout_fn(params, keys):
    return jax.vmap(ft.partial(rollout_fn_single, params))(keys)   # trainer.py:84-85
```
`vmap` takes a function written for *one* input and produces a function that runs it
over a *batch*, without you writing any batching logic by hand. Here it turns "roll
out one environment" into "roll out `n_env_train` environments in parallel." The same
pattern batches over agents inside the GNN and over the CBF loss's per-agent terms.

### 5.6 `jax.grad` / `jax.value_and_grad` — autodiff

```python
(loss, loss_info), (grad_cbf, grad_actor) = jax.value_and_grad(
    get_loss, has_aux=True, argnums=(0, 1))(cbf.params, actor.params)  # gcbf_plus.py:433-434
```
`argnums=(0, 1)` says "differentiate with respect to both the CBF params and the
actor params" — this is how one call computes gradients for **both** networks (`h_θ`
and `π_φ`) from the single combined loss `L = L_CBF + L_ctrl`. `has_aux=True` lets
the loss function also return a dict of scalar metrics (for logging) alongside the
differentiable loss value.

### 5.7 Explicit randomness (`jax.random`)

JAX has no global random seed/state — every call to randomness needs an explicit
key, and keys must be split (never reused) to get independent streams:
```python
self.key = jax.random.PRNGKey(seed)                      # trainer.py:62
key_x0, self.key = jax.random.split(self.key)             # trainer.py:134
key_x0 = jax.random.split(key_x0, self.n_env_train)        # one key per parallel env
```
This is a deliberate trade for reproducibility — a fixed seed plus the same sequence
of splits always produces the same random numbers, even inside `jit`/`vmap`.

### 5.8 Flax (`flax.linen`) — neural network modules

The GNN, MLP, `CBFNet`, and `DeterministicPolicy` are all `flax.linen.Module`
subclasses (see `gcbfplus/nn/gnn.py`, `gcbfplus/nn/mlp.py`,
`gcbfplus/algo/module/`). Flax modules are also pure/functional: parameters live in
an external pytree (`params`), and you call `model.apply(params, x)` rather than
`model(x)`. Training state (params + optimizer state) is bundled in a `TrainState`
object, updated functionally each step (`cbf.apply_gradients(...)`-style calls in
`gcbfplus/algo/gcbf_plus.py`).

### 5.9 Why JAX for this specific project

- The safety guarantee (Theorem 1) and the loss (Eq. 19–22) both require
  differentiating *through* a multi-step rollout and *through* the GNN's attention —
  `grad`+`scan`+pytrees compose naturally for this.
- `vmap` makes "the same per-agent GCBF function, applied to a variable number of
  agents/neighbors" trivial to batch — central to the paper's scale-invariance claim.
- `jit` fuses the dynamics step + GNN + QP-based loss into one compiled program,
  which matters at the scale of `n_env_train` parallel environments × thousands of
  steps.

---

## 6. Where to go next

- `settings.yaml` — per-environment hyperparameters that reproduce the paper's
  numbers; consult before tuning a specific env.
- `gcbfplus/algo/gcbf.py` vs `gcbf_plus.py` — read `gcbf.py` first for the simpler
  GCBFv0-style scaffolding that `gcbf_plus.py` extends.
- `gcbfplus/env/base.py` — read this before any specific environment; it defines
  every method every env must implement.
- Appendix B/C of the paper — proofs of Lemma 1 and Theorem 1, for the theoretical
  justification behind the attention-based locality (Sec. 5.2 of this guide) and the
  arbitrary-size safety certificate.
