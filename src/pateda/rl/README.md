# rl_eda — RL control of EDA search operators (Phases 0–4)

Implements the first five phases of `docs/RL_operator_control_EDA_plan.md`. Built
**on top of** pateda (imported as a library); **not part of the pateda source**
and adds no dependencies to it. RL-only dependencies (gymnasium, and later
stable-baselines3) live with this package, never in `src/pateda`.

## Layout

| file | phase | what |
|---|---|---|
| `problems.py` | — | PBO instance sampling; known-optimum function set; `make_fitness` |
| `descriptors.py` | 2 | size/pop-invariant, optimum-free search-state descriptors (14-D) |
| `actions.py` | 3 | curated discrete menu of valid operator recipes (harvested from the tested PBO registries) |
| `rewards.py` | 4 | scale-free rewards: `closeness`, `response`, `aocc` (optimum known in training) |
| `env.py` | 1 | `EDAEnv` — a Gymnasium env driving pateda one generation per step |
| `baselines.py` | 0 | static / random / UCB1-bandit baselines + AOCC/closeness harness (+ parallel eval) |
| `agent.py` | 5 | compact **PPO** (PyTorch only — no SB3) with single-env and vectorised training |
| `vecenv.py` | 5–6 | multiprocessing **vectorised env**: K worker processes step K EDAs (K CPUs) |
| `train.py` | 5–6 | train + evaluate; `single` (one instance) / `multi` (domain-randomised + transfer) |
| `factored.py` | 7 | **factored** action space: independent component decisions + validity masking |
| `factored_agent.py` | 7 | multi-head PPO (one categorical head per component; Reading A) |
| `train_factored.py` | 7 | train + evaluate the factored controller |
| `selftest.py`, `factored_selftest.py` | 0–4, 7 | gate checks |

The decision is **per generation**: each `env.step` picks a recipe (model +
sampler + selection + elitism) conditioned on the current descriptors, so the
agent may switch models across generations of a single run.

**Phase 7 (factored actions, Reading A).** Instead of a menu index, the network
predicts each component independently through separate heads of one shared trunk
— `model` (5) × `mpc` (2) × `weighting` (3) × `replacement` (3) = 90 combos, 72
valid after masking. Validity is autoregressive (the `mpc` head is masked on the
`model`), the RL analogue of the pipeline-grammar typing. The reward stays a
single scalar; the factored policy-gradient applies the shared advantage to each
head independently, and the shared trunk carries good-configuration information
(Reading A). Gates pass, and on the f19 n=16 sanity the factored PPO (norm\_best
1.000) beats both random (0.976) and a strong fixed factored recipe (0.950) —
the components recombine better than any single frozen recipe.
Run: `python3 rl_eda/factored_selftest.py`; `python3 rl_eda/train_factored.py multi`.

## Multiple CPUs

Rollouts are collected from K parallel EDA envs (`vecenv.VecEDAEnv`; the main
process does the cheap batched policy forward, the K workers do the expensive
pateda generation), and evaluation is parallelised across instances
(`baselines.evaluate_parallel`). Set the worker count with `RL_WORKERS` (default
12) and the training `K` as the last CLI arg.

## MVP design decisions (per the researcher's answers)

- **Fixed budget** per episode (a fixed number of generations); **fixed pop size**.
- **Optimum known in training** → training on the 23 known-optimum PBO functions;
  the optimum enters only the reward, never the state.
- **Curated menu** (discrete action = recipe index), not factored actions.
- All PBO functions are binary/discrete maximisation.

## State (14 descriptors, all intensive & optimum-free)

`budget, fit_cov_pop, fit_cov_sel, div_pop, div_sel, sel_differential, response,
uni_loglik_sel, epistasis_mi, best_improve, stagnation, div_change, clone_rate,
mean_improve`. The interaction/epistasis descriptor (mean pairwise MI over a fixed
random sample of variable pairs — cost independent of n) is what lets the agent
decide when a structured model is worth its cost.

## Action menu (10 recipes)

UMDA×{BZ,RTS,FP}, TreeEDA, MN-FDA, bounded-BN {BIC, decision-graph, DG+MPC},
MN-FDA {k8, k8+MPC} — spanning the univariate↔structured spectrum, MPC on/off, and
elitist vs niching selection. Extend by editing `DEFAULT_MENU`.

## Run

```bash
python3 rl_eda/selftest.py                       # Phase 0–4 gate checks (all PASS)
python3 rl_eda/train.py single 19 32 12000 18 120 closeness 10   # Phase 5
python3 rl_eda/train.py multi  20000 18 120 closeness 12         # Phase 6 (+ transfer)
```

**Phase 5 result** (f19 Ising n=32): PPO matched the oracle best fixed recipe
(TreeEDA, norm_best 0.873) and beat random (0.784) and UCB1 (0.745) — it learned
that Ising's pairwise structure favours the tree model. On a single fixed
instance best-fixed is the ceiling; per-instance/per-stage adaptation is what
Phase 6 (multi-instance + held-out transfer) tests.

```python
from pateda.rl.env import EDAEnv
from pateda.rl.baselines import compare_baselines, RandomPolicy, FixedPolicy
env = EDAEnv(pop_size=200, budget=30, reward="closeness", fids=[1,2,3], dims=[16,64])
obs, info = env.reset()
obs, r, done, trunc, info = env.step(0)     # apply recipe 0 for one generation
```

## Status / next

Gates for Phases 0–4 pass (see `selftest.py`). **Phase 5** (train an RL agent —
PPO/DQN on the menu, single-instance sanity) needs `stable-baselines3` installed
*in the rl_eda environment only*:

```bash
pip install "stable-baselines3[extra]" sb3-contrib     # not a pateda dependency
```

Known Phase-2 refinement: at a fixed budget, `clone_rate`/`stagnation`/`response`
are the most size-sensitive descriptors (smaller n converges more within the
budget); scaling the budget with n, or further robustifying these, is a Phase-6
item for tighter cross-size transfer.
