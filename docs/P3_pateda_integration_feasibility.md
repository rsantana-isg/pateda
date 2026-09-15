# Integrating the P3 / LTGA / hBOA code with pateda — analysis & feasibility

Scope: analysis of `external_code/P3_Code/` (implementations behind
`docs/Parameter-less Population Pyramid.pdf` and
`docs/Gray-Box Optimization using the Parameter-less Population Pyramid.pdf`) and
a feasibility assessment for a large-scale benchmark comparing pateda EDAs with
P3 / LTGA / hBOA. Only the Random-Restart FIHC was implemented (deliverable 2);
the benchmark itself is **assessed, not implemented**, per instructions.

---

## 0. TL;DR

| Deliverable | Status | Verdict |
|---|---|---|
| 1. Python interface linking P3/LTGA/hBOA to pateda benchmarks | analysed | **Feasible.** Recommended path: run the compiled C++ solvers as a subprocess driven by pateda, with pateda-generated problems fed in via **instance files** (not the per-evaluation `External` hook). |
| 2. Random-Restart First-Improvement Hill Climber in pateda | **DONE** | Implemented + verified: `src/pateda/local_optimization/random_restart_hc.py`. |
| 3. Recover Ising / MAX-SAT instances | analysed | **Ising: 5 000 instance files present** (sizes 16…784). **MAX-SAT: no files — generated deterministically from a seed.** |
| 4. 150 M-evaluation benchmark (pateda EDAs vs P3, + FIHC) | assessed | **Feasible but heavy.** The main cost/risk is pateda's Python evaluation throughput at 10⁸ evals × sizes × seeds, not the integration. Steps below. |

The C++ code **builds and runs on this machine** (verified): `make P3` links
cleanly (g++, C++11, no external deps); `OneMax n=100` solved by RR-HC in 101
evaluations; `IsingSpinGlass pm n=16` solved by P3 in 179 evaluations using a
bundled instance.

---

## 1. Inventory of `external_code/P3_Code/`

```
FastEfficientP3-master/      C++ source for the FIRST paper (black-box P3, LTGA, hBOA, RR-HC, 1+(λ,λ))
  src/                       all solvers + problems (see below)
  config/*.cfg               ready-made configs: p3, ltga, hboa, phboa, hc, lambdalambda, external
  problem_files/             5 000 Ising instances + README (preprocessed problems)
  Release/ Debug/            makefiles (builds executable "P3")
  data/                      the authors' processed result CSVs + R analysis scripts
GrayBoxOptimization-release/ C++ source for the SECOND paper (gray-box P3 / TUX / HBHC)
  src/                       BlackBoxP3, TUX, HammingBallHC, Neighborhood, ImprovementHarness…
  problem_files/             (empty — NKq/Ising generated or supplied at run time)
GBO-using-P3/                *data only* (result CSVs from the gray-box paper: best_found, over, …). No code.
```

### Solvers (all implement one `Optimizer` interface)
`src/Optimizer.h` defines the contract: a solver is constructed from
`(Random&, shared_ptr<Evaluator>, Configuration&)` and exposes `bool iterate()`
(returns `false` at stagnation). The driver `Experiments.cpp::single_run` loops
`iterate()` until **fitness ≥ `fitness_limit`** or **evaluations ≥ `eval_limit`**
or stagnation, with a `Middle_Layer` (`MiddleLayer.h`) counting evaluations and
recording the (evaluation, best-fitness) progression.

| Config name | Class | File | Notes |
|---|---|---|---|
| `Pyramid` | `Pyramid` (P3) | `Pyramid.{h,cpp}` | parameter-less; uses FIHC + linkage-tree crossover over a pyramid of `Population`s |
| `LTGA` | `LTGA` | `LTGA.{h,cpp}` | needs `pop_size` (tuned by bisection) |
| `HBOA` | `HBOA` | `HBOA.{h,cpp}` | needs `pop_size`; Bayesian model |
| `RandomRestartHC` | `RandomRestartHC` | `RandomRestartHC.{h,cpp}` | FIHC baseline (ported → pateda) |
| — | `Popless` / `LambdaLambda` | `Popless.*`, `LambdaLambda.*` | parameter-less hBOA wrapper; 1+(λ,λ) |

**All fitnesses are normalised to `[0,1]` with `1.0` = global optimum** (see
`Evaluation.cpp`: every `evaluate` returns `value / total` or
`1 - (energy-min)/span`). This is central to the benchmark — "evaluations to
reach the optimum" is well-defined because the optimum is always `1.0`.

---

## 2. Deliverable 1 — a Python interface to P3 / LTGA / hBOA

Three integration strategies were considered:

### Option A (recommended): subprocess + instance files
Drive the existing `Release/P3` executable from Python (`subprocess`), passing
config flags, and let pateda **own the problem instances** by writing them in the
format the C++ solver already reads:
- Ising: the `problem_files/IsingSpinGlass_pm_<n>_<seed>.txt` edge-list format.
- NK: the `NearestNeighborNK_<n>_<k>_<seed>.txt` table format (auto-generated & cached by the C++ if absent).
- Trap/Deceptive/HIFF/Rastrigin/MAX-SAT: **built in**, selected purely by config
  flags (`-problem DeceptiveStepTrap -trap_size 7 -step_size 2 -length N`).

Pros: zero C++ changes; uses the authors' exact, fast (C++), validated solvers;
the `.dat`/`.meta` output already reports evaluations-to-target. Cons: coupling
via files/CLI; must map pateda problem names → C++ config; only the problems the
C++ implements are available this way (fine — they overlap the paper benchmark).

A thin `rl_eda`/`scripts`-level wrapper (NOT in `src/pateda`, to keep the library
dependency-free) would expose:
```python
run_p3(solver="Pyramid"|"LTGA"|"HBOA"|"RandomRestartHC",
       problem="DeceptiveStepTrap"|"IsingSpinGlass"|..., length=N,
       eval_limit=150_000_000, runs=10, **cfg) -> {MES, MAD, failures, progression}
```
that shells out and parses the `.dat` summary (`MES MAD FAILURES`).

### Option B: the built-in `External` evaluator (pateda evaluates)
`config/external.cfg` + `problem External` make the C++ write each candidate to
`external_out`, call `script_path`, and read the fitness back from `external_in`.
A pateda script could be that evaluator, so **pateda's own objective functions**
score P3's candidates. **Not recommended for the 150 M-eval benchmark**: one
process spawn + two file writes **per evaluation** is ~4–6 orders of magnitude
too slow. Useful only for wiring tests or a bespoke pateda-only objective at tiny
scale.

### Option C: pybind11 bindings around `Evaluator`/`Optimizer`
Compile a Python module exposing the C++ solvers as callables taking a Python
fitness function. Cleanest API, but requires writing/maintaining bindings and a
build step, and the per-eval callback still crosses the C++↔Python boundary
(slow at 10⁸). Deferred unless a tight in-process loop is needed.

**Recommendation:** Option A for the benchmark (C++ solvers on C++/file
problems); keep a small Option-B harness only for correctness cross-checks on
shared instances.

---

## 3. Deliverable 2 — Random-Restart FIHC (implemented)

**File:** `src/pateda/local_optimization/random_restart_hc.py`
(exported from `pateda.local_optimization`).

Faithful port of `RandomRestartHC.cpp` + `hill_climb::first_improvement`
(`HillCimb.cpp`):
- `first_improvement_climb(...)` — FIHC descent: variables scanned in random
  order; first strictly-improving change kept; **loci tested since the last
  improvement are skipped** (the `tried` set), any improvement clears it; repeat
  until a full sweep finds nothing (local optimum). For `cardinality==2` this is
  bit-for-bit the C++ routine; generalised to multi-valued variables (try each
  alternative value).
- `RandomRestartHillClimber` — complete optimizer: restart from a random point
  at each local optimum, keep the best-ever, stop at `eval_limit` or
  `fitness_limit`. Returns `HillClimberResult` with `best_fitness_overall`
  (mirrors the EDA `Statistics`), `evaluations_to_best`, `restarts`,
  `reached_target`, and the `(evals, best)` progression — directly benchmarkable
  against the EDA classes.

Reuses the existing `_BudgetEvaluator` for evaluation accounting; **adds no new
dependency**.

**Verified (matches P3 theory):** OneMax n=100 → optimum in **198 evals, 1
restart** (the paper's O(N) claim); LeadingOnes n=50 solved; Deceptive Trap5
n=40 stuck at the deceptive attractor (36/40, `reached=False`); multi-valued
(cardinality 3) maximised; deterministic under a fixed seed.

> Note: pateda already had `FirstImprovementHillClimber` in
> `local_optimization/hill_climbing.py`, but that is a *memetic component* that
> refines a fraction of an EDA population under the `LocalOptMethod` contract —
> not the stand-alone restart optimizer used as a P3 baseline. The new class is
> the complete optimizer; the `first_improvement_climb` kernel can also serve as
> the FIHC building block when adding local search to an EDA (deliverable 4).

---

## 4. Deliverable 3 — where are the Ising & MAX-SAT instances?

### Ising Spin Glass — **present, 5 000 files**
`FastEfficientP3-master/problem_files/IsingSpinGlass_pm_<length>_<seed>.txt`,
200 seeds each for **lengths 16, 25, 36, 49, 64, 81, 100, 121, 144, 169, 196,
225, 256, 289, 324, 361, 400, 441, 484, 529, 576, 625, 676, 729, 784** (all
perfect squares → 2-D toroidal ±J grids; `pm` = ±1 couplings, the Saul–Kardar
polynomially-solvable class). Format:
```
<min_energy> <optimal_bitstring>
<number_of_spins>
<i> <j> <sign>          # one line per coupling edge, repeated
```
`Evaluation.cpp::IsingSpinGlass` reads this, stores the **known ground-state
energy**, and normalises `evaluate` to `[0,1]`. So each instance is
self-describing (optimum embedded) — ideal for "evaluations-to-optimum".

**Not interchangeable with pateda's own Ising instances.** pateda's
`functions/Ising_Instances/SG_<n>_<inst>.txt` (loader
`functions/discrete_binary/problems/ising.py`) uses a *different* per-node
adjacency-list format (`num_vars / dim / neigh / pad`, then neighbour indices +
interaction weights) and keeps optima in a separate `ISING_KNOWN_OPTIMA` dict.
Bridging them is a **~30-line converter** (edge list ↔ adjacency list; energy =
`-Σ sign·s_i·s_j`), needed only if we want pateda EDAs and P3 to run the *same*
Ising instances (recommended for a fair comparison).

### MAX-SAT — **no instance files (generated from a seed)**
`Evaluation.cpp::MAXSAT` builds a random, **always-satisfiable** 3-SAT instance
on the fly from `problem_seed + run_number`, `length`, and `clause_ratio` (4.27
in the paper). There is nothing to "recover" as files — an instance is fully
reproducible from `(seed, length, clause_ratio)`. To share instances with
pateda, port this generator (small, deterministic) so both solvers see identical
clauses, or emit a DIMACS/`.cnf` and read it on both sides.

---

## 5. Deliverable 4 — feasibility of the 150 M-eval benchmark

**Goal:** compare pateda EDAs (UMDA, MNFDA, Tree-EDAs, …) against P3 / LTGA /
hBOA (and RR-FIHC) on the first paper's black-box suite, up to 150×10⁶
evaluations, with increasing problem size, optionally adding FIHC local search to
the EDAs.

### 5.1 Verdict
**Feasible.** No conceptual blocker. The integration is straightforward (Section
2, Option A). The real constraint is **compute**: pateda evaluates in Python,
and 10⁸ evaluations per (problem, size, seed) is expensive. The design must
control cost, not correctness.

### 5.2 What lines up cleanly
- **Termination semantics already match.** P3 stops at `fitness_limit=1.0` or
  `eval_limit`. pateda EDAs and the new RR-FIHC both take an evaluation budget
  and can stop at a known optimum. Use the C++ convention (normalise to `[0,1]`,
  target `1.0`) or the raw optimum — both are known for the paper problems.
- **Problems overlap.** The paper suite is Deceptive Trap, Deceptive **Step**
  Trap, HIFF, **Rastrigin (10-bit gray)**, NK (Nearest-Neighbor), Ising, MAX-SAT.
  pateda already has trap/deceptive/HIFF/NK-style ADFs, Ising, UBQP, SAT; and
  this session just added **`step_trap` and discretized `rastrigin`**
  (`functions/discrete_binary/toy_functions/`) matching the paper's Eq. 4 & 5.
  Only Nearest-Neighbor-NK (with the exact optimum solver) and the ±J Ising
  format need a small adapter to be *identical* to the C++.
- **Metrics match.** The paper reports **MES** (median evaluations to success)
  and **MAD** + failure counts (`Record::summarize`). pateda runs produce the
  same from the progression list.
- **Bisection tuning exists** for the parameterised solvers (LTGA/hBOA) in
  `Experiments.cpp` (`bisection`, `fast_bisection`); pateda EDAs need an
  analogous population-size protocol or a fixed schedule (decide & document).

### 5.3 Cost analysis (the crux)
- P3/LTGA/hBOA in C++ reach 10⁸ evals in seconds–minutes even at N≈10³.
- pateda EDAs at 10⁸ evaluations: a UMDA generation of `pop_size` evaluations in
  numpy is fine, but MNFDA/Tree/BN **model learning** per generation dominates,
  and 10⁸ evals implies many generations × large populations at large N. Rough
  budget: full suite = (≈6 problems) × (≈6 sizes) × (≥10 seeds) × (≥4 EDAs) ≈
  **1 500+ runs**, several of them long. This is a **cluster (SLURM) job**, not a
  workstation run.
- Mitigations: (i) cap `eval_limit` per size tier (the paper uses up to 150 M
  only at the largest sizes; small sizes finish far sooner); (ii) parallelise by
  (problem, size, seed, solver) — embarrassingly parallel, one core each; (iii)
  vectorise EDA evaluation where the objective allows batch scoring; (iv) start
  with a **reduced grid** (fewer sizes/seeds) to validate before the full sweep.

### 5.4 Adding FIHC to the EDAs
The paper's power comes partly from FIHC. To mirror it, plug
`first_improvement_climb` (deliverable 2) into the EDA pipeline as the
`local_opt` component (a thin `LocalOptMethod` wrapper around the kernel, applied
to sampled solutions before replacement). This makes the pateda EDAs "memetic"
like P3 and is the fairest comparison. **Every evaluation the climber spends must
be charged to the same budget** as the EDA — reuse `_BudgetEvaluator` so the
150 M cap is global.

### 5.5 Recommended implementation steps (not done here)
1. **Instance parity layer** (`scripts/` or `rl_eda/`, outside `src/pateda`):
   a. Ising edge-list ↔ pateda converter (+ loader for the 5 000 bundled files).
   b. MAX-SAT: port the C++ generator (deterministic from seed) OR emit/read
      DIMACS on both sides.
   c. Nearest-Neighbor-NK: reuse the C++ table files (let the C++ generate &
      cache; parse them in Python) so both solvers share the exact landscape and
      its computed optimum.
2. **C++ driver wrapper** (`scripts/run_p3.py`): `subprocess` around `Release/P3`,
   map `(solver, problem, length, eval_limit, runs, seed)` → config flags, parse
   the `.dat` summary (`MES MAD FAILURES`) and per-run progression. Build once
   via `Release/makefile` (verified working).
3. **pateda solver wrapper** with the *same* signature, returning the same
   metrics from `Statistics`/`HillClimberResult`, with the global evaluation cap
   and (optional) FIHC `local_opt`.
4. **FIHC memetic component**: `LocalOptMethod` wrapper over
   `first_improvement_climb`, budget-charged.
5. **Harness + SLURM**: `launch_*.py` enumerating
   `(problem × size × seed × solver)`; `slurm_*.sh` skipping existing outputs
   (filenames encode all params); cap concurrent jobs; per-size `eval_limit`
   tiers up to 150 M.
6. **Aggregation** (`analyze_*`/`compare_*`): MES/MAD tables, evaluations-vs-size
   log-log plots (Fig. 4 style), Kruskal–Wallis + Dunn across solvers.
7. **Validation first**: reduced grid (2 problems, 3 sizes, 3 seeds) to confirm
   parity (P3 vs pateda on shared Ising instances agree on optima) before the
   full 150 M sweep.

### 5.6 Risks / open decisions
- **Throughput** (main risk): pateda Python evals at 10⁸ — mitigate via cluster +
  reduced grid + per-tier caps; may need to cap the largest sizes for the slow
  EDAs and report where they hit the budget (as the paper does with failures).
- **Fitness scale**: adopt the C++ `[0,1]`, optimum=`1.0` convention across the
  board to keep "success" unambiguous, or carry raw optima per problem.
- **Population-size protocol for pateda EDAs**: fixed schedule vs bisection —
  decide and document for a fair vs practical trade-off.
- **Gray-box paper (2nd)**: its solvers (Gray-Box P3, TUX, HBHC) exploit *known*
  variable interactions and target N up to 10⁴ — out of scope for a *black-box*
  pateda comparison; include only if a gray-box track is explicitly wanted.
- **Determinism/seeding**: align pateda and C++ seeds per run so shared instances
  are truly identical.

---

## 6. Files touched / added this task
- **Added:** `src/pateda/local_optimization/random_restart_hc.py`
  (`RandomRestartHillClimber`, `first_improvement_climb`, `HillClimberResult`).
- **Edited:** `src/pateda/local_optimization/__init__.py` (exports).
- **Added (earlier, related to the P3 problems):**
  `functions/discrete_binary/toy_functions/discretized_rastrigin.py` and
  `step_trap*` in `.../trap.py` — the paper's Eq. 4 & 5 objectives.
- **Analysed (no changes):** all of `external_code/P3_Code/`.
- **This document.**
