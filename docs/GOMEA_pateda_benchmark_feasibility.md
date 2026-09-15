# Feasibility — a pateda-EDA vs GOMEA benchmark in the style of *The Pitfalls and Potentials of Adding Gene-invariance to Optimal Mixing*

Companion to `docs/GOMEA_variants_analysis.md`. Goal: assess (not implement) a
benchmark comparing pateda EDAs (UMDA, MNFDA, Tree-EDAs, …) with (GI-)GOMEA,
following the Pitfalls paper's methodology — **exponential population sizing**
(pop sizes `{32, 64, …, 8192}`) with a bisection refinement, and **scalability
experiments over increasing problem size**.

---

## 0. Verdict

**Feasible, and notably easier to wire than the P3 comparison**, because `gomea`
ships a **native Python API** (no subprocess/file bridge needed — see
`GOMEA_variants_analysis.md` §8). The three real costs/risks are, in order:

1. **A shared population-sizing driver** (the exponential-scan + bisection over 50 runs). This is the central piece of work and is reusable across pateda EDAs, GOMEA, and the earlier P3 solvers.
2. **Fair evaluation-count accounting** across three different algorithm families (EDA generations vs GOMEA BBO whole-evaluations vs GOMEA GBO partial evaluations) and consistent optimum/`value_to_reach` handling.
3. **Compute**: the sizing protocol is `5 × (scan + bisection) × 50 runs` per (problem, size, algorithm), and scalability pushes sizes into the thousands — a cluster (SLURM) job, dominated by pateda's Python-side model learning.

No conceptual blocker. Steps below.

---

## 1. What the paper's methodology requires (target to match)

- **Problems (binary, discrete):** Trap-k, Bimodal-Trap-k, Asymmetric-Trap-k, Hierarchical-Trap (HTrap), Asymmetric-HTrap, HIFF, **NK-S1** (consecutively overlapping NK, k=5, shift 1), **MaxCut-Full** and **MaxCut-Geo**. (Symmetric + asymmetric.)
- **Instances:** for NK-S1 and MaxCut, **50 unique instances** per dimensionality, each solved once → 50 runs; the same 50 instances shared across all algorithm variants. Trap/HIFF are single deterministic functions → 50 independent runs.
- **Population sizing per (problem, size, algorithm):**
  1. scan pop sizes `n ∈ {2,4,…,8196}`; smallest with **≥ 49/50 successes** within **10⁷ evaluations** = `n^est`;
  2. **bisection** in `[0.5·n^est, 2·n^est]`;
  3. repeat (1–2) **5×**, average → `n^opt`;
  4. **50 final runs** at `n^opt`.
- **Metrics:** median & interdecile (10–90%) ranges of FEV of successful runs; success rate must be ≥ 49/50 for a point to be plotted; **corrected FEV** = mean successful FEV ÷ success rate. Scalability = FEV (and n^opt) vs dimensionality on log-log axes.
- **Termination of a single run:** reach `value_to_reach` (optimum) → success; else hit 10⁷ evals → failure.

The request's "`{32,64,…,8092}`" is this exponential scan (the paper uses base-2
from 2 to 8196; starting at 32 simply trims the smallest sizes for the harder
EDAs — a legitimate configuration of the same scheme).

---

## 2. What already exists (assets to reuse)

**pateda side**
- EDAs with a uniform `run()` and a `pop_size`/`n_gen` interface (UMDA, TreeEDA, MNFDA, …); `Statistics.best_fitness_overall`.
- Problems overlapping the paper: trap/step-trap, HIFF, **NK/ADFs**, **Max-Cut** (`functions/discrete_binary/problems/max_cut.py` + Biq-Mac instances), Ising, SAT; plus `step_trap`/`discretized_rastrigin` added recently.
- The `RandomRestartHillClimber` and `first_improvement_climb` from the P3 task (for an FIHC baseline if wanted).
- SLURM `launch_*`/`slurm_*` conventions and `analyze_*`/`compare_*` patterns.

**GOMEA side**
- Native Python API; built-in trap (all variants), HIFF, OneMax, **MaxCut** (needs external `input_file`+`.bkv`), **NK landscapes** (seed-generated). Linkage models incl. LT(MI) and a-priori options.

**Gaps**
- No shared population-sizing driver yet.
- GOMEA lacks Ising / MAX-SAT (must be added as custom BBO fitness — trivial, §5).
- MaxCut-Full/Geo instance **generators** are not shipped (described in the paper); pateda's Biq-Mac Max-Cut instances differ from the paper's but are a valid, self-consistent substitute.

---

## 3. Alignment analysis (what lines up, what needs care)

| Aspect | GOMEA | pateda EDAs | Action |
|---|---|---|---|
| Objective sense | maximize | maximize | ✔ aligned |
| Known optimum / VTR | `value_to_reach` | optimum known for trap/HIFF/NK-with-solver; `.bkv`/best-known for MaxCut/Ising/SAT | define one `optimum(problem,size,instance)` table |
| Success definition | reach VTR ≤ 10⁷ eval | same | ✔ shared driver |
| Evaluation counting | BBO = 1 per whole solution; **GBO = partial (fractional)** | 1 per solution evaluated | **use GOMEA BBO mode** for parity; count full evaluations only |
| Population sizing | IMS (runtime) *or* fixed pop | fixed `pop_size` | **use GOMEA fixed-pop** (`max_number_of_populations=1`, `base_population_size=n`) so both are sized by the same external protocol |
| Local search | intrinsic GOM+FI | optional memetic `local_opt` (e.g. FIHC) | report both "EDA" and "EDA+FIHC"; document that GOMEA's local search is intrinsic |
| Selection | acceptance-rule + best-50% | truncation/tournament (EDA-specific) | inherent difference; report as-is |

The key methodological decision: **run GOMEA with a fixed population size (IMS
disabled) and BBO evaluation**, so that GOMEA and the pateda EDAs are *both* sized
by the same bisection protocol and *both* counted in full evaluations. (Running
GOMEA in its default IMS/GBO mode would make FEV incomparable.)

---

## 4. Recommended implementation steps (NOT implemented here)

1. **Install/build GOMEA** in the project env: `pip install gomea` (or `make install` from `external_code/GOMEA-dev`; needs Cython+meson+C++17, Eigen bundled). Keep it a **script-level** dependency — nothing added to `src/pateda`.

2. **Uniform solver adapter** (`scripts/bench_solvers.py`, outside `src/pateda`):
   a. `run_pateda_eda(alg_name, problem, n, pop, optimum, max_evals, seed, local_opt=None) -> {success, fev, best}`.
   b. `run_gomea(problem, n, pop, optimum, max_evals, seed, linkage, alphabet_size) -> {success, fev, best}` (fixed-pop, BBO — see `GOMEA_variants_analysis.md` §8).
   Both return the **same record** so the sizing driver and analysis treat them identically.

3. **Shared population-sizing driver** (`scripts/population_sizing.py`) — the core deliverable:
   `find_optimal_population_size(run_fn, n_runs=50, required_success=49, eval_budget=10**7, sizes=(32,64,…,8192), n_repeats=5) -> (n_opt, corrected_fev, succ_rate, per_size_stats)`.
   Implements exponential scan → bisection in `[0.5 n^est, 2 n^est]` → 5× average → final 50 runs → corrected FEV. Algorithm-agnostic (works for pateda EDAs, GOMEA, and the P3 solvers). Reusable for `docs/P3_pateda_integration_feasibility.md`.

4. **Problem/instance parity layer** (`scripts/bench_problems.py`):
   a. Trap-k, Bimodal/Asymmetric traps, HTrap, HIFF, NK-S1 — thin definitions with known optima (partly present in pateda; add the asymmetric/hierarchical variants and an NK-S1 optimum solver, or take VTR from GOMEA's own generators for parity).
   b. MaxCut — reuse pateda's Biq-Mac instances (or generate MaxCut-Full/Geo per the paper) and feed the identical instance to both solvers; supply `.bkv`/best-known as VTR.
   c. Ising, MAX-SAT — if included, wrap pateda's Ising (`functions/Ising_Instances/`) and SAT (`functions/SAT_instances/`, 40 `uf100-*.cnf`) as GOMEA custom BBO fitness (§5) so both solvers see the same instances.

5. **Custom GOMEA fitness for Ising/MAX-SAT** (only if those problems are in scope): subclass `gomea.fitness.BBOFitnessFunctionDiscrete` reading the pateda instance and returning the pateda objective — a few lines each.

6. **SLURM harness** (`slurm/`): `launch_*` enumerating `(problem × size × algorithm × repeat)`; `slurm_*.sh` idempotent (filenames encode all params); the population-sizing driver runs inside each job; cap concurrency. Dimensionalities on a log grid (e.g. NK/MaxCut `{9,16,25,49,100,196,400,784,1600}`; traps/HIFF as size tiers up to a few thousand).

7. **Aggregation & plots** (`scripts/analyze_*`, `compare_*`): per (problem,size,algorithm) → n_opt, corrected FEV, success rate; **log-log scalability plots** (FEV vs dimensionality and n_opt vs dimensionality) reproducing the paper's Figures 2–3; Kruskal–Wallis + Dunn across algorithms; only plot points with success ≥ 49/50.

8. **Validation first**: a reduced grid (Trap5 + one MaxCut, sizes {≤100}, 10 runs) to confirm (a) the sizing driver returns sane `n^opt`, (b) GOMEA and a pateda EDA agree on the optimum for a shared MaxCut instance, before the full sweep.

---

## 5. Cost & risk

- **Compute is the dominant risk.** Per (problem, size, algorithm): `5 × (scan over ~9 pop sizes + bisection ~4 steps) × 50 runs`, each run up to 10⁷ evaluations. For pateda's model-learning EDAs (MNFDA/Tree/BN) at sizes in the thousands this is heavy → **cluster mandatory**, plus a **reduced grid** to start. GOMEA runs are cheap (C++). Mitigate: parallelise over the embarrassingly-parallel `(problem,size,algorithm,run)`; cap the largest sizes for the slow EDAs and report where they exhaust the 10⁷ budget (the paper already drops non-converging points).
- **Evaluation-count fairness** (§3): must standardise on GOMEA **BBO full-evaluation** counting; otherwise GBO partial evaluations understate GOMEA's FEV by orders of magnitude.
- **Instance parity**: the paper's exact MaxCut-Full/Geo and NK-S1 instances aren't shipped; either regenerate per the paper or substitute pateda's Biq-Mac / seeded NK — acceptable if the *same* instances are used by every algorithm and this substitution is documented.
- **Optimum knowledge**: for MaxCut/Ising/SAT the true optimum may be unknown → use best-known-value as VTR; a run that never reaches it counts as a failure, so success-rate gating still works.
- **GOMEA vs EDA is not apples-to-apples on mechanism** (intrinsic GOM+FI local search, no classic selection). This is expected and is precisely what the benchmark measures; report both plain EDAs and **EDA+FIHC** (reusing the P3-task hill climber) to bracket the effect of adding local search to the pateda side.

---

## 6. Deliverables recap

- **Native Python linking**: wrap pateda objectives as GOMEA `BBOFitnessFunctionDiscrete`; no C++ changes. (`GOMEA_variants_analysis.md` §8.)
- **Population-sizing script**: worth adding to pateda as a shared, algorithm-agnostic `scripts/population_sizing.py` (exponential scan + bisection + corrected FEV) — serves this benchmark **and** the P3 one.
- **Instances**: none in GOMEA; reuse pateda's Max-Cut/Ising/SAT and/or regenerate the paper's MaxCut/NK; add Ising/MAX-SAT to GOMEA as custom BBO fitness if needed.
- **Benchmark**: feasible; main work is the sizing driver + parity layer + SLURM harness; main risk is compute for the slow pateda EDAs at large sizes.

Nothing above has been implemented, per instructions.
