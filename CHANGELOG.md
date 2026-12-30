# Changelog

All notable changes to `pateda` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/) and the project aims to follow
[Semantic Versioning](https://semver.org/) from `1.0.0` on.

## Deprecation policy

* `pateda` is `3 - Alpha` until `1.0.0`; minor releases (`0.x`) may change
  behaviour, but every user-visible behavioural change is listed here under
  **Changed** or **Deprecated**.
* A deprecated argument or behaviour keeps working for at least **one minor
  release** after the release that announces it, and emits a `FutureWarning`
  (argument aliases) or `UserWarning` (behaviour that may silently give a
  different result than the user expects).
* Removals happen only in a minor release (`0.x`) after that grace period and
  are listed under **Removed**. From `1.0.0`, removals happen only in major
  releases.
* Every warning message names the replacement.

## [Unreleased] - Phase 1b, fused local search and sampler ports

### Added
- **Fused local search** (`c_local_search.c_fused_descent`, used through
  `budgeted_search.fused_search`): a whole steepest-ascent (DHC), first-improvement (FIHC) or
  random-mutation (RMHC) run executes in C for the compiled objectives -- UBQP, Ising, NK,
  deceptive3 and MAX-SAT (single formula) -- with **no Python callback per neighbor**. An
  objective opts in through `fused_spec()` (on `UBQPInstance`, `SATInstance`, `NKLandscape`,
  the Ising objective and `deceptive3`); `BudgetedLocalSearch` kernels pick it up automatically,
  also through the global `_EvaluationTracker`. Accounting mirrors the Python loops: the
  per-solution budget and the tracker count are charged exactly, the tracker keeps the best
  *evaluated* point, and `BudgetExhausted` is raised exactly when a neighbor would have been
  evaluated with the global budget spent. Steepest ascent returns the identical optimum and
  evaluation count as the callback path; first-improvement and RMHC draw moves from an internal
  SplitMix64 stream (seeded from the caller's generator), so their trajectories differ from the
  Python path (invariants and budget accounting are tested).
- **`c_gibbs.c_kikuchi_gibbs`**: `SampleKikuchi(use_c=True)` (and `MNEDA(use_c_gibbs=True)`) runs
  the Gibbs chains in C (one independent chain per sample, own visiting order and random
  stream, OpenMP over chains). **Opt-in**: the default stays the NumPy sampler, whose random
  stream `kikuchi_hybrid.gibbs_sweeps` and the seeded Kikuchi algorithms reproduce exactly. Both
  converge to the exact Kikuchi distribution on enumerable models.

### Changed
- `SamplePartialFDA` is batched over individuals (the loop is over cliques): rows are drawn
  from the clique table restricted to the cells compatible with the template's fixed values, by
  inverse CDF. Same distribution as the per-individual loop (tested against it); random streams
  differ.
- `_BudgetEvaluator` converts a 1-element array fitness with `np.ravel(r)[0]` (the plain
  `float()` is deprecated in NumPy).

### Measured
- Fused search vs the compiled-callback path (UBQP n=60, 400 edges): same optimum and 1740
  evaluations, 4.3x faster. Kikuchi Gibbs (n = 60-99, N = 300-500): 4-5x single-threaded,
  up to ~19x with free cores (timings taken on a heavily loaded machine). `SamplePartialFDA`:
  27x (N=500) to 72x (N=2000).
- **Not ported**: `SampleIntFDA` is already vectorised over individuals and takes 2-5% of a
  learn+sample cycle (n = 100-1802), below the roadmap's 10% rule; `SampleBNWithMPC` glue was
  ~0.1% of a generation (previous round).

## [Unreleased] - Phase 1b, POM extensions

All new sketches are registered POM algorithms (`pom-ALG.<name>`); no existing sketch changed
behaviour (Q5's edge selection was refactored into an overridable `_select_edges`).

### Added
- **`POMRouter`** (`pom/router.py`, `pom-ALG.router`): computes the cheap structural signature
  from its own first evaluations (~`n + 65`: one star, 40 random pair squares, 12 random points
  and their complements), classifies it with the rule list of `scripts/classify_pbo_signatures.py`
  (A, B, C, D, E1, E2, F, G) and runs a plan of two specialists (`PLANS`: A -> C1; B -> P12, C1;
  C -> P15, Q5; D -> P13, C0; E1 -> P14, P11a; E2 -> P1, Q5; F -> P14, P1; G -> P11a, C0).
  Routing is soft: the first specialist gets `RS` (default 0.6) of the remaining budget, capped
  at 6-8n for the specialists that either solve their class cheaply or not at all
  (`PRIMARY_CAP_MULT`); the second gets the rest. Evidence is shared through `SharedFitness`
  (points evaluated by anyone are free for later specialists; the first baseline a specialist
  draws is the router's x0, whose star is cached) and `n_evals` counts real fitness calls only.
  Below `RMM * n` (default 4n) budget detection is skipped and C1 runs.
- **`P13P7`** (`pom/p13.py`, `pom-ALG.p13p7`): P13 + P7 composition. When P13's single-variable
  frontier hypothesis is refuted, the aligned window of `MBS` (default 4) variables holding the
  frontier (`f // k`) is enumerated with P7's subcube helper (<= 2^k - 1 evaluations per window,
  ~3.75n) and the search advances window by window; it hands over to P13's equality mode if the
  window cannot be completed. Layout-prior tier (aligned windows), like P15.
- **`Q7`** (`q1.py`, `pom-ALG.q7`, tag `HG`): Q5 whose edges are accepted by hold-out Spearman
  rank correlation on folds of the unbiased random archive (`holdout_select_pairs`) instead of
  the fixed 3.7-sigma OMP threshold; `HG` (default 0.002) trades precision for recall.
- **`Q5b`** (`q1.py`, `pom-ALG.q5b`): iterated Q5 -- once every block is enumerated, a second OMP
  pass on the residual of the block-additive model (`omp_residual_pairs`, inter-block pairs
  only, threshold 4.5 because the archive is biased) adds couplings between blocks; up to 2
  passes, >= 4n evaluations apart.
- **`M11`** (`mk.py`, `pom-ALG.m11`): MK exact-block enumeration -- the best model's sequence is
  tiled by windows of `k + 1` variables (two tilings), each enumerated exhaustively in the
  incumbent's context, with sequence remakes computed from an unbiased random archive
  (`RM * n` points, <= a quarter of the budget).
- Helpers `fit_pair_model`, `holdout_rank_score`, `holdout_select_pairs`, `omp_residual_pairs`.

### Measured (offline, 3-5 seeds, n = 30-100; indicative, not cluster-scale)
- Router (after the audit fixes; 4 seeds, cap 60n): OneMax -> A -> C1 (n+65+~6 evaluations: the
  star came from the signature), LeadingOnes -> D -> P13, Ising -> E1 -> P14, trap3 -> C -> P15
  (solved), trap5 n=30 -> C -> P15 then Q5 (4/4 at ~35n). NK3 -> E2 -> P1 then Q5 and NK5 -> E2 or
  G are **not solved** at 60n. (The signature's `distinct_ratio` counts distinct *points*, as the
  reference script does; counting repeated lookups made class E2 unreachable for n <= 43.)
- P13P7: LeadingOnes+epistasis 5/5 at n = 32, 64, 100 (~3-4n); **PBO f14 solved 5/5 at n = 32
  (24-58 evaluations) and n = 64 (40-118)**, optimum confirmed with an independent `ioh`
  instance (P13 alone 0/5); pure LeadingOnes, f2, f11, f12 identical to P13; f15 still unsolved,
  f13 as before. The block loop stops a window as soon as it is complete and first scans already
  cached cells for free.
- Q7 vs Q5 (edge recovery from 16n random points): NK3 recall 0.28 vs 0.19 at precision 0.90 vs
  0.98 (`HG=0`: 0.37 vs 0.21 at 0.80); trap5 0.29 vs 0.23; no gain at 24n; 15-100x more CPU.
  Whole optimizer (4 seeds): NK3 1/4 vs 0/4, trap3 first hit 27.9n vs 19.2n, trap5/Ising equal.
  **No clear win.**
- Q5b vs Q5 on NK3 (4 seeds, 60n): edge recall 0.67 vs 0.52 at precision 1.0, gap 0.993 vs
  0.987, success 0/4 vs 0/4; identical to Q5 where the problem is solved before a pass.
- M11 vs M3 (4 seeds, 40-60n): success equal on trap3, trap5, NK3 and Ising; Ising gap 0.957 vs
  0.924. **No measurable gain in success**; the MK family stays below Q5 on traps.

## [Unreleased] - Phase 1b, Adaptive Beta v2

### Added
- `selection/adaptive_beta.py`: `ess_sample_budget(n, k, c) = c * 2**k * n / k` and
  `small_sample_weight(n_selected, n, k, c)`; the ESS, Dual and RTR controllers take `k`, `c`
  and `regime` (`"ess"` default, `"legacy"` restores the old `N/n <= 15` branches).
- `"ess_struct"` controller: a high, fixed-band ESS controller for the *structure* temperature
  (logged under `statistics.custom["beta_struct_history"]`, never mixed with the parameter
  beta's `beta_history`).
- `LearnTriModel(struct_beta=...)`: decouples beta_struct (MI matrix / tree and k-tree
  structure) from beta_param (conditional tables keep the EDA's selection weights `p`). Accepts
  `None` (unchanged behaviour), a number (`0` = unweighted MI), a controller name or instance;
  `bind_eda(eda)` gives a controller the whole population and the statistics.
  JTS tag key `BSP.<same|number|controller>`, config field `tri_beta_struct`.
- `RestrictedTournamentReplacement.last_acceptance_rate` / `last_n_accepted` /
  `last_n_offspring`: the exact fraction of offspring that replaced a population member
  (`c_restricted_tournament_replace` now returns the accepted count);
  `TriModelReplacement.last_acceptance_rate` forwards it.
- `LearnTriScaffold(controller_inputs="full"|"selected")`.
- JTS tags `W.boltz_rtr_local|rtr_global|rtr_window` are accepted for the TriModel (each
  adaptive controller now runs on the U+T+S ensemble: `tests/test_adaptive_beta_v2.py`).

### Changed
- ESS / Dual / RTR controllers: the sample-size regime is a smooth function of
  `n_selected / (c*2**k*n/k)` instead of the hard `N/n <= 15` switch (defaults `k=8`, `c=0.25`
  reproduce the old boundary near N ~ 15n for n = 16 and 64; they have **not** been tuned or
  validated at scale). Pass `regime="legacy"` to reproduce earlier reports.
- `RTREnsembleBetaController` (global mode) uses the true RTR acceptance rate when the
  replacement reports it (`acc_source == "rtr"`); the changed-rows fraction is only a labelled
  fallback (`"proxy"`). The class docstring (window `N//20` vs `N//40`) is corrected.
- **Behaviour change:** `LearnTriScaffold` now passes the *whole* population (and the EDA's
  statistics) to its beta controllers, as the single-controller path of `EDA` does; before it
  passed the selected set, which distorted every `N/n`-dependent rule. Use
  `controller_inputs="selected"` to reproduce earlier trajectories.

### Verified, not changed
- The FPS-statistics defect of `audit_adaptive_beta_schedules.md` (C1) is not present in the
  dev tree (`EDA.run` publishes `eda.statistics`; FPS also keeps its own history); a regression
  test now guards it.
- Not changed: Dual-controller hybrid-ratio direction (audit H4), the double application of the
  S5 window (H3), and the "local" RTR controller still measures a success rate against a
  fitness threshold, not an RTR acceptance (H2, documented in the class docstring).

## [Unreleased] - Phase 1b, Round B1 (P3EDA acceleration targets)

### Changed
- **Partial / clique samplers are batched** (`sampling/_partial_vec.py`): `SampleDifferentCliquePartial`
  (BN and factorized), `SampleBlockPartial` / `SamplePartialJT` (BN and factorized) and the
  entropy variants no longer loop over individuals. The chosen cliques are drawn for the whole
  population at once (weighted sampling without replacement via exponential keys, same law as
  `Generator.choice(replace=False, p=...)`) and each clique is re-sampled for all of its rows by
  inverse CDF; cliques are applied in topological order so cascading and `forbid_current` behave
  as before. **Seeded trajectories change** (the RNG stream is batched); the sampling
  distribution is unchanged and tested (`tests/test_cython_equivalence/test_partial_sampling_equivalence.py`).
  Measured: 7-10x on the sampler (n=25, N=256), 4-5x at n=100, N=512; `jt_scaffold_direct`
  Trap5 n=25 N=256 (51,456 evaluations): 7.1 s -> 1.5 s; `jt_boa` Trap5 n=25 N=512, 40,000
  evaluations: 0.85 s (was 9.2 s). Vectorised NumPy was used (the roadmap's allowed
  alternative to a new Cython module), so no new compiled extension is needed.
- `bn_clique_tables` uses a matmul/bincount per variable with cheap accumulated cardinalities.
- `resolve_num_threads` caches the environment cap per process; use
  `pateda._accelerated._threads.reset_thread_cache()` after changing `OMP_NUM_THREADS` /
  `SLURM_CPUS_PER_TASK` at run time (`PipelineMetaOptimizer` workers do so when pinning threads).
- `scripts/p3_benchmark_problems.P3BenchmarkProblem` advertises `eval_fn.evaluate_population`
  so `EDA.evaluate_fitness` takes the batch path (no more one Python call per individual).

### Added
- Batch `evaluate_population` hooks on the remaining discrete-binary objective factories
  (`k_deceptive`, `hiff`, `decep3`, `polytree3`, `cniah`, `discretized_rastrigin`,
  `summation_cancellation`, `tree_max`, `htrap`, asymmetric `htrap`, `htop`, linear equations),
  plus real batch evaluators for `bimodal_noised_trap` and `contiguous_block` (new C kernels
  `c_evaluate_bimodal_noised_trap_population`, `c_evaluate_contiguous_block_population` in
  `c_problems.pyx`, with a vectorised-NumPy fallback) and stacked-matrix batch braid objectives
  (`braid_fitness_population`, `braid_min_error_fitness_population`; ~44x at n=40, N=500).
- `scripts/bench_partial_sampling.py` (positional args, seed first): legacy loop vs batched
  sampler, per call.

### Measured, not needed
- `SampleBNWithMPC` Python glue is ~0.1 % of a `jt_scaffold_direct` generation after the
  sampler is batched (StepTrap7 n=42); `max_product_mpc_cliques` is ~21 % at n=42. Per the
  roadmap's >10 % rule the glue is not ported; the MPC solver is a target only at n >= 100.

## [0.4.2] - unreleased (Phase 1b, Round A)

### Added
- `EDA.from_config(config)` and `pateda.config` (schema version 1, JSON or YAML): a
  declarative description of a run, either a plug-and-play `algorithm` (any of the 140+
  classes of `pateda.algorithms`) or an explicit `eda.components` pipeline; the problem is
  selected by name (benchmark functions, `ubqp`, `ising`) or passed as a callable. Seeded runs are
  bit-identical to the equivalent hand-built EDA (tested for UMDA, TreeEDA, EBNA, CUMDA,
  GaussianUMDA and a component pipeline). Dotted class paths are restricted to `pateda.*`.
- `pateda-bench` console script (`pateda.cli`): `pateda-bench SEED CONFIG [OUTPUT.json]`
  (positional, seed first; re-runs skip existing outputs), `list`, `validate`, `example`.
  Writes a self-describing JSON log. (IOH logging is not included.)
- `pateda.benchmarks.population_sizing` / `scripts/population_sizing.py`: the GOMEA
  "Pitfalls" sizing protocol (exponential scan, bisection in [0.5 n, 2 n], repeats, final runs,
  corrected FEV, interdecile range), algorithm-agnostic through a `run_fn`; adapters for
  pateda EDAs and configs.
- `pateda.functions.discrete_binary.problems.p3_adapters`: readers for P3's
  `IsingSpinGlass_pm_*` and `NearestNeighborNK_*` files, DIMACS reader/writer, and a deterministic
  planted satisfiable 3-SAT generator (P3's scheme; not bit-identical to P3's C++ stream).
- `SampleTemplateKMAP(vectorized=True)` (default), `MNMModel.evaluate_population`,
  `MNMInstance.evaluate_population`, `MetaProblem.fitness_population`,
  `PipelineMetaOptimizer(straggler_factor=...)`.
- `_EvaluationTracker.evaluate_batch`; `accepts_rng` learners.

### Changed
- **`EDA.run` now uses a batch `evaluate_population`** of the objective when it has one.
  The evaluation tracker installed around the objective used to hide it, so the batch hook was
  never used inside `run`. Counting and hard budgets are unchanged (a batch that would cross
  the budget falls back to per-individual calls).
- **Tree learners (`LearnTreeModel`, `LearnTreeModelR`, `LearnIntFDA`) are reproducible**:
  the random tie-breaking used the global numpy RNG, so `TreeEDA(random_seed=...)` gave
  different runs. The `EDA` now passes its generator to learners that declare `accepts_rng`.
  Seeded trajectories of these algorithms differ from earlier releases.
- `SampleTemplateKMAP` and `compute_kmpc`: resampling is done for the whole population per
  variable in numpy (`_sample_vectorized`, ~2–4 ms at n=64, N=500), and `_KMPCPartition`
  precomputes log-tables, clique incidence lists, and 2-clique max-marginals (cutting
  `compute_kmpc` at n=64, k=5 from ~160–260 ms to ~22 ms, and the whole
  `SampleTemplateKMAP.sample` call to ~26 ms, well under the 0.3 s target). Conditionals come
  from the model's factor graph, exact for factors of any order (the scalar loop mis-indexed
  tables with more than one overlap variable); use `vectorized=False` for the former loop.
- `UBQPInstance.evaluate` / `evaluate_population`: 2-D batch evaluation now uses cached
  sparse CSR matrix multiplication (`einsum("ij,ij->i", X @ Q, X)`), ~0.34 ms per 200-ind
  generation on `bqp250` (~10x faster than single C calls and ~1000x faster than the former
  pure-Python loop). `pipeline_search_ubqp100.py` and `pipeline_search_ubqp250.py` wire
  `fitness_population` and `straggler_factor=10.0`.
- `MNMModel.evaluate_raw` is vectorized per interaction order (~0.08 ms per objective at
  n=30, M=3, down from 28.7 ms); `examples/04_multi_objective/eda_multiobjective_instances.py`
  runs in ~19 s (was > 15 min).
- Pipeline workers pin `OMP/OPENBLAS/MKL_NUM_THREADS=1`.

## [0.4.1] - unreleased (Phase 1b, first tranche)

### Added
- `SampleTargetedMutation` (`pateda.sampling`): discrepancy-guided mutation promoted from
  the POM sketches; picks population members by `|rank_discrepancy|` and applies the
  clique move with the largest exact `log P` gain.
- `SampleGibbs(cooling_rate=CR)`: MOA schedule `T(g) = 1/(g*CR)`; `cooling_rate=None`
  (default) keeps the static `temperature`.
- `BoltzmannSelection(schedule="linear", beta_start, beta_slope)`: inverse temperature
  growing linearly with the generation. Note: MATEDA's `Boltzman_linear` anneals the
  *model tables*, which is `SampleGibbs(cooling_rate=...)` here; `exp_selection` itself
  is static.
- `pateda.inference.continuous_logprob` (`continuous_logprob`, `continuous_mpc`):
  exact `log pdf` for `GaussianModel` (univariate/full), GMRF-EDA dicts, vine-copula
  dicts (needs `pyvinecopulib`; returns `-inf` outside bounds), and Gaussian mixtures
  (`MixtureModel` as well as functional `mixture_gaussian_*` / EM dicts);
  `model_logprob`, `model_score_info` and `compute_model_mpc` dispatch to them.
  MPC = mode (Gaussian/GMRF) or component mode (mixtures).
- `MOEAD(fast_umda=True)`: opt-in exact incremental neighbourhood marginals for
  `LearnUMDA` + `SampleFDA` (`pateda.multiobjective.moead_umda`).
- `POMModel.band_width()`; `SearchSpaceExhausted`, `canonical_second_difference`
  (`pateda.pom.store`).
- `learn_bayesian_network(..., backend="bayes_nets"|"python")`.
- `pateda._accelerated._threads.resolve_num_threads`.

### Changed
- `EDA` now passes `generation=` to the sampling and selection components that accept
  it (explicitly or through `**params`). Previously `BoltzmannSelection`'s
  `temperature_schedule` never received it when run inside an `EDA`; note that other
  components inspecting `params.get("generation")` (`SDSSelection`,
  `SampleCliquePartial`, `SampleTriModel`, `SampleTemplateBest`) now also receive the
  current generation automatically.
- `POMOptimizer.fresh_random` raises `SearchSpaceExhausted` (a `BudgetExhausted`
  subclass, so `run()` ends cleanly) instead of returning a duplicate point.
- `POMModel.kmpc` is exact on band (Markov-k) models via list-Viterbi; the generic
  engine is used only for bands wider than 14.
- `EvalStore.last_signed` is the baseline-independent `f(same) - f(different)` second
  difference; it no longer flips sign with the corner the square was mined from.
- All OpenMP kernels (`c_gibbs`, `c_marginal_prob`, `c_problems`) honour
  `SLURM_CPUS_PER_TASK` like `c_mutual_info`.
- `learn_bayesian_network` delegates to `bayes_nets` (0.04 s vs 148 s for greedy at
  n=40). `method="mi"` now returns only statistically supported tree edges and the tree
  orientation is chosen by `bayes_nets`; use `backend="python"` for the old behaviour.
- `ParetoArchive.add` is vectorized (identical decisions).
- `tests/test_cython_equivalence/test_problems_equivalence.py` uses the corrected Ising
  optima.

## [0.4.0] - unreleased

### Added
- `pateda.acceleration_summary()`: one-block, human-readable state of the 10
  compiled extensions. A one-time `UserWarning` is emitted the first time a
  pure-Python fallback is used because an extension is missing (silence with
  `PATEDA_SILENCE_C_EXT_WARNING=1`; not emitted when you disable the extensions
  on purpose with `PATEDA_DISABLE_C_EXT=1`).
- `SampleCUMDA(method=...)` and `CUMDA(method=...)`: `"sus"` (default, as before),
  `"permuted_sus"` (SUS over a fresh random permutation of the variables per
  individual) and `"choice"` (exact sampling without replacement). The last two
  do not depend on the variable order and keep diversity on large sparse
  problems.
- `LearnTreeModel` / `LearnTreeModelR` / `TreeEDA` / `TreeEDAR`: `min_smooth`
  (default `1.0`, identical to the former hard-coded floor). Use
  `alpha=0.01, min_smooth=0.0` for large-n problems.
- `PBIL(learning_rate=...)`: preferred name of the PBIL learning rate.
- `ElitistReplacement(mode="pareto")`: non-dominated-front + crowding-distance
  elitism for multi-objective fitness.
- `UnitationRepairing.repair(..., rng=...)` and `unitation_repairing(..., rng=...)`;
  `EDA` passes its own generator when the repairing method accepts one.
- `pateda.learning.utils.markov_network.fda_to_markov_network`.
- `PATEDA_NATIVE_ARCH=1` environment variable for opt-in `-march=native` source
  builds.
- `MANIFEST.in`, this changelog.
- Release workflow: `publish.yml` now builds manylinux wheels (cp310-cp312, x86_64+aarch64) and the sdist, and publishes only if all succeed; rationale and risks in `.github/workflows/README_publish_change.md`. `tests.yml` adds the compatibility matrix.
- Pytest markers `slow` and `external` (see *Testing*).

### Changed
- **Build:** `setup.py` no longer passes `-march=native` (it produced binaries
  that die with `SIGILL` on older CPUs). Default builds and wheels use portable
  code generation. Local builds can opt in with `PATEDA_NATIVE_ARCH=1`.
- **Python support:** `requires-python = ">=3.10"` (Python 3.9 dropped; wheels
  target cp310, cp311, cp312).
- **OpenMP threads:** `c_mutual_info` kernels called with `num_threads=0` now
  honour `OMP_NUM_THREADS` and `SLURM_CPUS_PER_TASK` (the smaller one) before
  falling back to all cores.
- **`LearnMNFDAR` / `LearnMNFDAGR`:** mutual information and the chi-square /
  G-test are evaluated only on the pairs allowed by the interaction matrix,
  through the compiled `pair_mask` kernel (about 30-45x faster at n=1802 with a
  5% mask; adjacency matrices are identical to the former per-pair loops).
- **`SampleCUMDA`:** every individual now has *exactly* `n_ones` ones in all
  modes. Previously `"sus"` could return fewer when one variable had
  `n_ones * q_i > 1` (duplicate picks); the missing ones are now drawn without
  replacement.
- **`LearnMNFDA`, `LearnMNFDAG`, `LearnMNFDAR` with `return_factorized=False`**
  now return a `MarkovNetworkModel` with clique variable lists and N-d clique
  potentials (their product equals the factorized model). Before, the FDA row
  matrix was stored verbatim, which made `SampleGibbs` (IndexError),
  `MAPInference` and `SampleInsertMAP` fail. The exact FDA structure is kept in
  `model.metadata["fda_structure" / "fda_tables"]`, so `model_logprob` is
  unchanged.
- `SampleGibbs` general-clique path now reads N-d clique potentials.
- `GMRFEDA` / `GaussianNetworkEDA`: fills the model/population/fitness cache and
  is reproducible for a fixed `random_seed` (the sampler now receives the EDA's
  generator).
- `tests/test_discrete_eda.py::test_ebna_on_deceptive` uses `max_parents=3` and
  elitism (order-4 traps cannot be captured with the default `max_parents=2`).
- Vendored GNBG instances (`functions/GNBG_Instances.Python-main/`, 24 `.mat`
  files) are no longer shipped inside the package (licensing). Use the upstream
  GNBG library and apply `pateda` to it.

### Deprecated
- `PBIL(alpha=...)` as the name of the learning rate. It keeps working; passing
  both `alpha` and `learning_rate` emits a `FutureWarning` and `learning_rate`
  wins. `alpha` elsewhere in `pateda` is a Laplace pseudo-count, a different
  quantity. Planned removal of the alias: not before `0.6.0`.
- `ElitistReplacement` on multi-objective fitness with the default
  `mode="scalar"` (ranks by the row *mean* of the objectives) emits a
  `UserWarning` once per instance. Use `mode="pareto"`. The scalar behaviour
  stays available; the default will change at `1.0.0`.

### Behaviour notes
- `fresh_random`-style replenishment of exhausted candidate pools is unchanged
  in this release; it will be documented with its own switch in a later release.
- The `"rl"` auto-configurator is registered but needs the companion package
  `rl_eda`, which is not part of the PyPI distribution (planned as
  `pateda[rl]`). Creating it without `rl_eda` raises an explanatory
  `ImportError`.

### Testing
- `@pytest.mark.external` tests (need P3/GOMEA binaries or external datasets) and
  `@pytest.mark.slow` benchmark gates are deselected by default; run them with
  `pytest -m "external or slow"`.

## [0.3.0]

Last release published to PyPI before this changelog (pure-Python wheel
without the compiled `pateda._accelerated` extensions).
