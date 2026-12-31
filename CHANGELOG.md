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

## [0.6.0] - 2026-12-31 - Change requests G1-G4, M1-M7, R1-R6 (grammar + meta-search + RL)

Implements the P1 items G2, G3, M1, M2 and M3 of `PATEDA_CHANGE_REQUESTS.md`. Every
default reproduces the previous behaviour: an empty θ, `objectives="legacy"` and no budget give
the same pipelines, the same `quality` / `runtime` and the same random derivations as before.

### Added
- **G2 – parameterised terminals** (`pateda.pipelines.grammar`): `ParamSpec` (name, type, range, log
  scale, default) and `Terminal.params`; `PipelineSpec.theta` carries the values (population size,
  selection ratio, tournament size, Boltzmann beta, learner `max_parents` / `k` / smoothing, RTR
  window, local-search fraction and budget, mutation probability, prune `K`, ...). Factories read the
  resolved θ from `ctx["theta"]`; `theta["pop_size"]` / `theta["n_gen"]` override the arguments of
  `build_pipeline`. θ is normalised (coerced, clipped, defaults and inactive keys dropped; unknown
  names raise). `PipelineSpec.param_schema()` / `resolved_theta()` expose the schema for later
  continuous refinement.
- **G3 – serialisation**: `PipelineSpec.to_dict` / `from_dict` / `to_string` / `from_string`
  (canonical, round-trippable), `build_pipeline` / `build_components` accept a spec, its dict, its
  string or a derivation, `terminals_to_candidate()` (leaderboard record). `MaxEvaluations` is now a
  terminal (not a production of the `Stop` rule, so random derivations are unchanged).
- **M3 – unique-evaluation accounting**: `EDA(..., cache_evaluations=True)` memoises repeated solutions
  inside a run; they are not re-evaluated and do not consume a `MaxEvaluations` budget. New
  `Statistics.n_evaluations`, `n_unique_evals`, `n_calls`, `duplicate_fraction`,
  `evaluations_at_best`. Standalone `pateda.stop_conditions.EvaluationCache` objective wrapper (batch
  hook kept, only unseen distinct rows reach the objective).
- **M1/M2 – meta-optimizer** (`PipelineMetaOptimizer`): `problem` may be a list of `MetaProblem`
  (cells x instances) with per-problem `budget` / `weight` / `success_tol`; `budget=` caps inner runs
  with `MaxEvaluations` counted in unique evaluations (`inner_gen` becomes a safety cap, runs stop at
  the optimum); `objectives=` selects the metric set (`"legacy"`, `"success"`, `"evals_given_success"`,
  `"success_evals"` or any tuple of `quality`, `success`, `evals`, `time`); NSGA-II dominance and
  crowding work for any number of objectives. `PipelineIndividual.metrics` and
  `MetaResult.best_by()` expose all metrics.

### Changed
- **Dependency:** the minimum `bayes_nets` is now **0.4.0** (was 0.2.2). The CI job "minimum bayes_nets" pins `==0.4.0`. `bayes_nets 0.2.2`/`0.3.x` are no longer supported; DTSL's own check (`MIN_BAYES_NETS`) is raised to 0.4.0 as well.
- `PipelineIndividual.signature()` includes θ, so pipelines that differ only in θ are cached
  separately. `PipelineSpec.terminals` no longer takes part in equality. The internal
  `_evaluate_spec_worker` takes a new payload and returns `(quality, runtime, feasible, metrics)`.

### Added (second tranche: G1, G4, M4-M7, R1-R6)
- **G1/G4 vocabulary** (`pateda.pipelines.vocabulary`, registered on import; not productions of the base
  `RULES`, so default derivations are unchanged; `extended_rules()` / `PipelineMetaOptimizer(vocabulary=
  "extended")` widen the search space): `ParentOffspring` and `Crowding` replacement, junction-tree
  scaffold learners `LearnJT_{direct,LT,FLT,NMI_GTest,Screened}` with `SampleJTPartial` / `SampleJTMPC` /
  `SampleJTPartialMPC`, `LearnMixtureTrees`/`SampleMixtureTrees`, `LearnHBOALight_A1..A5`, `ArchiveInit`,
  `GuidedHC`, `NoveltyMutation` and the `ArchiveLearning` wrapper, all with θ parameters.
- New components: `pateda.local_optimization.GuidedHC`, `pateda.mutation.NoveltyMutation`,
  `pateda.learning.ArchiveLearning`. The EDA driver hands components that declare `needs_archive` the
  run's evaluation archive (`_EvaluationTracker.X/F/seen`) and `accepts_rng` local searches the run's RNG.
- **M4**: `racing=True` (successive halving across seeds, `racing_eta`), `log_path` JSON-lines log of every
  evaluated pipeline (θ, all objectives, wall time, worker id, config hash) and `resume=True` (the persisted
  signature cache). **M5**: arbitrary objective tuples (NSGA-II ranking and crowding for any number of
  objectives) and `staged=True` (stage 1 maximises success, stage 2 the final objectives among near-best
  pipelines). **M6**: `pateda.pipelines.analysis` (`terminal_enrichment`, `terminal_cooccurrence`,
  `parameter_importance`, `leave_one_out_ablation`). **M7**: `PipelineAutoConfigurator` exposes the options
  and `refine()`; `BayesianAutoConfigurator.from_pipeline_spec` builds its search space from the θ schema.
- **R1** `pateda.rl.hybrid_ops.OperatorHybridEnv` (guided HC, de-duplication, partial-sampling heads and
  fractions, masking kept) and `HybridPPO(spec=...)` (`HybridSpec`; `HybridPPO.load`). **R2** `EDAEnv(eval_budget=,
  unique_evals=)`, reward `"aocc_evals"` (`aocc_from_fitness_log`), `dup_rate` descriptor
  (`HybridFactoredEDAEnv(eval_descriptors=True)`). **R3** `pateda.rl.suite` (Trap5, StepTrap7, HIFF, Ising, NK,
  QUBO, POD with domain randomisation and held-out sizes / instances; re-exported from `rl.problems`).
  **R4** `rl.preference` (`with_preference`, `lambda_sweep`, `pareto_front`). **R5** `rl.action_log`
  (`ActionLogEnv`, `action_frequencies`, `operator_usage`). **R6** `GrammarEDAEnv(theta_head=True)` shares the
  θ schema of the grammar (`decode_theta`, `THETA_HEAD_NAMES`).

### Known limitations
- `GuidedHC`, `NoveltyMutation` and `ArchiveLearning` assume binary, single-objective problems.
- `OperatorHybridEnv`'s partial sampling is model-agnostic (random positions of the parent are resampled),
  not the clique-based partial sampling of the junction-tree samplers (use `SampleJTPartial` there).
- A soft evaluation cap: an episode with `eval_budget` finishes the generation in progress; the AOCC reward
  truncates the curve at the budget.
- A `Substructural` local search cannot read a mixture-of-trees model (the pipeline is infeasible, as for
  any incompatible pair).
- `DiscreteSimulatedAnnealing` (`DiscreteSA` terminal) now supports `subset_fraction`, `evaluation_budget`,
  `accepts_rng`, and in-place O(1) neighbor generation (~0.03 s on `n=16`, 3 generations vs ~40 s previously).
- `LearnTreeModelM`, `LearnMixtureTrees`, `LearnPBIL`, and `LearnMNFDA` now honour the run/env `rng`
  (`accepts_rng = True`), making `pateda.rl.factored_selftest` gate 7c deterministic across all models.

## [0.6.0] - Phase 2 (v0.6.0) audit round

### Fixed (found by the Phase 2 audit)
- **Models and learners**: `numpy` Clayton / Frank copulas rewritten for numerical stability (log-space Clayton,
  `|theta| <= 30` Frank, non-finite log-likelihoods filtered) and `select_families=False` honoured by `dvine`;
  `LFDABICScoringMethod` penalised the number of parents instead of the number of CPD parameters
  (`(r - 1) * prod(parent cards)`) and overflowed for large parent cardinalities; `LearnHBOA(incremental_dg=True)`
  warm-started with a dense tabular BIC instead of the CSI decision-tree / graph scorers; sparse MK-EDA double-counted
  the first variable and `SampleMarkovChainForward` ignored sparse models; the chordal Kikuchi sampler now does an exact
  upward sum-product pass (matches `k(x)/Z` for both priors) and `is_chordal_decomposition` requires full variable
  coverage; `import warnings` was inside a docstring in `algorithms/continuous.py`; input validation in DTSL, GMRF
  (constant columns, singular covariances), Student-t, RBM, overlapping AP, CMA-ES and CGA.
- **Restarts and constraints**: restart strategies now implement `reset_all()` (no state leaking between runs),
  `BIPOPRestart` cannot overflow `factor ** n_large`, `EDA.run` applies the repairing component to restarted
  populations, evaluates the regenerated population before replacing the old one (a `BudgetExhausted` discards the
  unapplied config delta) and supports callable attribute steppers; non-binary CUMDA / CFDA edge cases (`n_ones`
  range, weighted bias clipping, scalar cardinality, `multivalued` metadata).
- **RL and autoconfig**: `beta` is active only for Boltzmann weighting, PBIL's continuous alpha is capped at 1, TreeEDA
  honours `alpha < 1`, `best_improve` no longer double-counts, `best_age` is distinct from `stagnation`,
  `EDAEnv.reset(seed=...)` reseeds the instance sampler, `RLAutoConfigurator.configure(train=True)` calls
  `train_agent` correctly, `GrammarActionSpace.from_terminals` validates its input, `LinUCBPolicy` rejects non-finite
  rewards, and importing `pateda.rl.eval_policies` / `eval_bench` has no side effects.
- **Benchmarks and knowledge extraction**: `dixon_price_optimum` overflow for n >= 1024, an infinite loop in
  `greedy_shortest_path_cost` on disconnected coupling graphs, stricter `validate_route`, transposed potentials in
  `from_contact_potentials`, `vine_tail_dependence` reading the right model slot and honouring truncation, the Newman
  spectral generalised-modularity diagonal and vertex-move gain, canonical undirected edges in `extract_substructures`.
- New public exports: `IPOPRestart`, `BIPOPRestart`, `BasinRepulsionRestart`, `BanditAutoConfigurator`,
  `BayesianAutoConfigurator`; circuit helpers (`berkeley_b_gate`, `named_state`, ...) from `discrete_non_binary.problems`.

### Known gaps (not fixed; decide before tagging 0.6.0)
- The treewidth guard (`max_treewidth`) is a post-hoc repair, not the inline running-elimination guard of roadmap §3.3,
  and the plug-and-play wrappers (`EBNA`, `BOA`, `LFDA`, `HBOA`, `SARTRE_EDA`) do not forward `mi_top_k` /
  `max_treewidth` / `score` / `incremental_dg` (only the `Learn*` classes accept them).
- `pateda.rl` ships its research training / evaluation scripts and a stale `README.md` in the wheel;
  `GrammarEDAEnv` has no trainer; `HybridPPO` / `FactoredPPO` have `save()` but no `load()`.
- `inference.model_logprob` does not handle `StudentTEDA` models; multi-valued CFDA repairs activate entries uniformly
  (`value_probs` is not passed from the learned marginals); `LearnDTSL`, `LearnAffinityOverlapping`, `LearnStudentT`,
  `LearnRBM` and their samplers are not re-exported from `pateda.learning` / `pateda.sampling`; DTSL and AffEDA-
  Overlapping acceptance tests run at smaller scales than the roadmap's.
- `pyproject.toml` still lists `**/*.mat` in package data although no `.mat` file is shipped.
- Two tests are timing / RNG sensitive and can fail or stall occasionally: `test_gaussian_eda.py::
  TestGaussianEDAIntegration::test_comparison_univariate_vs_full` (seeded, but failed once in a parallel run and passes
  alone) and `test_autoconfig.py::test_pipeline_configurator_end_to_end` (unseeded meta-search can sample NOTEARS).

## [0.6.0] - Phase 2 (v0.6.0) round 2: benchmark problems, RL / autoconfig, restarts, constraints, knowledge extraction

### Added
- **Continuous toy functions**: `sum_of_powers`, `dixon_price` (+ `dixon_price_optimum`) and
  `styblinski_tang` (known optima to 1e-12; registered in `CONTINUOUS_FUNCTIONS`). `levy` and
  `zakharov` already existed.
- **`ContactGraphMRFProblem`** (`discrete_non_binary/problems/contact_graph_mrf.py`): data-free
  `E(x) = sum h_i(x_i) + sum J_ij(x_i, x_j)` on a contact graph with per-variable cardinalities,
  vectorised evaluation, `interaction_matrix` (for `TreeEDAR` / `MNFDAR` / `MNFDAGR` / `IntFDA`),
  exact enumeration for small instances and synthetic random / lattice generators. No Miyazawa-Jernigan
  or rotamer data is bundled; see `examples/10_benchmark_problems/external_data/`.
- **Qubit routing (Problem E)** (`qubit_routing.py`): layout + SWAP-sequence encoding with greedy
  front-layer decoding, CNOT-count or depth metrics, `validate_route`, coupling graphs (line, ring,
  grid, heavy-hex, bowtie/QX2/QX4, QX5, Q20 Tokyo; the fixed device edge lists are as commonly published
  in the layout-synthesis literature and should be verified against vendor documentation before use in
  a publication). No simulator dependency.
- **Circuit target catalog**: Berkeley B gate (`B`), `CCZ`, `Peres`, `MCX<n>` / `MCZ<n>`, and
  state-preparation targets `W<n>`, `Dicke<n>_<k>`, `VBS<n>` through `named_state` /
  `make_state_preparation_problem`.
- **`pateda.rl`** (optional extra `pip install "pateda[rl]"`: torch, gymnasium, ioh): the RL operator
  controller moved from `source_code_pateda/rl_eda` (all `rl_eda.*` imports became `pateda.rl.*`; the
  research scripts it used to import are replaced by the self-contained `pateda.rl._recipes`;
  `ioh` is imported lazily). `import pateda`, `pateda.autoconfig` and `pateda.rl` never import torch,
  gymnasium or ioh.
- **Auto-configurators**: `BanditAutoConfigurator` (disjoint LinUCB over search-state descriptors, dynamic,
  torch-free) and `BayesianAutoConfigurator` (Gaussian-process Bayesian optimisation with expected
  improvement over float / log / int / choice spaces, static, torch-free). `list_configurators()` is now
  `['bandit', 'bayesian', 'pipeline', 'rl']`; the `"rl"` entry points to
  `pateda.rl.autoconfig_adapter:RLAutoConfigurator` and reports `pip install 'pateda[rl]'` when missing.
- **Restarts**: `IPOPRestart`, `BIPOPRestart` (Hansen 2009 budget-balanced large/small regimes) and
  `BasinRepulsionRestart` (archive of converged optima, fresh samples drawn away from visited basins);
  `RestartStrategy.config_delta()` hook applied by `EDA.run` (new `pop_size`, component attribute
  overwrites; the changes are undone at the next `run()`); `StagnationRestart(reset_best_on_restart=...)`;
  restart regeneration now supports continuous problems (`(2, n)` bounds).
- **Multi-valued CUMDA / CFDA**: with cardinalities > 2, value 0 means "inactive" and the constraint fixes the
  number of non-zero entries; `LearnCUMDA`, `SampleCUMDA(Range)`, `LearnCFDA`, `SampleCFDA(Range|Weighted)`,
  `unitation_repairing(cardinality=, value_probs=)`, `SeedingUnitationConstraint` and the `CUMDA` / `CFDA`
  wrappers accept them. Binary behaviour is unchanged.
- **Knowledge extraction** (`network_extensions.py`): `edge_weight_matrix` (MI, Kendall |tau|, CPD strength
  as conditional MI), `directed_modularity` and `newman_spectral_communities` (Leicht-Newman spectral
  bisection + vertex-moving refinement), `clique_percolation_communities`, `tail_dependence_matrix`
  (empirical) and `vine_tail_dependence` (parametric, NumPy C-vine), and the MATEDA `ViewPCStruct`
  parallel-coordinate view (`select_edges_to_show`, `extract_substructures`, `view_pc_struct`,
  `plot_pc_struct`).
- **Examples**: `external_data/gnbg_external_example.py` (reads upstream GNBG `.mat` files, self-checks the
  stored optimum on all 24 instances), `external_data/contact_graph_mrf_external_example.py`,
  `quantum_routing/eda_qubit_routing.py`, `06_inference_and_sampling/ebna_pls_mpc_nk.py`,
  `ebna_multiobj_sat.py`, `07_knowledge_extraction_and_visualization/bn_structure_filtering.py`.

### Added (RL: roadmap §5.3 and §5.4)
- **Hybrid action space** (`pateda.rl.hybrid`, `hybrid_agent`): `HybridFactoredEDAEnv` with nine discrete heads
  (model, bn_learner, K, mpc, sel_type, sel_strength, weighting, elitism, **restart `off|soft|full`**) and a
  Box of four **continuous parameter heads** (selection ratio, smoothing alpha, weighting beta, MN-FDA
  threshold) decoded to physical ranges; inactive heads are ignored and reported (`info["inactive"]`).
  The restart head uses `pateda.restart` regeneration (`soft` keeps half of the incumbent's loci, `full`
  none; both keep the incumbent) and costs `pop_size` evaluations: the episode also ends when the nominal
  budget `(budget + 1) * pop_size` is spent, so restarts are not free. Components failing at run time skip
  the generation and are penalised (`-0.5`) instead of raising. `HybridPPO` trains it (categorical heads +
  Gaussian head; continuous dimensions that do not influence the generation get no policy gradient).
- **Budget- and history-aware descriptors**: `compute_descriptors(..., extended=True)` appends
  `evals_left`, `gens_since_restart`, `restarts`, `improve_ema`, `best_age` (19 features,
  `N_DESCRIPTORS_EXT`); the 14 base descriptors and `N_DESCRIPTORS` are unchanged, so trained policies keep
  their observation size.
- **Grammar alignment** (`pateda.rl.grammar_align`, `grammar_env`): `is_derivable` (checks a terminal list
  against `pateda.pipelines.grammar.RULES`), `action_to_terminals` / `terminals_to_action` (factored space <->
  grammar), `compatible_samplers` / `compatible_modops` derived from the productions,
  `rl_only_extensions()` (what the grammar cannot express: K, mpc, weighting, ratio/strength, smoothing, `best`
  elitism, mixtures of trees) and `GrammarActionSpace`, a `MultiDiscrete` space whose heads are the grammar's
  non-terminals; every action is sanitised into a derivable pipeline and assembled with the grammar's own
  builders (`GrammarEDAEnv`). `python -m pateda.rl.hybrid_selftest` checks the new pieces.
- **Fix (also affects the existing factored / menu environments)**: `EDAEnv` now passes its generator to
  learners that declare `accepts_rng` (the Tree family), as `EDA.run` does; before, `TreeEDA` episodes were not
  reproducible under a seed. `TreeEDAM` and `MoT` (mixture of trees) still draw from NumPy's global generator
  inside their learners, so episodes using them remain non-reproducible.
- Caveat: in `GrammarActionSpace` every grammar learner runs on binary problems, but `LearnBINOTEARS` and
  `LearnHBINOTEARS` need more than 25 s for one generation at n=16 / pop 40, which makes them impractical for
  RL training (a per-step time penalty, `time_limit` / `time_coef` of `EDAEnv`, discourages them).
- NOT validated: the performance of policies trained in the hybrid / grammar spaces (only short smoke
  trainings were run); the earlier trained factored policies are unaffected (nothing in the old spaces
  changed).

### Changed / caveats
- **CFDA sampling is now reproducible** under `random_seed`: the unitation repair previously drew from an
  unseeded generator; the EDA's generator is now passed through. Seeded CFDA runs of earlier releases cannot
  be reproduced bit-for-bit.
- `LearnCUMDA` / `LearnCFDA` / the samplers no longer raise for non-binary cardinalities (they raise only for
  a variable with fewer than 2 values).
- `SampleKikuchi` exact-chordal plans cache only the structure (keyed on regions and cardinalities); table
  values are re-read at each call. `SparseConditionalTable.sample` coerces `parent_rows` to int32; the sparse
  Markov learner and the Student-t / NumPy-vine learners validate their inputs (range, finiteness, size).
- IPOP / BIPOP default to `keep_best=False` and a per-run stagnation trigger (independent restarts) and cap the
  population at 65536 (`max_pop_size=None` removes the cap; doubling is exponential). The EDA raises a clear
  error if the sampler does not honour `n_samples` after a population-size change.
- IPOP is not budget-matched: it spends more evaluations than a fixed-population run by design.
- `pateda.rl` and its self-tests run from a plain install (`python -m pateda.rl.selftest`), but the research
  training scripts (`train`, `train_factored`, `eval_*`) write to `results/rl_eda` in the current directory.
- NOT done in this round (deferred): `stable-baselines3` is not in the `rl` extra because `pateda.rl` has its own PPO; offline 3D HP and ESA SAGA
  spacecraft problems (§6.3.3, pending licence verification); supremacy-oriented components (§4.2, scheduled by
  `ROADMAP_FOR_Supremacy.md`).

## [0.6.0] - Phase 2 (v0.6.0) round 1: lightweight models and learners

### Added
- **`StudentTEDA`** (`learning/student_t.py`, `sampling/student_t.py`): heavy-tailed multivariate
  Student-t EDA fitted by EM (`dof` fixed or `"auto"` from a grid by maximum likelihood).
- **`CMAES`** (`algorithms/continuous.py`): pure-NumPy (mu/mu_w, lambda)-CMA-ES baseline with the
  same `run()` interface (maximisation, bounds clipped).
- **`CGA`** (compact genetic algorithm) and **`RBMEDA`** (pure-NumPy binary RBM, CD-k, warm-started
  weights, block-Gibbs sampling; no PyTorch) in `algorithms/discrete.py`.
- **GMRF-EDA options**: `weights_method="graphical_lasso_cv"` (|partial correlations| of a
  `GraphicalLassoCV` precision matrix) and `cov_estimator="ledoit_wolf"` (shrinkage covariance per
  clique), on `learn_gmrf_eda` and `GMRFEDA`.
- **Pure-NumPy C-vine fallback** (`learning/numpy_vine.py`): Gaussian / Clayton / Gumbel (rotations
  0, 180) / Frank / independence pair copulas (Kendall-tau inversion, log-likelihood family
  selection, greedy root ordering, truncation). `VineEDA` / `CVineEDA` / `RVineEDA` now run without
  `pyvinecopulib` (a warning explains the limits: no R-/D-vine search, no Joe / BB* / TLL families);
  `PATEDA_VINE_BACKEND=numpy` forces it. D-vine / auto requests fall back to the greedy C-vine.
- **`DTSLEDA` / `LearnDTSL`** (decision-tree Markov structure learning, Lowd & Davis 2014) on top of
  `bayes_nets.learn_markov_structure`; informative `RuntimeError` when `bayes_nets<0.2.2`
  (`pyproject.toml` now requires `bayes_nets>=0.2.2`). Output is a running-intersection forest
  (`FactorizedModel`) or a `MarkovNetworkModel`.
- **`AffEDAOverlapping` / `LearnAffinityOverlapping`** and
  `overlapping_ap.clusters_to_junction_forest` / `has_running_intersection`: overlapping-AP clusters
  are linked by a maximum-weight spanning forest with the running-intersection property enforced
  (validated on 400 random cluster sets).
- **BN-EDA scaling guards** (`learning/utils/bn_guards.py`): `mi_top_k` (top-K MI candidate parents)
  and `max_treewidth` (moral-graph treewidth <= k, certified by a min-fill bound; arcs of the
  widest bag are removed lowest-MI first and the CPDs re-fitted) on `LearnEBNA`, `LearnBOA`,
  `LearnLFDA`, `LearnSARTRE`, `LearnBINOTEARS`; `LearnLFDA(score="bic_bits")` is the exact
  bit-form LFDA score `-M*H(B,D) - alpha*PA*log2(M)`; `LearnHBOA(incremental_dg=True)` warm-starts
  a `stable_hc` search from the previous generation's DAG after generation 0.
- **Sparse high-cardinality `MK-EDA`**: `LearnMarkovChain(sparse=True|"auto")` /
  `MKEDA(sparse=...)` store only observed parent contexts (`SparseConditionalTable`) and back off
  to the smoothed marginal for unseen contexts; peak memory 3.6 MB for k=10, r=1802, N=250.
- **Kikuchi chordal fast path**: `is_chordal_decomposition` (maximum-cardinality-search test, checked
  against networkx) and `SampleKikuchi(exact_if_chordal=True)` / `MNEDA(exact_if_chordal=True)`:
  exact junction-tree ancestral sampling when the regions are chordal, Gibbs otherwise.

### Changed / caveats
- Sparse `MK-EDA` uses lower-order conditionals for the first k variables (no joint table over the
  first k+1) and its back-off prior mass is `alpha * r` spread by the marginal; `MKEDA(sparse=False)`
  (default) is unchanged. MPC of a sparse chain raises `NotImplementedError`.
- The treewidth guard is a **post-hoc repair** of the learned DAG (not an inline check inside the
  greedy search), so it guarantees the bound but may remove arcs the search chose.
- `incremental_dg` warm-starts the *skeleton* (the decision graphs are re-fitted each generation);
  it does not update decision graphs in place.
- **GMRF-EDA similarity sign fixed** (behaviour change): the affinity-propagation step used
  `similarity = -(|w| + |w^T|)` for the regression weights, i.e. strongly dependent variables were
  treated as the *least* similar and clusters mixed independent blocks. It now uses `+(|w| + |w^T|)`
  in both weight modes (`strong_is_similar=True`, default). Pass `params['strong_is_similar']=False`
  to `learn_gmrf_eda` (or call `_cluster_variables_affinity_propagation(..., strong_is_similar=False)`)
  to reproduce results of releases <= 0.5.
- Not met: `DTSLEDA` and `AffEDAOverlapping` do not solve Trap-5 (n=50) / overlapping Trap-5 (n=41)
  with the sample sizes tried (DTSL: 47-49 of 50 at pop 3000, selection 0.3, versus 40 for
  MN-FDA; both overlapping and disjoint AP stay at the deceptive attractor 40/50 at pop 4000, the
  overlapping learner covering about twice as many true intra-block pairs).

## [0.6.0] - Phase 1b, fused local search and sampler ports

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

## [0.6.0] - Phase 1b, POM extensions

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

## [0.6.0] - Phase 1b, Adaptive Beta v2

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

## [0.6.0] - Phase 1b, Round B1 (P3EDA acceleration targets)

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
