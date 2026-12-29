# Examples reorganization — change log

Date: 2026-12-29. A backup of the previous `examples/` tree (and of `tests/test_run_eda_search.py`) is in
`../../examples_backup_before_reorg_2026-12-29.tar.gz` (relative to the repository root).

## 1. Bugs fixed in the examples

| Example | Problem | Fix |
|---|---|---|
| `01_getting_started/discrete_eda_examples.py` | Written against a non-existent API (`LearnUMDA(n_vars=...)`, `learn(pop, fit)`, `SampleFDA(model=...)`): crashed immediately | Rewritten calls to the real `learn(gen, n_vars, cardinality, pop, fit)` / `sample(n_vars, model, cardinality)` signatures |
| `06_inference_and_sampling/example_map_sampling.py` | Fitness functions assumed a 2-D population but the EDA evaluates one individual (`AxisError`); the "Gibbs" baseline used an MN-FDA model that `SampleGibbs` cannot consume; `return_factorized=False` produced a model whose structure is not a clique list | Per-individual fitness functions; Gibbs baseline now uses `LearnMOA`; default factorized MN-FDA models |
| `02_.../markov_chains_and_mixtures/test_mteda.py` | Wrappers called deceptive functions with 2-D arrays (they take one individual and silently sum a matrix); wrong optimum for k-deceptive (6.0 instead of 18.0) | Per-individual wrappers, `decep3(..., overlap=False)`, correct optimum |
| `07_.../analysis_model_structure_visualization.py` | Never enabled model caching (`cache.models` empty), so no structure was ever analysed; hand-rolled adjacency conversion | `run(cache_config=CacheConfig(cache_models=True))`, library `model_to_adjacency`, plots take the `Statistics` object, sensible population / generations / thresholds |
| `11_cli_tools/discrete_EDA.py`, `discrete_EDA_RW.py` | Neural modules imported from `pateda.*` (moved to `pateda_nn`); missing `import sys` / `import os`; `_RW` looked for instance files in `examples/../functions` (does not exist) | Imports from `pateda_nn.*`; added imports; instance directory resolved from `pateda.functions.__file__` |
| `02_.../bayesian_networks/lfda_bic_weight.py` | Undefined precision printed as `nan%` | Printed as `n/a` |
| `02_.../affinity_factorizations/*.py` | Hundreds of identical scikit-learn warnings per run | One targeted `warnings.filterwarnings` with an explanatory comment |
| `umda_contiguous_block.py`, `test_mteda.py`, `mnfda_*.py`, `autoconfig_unified.py` | `sys.path` hacks that depended on the old folder depth or on the current directory | Paths computed from `__file__` for the new layout |
| `network_crossover_demo.py`, `substructural_search_demo.py`, `grammar_problem_specific_components.py` | Imported the sibling module `structure_problems` | Helper moved to `examples/_common/`, import path set explicitly |

## 2. Bugs fixed in the library (found while fixing the examples)

* `GMRFEDA` / `GaussianNetworkEDA`: `run()` never filled the returned cache, so the knowledge-extraction workflow of User Guide Sec. 9.4 could not be applied to it. `run()` now accepts `cache_models=True` and `cache_config=CacheConfig(...)` (as the vine-copula classes and the discrete classes do).
* `GMRFEDA`: results were not reproducible for a fixed `random_seed` (the sampler was not given the algorithm's generator). Fixed; regression tests in `tests/test_gmrf_eda_cache_and_seed.py`.

## 3. Findings not changed (need a decision)

* `LearnMNFDA(return_factorized=False)` returns a `MarkovNetworkModel` whose `structure` is still in the FDA row format `[n_overlap, n_new, ...]`, so `SampleInsertMAP` / `MAPInference` / `SampleGibbs` misread it. The example now avoids this option; the learner should either convert the structure to a clique list or drop the option.
* `pateda.seeding.BiasInit` takes a single global probability (`seed(..., p=0.8)`); User Guide v4 Sec. 10.3 shows `BiasInit(probs=...)`, which does not exist. Fixed in `paper/pateda_user_guide_v5.tex` (now documents `ProbabilisticInit`); v4 is left untouched.
* The `rl` auto-configurator registered in `pateda.autoconfig` imports a top-level `rl_eda` package that is not part of this repository (`source_code_pateda/rl_eda` only), so `autoconfig_unified.py` runs without the RL branch unless `rl_eda` is on the path.

## 4. New examples (cover features of the User Guide that had no example)

| Script | Features |
|---|---|
| `04_multi_objective/pareto_archive_and_tracker.py` | `NonDominatedSelection`, `ParetoArchive`, `MultiObjectiveTracker`, `hypervolume` (LOTZ) |
| `05_components/replacement_and_niching/niching_twomax.py` | `RestrictedTournamentReplacement`, `DeterministicCrowdingReplacement`, mixture of trees (TwoMax) |
| `05_components/restarts_and_budget/stopping_conditions.py` | `MaxGenerationsOrOptimum`, `MaxEvaluations`, `NoImprovement`, `PopulationConvergence`, `CompositeStop` |
| `06_inference_and_sampling/kmpc_exact_inference.py` | `compute_kmpc` for univariate / tree / Bayesian-network models, verified against brute force |
| `07_.../dependency_and_selection_analysis.py` | `compute_correlation_matrix`, response to selection, amount of selection, realized heritability |
| `07_.../network_measures_and_plots.py` | edge-frequency matrix, network snapshots, degree distribution, measure evolution |
| `07_.../gaussian_network_analysis.py` | `gaussian_network_evolution`, precision heat-map, partial-correlation network |
| `07_.../vine_copula_analysis.py` | `analyze_vine`, first tree, family composition, tau by tree, vine evolution |
| `08_prior_knowledge_and_constraints/fixed_factorization_fda.py` | `FDA` with fixed cliques (Sec. 10.1) |
| `08_.../interaction_matrix_restricted_edas.py` | `TreeEDAR`, `MNFDAR` with interaction matrices (Sec. 10.2) |
| `08_.../biased_initialization.py` | `BiasInit`, `ProbabilisticInit`, `seeding_params` (Sec. 10.3) |
| `08_.../transfer_learning_structure.py` | `TransferredStructure`, `warm_start_population`, `SeedThisPop` (Sec. 9.5) |
| `09_pipelines_and_autoconfig/model_operators_modmod_modconv.py` | `prune_factorized`, `tree_to_forest`, `tree_to_malign`, `bn_to_factorized` |

## 5. Features still without an example

`LearnSARTRE` / `LearnHSARTRE` / `LearnBINOTEARS` / `LearnHBINOTEARS` / `LearnPCBN` (new Bayesian-network learners), `LearnMNEDAG`,
`SampleFDAWithMPC`, `ClusteringReplacement`, the two-point / block / transposition crossovers, `GreedySearch`, `ModifiedLearning`.
Permutation and neural EDAs are covered by the companion packages.

## 6. Old path -> new path

| Old | New |
|---|---|
| `examples/additive_decomposable_examples.py` | `examples/10_benchmark_problems/additive_decomposable/additive_decomposable_examples.py` |
| `examples/affinity_comparison_trap.py` | `examples/02_discrete_single_objective/affinity_factorizations/affinity_comparison_trap.py` |
| `examples/affinity_eda_deceptive.py` | `examples/02_discrete_single_objective/affinity_factorizations/affinity_eda_deceptive.py` |
| `examples/affinity_elim_eda_ising.py` | `examples/02_discrete_single_objective/affinity_factorizations/affinity_elim_eda_ising.py` |
| `examples/analysis_model_structure_visualization.py` | `examples/07_knowledge_extraction_and_visualization/analysis_model_structure_visualization.py` |
| `examples/autoconfig_unified.py` | `examples/09_pipelines_and_autoconfig/autoconfig_unified.py` |
| `examples/bayesian_tree_ising_kmap.py` | `examples/06_inference_and_sampling/bayesian_tree_ising_kmap.py` |
| `examples/bayesian_tree_ising_mpe.py` | `examples/06_inference_and_sampling/bayesian_tree_ising_mpe.py` |
| `examples/bmda_onemax.py` | `examples/02_discrete_single_objective/trees_and_forests/bmda_onemax.py` |
| `examples/bn_eda_bayes_nets_demo.py` | `examples/02_discrete_single_objective/bayesian_networks/bn_eda_bayes_nets_demo.py` |
| `examples/braid_icosahedral_benchmark.py` | `examples/10_benchmark_problems/quantum_braid/braid_icosahedral_benchmark.py` |
| `examples/cfda_onemaxblock.py` | `examples/02_discrete_single_objective/univariate_and_constrained/cfda_onemaxblock.py` |
| `examples/comprehensive_eda_comparison.py` | `examples/01_getting_started/comprehensive_eda_comparison.py` |
| `examples/continuous_memetic_eda.py` | `examples/05_components/local_search/continuous_memetic_eda.py` |
| `examples/cumda_posfunction.py` | `examples/02_discrete_single_objective/univariate_and_constrained/cumda_posfunction.py` |
| `examples/default_eda_nk_landscape.py` | `examples/01_getting_started/default_eda_nk_landscape.py` |
| `examples/default_eda_trap.py` | `examples/01_getting_started/default_eda_trap.py` |
| `examples/discrete_EDA.py` | `examples/11_cli_tools/discrete_EDA.py` |
| `examples/discrete_EDA_RW.py` | `examples/11_cli_tools/discrete_EDA_RW.py` |
| `examples/discrete_eda_examples.py` | `examples/01_getting_started/discrete_eda_examples.py` |
| `examples/ebna_deceptive.py` | `examples/02_discrete_single_objective/bayesian_networks/ebna_deceptive.py` |
| `examples/ebna_nk_landscape.py` | `examples/02_discrete_single_objective/bayesian_networks/ebna_nk_landscape.py` |
| `examples/eda_braid_benchmark.py` | `examples/10_benchmark_problems/quantum_braid/eda_braid_benchmark.py` |
| `examples/eda_braid_icosahedral.py` | `examples/10_benchmark_problems/quantum_braid/eda_braid_icosahedral.py` |
| `examples/eda_evaluation_budget.py` | `examples/05_components/restarts_and_budget/eda_evaluation_budget.py` |
| `examples/eda_graph_binary_problems.py` | `examples/10_benchmark_problems/graph_problems/eda_graph_binary_problems.py` |
| `examples/eda_multiobjective_instances.py` | `examples/04_multi_objective/eda_multiobjective_instances.py` |
| `examples/eda_pipeline_grammar_demo.py` | `examples/09_pipelines_and_autoconfig/eda_pipeline_grammar_demo.py` |
| `examples/eda_restart_deceptive.py` | `examples/05_components/restarts_and_budget/eda_restart_deceptive.py` |
| `examples/example_map_sampling.py` | `examples/06_inference_and_sampling/example_map_sampling.py` |
| `examples/example_markov_edas.py` | `examples/02_discrete_single_objective/markov_networks/example_markov_edas.py` |
| `examples/excluded_examples/` | `examples/_excluded_neural_examples/` |
| `examples/gaussian_eda_examples.py` | `examples/03_continuous_single_objective/gaussian_models/gaussian_eda_examples.py` |
| `examples/gaussian_full_rastrigin.py` | `examples/03_continuous_single_objective/gaussian_models/gaussian_full_rastrigin.py` |
| `examples/gaussian_network_ackley.py` | `examples/03_continuous_single_objective/gaussian_models/gaussian_network_ackley.py` |
| `examples/gaussian_umda_sphere.py` | `examples/01_getting_started/gaussian_umda_sphere.py` |
| `examples/gene_invariant_eda_demo.py` | `examples/05_components/gene_invariance/gene_invariant_eda_demo.py` |
| `examples/generate_all_datasets.sh` | `examples/11_cli_tools/generate_all_datasets.sh` |
| `examples/grammar_problem_specific_components.py` | `examples/09_pipelines_and_autoconfig/grammar_problem_specific_components.py` |
| `examples/hboa_hierarchical.py` | `examples/02_discrete_single_objective/bayesian_networks/hboa_hierarchical.py` |
| `examples/int_fda_integer_deceptive.py` | `examples/02_discrete_single_objective/high_cardinality/int_fda_integer_deceptive.py` |
| `examples/jt_vs_original_bn_eda.py` | `examples/02_discrete_single_objective/bayesian_networks/jt_vs_original_bn_eda.py` |
| `examples/lfda_bic_weight.py` | `examples/02_discrete_single_objective/bayesian_networks/lfda_bic_weight.py` |
| `examples/local_search_eda_comparison.py` | `examples/05_components/local_search/local_search_eda_comparison.py` |
| `examples/markov_chain_hp_protein.py` | `examples/02_discrete_single_objective/markov_chains_and_mixtures/markov_chain_hp_protein.py` |
| `examples/markov_eda_example.py` | `examples/02_discrete_single_objective/markov_chains_and_mixtures/markov_eda_example.py` |
| `examples/mixture_gaussian_rosenbrock.py` | `examples/03_continuous_single_objective/gaussian_models/mixture_gaussian_rosenbrock.py` |
| `examples/mixture_trees_eda_example.py` | `examples/02_discrete_single_objective/markov_chains_and_mixtures/mixture_trees_eda_example.py` |
| `examples/mnfda_clique_size_control.py` | `examples/12_research_studies/mn_fda/mnfda_clique_size_control.py` |
| `examples/mnfda_cython_audit.py` | `examples/12_research_studies/mn_fda/mnfda_cython_audit.py` |
| `examples/mnfda_deceptive615_experiment.py` | `examples/12_research_studies/mn_fda/mnfda_deceptive615_experiment.py` |
| `examples/mnfda_order1_ci_benchmark.py` | `examples/12_research_studies/mn_fda/mnfda_order1_ci_benchmark.py` |
| `examples/mnkikuchi_deceptive.py` | `examples/02_discrete_single_objective/markov_networks/mnkikuchi_deceptive.py` |
| `examples/moa_deceptive3.py` | `examples/02_discrete_single_objective/markov_networks/moa_deceptive3.py` |
| `examples/mpc_markov_and_mixture.py` | `examples/06_inference_and_sampling/mpc_markov_and_mixture.py` |
| `examples/multiobjective_approaches_demo.py` | `examples/04_multi_objective/multiobjective_approaches_demo.py` |
| `examples/multiobjective_variants_comparison.py` | `examples/04_multi_objective/multiobjective_variants_comparison.py` |
| `examples/network_crossover_demo.py` | `examples/05_components/structure_exploitation/network_crossover_demo.py` |
| `examples/new_crossover_mutation_demo.py` | `examples/05_components/crossover_and_mutation/new_crossover_mutation_demo.py` |
| `examples/new_objective_functions_demo.py` | `examples/10_benchmark_problems/additive_decomposable/new_objective_functions_demo.py` |
| `examples/pada_polytree.py` | `examples/02_discrete_single_objective/bayesian_networks/pada_polytree.py` |
| `examples/pipeline_meta_optimizer_demo.py` | `examples/09_pipelines_and_autoconfig/pipeline_meta_optimizer_demo.py` |
| `examples/pipeline_search_ubqp100.py` | `examples/09_pipelines_and_autoconfig/pipeline_search_ubqp100.py` |
| `examples/pipeline_search_ubqp250.py` | `examples/09_pipelines_and_autoconfig/pipeline_search_ubqp250.py` |
| `examples/regularized_markov_hp.py` | `examples/02_discrete_single_objective/markov_chains_and_mixtures/regularized_markov_hp.py` |
| `examples/run_eda_search.py` | `examples/11_cli_tools/run_eda_search.py` |
| `examples/run_mo_eda.py` | `examples/11_cli_tools/run_mo_eda.py` |
| `examples/selection_comparison.py` | `examples/05_components/selection/selection_comparison.py` |
| `examples/structure_problems.py` | `examples/_common/structure_problems.py` |
| `examples/substructural_search_demo.py` | `examples/05_components/structure_exploitation/substructural_search_demo.py` |
| `examples/test_additive_decomposable_eda.py` | `examples/10_benchmark_problems/additive_decomposable/test_additive_decomposable_eda.py` |
| `examples/test_mteda.py` | `examples/02_discrete_single_objective/markov_chains_and_mixtures/test_mteda.py` |
| `examples/tree_eda_deceptive.py` | `examples/02_discrete_single_objective/trees_and_forests/tree_eda_deceptive.py` |
| `examples/tree_eda_hp_protein.py` | `examples/02_discrete_single_objective/trees_and_forests/tree_eda_hp_protein.py` |
| `examples/tree_eda_ising.py` | `examples/02_discrete_single_objective/trees_and_forests/tree_eda_ising.py` |
| `examples/tree_eda_m_demo.py` | `examples/02_discrete_single_objective/trees_and_forests/tree_eda_m_demo.py` |
| `examples/tree_eda_ubqp.py` | `examples/04_multi_objective/tree_eda_ubqp.py` |
| `examples/umda_contiguous_block.py` | `examples/02_discrete_single_objective/univariate_and_constrained/umda_contiguous_block.py` |
| `examples/umda_onemax.py` | `examples/01_getting_started/umda_onemax.py` |
| `examples/umda_sat.py` | `examples/04_multi_objective/umda_sat.py` |
| `examples/vine_copula_learning.py` | `examples/03_continuous_single_objective/copulas/vine_copula_learning.py` |
