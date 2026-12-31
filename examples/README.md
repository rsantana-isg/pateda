# pateda examples

Runnable scripts organized to follow the sections of the *pateda User Guide*. Run any script from the repository root, e.g.

```bash
pip install -e .            # or set PYTHONPATH=src
python3 examples/01_getting_started/umda_onemax.py
```

Scripts that write figures take an optional output directory as their last argument. Runtimes below were measured on a 16-core workstation with several scripts running in parallel, so they are upper bounds: **fast** < 30 s, **medium** 30 s – 2.5 min, **long** > 2.5 min, **very long** > 15 min (cluster-scale studies; run them with the optional arguments to shrink them). New examples were timed individually and are all fast.

Examples under `10_benchmark_problems/external_data/` need data that pateda does not redistribute (see each docstring for the source and licence). Neural-network EDAs (VAE, GAN, DbD, ...) and permutation EDAs live in the companion packages `pateda_nn` and `perm_pateda`; `11_cli_tools/discrete_EDA*.py` need `pateda_nn` installed. `_excluded_neural_examples/` holds two launch scripts that belong to `pateda_nn` and are kept only for reference. `_common/` contains helpers shared by a few examples.


## `01_getting_started` — Getting started (User Guide §3–4)

Defining and running an EDA; plug-and-play classes; quick comparisons.

| Script | What it shows | Runtime |
|---|---|---|
| `comprehensive_eda_comparison.py` | Comprehensive EDA Algorithm Comparison | long |
| `default_eda_nk_landscape.py` | Default EDA for NK Random Landscape | fast |
| `default_eda_trap.py` | Default EDA for Trap Function | fast |
| `discrete_eda_examples.py` | Examples demonstrating discrete EDAs for combinatorial optimization. | fast |
| `gaussian_umda_sphere.py` | Gaussian UMDA Example: Sphere Function | fast |
| `umda_onemax.py` | UMDA for OneMax problem | fast |

## `02_discrete_single_objective` — Discrete, single-objective EDAs (User Guide §5.3–5.10)

One sub-folder per family of probabilistic model.

| Script | What it shows | Runtime |
|---|---|---|
| `affinity_factorizations/affinity_comparison_trap.py` | Example: Comparing Standard and Elimination Affinity Factorization | fast |
| `affinity_factorizations/affinity_eda_deceptive.py` | Example: Affinity-based Factorization EDA on Deceptive Function | fast |
| `affinity_factorizations/affinity_elim_eda_ising.py` | Example: Affinity-based Factorization with Elimination on Ising Model | fast |
| `bayesian_networks/bn_eda_bayes_nets_demo.py` | Demo: Bayesian-network EDAs backed by the ``bayes_nets`` library. | fast |
| `bayesian_networks/ebna_deceptive.py` | EBNA for Deceptive Problems | fast |
| `bayesian_networks/ebna_nk_landscape.py` | EBNA (Estimation of Bayesian Network Algorithm) for NK Landscape | medium |
| `bayesian_networks/hboa_hierarchical.py` | hBOA on Hierarchical Problems — and how it differs from BOA | long |
| `bayesian_networks/jt_vs_original_bn_eda.py` | Original vs junction-tree (bounded-treewidth) BN-EDA — a side-by-side contrast. | fast |
| `bayesian_networks/lfda_bic_weight.py` | LFDA — Learning the Factorization, and Controlling How Much of It to Learn | fast |
| `bayesian_networks/pada_polytree.py` | PADA — Polytree Models on Ochoa's Polytree Functions | fast |
| `high_cardinality/int_fda_integer_deceptive.py` | Int_FDA on high-cardinality integer problems | medium |
| `markov_chains_and_mixtures/markov_chain_hp_protein.py` | Markov Chain FDA for HP Protein Folding | medium |
| `markov_chains_and_mixtures/markov_eda_example.py` | Example demonstrating k-order Markov EDA (MK-EDA) | fast |
| `markov_chains_and_mixtures/mixture_trees_eda_example.py` | Example demonstrating Mixture of Trees EDA (MT-EDA) | fast |
| `markov_chains_and_mixtures/regularized_markov_hp.py` | MkRg-EDA: regularized k-order Markov EDA on the HP protein folding problem | medium |
| `markov_chains_and_mixtures/test_mteda.py` | MT-EDA Test Script - Testing Mixture of Trees EDA Enhancements | fast |
| `markov_networks/example_markov_edas.py` | Examples of using MN-FDA, MN-FDAG, and MOA algorithms | medium |
| `markov_networks/mnkikuchi_deceptive.py` | MN-EDA (Kikuchi approximations) on a deceptive additively-decomposable function. | medium |
| `markov_networks/moa_deceptive3.py` | MOA (Markovianity Based Optimization Algorithm) for Deceptive3 Function | long |
| `trees_and_forests/bmda_onemax.py` | BMDA for OneMax problem | fast |
| `trees_and_forests/tree_eda_deceptive.py` | Tree EDA for Goldberg's Deceptive-3 Function | fast |
| `trees_and_forests/tree_eda_hp_protein.py` | Tree EDA for HP Protein Folding | medium |
| `trees_and_forests/tree_eda_ising.py` | Tree EDA for Ising Model | fast |
| `trees_and_forests/tree_eda_m_demo.py` | Tree-EDA-M: keeping only malign interactions | fast |
| `univariate_and_constrained/cfda_onemaxblock.py` | CFDA (Constraint FDA) for OneMaxBlock Function | fast |
| `univariate_and_constrained/cumda_posfunction.py` | CUMDA (Constraint UMDA) for Posfunction | fast |
| `univariate_and_constrained/umda_contiguous_block.py` | UMDA variant for Contiguous Block Problem | fast |

## `03_continuous_single_objective` — Continuous, single-objective EDAs (User Guide §5.11, §7.3)

Gaussian models and copulas.

| Script | What it shows | Runtime |
|---|---|---|
| `copulas/vine_copula_learning.py` | Vine-copula learning in pateda — structures and pair-copula families | fast |
| `gaussian_models/gaussian_eda_examples.py` | Examples demonstrating Gaussian-based EDAs for continuous optimization. | fast |
| `gaussian_models/gaussian_full_rastrigin.py` | Multivariate Gaussian EDA Example: Rastrigin Function | fast |
| `gaussian_models/gaussian_network_ackley.py` | Gaussian Bayesian Network EDA for Ackley Function | fast |
| `gaussian_models/mixture_gaussian_rosenbrock.py` | Mixture of Gaussians EDA Example: Rosenbrock Function | fast |

## `04_multi_objective` — Multi-objective EDAs (User Guide §8)

Pareto-based, indicator-based and decomposition-based EDAs; archives and indicators.

| Script | What it shows | Runtime |
|---|---|---|
| `eda_multiobjective_instances.py` | Compare UMDA, Tree-EDA and MK-EDA on the multi-objective instance families. | very long (> 15 min) |
| `multiobjective_approaches_demo.py` | Demonstration of the three multi-objective optimisation paradigms in pateda. | fast |
| `multiobjective_variants_comparison.py` | Compare multi-objective EDA paradigms on a shared bi-objective problem. | fast |
| `pareto_archive_and_tracker.py` | Pareto archive, non-dominated selection and hypervolume tracking (User Guide, Secs. 8.3-8.5) | fast |
| `tree_eda_ubqp.py` | Tree EDA for Multi-Objective uBQP Problem | long |
| `umda_sat.py` | UMDA for Multi-Objective SAT Problem | medium |

## `05_components` — EDA components (User Guide §6)

Selection, replacement/niching, restarts and budgets, local search, crossover/mutation, structure-guided operators.

| Script | What it shows | Runtime |
|---|---|---|
| `crossover_and_mutation/new_crossover_mutation_demo.py` | Demonstration of new crossover and mutation operators in pateda | fast |
| `gene_invariance/gene_invariant_eda_demo.py` | Demonstration of Gene-Invariant Seeding and Sampling in EDAs. | fast |
| `local_search/continuous_memetic_eda.py` | Continuous memetic EDA: combining a Gaussian EDA with SciPy local search. | fast |
| `local_search/local_search_eda_comparison.py` | Comparing EDA pipelines with different local-search components | fast |
| `replacement_and_niching/niching_twomax.py` | Niching replacement and multimodal EDAs (User Guide, Sec. 6.3) | fast |
| `restarts_and_budget/eda_evaluation_budget.py` | Running an EDA under a fixed evaluation budget (Problem P7). | fast |
| `restarts_and_budget/eda_restart_deceptive.py` | Restart-on-stagnation vs a no-restart baseline on a deceptive function (P4). | fast |
| `restarts_and_budget/stopping_conditions.py` | Stopping conditions: generations, optimum, budget, stagnation, convergence (User Guide, Sec. 6.4) | fast |
| `selection/selection_comparison.py` | Compare different selection methods on multiple benchmark functions | fast |
| `structure_exploitation/network_crossover_demo.py` | Network crossover — structure-guided recombination | medium |
| `structure_exploitation/substructural_search_demo.py` | Substructural neighborhood search — structure-guided local search | medium |

## `06_inference_and_sampling` — Model inference and model-guided sampling (User Guide §5.7)

MAP / k-MPC queries and MPC-based sampling.

| Script | What it shows | Runtime |
|---|---|---|
| `bayesian_tree_ising_kmap.py` | Bayesian Tree EDA with K-MAP Sampling for the Ising Model | very long (> 15 min) |
| `bayesian_tree_ising_mpe.py` | Bayesian Tree EDA with MPE Sampling for the Ising Model | fast |
| `example_map_sampling.py` | Example: MAP-based Sampling for Markov Network EDAs | medium |
| `kmpc_exact_inference.py` | Exact k most probable configurations (k-MPC) of a learned model (User Guide, Sec. 5.7) | fast |
| `ebna_pls_mpc_nk.py` | EBNA with probabilistic logic sampling vs PLS + most probable configuration on an NK landscape. Positional args: `SEED [N_VARS] [K] [POP] [N_GEN]` | fast |
| `ebna_multiobj_sat.py` | Multi-objective EBNA (non-dominated selection, Pareto elitism) on a two-formula 3-SAT problem; reports the front and hypervolume. Positional args: `SEED [N_VARS] [N_CLAUSES] [POP] [N_GEN]` | fast |
| `mpc_markov_and_mixture.py` | Most-probable configuration (MPC) for Markov-chain and mixture-of-trees models. | fast |

## `07_knowledge_extraction_and_visualization` — Knowledge extraction and visualization (User Guide §9)

Dependency analysis, response to selection, network measures, Gaussian and vine analysis.

| Script | What it shows | Runtime |
|---|---|---|
| `analysis_model_structure_visualization.py` | Model Structure Visualization and Analysis for EDAs | fast |
| `dependency_and_selection_analysis.py` | Dependency analysis and response to selection (User Guide, Secs. 9.1-9.2) | fast |
| `gaussian_network_analysis.py` | Analysing the models of a Gaussian-network EDA (User Guide, Sec. 9.4) | fast |
| `network_measures_and_plots.py` | Network measures and structure visualizations from one cached run (User Guide, Sec. 9.3) | fast |
| `vine_copula_analysis.py` | Analysing the regular-vine models of a copula EDA (User Guide, Sec. 9.4) | fast |
| `bn_structure_filtering.py` | Filtering the Bayesian-network structures learned over runs and generations by edge frequency, precision/recall against the true NK graph, ViewPCStruct parallel-coordinate figure. Positional args: `SEED [N_VARS] [K] [N_RUNS] [N_GEN] [MIN_COUNT] [OUTPUT_PDF]` | fast |

## `08_prior_knowledge_and_constraints` — Injecting a-priori knowledge and transfer (User Guide §9.5, §10)

Fixed factorizations, interaction matrices, biased initialization, transfer learning.

| Script | What it shows | Runtime |
|---|---|---|
| `biased_initialization.py` | Biased initialization: using a-priori knowledge to seed the population (User Guide, Sec. 10.3) | fast |
| `fixed_factorization_fda.py` | Fixed factorization: injecting the known problem structure into FDA (User Guide, Sec. 10.1) | fast |
| `interaction_matrix_restricted_edas.py` | A-priori interaction matrices: restricted Tree-EDA and MN-FDA (User Guide, Sec. 10.2) | fast |
| `transfer_learning_structure.py` | Transfer learning with EDAs: reusing structure and solutions from a source run (User Guide, Sec. 9.5) | fast |

## `09_pipelines_and_autoconfig` — Pipelines, grammar and auto-configuration (User Guide §12)

Model operators, the pipeline grammar, meta-optimization of pipelines.

| Script | What it shows | Runtime |
|---|---|---|
| `autoconfig_unified.py` | Unified automatic-configuration interface (Problem P10): pipeline meta-search, RL policy (needs `pateda[rl]`), contextual LinUCB bandit and Gaussian-process Bayesian optimisation of EDA hyper-parameters. | medium |
| `eda_pipeline_grammar_demo.py` | EDA pipeline grammar: feasibility and coverage | medium |
| `grammar_problem_specific_components.py` | Using the components the generic pipeline grammar does not cover | fast |
| `model_operators_modmod_modconv.py` | Model operators: transforming a learned model (User Guide, Sec. 12.1) | fast |
| `pipeline_meta_optimizer_demo.py` | Meta-optimizing EDA pipelines: the quality vs. time Pareto set | medium |
| `pipeline_search_ubqp100.py` | Pipeline search on a UBQP n=100 instance (multi-objective, parallel) | very long (> 15 min) |
| `pipeline_search_ubqp250.py` | Pipeline search on a UBQP n=250 instance (multi-objective, parallel) | very long (> 15 min) |

## `10_benchmark_problems` — Benchmark problems (User Guide §7)

Additively decomposable functions, graph problems, quantum braid benchmark, qubit routing, and external-data problems (GNBG, contact-graph MRF) whose data is *not* shipped with pateda.

| Script | What it shows | Runtime |
|---|---|---|
| `additive_decomposable/additive_decomposable_examples.py` | Additive Decomposable Functions Examples | medium |
| `additive_decomposable/new_objective_functions_demo.py` | Demonstration of optimizing newly added benchmark objective functions using EDAs. | fast |
| `additive_decomposable/test_additive_decomposable_eda.py` | Example: Testing Additive Decomposable Functions with Discrete EDAs | fast |
| `graph_problems/eda_graph_binary_problems.py` | Discrete EDAs on binary optimization problems defined on graphs. | fast |
| `quantum_braid/braid_icosahedral_benchmark.py` | Icosahedral braid benchmark. | medium |
| `quantum_braid/eda_braid_benchmark.py` | Run an EDA on the quantum-gate braid benchmark -- the same way Ising / MAX-SAT | fast |
| `quantum_braid/eda_braid_icosahedral.py` | Evaluate UMDA, Tree-EDA and MK-EDA on the icosahedral braid benchmark. | medium |
| `quantum_routing/eda_qubit_routing.py` | Qubit routing (layout synthesis, Problem E): initial placement + SWAP sequence on a device coupling graph, validated route. Positional args: `SEED [DEVICE] [N_LOGICAL] [N_GATES] [ALGORITHM] [POP] [N_GEN] [METRIC]` | fast |
| `external_data/gnbg_external_example.py` | Continuous EDAs on GNBG instances read from the upstream `.mat` files (not bundled); self-checks the stored optimum. Positional args: `SEED INSTANCE GNBG_DIR [ALGORITHM] [POP] [N_GEN]` | fast (needs the data) |
| `external_data/contact_graph_mrf_external_example.py` | Contact-graph MRF (protein-style energies) with user-supplied potentials / contact map; synthetic lattice if none is given. Positional args: `SEED ALGORITHM [POTENTIAL CONTACTS] [POP] [N_GEN]` | fast |

## `11_cli_tools` — Command-line tools (User Guide §2.3)

Positional-argument runners for cluster use (SLURM-friendly).

| Script | What it shows | Runtime |
|---|---|---|
| `discrete_EDA.py` | Discrete EDA - Unified Command-Line Interface for EDA Variants | CLI (needs arguments) |
| `discrete_EDA_RW.py` | Discrete EDA - Real-World Combinatorial Problems | CLI (needs arguments) |
| `generate_all_datasets.sh` | Generate datasets for every problem/size with run_eda_search.py (parallel, idempotent). | CLI (needs arguments) |
| `run_eda_search.py` | Run EDA Search - Problem Exploration with Structure and Sample File Output | CLI (needs arguments) |
| `run_mo_eda.py` | Single-experiment runner for multi-objective EDAs (cluster-friendly). | CLI (needs arguments) |

## `12_research_studies` — Research studies (User Guide —)

Longer experiments that accompany papers (MN-FDA structure learning).

| Script | What it shows | Runtime |
|---|---|---|
| `mn_fda/mnfda_clique_size_control.py` | Control: is order-1's trap5 gain from higher-order detection, or just from | medium |
| `mn_fda/mnfda_cython_audit.py` | Cython-support + single-generation timing audit for MN-FDA variants. | medium |
| `mn_fda/mnfda_deceptive615_experiment.py` | Compare MN-FDA variants on deceptive3, n=615, N=10*n, 30 generations, with a | medium |
| `mn_fda/mnfda_order1_ci_benchmark.py` | Benchmark: MN-FDA order-0 vs order-1 (PC-style CI-pruned) parent restriction. | fast |

## Where to look next

* `CHANGES_REORGANIZATION.md` — old → new paths, bugs fixed, new examples, and features that still have no example.
* `../paper/pateda_user_guide_v5.tex` — the user guide that this layout follows.
* Tests: `tests/test_examples_smoke.py` runs the fast examples from this layout.

