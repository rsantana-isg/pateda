# pateda — Task Plan for Extension & Enhancement

This document organizes the 17 problems described in `docs/List_PROBLEMS_pateda.txt` into:

1. **A recommended execution order** (grouped in waves respecting dependencies).
2. **An agent assignment** — `Opus 4.8` (advanced: research, core-loop changes, from-paper algorithm implementation) vs `Sonnet 4.5` (well-scoped module additions, testing, mechanical reorganization).
3. **A ready-to-use prompt** for each problem.

Problem IDs (`P1`…`P17`) follow the order in which they appear in the source document. The **Order** column below is the recommended solving order.

---

## Summary table

| Order | ID | Short title | Module(s) touched | Agent | Depends on |
|:---:|:---:|---|---|:---:|:---:|
| 1 | P1 | Rename JT-based BN-EDAs; recover original LFDA/BOA/EBNA | `learning/`, `sampling/`, `algorithms/` | **Opus** | — |
| 2 | P7 | Budget-of-evaluations stop condition | `stop_conditions/`, `core/eda.py`, `local_optimization/` | **Opus** | — |
| 3 | P2 | New crossover & mutation operators | `crossover/`, `mutation/`, `learning/`, `sampling/` | **Sonnet** | — |
| 4 | P6 | Exhaustive testing of stopping conditions | `stop_conditions/`, `tests/` | **Sonnet** | P7 |
| 5 | P3 | New objective functions from papers | `functions/discrete_binary/…` | **Sonnet** | — |
| 6 | P15 | Gene-invariant seeding + EDA variant | `seeding/`, `sampling/` | **Sonnet** | — |
| 7 | P14 | SDS adaptive annealing (Boltzmann) selection | `selection/` | **Sonnet** | — |
| 8 | P17 | Model-less EDA with local optimizer + cluster script | `algorithms/`, `local_optimization/`, `slurm/` | **Sonnet** | P7 |
| 9 | P12 | CacheConfig review & memory safeguards | `core/components.py`, `core/eda.py` | **Opus** | — |
| 10 | P13 | Extend Most-Probable-Configuration to more models | `inference/`, `sampling/`, `learning/` | **Opus** | — |
| 11 | P10 | Automatic-configuration module + RL extension doc | `pipelines/`, `rl_eda/` | **Opus** | — |
| 12 | P4 | Restart strategies: implement + integration proposal | `seeding/`, `sampling/`, `rl_eda/` | **Opus** | P10 |
| 13 | P16 | MNFDA dependency-threshold symbolic regression | `learning/mnfda*.py` | **Opus** | — |
| 14 | P8 | Fast Gibbs Sampling evaluation for MOA | `sampling/gibbs.py`, `learning/moa.py` | **Opus** | — |
| 15 | P9 | Kikuchi approximations: MN-EDA + Mixtures of Kikuchi | `learning/`, `sampling/`, `inference/` | **Opus** | — |
| 16 | P5 | C++/Cython vs torch efficiency strategy (analysis) | library-wide | **Opus** | — |
| 17 | P11 | Reorganize `examples/` semantically | `examples/` | **Sonnet** | (do last) |

**Rationale for ordering.** P1 removes a naming contradiction that ripples into docs/examples, so it goes first. P7 (budget stop) unblocks P6 (test *all* stop conditions, including the new one) and P17 (model-less EDA relies on a budget). Independent, low-risk module additions (P2, P3, P15, P14) run next as quick wins that establish/verify conventions. Core-correctness and infrastructure work (P12, P13, P10, P4) follows. Research-heavy investigations and from-paper implementations (P16, P8, P9, P5) come later since they are the least blocking and most time-consuming. P11 (reorganizing `examples/`) is last so it captures the example scripts added by earlier tasks instead of churning against them.

**Rationale for assignment.** Opus gets tasks that (a) change the core execution loop, (b) require reading research papers and implementing non-trivial algorithms/inference, or (c) are strategic analyses. Sonnet gets tasks that add a self-contained operator/function/seeding method by following an existing in-repo pattern, systematic testing, or mechanical reorganization.

**Conventions every prompt inherits** (from the project `CLAUDE.md`): Python 3.11+; scripts use **positional args only**, **seed first**; print configuration at startup; save figures as `.eps`/`.pdf` with no titles; statistical comparison via Kruskal–Wallis + Dunn. Every agent must **explore the relevant existing module first and imitate its patterns**, must **not break the public API** (`from pateda... import ...`), and must **add/extend `tests/`** where code changes.

---

## Wave 1 — Foundations & unblockers

### Order 1 — P1 · Rename JT-based BN-EDAs and recover original LFDA/BOA/EBNA — **Opus 4.8**

```
You are working in the pateda EDA library (repo root: the current directory). Read docs/List_PROBLEMS_pateda.txt (first PROBLEM block) for full context.

Background: The current BN-based EDAs in src/pateda/learning/ (boa.py, ebna.py, lfda.py, hboa.py) no longer match the textbook algorithms LFDA/BOA/EBNA. They add: bounded tree-width control, redefined sampling, and default selection-weighting + probability smoothing. In effect they learn a junction tree using Bayesian-network learning machinery. This is a naming/semantics contradiction.

Task:
1. Investigate git history (git log --oneline --all, and previous tags/releases such as v0.2.4/v0.2.5) to locate the ORIGINAL implementations of LFDA, BOA, EBNA that existed in earlier versions.
2. Read the current learning/ + sampling/ code for these algorithms and precisely document, in a new file docs/BN_EDA_naming_analysis.md, HOW the current versions differ from the originals (tree-width control to avoid a frozen/fully-connected model, sampling redefinition, weighting, smoothing). Explain how each of LFDA, BOA, HBOA, EBNA controls tree width so the model does not freeze; cite the source papers/code.
3. Decide and justify in that same doc whether the correct design is to KEEP BOTH families side by side (original + junction-tree variants) — the researcher is inclined to this. Confirm feasibility.
4. Implement the resolution: give the junction-tree variants distinct, systematic names (e.g. JT_EBNA_K2, JT_BOA_mp3, JT_A1_dt, JT_SARTRE_mp3 — propose a consistent naming scheme in the doc and get the scheme right for every variant), and re-incorporate the recovered ORIGINAL LFDA/BOA/EBNA implementations under their canonical names. Keep selection-weighting where uniform weights are equivalent to the original behavior (explain why this is safe).
5. Register all algorithm identifiers wherever algorithms are dispatched (search for the runner/registry that maps names → classes, e.g. src/pateda/algorithms/discrete.py). Ensure both families are selectable.

Deliverables: the analysis doc; recovered original classes; renamed JT variants; updated registry; tests in tests/ that instantiate and run one generation of each original and each JT variant on OneMax and Deceptive3; a short example under examples/ contrasting an original vs its JT variant. Do not silently change behavior of any other algorithm. Stop and summarize the naming scheme in your final message.
```

### Order 2 — P7 · Budget-of-evaluations stopping condition — **Opus 4.8**

```
Work in the pateda library. Read the PROBLEM about a maximum evaluation budget in docs/List_PROBLEMS_pateda.txt.

Goal: add a new stopping condition "maximum number of fitness evaluations" (an evaluation budget), independent of generations × population size.

Study first: src/pateda/stop_conditions/ (max_generations.py, no_improvement.py, composite.py, __init__.py) for the StopCondition interface, and src/pateda/core/eda.py + core/components.py for how the main loop counts and triggers stopping and how the best solution is tracked (Statistics class).

Requirements / subtleties (all must be handled):
1. Count EVERY fitness evaluation, including those consumed by local optimizers in src/pateda/local_optimization/ (hill_climbing, simulated_annealing, budgeted_search, etc.). Add a single shared evaluation counter the objective wrapper increments, so local-optimizer evaluations are counted too.
2. The algorithm may hit the budget mid-population (before a full population is evaluated) or mid-local-search. It must terminate GRACEFULLY: never quit inside a loop leaving state inconsistent, and it must always return the BEST solution-and-fitness evaluated so far.
3. The condition must compose with existing stop conditions via CompositeStop.

Deliverables: new src/pateda/stop_conditions/max_evaluations.py; export it from stop_conditions/__init__.py; the shared counter wiring in core/eda.py (minimal, non-breaking); tests/ verifying (a) the run stops within the budget ±1 population/local-search granularity, (b) local-optimizer evaluations are counted, (c) the returned best is correct and never None. Add an example under examples/ running an EDA with a fixed budget. Document the granularity guarantee (exact vs "stops at next safe checkpoint") in the class docstring.
```

### Order 3 — P2 · New crossover & mutation operators — **Sonnet 4.5**

```
Work in the pateda library. Read the PROBLEM about crossover/mutation operators in docs/List_PROBLEMS_pateda.txt.

In pateda, crossover and mutation are expressed as a learning step (a procedural description: which solutions combine, crossover points, etc.) plus a sampling step (which applies it). Study the EXISTING implementations to learn the exact convention, then follow it faithfully:
- src/pateda/crossover/ (two_point.py, block.py, transposition.py)
- src/pateda/mutation/ (bitflip.py, random_reset.py, frequency_balance*.py)
- src/pateda/sampling/network_crossover.py (how a "genetic model" is sampled)

Task: implement NEW crossover and mutation operators for DISCRETE problems using this same learning/sampling separation. At minimum add:
- Crossover: uniform crossover, one-point crossover, n-point (parameterized k) crossover.
- Mutation: swap mutation, inversion mutation, scramble mutation (and any obvious classical operator missing).
Check first which are already present; only add what is missing.

Deliverables: new files under crossover/ and mutation/ matching the existing file/class style; exports added to the respective __init__.py; tests in tests/ that apply each operator to a small binary population and assert shape/validity/expected structure (e.g. uniform crossover mixes parents, inversion reverses a segment); one small example under examples/ demonstrating the new operators inside an EDA run. Do not change existing operators' behavior.
```

### Order 4 — P6 · Exhaustive testing of stopping conditions — **Sonnet 4.5**

```
Work in the pateda library. Read the PROBLEM about testing stopping conditions in docs/List_PROBLEMS_pateda.txt. (Run this AFTER the evaluation-budget stop condition P7 exists, so it is covered too.)

Goal: many stopping conditions in src/pateda/stop_conditions/ are untested. Build an exhaustive test suite.

Steps:
1. Enumerate every stopping condition (max_generations, max_generations_or_optimum, no_improvement, convergence/PopulationConvergence, composite/CompositeStop, max_evaluations, and any others present).
2. For each, read its logic and write pytest tests in tests/ that verify: it triggers exactly when its condition is met and not before; it does not trigger on the empty/first generation incorrectly; edge cases (threshold reached exactly, optimum found at gen 0, no improvement window boundaries); and that CompositeStop correctly ORs/ANDs its children (verify the actual combining semantics from the code, do not assume).
3. Run each condition inside a short real EDA run (e.g. UMDA on OneMax) and assert termination happens as specified and the returned best solution is present.
4. Report any condition that is buggy or ambiguous in a file docs/stop_conditions_test_report.md rather than fixing silently; propose the fix there.

Deliverables: comprehensive tests under tests/ (all passing, or clearly xfail-marked with the report entry explaining why); the report doc. Do not modify stop-condition behavior except trivial, clearly-flagged bug fixes noted in the report.
```

---

## Wave 2 — Well-scoped additions

### Order 5 — P3 · New objective functions from the papers — **Sonnet 4.5**

```
Work in the pateda library. Read the PROBLEM about new objective functions in docs/List_PROBLEMS_pateda.txt.

The folder docs/papers_for_PROBLEMS/functions/ contains papers defining objective functions that may be missing from pateda. Example: HardJump(n,m,d) is defined in "Univariate marginal distribution algorithm dynamics for a class....pdf".

Steps:
1. Read each paper in docs/papers_for_PROBLEMS/functions/ and list every benchmark objective function it defines, with its exact mathematical definition and parameters.
2. Compare against the functions already in src/pateda/functions/discrete_binary/ (toy_functions/ and problems/) and discrete_non_binary/. Produce docs/new_functions_inventory.md mapping each paper function → (already present | to add), citing the paper.
3. Implement each MISSING function following the exact style of an existing toy function (e.g. src/pateda/functions/discrete_binary/toy_functions/trap.py and additive_decomposable.py): same constructor/call signature, vectorized numpy evaluation over a population, and a module docstring citing the source paper (title + reference).
4. Register each new function in the functions __init__.py / registry used to look up objective functions by name.

Deliverables: the inventory doc; new function modules with paper citations; registry exports; tests in tests/ checking known values (e.g. optimum location and value, boundary cases) for each new function; one example in examples/ optimizing at least one new function (e.g. HardJump) with an EDA. Verify each optimum matches the paper before finishing.
```

### Order 6 — P15 · Gene-invariant seeding + EDA variant — **Sonnet 4.5**

```
Work in the pateda library. Read the PROBLEM about gene invariance in docs/List_PROBLEMS_pateda.txt and the description in docs/papers_for_PROBLEMS/gene_invariant/.

Gene invariance preserves per-gene (per-variable) allele frequencies across the population.

Task (two parts):
a) Implement a SEEDING method that creates a gene-invariant initial population: given target per-variable frequencies (or derived from a target), generate a population whose column-wise allele counts match the target exactly (not just in expectation). Follow the style of existing seeders in src/pateda/seeding/ (random_init.py, probabilistic_init.py, bias_init.py, seeding_unitation_constraint.py). Handle binary and multi-valued variables.
b) Propose (and implement at least one) EDA VARIANT whose SAMPLING preserves gene invariance generation-to-generation — e.g. a sampling method that, after drawing offspring, repairs/permutes alleles column-wise so marginal frequencies are conserved. Study src/pateda/sampling/ for the sampling interface. Write the design rationale in docs/gene_invariant_notes.md.

Deliverables: new seeding module + export; new/modified sampling method + export; the notes doc explaining the mechanism and referencing the source; tests in tests/ asserting exact column-frequency conservation after seeding and after one sampling step; a small example in examples/. Read docs/papers_for_PROBLEMS/gene_invariant/ before implementing to match the intended definition.
```

### Order 7 — P14 · SDS adaptive annealing (Boltzmann) selection — **Sonnet 4.5**

```
Work in the pateda library. Read the PROBLEM about the SDS annealing schedule in docs/List_PROBLEMS_pateda.txt and the papers in docs/papers_for_PROBLEMS/Boltzmann_SDS/.

Mühlenbein & Mahnig proposed SDS (Standard-Deviation Schedule), an adaptive annealing schedule as a variant of Boltzmann selection: the inverse temperature β is adapted each generation from the fitness standard deviation to keep selection intensity controlled.

Task:
1. Read the Boltzmann_SDS papers and extract the exact SDS update rule (how β_{t+1} is derived from the population fitness std / selection intensity target). Note any per-generation numerical step (e.g. root-finding) required.
2. Implement SDS selection following the style of src/pateda/selection/boltzmann.py and the other selection operators; expose the same interface (returns selected indices / selection probabilities) so it plugs into the EDA loop and selection-weighting.
3. Write a comparison script comparing SDS vs truncation selection (src/pateda/selection/truncation.py) on several functions (OneMax, Deceptive3, Trap5, and one NK-landscape). Use positional args, seed first; run multiple seeds; report best fitness / success rate; save figures as .eps with no titles; do a Kruskal–Wallis + Dunn comparison.

Deliverables: src/pateda/selection/sds.py (or similar) + export; a scripts/compare_sds_truncation.py comparison script; tests in tests/ verifying β adapts as specified and selection is valid; a short results note docs/sds_vs_truncation.md summarizing the comparison. Cite the source papers in the module docstring.
```

### Order 8 — P17 · Model-less EDA with local optimizer + cluster script — **Sonnet 4.5**

```
Work in the pateda library. Read the PROBLEM about a model-less EDA with local optimizer in docs/List_PROBLEMS_pateda.txt. (Uses the evaluation-budget stop condition from P7.)

Goal: an EDA that uses NO probabilistic model. Each generation: apply a local optimizer to every individual in the current population; select; generate the next population by RANDOM MUTATION of the selected solutions. Use elitism k=1 and, as the stop condition, the evaluation budget (P7's max_evaluations).

Steps:
1. Study src/pateda/algorithms/discrete.py and core/eda.py to see how an EDA is assembled from components (selection, mutation, stop condition, local optimization, replacement/elitism). Reuse existing components — do not rebuild the loop from scratch if it can be configured.
2. Implement the model-less EDA as a configured algorithm (or thin subclass) exposing the standard positional runner interface: seed obj_func n_vars pop_size n_gen algorithm alpha truncation [extras]. Elitism k=1; best solution tracked and returned.
3. Iterate over ALL binary local optimizers in src/pateda/local_optimization/ (hill_climbing, discrete_greedy_search, discrete_simulated_annealing, variable_neighborhood_search, random_restart_hc, substructural_search, contiguous_block_opt, budgeted_search — verify which apply to binary problems).
4. Prepare a cluster script following the pattern in slurm/ (a launch_*.py that prints sbatch lines + a slurm_*.sh template): output filename encodes all params, skip if the output file exists, cap simultaneous jobs, seed range e.g. 111..130.

Deliverables: the model-less EDA runner (scripts/run_modelless_eda.py) + any needed src class; slurm/launch_modelless_eda.py + slurm/slurm_modelless_eda.sh; a small local test running it briefly on OneMax with each optimizer; a README note on how to launch. Confirm the budget stop condition returns the best solution even when a local search is interrupted.
```

---

## Wave 3 — Core correctness & infrastructure

### Order 9 — P12 · CacheConfig review & memory safeguards — **Opus 4.8**

```
Work in the pateda library. Read the PROBLEM about CacheConfig in docs/List_PROBLEMS_pateda.txt.

CacheConfig (src/pateda/core/components.py, used in core/eda.py) stores per-run information for later analysis. It has not been thoroughly vetted.

Task (two parts):
a) Audit correctness, flexibility and generality. Read the CacheConfig class and every place it is written to during a run. Verify it works across DIVERSE algorithm types — not just BN/marginal EDAs, but also crossover/mutation-as-model operators, mixtures of distributions (mixture_trees, mixture_gaussian), Markov/MOA models, and local-search-augmented runs. Produce docs/cacheconfig_audit.md listing: what each cache key stores; which algorithm families store incompatible/heterogeneous model objects; any silent failures, missing data, or per-generation memory growth; and time overhead.
b) Add safeguards. When the user opts into caching but the requested information is infeasible to store (estimated memory too large, unserializable model objects, etc.): estimate expected memory BEFORE/at the start of the run from n_vars, pop_size, n_gen and the cached fields; emit a clear warning; and offer graceful degradation (e.g. cap, sample every k generations, skip incompatible fields with a warning) rather than crashing or exhausting memory.

Deliverables: the audit doc; a memory-estimation + warning mechanism in CacheConfig (non-breaking; default behavior unchanged unless a limit is exceeded); tests in tests/ that (a) exercise caching across several algorithm families and (b) trigger the memory warning/degradation path with a small artificial limit. Do not change what is cached by default; only add protection.
```

### Order 10 — P13 · Extend Most-Probable-Configuration (MPC) to more models — **Opus 4.8**

```
Work in the pateda library. Read the PROBLEM about Most Probable Configurations in docs/List_PROBLEMS_pateda.txt.

MPC is implemented for non-overlapping factorizations, BNs, and junction trees (see src/pateda/inference/ — kmpc.py, map_inference.py, max_product_mpc.py — and src/pateda/sampling/fda_mpc.py, map_sampling.py, kmap_sampling.py). It could extend to more models: Markov-chain models, mixtures of trees, and mixtures of distributions.

Task (two parts):
a) For every model type that currently LACKS an MPC (survey learning/: markov.py, regularized_markov.py, mixture_trees.py, mixture_gaussian.py, moa.py, etc.), determine whether an EXACT MPC or a principled APPROXIMATION is feasible, and document it in docs/mpc_extension_analysis.md. For a mixture of trees, use the described approximation: compute each component's MPC, then output the single-component MPC with the highest joint probability under the full mixture.
b) Implement and test MPC for the feasible cases (at least mixtures of trees, plus Markov-chain models). Follow the existing inference interface so the new MPCs are usable the same way as current ones.

Deliverables: the analysis doc classifying each model as (exact MPC | approximate MPC | infeasible, with reason); new MPC routines under inference/ (or the model's module) with clear docstrings on exactness vs approximation; tests in tests/ checking MPC correctness on small hand-constructed models where the true MPC is known, and that the mixture-of-trees approximation returns the argmax-over-components as specified; a short example in examples/. State clearly in each docstring whether the result is exact or approximate.
```

### Order 11 — P10 · Automatic-configuration module + RL extension doc — **Opus 4.8**

```
Work in the pateda library. Read the PROBLEM about automatic configuration of EDAs in docs/List_PROBLEMS_pateda.txt.

Two current approaches amount to automatic EDA configuration: EDA pipelines that search for an effective combination of components (src/pateda/pipelines/ — grammar.py, meta_optimizer.py, model_operators.py) and RL-based dynamic per-generation action selection (rl_eda/ — env.py, actions.py, agent.py, descriptors.py, rewards.py, factored*.py, train*.py).

Task (two parts):
a) Create a coherent module that GROUPS these automatic-configuration methods under one consistent, extensible interface, so future approaches (e.g. irace-style tuning, Bayesian optimization of configs, bandit methods) can be added without restructuring. Do NOT rewrite the existing pipeline/RL logic — wrap/organize it behind a common abstraction (e.g. an AutoConfigurator base with a shared API: configure/step/report). Decide, and document, whether this lives as src/pateda/autoconfig/ importing from pipelines/ and rl_eda/, or as a reorganization of pipelines/. Preserve all existing public imports (add compatibility shims if you move code).
b) Write docs/Expanding_RL_Approaches.md proposing how to extend the RL action set and the input variables (evolution descriptors in rl_eda/descriptors.py) toward more advanced RL approaches. Ground the proposals in the papers in docs/papers_for_PROBLEMS/RL/ — read them and cite them. Cover: richer action spaces (e.g. restart as an action — cross-reference the restart task P4), continuous/parameter actions, better state descriptors, and suitable RL algorithms.

Deliverables: the new/organized auto-config module with a base abstraction and both existing methods registered under it; unchanged public API (verified by importing existing entry points); the Expanding_RL_Approaches.md doc; a minimal example under examples/ that lists/selects an auto-configurator through the unified interface. Keep behavior identical; this is organizational + additive.
```

### Order 12 — P4 · Restart strategies: implementation + integration proposal — **Opus 4.8**

```
Work in the pateda library. Read the PROBLEM about restart strategies in docs/List_PROBLEMS_pateda.txt and the papers in docs/papers_for_PROBLEMS/automatic_restarts/. (Best done after the auto-config module P10, since one integration path is "restart as an RL action".)

Restarts (as in CMA-ES automatic restarts) are absent from pateda, and the cleanest way to express them here is unclear.

Task (two parts):
a) Implement restarts. Explore the analogies the researcher suggests: (i) restart as a SAMPLING method — fully random regeneration of the population combined with one-solution (k=1) elitism, reusing the partial-sampling machinery in src/pateda/sampling/partial.py; and (ii) restart triggered by a criterion (stagnation/convergence — see stop_conditions/convergence.py and no_improvement.py). Implement a restart mechanism that detects a restart condition and regenerates the population while preserving the best solution and continuing the run (a restart is NOT a stop). Follow existing component interfaces.
b) From docs/papers_for_PROBLEMS/automatic_restarts/, propose (in docs/restart_strategies.md) concrete ways to incorporate restarts into pateda, including: restart as an action within the RL methods in rl_eda/ (tie into P10's AutoConfigurator / Expanding_RL_Approaches.md), and restart schedules (fixed, doubling/luby, criterion-based). Cite the papers.

Deliverables: a restart component (detection + regeneration-with-elitism) wired so an EDA can restart mid-run; the restart-strategies doc with the RL-integration proposal; tests in tests/ verifying a restart regenerates the population, keeps the incumbent best, and continues; an example in examples/ showing an EDA that restarts on stagnation and improves over a no-restart baseline on a deceptive function.
```

---

## Wave 4 — Research-heavy investigations & from-paper implementations

### Order 13 — P16 · MNFDA dependency-threshold symbolic regression — **Opus 4.8**

```
Work in the pateda library. Read the PROBLEM about the MNFDA threshold in docs/List_PROBLEMS_pateda.txt, and study src/pateda/learning/mnfda.py (+ mnfda_r.py, mnfdag.py, learning/utils/mnfda_fast.py) and the existing analysis in results/pbo_bn_mnfda_analysis/ and scripts/analyze_bn_mnfda_results.py.

Observation: MNFDA is the best method for n=16 and n=100 on the PBO benchmark but degrades at n=625. Hypothesis: the ADAPTIVE THRESHOLD MNFDA uses to detect variable dependencies is mis-calibrated as n grows relative to population size N.

Task: implement a symbolic-regression procedure to find a better threshold formula threshold = f(n, N):
1. Locate exactly where MNFDA computes the dependency-detection threshold from the statistical test, and parameterize it so the formula can be swapped.
2. Build a STRUCTURAL-ACCURACY evaluator: for functions with KNOWN structure (OneMax, Deceptive3, Trap5), for multiple (n, N) combinations, generate + select many random populations, learn the MNFDA structure with a candidate threshold formula, and score structural accuracy (precision/recall of detected edges vs the known interaction graph). This score, aggregated over the three function classes and populations, is the fitness of a candidate formula.
3. Run symbolic regression over the space of threshold formulas in (n, N) to obtain a simple formula that is valid across n (equal-or-better structural accuracy than the current one). Use an existing symbolic-regression tool (e.g. gplearn/PySR) or a small GP; keep the resulting formula SIMPLE and interpretable.
4. Validate the best formula in ACTUAL optimization for n ∈ {16, 100, 625} and compare against the current formula.

Deliverables: scripts/mnfda_threshold_symreg.py (positional args, seed first) producing the candidate formula and structural-accuracy tables/figures (.eps, no titles); the proposed simplified formula and its derivation in docs/mnfda_threshold_analysis.md; an optimization-validation script for n∈{16,100,625} with Kruskal–Wallis + Dunn comparison vs current MNFDA; a toggle in mnfda so the new formula can be used without deleting the old one. Report whether the new formula closes the n=625 gap.
```

### Order 14 — P8 · Fast Gibbs Sampling evaluation for MOA — **Opus 4.8**

```
Work in the pateda library. Read the PROBLEM about accelerating Gibbs Sampling in docs/List_PROBLEMS_pateda.txt and the papers in docs/papers_for_PROBLEMS/fast_GS/.

MOA and other Markov-network EDAs use Gibbs Sampling (GS), whose cost grows badly with dimensionality (see src/pateda/sampling/gibbs.py and src/pateda/learning/moa.py, markov.py, regularized_markov.py).

Task:
1. Read the fast_GS papers and summarize each acceleration method (e.g. blocked/collapsed GS, chromatic/parallel GS, precomputed conditionals, GPU/vectorized sampling) in docs/fast_gibbs_evaluation.md, with its assumptions and cost model.
2. For each, assess FEASIBILITY within the EDA framework specifically (the graphical model changes every generation, must remain generic over pateda's Markov models, correctness of the resulting distribution). Rank them by expected speedup vs implementation cost.
3. Prototype the most promising, low-risk acceleration (most likely vectorized/chromatic GS over the current per-variable Python loop) as an optional fast path in gibbs.py, guarded so default behavior is unchanged.
4. Benchmark the prototype vs current GS: sampling time and distribution quality (e.g. KL to target on small models where it is computable, and MOA solution quality) as a function of n. Figures as .eps, no titles.

Deliverables: the evaluation/feasibility doc with the ranking; an optional accelerated GS path in sampling/gibbs.py (opt-in flag, default unchanged); scripts/benchmark_fast_gibbs.py (positional, seed first); a correctness test in tests/ comparing marginals of the accelerated sampler against the exact/standard sampler on a small model. Conclude clearly whether any method makes MOA meaningfully more competitive.
```

### Order 15 — P9 · Kikuchi approximations: MN-EDA + Mixtures of Kikuchi — **Opus 4.8**

```
Work in the pateda library. Read the PROBLEM about Kikuchi approximations in docs/List_PROBLEMS_pateda.txt. First READ the papers in docs/papers_for_PROBLEMS/Kikuchi/ — especially LastKikuchiLast.pdf and "Mixtures of Kikuchi Approximations.pdf" — until you can state precisely what a Kikuchi approximation is, how the region graph / cluster variation is built, and how sampling is done.

Kikuchi approximations model the distribution very expressively but are hard to sample.

Task (two parts):
a) Implement the MN-EDA algorithm using Kikuchi approximations exactly as described in LastKikuchiLast.pdf: the learning step (build the Kikuchi approximation / region-based free-energy structure from the selected population) and the sampling step (the paper's sampling procedure, e.g. Gibbs/probability-based over regions). Place learning in src/pateda/learning/ and sampling in src/pateda/sampling/, matching how existing Markov/MOA EDAs are structured (learning/moa.py, markov.py are the closest references). Reuse lessons learned from increasing MOA sampling efficiency. 
b) Implement the Mixtures-of-Kikuchi-Approximations EDA as described in the second paper (learn k Kikuchi components + mixture weights; sample from the mixture). Reuse the mixture patterns in learning/mixture_trees.py where analogous.

Deliverables: MN-EDA (learning + sampling) and Mixtures-of-Kikuchi (learning + sampling) modules with docstrings citing the exact papers and equations; registration in the algorithm registry (algorithms/discrete.py) as e.g. MN-EDA and MIX-KIKUCHI; tests in tests/ running one generation on Deceptive3/Trap5 and checking valid sampling and improving fitness; an example in examples/ optimizing a deceptive additively-decomposable function with MN-EDA. Because these are subtle, write a short docs/kikuchi_implementation_notes.md mapping each code block to the paper's equations. If exact sampling is infeasible, implement the paper's approximate sampler and say so explicitly.
```

### Order 16 — P5 · C++/Cython vs torch efficiency strategy (analysis) — **Opus 4.8**

```
Work in the pateda library. Read the PROBLEM about C++/Cython efficiency in docs/List_PROBLEMS_pateda.txt. This is primarily an ANALYSIS + PLANNING task; do not do a large rewrite.

Questions to answer:
a) Is it worthwhile to implement pateda's most expensive routines in C++ (via Cython), and what efficiency gain could be expected? Note that some BN-learning methods come from the Python library bayes_nets; assess specifically whether adding C++ to bayes_nets would meaningfully speed up BN-based learning. Also evaluate ALTERNATIVES that may beat Cython here — notably a torch/tensor representation (vectorization, GPU) of the hot loops.
b) Define a parsimonious, controlled, VERIFIABLE phase plan for introducing C++ incrementally (if justified).

Steps:
1. Profile representative runs to identify the actual hotspots. Use cProfile / line_profiler on a few configurations (e.g. an EBNA/BOA BN-EDA run, an MNFDA run, a Gibbs/MOA run) at moderate n. Save profiles/tables under results/ or docs/.
2. For each top hotspot, classify the best acceleration lever: pure-numpy vectorization, torch tensors (CPU/GPU), Cython, or C/C++ extension — with an estimated speedup and effort, and the correctness-verification approach for each.
3. Recommend a strategy and write the phase plan: each phase must be independently testable, keep a pure-Python reference, and include a numerical-equivalence test (accelerated vs reference) as the acceptance gate.

Deliverables: docs/efficiency_strategy.md containing the profiling evidence (with numbers), the per-hotspot lever analysis, the Cython-vs-torch recommendation (including the bayes_nets question), and the phased, verifiable rollout plan. Optionally, a tiny proof-of-concept acceleration of ONE hotspot with an equivalence test, clearly marked as illustrative. No broad rewrite in this task.
```

---

## Wave 5 — Consolidation

### Order 17 — P11 · Reorganize `examples/` semantically — **Sonnet 4.5** *(do last)*

```
Work in the pateda library. Read the PROBLEM about organizing examples in docs/List_PROBLEMS_pateda.txt. Do this task LAST, after other tasks have added their example scripts.

examples/ has ~70 ungrouped scripts. Reorganize them semantically. Candidate axes (a script may belong to several): EDA type (continuous vs discrete; for discrete: univariate / bivariate / higher-order / mixtures); problem type (single- vs multi-objective); pateda functionality/module exercised.

IMPORTANT — this is a two-step task, do NOT reorganize before approval:
1. Inventory every script in examples/ (and examples/excluded_examples): for each, record the EDA(s) used, problem type, and pateda modules exercised. Produce docs/examples_organization_proposal.md with: the proposed folder taxonomy, the full mapping of each script to its folder(s), how to handle scripts that fit multiple categories (recommend subfolders + an index rather than duplicating files — e.g. keep each script once and provide a topic index / symlinks or an INDEX.md cross-listing), and the plan for updating any relative paths/imports the moves would break.
2. STOP and present the proposal to the user for approval. Only after the user agrees, implement the reorganization: move files with git mv (preserve history), fix any broken relative paths/imports, and add an examples/README.md (or INDEX.md) mapping categories → scripts.

Deliverables (step 1 now): the proposal doc, and a clear final message asking for approval before moving anything. Do not move files until approved.
```

---

## Notes & open choices for the researcher

- **Assignment balance:** 10 problems → Opus (core-loop, from-paper algorithms, strategic analysis), 7 → Sonnet (self-contained operators/functions/seeding, testing, reorganization). If you prefer to shift borderline cases, the most defensible to move to Sonnet are **P14 (SDS)** and **P13 (mixture-of-trees MPC part)**; the most defensible to keep on Opus is **P7 (budget)** because it edits the core loop and evaluation accounting.
- **Hard dependencies enforced by the order:** P7 → {P6, P17}; P10 → P4 (restart-as-RL-action). Everything else is parallelizable within its wave.
- **Each prompt is self-contained** and tells the agent to explore the relevant module first, imitate existing patterns, preserve the public API, and add tests — so prompts can be dispatched independently.
- If you'd rather have **one prompt file per problem** (e.g. `docs/prompts/P07_budget.md`) for direct copy-paste into agent launchers, say so and I'll split this document accordingly.
