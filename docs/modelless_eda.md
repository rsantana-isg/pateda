# Model-Less EDA with Local Optimization

## 1. Overview

`ModelLessEDA` is an Estimation of Distribution Algorithm (EDA) variant that replaces explicit probabilistic model learning (such as Bayesian networks, tree models, or marginal distributions) with direct solution replication, random mutation, and intense local search.

### Evolutionary Loop Per Generation
Each generation $t \ge 0$:
1. **Initial / Offspring Population**: Evaluated using the target objective function.
2. **Local Optimization**: Applied to every solution in the current population using a configurable local search heuristic.
3. **Selection**: Top solutions are selected using Truncation Selection (e.g. ratio $\tau = 0.5$).
4. **Model-Less Sampling**: Draws $N$ copies uniformly at random with replacement from the selected set (bypassing model estimation).
5. **Random Mutation**: Bit-flip mutation (per-bit probability $p = 1 / n$) is applied to the sampled population.
6. **Elitism**: $k=1$ elitism (`ElitistReplacement(n_elite=1)`) retains the best overall solution across generations.
7. **Stop Condition**: Evaluation budget cap (`MaxEvaluations`), stopping the run when the total evaluation budget is exhausted.

---

## 2. Supported Binary Local Optimizers

`ModelLessEDA` supports all 8 binary local optimization methods in `pateda.local_optimization`:

| Optimizer Name | Class | Description |
| :--- | :--- | :--- |
| `hill_climbing` / `first_improvement_hc` | `FirstImprovementHillClimber` | Scans variables in random order and accepts first strictly improving move. |
| `deterministic_hc` | `DeterministicHillClimber` | Evaluates all single-variable flips and accepts the steepest ascent move. |
| `stochastic_hc` | `StochasticHillClimber` | Accepts improving moves probabilistically based on delta fitness. |
| `discrete_greedy_search` | `DiscreteGreedySearch` | Random discrete variable perturbation with immediate improvement acceptance. |
| `discrete_simulated_annealing` | `DiscreteSimulatedAnnealing` | Exponential cooling schedule accepting worsening moves with Metropolis probability. |
| `simulated_annealing` | `SimulatedAnnealing` | Temperature-controlled local search honoring budget limits. |
| `variable_neighborhood_search` / `vns` | `VariableNeighborhoodSearch` | Systematic neighborhood size expansion ($k$-flip neighborhoods). |
| `random_restart_hc` | `RandomRestartLocalOpt` | First-improvement descent with random restarts upon hitting local optima. |
| `substructural_search` | `SubstructuralLocalSearch` | Structure-guided local search exploring joint values of linked variable groups. |
| `contiguous_block_opt` | `ContiguousBlockOptimizer` | Contiguity-preserving search for contiguous block structures. |

---

## 3. Usage & Command Line Interface

### 3.1 Single Local Run
Run via `scripts/run_modelless_eda.py`:
```bash
python3 scripts/run_modelless_eda.py <seed> <obj_func> <n_vars> <pop_size> <n_gen> <algorithm> <alpha> <truncation> [options]
```

Example:
```bash
python3 scripts/run_modelless_eda.py 42 onemax 20 100 50 modelless 1.0 0.5 --max_evals 10000 --local_opt hill_climbing --output results/onemax_hc.json
```

### 3.2 SLURM Cluster Launch
Submit batch experiments using `slurm/launch_modelless_eda.py` and `slurm/slurm_modelless_eda.sh`:

1. Inspect generated `sbatch` commands across seeds 111..130:
   ```bash
   python3 slurm/launch_modelless_eda.py
   ```

2. Launch jobs to the cluster queue:
   ```bash
   python3 slurm/launch_modelless_eda.py | bash
   ```

Outputs are saved in `results/modelless_eda/modelless_<obj>_n<n_vars>_<local_opt>_s<seed>.json`. Existing files are skipped automatically to guarantee idempotency.

---

## 4. Evaluation Budget & Interruption Safety

`ModelLessEDA` enforces the evaluation budget via `MaxEvaluations` and `_EvaluationTracker`.

- Every fitness evaluation (during initial population evaluation, offspring evaluation, or local search moves) is tracked by `_EvaluationTracker`.
- If the evaluation limit is reached during local optimization mid-generation, `BudgetExhausted` is caught gracefully.
- The returned `Statistics` object and `eda.run()` reconciliation guarantee that `best_fitness_overall` and `best_individual` carry the exact global best solution evaluated during the entire run.
