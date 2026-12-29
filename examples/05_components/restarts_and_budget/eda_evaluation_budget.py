"""Running an EDA under a fixed evaluation budget (Problem P7).

The `MaxEvaluations` stopping condition caps the total number of fitness
evaluations, independent of population size and generations. It is a **hard cap**:
the run performs at most `budget` evaluations and never more — counting the
evaluations spent inside local optimizers too — and always returns the best
solution evaluated, even when the budget interrupts a population mid-way.

Run::

    python3 examples/05_components/restarts_and_budget/eda_evaluation_budget.py                # defaults
    python3 examples/05_components/restarts_and_budget/eda_evaluation_budget.py 40 2000        # n=40, budget=2000
"""
import sys

import numpy as np

from pateda import UMDA
from pateda.stop_conditions import MaxEvaluations, MaxGenerations, CompositeStop
from pateda.local_optimization.hill_climbing import DeterministicHillClimber


def onemax(x):
    return float(np.sum(x))


def run_budget(n, pop, budget, local_opt=None, stop=None):
    """Build a UMDA, override its stop condition with an evaluation budget, run."""
    alg = UMDA(n_vars=n, cardinality=2, fitness_func=onemax, pop_size=pop,
               n_gen=10_000, random_seed=42)   # generation cap effectively off
    alg._eda.components.stop_condition = stop or MaxEvaluations(budget)
    if local_opt is not None:
        alg._eda.components.local_opt = local_opt
    stats, _ = alg.run(verbose=False)
    return alg._eda.n_evaluations, stats


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    pop = 50

    print(f"Problem:          OneMax")
    print(f"Variables:        {n}   (optimum = {n})")
    print(f"Population Size:  {pop}")
    print(f"Evaluation budget:{budget}\n")

    # 1) Plain EDA under a budget.
    ne, st = run_budget(n, pop, budget)
    print(f"[plain]        evaluations = {ne:5d} (<= {budget})   best = {st.best_fitness_overall}")

    # 2) Budget smaller than one population: the run stops mid-population but still
    #    returns the best of what it evaluated.
    small = pop // 2
    ne, st = run_budget(n, pop, small)
    print(f"[mid-pop]      evaluations = {ne:5d} (budget {small} < pop {pop})   "
          f"best = {st.best_fitness_overall}   (best solution still returned)")

    # 3) EDA + local optimizer: the optimizer's evaluations count toward the budget.
    lo = DeterministicHillClimber(subset_fraction=1.0, per_solution_budget=50, seed=7)
    ne, st = run_budget(n, pop, budget, local_opt=lo)
    print(f"[+ local opt]  evaluations = {ne:5d} (<= {budget})   best = {st.best_fitness_overall}   "
          f"(local-search evals counted)")

    # 4) Compose the budget with a generation limit (stop at whichever comes first).
    stop = CompositeStop([MaxGenerations(5), MaxEvaluations(budget)], mode="any")
    ne, st = run_budget(n, pop, budget, stop=stop)
    print(f"[gen OR budget]evaluations = {ne:5d}   best = {st.best_fitness_overall}   "
          f"(stopped at whichever limit came first)")


if __name__ == "__main__":
    main()
