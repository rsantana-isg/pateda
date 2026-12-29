"""
Stopping conditions: generations, optimum, budget, stagnation, convergence (User Guide, Sec. 6.4)

A stop condition is the component that decides when the EDA loop ends.  pateda provides

* ``MaxGenerations(g)``                      -- a fixed number of generations,
* ``MaxGenerationsOrOptimum(g, f_opt)``      -- also stops when the optimum is reached,
* ``MaxEvaluations(budget)``                 -- a budget of fitness evaluations,
* ``NoImprovement(k)``                       -- k generations without improving the best,
* ``PopulationConvergence(tol, patience)``   -- the population diversity collapsed, and
* ``CompositeStop([...], mode="any"|"all")`` -- a combination of the above.

The same UMDA is run on a 40-bit OneMax problem with each condition; the table shows when each
one ended the run and with which result (the generation count includes the initial population,
so ``MaxGenerations(8)`` records 9 populations).

Run:
    python3 stopping_conditions.py

References:
    P. Larranaga and J. A. Lozano (eds.) (2002). Estimation of Distribution Algorithms. A New
        Tool for Evolutionary Computation. Kluwer.
"""
import io
import contextlib
import numpy as np

from pateda import EDA, EDAComponents
from pateda.seeding import RandomInit
from pateda.selection import TruncationSelection
from pateda.learning import LearnUMDA
from pateda.sampling import SampleFDA
from pateda.replacement import ElitistReplacement
from pateda.stop_conditions import (
    MaxGenerations, MaxGenerationsOrOptimum, MaxEvaluations,
    NoImprovement, PopulationConvergence, CompositeStop,
)

N, POP = 40, 60


def onemax(x):
    return float(np.sum(x))


def run(stop):
    comp = EDAComponents(seeding=RandomInit(), selection=TruncationSelection(ratio=0.5),
                         learning=LearnUMDA(), sampling=SampleFDA(n_samples=POP),
                         replacement=ElitistReplacement(), stop_condition=stop)
    eda = EDA(pop_size=POP, n_vars=N, fitness_func=onemax, cardinality=np.full(N, 2),
              components=comp, random_seed=2)
    with contextlib.redirect_stdout(io.StringIO()):
        stats, _ = eda.run(verbose=False)
    return len(stats.best_fitness), stats.best_fitness_overall


if __name__ == "__main__":
    conditions = {
        "MaxGenerations(8)": MaxGenerations(8),
        "MaxGenerationsOrOptimum(100, N)": MaxGenerationsOrOptimum(100, optimal_fitness=N),
        f"MaxEvaluations({POP * 5})": MaxEvaluations(POP * 5),
        "NoImprovement(k=3, max_gen=100)": NoImprovement(k=3, max_gen=100),
        "PopulationConvergence(tol=0.05)": PopulationConvergence(tol=0.05, max_gen=100),
        "Composite(any): optimum or 6 gens": CompositeStop(
            [MaxGenerationsOrOptimum(100, optimal_fitness=N), MaxGenerations(6)], mode="any"),
    }
    print(f"UMDA on OneMax (n = {N}, population = {POP}); optimum = {N}\n")
    print(f"{'Stop condition':<38}{'generations':>12}{'evaluations':>13}{'best':>7}")
    print("-" * 70)
    for name, stop in conditions.items():
        gens, best = run(stop)
        print(f"{name:<38}{gens:>12}{gens * POP:>13}{best:>7.0f}")
