"""
Multi-objective EBNA on a two-formula random 3-SAT problem.

Each objective is the number of clauses satisfied in one of two random 3-SAT formulas over the
same variables, so improving one objective generally costs the other.  EBNA (Bayesian network
learned with BIC) is combined with non-dominated-sorting selection and Pareto elitism
(``ElitistReplacement(mode="pareto")``); the script reports the non-dominated set found and its
hypervolume.

Usage (positional arguments, seed first)
-----------------------------------------
    python ebna_multiobj_sat.py SEED [N_VARS] [N_CLAUSES] [POP_SIZE] [N_GEN]

References
----------
Etxeberria R., Larranaga P.  Global optimization using Bayesian networks.  CIMAF-99, 1999.
Schwarz G.  Estimating the dimension of a model.  Annals of Statistics 6(2):461-464, 1978 (BIC).
Deb K., Pratap A., Agarwal S., Meyarivan T.  A fast and elitist multiobjective genetic algorithm:
NSGA-II.  IEEE Trans. Evol. Comput. 6(2):182-197, 2002 (non-dominated sorting).
"""
import sys

import numpy as np

from pateda import EBNA
from pateda.functions.discrete_binary.problems.sat import evaluate_sat, load_random_3sat
from pateda.replacement import ElitistReplacement
from pateda.selection import NonDominatedSelection


def pareto_front(F):
    """Non-dominated rows of the maximisation matrix ``F``."""
    F = np.unique(F, axis=0)                       # duplicates of an objective vector count once
    keep = np.ones(len(F), dtype=bool)
    for i in range(len(F)):
        dom = np.all(F >= F[i], axis=1) & np.any(F > F[i], axis=1)
        keep[i] = not dom.any()
    return F[keep]


def hypervolume_2d(front, ref):
    """Area dominated by ``front`` above the reference point ``ref`` (2 objectives, maximisation)."""
    f = front[np.argsort(-front[:, 0])]
    hv, prev = 0.0, ref[1]
    for a, b in f:
        if b > prev:
            hv += (a - ref[0]) * (b - prev)
            prev = b
    return hv


def main(argv):
    seed = int(argv[1])
    n_vars = int(argv[2]) if len(argv) > 2 else 30
    n_clauses = int(argv[3]) if len(argv) > 3 else 120
    pop_size = int(argv[4]) if len(argv) > 4 else 200
    n_gen = int(argv[5]) if len(argv) > 5 else 30
    print(f"Seed:             {seed}")
    print(f"Problem:          2-objective random 3-SAT, n={n_vars}, clauses/formula={n_clauses}")
    print(f"Algorithm:        EBNA + non-dominated selection + Pareto elitism")
    print(f"Population Size:  {pop_size}")
    print(f"Generations:      {n_gen}")

    sat = load_random_3sat(n_vars, n_clauses, n_objectives=2, seed=seed)

    def objectives(x):
        x = np.asarray(x)
        if x.ndim == 1:
            return evaluate_sat(x, sat).astype(float)
        return np.array([evaluate_sat(row, sat) for row in x], dtype=float)

    alg = EBNA(n_vars=n_vars, cardinality=2, fitness_func=objectives, pop_size=pop_size,
               n_gen=n_gen, max_parents=3, random_seed=seed)
    comps = alg._eda.components
    comps.selection = NonDominatedSelection(maximize=True, min_select=pop_size // 2)
    comps.replacement = ElitistReplacement(n_elite=pop_size // 10, mode="pareto")
    alg.run()

    eda = alg._eda
    front = pareto_front(np.asarray(eda.fitness, dtype=float))
    ref = np.array([0.0, 0.0])
    ref_txt = (0, 0)
    print(f"Distinct non-dominated objective vectors in the final population: {len(front)}")
    print(f"Objective ranges: f1 [{front[:,0].min():.0f}, {front[:,0].max():.0f}], "
          f"f2 [{front[:,1].min():.0f}, {front[:,1].max():.0f}]  (max {n_clauses} each)")
    print(f"Hypervolume (reference {ref_txt}): {hypervolume_2d(front, ref):.1f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(1)
    main(sys.argv)
