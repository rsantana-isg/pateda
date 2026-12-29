"""
Fixed factorization: injecting the known problem structure into FDA (User Guide, Sec. 10.1)

When the interaction structure of the problem is known a priori, the Factorized
Distribution Algorithm (FDA) does not need to learn it: the user supplies the clique
structure and only the parameters are estimated from the selected solutions.

Here the objective is a concatenation of non-overlapping 3-bit deceptive blocks
(Deceptive-3).  A univariate model (UMDA) cannot represent the dependencies inside a
block and is lured to the deceptive attractor; FDA with the *true* blocks as cliques
solves the problem with a small population.

Clique format (one row per factor, MATEDA convention):
    [n_overlap, n_new, overlap variables..., new variables...]
i.e. the factor estimates p(new variables | overlap variables).

Run:
    python3 fixed_factorization_fda.py [n_blocks] [n_runs]

References:
    H. Muehlenbein and T. Mahnig (1999). FDA -- A scalable evolutionary algorithm for the
        optimization of additively decomposed functions. Evolutionary Computation 7(4).
    R. Santana, P. Larranaga, J. A. Lozano (2008). Protein folding in simplified models
        with estimation of distribution algorithms. IEEE Trans. Evol. Comput. 12(4).
        (a priori fixed Markov-chain factorizations for the HP protein model)
"""
import sys
import numpy as np

from pateda import FDA, UMDA
from pateda.functions.discrete_binary.toy_functions.additive_decomposable import decep3


def block_cliques(n_vars, block=3):
    """One factor per block: p(x_i, x_{i+1}, x_{i+2}) with no overlap with other factors."""
    return np.array([[0, block] + list(range(s, s + block))
                     for s in range(0, n_vars, block)])


def fitness(x):
    return decep3(x, overlap=False)          # optimum: n_vars / 3 (all ones)


def run(algorithm_cls, n_vars, seed, **kw):
    alg = algorithm_cls(n_vars=n_vars, cardinality=2, fitness_func=fitness,
                        pop_size=300, n_gen=40, random_seed=seed, **kw)
    stats, _ = alg.run()
    return stats.best_fitness_overall


if __name__ == "__main__":
    n_blocks = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    n_runs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    n_vars = 3 * n_blocks
    optimum = n_vars / 3

    print(f"Problem:  Deceptive-3, {n_blocks} blocks, n = {n_vars}, optimum = {optimum:.1f}")
    print(f"Runs:     {n_runs}\n")

    configs = {
        "UMDA (no dependencies)": (UMDA, {}),
        "FDA, true block cliques": (FDA, {"cliques": block_cliques(n_vars)}),
    }
    print(f"{'Algorithm':<28}{'mean best':>10}{'std':>8}{'solved':>9}")
    print("-" * 55)
    for name, (cls, kw) in configs.items():
        best = np.array([run(cls, n_vars, 100 + r, **kw) for r in range(n_runs)])
        print(f"{name:<28}{best.mean():>10.2f}{best.std():>8.2f}"
              f"{int(np.sum(best >= optimum - 1e-9)):>7}/{n_runs}")
