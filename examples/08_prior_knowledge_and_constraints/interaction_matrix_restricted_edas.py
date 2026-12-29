"""
A-priori interaction matrices: restricted Tree-EDA and MN-FDA (User Guide, Sec. 10.2)

TreeEDAR, MNFDAR and MNFDAGR accept an ``interaction_matrix``: a binary n x n matrix whose
entry (i, j) = 1 allows variables X_i and X_j to be connected in the learned model, and
0 forbids it.  With small selected sets, unrestricted structure learning picks up spurious
edges; restricting the search to the allowed pairs removes them and speeds learning up.

Here the problem is a concatenation of 3-bit deceptive blocks and the interaction matrix is the
block-diagonal matrix of the true building blocks (the situation of a problem whose
contact / constraint graph is known, as in protein side-chain placement).  We compare each
unrestricted EDA with its restricted version, and with a *wrong* (shifted) matrix to show
that the prior must be informative.

Run:
    python3 interaction_matrix_restricted_edas.py [n_blocks] [n_runs]

References:
    R. Santana, P. Larranaga, J. A. Lozano (2007). The role of a priori information in the
        minimization of contact potentials by means of estimation of distribution
        algorithms. EvoBIO 2007.
    R. Santana, P. Larranaga, J. A. Lozano (2008). Adding probabilistic dependencies to the
        search of protein side chain configurations using EDAs. PPSN X.
    R. Santana (2003). A Markov network based factorized distribution algorithm for
        optimization. ECML 2003.  (MN-FDA)
    C. K. Chow and C. N. Liu (1968). Approximating discrete probability distributions with
        dependence trees. IEEE Trans. Inf. Theory 14(3).
"""
import sys
import numpy as np

from pateda import TreeEDA, TreeEDAR, MNFDA, MNFDAR
from pateda.functions.discrete_binary.toy_functions.additive_decomposable import decep3


def block_matrix(n_vars, block, shift=0):
    """Binary interaction matrix with fully connected blocks (optionally shifted)."""
    m = np.zeros((n_vars, n_vars), dtype=int)
    for s in range(0, n_vars, block):
        idx = [(v + shift) % n_vars for v in range(s, min(s + block, n_vars))]
        for i in idx:
            for j in idx:
                if i != j:
                    m[i, j] = 1
    return m


def run(cls, n_vars, seed, **kw):
    alg = cls(n_vars=n_vars, cardinality=2, fitness_func=lambda x: decep3(x, overlap=False),
              pop_size=300, n_gen=40, random_seed=seed, **kw)
    stats, _ = alg.run()
    return stats.best_fitness_overall


if __name__ == "__main__":
    n_blocks = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    n_runs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    n_vars = 3 * n_blocks
    true_m = block_matrix(n_vars, 3)
    wrong_m = block_matrix(n_vars, 3, shift=1)       # blocks misaligned with the true blocks

    print(f"Problem: Deceptive-3, {n_blocks} blocks, n = {n_vars}, optimum = {n_vars / 3:.1f}")
    print(f"Allowed edges: {int(true_m.sum() // 2)} of {n_vars * (n_vars - 1) // 2} possible pairs\n")

    configs = [
        ("TreeEDA (unrestricted)", TreeEDA, {}),
        ("TreeEDAR, true blocks", TreeEDAR, {"interaction_matrix": true_m}),
        ("TreeEDAR, wrong blocks", TreeEDAR, {"interaction_matrix": wrong_m}),
        ("MN-FDA (unrestricted)", MNFDA, {"max_clique_size": 3}),
        ("MN-FDAR, true blocks", MNFDAR, {"max_clique_size": 3, "interaction_matrix": true_m}),
        ("MN-FDAR, wrong blocks", MNFDAR, {"max_clique_size": 3, "interaction_matrix": wrong_m}),
    ]
    print(f"{'Algorithm':<26}{'mean best':>10}{'std':>8}")
    print("-" * 44)
    for name, cls, kw in configs:
        best = np.array([run(cls, n_vars, 200 + r, **kw) for r in range(n_runs)])
        print(f"{name:<26}{best.mean():>10.2f}{best.std():>8.2f}")
