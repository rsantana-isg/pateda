"""
Network measures and structure visualizations from one cached run (User Guide, Sec. 9.3)

For graph-based models (Bayesian networks, Markov networks, trees) pateda can track which
edges the learner chooses at every generation.  Because ``cache.models`` stores the model
learned at each generation, everything below is obtained from a single cached EBNA run on a
concatenation of five deceptive-3 blocks:

* edge-frequency matrix over generations (block-diagonal pattern = true interactions),
* snapshots of the learned network at selected generations,
* degree distribution of the learned networks,
* evolution of scalar graph descriptors (number of edges, density, clustering, ...).

Run:
    python3 network_measures_and_plots.py [output_dir]
Figures are written to ``output_dir`` (default: current directory) as PDF.

References:
    R. Santana, P. Larranaga, J. A. Lozano (2005). Interactions and dependencies in
        estimation of distribution algorithms. IEEE CEC 2005.
    C. Echegoyen, R. Santana, J. A. Lozano, P. Larranaga (2008). The impact of probabilistic
        learning algorithms in EDAs based on Bayesian networks. In: Linkage in Evolutionary
        Computation, Studies in Computational Intelligence, Springer, pp. 109-139.
"""
import os
import sys
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")

from pateda import EBNA
from pateda.core.components import CacheConfig
from pateda.knowledge_extraction import (
    model_to_adjacency, edge_frequency_matrix, compute_measures_evolution,
    plot_edge_frequency_matrix, plot_network_snapshots, plot_degree_distribution,
    plot_measures_evolution,
)
from pateda.functions.discrete_binary.toy_functions.additive_decomposable import decep3

warnings.filterwarnings("ignore", message=".*constant.*")
N_VARS, BLOCK = 15, 3


def main(outdir="."):
    os.makedirs(outdir, exist_ok=True)
    alg = EBNA(n_vars=N_VARS, cardinality=2, fitness_func=lambda x: decep3(x, overlap=False),
               pop_size=500, n_gen=12, max_parents=2, random_seed=3)
    _, cache = alg.run(cache_config=CacheConfig(cache_models=True))

    adjs = [model_to_adjacency(m)[0] for m in cache.models]
    n_gen = len(adjs)

    # Ground-truth interaction structure of the problem
    true = np.zeros((N_VARS, N_VARS), bool)
    for s in range(0, N_VARS, BLOCK):
        true[s:s + BLOCK, s:s + BLOCK] = True
    np.fill_diagonal(true, False)

    print(f"{'gen':>4}{'edges':>8}{'inside true blocks':>22}")
    for g, A in enumerate(adjs):
        und = (A + A.T) > 0
        n_e = int(und.sum() // 2)
        if g % 2 == 0:
            print(f"{g:>4}{n_e:>8}{int((und & true).sum() // 2):>22}")

    freq = edge_frequency_matrix(adjs)
    inside = freq[true].mean()
    outside = freq[~true & ~np.eye(N_VARS, dtype=bool)].mean()
    print(f"\nMean edge frequency: inside true blocks = {inside:.3f}, across blocks = {outside:.3f}")

    plot_edge_frequency_matrix(adjs, save_path=os.path.join(outdir, "edge_frequency.pdf"))
    plot_network_snapshots(adjs, generations=[0, n_gen // 3, 2 * n_gen // 3],
                           save_path=os.path.join(outdir, "network_snapshots.pdf"))
    plot_degree_distribution(adjs, save_path=os.path.join(outdir, "degree_distribution.pdf"))

    evolution = compute_measures_evolution(cache.models)
    plot_measures_evolution(evolution, measures=["n_edges", "density", "clustering_mean"],
                            save_path=os.path.join(outdir, "measures_evolution.pdf"))
    print(f"Figures written to {os.path.abspath(outdir)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
