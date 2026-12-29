"""
Analysing the models of a Gaussian-network EDA (User Guide, Sec. 9.4)

A Gaussian-network EDA (GMRF-EDA) learns a sparse Gaussian Markov random field: a zero in
the precision matrix means that two variables are independent given all the others.  This
example optimizes the (maximization form of the) Rosenbrock function, whose terms couple
consecutive variables ``x_i`` and ``x_{i+1}``, and inspects the conditional-independence
structure the EDA learns.  GMRF-EDA groups variables into disjoint cliques (by affinity
propagation), so the network is a union of dense groups rather than an exact chain; the
script reports how many of the chain couplings of the objective fall inside the learned
groups.  The evolution of the Gaussian parameters is also tracked.

Produced from one cached run:
  * ``precision_heatmap.pdf``   -- partial correlations of the last learned model,
  * ``partial_correlation_network.pdf`` -- the corresponding conditional-independence graph,
  * ``gaussian_parameters.pdf`` -- variance and dependence strength along generations.

Run:
    python3 gaussian_network_analysis.py [output_dir]

References:
    P. Larranaga, R. Etxeberria, J. A. Lozano, J. M. Pena (1999). Optimization by learning and
        simulation of Bayesian and Gaussian networks. Technical report KZZA-IK-4-99.
    P. A. Bosman and D. Thierens (2000). Expanding from discrete to continuous estimation of
        distribution algorithms: the IDEA. PPSN VI.
    S. Lauritzen (1996). Graphical Models. Oxford University Press.
"""
import os
import sys
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")

from pateda import GaussianNetworkEDA
from pateda.core.components import CacheConfig
from pateda.knowledge_extraction import (
    gaussian_network_evolution, gaussian_interaction_network,
    plot_precision_heatmap, plot_partial_correlation_network,
    plot_gaussian_parameter_evolution,
)

warnings.filterwarnings("ignore", category=UserWarning)
N = 8


def rosenbrock_max(x):
    """Rosenbrock function negated, so that the EDA (which maximizes) minimizes it."""
    return -float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def main(outdir="."):
    os.makedirs(outdir, exist_ok=True)
    alg = GaussianNetworkEDA(n_vars=N, bounds=(-2.0, 2.0), fitness_func=rosenbrock_max,
                             pop_size=300, n_gen=15, random_seed=1)
    stats, cache = alg.run(cache_config=CacheConfig(cache_models=True, cache_populations=True,
                                                    cache_fitness=True))
    print(f"Best Rosenbrock value found: {-stats.best_fitness_overall:.4f} (optimum 0)")

    # Conditional-independence structure along the run
    evo = gaussian_network_evolution(cache.models, method="partial_correlation", threshold=0.15)
    print("\nEdges of the partial-correlation network per generation:")
    print("  " + " ".join(f"{int(e):>3}" for e in evo["n_edges"]))

    # Last learned model -> adjacency + chain recovery
    last = gaussian_interaction_network(cache.models[-1], method="partial_correlation",
                                        threshold=0.15)
    adj = np.asarray(last["adjacency"], dtype=bool)
    chain = np.zeros((N, N), bool)
    for i in range(N - 1):
        chain[i, i + 1] = chain[i + 1, i] = True
    print(f"\nLast model: {int(adj.sum() // 2)} edges; "
          f"{int((adj & chain).sum() // 2)} of the {N - 1} objective couplings (x_i, x_i+1) "
          f"fall inside the learned groups")

    plot_precision_heatmap(np.asarray(last["partial_correlation"]),
                           save_path=os.path.join(outdir, "precision_heatmap.pdf"))
    plot_partial_correlation_network(last,
                                     save_path=os.path.join(outdir, "partial_correlation_network.pdf"))
    plot_gaussian_parameter_evolution(evo,
                                      save_path=os.path.join(outdir, "gaussian_parameters.pdf"))
    print(f"\nFigures written to {os.path.abspath(outdir)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
