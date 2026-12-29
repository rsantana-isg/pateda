"""
Analysing the regular-vine models of a copula EDA (User Guide, Sec. 9.4)

A vine-copula EDA does not learn a single covariance matrix but a cascade of trees, each
level pairing (conditional) variables through a bivariate copula.  The knowledge-extraction
module reports, from the models cached along one run,

* which pairs are linked in the first tree T1 (the strongest unconditional dependencies),
* which copula family (Gaussian, Clayton, Gumbel, Frank, ...) was selected, overall and
  along the generations,
* the strength of dependence (Kendall's tau) at each tree level, and
* how the vine evolves along the search.

The objective is the Rosenbrock function (maximization form), whose terms couple
consecutive variables, so the strongest dependencies are expected between neighbours.

Requires ``pyvinecopulib`` (``pip install pyvinecopulib``).

Run:
    python3 vine_copula_analysis.py [output_dir]

References:
    T. Bedford and R. M. Cooke (2002). Vines -- a new graphical model for dependent random
        variables. Annals of Statistics 30(4).
    R. Salinas-Gutierrez, A. Hernandez-Aguirre, E. Villa-Diharce (2010). D-vine EDAs: a new
        estimation of distribution algorithm based on regular vines. GECCO 2010.
    T. Nagler and T. Vatter. pyvinecopulib: a Python interface to vinecopulib.
"""
import os
import sys
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")

try:
    import pyvinecopulib  # noqa: F401
except ImportError:  # pragma: no cover
    print("This example requires 'pyvinecopulib' (pip install pyvinecopulib).")
    sys.exit(0)

from pateda import VineEDA
from pateda.knowledge_extraction import (
    analyze_vine, vine_evolution,
    plot_vine_first_tree, plot_family_composition, plot_tau_by_tree, plot_vine_evolution,
)

warnings.filterwarnings("ignore")
N = 6


def rosenbrock_max(x):
    return -float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def main(outdir="."):
    os.makedirs(outdir, exist_ok=True)
    alg = VineEDA(n_vars=N, bounds=(-2.0, 2.0), fitness_func=rosenbrock_max,
                  pop_size=200, n_gen=8, random_seed=1)
    stats, cache = alg.run(cache_models=True)       # keep the vine learned in every generation
    print(f"Best Rosenbrock value found: {-stats.best_fitness_overall:.4f} (optimum 0)")

    last = cache.models[-1]
    report = analyze_vine(last)
    print(f"\nLast generation: vine over {report['n_vars']} variables, "
          f"truncation level {report['effective_truncation']}")
    print("Family composition:", report["family_composition"])
    print("Kendall tau by tree:", report["tau_by_tree"])

    plot_vine_first_tree(last, save_path=os.path.join(outdir, "vine_first_tree.pdf"))
    plot_family_composition(last, save_path=os.path.join(outdir, "vine_families.pdf"))
    plot_tau_by_tree(last, save_path=os.path.join(outdir, "vine_tau_by_tree.pdf"))
    plot_vine_evolution(vine_evolution(cache.models),
                        save_path=os.path.join(outdir, "vine_evolution.pdf"))
    print(f"\nFigures written to {os.path.abspath(outdir)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
