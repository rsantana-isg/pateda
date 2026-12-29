"""
Dependency analysis and response to selection (User Guide, Secs. 9.1-9.2)

Two families of diagnostics that can be computed from a single cached EDA run:

* Dependency analysis -- the correlation matrix of the (selected) population and its
  significant pairs show which variables the search distribution has become dependent on.
  On a concatenation of deceptive blocks the significant pairs concentrate inside blocks.
* Fitness measures of the selection process -- the response to selection R(t) =
  f(t+1) - f(t), the amount of selection S(t) = f_selected(t) - f(t), and the realized
  heritability b(t) = R(t) / S(t) quantify how much of the selection pressure is realized
  as progress (Muehlenbein, 1997).

Run:
    python3 dependency_and_selection_analysis.py [output_dir]
Figures are written to ``output_dir`` (default: current directory) as PDF.

References:
    H. Muehlenbein (1997). The equation for response to selection and its use for
        prediction. Evolutionary Computation 5(3).
    R. Santana, P. Larranaga, J. A. Lozano (2005). Interactions and dependencies in
        estimation of distribution algorithms. IEEE CEC 2005.
"""
import os
import sys
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pateda import EBNA
from pateda.core.components import CacheConfig
from pateda.knowledge_extraction import (
    compute_correlation_matrix, response_to_selection, amount_of_selection,
    realized_heritability,
)
from pateda.functions.discrete_binary.toy_functions.additive_decomposable import decep3

# Converged populations contain constant columns, for which a correlation is undefined.
warnings.filterwarnings("ignore", message=".*constant.*")

N_VARS, POP, N_GEN, BLOCK = 15, 500, 14, 3


def main(outdir="."):
    os.makedirs(outdir, exist_ok=True)
    alg = EBNA(n_vars=N_VARS, cardinality=2, fitness_func=lambda x: decep3(x, overlap=False),
               pop_size=POP, n_gen=N_GEN, selection_ratio=0.5, max_parents=2, random_seed=3)
    _, cache = alg.run(cache_config=CacheConfig(cache_populations=True, cache_fitness=True,
                                                cache_selections=True))
    pops = cache.populations
    fit = [np.asarray(f, dtype=float).reshape(-1) for f in cache.fitness_values]
    n_gen = len(pops)

    # ---- 1. dependency analysis -------------------------------------------------------
    true = np.zeros((N_VARS, N_VARS), bool)
    for s in range(0, N_VARS, BLOCK):
        true[s:s + BLOCK, s:s + BLOCK] = True
    np.fill_diagonal(true, False)

    print(f"{'gen':>4}{'significant pairs':>20}{'inside true blocks':>22}")
    chosen = [0, 3, 6, n_gen - 2]
    mats = {}
    for g in chosen:
        res = compute_correlation_matrix(cache.selected_populations[g], method="pearson")
        sig = np.zeros((N_VARS, N_VARS), bool)
        for i, j, _value in res["significant_pairs"]:
            sig[i, j] = sig[j, i] = True
        print(f"{g:>4}{res['n_significant']:>20}{int((sig & true).sum() // 2):>22}")
        mats[g] = np.abs(np.nan_to_num(res["correlation_matrix"]))

    fig, axes = plt.subplots(1, len(chosen), figsize=(4 * len(chosen), 3.6))
    for ax, g in zip(axes, chosen):
        im = ax.imshow(mats[g], vmin=0, vmax=1, cmap="viridis")
        ax.set_xlabel(f"variable (generation {g})", fontsize=13)
        ax.tick_params(labelsize=11)
    axes[0].set_ylabel("variable", fontsize=13)
    fig.colorbar(im, ax=axes, shrink=0.85, label="|correlation| (selected set)")
    fig.savefig(os.path.join(outdir, "dependency_correlation.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ---- 2. response to selection -----------------------------------------------------
    R, S, b = [], [], []
    for t in range(n_gen - 1):
        f_t, f_next = fit[t], fit[t + 1]
        sel_idx = np.argsort(-f_t)[:POP // 2]                    # truncation selection (max.)
        R.append(response_to_selection(f_t, f_next, minimize=False)["response"])
        s = amount_of_selection(f_t, sel_idx)
        S.append(abs(s["selection_differential"]))
        b.append(realized_heritability(f_t[sel_idx], f_next, f_t)["heritability"])

    print(f"\n{'gen':>4}{'R(t)':>10}{'S(t)':>10}{'b(t)':>10}")
    for t in range(0, n_gen - 1, 2):
        print(f"{t:>4}{R[t]:>10.3f}{S[t]:>10.3f}{b[t]:>10.3f}")

    gens = np.arange(n_gen - 1)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(gens, R, "o-", label="R(t) response")
    ax.plot(gens, S, "s--", label="S(t) amount of selection")
    ax.set_xlabel("generation", fontsize=14)
    ax.set_ylabel("fitness units", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=12)
    fig.savefig(os.path.join(outdir, "response_to_selection.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigures written to {os.path.abspath(outdir)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
