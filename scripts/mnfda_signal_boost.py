#!/usr/bin/env python3
"""Can ESS-preserving fitness weighting boost true-vs-spurious interaction
discrimination for MN-FDA WITHOUT increasing N? (research follow-up)

Established finding (docs/Enhancing_Discrimination_Interactions.txt): the raw
intra/inter mutual-information ratio -> 1 at large n / small N, and Boltzmann
weighting *collapses the effective sample size* (ESS), inflating the 1/ESS noise
floor. This script tests the theoretically-correct objective instead.

MN-FDA declares an edge from the statistic ``G = 2 * ESS * MI * ln2`` compared to a
chi-square_1 null, so **detection power is set by the noncentrality
lambda = 2 * ESS * MI_true**, NOT by the raw MI ratio. The right question is which
weighting maximizes ESS * MI_true. We therefore measure, on the SAME selected set
(so only the weights differ), for several weighting schemes:

  * ESS (Kish),
  * lambda_intra = mean(G_intra) - 1  (the noncentrality that drives power),
  * recall@5%FPR: fraction of intra-block pairs whose G exceeds the 95th percentile
    of the inter-block G distribution -- i.e. the detection rate at a controlled
    false-positive rate, which is exactly the operating point of the chi-square test.

Schemes: uniform, proportional, boltzmann(beta=0.5), ranking(s=1.8), log,
boltzmann_ess(ESS target 0.7 N).

Usage (positional args, seed first)::

    python3 scripts/mnfda_signal_boost.py SEED [REPS] [OUTDIR]
"""
import os
import sys
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from pateda.learning.utils.mnfda_fast import compute_mi_matrix_fast          # noqa: E402
from pateda.selection.weighting import (                                     # noqa: E402
    compute_selection_probabilities, effective_sample_size_from_p)

_LN2 = math.log(2.0)

# (scheme label -> (mode, beta)) passed to compute_selection_probabilities.
SCHEMES = [
    ("uniform", ("uniform", 1.0)),
    ("proportional", ("proportional", 1.0)),
    ("boltzmann0.5", ("boltzmann", 0.5)),
    ("ranking1.8", ("ranking", 1.8)),
    ("log", ("log", 1.0)),
    ("boltz_ess0.7", ("boltzmann_ess", 0.7)),
]


def _fitness(pop, k):
    n = pop.shape[1]
    fit = np.zeros(pop.shape[0])
    if k == 3:
        for i in range(0, (n // 3) * 3, 3):
            u = pop[:, i:i+3].sum(1)
            fit += np.where(u == 3, 1.0, np.where(u == 2, 0.0, np.where(u == 1, 0.8, 0.9)))
    else:  # k == 5
        for i in range(0, (n // 5) * 5, 5):
            u = pop[:, i:i+5].sum(1)
            fit += np.where(u == 5, 5.0, 4.0 - u)
    return fit


def _run(task):
    prob, k, n, N, scheme_label, mode, beta, seed = task
    rng = np.random.default_rng(seed)
    pop = rng.integers(0, 2, size=(N, n))
    fit = _fitness(pop, k)
    sel = max(10, N // 2)
    top = np.argsort(-fit)[:sel]
    sel_pop, sel_fit = pop[top], fit[top]

    p = compute_selection_probabilities(sel_fit, mode=mode, beta=beta)
    ess = sel if p is None else effective_sample_size_from_p(p)
    weights = None if p is None else p * sel          # count-scale weights

    mi = compute_mi_matrix_fast(sel_pop, np.full(n, 2), weights=weights)
    iu, ju = np.triu_indices(n, 1)
    same = (iu // k) == (ju // k)
    G = 2.0 * ess * mi[iu, ju] * _LN2                 # chi-square statistic per pair
    G_intra, G_inter = G[same], G[~same]

    lam = float(np.mean(G_intra) - 1.0)               # noncentrality proxy
    tau = float(np.percentile(G_inter, 95))           # 5% FPR operating point
    recall = float(np.mean(G_intra > tau))
    return (prob, n, N, scheme_label), (ess, lam, recall,
                                        float(np.mean(mi[iu, ju][same])),
                                        float(np.mean(mi[iu, ju][~same])))


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 111
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    outdir = sys.argv[3] if len(sys.argv) > 3 else "results/mnfda_signal_boost"
    os.makedirs(outdir, exist_ok=True)

    problems = [("deceptive3", 3), ("trap5", 5)]
    n_sizes = [60, 120, 300]        # 300 is the tractable proxy for n=625
    N_sizes = [500, 1000]
    base = np.random.default_rng(seed)

    tasks = []
    for prob, k in problems:
        for n in n_sizes:
            for N in N_sizes:
                for lbl, (mode, beta) in SCHEMES:
                    for _ in range(reps):
                        tasks.append((prob, k, n, N, lbl, mode, beta,
                                      int(base.integers(1, 2**31))))

    agg = {}
    with ProcessPoolExecutor() as ex:
        for key, vals in ex.map(_run, tasks):
            agg.setdefault(key, []).append(vals)

    import csv
    rows = []
    print(f"{'prob':11s}{'n':>5}{'N':>6}{'scheme':>14}{'ESS':>8}"
          f"{'lambda':>9}{'recall@5%FPR':>14}")
    for prob, k in problems:
        for n in n_sizes:
            for N in N_sizes:
                print("-" * 67)
                best = None
                for lbl, _ in SCHEMES:
                    v = np.array(agg[(prob, n, N, lbl)])
                    ess, lam, rec = v[:, 0].mean(), v[:, 1].mean(), v[:, 2].mean()
                    rows.append((prob, n, N, lbl, ess, lam, rec,
                                 v[:, 3].mean(), v[:, 4].mean()))
                    star = ""
                    if best is None or rec > best[1]:
                        best = (lbl, rec)
                    print(f"{prob:11s}{n:>5}{N:>6}{lbl:>14}{ess:>8.1f}"
                          f"{lam:>9.3f}{rec:>14.3f}{star}")
                print(f"   -> best discrimination @ (n={n},N={N}): "
                      f"{best[0]} (recall@5%FPR={best[1]:.3f})")

    with open(os.path.join(outdir, "signal_boost.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["problem", "n", "N", "scheme", "ESS", "lambda",
                    "recall_5pct_FPR", "mean_intra_MI", "mean_inter_MI"])
        w.writerows(rows)
    print(f"\nWrote {outdir}/signal_boost.csv")


if __name__ == "__main__":
    main()
