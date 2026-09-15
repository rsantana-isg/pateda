#!/usr/bin/env python3
"""Does the empirical permutation null improve MN-FDA end-to-end? (permutation test)

Idea (user): build a marginal-matched null MI by permuting each column, and detect
edges from that empirical null instead of the asymptotic chi-square. The prototype
showed the asymptotic chi-square is well-calibrated at balanced marginals but becomes
mis-calibrated at *skewed* marginals (near convergence), where the permutation null
stays calibrated. This tests whether that helps actual optimization at large n.

Holds weighting fixed at the MN-FDA baseline (fitness-proportional + use_ess) and
compares chi-square vs permutation-null edge detection, n in {100, 300, 625}, pop
1000, Kruskal-Wallis. Parallel across CPUs.

Usage (positional, seed first)::

    python3 scripts/validate_mnfda_permnull.py SEED [NSEEDS] [POP] [NGEN] [OUTDIR]
"""
import os
import sys
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats as scipy_stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

CONFIGS = [("chi2 (baseline)", False), ("permutation_null", True)]


def deceptive3(x):
    x = np.asarray(x, int); t = 0.0
    for i in range(0, (len(x) // 3) * 3, 3):
        u = int(x[i:i+3].sum()); t += 1.0 if u == 3 else (0.9 - 0.3 * u)
    return float(t)


def trap5(x):
    x = np.asarray(x, int); t = 0.0
    for i in range(0, (len(x) // 5) * 5, 5):
        u = int(x[i:i+5].sum()); t += 5.0 if u == 5 else (4 - u)
    return float(t)


PROBLEMS = {"deceptive3": (deceptive3, 3), "trap5": (trap5, 5)}


def _run(task):
    prob, cfg_label, use_perm, n, pop, n_gen, seed = task
    from pateda import MNFDA
    obj, k = PROBLEMS[prob]
    opt = (n // k) * (1.0 if k == 3 else float(k))
    alg = MNFDA(n_vars=n, cardinality=2, fitness_func=obj, pop_size=pop,
                n_gen=n_gen, random_seed=seed, use_ess=True,
                use_permutation_null=use_perm)
    alg._eda.selection_weighting = "proportional"        # MN-FDA baseline weighting
    stats, _ = alg.run(verbose=False)
    return (prob, n, cfg_label), float(stats.best_fitness_overall) / opt


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 111
    nseeds = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    pop = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    n_gen = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    outdir = sys.argv[5] if len(sys.argv) > 5 else "results/mnfda_signal_boost"
    os.makedirs(outdir, exist_ok=True)

    sizes = {"deceptive3": [99, 300, 624], "trap5": [100, 300, 625]}
    base = np.random.default_rng(seed)

    tasks = []
    for prob in PROBLEMS:
        for n in sizes[prob]:
            for lbl, use_perm in CONFIGS:
                for _ in range(nseeds):
                    tasks.append((prob, lbl, use_perm, n, pop, n_gen,
                                  int(base.integers(1, 2**31))))

    res = {}
    with ProcessPoolExecutor() as ex:
        for key, val in ex.map(_run, tasks):
            res.setdefault(key, []).append(val)

    rows = [("problem", "n", "config", "mean_best_norm", "std", "mannwhitney_p")]
    print(f"{'problem':11s}{'n':>5}{'config':>20}{'mean best/opt':>15}{'std':>8}")
    for prob in PROBLEMS:
        for n in sizes[prob]:
            print("-" * 60)
            g = {lbl: np.array(res[(prob, n, lbl)]) for lbl, _ in CONFIGS}
            try:
                p = scipy_stats.mannwhitneyu(g["chi2 (baseline)"],
                                             g["permutation_null"]).pvalue
            except Exception:
                p = float("nan")
            for lbl, _ in CONFIGS:
                print(f"{prob:11s}{n:>5}{lbl:>20}{g[lbl].mean():>15.4f}{g[lbl].std():>8.4f}")
                rows.append((prob, n, lbl, f"{g[lbl].mean():.4f}",
                             f"{g[lbl].std():.4f}", f"{p:.3g}"))
            delta = g["permutation_null"].mean() - g["chi2 (baseline)"].mean()
            print(f"   delta(perm - chi2) = {delta:+.4f}   Mann-Whitney p = {p:.3g}")

    with open(os.path.join(outdir, "validation_permnull.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    print(f"\nWrote {outdir}/validation_permnull.csv")


if __name__ == "__main__":
    main()
