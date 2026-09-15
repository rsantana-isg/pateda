#!/usr/bin/env python3
"""End-to-end: does ESS-preserving fitness weighting improve MN-FDA at large n?

The power analysis (scripts/mnfda_signal_boost.py) showed that ESS-preserving
weighting (proportional, ESS-targeted Boltzmann) ~doubles the detection
noncentrality lambda = 2*ESS*MI_true at n=300 vs the uniform default. Here we test
whether that translates into better MN-FDA optimization on structured problems at
n in {100, 300, 625}, with pop 1000 (the PBO n=625 setting).

Non-uniform weighting is paired with ``use_ess=True`` so the chi-square statistic
uses the effective sample size (correct calibration under weighting).

Compares (Kruskal-Wallis + Dunn): uniform (current), proportional+ESS,
boltzmann_ess(0.7)+ESS. Runs in parallel across CPUs.

Usage (positional, seed first)::

    python3 scripts/validate_mnfda_weighting.py SEED [NSEEDS] [POP] [NGEN] [OUTDIR]
"""
import os
import sys
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats as scipy_stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

# (label -> (selection_weighting, beta, use_ess))
CONFIGS = [
    ("uniform", ("uniform", 1.0, False)),
    ("proportional+ESS", ("proportional", 1.0, True)),
    ("ranking1.8+ESS", ("ranking", 1.8, True)),
    ("log+ESS", ("log", 1.0, True)),
    ("boltz_ess0.7+ESS", ("boltzmann_ess", 0.7, True)),
]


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
    prob, cfg_label, wmode, beta, use_ess, n, pop, n_gen, seed = task
    from pateda import MNFDA
    obj, k = PROBLEMS[prob]
    opt = (n // k) * (1.0 if k == 3 else float(k))       # dec3: 1/block; trap5: 5/block
    alg = MNFDA(n_vars=n, cardinality=2, fitness_func=obj, pop_size=pop,
                n_gen=n_gen, random_seed=seed, use_ess=use_ess)
    alg._eda.selection_weighting = wmode
    alg._eda.weighting_beta = beta
    stats, _ = alg.run(verbose=False)
    return (prob, n, cfg_label), float(stats.best_fitness_overall) / opt


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 111
    nseeds = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    pop = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    n_gen = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    outdir = sys.argv[5] if len(sys.argv) > 5 else "results/mnfda_signal_boost"
    os.makedirs(outdir, exist_ok=True)

    # n values per problem (multiples of the block size), ~{100,300,625}
    sizes = {"deceptive3": [99, 300, 624], "trap5": [100, 300, 625]}
    base = np.random.default_rng(seed)

    tasks = []
    for prob in PROBLEMS:
        for n in sizes[prob]:
            for lbl, (wmode, beta, use_ess) in CONFIGS:
                for _ in range(nseeds):
                    tasks.append((prob, lbl, wmode, beta, use_ess, n, pop, n_gen,
                                  int(base.integers(1, 2**31))))

    res = {}
    with ProcessPoolExecutor() as ex:
        for key, val in ex.map(_run, tasks):
            res.setdefault(key, []).append(val)

    rows = [("problem", "n", "config", "mean_best_norm", "std", "kw_p")]
    print(f"{'problem':11s}{'n':>5}{'config':>20}{'mean best/opt':>15}{'std':>8}")
    for prob in PROBLEMS:
        for n in sizes[prob]:
            print("-" * 60)
            groups = [np.array(res[(prob, n, lbl)]) for lbl, _ in CONFIGS]
            try:
                kw_p = scipy_stats.kruskal(*groups).pvalue
            except Exception:
                kw_p = float("nan")
            for (lbl, _), g in zip(CONFIGS, groups):
                print(f"{prob:11s}{n:>5}{lbl:>20}{g.mean():>15.4f}{g.std():>8.4f}")
                rows.append((prob, n, lbl, f"{g.mean():.4f}", f"{g.std():.4f}",
                             f"{kw_p:.3g}"))
            # Dunn: proportional (the existing baseline, index 1) vs every other scheme
            try:
                import scikit_posthocs as sp
                dunn = sp.posthoc_dunn(list(groups))
                base = 1  # "proportional+ESS"
                pairs = "  ".join(
                    f"vs {lbl}={float(dunn.iloc[base, i]):.2g}"
                    for i, (lbl, _) in enumerate(CONFIGS) if i != base)
                print(f"   KW p={kw_p:.3g} | Dunn (proportional {pairs})")
            except Exception:
                print(f"   KW p={kw_p:.3g}")

    with open(os.path.join(outdir, "validation_weighting.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    print(f"\nWrote {outdir}/validation_weighting.csv")


if __name__ == "__main__":
    main()
