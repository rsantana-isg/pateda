"""MN-EDA (Kikuchi approximations) on a deceptive additively-decomposable function.

MN-EDA (Santana, 2005, *EDAs with Kikuchi Approximations*) captures the overlapping,
"messy" factorizations that ordinary FDAs cannot, which is exactly what deceptive
additively-decomposable functions need. This script optimizes a concatenated 3-bit
deceptive function with MN-EDA (and the mixture-of-Kikuchi EDA) and compares against
UMDA, which cannot represent the within-block dependencies.

The independent runs (algorithm x seed) are evaluated **in parallel across CPUs**
with a process pool, since Gibbs sampling makes each run relatively expensive.

Run::

    python3 examples/02_discrete_single_objective/markov_networks/mnkikuchi_deceptive.py                 # defaults (n=15, 5 seeds)
    python3 examples/02_discrete_single_objective/markov_networks/mnkikuchi_deceptive.py 18 6 8          # n=18, 6 seeds, 8 workers
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def deceptive3(x):
    """Concatenated 3-bit deceptive trap: block scores 1 at all-ones (global optimum)
    but the gradient points to all-zeros (the deceptive attractor)."""
    x = np.asarray(x, dtype=int)
    total = 0.0
    for i in range(0, (len(x) // 3) * 3, 3):
        u = int(x[i:i + 3].sum())
        total += 1.0 if u == 3 else (0.9 - 0.3 * u)
    return float(total)


def _run_task(task):
    """Module-level worker (picklable): run one (algorithm, seed) and return the
    best fitness. Imports pateda inside the worker so each process is self-contained."""
    algo, seed, n = task
    from pateda import MNEDA, MixKikuchiEDA, UMDA
    common = dict(n_vars=n, cardinality=2, fitness_func=deceptive3, pop_size=250,
                  n_gen=25, random_seed=seed)
    if algo == "UMDA":
        alg = UMDA(**common)
    elif algo == "MN-EDA":
        alg = MNEDA(**common)
    else:  # MIX-KIKUCHI
        alg = MixKikuchiEDA(**common, n_components=2, em_iters=3)
    stats, _ = alg.run(verbose=False)
    return algo, float(stats.best_fitness_overall)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else min(os.cpu_count() or 1, 8)
    optimum = n // 3

    algos = ["UMDA", "MN-EDA", "MIX-KIKUCHI"]
    tasks = [(a, s, n) for a in algos for s in range(n_seeds)]

    print(f"Problem:   concatenated 3-bit deceptive trap")
    print(f"Variables: {n}   (optimum = {optimum})   seeds: {n_seeds}   workers: {workers}\n")

    results = {a: [] for a in algos}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for algo, best in pool.map(_run_task, tasks):
            results[algo].append(best)

    print(f"{'algorithm':16s}{'mean best':>10s}{'std':>8s}{'#optimum':>10s}")
    for a in algos:
        v = np.asarray(results[a])
        print(f"{a:16s}{v.mean():10.3f}{v.std():8.3f}{int((v >= optimum).sum()):10d}")

    print("\nMN-EDA / MIX-KIKUCHI capture the within-block (3-way) dependencies that "
          "UMDA's independence model cannot, so they escape the deceptive attractor.")


if __name__ == "__main__":
    main()
