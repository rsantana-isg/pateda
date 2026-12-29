"""Restart-on-stagnation vs a no-restart baseline on a deceptive function (P4).

Deceptive functions trap a univariate EDA (UMDA) in the all-zeros basin: the
population converges quickly to the deceptive attractor and stalls. An automatic
**restart** (regenerate the population on stagnation, keep the incumbent best, keep
going) gives the search fresh draws that can escape the trap — the discrete-EDA
analogue of CMA-ES automatic restarts.

This script runs UMDA with and without a :class:`StagnationRestart` on a
concatenated 4-bit deceptive trap, over several seeds, and reports the mean best
fitness (the restart variant should win).

Run::

    python3 examples/05_components/restarts_and_budget/eda_restart_deceptive.py            # defaults (n=20, 15 seeds)
    python3 examples/05_components/restarts_and_budget/eda_restart_deceptive.py 24 20
"""
import sys

import numpy as np

from pateda import UMDA, StagnationRestart


def deceptive_trap4(x):
    """Concatenated 4-bit deceptive trap. Each block scores ``u`` (the number of
    ones) if u==4, else ``3 - u`` — so all-ones is the global optimum (4/block)
    but the gradient points to all-zeros (the deceptive attractor)."""
    x = np.asarray(x, dtype=int)
    k = 4
    total = 0.0
    for i in range(0, (len(x) // k) * k, k):
        u = int(x[i:i + k].sum())
        total += k if u == k else (k - 1 - u)
    return float(total)


def run(seed, n, pop, n_gen, with_restart):
    alg = UMDA(n_vars=n, cardinality=2, fitness_func=deceptive_trap4,
               pop_size=pop, n_gen=n_gen, random_seed=seed)
    if with_restart:
        alg._eda.components.restart = StagnationRestart(patience=5, keep_best=True)
    stats, _ = alg.run(verbose=False)
    return stats.best_fitness_overall


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    pop, n_gen = 60, 60
    optimum = (n // 4) * 4                      # all-ones score (4 per block)

    seeds = range(100, 100 + n_seeds)
    base = [run(s, n, pop, n_gen, with_restart=False) for s in seeds]
    rest = [run(s, n, pop, n_gen, with_restart=True) for s in seeds]

    print(f"Problem:         concatenated 4-bit deceptive trap")
    print(f"Variables:       {n}   (optimum = {optimum})")
    print(f"Pop / Gen:       {pop} / {n_gen}   Seeds: {n_seeds}\n")
    print(f"{'':16s}{'mean best':>12s}{'std':>8s}{'#optimum':>10s}")
    for name, vals in [("no restart", base), ("StagnationRestart", rest)]:
        vals = np.asarray(vals)
        print(f"{name:16s}{vals.mean():12.3f}{vals.std():8.3f}"
              f"{int((vals >= optimum).sum()):10d}")
    improvement = np.mean(rest) - np.mean(base)
    print(f"\nRestart improves mean best by {improvement:+.3f} "
          f"({'better' if improvement > 0 else 'not better'}).")


if __name__ == "__main__":
    main()
