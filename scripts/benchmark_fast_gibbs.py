#!/usr/bin/env python3
"""Benchmark the vectorized Gibbs fast path vs the standard sampler (Problem P8).

Measures, as a function of the number of variables n:
  (1) sampling wall-time  (standard per-sample loop vs vectorized batched chains);
  (2) distribution quality (max marginal error vs the exact marginals on an
      independent-variable model where the truth is known -- both samplers should
      match the truth up to Monte-Carlo noise);
  (3) optionally, MOA end-to-end best fitness (standard vs vectorized sampler) to
      confirm the acceleration does not change solution quality.

Figures are saved as .eps (no titles).

Usage (positional args, seed first)::

    python3 scripts/benchmark_fast_gibbs.py SEED [NS] [NSAMPLES] [IT] [OUTDIR] [DO_MOA]

    python3 scripts/benchmark_fast_gibbs.py 111
    python3 scripts/benchmark_fast_gibbs.py 111 10,20,40,80 500 3 results/fast_gibbs 1
"""
import os
import sys
import time

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pateda.core.models import MarkovNetworkModel                 # noqa: E402
from pateda.sampling.gibbs import SampleGibbs                     # noqa: E402
from pateda.learning.moa import LearnMOA                          # noqa: E402


def independent_model(probs):
    n = len(probs)
    cliques = np.array([[v] for v in range(n)], dtype=object)
    tables = [np.array([1 - p, p]) for p in probs]
    return MarkovNetworkModel(structure=cliques, parameters=tables,
                              metadata={"model_type": "MOA",
                                        "neighbors": [[] for _ in range(n)]})


def time_sample(sampler, n, model, card, seed):
    t0 = time.perf_counter()
    out = sampler.sample(n, model, card, rng=np.random.default_rng(seed))
    return time.perf_counter() - t0, out


def onemax(x):
    return float(np.sum(x))


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 111
    ns = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [10, 20, 40]
    nsamp = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    IT = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    outdir = sys.argv[5] if len(sys.argv) > 5 else "results/fast_gibbs"
    do_moa = bool(int(sys.argv[6])) if len(sys.argv) > 6 else False
    std_cap = int(sys.argv[7]) if len(sys.argv) > 7 else 40   # skip slow std beyond
    os.makedirs(outdir, exist_ok=True)

    rng = np.random.default_rng(seed)
    print(f"Seed:        {seed}")
    print(f"n values:    {ns}")
    print(f"n_samples:   {nsamp}   IT: {IT}   (std timed only for n<={std_cap})\n")

    rows = []
    print(f"{'n':>5s} {'std(s)':>9s} {'vec(s)':>9s} {'chrom(s)':>9s} "
          f"{'speedup':>8s} {'err_vec':>8s}")
    for n in ns:
        probs = rng.uniform(0.1, 0.9, size=n)
        model = independent_model(probs)
        card = np.full(n, 2)
        vec = SampleGibbs(n_samples=nsamp, IT=IT, vectorized=True)
        t_vec, out_vec = time_sample(vec, n, model, card, seed)
        err_vec = float(np.max(np.abs(out_vec.mean(0) - probs)))
        chrom = SampleGibbs(n_samples=nsamp, IT=IT, chromatic=True)
        t_chrom, out_chrom = time_sample(chrom, n, model, card, seed)
        err_chrom = float(np.max(np.abs(out_chrom.mean(0) - probs)))
        # The standard per-sample loop is O(nsamp * n^2 * ln n) and hangs at large n,
        # so only time it up to std_cap (that is precisely the problem being fixed).
        if n <= std_cap:
            std = SampleGibbs(n_samples=nsamp, IT=IT)
            t_std, out_std = time_sample(std, n, model, card, seed)
            err_std = float(np.max(np.abs(out_std.mean(0) - probs)))
            speed = t_std / t_vec if t_vec > 0 else float("inf")
            print(f"{n:5d} {t_std:9.3f} {t_vec:9.4f} {t_chrom:9.4f} "
                  f"{speed:7.0f}x {err_vec:8.4f}")
        else:
            t_std, err_std, speed = float("nan"), float("nan"), float("nan")
            print(f"{n:5d} {'skipped':>9s} {t_vec:9.4f} {t_chrom:9.4f} "
                  f"{'--':>8s} {err_vec:8.4f}")
        rows.append((n, t_std, t_vec, t_chrom, speed, err_std, err_vec, err_chrom))

    # --- write CSV ---
    import csv
    with open(os.path.join(outdir, "fast_gibbs_timing.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "std_s", "vec_s", "chrom_s", "speedup_vec",
                    "err_std", "err_vec", "err_chrom"])
        w.writerows(rows)

    # --- figure 1: time vs n (log-log) ---
    ns_a = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(ns_a, [r[1] for r in rows], "o-", label="standard (per-sample loop)")
    ax.plot(ns_a, [r[2] for r in rows], "s-", label="vectorized (batched chains)")
    ax.plot(ns_a, [r[3] for r in rows], "^-", label="chromatic (blocked)")
    ax.set_xlabel("number of variables n", fontsize=12)
    ax.set_ylabel("sampling time (s)", fontsize=12)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.tick_params(labelsize=11); ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fast_gibbs_time.eps"))

    # --- figure 2: distribution quality vs n ---
    fig2, ax2 = plt.subplots(figsize=(5, 3.4))
    ax2.plot(ns_a, [r[6] for r in rows], "s-", label="vectorized")
    ax2.plot(ns_a, [r[7] for r in rows], "^-", label="chromatic")
    ax2.set_xlabel("number of variables n", fontsize=12)
    ax2.set_ylabel("max marginal error vs exact", fontsize=12)
    ax2.set_xscale("log")
    ax2.tick_params(labelsize=11); ax2.legend(fontsize=9)
    fig2.tight_layout()
    fig2.savefig(os.path.join(outdir, "fast_gibbs_quality.eps"))

    speeds = [r[4] for r in rows if r[4] == r[4]]      # drop nan (skipped std)
    errs = [r[6] for r in rows] + [r[7] for r in rows]
    print(f"\nMean vectorized speedup (n<={std_cap}): "
          f"{np.mean(speeds) if speeds else float('nan'):.0f}x   "
          f"(fast paths match the exact marginals: max err {np.max(errs):.3f})")

    # --- optional: MOA end-to-end solution quality (std vs vec sampler) ---
    if do_moa:
        from pateda.core.eda import EDA
        from pateda.core.components import EDAComponents
        from pateda.seeding.random_init import RandomInit
        from pateda.selection.truncation import TruncationSelection
        from pateda.replacement.elitist import ElitistReplacement
        from pateda.stop_conditions.max_generations import MaxGenerations
        print("\nMOA end-to-end (best OneMax fitness / n), standard vs vectorized:")
        for n in ns:
            card = np.full(n, 2)
            res = {}
            for tag, vflag in [("std", False), ("vec", True)]:
                comp = EDAComponents(
                    seeding=RandomInit(),
                    selection=TruncationSelection(ratio=0.5),
                    learning=LearnMOA(),
                    sampling=SampleGibbs(n_samples=200, IT=IT, vectorized=vflag),
                    stop_condition=MaxGenerations(15),
                    replacement=ElitistReplacement(n_elite=1))
                eda = EDA(200, n, onemax, card, comp, random_seed=seed)
                stats, _ = eda.run(verbose=False)
                res[tag] = stats.best_fitness_overall / n
            print(f"  n={n:4d}  std={res['std']:.3f}  vec={res['vec']:.3f}")

    print(f"\nWrote {outdir}/fast_gibbs_timing.csv, fast_gibbs_time.eps, "
          f"fast_gibbs_quality.eps")


if __name__ == "__main__":
    main()
