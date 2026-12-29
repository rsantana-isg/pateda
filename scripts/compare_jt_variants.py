"""
Preliminary timing comparison of all JT-family EDA variants on MAX3SAT.

Runs all 14 JT variants (+ 2 MPC convenience classes) on a single MAX3SAT
instance (n=50, clause ratio 4.27) with fixed pop_size=500, n_gen=100,
three seeds, using multiprocessing to saturate available CPUs.

Usage:
    python3 scripts/compare_jt_variants.py [n_cpus]

Output:
    results/jt_timing_comparison/jt_timing_max3sat_n50.csv
    (also prints a summary table to stdout)
"""

import os
import sys
import time
import json
import csv
from multiprocessing import Pool
from typing import Dict, Any, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
from scripts.p3_benchmark_problems import get_p3_problem

from pateda.algorithms.discrete import (
    JT_EBNA_K2, JT_EBNA_BIC, JT_BOA, JT_LFDA, JT_SARTRE,
    JT_A1_dt, JT_A2_dg, JT_A3_fast, JT_A4_mdl, JT_A5_ndg,
    JT_EBNA_K2_MPC, JT_A1_dt_MPC,
)

ALGORITHMS = {
    "JT_EBNA_K2":     JT_EBNA_K2,
    "JT_EBNA_BIC":    JT_EBNA_BIC,
    "JT_BOA":         JT_BOA,
    "JT_LFDA":        JT_LFDA,
    "JT_SARTRE":      JT_SARTRE,
    "JT_A1_dt":       JT_A1_dt,
    "JT_A2_dg":       JT_A2_dg,
    "JT_A3_fast":     JT_A3_fast,
    "JT_A4_mdl":      JT_A4_mdl,
    "JT_A5_ndg":      JT_A5_ndg,
    "JT_EBNA_K2_MPC": JT_EBNA_K2_MPC,
    "JT_A1_dt_MPC":   JT_A1_dt_MPC,
}

N_VARS = 50
POP_SIZE = 500
N_GEN = 100
SEEDS = [111, 112, 113]
PROBLEM_SEED_OFFSET = 10000
K = 4
MAX_PARENTS = 6


def run_single(args: Tuple[str, int]) -> Dict[str, Any]:
    """Run one (algorithm, seed) combination and return timing + fitness."""
    alg_name, seed = args

    prob = get_p3_problem("MAX3SAT", length=N_VARS, seed=seed + PROBLEM_SEED_OFFSET)
    evaluator = prob.eval_fn

    cls = ALGORITHMS[alg_name]

    is_dg = alg_name.startswith("JT_A")
    kwargs = dict(
        n_vars=N_VARS,
        cardinality=2,
        fitness_func=evaluator,
        pop_size=POP_SIZE,
        n_gen=N_GEN,
        k=K,
        max_parents=MAX_PARENTS,
        random_seed=seed,
    )
    if is_dg:
        kwargs["window_size"] = 20

    eda = cls(**kwargs)

    t0 = time.perf_counter()
    stats, _cache = eda.run()
    elapsed = time.perf_counter() - t0

    return {
        "algorithm": alg_name,
        "seed": seed,
        "n_vars": N_VARS,
        "pop_size": POP_SIZE,
        "n_gen": N_GEN,
        "best_fitness": float(stats.best_fitness_overall),
        "generation_found": int(stats.generation_found),
        "elapsed_seconds": round(elapsed, 3),
    }


def main():
    n_cpus = int(sys.argv[1]) if len(sys.argv) > 1 else 16

    out_dir = os.path.join(_ROOT, "results", "jt_timing_comparison")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "jt_timing_max3sat_n50.csv")

    jobs = [(alg, seed) for alg in ALGORITHMS for seed in SEEDS]
    n_jobs = len(jobs)

    print(f"=== JT Variant Timing Comparison ===")
    print(f"  Problem:  MAX3SAT (n={N_VARS}, ratio=4.27)")
    print(f"  Pop size: {POP_SIZE}, Generations: {N_GEN}")
    print(f"  Seeds:    {SEEDS}")
    print(f"  Workers:  {n_cpus}")
    print(f"  Jobs:     {n_jobs} ({len(ALGORITHMS)} algorithms x {len(SEEDS)} seeds)")
    print()

    t_start = time.perf_counter()
    with Pool(processes=n_cpus) as pool:
        results = pool.map(run_single, jobs)
    t_total = time.perf_counter() - t_start

    # Write CSV
    fieldnames = ["algorithm", "seed", "n_vars", "pop_size", "n_gen",
                  "best_fitness", "generation_found", "elapsed_seconds"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    # Print summary table
    print(f"{'Algorithm':<20} {'Mean(s)':>8} {'Std(s)':>8} {'Min(s)':>8} {'Max(s)':>8}  {'BestFit':>8}")
    print("-" * 78)

    by_alg = {}
    for r in results:
        by_alg.setdefault(r["algorithm"], []).append(r)

    rows = []
    for alg_name in ALGORITHMS:
        runs = by_alg[alg_name]
        times = [r["elapsed_seconds"] for r in runs]
        fits = [r["best_fitness"] for r in runs]
        mean_t = np.mean(times)
        std_t = np.std(times, ddof=1) if len(times) > 1 else 0.0
        rows.append((alg_name, mean_t, std_t, min(times), max(times), np.mean(fits)))

    rows.sort(key=lambda x: x[1])
    for alg_name, mean_t, std_t, min_t, max_t, mean_f in rows:
        print(f"{alg_name:<20} {mean_t:8.2f} {std_t:8.2f} {min_t:8.2f} {max_t:8.2f}  {mean_f:8.4f}")

    print(f"\nTotal wall-clock: {t_total:.1f}s")
    print(f"Results saved to: {csv_path}")


if __name__ == "__main__":
    main()
