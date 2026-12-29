#!/usr/bin/env python3
"""
16-core parallel benchmark of the Tabular Family of JT-EDAs on Deceptive3 (n=60, N=600)
using Full Sampling with Restricted Tournament Replacement (RTR) to test if the
performance difference with Decision-Graph methods is due to RTR.

Algorithms tested:
- JT_EBNA_K2
- JT_EBNA_BIC
- JT_BOA
- JT_LFDA
- JT_SARTRE
- JT_EBNA_K2_MPC

Settings:
- n_vars = 60
- pop_size = 600
- n_gen = 50
- treewidth_k = 3
- max_parents = 5
- window_size = max(15, pop_size // 20) = 30 (identical to decision-graph EDAs)
- rtr = True
- seeds = [101, 102, 103, 104, 105]
"""

import os
import sys
import time
import json
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Any

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
from pateda.functions.discrete_binary.toy_functions.deceptive import deceptive3
from pateda.algorithms.discrete import (
    JT_EBNA_K2, JT_EBNA_BIC, JT_BOA, JT_LFDA, JT_SARTRE,
    JT_EBNA_K2_MPC,
)

TABULAR_ALGORITHMS = {
    "JT_EBNA_K2":     JT_EBNA_K2,
    "JT_EBNA_BIC":    JT_EBNA_BIC,
    "JT_BOA":         JT_BOA,
    "JT_LFDA":        JT_LFDA,
    "JT_SARTRE":      JT_SARTRE,
    "JT_EBNA_K2_MPC": JT_EBNA_K2_MPC,
}

N_VARS = 60
TARGET_OPT = 20.0
DEFAULT_POP_SIZE = 600
N_GEN = 50
TREEWIDTH_K = 3
MAX_PARENTS = 5
SEEDS = [101, 102, 103, 104, 105]


def run_job(args) -> Dict[str, Any]:
    alg_name, seed, pop_size = args
    cls = TABULAR_ALGORITHMS[alg_name]
    window_size = max(15, pop_size // 20)

    kwargs = dict(
        n_vars=N_VARS,
        cardinality=2,
        fitness_func=deceptive3,
        pop_size=pop_size,
        n_gen=N_GEN,
        k=TREEWIDTH_K,
        max_parents=MAX_PARENTS,
        random_seed=seed,
        rtr=True,
        window_size=window_size,
    )

    eda = cls(**kwargs)

    t0 = time.perf_counter()
    stats, _ = eda.run(verbose=False)
    elapsed = time.perf_counter() - t0

    best_fit = float(stats.best_fitness_overall)
    gen_found = int(stats.generation_found)
    success = bool(np.isclose(best_fit, TARGET_OPT, atol=1e-5))

    return {
        "algorithm": alg_name,
        "seed": seed,
        "n_vars": N_VARS,
        "pop_size": pop_size,
        "n_gen": N_GEN,
        "window_size": window_size,
        "best_fitness": best_fit,
        "generation_found": gen_found,
        "success": success,
        "elapsed_seconds": round(elapsed, 3),
    }


def main():
    pop_size = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_POP_SIZE
    n_cpus = 16
    window_size = max(15, pop_size // 20)
    out_dir = os.path.join(_ROOT, "results", "jt_timing_comparison")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, f"jt_tabular_rtr_pop{pop_size}_results.json")
    csv_path = os.path.join(out_dir, f"jt_tabular_rtr_pop{pop_size}_results.csv")

    jobs = [(alg, seed, pop_size) for alg in TABULAR_ALGORITHMS for seed in SEEDS]
    n_jobs = len(jobs)

    print("=" * 85)
    print(f" 16-CPU PARALLEL BENCHMARK: TABULAR JT-EDAs with RTR on Deceptive3 (n={N_VARS})")
    print(f" Parameters: pop_size={pop_size}, n_gen={N_GEN}, treewidth_k={TREEWIDTH_K}, max_parents={MAX_PARENTS}")
    print(f" Replacement: Restricted Tournament Replacement (RTR) with window_size={window_size}")
    print(f" Total jobs: {n_jobs} ({len(TABULAR_ALGORITHMS)} algs x {len(SEEDS)} seeds)")
    print(f" Using {n_cpus} parallel workers.")
    print("=" * 85)

    t_start = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=n_cpus) as executor:
        futures = {executor.submit(run_job, j): j for j in jobs}
        for future in as_completed(futures):
            res = future.result()
            results.append(res)
            print(f"  [{res['algorithm']:15s} + RTR] Seed {res['seed']}: Time={res['elapsed_seconds']:5.2f}s | "
                  f"Fit={res['best_fitness']:5.2f} | Success={res['success']}")

    t_total = time.perf_counter() - t_start
    print(f"\nAll {n_jobs} runs finished in {t_total:.1f}s total wall-clock time.")

    # Save CSV
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "algorithm", "seed", "n_vars", "pop_size", "n_gen", "window_size",
            "best_fitness", "generation_found", "success", "elapsed_seconds"
        ])
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    # Aggregate
    summary = {}
    for alg in TABULAR_ALGORITHMS:
        runs = [r for r in results if r["algorithm"] == alg]
        times = [r["elapsed_seconds"] for r in runs]
        fits = [r["best_fitness"] for r in runs]
        succs = [r["success"] for r in runs]
        summary[alg] = {
            "mean_time": float(np.mean(times)),
            "std_time": float(np.std(times)),
            "mean_fitness": float(np.mean(fits)),
            "max_fitness": float(np.max(fits)),
            "success_rate": float(np.mean(succs)),
        }

    with open(json_path, "w") as f:
        json.dump({"summary": summary, "runs": results, "total_wall_clock": t_total}, f, indent=2)

    # Print summary table
    print("\n" + "=" * 85)
    print(" SUMMARY FOR TABULAR JT-EDAs WITH RTR")
    print(f"{'Algorithm':<18} {'Mean Time (s)':>14} {'Std Time':>10} {'Mean Fit':>10} {'Max Fit':>10} {'Success %':>12}")
    print("-" * 85)
    sorted_algs = sorted(summary.keys(), key=lambda a: summary[a]["mean_time"])
    for alg in sorted_algs:
        s = summary[alg]
        print(f"{alg:<18} {s['mean_time']:14.2f} {s['std_time']:10.2f} {s['mean_fitness']:10.2f} {s['max_fitness']:10.2f} {s['success_rate']*100:11.1f}%")
    print("=" * 85)


if __name__ == "__main__":
    main()
