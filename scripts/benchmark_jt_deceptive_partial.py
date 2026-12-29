#!/usr/bin/env python3
"""
16-core parallel benchmark of 12 JT-family EDAs on Deceptive3 (n=60, N=600)
using block/clique partial sampling with fractions in {1/n, 0.1, 0.5}.

- Fraction 1/n (1/60): 1 clique changed
- Fraction 0.1:        6 cliques changed
- Fraction 0.5:        30 cliques changed

Parallel execution: ProcessPoolExecutor with 16 workers.
"""

import os
import sys
import time
import json
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Any, List

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
from pateda.functions.discrete_binary.toy_functions.deceptive import deceptive3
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

N_VARS = 60
TARGET_OPT = 20.0
DEFAULT_POP_SIZE = 600
N_GEN = 50
K = 3
MAX_PARENTS = 5
SEEDS = [101, 102, 103, 104, 105]

FRACTIONS = [
    ("1/n", 1.0 / N_VARS, 1),
    ("0.1", 0.1, int(round(0.1 * N_VARS))),
    ("0.5", 0.5, int(round(0.5 * N_VARS))),
]


def run_job(args) -> Dict[str, Any]:
    alg_name, seed, pop_size, frac_label, frac_val, k_cliques = args
    cls = ALGORITHMS[alg_name]

    kwargs = dict(
        n_vars=N_VARS,
        cardinality=2,
        fitness_func=deceptive3,
        pop_size=pop_size,
        n_gen=N_GEN,
        k=K,
        max_parents=MAX_PARENTS,
        random_seed=seed,
        partial_sampling=frac_val,
    )
    if alg_name.startswith("JT_A"):
        kwargs["window_size"] = max(15, pop_size // 20)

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
        "fraction_label": frac_label,
        "fraction_value": frac_val,
        "k_cliques": k_cliques,
        "n_vars": N_VARS,
        "pop_size": pop_size,
        "n_gen": N_GEN,
        "best_fitness": best_fit,
        "generation_found": gen_found,
        "success": success,
        "elapsed_seconds": round(elapsed, 3),
    }


def main():
    pop_size = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_POP_SIZE
    n_cpus = 16
    out_dir = os.path.join(_ROOT, "results", "jt_timing_comparison")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, f"jt_deceptive60_pop{pop_size}_partial_results.json")
    csv_path = os.path.join(out_dir, f"jt_deceptive60_pop{pop_size}_partial_results.csv")

    jobs = [
        (alg, seed, pop_size, frac_label, frac_val, k_cliques)
        for frac_label, frac_val, k_cliques in FRACTIONS
        for alg in ALGORITHMS
        for seed in SEEDS
    ]
    n_jobs = len(jobs)

    print("=" * 85)
    print(f" 16-CPU PARALLEL BENCHMARK: 12 JT-FAMILY EDAs with PARTIAL SAMPLING on Deceptive3 (n={N_VARS})")
    print(f" Parameters: pop_size={pop_size}, n_gen={N_GEN}, k={K}, max_parents={MAX_PARENTS}")
    print(f" Fractions: {[(fl, kc) for fl, fv, kc in FRACTIONS]}")
    print(f" Total jobs: {n_jobs} ({len(FRACTIONS)} fractions x {len(ALGORITHMS)} algs x {len(SEEDS)} seeds)")
    print(f" Using {n_cpus} parallel workers.")
    print("=" * 85)

    t_start = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=n_cpus) as executor:
        futures = {executor.submit(run_job, j): j for j in jobs}
        for future in as_completed(futures):
            res = future.result()
            results.append(res)
            print(f"  [{res['algorithm']:15s} | frac={res['fraction_label']:>4s} (k={res['k_cliques']:2d})] "
                  f"Seed {res['seed']}: Time={res['elapsed_seconds']:5.2f}s | "
                  f"Fit={res['best_fitness']:5.2f} | Success={res['success']}")

    t_total = time.perf_counter() - t_start
    print(f"\nAll {n_jobs} runs finished in {t_total:.1f}s total wall-clock time.")

    # Save CSV
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "algorithm", "seed", "fraction_label", "fraction_value", "k_cliques",
            "n_vars", "pop_size", "n_gen", "best_fitness", "generation_found",
            "success", "elapsed_seconds"
        ])
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    # Aggregate by (fraction, algorithm)
    summary = {}
    for frac_label, frac_val, k_cliques in FRACTIONS:
        summary[frac_label] = {}
        for alg in ALGORITHMS:
            runs = [r for r in results if r["algorithm"] == alg and r["fraction_label"] == frac_label]
            times = [r["elapsed_seconds"] for r in runs]
            fits = [r["best_fitness"] for r in runs]
            succs = [r["success"] for r in runs]
            summary[frac_label][alg] = {
                "k_cliques": k_cliques,
                "mean_time": float(np.mean(times)),
                "std_time": float(np.std(times)),
                "mean_fitness": float(np.mean(fits)),
                "max_fitness": float(np.max(fits)),
                "success_rate": float(np.mean(succs)),
            }

    with open(json_path, "w") as f:
        json.dump({"summary": summary, "runs": results, "total_wall_clock": t_total}, f, indent=2)

    # Print summary tables per fraction
    for frac_label, frac_val, k_cliques in FRACTIONS:
        print("\n" + "=" * 85)
        print(f" SUMMARY FOR FRACTION: {frac_label} (k={k_cliques} cliques modified)")
        print(f"{'Algorithm':<18} {'Mean Time (s)':>14} {'Std Time':>10} {'Mean Fit':>10} {'Max Fit':>10} {'Success %':>12}")
        print("-" * 85)
        sorted_algs = sorted(summary[frac_label].keys(), key=lambda a: summary[frac_label][a]["mean_time"])
        for alg in sorted_algs:
            s = summary[frac_label][alg]
            print(f"{alg:<18} {s['mean_time']:14.2f} {s['std_time']:10.2f} {s['mean_fitness']:10.2f} {s['max_fitness']:10.2f} {s['success_rate']*100:11.1f}%")
        print("=" * 85)


if __name__ == "__main__":
    main()
