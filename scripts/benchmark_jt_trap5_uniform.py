#!/usr/bin/env python3
"""
16-core parallel benchmark of all 11 JT-family EDAs (including JT_scaffold_direct)
on Trap5 (n=50, N=600) with MPC enabled across all algorithms and UNIFORM weighting:

Regimes compared:
 1. Full sampling (partial_sampling=False, mpc=True)
 2. Partial sampling k=4 (inverse_entropy, forbid_current=True, mpc=True)
 3. Partial sampling k=25 (inverse_entropy, forbid_current=True, mpc=True)

Settings:
 - Problem: Trap5 (n=50, target=50.0)
 - Pop size: 600, Generations: 50
 - Treewidth: k=4, Max parents: 5
 - Seeds: 101, 102, 103, 104, 105
 - Replacement: ParentOffspringReplacement (1-to-1 competition against parent)
 - Selection weighting: uniform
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
from pateda.functions.discrete_binary.toy_functions.trap import trap_n
from pateda.algorithms.discrete import (
    JT_EBNA_K2, JT_EBNA_BIC, JT_BOA, JT_LFDA, JT_SARTRE,
    JT_A1_dt, JT_A2_dg, JT_A3_fast, JT_A4_mdl, JT_A5_ndg,
    JT_scaffold_direct,
)

def trap5(x: np.ndarray) -> float:
    return float(trap_n(np.asarray(x, dtype=int), n_trap=5))

ALGORITHMS = {
    "JT_EBNA_K2":         JT_EBNA_K2,
    "JT_EBNA_BIC":        JT_EBNA_BIC,
    "JT_BOA":             JT_BOA,
    "JT_LFDA":            JT_LFDA,
    "JT_SARTRE":          JT_SARTRE,
    "JT_A1_dt":           JT_A1_dt,
    "JT_A2_dg":           JT_A2_dg,
    "JT_A3_fast":         JT_A3_fast,
    "JT_A4_mdl":          JT_A4_mdl,
    "JT_A5_ndg":          JT_A5_ndg,
    "JT_scaffold_direct": JT_scaffold_direct,
}

N_VARS = 50
TARGET_OPT = 50.0
DEFAULT_POP_SIZE = 600
N_GEN = 50
TREEWIDTH_K = 4
MAX_PARENTS = 5
SEEDS = [101, 102, 103, 104, 105]

CONFIGS = [
    ("full", False),
    ("partial_k4", 4),
    ("partial_k25", 25),
]


def run_job(args) -> Dict[str, Any]:
    alg_name, seed, pop_size, config_label, partial_param = args
    cls = ALGORITHMS[alg_name]

    kwargs = dict(
        n_vars=N_VARS,
        cardinality=2,
        fitness_func=trap5,
        pop_size=pop_size,
        n_gen=N_GEN,
        k=TREEWIDTH_K,
        max_parents=MAX_PARENTS,
        random_seed=seed,
        replacement="parent_offspring",
        selection_weighting="uniform",
        partial_sampling=partial_param,
        mpc=True,
    )
    if partial_param is not False:
        kwargs["clique_selection"] = "inverse_entropy"
        kwargs["forbid_current"] = True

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
        "config": config_label,
        "clique_selection": "inverse_entropy" if partial_param is not False else "none",
        "forbid_current": bool(partial_param is not False),
        "mpc": True,
        "partial_sampling": str(partial_param),
        "n_vars": N_VARS,
        "pop_size": pop_size,
        "n_gen": N_GEN,
        "replacement": "parent_offspring",
        "selection_weighting": "uniform",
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
    json_path = os.path.join(out_dir, f"jt_trap50_pop{pop_size}_uniform_weighting_results.json")
    csv_path = os.path.join(out_dir, f"jt_trap50_pop{pop_size}_uniform_weighting_results.csv")

    jobs = [
        (alg, seed, pop_size, config_label, partial_param)
        for config_label, partial_param in CONFIGS
        for alg in ALGORITHMS
        for seed in SEEDS
    ]

    total_runs = len(jobs)
    print(f"Starting parallel benchmark on {n_cpus} workers.")
    print(f"Settings: n={N_VARS}, pop_size={pop_size}, n_gen={N_GEN}, replacement=ParentOffspring, weighting=uniform")
    print(f"Treewidth k={TREEWIDTH_K}, Max parents={MAX_PARENTS}, MPC=True across ALL algorithms")
    print(f"Configs: {CONFIGS}")
    print(f"Algorithms ({len(ALGORITHMS)}): {list(ALGORITHMS.keys())}")
    print(f"Total jobs: {total_runs}")

    results: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=n_cpus) as executor:
        future_map = {executor.submit(run_job, job): job for job in jobs}
        completed_count = 0
        for future in as_completed(future_map):
            completed_count += 1
            res = future.result()
            results.append(res)
            print(f"[{completed_count:3d}/{total_runs:3d}] "
                  f"[{res['algorithm']:<18} | cfg={res['config']:<11}] "
                  f"Seed {res['seed']}: Time={res['elapsed_seconds']:5.2f}s | "
                  f"Fit={res['best_fitness']:5.1f} | Success={res['success']}")

    t_total = time.perf_counter() - t_start
    print(f"\nAll {total_runs} runs finished in {t_total:.1f}s total wall-clock time.")

    # Save detailed CSV
    fieldnames = [
        "algorithm", "seed", "config", "clique_selection", "forbid_current", "mpc", "partial_sampling",
        "n_vars", "pop_size", "n_gen", "replacement", "selection_weighting",
        "best_fitness", "generation_found", "success", "elapsed_seconds"
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # Aggregate summary
    summary: Dict[str, Dict[str, Any]] = {}
    for config_label, partial_param in CONFIGS:
        summary[config_label] = {}
        for alg in ALGORITHMS:
            runs = [r for r in results if r["algorithm"] == alg and r["config"] == config_label]
            times = [r["elapsed_seconds"] for r in runs]
            fits = [r["best_fitness"] for r in runs]
            succs = [r["success"] for r in runs]
            summary[config_label][alg] = {
                "partial_sampling": str(partial_param),
                "clique_selection": "inverse_entropy" if partial_param is not False else "none",
                "forbid_current": bool(partial_param is not False),
                "mpc": True,
                "mean_time": float(np.mean(times)),
                "std_time": float(np.std(times)),
                "mean_fitness": float(np.mean(fits)),
                "max_fitness": float(np.max(fits)),
                "success_rate": float(np.mean(succs)),
            }

    with open(json_path, "w") as f:
        json.dump({"summary": summary, "runs": results, "total_wall_clock": t_total}, f, indent=2)

    # Print summary tables per config
    for config_label, partial_param in CONFIGS:
        print("\n" + "=" * 85)
        print(f" SUMMARY FOR CONFIG: {config_label} (partial={partial_param}, weighting=uniform, MPC=True)")
        print(f"{'Algorithm':<20} {'Mean Time (s)':>14} {'Std Time':>10} {'Mean Fit':>10} {'Max Fit':>10} {'Success %':>12}")
        print("-" * 85)
        sorted_algs = sorted(summary[config_label].keys(), key=lambda a: summary[config_label][a]["mean_time"])
        for alg in sorted_algs:
            s = summary[config_label][alg]
            print(f"{alg:<20} {s['mean_time']:14.2f} {s['std_time']:10.2f} {s['mean_fitness']:10.2f} {s['max_fitness']:10.2f} {s['success_rate']*100:11.1f}%")
        print("=" * 85)


if __name__ == "__main__":
    main()
