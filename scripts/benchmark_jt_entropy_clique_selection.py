#!/usr/bin/env python3
"""
16-core parallel benchmark of all 12 JT-family EDAs on Deceptive3 (n=60, N=600)
comparing two entropy-based clique selection variants for partial sampling:
 1. Proportional to normalized clique entropy (SampleEntropyCliquePartial / clique_selection="entropy")
 2. Inversely proportional to normalized clique entropy (SampleInvEntropyCliquePartial / clique_selection="inverse_entropy")

Settings:
 - Problem: Deceptive3 (n=60, target=20.0)
 - Pop size: 600, Generations: 50
 - Treewidth: k=3, Max parents: 5
 - Seeds: 101, 102, 103, 104, 105
 - Replacement: ParentOffspringReplacement (1-to-1 competition against parent)
 - Selection weighting: proportional
 - Regime: k=4 and k=30 partial sampling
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
TREEWIDTH_K = 3
MAX_PARENTS = 5
SEEDS = [101, 102, 103, 104, 105]

CONFIGS = [
    ("entropy_k4", "entropy", 4),
    ("entropy_k30", "entropy", 30),
    ("inv_entropy_k4", "inverse_entropy", 4),
    ("inv_entropy_k30", "inverse_entropy", 30),
]


def run_job(args) -> Dict[str, Any]:
    alg_name, seed, pop_size, config_label, sel_mode, k_cliques = args
    cls = ALGORITHMS[alg_name]

    kwargs = dict(
        n_vars=N_VARS,
        cardinality=2,
        fitness_func=deceptive3,
        pop_size=pop_size,
        n_gen=N_GEN,
        k=TREEWIDTH_K,
        max_parents=MAX_PARENTS,
        random_seed=seed,
        replacement="parent_offspring",
        selection_weighting="proportional",
        partial_sampling=k_cliques,
        clique_selection=sel_mode,
        different_cliques=True,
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
        "config": config_label,
        "clique_selection": sel_mode,
        "k_cliques": k_cliques,
        "n_vars": N_VARS,
        "pop_size": pop_size,
        "n_gen": N_GEN,
        "replacement": "parent_offspring",
        "selection_weighting": "proportional",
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
    json_path = os.path.join(out_dir, f"jt_deceptive60_pop{pop_size}_entropy_variants_results.json")
    csv_path = os.path.join(out_dir, f"jt_deceptive60_pop{pop_size}_entropy_variants_results.csv")

    jobs = [
        (alg, seed, pop_size, config_label, sel_mode, k_cliques)
        for config_label, sel_mode, k_cliques in CONFIGS
        for alg in ALGORITHMS
        for seed in SEEDS
    ]
    n_jobs = len(jobs)

    print("=" * 85)
    print(f" 16-CPU PARALLEL BENCHMARK: Entropy-Based Clique Selection on Deceptive3 (n={N_VARS})")
    print(f" Parameters: pop_size={pop_size}, n_gen={N_GEN}, treewidth_k={TREEWIDTH_K}, max_parents={MAX_PARENTS}")
    print(" Settings: replacement='parent_offspring', selection_weighting='proportional'")
    print(f" Configurations: {[c[0] for c in CONFIGS]}")
    print(f" Total jobs: {n_jobs} ({len(CONFIGS)} configs x {len(ALGORITHMS)} algs x {len(SEEDS)} seeds)")
    print(f" Using {n_cpus} parallel workers.")
    print("=" * 85)

    t_start = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=n_cpus) as executor:
        futures = {executor.submit(run_job, j): j for j in jobs}
        for future in as_completed(futures):
            res = future.result()
            results.append(res)
            print(f"  [{res['algorithm']:15s} | cfg={res['config']:>14s}] "
                  f"Seed {res['seed']}: Time={res['elapsed_seconds']:5.2f}s | "
                  f"Fit={res['best_fitness']:5.2f} | Success={res['success']}")

    t_total = time.perf_counter() - t_start
    print(f"\nAll {n_jobs} runs finished in {t_total:.1f}s total wall-clock time.")

    # Save CSV
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "algorithm", "seed", "config", "clique_selection", "k_cliques", "n_vars", "pop_size", "n_gen",
            "replacement", "selection_weighting", "best_fitness", "generation_found",
            "success", "elapsed_seconds"
        ])
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    # Aggregate by (config, algorithm)
    summary = {}
    for config_label, sel_mode, k_cliques in CONFIGS:
        summary[config_label] = {}
        for alg in ALGORITHMS:
            runs = [r for r in results if r["algorithm"] == alg and r["config"] == config_label]
            times = [r["elapsed_seconds"] for r in runs]
            fits = [r["best_fitness"] for r in runs]
            succs = [r["success"] for r in runs]
            summary[config_label][alg] = {
                "clique_selection": sel_mode,
                "k_cliques": k_cliques,
                "mean_time": float(np.mean(times)),
                "std_time": float(np.std(times)),
                "mean_fitness": float(np.mean(fits)),
                "max_fitness": float(np.max(fits)),
                "success_rate": float(np.mean(succs)),
            }

    with open(json_path, "w") as f:
        json.dump({"summary": summary, "runs": results, "total_wall_clock": t_total}, f, indent=2)

    # Print summary tables per config
    for config_label, sel_mode, k_cliques in CONFIGS:
        print("\n" + "=" * 85)
        print(f" SUMMARY FOR CONFIG: {config_label} (mode={sel_mode}, k={k_cliques})")
        print(f"{'Algorithm':<18} {'Mean Time (s)':>14} {'Std Time':>10} {'Mean Fit':>10} {'Max Fit':>10} {'Success %':>12}")
        print("-" * 85)
        sorted_algs = sorted(summary[config_label].keys(), key=lambda a: summary[config_label][a]["mean_time"])
        for alg in sorted_algs:
            s = summary[config_label][alg]
            print(f"{alg:<18} {s['mean_time']:14.2f} {s['std_time']:10.2f} {s['mean_fitness']:10.2f} {s['max_fitness']:10.2f} {s['success_rate']*100:11.1f}%")
        print("=" * 85)


if __name__ == "__main__":
    main()
