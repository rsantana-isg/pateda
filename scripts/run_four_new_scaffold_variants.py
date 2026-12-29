#!/usr/bin/env python3
"""
Benchmark execution script for the 4 newly designed JT Scaffold Variants:
1. jt_scaffold_accumnmi_gtest (Accumulated NMI + G-test)
2. jt_scaffold_mpc_clique_gom (MPC Backbone + Clique Partial Sampling / GOM)
3. jt_scaffold_mpc_diagnosed_accumbp (MPC Discrepancy Attribution & Deception Shattering)
4. jt_scaffold_omnibus (Comprehensive Unified Architecture)

Evaluates on the exact same 8 problem benchmark configurations and seeds as the previous 15 variants,
and computes comparative performance and structural metrics.
"""

import sys
import os
import json
import time
import argparse
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts.run_jt_scaffold_variants_comparison import run_single_scaffold_experiment

NEW_VARIANTS = [
    "jt_scaffold_accumnmi_gtest",
    "jt_scaffold_mpc_clique_gom",
    "jt_scaffold_mpc_diagnosed_accumbp",
    "jt_scaffold_omnibus",
]

ALL_8_PROBLEMS = [
    ("Trap5", 20, 25000),
    ("Trap5", 40, 50000),
    ("Trap5", 80, 150000),
    ("StepTrap7", 21, 50000),
    ("StepTrap7", 42, 150000),
    ("Ising", 36, 25000),
    ("Ising", 64, 50000),
    ("HIFF", 64, 150000),
]


def run_benchmark(
    problem_configs: List[Tuple[str, int, int]],
    algorithms: List[str],
    seeds: List[int],
    out_dir: str = "results/four_new_scaffold_variants",
    max_workers: int = 16,
) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    tasks = []

    for prob_name, dim, limit in problem_configs:
        for algo in algorithms:
            for s in seeds:
                tasks.append(
                    (algo, prob_name, dim, s, limit, None, 200, 4, 1, True, "proportional", False)
                )

    print(f"\n=======================================================")
    print(f"Launching Benchmark: 4 New Scaffold Variants")
    print(f"Total Runs: {len(tasks)} across {max_workers} CPU workers")
    print(f"Problems ({len(problem_configs)}): {[f'{p[0]}_d{p[1]}' for p in problem_configs]}")
    print(f"Algorithms ({len(algorithms)}): {algorithms}")
    print(f"Seeds ({len(seeds)}): {seeds}")
    print(f"=======================================================\n")

    results = []
    t_start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(run_single_scaffold_experiment, *t): t for t in tasks
        }
        done_count = 0
        for future in as_completed(future_map):
            task_info = future_map[future]
            try:
                res = future.result()
                results.append(res)
                fname = f"res_{res['problem']}_d{res['length']}_{res['solver']}_s{res['seed']}.json"
                with open(os.path.join(out_dir, fname), "w") as f:
                    json.dump(res, f, indent=2)
            except Exception as e:
                print(f"Error on {task_info[0]} {task_info[1]}_d{task_info[2]} seed={task_info[3]}: {e}")
            done_count += 1
            if done_count % 10 == 0 or done_count == len(tasks):
                elapsed = time.perf_counter() - t_start
                rate = done_count / max(1e-6, elapsed)
                rem = (len(tasks) - done_count) / max(1e-6, rate)
                print(f"[{done_count}/{len(tasks)}] finished in {elapsed:.1f}s ({rate:.1f} runs/s, est. {rem:.1f}s left)")

    df = pd.DataFrame(results)
    csv_path = os.path.join(out_dir, "new_variants_benchmark_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved raw results to {csv_path}")

    # Generate aggregated summary
    summary_rows = []
    for (prob, dim, solver), group in df.groupby(["problem", "length", "solver"]):
        n_runs = len(group)
        n_succ = group["success"].sum()
        succ_rate = n_succ / n_runs
        med_evals = group.loc[group["success"], "evaluations"].median() if n_succ > 0 else group["evaluations"].median()
        mean_evals = group["evaluations"].mean()
        mean_best = group["best_fitness"].mean()
        mean_prec = group["precision"].mean()
        mean_rec = group["recall"].mean()
        mean_tp = group["tp_edges"].mean()
        mean_fp = group["fp_edges"].mean()
        mean_sec = group["elapsed_seconds"].mean()

        summary_rows.append({
            "problem": prob,
            "dim": dim,
            "solver": solver,
            "runs": n_runs,
            "successes": n_succ,
            "success_rate": round(succ_rate, 3),
            "median_evals": round(med_evals, 1),
            "mean_evals": round(mean_evals, 1),
            "mean_best_fitness": round(mean_best, 5),
            "precision": round(mean_prec, 3),
            "recall": round(mean_rec, 3),
            "tp_edges": round(mean_tp, 1),
            "fp_edges": round(mean_fp, 1),
            "mean_runtime_s": round(mean_sec, 3),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(out_dir, "new_variants_benchmark_summary.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"Summary saved to {summary_csv}")

    return summary_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark 4 New Scaffold Variants")
    parser.add_argument("--workers", type=int, default=16, help="Number of workers")
    parser.add_argument("--seeds", type=str, default="1,2,3,4,5", help="Seeds")
    args = parser.parse_args()

    seed_list = [int(s.strip()) for s in args.seeds.split(",")]
    run_benchmark(
        problem_configs=ALL_8_PROBLEMS,
        algorithms=NEW_VARIANTS,
        seeds=seed_list,
        max_workers=args.workers,
    )
