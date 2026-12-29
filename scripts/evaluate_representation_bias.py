#!/usr/bin/env python3
"""
Evaluate the effect of problem representation (contiguous vs randomly permuted blocks)
on P3 and GOMEA on Trap5, StepTrap7, and HIFF.

Hypothesis:
    Algorithms based on Linkage Learning (P3 and LT-GOMEA) do not benefit from
    artificial contiguous block bias; their efficiency (in terms of number of
    function evaluations) remains invariant when variables are randomly permuted.
    In contrast, algorithms with explicit contiguous block assumptions (e.g. BMP)
    collapse on permuted representations.

Usage:
    python3 scripts/evaluate_representation_bias.py [--workers 16] [--seeds 1-10]
"""

import os
import sys
import json
import time
import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Any, List, Optional, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Ensure external_code/GOMEA-dev is on path
_GOMEA_DIR = os.path.join(_ROOT, "external_code", "GOMEA-dev")
if _GOMEA_DIR not in sys.path:
    sys.path.insert(0, _GOMEA_DIR)

import numpy as np
import scipy.stats as stats

from scripts.p3_benchmark_problems import get_p3_problem, create_shuffled_problem
from scripts.run_p3_solver import run_p3_external_solver
from scripts.run_gomea_solver import run_gomea_solver


PROBLEMS_DIMS = {
    "Trap5": [20, 40],           # Highest (80) excluded
    "StepTrap7": [21, 42],       # Highest (84) excluded
    "HIFF": [16, 32, 64],        # Highest (128) excluded
}

ALGORITHMS = [
    "p3",       # Parameter-less Population Pyramid
    "gom_lt",   # Linkage Tree GOMEA
    "gom_flt",  # Filtered Linkage Tree GOMEA
    "gom_bmp",  # Block Marginal Product GOMEA (negative control: contiguous bias)
]

DEFAULT_OUT_DIR = os.path.join(_ROOT, "results", "representation_bias_evaluation")


def get_budget_for_dim(dim: int) -> int:
    """Return tiered evaluation budget based on dimension."""
    if dim <= 36:
        return 50000
    elif dim <= 84:
        return 200000
    else:
        return 500000


def get_block_size(problem_name: str) -> int:
    """Get natural block size for BMP."""
    p = problem_name.lower()
    if "trap5" in p:
        return 5
    elif "steptrap7" in p:
        return 7
    elif "hiff" in p:
        return 2
    return 5


def run_single_task(task: Tuple[str, int, str, str, int, int, str]) -> Dict[str, Any]:
    """
    Execute a single benchmark run.

    task: (problem_name, dim, solver, representation, seed, budget, out_dir)
    """
    problem_name, dim, solver, representation, seed, budget, out_dir = task

    is_shuffled = (representation.lower() == "shuffled")
    raw_dir = os.path.join(out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    out_file = os.path.join(
        raw_dir, f"{problem_name}_n{dim}_{solver}_{representation}_s{seed}.json"
    )

    # Check if already computed
    if os.path.exists(out_file):
        try:
            with open(out_file, "r") as f:
                cached = json.load(f)
            if cached.get("success") is not None and cached.get("evaluations") is not None:
                return cached
        except Exception:
            pass

    # Deterministic permutation for this (dim, seed)
    if is_shuffled:
        perm = np.random.default_rng(1000 * dim + seed).permutation(dim)
    else:
        perm = np.arange(dim, dtype=np.int64)

    t0 = time.perf_counter()
    record: Dict[str, Any] = {}

    try:
        if solver == "p3":
            # P3 external C++ solver
            temp_pfile = None
            if is_shuffled:
                temp_pfile = tempfile.NamedTemporaryFile("w", suffix=".perm", delete=False)
                temp_pfile.write(" ".join(map(str, perm)))
                temp_pfile.close()

            res = run_p3_external_solver(
                solver="p3",
                problem=problem_name,
                length=dim,
                seed=seed,
                eval_limit=budget,
                shuffle_variables=is_shuffled,
                permutation_file=temp_pfile.name if is_shuffled else None,
            )

            if temp_pfile and os.path.exists(temp_pfile.name):
                os.unlink(temp_pfile.name)

            record = {
                "solver": "p3",
                "problem": problem_name,
                "length": dim,
                "representation": representation,
                "seed": seed,
                "eval_limit": budget,
                "evaluations": res["evaluations"],
                "evaluations_to_best": res["evaluations_to_best"],
                "best_fitness": res["best_fitness"],
                "success": res["success"],
                "elapsed_seconds": res["elapsed_seconds"],
            }

        else:
            # GOMEA variants
            base_prob = get_p3_problem(problem_name, dim)
            if is_shuffled:
                prob_obj = create_shuffled_problem(base_prob, perm)
            else:
                prob_obj = base_prob

            b_size = get_block_size(problem_name) if solver == "gom_bmp" else None

            res = run_gomea_solver(
                problem=prob_obj,
                length=dim,
                solver=solver,
                seed=seed,
                eval_limit=budget,
                block_size=b_size,
            )

            record = {
                "solver": solver,
                "problem": problem_name,
                "length": dim,
                "representation": representation,
                "seed": seed,
                "eval_limit": budget,
                "evaluations": res["evaluations"],
                "evaluations_to_best": res["evaluations_to_best"],
                "best_fitness": res["best_fitness"],
                "success": res["success"],
                "elapsed_seconds": res["elapsed_seconds"],
            }

    except Exception as e:
        record = {
            "solver": solver,
            "problem": problem_name,
            "length": dim,
            "representation": representation,
            "seed": seed,
            "eval_limit": budget,
            "evaluations": budget,
            "evaluations_to_best": budget,
            "best_fitness": 0.0,
            "success": False,
            "error": str(e),
            "elapsed_seconds": time.perf_counter() - t0,
        }

    # Save raw record
    try:
        with open(out_file, "w") as f:
            json.dump(record, f, indent=2)
    except Exception:
        pass

    return record


def compute_statistics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate records and compute statistical metrics and tests."""
    from collections import defaultdict

    groups = defaultdict(lambda: {"original": [], "shuffled": []})

    for r in records:
        key = (r["problem"], r["length"], r["solver"])
        rep = r["representation"]
        groups[key][rep].append(r)

    rows = []
    for (problem, dim, solver), rep_data in sorted(groups.items()):
        orig_runs = rep_data["original"]
        shuff_runs = rep_data["shuffled"]

        orig_evals = [r["evaluations"] for r in orig_runs]
        shuff_evals = [r["evaluations"] for r in shuff_runs]

        orig_succ = sum(1 for r in orig_runs if r["success"])
        shuff_succ = sum(1 for r in shuff_runs if r["success"])
        n_orig = len(orig_runs)
        n_shuff = len(shuff_runs)

        orig_mean = float(np.mean(orig_evals)) if orig_evals else float("nan")
        orig_std = float(np.std(orig_evals, ddof=1)) if len(orig_evals) > 1 else 0.0
        orig_med = float(np.median(orig_evals)) if orig_evals else float("nan")

        shuff_mean = float(np.mean(shuff_evals)) if shuff_evals else float("nan")
        shuff_std = float(np.std(shuff_evals, ddof=1)) if len(shuff_evals) > 1 else 0.0
        shuff_med = float(np.median(shuff_evals)) if shuff_evals else float("nan")

        ratio = (shuff_mean / orig_mean) if (orig_mean and orig_mean > 0) else float("nan")

        # Statistical significance test (Wilcoxon signed-rank if paired, else Mann-Whitney)
        pval = float("nan")
        if len(orig_evals) == len(shuff_evals) and len(orig_evals) >= 5:
            diffs = [s - o for s, o in zip(shuff_evals, orig_evals)]
            if all(d == 0 for d in diffs):
                pval = 1.0
            else:
                try:
                    _, pval = stats.wilcoxon(orig_evals, shuff_evals)
                except Exception:
                    try:
                        _, pval = stats.mannwhitneyu(orig_evals, shuff_evals, alternative="two-sided")
                    except Exception:
                        pval = float("nan")
        elif len(orig_evals) >= 3 and len(shuff_evals) >= 3:
            try:
                _, pval = stats.mannwhitneyu(orig_evals, shuff_evals, alternative="two-sided")
            except Exception:
                pval = float("nan")

        rows.append({
            "problem": problem,
            "dimension": dim,
            "solver": solver,
            "orig_n": n_orig,
            "orig_success_rate": round(orig_succ / n_orig, 2) if n_orig else 0.0,
            "orig_mean_evals": round(orig_mean, 1),
            "orig_std_evals": round(orig_std, 1),
            "orig_median_evals": round(orig_med, 1),
            "shuff_n": n_shuff,
            "shuff_success_rate": round(shuff_succ / n_shuff, 2) if n_shuff else 0.0,
            "shuff_mean_evals": round(shuff_mean, 1),
            "shuff_std_evals": round(shuff_std, 1),
            "shuff_median_evals": round(shuff_med, 1),
            "ratio_shuff_over_orig": round(ratio, 3) if not np.isnan(ratio) else None,
            "wilcoxon_p_value": round(pval, 4) if not np.isnan(pval) else None,
            "significant_diff_p05": bool(pval < 0.05) if not np.isnan(pval) else False,
        })

    return {"summary_table": rows}


def main():
    parser = argparse.ArgumentParser(description="Evaluate representation bias on Trap5, StepTrap7, HIFF.")
    parser.add_argument("--workers", type=int, default=16, help="Number of parallel worker processes (default: 16)")
    parser.add_argument("--seeds", type=str, default="1-10", help="Seed range or comma list (e.g. 1-10)")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--algorithms", type=str, default=None, help="Comma-separated algorithms to test")
    parser.add_argument("--problems", type=str, default=None, help="Comma-separated problems to test")
    args = parser.parse_args()

    # Parse seeds
    if "-" in args.seeds:
        start_s, end_s = map(int, args.seeds.split("-"))
        seeds = list(range(start_s, end_s + 1))
    else:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    # Filter algorithms
    solvers = ALGORITHMS
    if args.algorithms:
        wanted = [a.strip().lower() for a in args.algorithms.split(",")]
        solvers = [s for s in ALGORITHMS if s in wanted]

    # Filter problems
    problems_dims = PROBLEMS_DIMS
    if args.problems:
        wanted_p = [p.strip().lower() for p in args.problems.split(",")]
        problems_dims = {
            k: v for k, v in PROBLEMS_DIMS.items() if k.lower() in wanted_p
        }

    os.makedirs(args.out_dir, exist_ok=True)

    tasks = []
    for problem, dims in problems_dims.items():
        for dim in dims:
            budget = get_budget_for_dim(dim)
            for solver in solvers:
                for rep in ["original", "shuffled"]:
                    for seed in seeds:
                        tasks.append((problem, dim, solver, rep, seed, budget, args.out_dir))

    total_tasks = len(tasks)
    print(f"=== Problem Representation Bias Evaluation Suite ===")
    print(f"  Problems:     {list(problems_dims.keys())}")
    print(f"  Dimensions:   {problems_dims}")
    print(f"  Algorithms:   {solvers}")
    print(f"  Seeds:        {seeds} ({len(seeds)} runs per setting)")
    print(f"  Total Runs:   {total_tasks}")
    print(f"  Workers:      {args.workers}")
    print(f"  Output Dir:   {args.out_dir}")
    print("=" * 52)

    results = []
    completed = 0
    t_start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_single_task, t): t for t in tasks}

        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            completed += 1
            if completed % 10 == 0 or completed == total_tasks:
                elapsed = time.perf_counter() - t_start
                rate = completed / elapsed if elapsed > 0 else 0
                print(f"[{completed:3d}/{total_tasks}] "
                      f"Done: {res['solver']} on {res['problem']}_n{res['length']} ({res['representation']}, s={res['seed']}) "
                      f"-> evals: {res['evaluations']}, succ: {res['success']} "
                      f"({rate:.1f} runs/s)")

    # Save consolidated all_results.json
    all_json_file = os.path.join(args.out_dir, "all_results.json")
    with open(all_json_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[OK] Consolidated results saved to: {all_json_file}")

    # Compute statistics and generate summary table
    stats_data = compute_statistics(results)
    summary_rows = stats_data["summary_table"]

    # Write summary CSV
    import csv
    summary_csv = os.path.join(args.out_dir, "representation_bias_summary.csv")
    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with open(summary_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"[OK] Summary CSV written to: {summary_csv}")

    # Print summary table to console
    print("\n" + "=" * 115)
    print(f"{'Problem':<11} {'n':<4} {'Solver':<9} | {'Orig Succ':<9} {'Orig Mean':<10} {'Orig Med':<9} | {'Shuff Succ':<10} {'Shuff Mean':<10} {'Shuff Med':<9} | {'Ratio':<7} {'p-val':<7}")
    print("-" * 115)
    for r in summary_rows:
        p_val_str = f"{r['wilcoxon_p_value']:.4f}" if r['wilcoxon_p_value'] is not None else "N/A"
        ratio_str = f"{r['ratio_shuff_over_orig']:.2f}x" if r['ratio_shuff_over_orig'] is not None else "N/A"
        print(f"{r['problem']:<11} {r['dimension']:<4} {r['solver']:<9} | "
              f"{r['orig_success_rate']*100:5.1f}%    {r['orig_mean_evals']:<10.0f} {r['orig_median_evals']:<9.0f} | "
              f"{r['shuff_success_rate']*100:5.1f}%     {r['shuff_mean_evals']:<10.0f} {r['shuff_median_evals']:<9.0f} | "
              f"{ratio_str:<7} {p_val_str:<7}")
    print("=" * 115)


if __name__ == "__main__":
    main()
