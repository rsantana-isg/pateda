#!/usr/bin/env python3
"""
Empirical Benchmark: Online Univariate Evaluated Seeding vs Standard Initialization
for Bounded-Treewidth Junction Tree EDAs.

Evaluates:
- Functions: OneMax (n=20, n=40) and Trap5 (n=20, n=40)
- Population sizes: N = 10n and N = 50n
- Representative JT Algorithms:
    1. MPC-DiagBP: JT_Scaffold_MPC_Diagnosed_AccumBP
    2. AccNMI-G:   JT_Scaffold_AccumNMI_GTest
    3. NMI-G:      JT_Scaffold_NMI_GTest
- Seeding Methods:
    1. Baseline (Standard Uniform RandomInit)
    2. Online_UV_0.5 (Online Univariate Evaluated Seeding, alpha=0.5)
    3. Online_UV_0.8 (Online Univariate Evaluated Seeding, alpha=0.8)
- Key Metrics Tracked:
    - First Hit Evals (evaluations before hitting optimum for the first time)
    - Success Rate (% runs reaching optimum)
    - Hit in Initialization (% runs solving problem during population seeding)
    - Mean Final Best Fitness
    - Total Evaluations Consumed
"""

import sys
import os
import time
import argparse
from typing import Dict, Any, List, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
for p in (_SRC, _ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from pateda.seeding.random_init import RandomInit
from pateda.seeding.online_univariate_init import OnlineUnivariateInit
from pateda.functions.discrete_binary.toy_functions.trap import trap_n
from pateda.algorithms.discrete import (
    JT_Scaffold_MPC_Diagnosed_AccumBP,
    JT_Scaffold_AccumNMI_GTest,
    JT_Scaffold_NMI_GTest,
)

ALGORITHMS = {
    "MPC-DiagBP": JT_Scaffold_MPC_Diagnosed_AccumBP,
    "AccNMI-G":   JT_Scaffold_AccumNMI_GTest,
    "NMI-G":      JT_Scaffold_NMI_GTest,
}


class EvaluationTracker:
    """Tracks fitness evaluations and records exact evaluation when optimum is first hit."""

    def __init__(self, func, target_opt: float, pop_size: int):
        self.func = func
        self.target_opt = float(target_opt)
        self.pop_size = int(pop_size)
        self.n_evals = 0
        self.first_hit_eval: Optional[int] = None
        self.best_fitness = -float("inf")
        self.best_x = None

    def __call__(self, x):
        self.n_evals += 1
        val = float(self.func(x))
        if val > self.best_fitness:
            self.best_fitness = val
            self.best_x = np.asarray(x).copy()
        if self.first_hit_eval is None and val >= self.target_opt - 1e-6:
            self.first_hit_eval = self.n_evals
        return val


def make_problem(problem_name: str, n_vars: int):
    """Return objective function and target optimum."""
    if problem_name.lower() == "onemax":
        def onemax(x):
            return float(np.sum(x))
        return onemax, float(n_vars)
    elif problem_name.lower() == "trap5":
        if n_vars % 5 != 0:
            raise ValueError(f"Trap5 requires n_vars to be multiple of 5, got {n_vars}")
        def trap(x):
            return float(trap_n(x, n_trap=5))
        return trap, float(n_vars)
    else:
        raise ValueError(f"Unknown problem: {problem_name}")


def run_single_experiment(
    problem_name: str,
    n_vars: int,
    pop_mult: int,
    algo_name: str,
    seeding_name: str,
    seed: int,
    n_gen: int = 50,
) -> Dict[str, Any]:
    """Execute a single run of an algorithm with the specified seeding method."""
    pop_size = pop_mult * n_vars
    raw_func, target_opt = make_problem(problem_name, n_vars)
    tracker = EvaluationTracker(raw_func, target_opt, pop_size)

    # Configure seeding method
    if seeding_name == "Baseline":
        seeder = RandomInit()
    elif seeding_name == "Online_UV_0.5":
        seeder = OnlineUnivariateInit(alpha=0.5, fitness_func=tracker)
    elif seeding_name == "Online_UV_0.8":
        seeder = OnlineUnivariateInit(alpha=0.8, fitness_func=tracker)
    elif seeding_name == "Online_UV_0.2":
        seeder = OnlineUnivariateInit(alpha=0.2, fitness_func=tracker)
    else:
        raise ValueError(f"Unknown seeding method: {seeding_name}")

    algo_cls = ALGORITHMS[algo_name]
    t0 = time.time()
    try:
        eda = algo_cls(
            n_vars=n_vars,
            cardinality=2,
            fitness_func=tracker,
            pop_size=pop_size,
            n_gen=n_gen,
            selection_ratio=0.5,
            seeding=seeder,
            random_seed=seed,
        )
        stats, cache = eda.run(verbose=False)
        elapsed = time.time() - t0
        success = (tracker.best_fitness >= target_opt - 1e-6)
        hit_in_init = (tracker.first_hit_eval is not None and tracker.first_hit_eval <= pop_size)
        evals_to_hit = tracker.first_hit_eval if success else tracker.n_evals

        return {
            "problem": problem_name,
            "dimension": n_vars,
            "pop_mult": pop_mult,
            "pop_size": pop_size,
            "algorithm": algo_name,
            "seeding": seeding_name,
            "seed": seed,
            "success": success,
            "hit_in_init": hit_in_init,
            "evals_to_hit": evals_to_hit,
            "first_hit_eval": tracker.first_hit_eval,
            "total_evals": tracker.n_evals,
            "best_fitness": tracker.best_fitness,
            "target_opt": target_opt,
            "runtime_s": elapsed,
        }
    except Exception as e:
        return {
            "problem": problem_name,
            "dimension": n_vars,
            "pop_mult": pop_mult,
            "pop_size": pop_size,
            "algorithm": algo_name,
            "seeding": seeding_name,
            "seed": seed,
            "success": False,
            "hit_in_init": False,
            "evals_to_hit": tracker.n_evals,
            "first_hit_eval": None,
            "total_evals": tracker.n_evals,
            "best_fitness": tracker.best_fitness,
            "target_opt": target_opt,
            "runtime_s": time.time() - t0,
            "error": str(e),
        }


def main():
    parser = argparse.ArgumentParser(description="Benchmark Online Univariate Seeding for JT-EDAs")
    parser.add_argument("--dims", type=int, nargs="+", default=[20, 40], help="Dimensions (default: 20 40)")
    parser.add_argument("--seeds", type=int, default=10, help="Number of seeds per condition (default: 10)")
    parser.add_argument("--workers", type=int, default=16, help="Process pool workers (default: 16)")
    parser.add_argument("--out", type=str, default="results/online_univariate_init_benchmark.csv", help="Output CSV path")
    args = parser.parse_args()

    problems = ["OneMax", "Trap5"]
    pop_mults = [10, 50]
    algos = ["MPC-DiagBP", "AccNMI-G", "NMI-G"]
    seedings = ["Baseline", "Online_UV_0.5", "Online_UV_0.8"]
    seed_list = list(range(1, args.seeds + 1))

    tasks = []
    for prob in problems:
        for dim in args.dims:
            for pm in pop_mults:
                for algo in algos:
                    for seeding in seedings:
                        for s in seed_list:
                            tasks.append((prob, dim, pm, algo, seeding, s))

    print("=====================================================================")
    print("Online Univariate Seeding Benchmark")
    print(f"Total experimental runs to execute: {len(tasks)}")
    print(f"Problems:    {problems}")
    print(f"Dimensions:  {args.dims}")
    print(f"Pop Mults:   {pop_mults} (10n, 50n)")
    print(f"Algorithms:  {algos}")
    print(f"Seedings:    {seedings}")
    print(f"Workers:     {args.workers}")
    print("=====================================================================")

    results = []
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(run_single_experiment, prob, dim, pm, algo, seeding, s): (prob, dim, pm, algo, seeding, s)
            for prob, dim, pm, algo, seeding, s in tasks
        }
        done_count = 0
        total = len(futures)
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            done_count += 1
            if done_count % 50 == 0 or done_count == total:
                print(f"Progress: [{done_count:4d}/{total:4d}] ({done_count/total*100:5.1f}%) in {time.time()-t_start:5.1f}s")

    df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nSaved raw results to {args.out}")

    # Aggregated Summary Table
    print("\n=========================================================================================")
    print("AGGREGATED SUMMARY TABLE: Baseline vs Online_UV_0.5 vs Online_UV_0.8")
    print("=========================================================================================")

    summary_rows = []
    group_cols = ["problem", "dimension", "pop_mult", "algorithm", "seeding"]
    for keys, sub in df.groupby(group_cols):
        prob, dim, pm, algo, seeding = keys
        succ_mask = sub["success"]
        succ_rate = 100.0 * float(succ_mask.mean())
        hit_init_rate = 100.0 * float(sub["hit_in_init"].mean())
        
        # Evaluations to first hit (for successful runs)
        succ_evals = sub.loc[succ_mask, "first_hit_eval"]
        mean_evals_succ = float(succ_evals.mean()) if len(succ_evals) > 0 else np.nan
        std_evals_succ = float(succ_evals.std()) if len(succ_evals) > 1 else 0.0

        # All-run penalized evaluations (PAR-10 or evals_to_hit)
        mean_evals_all = float(sub["evals_to_hit"].mean())
        mean_fitness = float(sub["best_fitness"].mean())

        summary_rows.append({
            "Problem": prob,
            "Dim": dim,
            "Pop": f"{pm}n ({pm*dim})",
            "Algorithm": algo,
            "Seeding": seeding,
            "SuccessRate(%)": succ_rate,
            "HitInInit(%)": hit_init_rate,
            "MeanEvalsToOpt": mean_evals_succ,
            "StdEvalsToOpt": std_evals_succ,
            "MeanBestFit": mean_fitness,
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_path = args.out.replace(".csv", "_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved summary to {summary_path}")

    # Print nicely formatted summary by problem
    for prob in problems:
        print(f"\n--- Problem: {prob} ---")
        p_sub = summary_df[summary_df["Problem"] == prob]
        print(p_sub.to_string(index=False))


if __name__ == "__main__":
    main()
