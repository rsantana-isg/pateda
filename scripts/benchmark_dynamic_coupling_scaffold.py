#!/usr/bin/env python3
"""
Preliminary Benchmark: Dynamic Coupling Scaffold (build_dynamic_coupling_scaffold)
vs Standard k-Tree Scaffold (build_mi_ktree) on OneMax and Trap5.

Grid:
- Problems: OneMax (n=20), Trap5 (n=20)
- Population sizes: N = 200 (10n) and N = 1000 (50n)
- Algorithms:
    1. NMI-G:      JT_Scaffold_NMI_GTest
    2. AccNMI-G:   JT_Scaffold_AccumNMI_GTest
    3. MPC-DiagBP: JT_Scaffold_MPC_Diagnosed_AccumBP
- Scaffold Methods:
    1. Standard_ktree: build_mi_ktree (k=8)
    2. Dynamic_Coupling: build_dynamic_coupling_scaffold (theta=0.10, linkage=average)
- Partial Sampling Settings (matching partial sampling suite):
    - partial_sampling = True (k=1)
    - clique_selection = "inv_entropy"
    - forbid_current = True
    - mpc = True
    - replacement = "parent_offspring"
    - selection_weighting = "proportional"
- Seeds: 10 per configuration (seeds 1..10)
"""

import sys
import os
import time
import argparse
from typing import Dict, Any, List, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
for p in (_SRC, _ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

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
    def __init__(self, func, target_opt: float):
        self.func = func
        self.target_opt = float(target_opt)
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
    if problem_name.lower() == "onemax":
        def onemax(x):
            return float(np.sum(x))
        return onemax, float(n_vars)
    elif problem_name.lower() == "trap5":
        def trap(x):
            return float(trap_n(x, n_trap=5))
        return trap, float(n_vars)
    else:
        raise ValueError(f"Unknown problem: {problem_name}")


def run_single(
    problem_name: str,
    n_vars: int,
    pop_size: int,
    algo_name: str,
    scaffold_type: str,
    seed: int,
    n_gen: int = 50,
) -> Dict[str, Any]:
    raw_func, target_opt = make_problem(problem_name, n_vars)
    tracker = EvaluationTracker(raw_func, target_opt)
    algo_cls = ALGORITHMS[algo_name]

    is_dynamic = (scaffold_type == "Dynamic_Coupling")

    t0 = time.time()
    try:
        eda = algo_cls(
            n_vars=n_vars,
            cardinality=2,
            fitness_func=tracker,
            pop_size=pop_size,
            n_gen=n_gen,
            selection_ratio=0.5,
            random_seed=seed,
            partial_sampling=1,
            mpc=True,
            replacement="parent_offspring",
            selection_weighting="proportional",
            clique_selection="inverse_entropy",
            forbid_current=True,
            dynamic_cliques=is_dynamic,
            dynamic_threshold=0.10,
            dynamic_linkage="average",
        )
        eda.run(verbose=False)
        elapsed = time.time() - t0
        success = (tracker.best_fitness >= target_opt - 1e-6)
        evals_to_hit = tracker.first_hit_eval if success else tracker.n_evals

        return {
            "problem": problem_name,
            "dimension": n_vars,
            "pop_size": pop_size,
            "algorithm": algo_name,
            "scaffold": scaffold_type,
            "seed": seed,
            "success": success,
            "first_hit_eval": tracker.first_hit_eval,
            "evals_to_hit": evals_to_hit,
            "total_evals": tracker.n_evals,
            "best_fitness": tracker.best_fitness,
            "target_opt": target_opt,
            "runtime_s": elapsed,
        }
    except Exception as e:
        return {
            "problem": problem_name,
            "dimension": n_vars,
            "pop_size": pop_size,
            "algorithm": algo_name,
            "scaffold": scaffold_type,
            "seed": seed,
            "success": False,
            "first_hit_eval": None,
            "evals_to_hit": tracker.n_evals,
            "total_evals": tracker.n_evals,
            "best_fitness": tracker.best_fitness,
            "target_opt": target_opt,
            "runtime_s": time.time() - t0,
            "error": str(e),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16, help="Process pool workers")
    parser.add_argument("--seeds", type=int, default=10, help="Number of seeds")
    parser.add_argument("--n-gen", type=int, default=50, help="Generations")
    parser.add_argument("--out", type=str, default="results/dynamic_coupling_scaffold_preliminary.csv")
    args = parser.parse_args()

    problems = ["OneMax", "Trap5"]
    n_vars = 20
    pop_sizes = [200, 1000]
    algorithms = ["MPC-DiagBP", "AccNMI-G", "NMI-G"]
    scaffolds = ["Standard_ktree", "Dynamic_Coupling"]
    seeds = list(range(1, args.seeds + 1))

    tasks = []
    for prob in problems:
        for pop in pop_sizes:
            for alg in algorithms:
                for scaf in scaffolds:
                    for s in seeds:
                        tasks.append((prob, n_vars, pop, alg, scaf, s, args.n_gen))

    print(f"Total experiment runs to execute: {len(tasks)}")
    t_start = time.time()
    results = []

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_single, *t): t for t in tasks
        }
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            if len(results) % 40 == 0 or len(results) == len(tasks):
                print(f"Completed {len(results)}/{len(tasks)} runs...")

    total_time = time.time() - t_start
    print(f"All experiments finished in {total_time:.2f}s")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(args.out, index=False)
    print(f"Saved raw results to {args.out}")

    # Summary
    summary = df.groupby(["problem", "pop_size", "algorithm", "scaffold"]).agg(
        success_rate=("success", "mean"),
        n_success=("success", "sum"),
        mean_evals_to_hit=("evals_to_hit", "mean"),
        median_evals_to_hit=("evals_to_hit", "median"),
        mean_best_fitness=("best_fitness", "mean"),
        mean_runtime=("runtime_s", "mean"),
    ).reset_index()

    summary_path = args.out.replace(".csv", "_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"Saved summary to {summary_path}")

    # Pretty print summary table
    print("\n" + "=" * 90)
    print("PRELIMINARY BENCHMARK SUMMARY: Standard k-Tree vs Dynamic Coupling Scaffold")
    print("=" * 90)
    for prob in problems:
        print(f"\n--- Problem: {prob} (n={n_vars}) ---")
        sub = summary[summary["problem"] == prob]
        cols = ["pop_size", "algorithm", "scaffold", "success_rate", "mean_evals_to_hit", "mean_best_fitness", "mean_runtime"]
        print(sub[cols].to_string(index=False))


if __name__ == "__main__":
    main()
