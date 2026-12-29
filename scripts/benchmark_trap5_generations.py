#!/usr/bin/env python3
"""
Benchmark: Effect of Augmenting Generational Budget on Trap5 (n=20)
with Inverse-Entropy Partial Sampling and Online Univariate Seeding.

Tests:
- Generational budgets: n_gen in [50, 100, 150]
- Population sizes: N = 10n (200) and N = 50n (1000)
- Algorithms: MPC-DiagBP, AccNMI-G, NMI-G
- Seeding: Baseline (RandomInit), Online_UV_0.5, Online_UV_0.8
- Sampling: partial_sampling=True, clique_selection='inv_entropy', forbid_current=True
- 10 independent seeds per condition
"""

import sys
import os
import time
import argparse
from typing import Dict, Any, List, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor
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


def trap5(x):
    return float(trap_n(x, 5))


class Tracker:
    def __init__(self, target_opt: float = 20.0):
        self.target_opt = target_opt
        self.evals = 0
        self.first_hit = None
        self.best_fitness = -float("inf")

    def __call__(self, x):
        self.evals += 1
        v = trap5(x)
        if v > self.best_fitness:
            self.best_fitness = v
        if self.first_hit is None and v >= self.target_opt - 1e-6:
            self.first_hit = self.evals
        return v


def run_single_task(args: Tuple) -> Dict[str, Any]:
    algo_name, s_name, pop_size, n_gen, seed = args
    tracker = Tracker(target_opt=20.0)

    if s_name == "Baseline":
        seeder = RandomInit()
    elif s_name == "Online_UV_0.5":
        seeder = OnlineUnivariateInit(alpha=0.5, fitness_func=tracker)
    elif s_name == "Online_UV_0.8":
        seeder = OnlineUnivariateInit(alpha=0.8, fitness_func=tracker)
    else:
        raise ValueError(f"Unknown seeding: {s_name}")

    algo_cls = ALGORITHMS[algo_name]
    t0 = time.time()
    try:
        eda = algo_cls(
            n_vars=20,
            cardinality=2,
            fitness_func=tracker,
            pop_size=pop_size,
            n_gen=n_gen,
            selection_ratio=0.5,
            partial_sampling=True,
            clique_selection="inv_entropy",
            forbid_current=True,
            seeding=seeder,
            random_seed=seed,
        )
        stats, _ = eda.run(verbose=False)
        elapsed = time.time() - t0
        success = (tracker.first_hit is not None)
        return {
            "algorithm": algo_name,
            "seeding": s_name,
            "pop_size": pop_size,
            "pop_mult": pop_size // 20,
            "n_gen": n_gen,
            "seed": seed,
            "success": success,
            "first_hit_eval": tracker.first_hit,
            "total_evals": tracker.evals,
            "best_fitness": tracker.best_fitness,
            "runtime_s": elapsed,
        }
    except Exception as e:
        return {
            "algorithm": algo_name,
            "seeding": s_name,
            "pop_size": pop_size,
            "pop_mult": pop_size // 20,
            "n_gen": n_gen,
            "seed": seed,
            "success": False,
            "first_hit_eval": None,
            "total_evals": tracker.evals,
            "best_fitness": tracker.best_fitness,
            "runtime_s": time.time() - t0,
            "error": str(e),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gens", type=int, nargs="+", default=[50, 100, 150], help="Generations (default: 50 100 150)")
    parser.add_argument("--pops", type=int, nargs="+", default=[200, 1000], help="Population sizes (default: 200 1000)")
    parser.add_argument("--seeds", type=int, default=10, help="Number of seeds (default: 10)")
    parser.add_argument("--workers", type=int, default=16, help="Worker count (default: 16)")
    parser.add_argument("--out", type=str, default="results/trap5_generations_benchmark.csv", help="Output CSV path")
    args = parser.parse_args()

    algos = ["MPC-DiagBP", "AccNMI-G", "NMI-G"]
    seedings = ["Baseline", "Online_UV_0.5", "Online_UV_0.8"]
    seed_list = list(range(1, args.seeds + 1))

    tasks = []
    for n_gen in args.gens:
        for pop in args.pops:
            for algo in algos:
                for seeding in seedings:
                    for s in seed_list:
                        tasks.append((algo, seeding, pop, n_gen, s))

    print("=====================================================================")
    print("Trap5 Generational Scaling Benchmark (Partial Sampling: Inv-Entropy)")
    print(f"Total tasks: {len(tasks)}")
    print(f"Generations: {args.gens}")
    print(f"Pop sizes:   {args.pops}")
    print(f"Algorithms:  {algos}")
    print(f"Seedings:    {seedings}")
    print(f"Workers:     {args.workers}")
    print("=====================================================================")

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_single_task, tasks))
    total_time = time.time() - t0

    df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nExecution finished in {total_time:.1f}s. Saved raw results to {args.out}")

    # Summary table grouped by (n_gen, pop_size, algorithm, seeding)
    summary_rows = []
    group_cols = ["n_gen", "pop_size", "algorithm", "seeding"]
    for keys, sub in df.groupby(group_cols):
        n_gen, pop_size, algo, seeding = keys
        succ_mask = sub["success"]
        succ_count = int(succ_mask.sum())
        total_runs = len(sub)
        succ_rate = 100.0 * float(succ_mask.mean())

        succ_evals = sub.loc[succ_mask, "first_hit_eval"]
        mean_evals_succ = float(succ_evals.mean()) if len(succ_evals) > 0 else np.nan
        std_evals_succ = float(succ_evals.std()) if len(succ_evals) > 1 else 0.0
        mean_best = float(sub["best_fitness"].mean())

        summary_rows.append({
            "Generations": n_gen,
            "PopSize": f"{pop_size // 20}n ({pop_size})",
            "Algorithm": algo,
            "Seeding": seeding,
            "Success": f"{succ_count}/{total_runs}",
            "SuccessRate(%)": succ_rate,
            "MeanEvalsToOpt": mean_evals_succ,
            "StdEvalsToOpt": std_evals_succ,
            "MeanBestFit": mean_best,
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_path = args.out.replace(".csv", "_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved summary to {summary_path}\n")

    for n_gen in args.gens:
        print(f"\n==================== Generations = {n_gen} ====================")
        sub_s = summary_df[summary_df["Generations"] == n_gen]
        print(sub_s[["PopSize", "Algorithm", "Seeding", "Success", "SuccessRate(%)", "MeanEvalsToOpt", "MeanBestFit"]].to_string(index=False))


if __name__ == "__main__":
    main()
