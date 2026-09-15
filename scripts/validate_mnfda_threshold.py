#!/usr/bin/env python3
"""
Optimization Validation Script for MNFDA Dependency Threshold Formulas

Usage:
    python3 scripts/validate_mnfda_threshold.py <seed> [options]

Evaluates actual EDA optimization performance of MNFDA across problem sizes
n in {16, 100, 625} comparing:
1. MNFDA-current (alpha=0.05, FDR-BH correction)
2. MNFDA-p16_inv_n (alpha = 0.0316/n, correction="none")
3. MNFDA-inv_n (alpha = 0.05/n, correction="none")
4. MNFDA-uncorrected (alpha = 0.05, correction="none")

Performs Kruskal-Wallis H-test and Dunn post-hoc pairwise rank sum tests
to determine whether the threshold formula improves optimization performance
or closes the n=625 degradation gap.
"""

import sys
import os
import argparse
import numpy as np
import scipy.stats as scipy_stats
from scipy.stats import kruskal

# Ensure pateda is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from pateda.algorithms.discrete import MNFDA
from pateda.stop_conditions import MaxEvaluations
from pateda.functions.discrete_binary.toy_functions import onemax
from pateda.functions.discrete_binary.toy_functions.trap import trap_n


def dunn_posthoc(groups, alpha_val=0.05):
    """Dunn post-hoc rank sum test with Bonferroni correction."""
    k = len(groups)
    all_data = np.concatenate(groups)
    n_total = len(all_data)
    ranks = scipy_stats.rankdata(all_data)

    group_ranks = []
    group_sizes = []
    idx = 0
    for g in groups:
        n_g = len(g)
        group_ranks.append(ranks[idx : idx + n_g])
        group_sizes.append(n_g)
        idx += n_g

    mean_ranks = [np.mean(r) for r in group_ranks]

    # Tie correction
    _, counts = np.unique(ranks, return_counts=True)
    tie_sum = np.sum(counts**3 - counts)

    p_values = {}
    n_comparisons = k * (k - 1) // 2

    for i in range(k):
        for j in range(i + 1, k):
            diff = abs(mean_ranks[i] - mean_ranks[j])
            se = np.sqrt((n_total * (n_total + 1) / 12.0 - tie_sum / (12.0 * (n_total - 1))) * (1.0 / group_sizes[i] + 1.0 / group_sizes[j]))
            z = diff / se if se > 0 else 0.0
            p_raw = 2.0 * (1.0 - scipy_stats.norm.cdf(z))
            p_adj = min(1.0, p_raw * n_comparisons)
            p_values[(i, j)] = p_adj

    return mean_ranks, p_values


from concurrent.futures import ProcessPoolExecutor


def run_single_eval(args_tuple):
    name, formula_expr, corr, n_vars, pop_size, max_gen, obj_func, run_seed = args_tuple
    eda = MNFDA(
        n_vars=n_vars,
        cardinality=2,
        fitness_func=obj_func,
        pop_size=pop_size,
        n_gen=max_gen,
        max_clique_size=5,
        correction=corr,
        random_seed=run_seed,
        threshold_formula=formula_expr,
    )
    ind, cache = eda.run(verbose=False)
    best_fit = float(np.max(eda._eda.fitness))
    evals_used = eda.n_evaluations
    return name, best_fit, evals_used


def eval_trap5(x):
    return trap_n(x, n_trap=5)


def run_validation(seed: int, n_seeds: int = 10):
    """Run optimization benchmarks across n in {16, 100, 625}."""
    problem_sizes = [16, 100, 625]
    
    # Configurations to compare
    configs = [
        ("MNFDA-current", None, "fdr_bh"),
        ("MNFDA-p16_inv_n", "0.0316/n", "none"),
        ("MNFDA-inv_n", "0.05/n", "none"),
        ("MNFDA-uncorrected", "0.05", "none"),
    ]

    print("=" * 85)
    print("MNFDA THRESHOLD OPTIMIZATION VALIDATION Across n in {16, 100, 625}")
    print("=" * 85)

    base_rng = np.random.default_rng(seed)

    for n_vars in problem_sizes:
        print(f"\n--- Benchmark Problem Size n = {n_vars} ---")
        
        # Budget cap scales with n
        pop_size = 100 if n_vars <= 16 else (300 if n_vars <= 100 else 500)
        max_gen = 50 if n_vars <= 100 else 30

        if n_vars == 16:
            obj_func = onemax
        elif n_vars == 100:
            obj_func = eval_trap5
        else:
            obj_func = onemax

        tasks = []
        for name, formula_expr, corr in configs:
            for s in range(n_seeds):
                run_seed = int(base_rng.integers(1, 1000000))
                tasks.append((name, formula_expr, corr, n_vars, pop_size, max_gen, obj_func, run_seed))

        config_best_fits = {name: [] for name, _, _ in configs}
        config_evals = {name: [] for name, _, _ in configs}

        # Run tasks in parallel using ProcessPoolExecutor
        with ProcessPoolExecutor() as executor:
            results = executor.map(run_single_eval, tasks)
            for name, best_fit, evals_used in results:
                config_best_fits[name].append(best_fit)
                config_evals[name].append(evals_used)

        # Print summary for this n_vars
        print(f"{'Config':<25} | {'Mean Best Fitness':<20} | {'Std Fitness':<15} | {'Mean Evals':<15}")
        print("-" * 80)
        groups = []
        labels = []
        for name, _, _ in configs:
            fits = config_best_fits[name]
            mean_f = np.mean(fits)
            std_f = np.std(fits)
            mean_ev = np.mean(config_evals[name])
            print(f"{name:<25} | {mean_f:<20.4f} | {std_f:<15.4f} | {mean_ev:<15.1f}")
            groups.append(fits)
            labels.append(name)

        # Statistical significance: Kruskal-Wallis Test
        try:
            h_stat, p_val = kruskal(*groups)
            print(f"\nKruskal-Wallis H-statistic: {h_stat:.4f}, p-value: {p_val:.4e}")
            if p_val < 0.05:
                print("  => Statistically significant difference among threshold formulas (p < 0.05).")
                mean_ranks, p_adj = dunn_posthoc(groups)
                print("  Dunn Post-Hoc Pairwise Comparisons (Bonferroni-adjusted p-values):")
                for (i, j), p_dunn in p_adj.items():
                    print(f"    {labels[i]} vs {labels[j]}: p = {p_dunn:.4e}")
            else:
                print("  => No statistically significant difference detected (p >= 0.05).")
        except Exception as e:
            print(f"Statistical test error: {e}")

    print("\n" + "=" * 85)
    print("VALIDATION COMPLETE")
    print("=" * 85)


def main():
    parser = argparse.ArgumentParser(description="MNFDA Threshold Optimization Validation")
    parser.add_argument("seed", type=int, help="Random seed (positional argument)")
    parser.add_argument("--seeds", type=int, default=10, help="Number of random seeds per experiment")
    args = parser.parse_args()

    run_validation(args.seed, n_seeds=args.seeds)


if __name__ == "__main__":
    main()
