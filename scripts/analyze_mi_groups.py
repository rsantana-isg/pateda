#!/usr/bin/env python3
"""
Pairwise Mutual Information Group Discrimination Analyzer (Dec3 and Trap5)

Usage:
    python3 scripts/analyze_mi_groups.py <seed> [options]

Evaluates mutual information for two distinct groups of pairwise variable interactions:
- Group 1 (Intra-block): Variables belonging to the SAME definition block.
- Group 2 (Inter-block): Variables belonging to DIFFERENT definition blocks.

Computes metrics across:
  n in {15, 30, 60, 90, 120, 300}
  N in {50, 100, 200, 500, 1000}
for deceptive3 (k=3) and trap5 (k=5).

Generates PostScript figures (.eps, NO TITLES) in docs/figures/ and produces
the summary analysis report in docs/mi_group_discrimination.md.
"""

import sys
import os
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy.stats as scipy_stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure pateda is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from pateda.learning.utils.mnfda_fast import compute_mi_matrix_fast


def eval_deceptive3_population(pop: np.ndarray, n_vars: int) -> np.ndarray:
    """Evaluate Deceptive3 fitness for population (N, n)."""
    fit = np.zeros(pop.shape[0], dtype=float)
    for i in range(0, n_vars - 2, 3):
        u = pop[:, i] + pop[:, i+1] + pop[:, i+2]
        block_fit = np.where(u == 3, 1.0, np.where(u == 2, 0.0, np.where(u == 1, 0.8, 0.9)))
        fit += block_fit
    return fit


def eval_trap5_population(pop: np.ndarray, n_vars: int) -> np.ndarray:
    """Evaluate Trap5 fitness for population (N, n)."""
    fit = np.zeros(pop.shape[0], dtype=float)
    for i in range(0, n_vars - 4, 5):
        u = pop[:, i:i+5].sum(axis=1)
        block_fit = np.where(u == 5, 5.0, 4.0 - u)
        fit += block_fit
    return fit


def compute_mi_for_single_run(args_tuple):
    """
    Worker function for a single (problem_name, k, n_vars, pop_size, run_seed, weighting_mode) run.
    """
    problem_name, k, n_vars, pop_size, run_seed, selection_ratio, weighting_mode = args_tuple
    rng = np.random.default_rng(run_seed)

    # 1. Generate random initial binary population
    pop = rng.integers(0, 2, size=(pop_size, n_vars))

    # 2. Evaluate fitness
    if k == 3:
        fit = eval_deceptive3_population(pop, n_vars)
    elif k == 5:
        fit = eval_trap5_population(pop, n_vars)
    else:
        raise ValueError(f"Unsupported block size k={k}")

    # 3. Truncation selection / Sample Weighting
    sel_size = max(10, int(pop_size * selection_ratio))
    top_idx = np.argsort(-fit)[:sel_size]
    sel_pop = pop[top_idx]
    sel_fit = fit[top_idx]

    if weighting_mode == "uniform":
        weights = None
        ess = sel_size
    elif weighting_mode == "proportional":
        f_shift = sel_fit - np.min(sel_fit) + 1.0
        p_prop = f_shift / np.sum(f_shift)
        from pateda.learning.utils.weights import count_weights_from_p
        weights = count_weights_from_p(p_prop, sel_size)
        from pateda.learning.utils.mnfda_fast import effective_sample_size
        ess = effective_sample_size(weights, sel_size)
    elif weighting_mode == "boltzmann":
        beta = 0.5
        exp_f = np.exp(beta * (sel_fit - np.max(sel_fit)))
        p_boltz = exp_f / np.sum(exp_f)
        from pateda.learning.utils.weights import count_weights_from_p
        weights = count_weights_from_p(p_boltz, sel_size)
        from pateda.learning.utils.mnfda_fast import effective_sample_size
        ess = effective_sample_size(weights, sel_size)
    else:
        weights = None
        ess = sel_size

    # 4. Compute MI matrix (in bits)
    mi_matrix = compute_mi_matrix_fast(sel_pop, np.full(n_vars, 2), weights=weights)

    # 5. Extract upper triangle indices
    iu, ju = np.triu_indices(n_vars, k=1)
    same_block = (iu // k) == (ju // k)

    intra_mi = mi_matrix[iu[same_block], ju[same_block]]
    inter_mi = mi_matrix[iu[~same_block], ju[~same_block]]

    mean_intra = float(np.mean(intra_mi)) if len(intra_mi) > 0 else 0.0
    mean_inter = float(np.mean(inter_mi)) if len(inter_mi) > 0 else 0.0
    std_intra = float(np.std(intra_mi)) if len(intra_mi) > 0 else 0.0
    std_inter = float(np.std(inter_mi)) if len(inter_mi) > 0 else 0.0

    snr = (mean_intra - mean_inter) / (std_intra + std_inter + 1e-12)

    return {
        "problem": problem_name,
        "n": n_vars,
        "N": pop_size,
        "weighting": weighting_mode,
        "ess": ess,
        "mean_intra": mean_intra,
        "mean_inter": mean_inter,
        "std_intra": std_intra,
        "std_inter": std_inter,
        "diff": mean_intra - mean_inter,
        "ratio": mean_intra / (mean_inter + 1e-12),
        "snr": snr,
    }


def run_experiment(seed: int, n_reps: int = 10, weighting_mode: str = "uniform"):
    n_sizes = [15, 30, 60, 90, 120, 300]
    pop_sizes = [50, 100, 200, 500, 1000]
    problems = [("deceptive3", 3), ("trap5", 5)]

    base_rng = np.random.default_rng(seed)

    tasks = []
    for prob_name, k in problems:
        for n in n_sizes:
            if n % k != 0:
                continue
            for N in pop_sizes:
                for rep in range(n_reps):
                    run_seed = int(base_rng.integers(1, 10000000))
                    tasks.append((prob_name, k, n, N, run_seed, 0.5, weighting_mode))

    print("=" * 85)
    print(f"RUNNING MI GROUP DISCRIMINATION ANALYSIS (Weighting: {weighting_mode}, {len(tasks)} runs total)")
    print("=" * 85)

    raw_results = []
    with ProcessPoolExecutor() as executor:
        for res in executor.map(compute_mi_for_single_run, tasks):
            raw_results.append(res)

    # Aggregate results over reps
    aggregated = {}
    for r in raw_results:
        key = (r["problem"], r["n"], r["N"])
        if key not in aggregated:
            aggregated[key] = {
                "intra": [], "inter": [], "diff": [], "ratio": [], "snr": [], "ess": []
            }
        aggregated[key]["intra"].append(r["mean_intra"])
        aggregated[key]["inter"].append(r["mean_inter"])
        aggregated[key]["diff"].append(r["diff"])
        aggregated[key]["ratio"].append(r["ratio"])
        aggregated[key]["snr"].append(r["snr"])
        aggregated[key]["ess"].append(r["ess"])

    # Print summary table
    print(f"\n{'Problem':<12} | {'n':<5} | {'N':<5} | {'Intra MI (Group 1)':<20} | {'Inter MI (Group 2)':<20} | {'Diff':<10} | {'Ratio':<10} | {'ESS':<6}")
    print("-" * 105)

    summary_data = []
    for (prob_name, n, N), vals in sorted(aggregated.items()):
        m_intra = float(np.mean(vals["intra"]))
        m_inter = float(np.mean(vals["inter"]))
        m_diff = float(np.mean(vals["diff"]))
        m_ratio = float(np.mean(vals["ratio"]))
        m_snr = float(np.mean(vals["snr"]))
        m_ess = float(np.mean(vals["ess"]))
        
        summary_data.append({
            "problem": prob_name,
            "n": n,
            "N": N,
            "m_intra": m_intra,
            "m_inter": m_inter,
            "m_diff": m_diff,
            "m_ratio": m_ratio,
            "m_snr": m_snr,
            "m_ess": m_ess,
        })
        print(f"{prob_name:<12} | {n:<5} | {N:<5} | {m_intra:<20.6f} | {m_inter:<20.6f} | {m_diff:<10.6f} | {m_ratio:<10.2f} | {m_ess:<6.1f}")

    # -----------------------------------------------------------------------
    # Generate EPS Curves (NO TITLES)
    # -----------------------------------------------------------------------
    os.makedirs("docs/figures", exist_ok=True)

    # Plot 1: Deceptive3 Average MI vs n for different N
    plt.figure(figsize=(7, 4.5))
    dec_data = [d for d in summary_data if d["problem"] == "deceptive3"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    
    for idx, N in enumerate(pop_sizes):
        sub = [d for d in dec_data if d["N"] == N]
        n_vals = [d["n"] for d in sub]
        intra_vals = [d["m_intra"] for d in sub]
        inter_vals = [d["m_inter"] for d in sub]
        
        plt.plot(n_vals, intra_vals, marker="o", color=colors[idx], linestyle="-", label=f"Intra (N={N})")
        plt.plot(n_vals, inter_vals, marker="x", color=colors[idx], linestyle="--", label=f"Inter (N={N})")

    plt.xlabel("Problem Size n")
    plt.ylabel("Average Mutual Information (bits)")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize="small")
    plt.tight_layout()
    plt.savefig(f"docs/figures/mi_groups_deceptive3_{weighting_mode}.eps", format="eps")
    plt.close()

    # Plot 2: Trap5 Average MI vs n for different N
    plt.figure(figsize=(7, 4.5))
    trap_data = [d for d in summary_data if d["problem"] == "trap5"]

    for idx, N in enumerate(pop_sizes):
        sub = [d for d in trap_data if d["N"] == N]
        n_vals = [d["n"] for d in sub]
        intra_vals = [d["m_intra"] for d in sub]
        inter_vals = [d["m_inter"] for d in sub]

        plt.plot(n_vals, intra_vals, marker="o", color=colors[idx], linestyle="-", label=f"Intra (N={N})")
        plt.plot(n_vals, inter_vals, marker="x", color=colors[idx], linestyle="--", label=f"Inter (N={N})")

    plt.xlabel("Problem Size n")
    plt.ylabel("Average Mutual Information (bits)")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize="small")
    plt.tight_layout()
    plt.savefig(f"docs/figures/mi_groups_trap5_{weighting_mode}.eps", format="eps")
    plt.close()

    return summary_data


def main():
    parser = argparse.ArgumentParser(description="Pairwise MI Group Discrimination Analyzer")
    parser.add_argument("seed", type=int, help="Random seed (positional argument)")
    parser.add_argument("--reps", type=int, default=10, help="Number of repetitions per setting")
    parser.add_argument("--weighting", type=str, default="uniform", choices=["uniform", "proportional", "boltzmann"],
                        help="Sample weighting scheme")
    args = parser.parse_args()

    run_experiment(args.seed, n_reps=args.reps, weighting_mode=args.weighting)


if __name__ == "__main__":
    main()
