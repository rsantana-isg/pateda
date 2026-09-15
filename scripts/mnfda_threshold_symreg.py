#!/usr/bin/env python3
"""
MNFDA Threshold Symbolic Regression & Structural Accuracy Evaluator

Usage:
    python3 scripts/mnfda_threshold_symreg.py <seed> [options]

Discovers optimal dependency detection threshold formulas alpha = f(n, N)
and evaluates structural accuracy (Precision, Recall, F1) across OneMax,
Deceptive3, and Trap5 functions.
"""

import sys
import os
import argparse
import numpy as np
import scipy.stats as scipy_stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure pateda is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from pateda.learning.utils.mnfda_fast import compute_mi_matrix_fast, corrected_adjacency
from pateda.learning.utils.threshold_formula import ThresholdFormula, PRESETS, as_threshold_formula


def ground_truth_adjacency(problem_name: str, n_vars: int) -> np.ndarray:
    """Build ground-truth binary interaction graph for benchmark problems."""
    adj = np.zeros((n_vars, n_vars), dtype=int)
    if problem_name.lower() in ("onemax", "one_max"):
        return adj  # No interactions (empty graph)
    
    elif "deceptive" in problem_name.lower() or "dec3" in problem_name.lower():
        # Disjoint 3-cliques: (3i, 3i+1, 3i+2)
        for i in range(0, n_vars - 2, 3):
            for u in range(i, i + 3):
                for v in range(i, i + 3):
                    if u != v:
                        adj[u, v] = 1
        return adj
        
    elif "trap" in problem_name.lower() or "trap5" in problem_name.lower():
        # Disjoint 5-cliques: (5i, 5i+1, 5i+2, 5i+3, 5i+4)
        for i in range(0, n_vars - 4, 5):
            for u in range(i, i + 5):
                for v in range(i, i + 5):
                    if u != v:
                        adj[u, v] = 1
        return adj
    else:
        raise ValueError(f"Unknown problem name: {problem_name}")


def evaluate_structural_accuracy(
    formula_obj,
    n_vars: int,
    pop_size: int,
    problem_name: str,
    n_reps: int = 5,
    rng: np.random.Generator = None,
    correction: str = "none"
):
    """
    Evaluate structural accuracy (Precision, Recall, F1, True Negative Rate)
    of a threshold formula on selected populations.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    gt_adj = ground_truth_adjacency(problem_name, n_vars)
    gt_iu, gt_ju = np.triu_indices(n_vars, k=1)
    gt_edges = gt_adj[gt_iu, gt_ju]
    n_gt_edges = np.sum(gt_edges)

    precisions, recalls, f1s, tnrs, edge_counts = [], [], [], [], []

    sel_size = max(10, pop_size // 2)

    for _ in range(n_reps):
        # Generate random binary population
        pop = rng.integers(0, 2, size=(pop_size, n_vars))
        
        # Evaluate fitness according to problem
        if problem_name.lower() in ("onemax", "one_max"):
            fit = pop.sum(axis=1)
        elif "deceptive" in problem_name.lower():
            fit = np.zeros(pop_size)
            for i in range(0, n_vars - 2, 3):
                u = pop[:, i] + pop[:, i+1] + pop[:, i+2]
                block_fit = np.where(u == 3, 1.0, np.where(u == 2, 0.0, np.where(u == 1, 0.8, 0.9)))
                fit += block_fit
        elif "trap" in problem_name.lower():
            fit = np.zeros(pop_size)
            for i in range(0, n_vars - 4, 5):
                u = pop[:, i:i+5].sum(axis=1)
                block_fit = np.where(u == 5, 5.0, 4.0 - u)
                fit += block_fit
        else:
            fit = pop.sum(axis=1)

        # Truncation selection (top 50%)
        top_idx = np.argsort(-fit)[:sel_size]
        sel_pop = pop[top_idx]

        # Compute mutual information matrix
        mi_matrix = compute_mi_matrix_fast(sel_pop, np.full(n_vars, 2))

        # Learn adjacency graph with threshold formula
        if correction == "fdr_bh" and formula_obj is None:
            pred_adj = corrected_adjacency(
                mi_matrix, sel_size, alpha=0.05, correction="fdr_bh",
                cardinality=np.full(n_vars, 2), n_vars=n_vars, pop_size=sel_size
            )
        else:
            alpha_fn = as_threshold_formula(formula_obj)
            pred_adj = corrected_adjacency(
                mi_matrix, sel_size, alpha=0.05, correction=correction,
                cardinality=np.full(n_vars, 2), alpha_fn=alpha_fn,
                n_vars=n_vars, pop_size=sel_size
            )

        pred_edges = pred_adj[gt_iu, gt_ju]
        n_pred = np.sum(pred_edges)

        tp = np.sum((pred_edges == 1) & (gt_edges == 1))
        fp = np.sum((pred_edges == 1) & (gt_edges == 0))
        fn = np.sum((pred_edges == 0) & (gt_edges == 1))
        tn = np.sum((pred_edges == 0) & (gt_edges == 0))

        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        tnr = tn / (tn + fp) if (tn + fp) > 0 else 1.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        tnrs.append(tnr)
        edge_counts.append(n_pred)

    return {
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
        "f1": float(np.mean(f1s)),
        "tnr": float(np.mean(tnrs)),
        "avg_edges": float(np.mean(edge_counts)),
    }


def run_symbolic_regression_grid(seed: int):
    """
    Evaluates candidate threshold formulas across multiple (n, N) and problems
    to perform systematic symbolic regression / grid search over candidate formulas.
    """
    rng = np.random.default_rng(seed)

    candidate_formulas = [
        ("current (alpha=0.05 + FDR-BH)", None, "fdr_bh"),
        ("fixed 0.05 (no correction)", "0.05", "none"),
        ("0.1 / n", "0.1 / n", "none"),
        ("0.05 / n", "0.05 / n", "none"),
        ("p16_inv_n (0.0316 / n)", "0.0316 / n", "none"),
        ("0.01 / n", "0.01 / n", "none"),
        ("0.005 / n", "0.005 / n", "none"),
        ("0.1 / (n * sqrt(N))", "0.1 / (n * sqrt(N))", "none"),
        ("0.5 / (n * log(N))", "0.5 / (n * log(N))", "none"),
        ("0.05 / (sqrt(n) * log(N))", "0.05 / (sqrt(n) * log(N))", "none"),
        ("0.05 / sqrt(N)", "0.05 / sqrt(N)", "none"),
    ]

    problem_configs = [
        ("onemax", 15, 100),
        ("onemax", 60, 200),
        ("onemax", 120, 500),
        ("deceptive3", 15, 100),
        ("deceptive3", 60, 200),
        ("deceptive3", 120, 500),
        ("trap5", 15, 100),
        ("trap5", 60, 200),
        ("trap5", 120, 500),
    ]

    results = []

    print("=" * 80)
    print("MNFDA THRESHOLD FORMULA EVALUATION (STRUCTURAL ACCURACY)")
    print("=" * 80)

    for name, expr, corr in candidate_formulas:
        f1_scores = []
        precisions = []
        recalls = []
        onemax_tnrs = []

        for prob, n, N in problem_configs:
            stats = evaluate_structural_accuracy(
                expr, n, N, prob, n_reps=5, rng=rng, correction=corr
            )
            if prob == "onemax":
                onemax_tnrs.append(stats["tnr"])
            else:
                f1_scores.append(stats["f1"])
                precisions.append(stats["precision"])
                recalls.append(stats["recall"])

        mean_f1 = np.mean(f1_scores) if f1_scores else 0.0
        mean_prec = np.mean(precisions) if precisions else 0.0
        mean_rec = np.mean(recalls) if recalls else 0.0
        mean_tnr = np.mean(onemax_tnrs) if onemax_tnrs else 0.0
        
        # Overall Fitness: Average of (Deceptive/Trap F1) and (OneMax TNR)
        composite_score = 0.7 * mean_f1 + 0.3 * mean_tnr

        results.append({
            "name": name,
            "expr": expr or "0.05 (FDR-BH)",
            "corr": corr,
            "composite": composite_score,
            "f1": mean_f1,
            "precision": mean_prec,
            "recall": mean_rec,
            "onemax_tnr": mean_tnr,
        })

    # Sort results by composite structural score
    results.sort(key=lambda r: r["composite"], reverse=True)

    print(f"{'Formula Name':<35} | {'Composite':<10} | {'F1 (Dec/Trap)':<14} | {'OneMax TNR':<10}")
    print("-" * 78)
    for r in results:
        print(f"{r['name']:<35} | {r['composite']:<10.4f} | {r['f1']:<14.4f} | {r['onemax_tnr']:<10.4f}")

    best_cand = results[0]
    print("=" * 80)
    print(f"BEST CANDIDATE FORMULA: {best_cand['name']} (Expr: {best_cand['expr']})")
    print("=" * 80)

    # -----------------------------------------------------------------------
    # Generate Plots (.eps, NO TITLES)
    # -----------------------------------------------------------------------
    os.makedirs("docs/figures", exist_ok=True)

    n_range = [15, 30, 60, 90, 120, 300]
    
    # 1. F1 score vs n for Trap5
    plt.figure(figsize=(6, 4))
    for name, expr, corr in [
        ("Current (0.05 + FDR-BH)", None, "fdr_bh"),
        ("Proposed p16_inv_n (0.0316/n)", "0.0316/n", "none"),
        ("Alternative 0.05/n", "0.05/n", "none"),
    ]:
        f1s_n = [
            evaluate_structural_accuracy(expr, n, 200, "trap5", n_reps=5, rng=rng, correction=corr)["f1"]
            for n in n_range
        ]
        plt.plot(n_range, f1s_n, marker="o", label=name)
    plt.xlabel("Problem Size n")
    plt.ylabel("Structural F1 Score (Trap5)")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig("docs/figures/mnfda_threshold_f1_vs_n.eps", format="eps")
    plt.close()

    # 2. Spurious Edges on OneMax vs n
    plt.figure(figsize=(6, 4))
    for name, expr, corr in [
        ("Current (0.05 + FDR-BH)", None, "fdr_bh"),
        ("Proposed p16_inv_n (0.0316/n)", "0.0316/n", "none"),
        ("Fixed 0.05 (no corr)", "0.05", "none"),
    ]:
        edges_n = [
            evaluate_structural_accuracy(expr, n, 200, "onemax", n_reps=5, rng=rng, correction=corr)["avg_edges"]
            for n in n_range
        ]
        plt.plot(n_range, edges_n, marker="s", label=name)
    plt.xlabel("Problem Size n")
    plt.ylabel("Detected Spurious Edges (OneMax)")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig("docs/figures/mnfda_threshold_edge_count.eps", format="eps")
    plt.close()

    # 3. Precision-Recall Tradeoff
    plt.figure(figsize=(6, 4))
    for name, expr, corr in [
        ("Current (0.05 + FDR-BH)", None, "fdr_bh"),
        ("Proposed p16_inv_n (0.0316/n)", "0.0316/n", "none"),
        ("Alternative 0.1/n", "0.1/n", "none"),
    ]:
        prec_n = []
        rec_n = []
        for n in n_range:
            st = evaluate_structural_accuracy(expr, n, 200, "trap5", n_reps=5, rng=rng, correction=corr)
            prec_n.append(st["precision"])
            rec_n.append(st["recall"])
        plt.plot(rec_n, prec_n, marker="^", label=name)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig("docs/figures/mnfda_threshold_precision_recall.eps", format="eps")
    plt.close()

    print("Figures exported cleanly to docs/figures/ (.eps without titles).")


def main():
    parser = argparse.ArgumentParser(description="MNFDA Threshold Symbolic Regression & Accuracy Evaluator")
    parser.add_argument("seed", type=int, help="Random seed (positional argument)")
    args = parser.parse_args()

    run_symbolic_regression_grid(args.seed)


if __name__ == "__main__":
    main()
