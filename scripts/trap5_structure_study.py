#!/usr/bin/env python3
"""
Study of Population Size (2*n*m), Composition, and Probability Distribution
on Structure Learning Accuracy for Trap5.

Investigates:
1. Dataset composition: (n+1) local-search evaluations + (n-1) random solutions
   repeated m times -> 2*n*m solutions, varying m in {1, ..., 50}.
2. Problem dimensions: n in {20, 40, 60, 80, 100}.
3. Probability distributions:
   - Proportional weighting: p_i ∝ f_i - min(f)
   - Boltzmann weighting:    p_i ∝ exp(beta * z_i) (beta = 1.0)
4. Structure learning algorithms:
   - JT_Scaffold_k8:       MI-guided k-tree scaffold (k=8)
   - KTree_GTest:          Dynamic coupling scaffold with G-test filtering (k=5)
   - Fast_BN_K2:           Bayesian Network structure learning (K2 algorithm)
   - Affinity_Prop:        Affinity Propagation clustering on pairwise MI
   - GTest_Direct:         Direct Bonferroni-corrected G-test independence graph
5. Metrics:
   - Recall, Precision, F1-score against the true Trap5 block structure (2*n edges)
   - Ideal block probabilities: 2 x (n/5) matrix for P(00000) and P(11111)
   - Intra-block MI vs Inter-block MI (Signal-to-Noise Ratio)
"""

import os
import sys
import time
import json
import argparse
from typing import Dict, List, Tuple, Any
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AffinityPropagation

# Ensure pateda is on sys.path
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
for p in (_SRC, _ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from pateda.functions.discrete_binary.toy_functions.trap import trap_n
from pateda.selection.weighting import (
    compute_selection_probabilities,
    effective_sample_size_from_p,
)
from pateda.learning.utils.mutual_information import compute_mutual_information_matrix
from pateda.learning.bounded_bn import (
    build_mi_ktree,
    build_dynamic_coupling_scaffold,
)
import bayes_nets


def generate_trap5_dataset(
    n: int, m: int, rng: np.random.Generator, n_trap: int = 5
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate dataset according to exact specification:
    For each repeat (m times):
      1. Randomly generate solution x0, evaluate fitness f(x0).
      2. In a random permutation order of variables, test 1-flip mutation.
         If fitness improves, update current solution.
         Record all evaluated solutions (1 + n = n+1 solutions).
      3. Complement with n-1 uniformly random solutions.
    Total: m * ((n+1) + (n-1)) = 2 * n * m solutions.
    """
    X_list = []
    F_list = []

    for _ in range(m):
        # Phase 1: Local search pass
        x = rng.integers(0, 2, size=n, dtype=np.int64)
        f = trap_n(x, n_trap=n_trap)
        X_list.append(x.copy())
        F_list.append(f)

        order = rng.permutation(n)
        for v in order:
            cand = x.copy()
            cand[v] = 1 - cand[v]
            f_cand = trap_n(cand, n_trap=n_trap)
            X_list.append(cand.copy())
            F_list.append(f_cand)
            if f_cand > f:
                x = cand
                f = f_cand

        # Phase 2: n-1 random solutions
        for _ in range(n - 1):
            r = rng.integers(0, 2, size=n, dtype=np.int64)
            f_r = trap_n(r, n_trap=n_trap)
            X_list.append(r)
            F_list.append(f_r)

    return np.array(X_list, dtype=np.int64), np.array(F_list, dtype=np.float64)


def get_true_trap5_adj(n: int, n_trap: int = 5) -> np.ndarray:
    """Return ground-truth undirected adjacency matrix for Trap5 (block 5-cliques)."""
    true_adj = np.zeros((n, n), dtype=int)
    n_blocks = n // n_trap
    for b in range(n_blocks):
        start = b * n_trap
        end = (b + 1) * n_trap
        for i in range(start, end):
            for j in range(start, end):
                if i != j:
                    true_adj[i, j] = 1
    return true_adj


def compute_graph_metrics(adj: np.ndarray, true_adj: np.ndarray) -> Dict[str, float]:
    """Calculate Recall, Precision, and F1 on upper triangle of undirected graphs."""
    triu = np.triu_indices_from(adj, k=1)
    pred = adj[triu] > 0
    actual = true_adj[triu] > 0

    tp = int(np.sum(pred & actual))
    fp = int(np.sum(pred & ~actual))
    fn = int(np.sum(~pred & actual))

    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "n_edges": int(np.sum(pred)),
    }


def compute_block_probabilities(
    X: np.ndarray, weights: np.ndarray, n_trap: int = 5
) -> np.ndarray:
    """
    Compute 2 x (n/5) matrix representing:
    Row 0: P(X_Vb = 00000) (deceptive attractor)
    Row 1: P(X_Vb = 11111) (global optimum)
    under the weighted empirical distribution.
    """
    n_vars = X.shape[1]
    n_blocks = n_vars // n_trap
    probs = np.zeros((2, n_blocks), dtype=np.float64)
    w = weights / np.sum(weights)

    for b in range(n_blocks):
        sub = X[:, b * n_trap : (b + 1) * n_trap]
        is_0 = np.all(sub == 0, axis=1)
        is_1 = np.all(sub == 1, axis=1)
        probs[0, b] = float(np.sum(w[is_0]))
        probs[1, b] = float(np.sum(w[is_1]))

    return probs


def compute_mi_signal_noise(mi: np.ndarray, true_adj: np.ndarray) -> Dict[str, float]:
    """Compute intra-block (signal) and inter-block (noise) MI statistics."""
    triu = np.triu_indices_from(mi, k=1)
    intra_mask = true_adj[triu] == 1
    inter_mask = true_adj[triu] == 0

    mi_vals = mi[triu]
    intra_mi = mi_vals[intra_mask]
    inter_mi = mi_vals[inter_mask]

    intra_mean = float(np.mean(intra_mi)) if len(intra_mi) > 0 else 0.0
    intra_std = float(np.std(intra_mi)) if len(intra_mi) > 0 else 0.0
    inter_mean = float(np.mean(inter_mi)) if len(inter_mi) > 0 else 0.0
    inter_max = float(np.max(inter_mi)) if len(inter_mi) > 0 else 0.0
    snr = intra_mean / max(1e-9, inter_mean)

    return {
        "intra_mi_mean": intra_mean,
        "intra_mi_std": intra_std,
        "inter_mi_mean": inter_mean,
        "inter_mi_max": inter_max,
        "snr": snr,
    }


def run_single_experiment(
    n: int,
    m: int,
    weighting_mode: str,
    seed: int,
    beta: float = 1.0,
    n_trap: int = 5,
) -> Dict[str, Any]:
    """Execute one experimental replication for given (n, m, weighting, seed)."""
    rng = np.random.default_rng(seed)
    X, F = generate_trap5_dataset(n, m, rng, n_trap=n_trap)
    true_adj = get_true_trap5_adj(n, n_trap=n_trap)

    # 1. Weights & ESS
    p = compute_selection_probabilities(F, mode=weighting_mode, beta=beta)
    if p is None:
        p = np.full(len(F), 1.0 / len(F), dtype=np.float64)
    neff = effective_sample_size_from_p(p)

    # 2. Block probabilities
    block_probs = compute_block_probabilities(X, p, n_trap=n_trap)
    p0_mean = float(np.mean(block_probs[0, :]))
    p0_std = float(np.std(block_probs[0, :]))
    p1_mean = float(np.mean(block_probs[1, :]))
    p1_std = float(np.std(block_probs[1, :]))

    # 3. Pairwise MI matrix
    card = np.array([2] * n, dtype=int)
    mi = compute_mutual_information_matrix(X, card, weights=p)
    mi_stats = compute_mi_signal_noise(mi, true_adj)

    # 4. Structure learning methods
    # Method 1: JT_Scaffold_k8
    ktree_8, _, _ = build_mi_ktree(mi, k=8)
    adj_jt8 = np.maximum(ktree_8, ktree_8.T)
    m_jt8 = compute_graph_metrics(adj_jt8, true_adj)

    # Method 2: KTree_GTest (Dynamic coupling scaffold with k=5 and G-test)
    dyn_scaff, _, _ = build_dynamic_coupling_scaffold(
        mi, k=5, criterion="gtest", n_eff=neff, alpha=0.01
    )
    adj_dyn = np.maximum(dyn_scaff, dyn_scaff.T)
    m_dyn = compute_graph_metrics(adj_dyn, true_adj)

    # Method 3: Fast_BN_K2
    try:
        bn = bayes_nets.BayesianNetwork(n_vars=n, cardinality=card)
        bn.fit(X, method="k2", sample_weights=p)
        adj_bn_dir = bn.to_adjacency_matrix()
        adj_bn = np.maximum(adj_bn_dir, adj_bn_dir.T)
        m_bn = compute_graph_metrics(adj_bn, true_adj)
    except Exception as e:
        adj_bn = np.zeros((n, n), dtype=int)
        m_bn = compute_graph_metrics(adj_bn, true_adj)

    # Method 4: Affinity_Prop
    try:
        # Precomputed affinity is MI
        ap = AffinityPropagation(affinity="precomputed", random_state=42).fit(mi)
        adj_ap = np.zeros((n, n), dtype=int)
        for i in range(n):
            for j in range(i + 1, n):
                if ap.labels_[i] == ap.labels_[j]:
                    adj_ap[i, j] = adj_ap[j, i] = 1
        m_ap = compute_graph_metrics(adj_ap, true_adj)
    except Exception as e:
        adj_ap = np.zeros((n, n), dtype=int)
        m_ap = compute_graph_metrics(adj_ap, true_adj)

    # Method 5: GTest_Direct
    n_pairs = n * (n - 1) // 2
    crit_val = stats.chi2.ppf(1.0 - 0.01 / max(1, n_pairs), df=1)
    th_gtest = crit_val / (2.0 * neff * np.log(2.0))
    adj_gtest = (mi >= th_gtest).astype(int)
    np.fill_diagonal(adj_gtest, 0)
    m_gtest = compute_graph_metrics(adj_gtest, true_adj)

    res = {
        "n": n,
        "m": m,
        "n_samples": 2 * n * m,
        "weighting": weighting_mode,
        "seed": seed,
        "neff": neff,
        "p00000_mean": p0_mean,
        "p00000_std": p0_std,
        "p11111_mean": p1_mean,
        "p11111_std": p1_std,
        **mi_stats,
        "JT_Scaffold_k8_rec": m_jt8["recall"],
        "JT_Scaffold_k8_prec": m_jt8["precision"],
        "JT_Scaffold_k8_f1": m_jt8["f1"],
        "KTree_GTest_rec": m_dyn["recall"],
        "KTree_GTest_prec": m_dyn["precision"],
        "KTree_GTest_f1": m_dyn["f1"],
        "Fast_BN_K2_rec": m_bn["recall"],
        "Fast_BN_K2_prec": m_bn["precision"],
        "Fast_BN_K2_f1": m_bn["f1"],
        "Affinity_Prop_rec": m_ap["recall"],
        "Affinity_Prop_prec": m_ap["precision"],
        "Affinity_Prop_f1": m_ap["f1"],
        "GTest_Direct_rec": m_gtest["recall"],
        "GTest_Direct_prec": m_gtest["precision"],
        "GTest_Direct_f1": m_gtest["f1"],
    }

    # Save detailed block probs if n=100 and specific m values
    if n == 100 and m in [5, 20, 50] and seed == 42:
        res["block_probs_matrix"] = block_probs.tolist()

    return res


def run_experiment_grid(
    n_list: List[int],
    m_list: List[int],
    weightings: List[str],
    seeds: List[int],
    n_workers: int = 4,
    output_dir: str = "results/trap5_structure_study",
) -> pd.DataFrame:
    """Run full parameter sweep across n, m, weightings, and seeds."""
    os.makedirs(output_dir, exist_ok=True)
    tasks = []
    for n in n_list:
        for m in m_list:
            for w in weightings:
                for s in seeds:
                    tasks.append((n, m, w, s))

    print(f"Total experimental tasks: {len(tasks)}")
    t0 = time.time()
    results = []
    detailed_matrices = {}

    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            future_to_task = {
                executor.submit(run_single_experiment, n, m, w, s): (n, m, w, s)
                for (n, m, w, s) in tasks
            }
            completed = 0
            for future in as_completed(future_to_task):
                completed += 1
                task = future_to_task[future]
                try:
                    res = future.result()
                    if "block_probs_matrix" in res:
                        key = f"n{res['n']}_m{res['m']}_{res['weighting']}"
                        detailed_matrices[key] = res.pop("block_probs_matrix")
                    results.append(res)
                except Exception as e:
                    print(f"Task {task} failed with error: {e}")
                if completed % 50 == 0 or completed == len(tasks):
                    elapsed = time.time() - t0
                    print(f"Progress: {completed}/{len(tasks)} ({elapsed:.1f}s)")
    else:
        for idx, (n, m, w, s) in enumerate(tasks):
            res = run_single_experiment(n, m, w, s)
            if "block_probs_matrix" in res:
                key = f"n{res['n']}_m{res['m']}_{res['weighting']}"
                detailed_matrices[key] = res.pop("block_probs_matrix")
            results.append(res)
            if (idx + 1) % 50 == 0 or (idx + 1) == len(tasks):
                elapsed = time.time() - t0
                print(f"Progress: {idx+1}/{len(tasks)} ({elapsed:.1f}s)")

    df = pd.DataFrame(results)
    csv_path = os.path.join(output_dir, "trap5_structure_study_raw.csv")
    df.to_csv(csv_path, index=False)
    print(f"Raw results saved to {csv_path}")

    # Save detailed matrices
    matrix_path = os.path.join(output_dir, "detailed_block_matrices.json")
    with open(matrix_path, "w") as f:
        json.dump(detailed_matrices, f, indent=2)
    print(f"Detailed block matrices saved to {matrix_path}")

    # Grouped summary
    methods = [
        "JT_Scaffold_k8",
        "KTree_GTest",
        "Fast_BN_K2",
        "Affinity_Prop",
        "GTest_Direct",
    ]
    metrics = ["rec", "prec", "f1"]
    metric_cols = [f"{m}_{met}" for m in methods for met in metrics]
    agg_cols = [
        "p00000_mean",
        "p11111_mean",
        "intra_mi_mean",
        "inter_mi_mean",
        "snr",
        "neff",
    ] + metric_cols

    summary_df = (
        df.groupby(["n", "m", "weighting"])[agg_cols]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary_path = os.path.join(output_dir, "trap5_structure_study_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"Aggregated summary saved to {summary_path}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Trap5 Structure Learning Study"
    )
    parser.add_argument(
        "--n_list",
        nargs="+",
        type=int,
        default=[20, 40, 60, 80, 100],
        help="Problem dimensions n",
    )
    parser.add_argument(
        "--m_list",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 35, 40, 45, 50],
        help="Repeat count m",
    )
    parser.add_argument(
        "--weightings",
        nargs="+",
        type=str,
        default=["proportional", "boltzmann"],
        help="Weighting modes",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44, 45, 46],
        help="Random seeds",
    )
    parser.add_argument(
        "--n_workers",
        type=int,
        default=4,
        help="Number of parallel worker processes",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/trap5_structure_study",
        help="Output directory",
    )

    args = parser.parse_args()
    print("Running Trap5 Structure Learning Study...")
    print(f"Dimensions n: {args.n_list}")
    print(f"Repeats m:    {args.m_list}")
    print(f"Weightings:   {args.weightings}")
    print(f"Seeds:        {args.seeds}")

    run_experiment_grid(
        n_list=args.n_list,
        m_list=args.m_list,
        weightings=args.weightings,
        seeds=args.seeds,
        n_workers=args.n_workers,
        output_dir=args.output_dir,
    )
