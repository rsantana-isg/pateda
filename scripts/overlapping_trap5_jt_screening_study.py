#!/usr/bin/env python3
"""
Study of Post-Selection Screening Methods for JT-Scaffold Structure Learning on Overlapping Trap5.

Investigates:
1. Problem:
   - Overlapping Trap-5 benchmark where adjacent blocks of 5 variables share 1 variable.
   - For example:
     - n=21: (x0..x4), (x4..x8), (x8..x12), (x12..x16), (x16..x20) [5 blocks]
     - n in {21, 41, 61, 81, 101} where n = 5 + 4 * (B - 1) for B in {5, 10, 15, 20, 25}.
2. Candidate Screening Strategies:
   - JT_Standard_k8:       Baseline MI-guided k-tree scaffold (k=8, no filtering)
   - JT_Screen_Random:     Average group MI tested against r=4 non-top-k alternatives
   - JT_Screen_GTest:      Bonferroni-corrected G-test statistical independence threshold
   - JT_Screen_MinLink:    Minimum group linkage (clique cohesion) against r=4 alternatives
   - Affinity_Prop:        Unsupervised Affinity Propagation clustering (benchmark reference)
3. Symmetrization rules:
   - AND-rule: Mutual reciprocity (edge exists iff both endpoints select each other)
   - OR-rule: Union (edge exists if either endpoint selects the other)
4. Boltzmann weighting temperature parameters:
   - beta in {0.5, 1.0, 1.5}
5. Sample scales & seeds:
   - m in {1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 35, 40, 45, 50} (2*n*m solutions)
   - Seeds: {101, 102, 103, 104, 105}
6. Metrics:
   - F1, Recall, Precision, number of predicted edges
   - Computational execution time (ms) for each algorithm
"""

import os
import sys
import time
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

from pateda.selection.weighting import (
    compute_selection_probabilities,
    effective_sample_size_from_p,
)
from pateda.learning.utils.mutual_information import compute_mutual_information_matrix
from pateda.learning.bounded_bn import build_mi_ktree
from pateda.learning.jt_screening import (
    screen_candidates_random,
    screen_candidates_gtest,
    screen_candidates_minlink,
    build_screened_scaffold,
)


def eval_overlapping_trap5_single(x: np.ndarray) -> float:
    """Evaluate a single solution on 1-variable overlapping Trap5."""
    n = len(x)
    n_blocks = (n - 1) // 4
    val = 0.0
    for b in range(n_blocks):
        sub = x[4 * b : 4 * b + 5]
        s = int(np.sum(sub))
        val += 5.0 if s == 5 else float(4 - s)
    return val


def generate_overlapping_trap5_dataset(
    n: int, m: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate dataset: local search trajectory (n+1) + random solutions (n-1) repeated m times.
    
    Optimized with incremental fitness updates on overlapping block partitions.
    """
    n_blocks = (n - 1) // 4
    X_list = []
    F_list = []

    # Map each variable index to the block indices it belongs to (at most 2 blocks)
    var_to_blocks = [[] for _ in range(n)]
    for b in range(n_blocks):
        for v in range(4 * b, 4 * b + 5):
            var_to_blocks[v].append(b)

    for _ in range(m):
        # Initial random solution
        x = rng.integers(0, 2, size=n, dtype=np.int64)
        block_sums = np.zeros(n_blocks, dtype=np.int64)
        for b in range(n_blocks):
            block_sums[b] = np.sum(x[4 * b : 4 * b + 5])

        f = 0.0
        for b in range(n_blocks):
            s = int(block_sums[b])
            f += 5.0 if s == 5 else float(4 - s)

        X_list.append(x.copy())
        F_list.append(f)

        # Local search pass
        order = rng.permutation(n)
        for v in order:
            cand = x.copy()
            new_val = 1 - cand[v]
            delta_val = 1 if new_val == 1 else -1
            cand[v] = new_val

            # Compute candidate fitness via delta updates on affected blocks
            f_cand = f
            for b in var_to_blocks[v]:
                old_s = int(block_sums[b])
                new_s = old_s + delta_val
                old_contrib = 5.0 if old_s == 5 else float(4 - old_s)
                new_contrib = 5.0 if new_s == 5 else float(4 - new_s)
                f_cand += (new_contrib - old_contrib)

            X_list.append(cand.copy())
            F_list.append(f_cand)

            if f_cand > f:
                x = cand
                f = f_cand
                for b in var_to_blocks[v]:
                    block_sums[b] += delta_val

        # n - 1 random solutions
        for _ in range(n - 1):
            r = rng.integers(0, 2, size=n, dtype=np.int64)
            fr = 0.0
            for b in range(n_blocks):
                s = int(np.sum(r[4 * b : 4 * b + 5]))
                fr += 5.0 if s == 5 else float(4 - s)
            X_list.append(r)
            F_list.append(fr)

    return np.array(X_list, dtype=np.int64), np.array(F_list, dtype=np.float64)


def get_true_overlapping_trap5_adj(n: int) -> np.ndarray:
    """Return ground-truth undirected adjacency matrix for 1-var overlapping Trap5.
    
    Each block of 5 consecutive variables forms a 5-clique. Adjacent blocks share
    exactly 1 boundary variable (e.g. x_4 is shared between block 0 and block 1).
    Total true undirected edges = n_blocks * 10 = ((n - 1) // 4) * 10.
    """
    n_blocks = (n - 1) // 4
    true_adj = np.zeros((n, n), dtype=int)
    for b in range(n_blocks):
        start = 4 * b
        end = start + 5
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


def compute_overlapping_block_probabilities(
    X: np.ndarray, weights: np.ndarray, n: int
) -> np.ndarray:
    """Compute 2 x (n_blocks) matrix representing P(00000) and P(11111)."""
    n_blocks = (n - 1) // 4
    probs = np.zeros((2, n_blocks), dtype=np.float64)
    w = weights / np.sum(weights)

    for b in range(n_blocks):
        sub = X[:, 4 * b : 4 * b + 5]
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


def run_single_overlapping_screening_experiment(
    n: int,
    m: int,
    beta: float,
    seed: int,
    k: int = 8,
    r: int = 4,
) -> Dict[str, Any]:
    """Execute one experimental trial for (n, m, beta, seed) on overlapping Trap5."""
    rng = np.random.default_rng(seed)
    t_start_gen = time.perf_counter()
    X, F = generate_overlapping_trap5_dataset(n, m, rng)
    t_data_gen = time.perf_counter() - t_start_gen

    true_adj = get_true_overlapping_trap5_adj(n)

    # 1. Boltzmann selection weights & ESS
    p = compute_selection_probabilities(F, mode="boltzmann", beta=beta)
    if p is None:
        p = np.full(len(F), 1.0 / len(F), dtype=np.float64)
    neff = effective_sample_size_from_p(p)

    # 2. Block probabilities
    block_probs = compute_overlapping_block_probabilities(X, p, n=n)
    p0_mean = float(np.mean(block_probs[0, :]))
    p1_mean = float(np.mean(block_probs[1, :]))

    # 3. Pairwise MI matrix
    t_start_mi = time.perf_counter()
    card = np.array([2] * n, dtype=int)
    mi = compute_mutual_information_matrix(X, card, weights=p)
    t_mi = time.perf_counter() - t_start_mi
    mi_stats = compute_mi_signal_noise(mi, true_adj)

    # 4. Method 1: Baseline JT_Standard_k8
    t0 = time.perf_counter()
    ktree_8, _, _ = build_mi_ktree(mi, k=k)
    adj_base = np.maximum(ktree_8, ktree_8.T)
    t_base = time.perf_counter() - t0
    m_base = compute_graph_metrics(adj_base, true_adj)

    # 5. Method 2: JT_Screen_Random (r=4 random alternatives)
    t0 = time.perf_counter()
    rng_rnd = np.random.default_rng(seed + 10007)
    dep_rnd = screen_candidates_random(mi, k=k, r=r, rng=rng_rnd, l_start=2)
    adj_rnd_and = build_screened_scaffold(dep_rnd, n=n, rule="and")
    t_rnd = time.perf_counter() - t0
    adj_rnd_or = build_screened_scaffold(dep_rnd, n=n, rule="or")
    m_rnd_and = compute_graph_metrics(adj_rnd_and, true_adj)
    m_rnd_or = compute_graph_metrics(adj_rnd_or, true_adj)

    # 6. Method 3: JT_Screen_GTest (Bonferroni-corrected G-test)
    t0 = time.perf_counter()
    dep_gtest = screen_candidates_gtest(mi, k=k, neff=neff, alpha=0.01, l_start=2)
    adj_g_and = build_screened_scaffold(dep_gtest, n=n, rule="and")
    t_gtest = time.perf_counter() - t0
    adj_g_or = build_screened_scaffold(dep_gtest, n=n, rule="or")
    m_g_and = compute_graph_metrics(adj_g_and, true_adj)
    m_g_or = compute_graph_metrics(adj_g_or, true_adj)

    # 7. Method 4: JT_Screen_MinLink (Clique cohesion null screening)
    t0 = time.perf_counter()
    rng_ml = np.random.default_rng(seed + 20011)
    dep_minlink = screen_candidates_minlink(mi, k=k, r=r, rng=rng_ml, l_start=2)
    adj_ml_and = build_screened_scaffold(dep_minlink, n=n, rule="and")
    t_minlink = time.perf_counter() - t0
    adj_ml_or = build_screened_scaffold(dep_minlink, n=n, rule="or")
    m_ml_and = compute_graph_metrics(adj_ml_and, true_adj)
    m_ml_or = compute_graph_metrics(adj_ml_or, true_adj)

    # 8. Method 5: Affinity_Prop (Clustering reference)
    t0 = time.perf_counter()
    try:
        ap = AffinityPropagation(affinity="precomputed", random_state=42).fit(mi)
        adj_ap = np.zeros((n, n), dtype=int)
        for i in range(n):
            for j in range(i + 1, n):
                if ap.labels_[i] == ap.labels_[j]:
                    adj_ap[i, j] = adj_ap[j, i] = 1
        m_ap = compute_graph_metrics(adj_ap, true_adj)
    except Exception:
        adj_ap = np.zeros((n, n), dtype=int)
        m_ap = compute_graph_metrics(adj_ap, true_adj)
    t_ap = time.perf_counter() - t0

    res = {
        "n": n,
        "n_blocks": (n - 1) // 4,
        "m": m,
        "beta": beta,
        "seed": seed,
        "n_samples": 2 * n * m,
        "neff": neff,
        "p00000_mean": p0_mean,
        "p11111_mean": p1_mean,
        **mi_stats,
        # Execution times (seconds)
        "time_data_gen": t_data_gen,
        "time_mi": t_mi,
        "time_JT_Standard_k8": t_base,
        "time_JT_Screen_Random": t_rnd,
        "time_JT_Screen_GTest": t_gtest,
        "time_JT_Screen_MinLink": t_minlink,
        "time_Affinity_Prop": t_ap,
        # Baseline JT_Standard_k8
        "JT_Standard_k8_rec": m_base["recall"],
        "JT_Standard_k8_prec": m_base["precision"],
        "JT_Standard_k8_f1": m_base["f1"],
        "JT_Standard_k8_edges": m_base["n_edges"],
        # Screening Random (AND)
        "JT_Screen_Random_rec": m_rnd_and["recall"],
        "JT_Screen_Random_prec": m_rnd_and["precision"],
        "JT_Screen_Random_f1": m_rnd_and["f1"],
        "JT_Screen_Random_edges": m_rnd_and["n_edges"],
        # Screening Random (OR)
        "JT_Screen_Random_OR_rec": m_rnd_or["recall"],
        "JT_Screen_Random_OR_prec": m_rnd_or["precision"],
        "JT_Screen_Random_OR_f1": m_rnd_or["f1"],
        "JT_Screen_Random_OR_edges": m_rnd_or["n_edges"],
        # Screening GTest (AND)
        "JT_Screen_GTest_rec": m_g_and["recall"],
        "JT_Screen_GTest_prec": m_g_and["precision"],
        "JT_Screen_GTest_f1": m_g_and["f1"],
        "JT_Screen_GTest_edges": m_g_and["n_edges"],
        # Screening GTest (OR)
        "JT_Screen_GTest_OR_rec": m_g_or["recall"],
        "JT_Screen_GTest_OR_prec": m_g_or["precision"],
        "JT_Screen_GTest_OR_f1": m_g_or["f1"],
        "JT_Screen_GTest_OR_edges": m_g_or["n_edges"],
        # Screening MinLink (AND)
        "JT_Screen_MinLink_rec": m_ml_and["recall"],
        "JT_Screen_MinLink_prec": m_ml_and["precision"],
        "JT_Screen_MinLink_f1": m_ml_and["f1"],
        "JT_Screen_MinLink_edges": m_ml_and["n_edges"],
        # Screening MinLink (OR)
        "JT_Screen_MinLink_OR_rec": m_ml_or["recall"],
        "JT_Screen_MinLink_OR_prec": m_ml_or["precision"],
        "JT_Screen_MinLink_OR_f1": m_ml_or["f1"],
        "JT_Screen_MinLink_OR_edges": m_ml_or["n_edges"],
        # Affinity Propagation Reference
        "Affinity_Prop_rec": m_ap["recall"],
        "Affinity_Prop_prec": m_ap["precision"],
        "Affinity_Prop_f1": m_ap["f1"],
        "Affinity_Prop_edges": m_ap["n_edges"],
    }
    return res


def run_overlapping_experiment_grid(
    n_list: List[int],
    m_list: List[int],
    betas: List[float],
    seeds: List[int],
    n_workers: int = 12,
    output_dir: str = "results/overlapping_trap5_jt_screening_study",
) -> pd.DataFrame:
    """Run full grid of screening experiments on overlapping Trap-5."""
    os.makedirs(output_dir, exist_ok=True)
    tasks = []
    for n in n_list:
        for m in m_list:
            for b in betas:
                for s in seeds:
                    tasks.append((n, m, b, s))

    print(f"Total experimental tasks: {len(tasks)}")
    t0 = time.time()
    results = []

    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            future_to_task = {
                executor.submit(run_single_overlapping_screening_experiment, n, m, b, s): (n, m, b, s)
                for (n, m, b, s) in tasks
            }
            completed = 0
            for future in as_completed(future_to_task):
                completed += 1
                task = future_to_task[future]
                try:
                    res = future.result()
                    results.append(res)
                except Exception as e:
                    print(f"Task {task} failed with error: {e}")
                if completed % 100 == 0 or completed == len(tasks):
                    elapsed = time.time() - t0
                    print(f"Progress: {completed}/{len(tasks)} ({elapsed:.1f}s, {elapsed/completed*1000:.1f}ms/task)")
    else:
        for idx, (n, m, b, s) in enumerate(tasks):
            res = run_single_overlapping_screening_experiment(n, m, b, s)
            results.append(res)
            if (idx + 1) % 100 == 0 or (idx + 1) == len(tasks):
                elapsed = time.time() - t0
                print(f"Progress: {idx+1}/{len(tasks)} ({elapsed:.1f}s)")

    df = pd.DataFrame(results)
    raw_path = os.path.join(output_dir, "raw_results.csv")
    df.to_csv(raw_path, index=False)
    print(f"Saved raw results to: {raw_path}")

    # Compute aggregation across seeds
    group_cols = ["n", "n_blocks", "m", "beta"]
    metric_cols = [c for c in df.columns if c not in group_cols + ["seed", "n_samples"]]

    agg_dict = {c: ["mean", "std"] for c in metric_cols}
    agg_dict["n_samples"] = "first"
    summary_df = df.groupby(group_cols).agg(agg_dict).reset_index()

    # Flatten column names
    flattened_cols = []
    for col in summary_df.columns:
        if isinstance(col, tuple):
            if col[1] in ("mean", "std"):
                flattened_cols.append(f"{col[0]}_{col[1]}")
            else:
                flattened_cols.append(col[0])
        else:
            flattened_cols.append(col)
    summary_df.columns = flattened_cols

    summary_path = os.path.join(output_dir, "summary_results.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved summary results to: {summary_path}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Overlapping Trap5 JT Scaffold Screening Study"
    )
    parser.add_argument(
        "--n_list",
        nargs="+",
        type=int,
        default=[21, 41, 61, 81, 101],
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
        "--betas",
        nargs="+",
        type=float,
        default=[0.5, 1.0, 1.5],
        help="Boltzmann beta values",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[101, 102, 103, 104, 105],
        help="Random seeds",
    )
    parser.add_argument(
        "--n_workers",
        type=int,
        default=12,
        help="Number of parallel worker processes",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/overlapping_trap5_jt_screening_study",
        help="Output directory",
    )

    args = parser.parse_args()
    print("Running Overlapping Trap5 JT Scaffold Screening Study...")
    print(f"Dimensions n: {args.n_list}")
    print(f"Repeats m:    {args.m_list}")
    print(f"Betas:        {args.betas}")
    print(f"Seeds:        {args.seeds}")
    print(f"Workers:      {args.n_workers}")

    run_overlapping_experiment_grid(
        n_list=args.n_list,
        m_list=args.m_list,
        betas=args.betas,
        seeds=args.seeds,
        n_workers=args.n_workers,
        output_dir=args.output_dir,
    )
