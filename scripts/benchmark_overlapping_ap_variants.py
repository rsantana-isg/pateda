#!/usr/bin/env python3
"""
Benchmark Overlapping Affinity Propagation Algorithms on Overlapping Trap-5.

Compares:
1. Hard_AP:            Standard non-overlapping Affinity Propagation (baseline)
2. Alg1_FAP_Softmax:   Softmax-Fuzzy Affinity Propagation (Algorithm 1)
3. Alg2_OAP_Margin:    Net-Affinity Margin Extraction (Algorithm 2)
4. Alg3_Exemplar_KNN:  Exemplar-Centric Proximity Ranking (Algorithm 3)
5. JT_Screen_Random:   Random Null-Model JT Screening (reference from previous study)

Evaluates:
- Varying problem dimensions n in {21, 41, 61, 81, 101}
- Sample multipliers m in {5, 10, 20, 35, 50} (N = 2nm solutions)
- Boltzmann selection beta in {0.5, 1.0, 1.5}
- 5 independent random seeds {101, 102, 103, 104, 105}
- Performance metrics: F1, Recall, Precision, Edge count
- Computational execution times (ms) per trial
"""

import os
import sys
import time
import argparse
from typing import Dict, List, Tuple, Any
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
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
from pateda.learning.jt_screening import (
    screen_candidates_random,
    build_screened_scaffold,
)
from pateda.learning.overlapping_ap import (
    run_affinity_propagation,
    overlapping_ap_fuzzy_softmax,
    overlapping_ap_margin,
    overlapping_ap_exemplar_knn,
    build_candidate_graph,
)
from scripts.overlapping_trap5_jt_screening_study import (
    generate_overlapping_trap5_dataset,
    get_true_overlapping_trap5_adj,
    compute_graph_metrics,
    compute_mi_signal_noise,
)


def run_single_overlapping_ap_trial(
    n: int,
    m: int,
    beta: float,
    seed: int,
    k_max: int = 8,
) -> Dict[str, Any]:
    """Execute one experimental trial for (n, m, beta, seed)."""
    rng = np.random.default_rng(seed)

    # 1. Dataset generation
    t0 = time.perf_counter()
    X, F = generate_overlapping_trap5_dataset(n, m, rng)
    t_data_gen = time.perf_counter() - t0

    true_adj = get_true_overlapping_trap5_adj(n)

    # 2. Boltzmann weights & ESS
    p = compute_selection_probabilities(F, mode="boltzmann", beta=beta)
    if p is None:
        p = np.full(len(F), 1.0 / len(F), dtype=np.float64)
    neff = effective_sample_size_from_p(p)

    # 3. Pairwise MI matrix
    t0 = time.perf_counter()
    card = np.array([2] * n, dtype=int)
    mi = compute_mutual_information_matrix(X, card, weights=p)
    t_mi = time.perf_counter() - t0
    mi_stats = compute_mi_signal_noise(mi, true_adj)

    # 4. Method 1: Standard Hard AP (Baseline)
    t0 = time.perf_counter()
    try:
        ap = AffinityPropagation(affinity="precomputed", random_state=42).fit(mi)
        adj_hard = np.zeros((n, n), dtype=int)
        for i in range(n):
            for j in range(i + 1, n):
                if ap.labels_[i] == ap.labels_[j]:
                    adj_hard[i, j] = adj_hard[j, i] = 1
        m_hard = compute_graph_metrics(adj_hard, true_adj)
    except Exception:
        adj_hard = np.zeros((n, n), dtype=int)
        m_hard = compute_graph_metrics(adj_hard, true_adj)
    t_hard = time.perf_counter() - t0

    # 5. Method 2: Algorithm 1 - Softmax-Fuzzy AP
    t0 = time.perf_counter()
    cands_alg1, info1 = overlapping_ap_fuzzy_softmax(
        mi, k_max=k_max, tau_scale=1.0, theta_factor=1.5, random_state=42
    )
    adj_alg1_and = build_candidate_graph(cands_alg1, n=n, rule="and")
    t_alg1 = time.perf_counter() - t0
    adj_alg1_or = build_candidate_graph(cands_alg1, n=n, rule="or")
    m_alg1_and = compute_graph_metrics(adj_alg1_and, true_adj)
    m_alg1_or = compute_graph_metrics(adj_alg1_or, true_adj)

    # 6. Method 3: Algorithm 2 - Net-Affinity Margin Extraction
    t0 = time.perf_counter()
    cands_alg2, info2 = overlapping_ap_margin(
        mi, k_max=k_max, delta_ratio=0.75, random_state=42
    )
    adj_alg2_and = build_candidate_graph(cands_alg2, n=n, rule="and")
    t_alg2 = time.perf_counter() - t0
    adj_alg2_or = build_candidate_graph(cands_alg2, n=n, rule="or")
    m_alg2_and = compute_graph_metrics(adj_alg2_and, true_adj)
    m_alg2_or = compute_graph_metrics(adj_alg2_or, true_adj)

    # 7. Method 4: Algorithm 3 - Exemplar-Centric Proximity Ranking
    t0 = time.perf_counter()
    cands_alg3, info3 = overlapping_ap_exemplar_knn(
        mi, k_max=k_max, alpha=0.2, tau_scale=1.0, random_state=42
    )
    adj_alg3_and = build_candidate_graph(cands_alg3, n=n, rule="and")
    t_alg3 = time.perf_counter() - t0
    adj_alg3_or = build_candidate_graph(cands_alg3, n=n, rule="or")
    m_alg3_and = compute_graph_metrics(adj_alg3_and, true_adj)
    m_alg3_or = compute_graph_metrics(adj_alg3_or, true_adj)

    # 8. Method 5: JT_Screen_Random (Reference from previous study)
    t0 = time.perf_counter()
    rng_rnd = np.random.default_rng(seed + 10007)
    dep_rnd = screen_candidates_random(mi, k=k_max, r=4, rng=rng_rnd, l_start=2)
    adj_jt_rnd = build_screened_scaffold(dep_rnd, n=n, rule="and")
    t_jt_rnd = time.perf_counter() - t0
    m_jt_rnd = compute_graph_metrics(adj_jt_rnd, true_adj)

    res = {
        "n": n,
        "n_blocks": (n - 1) // 4,
        "m": m,
        "beta": beta,
        "seed": seed,
        "n_samples": 2 * n * m,
        "neff": neff,
        **mi_stats,
        # Execution times (seconds)
        "time_data_gen": t_data_gen,
        "time_mi": t_mi,
        "time_Hard_AP": t_hard,
        "time_Alg1_FAP_Softmax": t_alg1,
        "time_Alg2_OAP_Margin": t_alg2,
        "time_Alg3_Exemplar_KNN": t_alg3,
        "time_JT_Screen_Random": t_jt_rnd,
        # Hard AP Metrics
        "Hard_AP_rec": m_hard["recall"],
        "Hard_AP_prec": m_hard["precision"],
        "Hard_AP_f1": m_hard["f1"],
        "Hard_AP_edges": m_hard["n_edges"],
        # Alg 1 (FAP Softmax - AND)
        "Alg1_FAP_Softmax_rec": m_alg1_and["recall"],
        "Alg1_FAP_Softmax_prec": m_alg1_and["precision"],
        "Alg1_FAP_Softmax_f1": m_alg1_and["f1"],
        "Alg1_FAP_Softmax_edges": m_alg1_and["n_edges"],
        # Alg 1 (FAP Softmax - OR)
        "Alg1_FAP_Softmax_OR_rec": m_alg1_or["recall"],
        "Alg1_FAP_Softmax_OR_prec": m_alg1_or["precision"],
        "Alg1_FAP_Softmax_OR_f1": m_alg1_or["f1"],
        "Alg1_FAP_Softmax_OR_edges": m_alg1_or["n_edges"],
        # Alg 2 (OAP Margin - AND)
        "Alg2_OAP_Margin_rec": m_alg2_and["recall"],
        "Alg2_OAP_Margin_prec": m_alg2_and["precision"],
        "Alg2_OAP_Margin_f1": m_alg2_and["f1"],
        "Alg2_OAP_Margin_edges": m_alg2_and["n_edges"],
        # Alg 2 (OAP Margin - OR)
        "Alg2_OAP_Margin_OR_rec": m_alg2_or["recall"],
        "Alg2_OAP_Margin_OR_prec": m_alg2_or["precision"],
        "Alg2_OAP_Margin_OR_f1": m_alg2_or["f1"],
        "Alg2_OAP_Margin_OR_edges": m_alg2_or["n_edges"],
        # Alg 3 (Exemplar KNN - AND)
        "Alg3_Exemplar_KNN_rec": m_alg3_and["recall"],
        "Alg3_Exemplar_KNN_prec": m_alg3_and["precision"],
        "Alg3_Exemplar_KNN_f1": m_alg3_and["f1"],
        "Alg3_Exemplar_KNN_edges": m_alg3_and["n_edges"],
        # Alg 3 (Exemplar KNN - OR)
        "Alg3_Exemplar_KNN_OR_rec": m_alg3_or["recall"],
        "Alg3_Exemplar_KNN_OR_prec": m_alg3_or["precision"],
        "Alg3_Exemplar_KNN_OR_f1": m_alg3_or["f1"],
        "Alg3_Exemplar_KNN_OR_edges": m_alg3_or["n_edges"],
        # Reference JT Screen Random
        "JT_Screen_Random_rec": m_jt_rnd["recall"],
        "JT_Screen_Random_prec": m_jt_rnd["precision"],
        "JT_Screen_Random_f1": m_jt_rnd["f1"],
        "JT_Screen_Random_edges": m_jt_rnd["n_edges"],
    }
    return res


def run_benchmark_grid(
    n_list: List[int],
    m_list: List[int],
    betas: List[float],
    seeds: List[int],
    n_workers: int = 12,
    output_dir: str = "results/overlapping_ap_benchmark",
) -> pd.DataFrame:
    """Run full benchmark grid."""
    os.makedirs(output_dir, exist_ok=True)
    tasks = []
    for n in n_list:
        for m in m_list:
            for b in betas:
                for s in seeds:
                    tasks.append((n, m, b, s))

    print(f"Total benchmark tasks: {len(tasks)}")
    t0 = time.time()
    results = []

    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            future_to_task = {
                executor.submit(run_single_overlapping_ap_trial, n, m, b, s): (n, m, b, s)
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
                if completed % 50 == 0 or completed == len(tasks):
                    elapsed = time.time() - t0
                    print(f"Progress: {completed}/{len(tasks)} ({elapsed:.1f}s, {elapsed/completed*1000:.1f}ms/task)")
    else:
        for idx, (n, m, b, s) in enumerate(tasks):
            res = run_single_overlapping_ap_trial(n, m, b, s)
            results.append(res)
            if (idx + 1) % 50 == 0 or (idx + 1) == len(tasks):
                elapsed = time.time() - t0
                print(f"Progress: {idx+1}/{len(tasks)} ({elapsed:.1f}s)")

    df = pd.DataFrame(results)
    raw_path = os.path.join(output_dir, "raw_results.csv")
    df.to_csv(raw_path, index=False)
    print(f"Saved raw results to: {raw_path}")

    # Compute summary across seeds
    group_cols = ["n", "n_blocks", "m", "beta"]
    metric_cols = [c for c in df.columns if c not in group_cols + ["seed", "n_samples"]]

    agg_dict = {c: ["mean", "std"] for c in metric_cols}
    agg_dict["n_samples"] = "first"
    summary_df = df.groupby(group_cols).agg(agg_dict).reset_index()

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
    parser = argparse.ArgumentParser(description="Overlapping AP Benchmark")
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
        default=[5, 10, 20, 35, 50],
        help="Sample multipliers m",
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
        help="Worker processes",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/overlapping_ap_benchmark",
        help="Output directory",
    )

    args = parser.parse_args()
    print("Launching Overlapping AP Benchmark across dimensions n...")
    print(f"Dimensions n: {args.n_list}")
    print(f"Multipliers m: {args.m_list}")
    print(f"Betas:        {args.betas}")
    print(f"Seeds:        {args.seeds}")
    print(f"Workers:      {args.n_workers}")

    run_benchmark_grid(
        n_list=args.n_list,
        m_list=args.m_list,
        betas=args.betas,
        seeds=args.seeds,
        n_workers=args.n_workers,
        output_dir=args.output_dir,
    )
