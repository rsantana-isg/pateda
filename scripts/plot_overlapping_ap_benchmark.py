#!/usr/bin/env python3
"""
Generate publication-quality figures for Overlapping Affinity Propagation Benchmark.

Produces:
1. fig_overlapping_ap_f1_vs_n.pdf: F1 score vs dimension n across algorithms.
2. fig_overlapping_ap_computational_time.pdf: Execution time (ms) vs dimension n.
3. fig_overlapping_ap_precision_recall.pdf: Precision vs Recall breakdown.
4. fig_overlapping_ap_f1_vs_m.pdf: F1 vs sample multiplier m for n=41 and n=101.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Style configuration
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "lines.linewidth": 2.0,
    "lines.markersize": 6.0,
    "grid.alpha": 0.4,
    "grid.linestyle": "--",
})

ALGO_CONFIG = {
    "Hard_AP": {
        "label": "Hard AP (Baseline, Disjoint)",
        "color": "#9467bd",  # Purple
        "marker": "v",
        "linestyle": ":",
    },
    "Alg1_FAP_Softmax": {
        "label": "Alg 1: Softmax-Fuzzy AP",
        "color": "#1f77b4",  # Blue
        "marker": "s",
        "linestyle": "-",
    },
    "Alg2_OAP_Margin": {
        "label": "Alg 2: Net-Affinity Margin",
        "color": "#ff7f0e",  # Orange
        "marker": "^",
        "linestyle": "--",
    },
    "Alg3_Exemplar_KNN": {
        "label": "Alg 3: Exemplar-KNN Proximity",
        "color": "#2ca02c",  # Green
        "marker": "D",
        "linestyle": "-",
    },
    "JT_Screen_Random": {
        "label": "JT Screen Random (Reference)",
        "color": "#7f7f7f",  # Gray
        "marker": "o",
        "linestyle": "-.",
    },
}


def load_data(path: str = "results/overlapping_ap_benchmark/summary_results.csv") -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)


def plot_f1_vs_n(df: pd.DataFrame, out_dir: str):
    """Plot F1 score vs dimension n at m=50 for beta in {0.5, 1.0, 1.5}."""
    betas = [0.5, 1.0, 1.5]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)

    n_vals = [21, 41, 61, 81, 101]

    for idx, beta in enumerate(betas):
        ax = axes[idx]
        sub = df[(df["beta"] == beta) & (df["m"] == 50)].sort_values("n")

        for key, cfg in ALGO_CONFIG.items():
            f1_mean = sub[f"{key}_f1_mean"].values
            f1_std = sub[f"{key}_f1_std"].values

            ax.plot(
                n_vals, f1_mean,
                label=cfg["label"],
                color=cfg["color"],
                marker=cfg["marker"],
                linestyle=cfg["linestyle"],
            )
            ax.fill_between(
                n_vals,
                np.maximum(0, f1_mean - f1_std),
                np.minimum(1, f1_mean + f1_std),
                color=cfg["color"],
                alpha=0.12,
            )

        ax.set_title(f"$\\beta = {beta}$ ($m=50, N=100n$)")
        ax.set_xlabel("Problem Dimension $n$")
        ax.set_xticks(n_vals)
        ax.set_ylim(0.35, 0.82)
        if idx == 0:
            ax.set_ylabel("$F_1$ Score")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=5,
        frameon=True,
    )
    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig_overlapping_ap_f1_vs_n.pdf")
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_computational_time(df: pd.DataFrame, out_dir: str):
    """Plot execution time (ms) vs dimension n at m=50 (beta=1.0)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0))

    sub = df[(df["beta"] == 1.0) & (df["m"] == 50)].sort_values("n")
    n_vals = sub["n"].values

    time_mapping = {
        "Hard_AP": "time_Hard_AP_mean",
        "Alg1_FAP_Softmax": "time_Alg1_FAP_Softmax_mean",
        "Alg2_OAP_Margin": "time_Alg2_OAP_Margin_mean",
        "Alg3_Exemplar_KNN": "time_Alg3_Exemplar_KNN_mean",
        "JT_Screen_Random": "time_JT_Screen_Random_mean",
    }

    # Left panel: Linear scale
    for key, cfg in ALGO_CONFIG.items():
        t_ms = sub[time_mapping[key]].values * 1000.0
        ax1.plot(
            n_vals, t_ms,
            label=cfg["label"],
            color=cfg["color"],
            marker=cfg["marker"],
            linestyle=cfg["linestyle"],
        )

    ax1.set_xlabel("Problem Dimension $n$")
    ax1.set_ylabel("Execution Time (ms)")
    ax1.set_title("Algorithm Execution Time vs Dimension $n$ ($m=50$)")
    ax1.set_xticks(n_vals)
    ax1.legend(loc="upper left", frameon=True)

    # Right panel: Log scale with MI matrix comparison
    for key, cfg in ALGO_CONFIG.items():
        t_ms = sub[time_mapping[key]].values * 1000.0
        ax2.plot(
            n_vals, t_ms,
            label=cfg["label"],
            color=cfg["color"],
            marker=cfg["marker"],
            linestyle=cfg["linestyle"],
        )

    t_mi = sub["time_mi_mean"].values * 1000.0
    ax2.plot(
        n_vals, t_mi,
        label="MI Matrix Computation",
        color="#d62728",
        marker="x",
        linestyle="-",
    )

    ax2.set_xlabel("Problem Dimension $n$")
    ax2.set_ylabel("Execution Time (ms, Log Scale)")
    ax2.set_title("Scalability Comparison (Log Scale with MI)")
    ax2.set_yscale("log")
    ax2.set_xticks(n_vals)
    ax2.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig_overlapping_ap_computational_time.pdf")
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_precision_recall(df: pd.DataFrame, out_dir: str):
    """Plot Precision vs Recall across algorithms for n=41 and n=101 (beta=1.0, m=50)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0))
    dims = [(41, ax1, "$n = 41$ (10 blocks)"), (101, ax2, "$n = 101$ (25 blocks)")]

    for n_val, ax, title in dims:
        sub = df[(df["beta"] == 1.0) & (df["n"] == n_val)].sort_values("m")

        for key, cfg in ALGO_CONFIG.items():
            recs = sub[f"{key}_rec_mean"].values
            precs = sub[f"{key}_prec_mean"].values

            ax.plot(
                recs, precs,
                label=cfg["label"],
                color=cfg["color"],
                marker=cfg["marker"],
                linestyle=cfg["linestyle"],
            )

        ax.set_title(title)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_xlim(0.3, 0.95)
        ax.set_ylim(0.4, 0.85)
        ax.legend(loc="lower left", frameon=True)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig_overlapping_ap_precision_recall.pdf")
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_f1_vs_m(df: pd.DataFrame, out_dir: str):
    """Plot F1 score vs sample multiplier m for n=41 and n=101 at beta=1.0."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), sharey=True)
    dims = [(41, ax1, "$n = 41$ (10 blocks)"), (101, ax2, "$n = 101$ (25 blocks)")]

    for n_val, ax, title in dims:
        sub = df[(df["beta"] == 1.0) & (df["n"] == n_val)].sort_values("m")
        m_vals = sub["m"].values

        for key, cfg in ALGO_CONFIG.items():
            f1_mean = sub[f"{key}_f1_mean"].values
            f1_std = sub[f"{key}_f1_std"].values

            ax.plot(
                m_vals, f1_mean,
                label=cfg["label"],
                color=cfg["color"],
                marker=cfg["marker"],
                linestyle=cfg["linestyle"],
            )
            ax.fill_between(
                m_vals,
                np.maximum(0, f1_mean - f1_std),
                np.minimum(1, f1_mean + f1_std),
                color=cfg["color"],
                alpha=0.12,
            )

        ax.set_title(title)
        ax.set_xlabel("Sample Multiplier $m$")
        ax.set_xticks(m_vals)
        ax.set_ylim(0.15, 0.78)
        if n_val == 41:
            ax.set_ylabel("$F_1$ Score")
        ax.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig_overlapping_ap_f1_vs_m.pdf")
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    out_dir = "docs/figures"
    os.makedirs(out_dir, exist_ok=True)
    df = load_data()

    print("Generating publication figures for Overlapping AP Benchmark...")
    plot_f1_vs_n(df, out_dir)
    plot_computational_time(df, out_dir)
    plot_precision_recall(df, out_dir)
    plot_f1_vs_m(df, out_dir)
    print("All figures successfully generated!")
