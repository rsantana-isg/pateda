#!/usr/bin/env python3
"""
Generate publication-quality figures for the Overlapping Trap5 JT Scaffold Screening Study.

Produces:
1. fig_f1_vs_m_overlapping_n_all.pdf: F1 vs m across n in {21, 41, 61, 81, 101} for beta=1.0.
2. fig_computational_time_scaling.pdf: Execution time (ms) scaling across n and m for all 5 algorithms.
3. fig_precision_recall_overlapping.pdf: Precision vs Recall trajectories across m for n=41 and n=101.
4. fig_beta_temperature_overlapping.pdf: F1 and SNR vs m across beta in {0.5, 1.0, 1.5} for n=101.
5. fig_and_vs_or_overlapping.pdf: AND-rule vs OR-rule symmetrization contrast.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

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
    "lines.markersize": 5.5,
    "grid.alpha": 0.4,
    "grid.linestyle": "--",
})

METHOD_CONFIG = {
    "JT_Standard_k8": {
        "label": "JT Scaffold (k=8, Baseline)",
        "color": "#7f7f7f",  # Gray
        "marker": "o",
        "linestyle": ":",
    },
    "JT_Screen_Random": {
        "label": "JT Screen Random (r=4 Null)",
        "color": "#1f77b4",  # Blue
        "marker": "s",
        "linestyle": "-",
    },
    "JT_Screen_GTest": {
        "label": "JT Screen G-Test (Bonferroni)",
        "color": "#ff7f0e",  # Orange
        "marker": "^",
        "linestyle": "--",
    },
    "JT_Screen_MinLink": {
        "label": "JT Screen MinLink (Clique Cohesion)",
        "color": "#2ca02c",  # Green
        "marker": "D",
        "linestyle": "-",
    },
    "Affinity_Prop": {
        "label": "Affinity Propagation (Reference)",
        "color": "#9467bd",  # Purple
        "marker": "v",
        "linestyle": "-.",
    },
}


def load_data(summary_path: str = "results/overlapping_trap5_jt_screening_study/summary_results.csv") -> pd.DataFrame:
    if not os.path.exists(summary_path):
        raise FileNotFoundError(f"Summary file not found at: {summary_path}")
    return pd.read_csv(summary_path)


def plot_f1_vs_m_all_n(df: pd.DataFrame, out_dir: str):
    """Plot F1 score vs m for each dimension n at beta=1.0 in a 1x5 multi-panel figure."""
    beta = 1.0
    sub = df[df["beta"] == beta]
    n_values = [21, 41, 61, 81, 101]

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.2), sharey=True)

    for idx, n in enumerate(n_values):
        ax = axes[idx]
        data_n = sub[sub["n"] == n].sort_values("m")
        m_vals = data_n["m"].values

        for method, cfg in METHOD_CONFIG.items():
            col_mean = f"{method}_f1_mean"
            col_std = f"{method}_f1_std"
            if col_mean not in data_n.columns:
                continue
            means = data_n[col_mean].values
            stds = data_n[col_std].values

            ax.plot(
                m_vals, means,
                label=cfg["label"],
                color=cfg["color"],
                marker=cfg["marker"],
                linestyle=cfg["linestyle"],
            )
            ax.fill_between(
                m_vals,
                np.maximum(0, means - stds),
                np.minimum(1, means + stds),
                color=cfg["color"],
                alpha=0.15,
            )

        n_blocks = (n - 1) // 4
        ax.set_title(f"$n = {n}$ ({n_blocks} blocks)")
        ax.set_xlabel("Sample Multiplier $m$")
        ax.set_xlim(1, 50)
        ax.set_ylim(-0.02, 0.88)
        if idx == 0:
            ax.set_ylabel("$F_1$ Score")

    # Unified legend on top
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.06),
        ncol=5,
        frameon=True,
    )
    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig_f1_vs_m_overlapping_n_all.pdf")
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_computational_time_scaling(df: pd.DataFrame, out_dir: str):
    """Plot computational execution time (ms) vs dimension n and sample size m."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))

    # Panel 1: Time vs dimension n (averaged across m and seeds at beta=1.0)
    sub = df[df["beta"] == 1.0]
    n_vals = [21, 41, 61, 81, 101]

    time_mapping = {
        "JT_Standard_k8": "time_JT_Standard_k8_mean",
        "JT_Screen_Random": "time_JT_Screen_Random_mean",
        "JT_Screen_GTest": "time_JT_Screen_GTest_mean",
        "JT_Screen_MinLink": "time_JT_Screen_MinLink_mean",
        "Affinity_Prop": "time_Affinity_Prop_mean",
    }

    # Time vs n at m=50
    sub_m50 = sub[sub["m"] == 50].sort_values("n")

    for method, cfg in METHOD_CONFIG.items():
        col = time_mapping[method]
        t_ms = sub_m50[col].values * 1000.0  # convert to ms
        ax1.plot(
            n_vals, t_ms,
            label=cfg["label"],
            color=cfg["color"],
            marker=cfg["marker"],
            linestyle=cfg["linestyle"],
        )

    ax1.set_xlabel("Problem Dimension $n$ (Variables)")
    ax1.set_ylabel("Execution Time per Trial (ms)")
    ax1.set_title("Algorithm Execution Time vs Dimension $n$ ($m=50$)")
    ax1.set_yscale("log")
    ax1.set_xticks(n_vals)
    ax1.legend(loc="upper left", frameon=True)

    # Panel 2: Time vs m for n=101
    sub_n101 = sub[sub["n"] == 101].sort_values("m")
    m_vals = sub_n101["m"].values

    for method, cfg in METHOD_CONFIG.items():
        col = time_mapping[method]
        t_ms = sub_n101[col].values * 1000.0
        ax2.plot(
            m_vals, t_ms,
            label=cfg["label"],
            color=cfg["color"],
            marker=cfg["marker"],
            linestyle=cfg["linestyle"],
        )

    # Also plot MI computation time for context
    t_mi = sub_n101["time_mi_mean"].values * 1000.0
    ax2.plot(
        m_vals, t_mi,
        label="MI Matrix Computation",
        color="#d62728",
        marker="x",
        linestyle="-",
    )

    ax2.set_xlabel("Sample Multiplier $m$ ($N = 202 \\times m$)")
    ax2.set_ylabel("Execution Time per Trial (ms)")
    ax2.set_title("Execution Time vs Sample Size $m$ ($n=101$)")
    ax2.set_yscale("log")
    ax2.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig_computational_time_scaling.pdf")
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_precision_recall(df: pd.DataFrame, out_dir: str):
    """Plot Precision vs Recall trajectories across m for n=41 and n=101 at beta=1.0."""
    beta = 1.0
    sub = df[df["beta"] == beta]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    dims = [(41, ax1, "$n = 41$ (10 blocks)"), (101, ax2, "$n = 101$ (25 blocks)")]

    for n_val, ax, title in dims:
        data_n = sub[sub["n"] == n_val].sort_values("m")

        for method, cfg in METHOD_CONFIG.items():
            rec_col = f"{method}_rec_mean"
            prec_col = f"{method}_prec_mean"
            if rec_col not in data_n.columns:
                continue

            recs = data_n[rec_col].values
            precs = data_n[prec_col].values

            ax.plot(
                recs, precs,
                label=cfg["label"],
                color=cfg["color"],
                marker=cfg["marker"],
                linestyle=cfg["linestyle"],
            )

            # Annotate start (m=1) and end (m=50)
            ax.annotate(
                f"$m={data_n['m'].iloc[0]}$",
                (recs[0], precs[0]),
                textcoords="offset points",
                xytext=(-10, -12),
                fontsize=8,
                color=cfg["color"],
            )
            ax.annotate(
                f"$m={data_n['m'].iloc[-1]}$",
                (recs[-1], precs[-1]),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=8,
                fontweight="bold",
                color=cfg["color"],
            )

        ax.set_title(title)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 0.95)
        ax.legend(loc="upper left" if n_val == 41 else "center left", frameon=True)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig_precision_recall_overlapping.pdf")
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_beta_temperature_effect(df: pd.DataFrame, out_dir: str):
    """Plot F1 and SNR vs m across beta in {0.5, 1.0, 1.5} for n=101."""
    sub = df[df["n"] == 101]
    betas = [0.5, 1.0, 1.5]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)

    for idx, beta in enumerate(betas):
        ax = axes[idx]
        data_b = sub[sub["beta"] == beta].sort_values("m")
        m_vals = data_b["m"].values

        for method, cfg in METHOD_CONFIG.items():
            col_mean = f"{method}_f1_mean"
            col_std = f"{method}_f1_std"
            means = data_b[col_mean].values
            stds = data_b[col_std].values

            ax.plot(
                m_vals, means,
                label=cfg["label"],
                color=cfg["color"],
                marker=cfg["marker"],
                linestyle=cfg["linestyle"],
            )
            ax.fill_between(
                m_vals,
                np.maximum(0, means - stds),
                np.minimum(1, means + stds),
                color=cfg["color"],
                alpha=0.12,
            )

        snr_at_50 = data_b[data_b["m"] == 50]["snr_mean"].values[0]
        ax.set_title(f"$\\beta = {beta}$ (SNR$_{{m=50}} = {snr_at_50:.1f}$)")
        ax.set_xlabel("Sample Multiplier $m$")
        ax.set_xlim(1, 50)
        ax.set_ylim(-0.02, 0.85)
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
    out_path = os.path.join(out_dir, "fig_beta_temperature_overlapping.pdf")
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_and_vs_or_symmetrization(df: pd.DataFrame, out_dir: str):
    """Plot AND-rule vs OR-rule symmetrization for screening methods at beta=1.0, m=50."""
    sub = df[(df["beta"] == 1.0) & (df["m"] == 50)].sort_values("n")
    n_vals = sub["n"].values

    fig, ax = plt.subplots(figsize=(9, 5))

    screen_methods = [
        ("JT_Screen_Random", "Screen Random (r=4)", "#1f77b4"),
        ("JT_Screen_GTest", "Screen G-Test", "#ff7f0e"),
        ("JT_Screen_MinLink", "Screen MinLink", "#2ca02c"),
    ]

    for m_key, m_name, color in screen_methods:
        and_f1 = sub[f"{m_key}_f1_mean"].values
        or_f1 = sub[f"{m_key}_OR_f1_mean"].values

        ax.plot(
            n_vals, and_f1,
            label=f"{m_name} (AND-rule)",
            color=color,
            marker="o",
            linestyle="-",
            linewidth=2.2,
        )
        ax.plot(
            n_vals, or_f1,
            label=f"{m_name} (OR-rule)",
            color=color,
            marker="x",
            linestyle="--",
            alpha=0.75,
        )

    # Reference baseline
    base_f1 = sub["JT_Standard_k8_f1_mean"].values
    ax.plot(
        n_vals, base_f1,
        label="JT Baseline k=8",
        color="#7f7f7f",
        marker="s",
        linestyle=":",
    )

    ax.set_title("Mutual Reciprocity (AND-rule) vs Union (OR-rule) on Overlapping Trap5 ($m=50$)")
    ax.set_xlabel("Problem Dimension $n$")
    ax.set_ylabel("$F_1$ Score")
    ax.set_xticks(n_vals)
    ax.set_ylim(0.25, 0.82)
    ax.legend(loc="upper right", frameon=True, ncol=2)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig_and_vs_or_overlapping.pdf")
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    out_dir = "docs/figures"
    os.makedirs(out_dir, exist_ok=True)
    df = load_data()

    print("Generating publication figures for Overlapping Trap5 Study...")
    plot_f1_vs_m_all_n(df, out_dir)
    plot_computational_time_scaling(df, out_dir)
    plot_precision_recall(df, out_dir)
    plot_beta_temperature_effect(df, out_dir)
    plot_and_vs_or_symmetrization(df, out_dir)
    print("All figures successfully generated!")
