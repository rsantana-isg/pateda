#!/usr/bin/env python3
"""
Generate publication-quality figures for the Trap5 JT Scaffold Screening Study.

Produces:
1. fig_f1_vs_m_screening_n_all.pdf: F1 vs m across n in {20, 40, 60, 80, 100} for beta=1.0.
2. fig_beta_temperature_effect.pdf: F1 vs m across beta in {0.5, 1.0, 1.5} for n=100.
3. fig_precision_recall_screening.pdf: Precision vs Recall trajectories across m for n=40 and n=100.
4. fig_and_vs_or_symmetrization.pdf: AND-rule vs OR-rule symmetrization contrast.
5. fig_snr_and_mi_scaling.pdf: Signal-to-noise ratio and MI dynamics across beta and m.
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

# Color palette & markers
METHOD_CONFIG = {
    "JT_Standard_k8": {
        "label": "JT Scaffold (k=8, Standard)",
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


def load_data(summary_path: str = "results/trap5_jt_screening_study/summary_results.csv") -> pd.DataFrame:
    if not os.path.exists(summary_path):
        raise FileNotFoundError(f"Summary file not found at: {summary_path}")
    return pd.read_csv(summary_path)


def plot_f1_vs_m_all_n(df: pd.DataFrame, out_dir: str):
    """Plot F1 score vs m for each dimension n at beta=1.0 in a 1x5 multi-panel figure."""
    beta = 1.0
    sub = df[df["beta"] == beta]
    n_values = [20, 40, 60, 80, 100]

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
                alpha=0.9,
            )
            ax.fill_between(m_vals, means - stds, means + stds, color=cfg["color"], alpha=0.12)

        ax.set_title(f"Dimension n = {n}")
        ax.set_xlabel("Repeat Count m (Dataset Size = 2·n·m)")
        ax.set_xlim(1, 50)
        ax.set_ylim(-0.02, 1.02)
        ax.xaxis.set_major_locator(ticker.FixedLocator([1, 10, 20, 30, 40, 50]))
        if idx == 0:
            ax.set_ylabel("F1 Score")

    axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=5, frameon=True)
    plt.tight_layout()
    out_file = os.path.join(out_dir, "fig_f1_vs_m_screening_n_all.pdf")
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")


def plot_beta_temperature_effect(df: pd.DataFrame, out_dir: str):
    """Plot F1 score vs m comparing beta in {0.5, 1.0, 1.5} for n=100."""
    n = 100
    betas = [0.5, 1.0, 1.5]
    beta_titles = {
        0.5: r"$\beta = 0.5$ (Low Selection Pressure, Soft Boltzmann)",
        1.0: r"$\beta = 1.0$ (Moderate Selection Pressure)",
        1.5: r"$\beta = 1.5$ (High Selection Pressure, Sharp Boltzmann)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.6), sharey=True)

    for idx, b in enumerate(betas):
        ax = axes[idx]
        data_b = df[(df["n"] == n) & (df["beta"] == b)].sort_values("m")
        m_vals = data_b["m"].values

        for method, cfg in METHOD_CONFIG.items():
            col_mean = f"{method}_f1_mean"
            col_std = f"{method}_f1_std"
            if col_mean not in data_b.columns:
                continue
            means = data_b[col_mean].values
            stds = data_b[col_std].values

            ax.plot(
                m_vals, means,
                label=cfg["label"],
                color=cfg["color"],
                marker=cfg["marker"],
                linestyle=cfg["linestyle"],
                alpha=0.9,
            )
            ax.fill_between(m_vals, means - stds, means + stds, color=cfg["color"], alpha=0.12)

        ax.set_title(beta_titles[b])
        ax.set_xlabel("Repeat Count m")
        ax.set_xlim(1, 50)
        ax.set_ylim(-0.02, 1.02)
        ax.xaxis.set_major_locator(ticker.FixedLocator([1, 10, 20, 30, 40, 50]))
        if idx == 0:
            ax.set_ylabel(f"F1 Score (n = {n})")

    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=5, frameon=True)
    plt.tight_layout()
    out_file = os.path.join(out_dir, "fig_beta_temperature_effect.pdf")
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")


def plot_precision_recall_trajectories(df: pd.DataFrame, out_dir: str):
    """Plot Precision vs Recall trajectories across m in {1..50} for n=40 and n=100 (beta=1.0)."""
    beta = 1.0
    dims = [40, 100]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    for idx, n in enumerate(dims):
        ax = axes[idx]
        sub = df[(df["n"] == n) & (df["beta"] == beta)].sort_values("m")

        for method, cfg in METHOD_CONFIG.items():
            rec_col = f"{method}_rec_mean"
            prec_col = f"{method}_prec_mean"
            if rec_col not in sub.columns or prec_col not in sub.columns:
                continue

            recs = sub[rec_col].values
            precs = sub[prec_col].values

            ax.plot(
                recs, precs,
                label=cfg["label"],
                color=cfg["color"],
                marker=cfg["marker"],
                linestyle=cfg["linestyle"],
                alpha=0.85,
            )
            # Annotate start (m=1) and end (m=50)
            ax.scatter(recs[0], precs[0], s=35, facecolor="none", edgecolor=cfg["color"], lw=1.5)
            ax.scatter(recs[-1], precs[-1], s=70, color=cfg["color"], zorder=5)

        ax.set_title(f"Precision vs Recall Trajectory (n = {n}, m = 1 → 50)")
        ax.set_xlabel("Recall (Intra-Block Edge Recovery)")
        ax.set_ylabel("Precision (Intra-Block Specificity)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)

        # Draw ISO-F1 contour lines
        f_scores = [0.2, 0.4, 0.6, 0.8]
        for f in f_scores:
            x_vals = np.linspace(f / (2 - f) + 0.001, 1.0, 100)
            y_vals = f * x_vals / (2 * x_vals - f)
            valid = (y_vals > 0) & (y_vals <= 1.0)
            ax.plot(x_vals[valid], y_vals[valid], color="gray", linestyle=":", alpha=0.35, lw=0.8)
            # Label
            if np.any(valid):
                mid_idx = len(x_vals[valid]) // 2
                ax.text(x_vals[valid][mid_idx], y_vals[valid][mid_idx], f"F1={f}", color="gray", fontsize=8, alpha=0.5)

    axes[0].legend(loc="lower left", frameon=True)
    plt.tight_layout()
    out_file = os.path.join(out_dir, "fig_precision_recall_screening.pdf")
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")


def plot_and_vs_or_symmetrization(df: pd.DataFrame, out_dir: str):
    """Plot AND vs OR rule comparison across methods at n=100 (beta=1.0)."""
    sub = df[(df["n"] == 100) & (df["beta"] == 1.0)].sort_values("m")
    m_vals = sub["m"].values

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), sharey=True)

    pairs = [
        ("JT_Screen_Random", "JT_Screen_Random_OR", "Random Null Screening", "#1f77b4"),
        ("JT_Screen_GTest", "JT_Screen_GTest_OR", "G-Test Screening", "#ff7f0e"),
        ("JT_Screen_MinLink", "JT_Screen_MinLink_OR", "MinLink Clique Screening", "#2ca02c"),
    ]

    for idx, (and_key, or_key, title, color) in enumerate(pairs):
        ax = axes[idx]
        and_means = sub[f"{and_key}_f1_mean"].values
        and_stds = sub[f"{and_key}_f1_std"].values
        or_means = sub[f"{or_key}_f1_mean"].values
        or_stds = sub[f"{or_key}_f1_std"].values

        ax.plot(m_vals, and_means, label="AND-Rule (Mutual Reciprocity)", color=color, marker="s", linestyle="-")
        ax.fill_between(m_vals, and_means - and_stds, and_means + and_stds, color=color, alpha=0.15)

        ax.plot(m_vals, or_means, label="OR-Rule (Union)", color=color, marker="o", linestyle="--", alpha=0.7)
        ax.fill_between(m_vals, or_means - or_stds, or_means + or_stds, color=color, alpha=0.08)

        # Baseline reference
        base_means = sub["JT_Standard_k8_f1_mean"].values
        ax.plot(m_vals, base_means, label="Baseline (k=8, No Filter)", color="#7f7f7f", linestyle=":", alpha=0.6)

        ax.set_title(title)
        ax.set_xlabel("Repeat Count m")
        ax.set_xlim(1, 50)
        ax.set_ylim(-0.02, 1.02)
        ax.xaxis.set_major_locator(ticker.FixedLocator([1, 10, 20, 30, 40, 50]))
        if idx == 0:
            ax.set_ylabel("F1 Score (n = 100)")
        ax.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    out_file = os.path.join(out_dir, "fig_and_vs_or_symmetrization.pdf")
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")


def plot_snr_and_mi_scaling(df: pd.DataFrame, out_dir: str):
    """Plot Signal-to-Noise Ratio (SNR) and intra/inter MI across m and beta for n=100."""
    sub = df[df["n"] == 100]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8))
    beta_colors = {0.5: "#3b528b", 1.0: "#21918c", 1.5: "#5ec962"}

    for b in [0.5, 1.0, 1.5]:
        data_b = sub[sub["beta"] == b].sort_values("m")
        m_vals = data_b["m"].values

        snr = data_b["snr_mean"].values
        ax1.plot(m_vals, snr, label=rf"$\beta = {b}$", color=beta_colors[b], marker="o")

        intra = data_b["intra_mi_mean_mean"].values
        inter = data_b["inter_mi_mean_mean"].values
        ax2.plot(m_vals, intra, label=rf"Intra-Block ($\beta={b}$)", color=beta_colors[b], marker="s", linestyle="-")
        ax2.plot(m_vals, inter, label=rf"Inter-Block ($\beta={b}$)", color=beta_colors[b], marker="^", linestyle=":", alpha=0.7)

    ax1.set_title("Mutual Information Signal-to-Noise Ratio (SNR)")
    ax1.set_xlabel("Repeat Count m")
    ax1.set_ylabel(r"SNR = Intra-MI / Inter-MI")
    ax1.set_xlim(1, 50)
    ax1.legend(loc="upper left", frameon=True)

    ax2.set_title("Intra-Block (Signal) vs Inter-Block (Noise) MI")
    ax2.set_xlabel("Repeat Count m")
    ax2.set_ylabel("Average Pairwise MI (bits)")
    ax2.set_xlim(1, 50)
    ax2.legend(loc="upper right", frameon=True, fontsize=9)

    plt.tight_layout()
    out_file = os.path.join(out_dir, "fig_snr_and_mi_scaling.pdf")
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")


if __name__ == "__main__":
    out_dir = "docs/figures"
    os.makedirs(out_dir, exist_ok=True)
    df = load_data()
    print("Generating figures for Trap5 JT Screening Study...")
    plot_f1_vs_m_all_n(df, out_dir)
    plot_beta_temperature_effect(df, out_dir)
    plot_precision_recall_trajectories(df, out_dir)
    plot_and_vs_or_symmetrization(df, out_dir)
    plot_snr_and_mi_scaling(df, out_dir)
    print("All figures generated successfully.")
