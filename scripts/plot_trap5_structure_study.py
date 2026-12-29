#!/usr/bin/env python3
"""
Generate publication-quality figures for Trap5 Structure Learning Study.

Outputs vector PDF figures to docs/figures/:
1. fig1_f1_vs_m.pdf: F1-score vs m across dimensions n for all 5 methods (Proportional vs Boltzmann).
2. fig2_recall_precision_tradeoff.pdf: Recall and Precision vs m for n=40 and n=100.
3. fig3_block_probabilities.pdf: Empirical block probabilities P(00000) and P(11111) vs m.
4. fig4_block_heatmap_n100.pdf: Heatmap of the 2 x 20 block probability matrix at m in {5, 20, 50}.
5. fig5_snr_and_noise_floor.pdf: Intra-block MI, Inter-block noise, and SNR vs m.
6. fig6_sample_complexity_scaling.pdf: Sample complexity scaling (minimum evaluations to achieve target F1).
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Style configuration
plt.rcParams.update({
    "font.size": 10,
    "font.family": "serif",
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "lines.linewidth": 1.8,
    "lines.markersize": 5,
    "grid.alpha": 0.3,
    "grid.linestyle": ":",
})

METHOD_COLORS = {
    "JT_Scaffold_k8": "#1f77b4",   # Blue
    "KTree_GTest":    "#ff7f0e",   # Orange
    "Fast_BN_K2":     "#2ca02c",   # Green
    "Affinity_Prop":  "#d62728",   # Red
    "GTest_Direct":   "#9467bd",   # Purple
}

METHOD_LABELS = {
    "JT_Scaffold_k8": r"JT-Scaffold ($k=8$)",
    "KTree_GTest":    r"$k$-Tree G-Test ($k=5$)",
    "Fast_BN_K2":     r"Fast BN (K2)",
    "Affinity_Prop":  r"Affinity Propagation",
    "GTest_Direct":   r"Direct G-Test",
}

METHOD_MARKERS = {
    "JT_Scaffold_k8": "o",
    "KTree_GTest":    "s",
    "Fast_BN_K2":     "^",
    "Affinity_Prop":  "D",
    "GTest_Direct":   "v",
}


def plot_fig1_f1_vs_m(df: pd.DataFrame, out_path: str):
    """Plot F1 score vs m for all methods across n=20, 40, 60, 80, 100."""
    dimensions = sorted(df["n"].unique())
    weightings = ["proportional", "boltzmann"]
    methods = list(METHOD_COLORS.keys())

    fig, axes = plt.subplots(
        len(weightings), len(dimensions),
        figsize=(16, 6.5),
        sharex=True, sharey=True,
        constrained_layout=True
    )

    for r_idx, w in enumerate(weightings):
        for c_idx, n in enumerate(dimensions):
            ax = axes[r_idx, c_idx]
            sub = df[(df["weighting"] == w) & (df["n"] == n)]
            
            for m_key in methods:
                col = f"{m_key}_f1"
                grp = sub.groupby("m")[col].agg(["mean", "std"]).reset_index()
                ax.plot(
                    grp["m"], grp["mean"],
                    label=METHOD_LABELS[m_key],
                    color=METHOD_COLORS[m_key],
                    marker=METHOD_MARKERS[m_key],
                )
                ax.fill_between(
                    grp["m"],
                    np.clip(grp["mean"] - grp["std"], 0, 1),
                    np.clip(grp["mean"] + grp["std"], 0, 1),
                    color=METHOD_COLORS[m_key],
                    alpha=0.15,
                )
            
            ax.set_ylim(-0.02, 1.02)
            ax.grid(True)
            if r_idx == 0:
                ax.set_title(f"$n = {n}$", fontweight="bold")
            if r_idx == len(weightings) - 1:
                ax.set_xlabel(r"Repeats $m$")
            if c_idx == 0:
                label_w = "Proportional" if w == "proportional" else r"Boltzmann ($\beta=1.0$)"
                ax.set_ylabel(f"{label_w}\n$F_1$-Score", fontweight="bold")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=5,
        frameon=True,
        edgecolor="#cccccc"
    )
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_fig2_recall_precision_tradeoff(df: pd.DataFrame, out_path: str):
    """Plot Recall and Precision vs m for n=40 and n=100."""
    target_ns = [40, 100]
    weightings = ["proportional", "boltzmann"]
    methods = list(METHOD_COLORS.keys())

    fig, axes = plt.subplots(
        2, 2, figsize=(11, 8), sharex=True, sharey=True, constrained_layout=True
    )

    # axes[0, 0]: Recall for n=40; axes[0, 1]: Recall for n=100
    # axes[1, 0]: Precision for n=40; axes[1, 1]: Precision for n=100
    for col_idx, n in enumerate(target_ns):
        ax_rec = axes[0, col_idx]
        ax_prec = axes[1, col_idx]

        for m_key in methods:
            # Show Boltzmann solid, Proportional dashed
            for w, ls in [("boltzmann", "-"), ("proportional", "--")]:
                sub = df[(df["weighting"] == w) & (df["n"] == n)]
                grp_rec = sub.groupby("m")[f"{m_key}_rec"].mean().reset_index()
                grp_prec = sub.groupby("m")[f"{m_key}_prec"].mean().reset_index()

                lbl = METHOD_LABELS[m_key] if w == "boltzmann" else None
                ax_rec.plot(
                    grp_rec["m"], grp_rec[f"{m_key}_rec"],
                    label=lbl, color=METHOD_COLORS[m_key],
                    linestyle=ls, marker=METHOD_MARKERS[m_key] if w == "boltzmann" else None,
                )
                ax_prec.plot(
                    grp_prec["m"], grp_prec[f"{m_key}_prec"],
                    color=METHOD_COLORS[m_key],
                    linestyle=ls, marker=METHOD_MARKERS[m_key] if w == "boltzmann" else None,
                )

        ax_rec.set_title(f"Recall ($n={n}$)", fontweight="bold")
        ax_rec.grid(True)
        ax_prec.set_title(f"Precision ($n={n}$)", fontweight="bold")
        ax_prec.grid(True)
        ax_prec.set_xlabel(r"Repeats $m$")

    axes[0, 0].set_ylabel("Recall", fontweight="bold")
    axes[1, 0].set_ylabel("Precision", fontweight="bold")
    axes[0, 0].set_ylim(-0.02, 1.02)

    # Custom legend for line styles
    from matplotlib.lines import Line2D
    custom_lines = [
        Line2D([0], [0], color="black", linestyle="-", label=r"Boltzmann ($\beta=1.0$)"),
        Line2D([0], [0], color="black", linestyle="--", label="Proportional"),
    ]
    h_methods, l_methods = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        h_methods + custom_lines, l_methods + [r"Boltzmann ($\beta=1.0$)", "Proportional"],
        loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=4, frameon=True
    )
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_fig3_block_probabilities(df: pd.DataFrame, out_path: str):
    """Plot empirical block probabilities P(00000) and P(11111) vs m."""
    dimensions = [20, 60, 100]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, constrained_layout=True)

    for idx, n in enumerate(dimensions):
        ax = axes[idx]
        for w, col, lbl in [
            ("boltzmann", "#d62728", r"Boltzmann ($\beta=1.0$)"),
            ("proportional", "#1f77b4", "Proportional"),
        ]:
            sub = df[(df["weighting"] == w) & (df["n"] == n)]
            grp0 = sub.groupby("m")["p00000_mean"].agg(["mean", "std"]).reset_index()
            grp1 = sub.groupby("m")["p11111_mean"].agg(["mean", "std"]).reset_index()

            # P(00000) solid
            ax.plot(
                grp0["m"], grp0["mean"],
                color=col, linestyle="-", marker="o",
                label=f"{lbl}: $P(00000)$"
            )
            ax.fill_between(
                grp0["m"],
                grp0["mean"] - grp0["std"], grp0["mean"] + grp0["std"],
                color=col, alpha=0.15
            )

            # P(11111) dashed
            ax.plot(
                grp1["m"], grp1["mean"],
                color=col, linestyle="--", marker="s",
                label=f"{lbl}: $P(11111)$"
            )

        # Baseline random expectation: 1/32 = 0.03125
        ax.axhline(0.03125, color="gray", linestyle=":", label="Uniform Baseline ($1/32$)")
        ax.set_title(f"$n = {n}$ ({n//5} blocks)", fontweight="bold")
        ax.set_xlabel(r"Repeats $m$")
        ax.grid(True)
        if idx == 0:
            ax.set_ylabel("Empirical Probability", fontweight="bold")

    axes[0].set_ylim(-0.01, 0.55)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 1.15),
        ncol=3, frameon=True
    )
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_fig4_block_heatmap(json_path: str, out_path: str):
    """Plot detailed block probabilities heatmap for n=100 (20 blocks) at m in {5, 20, 50}."""
    if not os.path.exists(json_path):
        print(f"Warning: {json_path} not found. Skipping heatmap.")
        return

    with open(json_path, "r") as f:
        data = json.load(f)

    fig, axes = plt.subplots(2, 3, figsize=(13, 5), sharex=True, sharey=True, constrained_layout=True)
    m_values = [5, 20, 50]
    weightings = ["proportional", "boltzmann"]

    im = None
    for r_idx, w in enumerate(weightings):
        for c_idx, m_val in enumerate(m_values):
            ax = axes[r_idx, c_idx]
            key = f"n100_m{m_val}_{w}"
            if key in data:
                mat = np.array(data[key])  # shape (2, 20)
            else:
                mat = np.zeros((2, 20))

            im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=0.6)
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    val = mat[i, j]
                    col_txt = "white" if val > 0.35 else "black"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=col_txt, fontsize=6.5)

            ax.set_yticks([0, 1])
            ax.set_yticklabels([r"$00000$", r"$11111$"])
            if r_idx == 0:
                ax.set_title(f"$m = {m_val}$ ($N = {2*100*m_val}$)", fontweight="bold")
            if r_idx == 1:
                ax.set_xlabel(r"Block Index $b \in \{1, \dots, 20\}$")
                ax.set_xticks(range(20))
                ax.set_xticklabels([str(b+1) for b in range(20)], fontsize=8)
            if c_idx == 0:
                w_lbl = "Proportional" if w == "proportional" else r"Boltzmann ($\beta=1.0$)"
                ax.set_ylabel(f"{w_lbl}\nBlock State", fontweight="bold")

    fig.colorbar(im, ax=axes, orientation="vertical", fraction=0.02, pad=0.03, label="Probability")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_fig5_snr_and_noise_floor(df: pd.DataFrame, out_path: str):
    """Plot Intra-block MI, Inter-block noise, and SNR vs m."""
    dimensions = [20, 60, 100]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True, constrained_layout=True)

    for c_idx, n in enumerate(dimensions):
        ax_top = axes[0, c_idx]
        ax_bot = axes[1, c_idx]

        for w, col, lbl in [
            ("boltzmann", "#d62728", r"Boltzmann ($\beta=1.0$)"),
            ("proportional", "#1f77b4", "Proportional"),
        ]:
            sub = df[(df["weighting"] == w) & (df["n"] == n)]
            grp = sub.groupby("m").agg({
                "intra_mi_mean": "mean",
                "inter_mi_mean": "mean",
                "inter_mi_max": "mean",
                "snr": "mean",
            }).reset_index()

            # Top: Intra MI vs Inter MI
            ax_top.plot(grp["m"], grp["intra_mi_mean"], color=col, linestyle="-", marker="o", label=f"{lbl}: Intra (Signal)")
            ax_top.plot(grp["m"], grp["inter_mi_max"], color=col, linestyle=":", marker="x", label=f"{lbl}: Inter Max (Noise)")

            # Bottom: SNR
            ax_bot.plot(grp["m"], grp["snr"], color=col, linestyle="-", marker="s", label=lbl)

        ax_top.set_title(f"$n = {n}$", fontweight="bold")
        ax_top.set_yscale("log")
        ax_top.grid(True)
        if c_idx == 0:
            ax_top.set_ylabel("Mutual Information (bits)\n[Log Scale]", fontweight="bold")

        ax_bot.grid(True)
        ax_bot.set_xlabel(r"Repeats $m$")
        if c_idx == 0:
            ax_bot.set_ylabel("Signal-to-Noise Ratio\n(Intra / Inter Mean)", fontweight="bold")

    handles_top, labels_top = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles_top, labels_top, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=4, frameon=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_fig6_sample_complexity_scaling(df: pd.DataFrame, out_path: str):
    """Plot sample complexity scaling: minimum evaluations needed to reach F1 >= 0.30 and F1 >= 0.50."""
    thresholds = [0.30, 0.50]
    methods = list(METHOD_COLORS.keys())
    dimensions = sorted(df["n"].unique())

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True, sharex=True, constrained_layout=True)

    for row_idx, thr in enumerate(thresholds):
        for col_idx, w in enumerate(["proportional", "boltzmann"]):
            ax = axes[row_idx, col_idx]
            for m_key in methods:
                min_evals = []
                for n in dimensions:
                    sub = df[(df["weighting"] == w) & (df["n"] == n)]
                    grp = sub.groupby("m")[f"{m_key}_f1"].mean().reset_index()
                    hit = grp[grp[f"{m_key}_f1"] >= thr]
                    if not hit.empty:
                        m_min = hit["m"].iloc[0]
                        evals = 2 * n * m_min
                    else:
                        evals = np.nan
                    min_evals.append(evals)

                ax.plot(
                    dimensions, min_evals,
                    label=METHOD_LABELS[m_key],
                    color=METHOD_COLORS[m_key],
                    marker=METHOD_MARKERS[m_key],
                )

            w_lbl = "Proportional" if w == "proportional" else r"Boltzmann ($\beta=1.0$)"
            ax.set_title(rf"{w_lbl} ($F_1 \geq {thr:.2f}$)", fontweight="bold")
            ax.set_yscale("log")
            ax.grid(True)
            if col_idx == 0:
                ax.set_ylabel(rf"Target $F_1 \geq {thr:.2f}$" + "\n" + r"Evaluations ($2nm$)", fontweight="bold")
            if row_idx == 1:
                ax.set_xlabel("Problem Dimension $n$")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=5, frameon=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def main():
    res_dir = "results/trap5_structure_study"
    raw_csv = os.path.join(res_dir, "trap5_structure_study_raw.csv")
    json_path = os.path.join(res_dir, "detailed_block_matrices.json")
    fig_dir = "docs/figures"
    os.makedirs(fig_dir, exist_ok=True)

    if not os.path.exists(raw_csv):
        print(f"Error: {raw_csv} does not exist.")
        sys.exit(1)

    print("Loading experimental results...")
    df = pd.read_csv(raw_csv)
    print(f"Loaded {len(df)} rows.")

    print("Generating figures...")
    plot_fig1_f1_vs_m(df, os.path.join(fig_dir, "fig1_f1_vs_m.pdf"))
    plot_fig2_recall_precision_tradeoff(df, os.path.join(fig_dir, "fig2_recall_precision_tradeoff.pdf"))
    plot_fig3_block_probabilities(df, os.path.join(fig_dir, "fig3_block_probabilities.pdf"))
    plot_fig4_block_heatmap(json_path, os.path.join(fig_dir, "fig4_block_heatmap_n100.pdf"))
    plot_fig5_snr_and_noise_floor(df, os.path.join(fig_dir, "fig5_snr_and_noise_floor.pdf"))
    plot_fig6_sample_complexity_scaling(df, os.path.join(fig_dir, "fig6_sample_complexity_scaling.pdf"))
    print("All figures successfully generated in docs/figures/")


if __name__ == "__main__":
    main()
