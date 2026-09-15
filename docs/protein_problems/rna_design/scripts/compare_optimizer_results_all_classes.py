"""
compare_optimizer_results_all_classes.py

All-classes variant that:
  - analyzes classes 1 through 11190 via SELECTED_CLASSES = np.arange(1, 11191)
  - loads per-class files named results_cls{cls}.csv
  - computes class rank from inventory canonical strings
  - aggregates metrics by rank (2..8)
  - produces maximize-only outputs (sense=0)
  - generates high-quality PDF and EPS figures
  - includes a LaTeX table with rank rows plus selected problem rows

Usage:
    python compare_optimizer_results_all_classes.py [results_dir]
"""

import ast
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sat_to_inventory_v2 import SATInstance, initialize_data_structures, read_dimacs

SELECTED_CLASSES = np.arange(1, 11191)
# Classes requested for dedicated benchmark rows in the LaTeX table.
# These IDs map to names in CLASS_PROBLEM_NAMES.
SPECIAL_CLASSES = [1, 10576, 11990]
CLASSES_TO_LOAD = sorted(set(SELECTED_CLASSES.tolist() + SPECIAL_CLASSES))
RANK_VALUES = list(range(2, 9))

ALGORITHM_NAMES = {
    0: "WalkSAT",
    1: "HillClimber",
    3: "RndSearch",
}
ALGORITHM_ORDER = [0, 1, 3]
LATEX_ALGORITHM_NAMES = {
    0: "WS",
    1: "HC",
    3: "RS",
}
CLASS_PROBLEM_NAMES = {
    1: "Max-3SAT",
    10576: "Deceptive3",
    11990: "NK landscape",
}
MAXIMIZATION_SENSE = 0
# Matches spacing used by the existing variant table style in this repository.
LATEX_TABCOLSEP = "1.63ex"
A_COUNT_INDEX = 0
Y_LABEL_PCT_BEST = "Percentage of runs finding best solution (%)"
PLOT_DPI = 300


def setup_plot_style():
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "figure.dpi": PLOT_DPI,
            "savefig.dpi": PLOT_DPI,
            "font.size": 13,
            "axes.titlesize": 14,
            "axes.labelsize": 13,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11,
            "legend.title_fontsize": 12,
        }
    )


def save_figure(fig, out_base):
    pdf_path = out_base + ".pdf"
    eps_path = out_base + ".eps"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(eps_path, bbox_inches="tight", format="eps")
    plt.close(fig)
    print(f"Saved: {pdf_path}")
    print(f"Saved: {eps_path}")


def rank_comparison(rank1, rank2):
    """Lexicographic comparison – higher early counts are better."""
    for v1, v2 in zip(rank1, rank2):
        if v1 != v2:
            return 1 if v1 > v2 else -1
    return 0


def class_label(selected_class):
    return CLASS_PROBLEM_NAMES.get(selected_class, f"Class {selected_class}")


def rank_label(rank_value):
    return f"Rank {rank_value}"


def compute_class_rank_mapping():
    _, all_canonic, _ = initialize_data_structures(3)
    rank_map = {}
    for ind in CLASSES_TO_LOAD:
        if ind < 0 or ind >= len(all_canonic):
            continue
        rank_map[ind] = len(set(all_canonic[ind]))
    return rank_map


def load_results(results_dir):
    """Load and concatenate per-class CSV files."""
    frames = []
    for cls in CLASSES_TO_LOAD:
        fpath = os.path.join(results_dir, f"results_cls{cls}.csv")
        if not os.path.isfile(fpath):
            raise FileNotFoundError(
                f"Expected file not found: {fpath}\n"
                "Run extract_optimizer_results.py first."
            )
        frames.append(pd.read_csv(fpath))

    data = pd.concat(frames, ignore_index=True)
    data = data[
        (data["selected_class"].isin(CLASSES_TO_LOAD))
        & (data["algorithm"].isin(ALGORITHM_NAMES.keys()))
        & (data["sense"] == MAXIMIZATION_SENSE)
    ].copy()
    data["fitness_vec"] = data["fitness"].apply(ast.literal_eval)
    return data


def find_best_fitness(group_fitness_vecs, cmp_fn):
    """Return best fitness vector in group according to cmp_fn."""
    if not group_fitness_vecs:
        raise ValueError("group_fitness_vecs must not be empty.")
    best = group_fitness_vecs[0]
    for vec in group_fitness_vecs[1:]:
        if cmp_fn(vec, best) > 0:
            best = vec
    return best


def compute_best_solution_counts(data):
    """
    For each (selected_class, instance), find the best fitness vector across all
    selected algorithms/repetitions (sense=0), then count for each algorithm how
    many reps reached that vector.
    """
    records = []
    group_keys = ["selected_class", "instance"]

    for (cls, inst), grp in data.groupby(group_keys):
        vecs = grp["fitness_vec"].tolist()
        best = find_best_fitness(vecs, rank_comparison)

        for alg, alg_grp in grp.groupby("algorithm"):
            n_best = sum(1 for v in alg_grp["fitness_vec"] if v == best)
            n_reps = len(alg_grp)
            records.append(
                {
                    "selected_class": cls,
                    "instance": inst,
                    "algorithm": alg,
                    "pct_best": 100 * (n_best / float(n_reps)),
                }
            )

    return pd.DataFrame(records)


def compute_performance_metrics(data, counts_df):
    """
    Compute requested metrics for each (problem, algorithm):
      - mean fitness: mean number of 'A' over all repetitions and instances.
      - best fitness: per-instance max number of 'A' over repetitions, then mean.
      - success rate: mean percentage of repetitions finding the absolute best solution.
    """
    data = data.copy()
    data["a_count"] = data["fitness_vec"].apply(lambda v: v[A_COUNT_INDEX])

    mean_fitness = (
        data.groupby(["selected_class", "algorithm"])["a_count"].mean().rename("mean_fitness")
    )
    best_fitness = (
        data.groupby(["selected_class", "instance", "algorithm"])["a_count"]
        .max()
        .groupby(["selected_class", "algorithm"])
        .mean()
        .rename("best_fitness")
    )
    success_rate = (
        counts_df.groupby(["selected_class", "algorithm"])["pct_best"]
        .mean()
        .rename("success_rate")
    )

    return pd.concat([mean_fitness, best_fitness, success_rate], axis=1).reset_index()


def compute_rank_average_metrics(metrics_df):
    cols = ["mean_fitness", "best_fitness", "success_rate"]
    return (
        metrics_df.groupby(["rank", "algorithm"], as_index=False)[cols]
        .mean()
        .sort_values(["rank", "algorithm"])
    )


def build_latex_table(rank_metrics_df, special_metrics_df):
    """Build a LaTeX table string with grouped columns by metric."""
    alg_order = ALGORITHM_ORDER
    metric_map = {
        "mean fitness": "mean_fitness",
        "best fitness": "best_fitness",
        "success rate": "success_rate",
    }

    rank_lookup = rank_metrics_df.set_index(["rank", "algorithm"])
    special_lookup = special_metrics_df.set_index(["selected_class", "algorithm"])
    metric_col_alignment = "".join(["c"] * len(alg_order))
    col_spec = "c|" + "|".join([metric_col_alignment for _ in metric_map])

    metric_headers = []
    metric_names = list(metric_map.keys())
    for i, metric in enumerate(metric_names):
        trailing_sep = "|" if i < len(metric_names) - 1 else ""
        metric_headers.append(
            f"\\multicolumn{{{len(alg_order)}}}{{c{trailing_sep}}}{{\\textbf{{{metric}}}}}"
        )

    lines = [
        "\\begin{table}[t!]",
        "\\caption{Algorithm performance for maximization (sense=0): rank averages and selected benchmark problems.}",
        "\\smallskip",
        "\\label{tab:alg_all_classes_rank_mean_values}",
        "\\footnotesize",
        "\\centering",
        f"\\setlength{{\\tabcolsep}}{{{LATEX_TABCOLSEP}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " \\textbf{Group} & " + " & ".join(metric_headers) + " \\\\",
        "\\midrule",
        "    & "
        + " & ".join(
            f"\\textbf{{{LATEX_ALGORITHM_NAMES[a]}}}"
            for _ in metric_map.keys()
            for a in alg_order
        )
        + " \\\\",
        "\\midrule",
    ]

    for rank_value in RANK_VALUES:
        values = []
        for metric_key in metric_map.values():
            for alg in alg_order:
                val = np.nan
                if (rank_value, alg) in rank_lookup.index:
                    val = rank_lookup.loc[(rank_value, alg), metric_key]
                values.append("--" if pd.isna(val) else f"{val:.2f}")
        lines.append(f" {rank_label(rank_value)} & " + " & ".join(values) + " \\\\")

    lines.append("\\midrule")
    for cls in SPECIAL_CLASSES:
        values = []
        for metric_key in metric_map.values():
            for alg in alg_order:
                val = np.nan
                if (cls, alg) in special_lookup.index:
                    val = special_lookup.loc[(cls, alg), metric_key]
                values.append("--" if pd.isna(val) else f"{val:.2f}")
        lines.append(f" {class_label(cls)} & " + " & ".join(values) + " \\\\")

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
    )
    return "\n".join(lines)


def plot_boxplots_pct_best(counts_df, out_base):
    """Boxplots of pct_best per algorithm, faceted by rank."""
    sub = counts_df.copy()
    if sub.empty:
        print("Skipping boxplots: no data available after filtering.")
        return
    sub["Algorithm"] = sub["algorithm"].map(ALGORITHM_NAMES)
    sub = sub[sub["rank"].isin(RANK_VALUES)].copy()

    rank_order = [r for r in RANK_VALUES if r in sub["rank"].unique()]
    if not rank_order:
        print("Skipping boxplots: no configured ranks available in data.")
        return
    n_ranks = len(rank_order)
    fig, axes = plt.subplots(1, n_ranks, figsize=(4.3 * n_ranks, 5), sharey=True)
    if n_ranks == 1:
        axes = [axes]

    alg_order = [ALGORITHM_NAMES[a] for a in ALGORITHM_ORDER if a in sub["algorithm"].unique()]
    if not alg_order:
        print("Skipping boxplots: no configured algorithms available in data.")
        return
    palette = sns.color_palette("Set2", len(alg_order))

    for ax, rank_value in zip(axes, rank_order):
        rank_data = sub[sub["rank"] == rank_value]
        sns.boxplot(
            data=rank_data,
            x="Algorithm",
            y="pct_best",
            hue="Algorithm",
            order=alg_order,
            hue_order=alg_order,
            palette=palette,
            legend=False,
            ax=ax,
        )
        ax.set_title(rank_label(rank_value))
        ax.set_xlabel("Algorithm")
        ax.set_ylabel(Y_LABEL_PCT_BEST if ax is axes[0] else "")
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle("Boxplots of percentage of runs finding best solution by rank – Maximize (sense=0)")
    plt.tight_layout()
    save_figure(fig, out_base)


def plot_violinplots_pct_best(counts_df, out_base):
    """Violin plots of pct_best per algorithm, faceted by rank."""
    sub = counts_df.copy()
    if sub.empty:
        print("Skipping violin plots: no data available after filtering.")
        return
    sub["Algorithm"] = sub["algorithm"].map(ALGORITHM_NAMES)
    sub = sub[sub["rank"].isin(RANK_VALUES)].copy()

    rank_order = [r for r in RANK_VALUES if r in sub["rank"].unique()]
    if not rank_order:
        print("Skipping violin plots: no configured ranks available in data.")
        return
    n_ranks = len(rank_order)
    fig, axes = plt.subplots(1, n_ranks, figsize=(4.3 * n_ranks, 5), sharey=True)
    if n_ranks == 1:
        axes = [axes]

    alg_order = [ALGORITHM_NAMES[a] for a in ALGORITHM_ORDER if a in sub["algorithm"].unique()]
    if not alg_order:
        print("Skipping violin plots: no configured algorithms available in data.")
        return
    palette = sns.color_palette("Set2", len(alg_order))

    for ax, rank_value in zip(axes, rank_order):
        rank_data = sub[sub["rank"] == rank_value]
        sns.violinplot(
            data=rank_data,
            x="Algorithm",
            y="pct_best",
            hue="Algorithm",
            order=alg_order,
            hue_order=alg_order,
            palette=palette,
            legend=False,
            ax=ax,
            inner="quartile",
            cut=0,
        )
        ax.set_title(rank_label(rank_value))
        ax.set_xlabel("Algorithm")
        ax.set_ylabel(Y_LABEL_PCT_BEST if ax is axes[0] else "")
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle("Violin plots of percentage of runs finding best solution by rank – Maximize (sense=0)")
    plt.tight_layout()
    save_figure(fig, out_base)


def plot_heatmap_mean(counts_df, out_base):
    """Heatmap of mean pct_best (rows=rank, cols=algorithm)."""
    sub = counts_df[counts_df["rank"].isin(RANK_VALUES)].copy()
    if sub.empty:
        print("Skipping heatmap: no configured ranks available in data.")
        return
    mean_pivot = (
        sub.groupby(["rank", "algorithm"])["pct_best"]
        .mean()
        .reset_index()
        .pivot(index="rank", columns="algorithm", values="pct_best")
    )
    mean_pivot = mean_pivot.sort_index()
    mean_pivot.columns = [ALGORITHM_NAMES[c] for c in mean_pivot.columns]
    mean_pivot.index = [rank_label(r) for r in mean_pivot.index]

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    sns.heatmap(
        mean_pivot,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title("Mean percentage of runs finding best solution by rank – Maximize (sense=0)")
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("Rank")
    plt.tight_layout()
    save_figure(fig, out_base)


def plot_combined_bar(counts_df, out_base):
    """Grouped bar chart with error bars (std) per rank and algorithm."""
    sub = counts_df[counts_df["rank"].isin(RANK_VALUES)].copy()
    if sub.empty:
        print("Skipping bar plot: no configured ranks available in data.")
        return
    sub["Algorithm"] = sub["algorithm"].map(ALGORITHM_NAMES)

    agg = (
        sub.groupby(["rank", "Algorithm"])["pct_best"]
        .agg(mean="mean", std="std")
        .reset_index()
    )

    ranks = sorted(agg["rank"].unique())
    labels = [rank_label(r) for r in ranks]
    alg_names = [ALGORITHM_NAMES[a] for a in ALGORITHM_ORDER if ALGORITHM_NAMES[a] in agg["Algorithm"].unique()]
    if not alg_names:
        print("Skipping bar plot: no configured algorithms available in data.")
        return
    n_alg = len(alg_names)
    x = np.arange(len(ranks))
    width = 0.8 / n_alg

    palette = sns.color_palette("Set2", n_alg)
    fig, ax = plt.subplots(figsize=(11, 5))

    for i, alg in enumerate(alg_names):
        alg_data = agg[agg["Algorithm"] == alg].set_index("rank")
        means = [alg_data.loc[r, "mean"] if r in alg_data.index else 0 for r in ranks]
        stds = [alg_data.loc[r, "std"] if r in alg_data.index else 0 for r in ranks]
        ax.bar(
            x + i * width - (n_alg - 1) * width / 2,
            means,
            width,
            yerr=stds,
            label=alg,
            color=palette[i],
            capsize=4,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean percentage of runs finding best solution (%)")
    ax.set_title("Mean ± Std of percentage of runs finding best solution by rank – Maximize (sense=0)")
    ax.legend(title="Algorithm")
    plt.tight_layout()
    save_figure(fig, out_base)


def plot_metric_boxplots(metrics_df, metric_col, y_label, title, out_base):
    """Boxplots for a class-level metric, faceted by rank, grouped by algorithm."""
    sub = metrics_df[metrics_df["rank"].isin(RANK_VALUES)].copy()
    if sub.empty:
        print(f"Skipping metric boxplots ({metric_col}): no data available after rank filtering.")
        return
    sub["Algorithm"] = sub["algorithm"].map(ALGORITHM_NAMES)

    rank_order = [r for r in RANK_VALUES if r in sub["rank"].unique()]
    n_ranks = len(rank_order)
    fig, axes = plt.subplots(1, n_ranks, figsize=(4.3 * n_ranks, 5), sharey=True)
    if n_ranks == 1:
        axes = [axes]

    alg_order = [ALGORITHM_NAMES[a] for a in ALGORITHM_ORDER if a in sub["algorithm"].unique()]
    if not alg_order:
        print(f"Skipping metric boxplots ({metric_col}): no configured algorithms available in data.")
        return
    palette = sns.color_palette("Set2", len(alg_order))

    for ax, rank_value in zip(axes, rank_order):
        rank_data = sub[sub["rank"] == rank_value]
        sns.boxplot(
            data=rank_data,
            x="Algorithm",
            y=metric_col,
            hue="Algorithm",
            order=alg_order,
            hue_order=alg_order,
            palette=palette,
            legend=False,
            ax=ax,
        )
        ax.set_title(rank_label(rank_value))
        ax.set_xlabel("Algorithm")
        ax.set_ylabel(y_label if ax is axes[0] else "")
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle(title)
    plt.tight_layout()
    save_figure(fig, out_base)


def Draw_Class_Distributions_Success(rank, metrics_df, out_dir):
    dpi = 1200
    small_size = 14
    plt.rcParams["axes.labelsize"] = 14
    plt.rcParams["axes.titlesize"] = 14
    plt.rc("legend", fontsize=16)
    plt.rc("legend", title_fontsize=20)
    plt.rc("xtick", labelsize=small_size)
    plt.rc("ytick", labelsize=small_size)

    subset = metrics_df[metrics_df["rank"] == rank].copy()
    if subset.empty:
        print(f"Skipping rank distribution pairplot: no data for rank {rank}.")
        return
    subset["Alg"] = subset["algorithm"].map(ALGORITHM_NAMES)
    A = subset[["Alg", "mean_fitness", "success_rate"]].rename(
        columns={"mean_fitness": "mean", "success_rate": "success"}
    )

    g = sns.pairplot(A, hue="Alg")
    if g._legend is not None:
        g._legend.set_bbox_to_anchor((0.75, 0.41))
    out_base = os.path.join(out_dir, f"full_mean_success_by_rank_{rank}")
    g.savefig(out_base + ".pdf", format="pdf", dpi=dpi, bbox_inches="tight")
    g.savefig(out_base + ".eps", format="eps", dpi=dpi, bbox_inches="tight")
    plt.close(g.fig)
    print(f"Saved: {out_base}.pdf")
    print(f"Saved: {out_base}.eps")


def main():
    setup_plot_style()
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "."

    print("Loading CSV files ...")
    data = load_results(results_dir)
    print(f"  Total rows loaded after filters: {len(data)}")

    if data.empty:
        raise ValueError(
            "No rows available after filtering classes/algorithms/sense. "
            "Check input CSV files."
        )

    print("Computing class ranks ...")
    rank_map = compute_class_rank_mapping()
    data["rank"] = data["selected_class"].map(rank_map)

    print("Computing best-solution counts ...")
    counts_df = compute_best_solution_counts(data)
    counts_df["rank"] = counts_df["selected_class"].map(rank_map)

    metrics_df = compute_performance_metrics(data, counts_df)
    metrics_df["rank"] = metrics_df["selected_class"].map(rank_map)

    selected_metrics_df = metrics_df[metrics_df["selected_class"].isin(SELECTED_CLASSES)].copy()
    selected_metrics_df = selected_metrics_df[selected_metrics_df["rank"].isin(RANK_VALUES)].copy()
    rank_metrics_df = compute_rank_average_metrics(selected_metrics_df)

    special_metrics_df = metrics_df[metrics_df["selected_class"].isin(SPECIAL_CLASSES)].copy()
    latex_table = build_latex_table(rank_metrics_df, special_metrics_df)

    print(f"\n{'='*60}")
    print("  LaTeX table for Maximize (sense=0)")
    print(f"{'='*60}")
    print(latex_table)

    out_rank_csv = os.path.join(results_dir, "tables_sense0_rank_metrics.csv")
    rank_metrics_df.to_csv(out_rank_csv, index=False)
    print(f"\n  Saved: {out_rank_csv}")

    out_special_csv = os.path.join(results_dir, "tables_sense0_special_classes_metrics.csv")
    special_metrics_df.to_csv(out_special_csv, index=False)
    print(f"  Saved: {out_special_csv}")

    out_tex = os.path.join(results_dir, "tables_sense0.tex")
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write(latex_table + "\n")
    print(f"  Saved: {out_tex}")

    counts_rank_df = counts_df[counts_df["selected_class"].isin(SELECTED_CLASSES)].copy()
    counts_rank_df = counts_rank_df[counts_rank_df["rank"].isin(RANK_VALUES)].copy()

    plot_boxplots_pct_best(counts_rank_df, os.path.join(results_dir, "boxplot_sense0"))
    plot_violinplots_pct_best(counts_rank_df, os.path.join(results_dir, "violinplot_sense0"))
    plot_heatmap_mean(counts_rank_df, os.path.join(results_dir, "heatmap_mean_sense0"))
    plot_combined_bar(counts_rank_df, os.path.join(results_dir, "barplot_sense0"))

    plot_metric_boxplots(
        selected_metrics_df,
        metric_col="best_fitness",
        y_label="Best fitness (A-count)",
        title="Box-plots of best fitness by rank – Maximize (sense=0)",
        out_base=os.path.join(results_dir, "boxplot_best_fitness_sense0"),
    )
    plot_metric_boxplots(
        selected_metrics_df,
        metric_col="mean_fitness",
        y_label="Mean fitness (A-count)",
        title="Box-plots of mean fitness by rank – Maximize (sense=0)",
        out_base=os.path.join(results_dir, "boxplot_mean_fitness_sense0"),
    )
    print("Generating mean-vs-success pair plots by rank (2..8) ...")
    for rank in RANK_VALUES:
        Draw_Class_Distributions_Success(rank, selected_metrics_df, results_dir)


if __name__ == "__main__":
    main()
