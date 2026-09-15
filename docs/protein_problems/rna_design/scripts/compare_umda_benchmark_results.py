#!/usr/bin/env python3
"""
compare_umda_benchmark_results.py
=================================
Compare best UMDA results against benchmark algorithms (SAMFEO,
SamplingDesign, eM2dRNAs variants) using:
  - Metric comparisons (NED, DIST, Boltzmann probability).
  - Sequence overlap comparisons.
  - Size-stratified analyses.

Outputs:
  - CSV summaries
  - LaTeX tables
  - PDF figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


METRIC_CONFIG = {
    "ned": {
        "umda_col": "METRIC_NED",
        "benchmark_col": "best_ned",
        "benchmark_seq_col": "best_ned_seq",
        "sense": "min",
        "label": "NED",
    },
    "dist": {
        "umda_col": "METRIC_DIST",
        "benchmark_col": "best_dist",
        "benchmark_seq_col": "best_dist_seq",
        "sense": "min",
        "label": "Distance",
    },
    "boltzmann": {
        "umda_col": "METRIC_BOLTZMANN",
        "benchmark_col": "best_boltzmann",
        "benchmark_seq_col": "best_boltzmann_seq",
        "sense": "max",
        "label": "Boltzmann probability",
    },
}

PLOT_DPI = 300
MAX_SIZE_BINS = 4
METRIC_SUBPLOT_WIDTH = 5.2
METRIC_SUBPLOT_HEIGHT = 4.5
HEATMAP_WIDTH = 10
HEATMAP_MIN_HEIGHT = 3.5
HEATMAP_HEIGHT_PER_ROW = 0.3
SEQUENCE_MATCH_COUNT_COLUMNS = [
    "algorithm",
    "umda_variant",
    "instances",
    "ned_seq_matches",
    "dist_seq_matches",
    "boltzmann_seq_matches",
    "any_metric_seq_match",
]


def setup_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "figure.dpi": PLOT_DPI,
            "savefig.dpi": PLOT_DPI,
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "legend.title_fontsize": 11,
        }
    )


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", format="pdf")
    plt.close(fig)
    print(f"Saved: {path}")


def load_umda_results(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "instance",
        "representation",
        "init_strategy",
        "best_sequence",
        "seed",
        "METRIC_NED",
        "METRIC_DIST",
        "METRIC_BOLTZMANN",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required UMDA columns: {sorted(missing)}")

    out = df.copy()
    out["instance"] = pd.to_numeric(out["instance"], errors="coerce")
    out = out.dropna(subset=["instance"]).copy()
    out["instance"] = out["instance"].astype(int)
    out["umda_variant"] = out["representation"].astype(str) + " | " + out["init_strategy"].astype(str)
    return out


def load_benchmark_results(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "instance_id",
        "length",
        "algorithm",
        "best_ned",
        "best_ned_seq",
        "best_dist",
        "best_dist_seq",
        "best_boltzmann",
        "best_boltzmann_seq",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required benchmark columns: {sorted(missing)}")

    out = df.copy()
    out["instance_id"] = pd.to_numeric(out["instance_id"], errors="coerce")
    out = out.dropna(subset=["instance_id"]).copy()
    out["instance_id"] = out["instance_id"].astype(int)
    out["length"] = pd.to_numeric(out["length"], errors="coerce")
    return out


def _pick_best_rows(df: pd.DataFrame, group_cols: list[str], metric_key: str) -> pd.DataFrame:
    cfg = METRIC_CONFIG[metric_key]
    metric_col = cfg["umda_col"]
    ascending = cfg["sense"] == "min"

    sorted_df = df.sort_values(
        by=group_cols + [metric_col, "seed"],
        ascending=[True] * len(group_cols) + [ascending, True],
    )
    chosen = sorted_df.groupby(group_cols, as_index=False).head(1).copy()

    renamed = chosen[group_cols + [metric_col, "best_sequence", "seed"]].rename(
        columns={
            metric_col: f"umda_best_{metric_key}",
            "best_sequence": f"umda_best_{metric_key}_seq",
            "seed": f"umda_best_{metric_key}_seed",
        }
    )
    return renamed


def build_umda_best_tables(umda_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    global_parts = []
    variant_parts = []

    for metric_key in METRIC_CONFIG:
        global_parts.append(_pick_best_rows(umda_df, ["instance"], metric_key))
        variant_parts.append(_pick_best_rows(umda_df, ["instance", "umda_variant"], metric_key))

    global_best = global_parts[0]
    for part in global_parts[1:]:
        global_best = global_best.merge(part, on=["instance"], how="inner")

    variant_best = variant_parts[0]
    for part in variant_parts[1:]:
        variant_best = variant_best.merge(part, on=["instance", "umda_variant"], how="inner")

    return global_best, variant_best


def add_size_bins(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    lengths = out["length"]
    valid = lengths.dropna()
    if valid.empty:
        out["size_bin"] = "unknown"
        return out

    n_bins = max(1, min(MAX_SIZE_BINS, valid.nunique()))
    if n_bins == 1:
        out["size_bin"] = f"len={int(valid.iloc[0])}"
        return out

    out["size_bin"] = pd.qcut(out["length"], q=n_bins, duplicates="drop")
    out["size_bin"] = out["size_bin"].astype(str)
    return out


def compute_metric_comparison(merged_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    gap_rows = []

    for algorithm, group in merged_df.groupby("algorithm"):
        for metric_key, cfg in METRIC_CONFIG.items():
            umda_col = f"umda_best_{metric_key}"
            bench_col = cfg["benchmark_col"]
            umda_vals = group[umda_col].astype(float)
            bench_vals = group[bench_col].astype(float)

            if cfg["sense"] == "min":
                umda_better = umda_vals < bench_vals
                tie = umda_vals == bench_vals
                advantage = bench_vals - umda_vals
            else:
                umda_better = umda_vals > bench_vals
                tie = umda_vals == bench_vals
                advantage = umda_vals - bench_vals

            rows.append(
                {
                    "algorithm": algorithm,
                    "metric": metric_key,
                    "n_instances": len(group),
                    "umda_mean": umda_vals.mean(),
                    "benchmark_mean": bench_vals.mean(),
                    "mean_advantage": advantage.mean(),
                    "umda_win_rate": umda_better.mean() * 100.0,
                    "tie_rate": tie.mean() * 100.0,
                }
            )

            for idx, adv in zip(group.index, advantage, strict=True):
                gap_rows.append(
                    {
                        "algorithm": algorithm,
                        "metric": metric_key,
                        "instance": int(group.loc[idx, "instance"]),
                        "length": float(group.loc[idx, "length"]),
                        "advantage": float(adv),
                    }
                )

    summary_df = pd.DataFrame(rows).sort_values(["metric", "algorithm"])
    gaps_df = pd.DataFrame(gap_rows)
    if gaps_df.empty:
        by_size = pd.DataFrame(
            columns=["algorithm", "metric", "size_bin", "instances", "mean_advantage", "median_advantage"]
        )
    else:
        gaps_df = add_size_bins(gaps_df)
        by_size = (
            gaps_df.groupby(["algorithm", "metric", "size_bin"], as_index=False)["advantage"]
            .agg(instances="count", mean_advantage="mean", median_advantage="median")
            .sort_values(["metric", "algorithm", "size_bin"])
        )

    return summary_df, gaps_df, by_size


def compute_sequence_match_counts(
    benchmark_df: pd.DataFrame,
    umda_variant_best_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # many_to_many is expected here because each instance has multiple benchmark
    # algorithms and multiple UMDA variants.
    merged = benchmark_df.merge(
        umda_variant_best_df,
        left_on="instance_id",
        right_on="instance",
        how="inner",
        validate="many_to_many",
    )

    if merged.empty:
        empty = pd.DataFrame(columns=SEQUENCE_MATCH_COUNT_COLUMNS)
        return empty, empty

    merged = add_size_bins(merged)

    merged["ned_match"] = merged["umda_best_ned_seq"].astype(str) == merged["best_ned_seq"].astype(str)
    merged["dist_match"] = merged["umda_best_dist_seq"].astype(str) == merged["best_dist_seq"].astype(str)
    merged["boltzmann_match"] = (
        merged["umda_best_boltzmann_seq"].astype(str) == merged["best_boltzmann_seq"].astype(str)
    )
    merged["any_match"] = merged[["ned_match", "dist_match", "boltzmann_match"]].any(axis=1)

    overall = (
        merged.groupby(["algorithm", "umda_variant"], as_index=False)
        .agg(
            instances=("instance", "count"),
            ned_seq_matches=("ned_match", "sum"),
            dist_seq_matches=("dist_match", "sum"),
            boltzmann_seq_matches=("boltzmann_match", "sum"),
            any_metric_seq_match=("any_match", "sum"),
        )
        .sort_values(["algorithm", "umda_variant"])
    )

    by_size = (
        merged.groupby(["algorithm", "umda_variant", "size_bin"], as_index=False)
        .agg(
            instances=("instance", "count"),
            ned_seq_matches=("ned_match", "sum"),
            dist_seq_matches=("dist_match", "sum"),
            boltzmann_seq_matches=("boltzmann_match", "sum"),
            any_metric_seq_match=("any_match", "sum"),
        )
        .sort_values(["algorithm", "umda_variant", "size_bin"])
    )

    return overall, by_size


def _table_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    display_df = df.copy()
    float_cols = display_df.select_dtypes(include=[np.floating]).columns
    display_df[float_cols] = display_df[float_cols].round(6)
    table = display_df.to_latex(index=False)
    return table.replace("\\begin{table}", f"\\begin{{table}}[t!]\n\\caption{{{caption}}}\n\\label{{{label}}}")


def write_latex_tables(
    metric_overall: pd.DataFrame,
    metric_by_size: pd.DataFrame,
    sequence_overall: pd.DataFrame,
    out_dir: Path,
) -> None:
    (out_dir / "metric_comparison_overall.tex").write_text(
        _table_to_latex(
            metric_overall,
            "Comparison of UMDA (instance-wise global best) against benchmark algorithms.",
            "tab:umda_vs_benchmark_metrics",
        )
        + "\n",
        encoding="utf-8",
    )

    (out_dir / "metric_comparison_by_size_bin.tex").write_text(
        _table_to_latex(
            metric_by_size,
            "Size-stratified UMDA-vs-benchmark advantage values.",
            "tab:umda_vs_benchmark_metrics_size",
        )
        + "\n",
        encoding="utf-8",
    )

    (out_dir / "sequence_match_counts.tex").write_text(
        _table_to_latex(
            sequence_overall,
            "Sequence-match counts between UMDA variants and benchmark algorithms.",
            "tab:umda_vs_benchmark_sequences",
        )
        + "\n",
        encoding="utf-8",
    )


def plot_metric_summary(metric_overall: pd.DataFrame, out_dir: Path) -> None:
    plot_df = metric_overall.copy()
    if plot_df.empty:
        return

    plot_long = plot_df.melt(
        id_vars=["algorithm", "metric"],
        value_vars=["umda_mean", "benchmark_mean"],
        var_name="source",
        value_name="value",
    )
    plot_long["source"] = plot_long["source"].map({"umda_mean": "UMDA", "benchmark_mean": "Benchmark"})

    fig, axes = plt.subplots(
        1,
        len(METRIC_CONFIG),
        figsize=(METRIC_SUBPLOT_WIDTH * len(METRIC_CONFIG), METRIC_SUBPLOT_HEIGHT),
    )
    if len(METRIC_CONFIG) == 1:
        axes = [axes]

    for ax, metric_key in zip(axes, METRIC_CONFIG.keys(), strict=True):
        sub = plot_long[plot_long["metric"] == metric_key]
        sns.barplot(data=sub, x="algorithm", y="value", hue="source", ax=ax)
        ax.set_title(METRIC_CONFIG[metric_key]["label"])
        ax.set_xlabel("Algorithm")
        ax.set_ylabel("Mean value")
        ax.tick_params(axis="x", rotation=20)

    save_figure(fig, out_dir / "bar_metric_means_umda_vs_benchmark.pdf")


def plot_advantage_boxplot(metric_gaps: pd.DataFrame, out_dir: Path) -> None:
    if metric_gaps.empty:
        return

    fig, ax = plt.subplots(figsize=(10.5, 5))
    sns.boxplot(data=metric_gaps, x="algorithm", y="advantage", hue="metric", ax=ax)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Benchmark algorithm")
    ax.set_ylabel("UMDA advantage (higher is better)")
    ax.tick_params(axis="x", rotation=20)
    save_figure(fig, out_dir / "boxplot_umda_advantage_vs_benchmark.pdf")


def plot_sequence_match_heatmap(sequence_overall: pd.DataFrame, out_dir: Path) -> None:
    if sequence_overall.empty:
        return

    heat = sequence_overall.copy()
    heat["alg_variant"] = heat["algorithm"].astype(str) + " | " + heat["umda_variant"].astype(str)
    cols = ["ned_seq_matches", "dist_seq_matches", "boltzmann_seq_matches", "any_metric_seq_match"]
    plot_matrix = heat.set_index("alg_variant")[cols]

    fig, ax = plt.subplots(
        figsize=(HEATMAP_WIDTH, max(HEATMAP_MIN_HEIGHT, HEATMAP_HEIGHT_PER_ROW * len(plot_matrix)))
    )
    sns.heatmap(plot_matrix, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax)
    ax.set_xlabel("Sequence-match criterion")
    ax.set_ylabel("Benchmark algorithm | UMDA variant")
    save_figure(fig, out_dir / "heatmap_sequence_match_counts.pdf")


def plot_size_stratified_advantage(metric_by_size: pd.DataFrame, out_dir: Path) -> None:
    if metric_by_size.empty:
        return

    g = sns.catplot(
        data=metric_by_size,
        x="size_bin",
        y="mean_advantage",
        hue="algorithm",
        col="metric",
        kind="bar",
        height=4,
        aspect=1.2,
        sharey=False,
    )
    g.set_axis_labels("Size bin", "Mean UMDA advantage")
    g.set_titles("{col_name}")
    for ax in g.axes.flat:
        ax.tick_params(axis="x", rotation=25)
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
    path = out_dir / "bar_size_stratified_umda_advantage.pdf"
    g.fig.savefig(path, bbox_inches="tight", format="pdf", dpi=PLOT_DPI)
    plt.close(g.fig)
    print(f"Saved: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare best UMDA results against benchmark algorithms and generate tables/plots."
    )
    parser.add_argument(
        "--umda-input",
        type=Path,
        default=Path("results/UMDA_results.csv"),
        help="Path to UMDA results CSV (default: results/UMDA_results.csv).",
    )
    parser.add_argument(
        "--benchmark-input",
        type=Path,
        default=Path("results/benchmark_comparison.csv"),
        help="Path to benchmark comparison CSV (default: results/benchmark_comparison.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/umda_benchmark_comparison"),
        help="Directory to write outputs (default: results/umda_benchmark_comparison).",
    )
    args = parser.parse_args()

    umda_path = args.umda_input.resolve()
    benchmark_path = args.benchmark_input.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not umda_path.exists():
        raise FileNotFoundError(
            f"UMDA input CSV not found: {umda_path}. "
            "Generate it with scripts/extract_umda_results.py first."
        )
    if not benchmark_path.exists():
        raise FileNotFoundError(f"Benchmark input CSV not found: {benchmark_path}")

    umda_df = load_umda_results(umda_path)
    benchmark_df = load_benchmark_results(benchmark_path)

    umda_global_best, umda_variant_best = build_umda_best_tables(umda_df)
    umda_global_best.to_csv(out_dir / "umda_best_per_instance_global.csv", index=False)
    umda_variant_best.to_csv(out_dir / "umda_best_per_instance_variant.csv", index=False)

    merged = benchmark_df.merge(
        umda_global_best,
        left_on="instance_id",
        right_on="instance",
        how="inner",
        validate="many_to_one",
    )
    merged.to_csv(out_dir / "umda_global_vs_benchmark_merged.csv", index=False)

    metric_overall, metric_gaps, metric_by_size = compute_metric_comparison(merged)
    metric_overall.to_csv(out_dir / "metric_comparison_overall.csv", index=False)
    metric_gaps.to_csv(out_dir / "metric_advantage_per_instance.csv", index=False)
    metric_by_size.to_csv(out_dir / "metric_comparison_by_size_bin.csv", index=False)

    sequence_overall, sequence_by_size = compute_sequence_match_counts(benchmark_df, umda_variant_best)
    sequence_overall.to_csv(out_dir / "sequence_match_counts.csv", index=False)
    sequence_by_size.to_csv(out_dir / "sequence_match_counts_by_size_bin.csv", index=False)

    write_latex_tables(metric_overall, metric_by_size, sequence_overall, out_dir)

    setup_plot_style()
    plot_metric_summary(metric_overall, out_dir)
    plot_advantage_boxplot(metric_gaps, out_dir)
    plot_sequence_match_heatmap(sequence_overall, out_dir)
    plot_size_stratified_advantage(metric_by_size, out_dir)


if __name__ == "__main__":
    main()
