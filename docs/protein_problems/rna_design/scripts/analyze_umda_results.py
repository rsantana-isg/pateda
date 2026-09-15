#!/usr/bin/env python3
"""
analyze_umda_results.py
=======================
Read UMDA_results.csv and generate:
  - Variant comparison LaTeX tables (init strategy x representation).
  - Publication-quality PDF plots (boxplot, violinplot, pair-correlation).

Usage
-----
python3 scripts/analyze_umda_results.py \
    --input /path/to/UMDA_results.csv \
    --output-dir /path/to/results/umda_analysis
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


METRIC_SPECS = {
    "METRIC_NED": {"sense": "min", "label": "NED"},
    "METRIC_DIST": {"sense": "min", "label": "Distance"},
    "METRIC_BOLTZMANN": {"sense": "max", "label": "Boltzmann probability"},
}
# Numerical floor to prevent undefined log(0) and handle non-positive values.
MIN_NED_FOR_LOG = 1e-12


def setup_plot_style() -> None:
    """Configure seaborn/matplotlib style for publication-quality figures."""
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.size": 13,
            "axes.titlesize": 14,
            "axes.labelsize": 13,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11,
            "legend.title_fontsize": 12,
        }
    )


def save_figure(fig: plt.Figure, path: Path) -> None:
    """Save *fig* to *path* as PDF and close the figure object."""
    fig.savefig(path, bbox_inches="tight", format="pdf")
    plt.close(fig)
    print(f"Saved: {path}")


def build_variant_tables(df: pd.DataFrame, out_dir: Path) -> None:
    """Create UMDA variant comparison tables and a LaTeX table file.

    Builds and saves:
      - Mean over all runs.
      - Mean of per-instance best values across seeds.
      - Global best values.
    """
    # Mean over all runs.
    mean_df = (
        df.groupby(["init_strategy", "representation"], as_index=False)[list(METRIC_SPECS.keys())]
        .mean()
        .sort_values(["init_strategy", "representation"])
    )

    # "Best among 20 seeds per problem, then averaged over 100 problems".
    inst_best_rows = []
    for metric, spec in METRIC_SPECS.items():
        agg_fn = "min" if spec["sense"] == "min" else "max"
        block = (
            df.groupby(["init_strategy", "representation", "instance"], as_index=False)[metric]
            .agg(agg_fn)
            .groupby(["init_strategy", "representation"], as_index=False)[metric]
            .mean()
        )
        inst_best_rows.append(block.set_index(["init_strategy", "representation"]))
    inst_best_df = pd.concat(inst_best_rows, axis=1).reset_index()

    # Global best over all runs.
    best_df = (
        df.groupby(["init_strategy", "representation"], as_index=False)[list(METRIC_SPECS.keys())]
        .agg(
            {
                "METRIC_NED": "min",
                "METRIC_DIST": "min",
                "METRIC_BOLTZMANN": "max",
            }
        )
        .sort_values(["init_strategy", "representation"])
    )

    mean_df.to_csv(out_dir / "umda_variant_mean_over_runs.csv", index=False)
    inst_best_df.to_csv(out_dir / "umda_variant_mean_instance_best.csv", index=False)
    best_df.to_csv(out_dir / "umda_variant_global_best.csv", index=False)

    n_instances = df["instance"].nunique() if "instance" in df.columns else "N/A"
    n_seeds = df["seed"].nunique() if "seed" in df.columns else "N/A"

    latex = [
        "\\begin{table}[t!]",
        "\\centering",
        "\\footnotesize",
        "\\caption{UMDA variant comparison. "
        f"Input summary: {n_instances} instances and {n_seeds} seeds. "
        "Mean over all runs, mean of per-instance best across seeds, and global best.}",
        "\\label{tab:umda_variant_comparison}",
        "\\setlength{\\tabcolsep}{1.6ex}",
        "\\begin{tabular}{ll|ccc|ccc|ccc}",
        "\\toprule",
        "\\multirow{2}{*}{Init} & \\multirow{2}{*}{Rep} "
        "& \\multicolumn{3}{c|}{Mean over runs} "
        "& \\multicolumn{3}{c|}{Mean per-instance best (seeds)} "
        "& \\multicolumn{3}{c}{Global best} \\\\",
        "& & NED $\\downarrow$ & DIST $\\downarrow$ & BOLTZ $\\uparrow$ "
        "& NED $\\downarrow$ & DIST $\\downarrow$ & BOLTZ $\\uparrow$ "
        "& NED $\\downarrow$ & DIST $\\downarrow$ & BOLTZ $\\uparrow$ \\\\",
        "\\midrule",
    ]

    mean_lu = mean_df.set_index(["init_strategy", "representation"])
    inst_lu = inst_best_df.set_index(["init_strategy", "representation"])
    best_lu = best_df.set_index(["init_strategy", "representation"])

    keys = sorted(mean_lu.index.tolist())
    for init_strategy, representation in keys:
        m = mean_lu.loc[(init_strategy, representation)]
        i = inst_lu.loc[(init_strategy, representation)]
        b = best_lu.loc[(init_strategy, representation)]
        latex.append(
            f"{init_strategy} & {representation} & "
            f"{m['METRIC_NED']:.6f} & {m['METRIC_DIST']:.3f} & {m['METRIC_BOLTZMANN']:.6f} & "
            f"{i['METRIC_NED']:.6f} & {i['METRIC_DIST']:.3f} & {i['METRIC_BOLTZMANN']:.6f} & "
            f"{b['METRIC_NED']:.6f} & {b['METRIC_DIST']:.3f} & {b['METRIC_BOLTZMANN']:.6f} \\\\"
        )

    latex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    tex_path = out_dir / "umda_variant_tables.tex"
    tex_path.write_text("\n".join(latex) + "\n", encoding="utf-8")
    print(f"Saved: {tex_path}")

    inst_best_tex = [
        "\\begin{table}[t!]",
        "\\centering",
        "\\footnotesize",
        "\\caption{Mean of per-instance best values across seeds (with $\\log(\\mathrm{NED})$).}",
        "\\label{tab:umda_variant_mean_instance_best}",
        "\\setlength{\\tabcolsep}{1.6ex}",
        "\\begin{tabular}{llccc}",
        "\\toprule",
        "Init & Rep & $\\log(\\mathrm{NED})$ $\\downarrow$ & DIST $\\downarrow$ & BOLTZ $\\uparrow$ \\\\",
        "\\midrule",
    ]

    clamped_ned_count = 0
    for init_strategy, representation in sorted(inst_lu.index.tolist()):
        row = inst_lu.loc[(init_strategy, representation)]
        ned_raw = float(row["METRIC_NED"])
        if ned_raw <= MIN_NED_FOR_LOG:
            clamped_ned_count += 1
        ned_log = np.log(max(ned_raw, MIN_NED_FOR_LOG))
        inst_best_tex.append(
            f"{init_strategy} & {representation} & "
            f"{ned_log:.4f} & {float(row['METRIC_DIST']):.4f} & {float(row['METRIC_BOLTZMANN']):.4f} \\\\"
        )

    inst_best_tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    inst_best_tex_path = out_dir / "umda_variant_mean_instance_best.tex"
    inst_best_tex_path.write_text("\n".join(inst_best_tex) + "\n", encoding="utf-8")
    print(f"Saved: {inst_best_tex_path}")
    if clamped_ned_count:
        print(
            f"[WARN] Clamped {clamped_ned_count} non-positive/small NED values to "
            f"{MIN_NED_FOR_LOG} before log transformation."
        )


def build_avg_solved_instances_table(df: pd.DataFrame, out_dir: Path) -> None:
    """Create table with average number of solved instances by component combination."""
    component_candidates = [
        "algorithm",
        "representation",
        "init_strategy",
        "alpha",
        "truncation",
        "elitism",
        "pop_size",
        "n_gen",
    ]
    components = [c for c in component_candidates if c in df.columns]
    if not components:
        raise ValueError("No algorithm component columns found to build solved-instances table.")
    if "seed" not in df.columns:
        raise ValueError("Column 'seed' is required to compute average solved instances.")

    solved_mask = (
        df["status"].astype(str).str.strip().str.lower().eq("solved")
        if "status" in df.columns
        else df["METRIC_DIST"].eq(0)
    )

    solved_counts = (
        df.loc[solved_mask]
        .groupby(components + ["seed"], as_index=False)["instance"]
        .nunique()
        .rename(columns={"instance": "instances_solved"})
    )

    all_component_seed_pairs = df[components + ["seed"]].drop_duplicates()
    solved_counts = all_component_seed_pairs.merge(
        solved_counts, on=components + ["seed"], how="left"
    )
    solved_counts["instances_solved"] = solved_counts["instances_solved"].fillna(0)

    avg_solved = (
        solved_counts.groupby(components, as_index=False)["instances_solved"]
        .mean()
        .rename(columns={"instances_solved": "avg_instances_solved"})
        .sort_values(components)
    )
    avg_solved.to_csv(out_dir / "umda_component_avg_instances_solved.csv", index=False)

    latex_columns = components + ["avg_instances_solved"]
    col_spec = "l" * len(components) + "r"
    table = [
        "\\begin{table}[t!]",
        "\\centering",
        "\\footnotesize",
        "\\caption{Average number of solved instances by algorithm-component combination.}",
        "\\label{tab:umda_component_avg_instances_solved}",
        "\\begin{tabular}{" + col_spec + "}",
        "\\toprule",
        " & ".join([c.replace("_", "\\_") for c in components] + ["avg solved"]) + " \\\\",
        "\\midrule",
    ]

    for _, row in avg_solved.iterrows():
        values = []
        int_like_cols = {"elitism", "pop_size", "n_gen"}
        for c in components:
            v = row[c]
            if c in int_like_cols and pd.notna(v):
                values.append(str(int(round(float(v)))))
            elif isinstance(v, (float, np.floating)):
                values.append(f"{float(v):.4f}")
            else:
                values.append(str(v))
        values.append(f"{float(row['avg_instances_solved']):.4f}")
        table.append(" & ".join(values) + " \\\\")

    table.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    table_path = out_dir / "umda_component_avg_instances_solved.tex"
    table_path.write_text("\n".join(table) + "\n", encoding="utf-8")
    print(f"Saved: {table_path}")


def _add_instance_size_column(df: pd.DataFrame) -> pd.DataFrame:
    """Add `instance_size` (number of nucleotides) using best sequence length when available."""
    out = df.copy()
    if "instance_size" in out.columns:
        out["instance_size"] = pd.to_numeric(out["instance_size"], errors="coerce")
        if out["instance_size"].notna().all():
            return out

    if "best_sequence" not in out.columns:
        raise ValueError(
            "Cannot infer instance size: expected either 'instance_size' or 'best_sequence' column."
        )

    valid = out["best_sequence"].notna()
    if not valid.any():
        raise ValueError(
            "Cannot infer instance size: column 'best_sequence' has no non-null values."
        )

    out["instance_size"] = np.nan
    out.loc[valid, "instance_size"] = out.loc[valid, "best_sequence"].astype(str).str.len()

    if out["instance_size"].isna().any():
        per_instance_nunique = out.loc[valid].groupby("instance")["instance_size"].nunique()
        inconsistent_instances = per_instance_nunique[per_instance_nunique > 1]
        if not inconsistent_instances.empty:
            print(
                f"[WARN] Found inconsistent best-sequence lengths for "
                f"{len(inconsistent_instances)} instances; using first observed length."
            )
        per_instance_size = out.loc[valid].groupby("instance")["instance_size"].first()
        out["instance_size"] = out["instance_size"].fillna(out["instance"].map(per_instance_size))

    if out["instance_size"].isna().any():
        raise ValueError(
            "Could not infer instance size for all rows from best-sequence lengths."
        )

    out["instance_size"] = pd.to_numeric(out["instance_size"], errors="coerce")
    return out


def plot_metric_distributions(df: pd.DataFrame, out_dir: Path) -> None:
    """Generate metric boxplots, violin plots, and a pair-correlation plot."""
    plot_df = df.copy()
    plot_df["Variant"] = plot_df["representation"] + " | " + plot_df["init_strategy"]
    variant_order = sorted(plot_df["Variant"].unique())

    for metric, spec in METRIC_SPECS.items():
        label = spec["label"]

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.boxplot(
            data=plot_df,
            x="init_strategy",
            y=metric,
            hue="representation",
            ax=ax,
        )
        ax.set_xlabel("Initialization strategy")
        ax.set_ylabel(label)
        ax.tick_params(axis="x", labelrotation=20)
        save_figure(fig, out_dir / f"boxplot_{metric.lower()}.pdf")

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.violinplot(
            data=plot_df,
            x="init_strategy",
            y=metric,
            hue="representation",
            ax=ax,
            inner="quartile",
            cut=0,
        )
        ax.set_xlabel("Initialization strategy")
        ax.set_ylabel(label)
        ax.tick_params(axis="x", labelrotation=20)
        save_figure(fig, out_dir / f"violin_{metric.lower()}.pdf")

    # Pair-correlation graph across the 3 metrics.
    g = sns.pairplot(
        plot_df,
        vars=list(METRIC_SPECS.keys()),
        hue="Variant",
        hue_order=variant_order,
        diag_kind="kde",
        corner=False,
        plot_kws={"alpha": 0.6, "s": 18},
    )
    pairplot_path = out_dir / "pairplot_metrics.pdf"
    g.savefig(pairplot_path, bbox_inches="tight", format="pdf", dpi=300)
    plt.close(g.fig)
    print(f"Saved: {pairplot_path}")


def plot_instance_size_relationships(df: pd.DataFrame, out_dir: Path) -> None:
    """Visualize relationship between instance size and each metric."""
    plot_df = _add_instance_size_column(df)
    plot_df = plot_df.dropna(subset=["instance_size"])

    for metric, spec in METRIC_SPECS.items():
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.scatterplot(
            data=plot_df,
            x="instance_size",
            y=metric,
            hue="representation",
            style="init_strategy",
            alpha=0.55,
            ax=ax,
        )
        mean_df = (
            plot_df.groupby(["instance_size", "init_strategy", "representation"], as_index=False)[
                metric
            ]
            .mean()
            .sort_values("instance_size")
        )
        sns.lineplot(
            data=mean_df,
            x="instance_size",
            y=metric,
            hue="representation",
            style="init_strategy",
            legend=False,
            ax=ax,
        )
        ax.set_xlabel("Instance size (number of nucleotides)")
        ax.set_ylabel(spec["label"])
        save_figure(fig, out_dir / f"instance_size_vs_{metric.lower()}.pdf")


def plot_time_and_best_generation_violins(df: pd.DataFrame, out_dir: Path) -> None:
    """Generate violin plots for computation time and best-generation index."""
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.violinplot(
        data=df,
        x="init_strategy",
        y="time_seconds",
        hue="representation",
        ax=ax,
        inner="quartile",
        cut=0,
    )
    ax.set_xlabel("Initialization strategy")
    ax.set_ylabel("Computation time (s)")
    ax.tick_params(axis="x", labelrotation=20)
    save_figure(fig, out_dir / "violin_time_seconds.pdf")

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.violinplot(
        data=df,
        x="init_strategy",
        y="best_generation",
        hue="representation",
        ax=ax,
        inner="quartile",
        cut=0,
    )
    ax.set_xlabel("Initialization strategy")
    ax.set_ylabel("Generation of best result")
    ax.tick_params(axis="x", labelrotation=20)
    save_figure(fig, out_dir / "violin_best_generation.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate UMDA variant comparison plots and LaTeX tables."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("UMDA_results.csv"),
        help="Input CSV path (default: UMDA_results.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/umda_analysis"),
        help="Directory to write tables and figures (default: results/umda_analysis).",
    )
    args = parser.parse_args()

    csv_path = args.input.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {
        "representation",
        "init_strategy",
        "instance",
        "time_seconds",
        "best_generation",
        *METRIC_SPECS.keys(),
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in input CSV: {sorted(missing)}")

    setup_plot_style()
    build_variant_tables(df, out_dir)
    build_avg_solved_instances_table(df, out_dir)
    plot_metric_distributions(df, out_dir)
    plot_instance_size_relationships(df, out_dir)
    plot_time_and_best_generation_violins(df, out_dir)


if __name__ == "__main__":
    main()
