#!/usr/bin/env python3
"""Generate publication figures, statistical tests, and LaTeX tables for the Exhaustive Adaptive Boltzmann Report.

Handles multi-dimensional evaluation: dim=16 and dim=64 across all 25 PBO functions.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
REP_DIR = os.path.join(_ROOT, "results", "pbo_adaptive_beta_exhaustive_report")
TAB_DIR = os.path.join(REP_DIR, "tables")
FIG_DIR = os.path.join(REP_DIR, "figures")
os.makedirs(TAB_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
})

FN_NAMES = {
    1: "OneMax", 2: "LeadingOnes", 3: "Linear", 4: "OneMaxDummy1", 5: "OneMaxDummy2",
    6: "OneMaxNeutrality", 7: "OneMaxEpistasis", 8: "OneMaxRuggedness1", 9: "OneMaxRuggedness2",
    10: "OneMaxRuggedness3", 11: "LeadingOnesDummy1", 12: "LeadingOnesDummy2",
    13: "LeadingOnesNeutrality", 14: "LeadingOnesEpistasis", 15: "LeadingOnesRuggedness1",
    16: "LeadingOnesRuggedness2", 17: "LeadingOnesRuggedness3", 18: "LABS", 19: "IsingRing",
    20: "IsingTorus", 21: "IsingTriangular", 22: "MIS", 23: "NQueens", 24: "ConcatenatedTrap",
    25: "LeadingOnesTrailingZeros"
}

FN_CLASSES = {
    1: "OneMax-like", 4: "OneMax-like", 5: "OneMax-like", 6: "OneMax-like",
    2: "LeadingOnes-like", 3: "Linear", 11: "LeadingOnes-like", 12: "LeadingOnes-like",
    13: "LeadingOnes-like", 25: "LeadingOnes-like",
    7: "Epistatic", 14: "Epistatic",
    8: "Rugged", 9: "Rugged", 10: "Rugged", 15: "Rugged", 16: "Rugged", 17: "Rugged",
    18: "LABS", 19: "Ising/Graph", 20: "Ising/Graph", 21: "Ising/Graph", 22: "Ising/Graph",
    23: "Constraint", 24: "Deceptive"
}


def run_statistical_tests(cell_df, dim=64):
    """Computes paired Wilcoxon signed-rank tests across the 25 functions for a given dimension."""
    sub = cell_df[cell_df["dim"] == dim]
    p = sub.pivot_table(index="fid", columns=["variant", "scale"], values="success_rate")
    
    comparisons = [
        ("Single Scaffold ESS (S3) vs Static Scaffold", ("scaffold_ess", "N=10n"), ("static_scaffold_b2", "N=10n")),
        ("Single Scaffold ESS (S3) vs Static Scaffold", ("scaffold_ess", "N=50n"), ("static_scaffold_b2", "N=50n")),
        ("Single Scaffold VFS (S2) vs Static Scaffold", ("scaffold_vfs", "N=10n"), ("static_scaffold_b2", "N=10n")),
        ("Single Scaffold VFS (S2) vs Static Scaffold", ("scaffold_vfs", "N=50n"), ("static_scaffold_b2", "N=50n")),
        ("Single Scaffold FPS (S1) vs Static Scaffold", ("scaffold_fps", "N=10n"), ("static_scaffold_b2", "N=10n")),
        ("Single Scaffold Dual (S4) vs Static Scaffold", ("scaffold_dual", "N=10n"), ("static_scaffold_b2", "N=10n")),
        ("Single Scaffold RTR (S5) vs Static Scaffold", ("scaffold_rtr", "N=10n"), ("static_scaffold_b2", "N=10n")),
        ("TriScaffold T7 vs Base TriScaffold T1", ("tri_scaf_t7", "N=10n"), ("tri_scaf_base", "N=10n")),
        ("TriScaffold T7 vs Base TriScaffold T1", ("tri_scaf_t7", "N=50n"), ("tri_scaf_base", "N=50n")),
        ("TriScaffold T7 vs Static TriModel", ("tri_scaf_t7", "N=10n"), ("static_trimodel_b2", "N=10n")),
        ("TriScaffold T7 vs Static TriModel", ("tri_scaf_t7", "N=50n"), ("static_trimodel_b2", "N=50n")),
        ("TriScaffold T2-Shared vs T2-Spec", ("tri_scaf_s4_shared", "N=10n"), ("tri_scaf_s4_spec", "N=10n")),
        ("TriScaffold T3-Local vs T3-Window", ("tri_scaf_s5_local", "N=10n"), ("tri_scaf_s5_window", "N=10n")),
    ]
    
    rows = []
    pvals = []
    for comp_name, k1, k2 in comparisons:
        if k1 not in p.columns or k2 not in p.columns:
            continue
        v1 = p[k1].values
        v2 = p[k2].values
        diff = v1 - v2
        mean_diff = np.mean(diff)
        try:
            stat, pval = stats.wilcoxon(v1, v2)
        except Exception:
            stat, pval = np.nan, 1.0
        pvals.append(pval)
        rows.append({
            "comparison": comp_name,
            "scale": k1[1],
            "mean_v1": np.mean(v1),
            "mean_v2": np.mean(v2),
            "diff": mean_diff,
            "stat": stat,
            "raw_pval": pval,
        })
        
    order = np.argsort(pvals)
    m = len(pvals)
    holm_pvals = [0.0] * m
    for rank, idx in enumerate(order):
        holm = pvals[idx] * (m - rank)
        holm_pvals[idx] = min(1.0, max(holm, holm_pvals[order[rank-1]] if rank > 0 else 0.0))
        
    for i, h in enumerate(holm_pvals):
        rows[i]["holm_pval"] = h
        
    df_stat = pd.DataFrame(rows)
    suffix = "" if dim == 64 else f"_dim{dim}"
    df_stat.to_csv(os.path.join(TAB_DIR, f"statistical_contrasts{suffix}.csv"), index=False)
    
    tex_rows = []
    for _, r in df_stat.iterrows():
        p_str = "<0.001" if r["raw_pval"] < 0.001 else f"{r['raw_pval']:.3f}"
        hp_str = "<0.001" if r["holm_pval"] < 0.001 else f"{r['holm_pval']:.3f}"
        sig = r"\textbf{*}" if r["holm_pval"] < 0.05 else ""
        diff_str = f"{r['diff']:+.3f}"
        tex_rows.append(
            f"{r['comparison']} & {r['scale']} & {r['mean_v1']:.3f} & {r['mean_v2']:.3f} & "
            f"{diff_str} & {p_str} & {hp_str} {sig} \\\\"
        )
        
    tex_out = r"""\begin{table}[htbp]
\centering
\small
\setlength{\tabcolsep}{6pt}
\begin{tabular}{llccccc}
\toprule
Contrast & Scale & $\mu_1$ & $\mu_2$ & Difference & Raw $p$ & Holm $p$ \\
\midrule
""" + "\n".join(tex_rows) + r"""
\bottomrule
\end{tabular}
\caption{Paired Wilcoxon signed-rank tests across the 25 PBO functions ($n=""" + str(dim) + r"""$). Asterisks indicate statistical significance at $\alpha=0.05$ after Holm correction.}
\label{tab:statistical_contrasts""" + suffix + r"""}
\end{table}
"""
    with open(os.path.join(TAB_DIR, f"tab_statistical_contrasts{suffix}.tex"), "w") as f:
        f.write(tex_out)
    return df_stat


def generate_figures(overall_64, overall_16, scaling_df, cell_df):
    """Generates all publication plots."""
    # Figure 1: Dim 64 Overall Success Rates across Variants
    plt.figure(figsize=(10, 6))
    ov_sorted = overall_64.sort_values("mean_success_all", ascending=True)
    y_pos = np.arange(len(ov_sorted))
    colors_10 = ["#3498db" if "SingleScaffold" in f else ("#2ecc71" if "TriScaffold" in f else "#95a5a6")
                 for f in ov_sorted["family"]]
    
    plt.barh(y_pos - 0.2, ov_sorted["mean_success_N=10n"], height=0.38, color=colors_10, alpha=0.85, label="$N=10n$ (640)")
    plt.barh(y_pos + 0.2, ov_sorted["mean_success_N=50n"], height=0.38, color=colors_10, alpha=0.45, hatch="//", label="$N=50n$ (3200)")
    plt.yticks(y_pos, ov_sorted["label"])
    plt.xlabel("Mean Success Rate (25 PBO Functions, $n=64$)")
    plt.xlim(0, 1.05)
    plt.grid(axis="x", linestyle="--", alpha=0.5)
    plt.title("Success Rate Comparison Across Adaptive Boltzmann Variants ($n=64$)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_overall_success_comparison.png"), dpi=300)
    plt.savefig(os.path.join(FIG_DIR, "fig_overall_success_comparison.pdf"))
    plt.close()

    # Figure 2: Dim 16 Overall Success Rates across Variants
    if not overall_16.empty:
        plt.figure(figsize=(10, 6))
        ov16_sorted = overall_16.sort_values("mean_success_all", ascending=True)
        y_pos = np.arange(len(ov16_sorted))
        colors_16 = ["#3498db" if "SingleScaffold" in f else ("#2ecc71" if "TriScaffold" in f else "#95a5a6")
                     for f in ov16_sorted["family"]]
        
        plt.barh(y_pos - 0.2, ov16_sorted["mean_success_N=10n"], height=0.38, color=colors_16, alpha=0.85, label="$N=10n$ (160)")
        plt.barh(y_pos + 0.2, ov16_sorted["mean_success_N=50n"], height=0.38, color=colors_16, alpha=0.45, hatch="//", label="$N=50n$ (800)")
        plt.yticks(y_pos, ov16_sorted["label"])
        plt.xlabel("Mean Success Rate (25 PBO Functions, $n=16$)")
        plt.xlim(0.45, 1.05)
        plt.grid(axis="x", linestyle="--", alpha=0.5)
        plt.title("Success Rate Comparison Across Adaptive Boltzmann Variants ($n=16$)")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "fig_overall_success_dim16.png"), dpi=300)
        plt.savefig(os.path.join(FIG_DIR, "fig_overall_success_dim16.pdf"))
        plt.close()

    # Figure 3: Dimensional Scaling (n=16 vs n=64)
    if not scaling_df.empty:
        plt.figure(figsize=(10, 7))
        s_sorted = scaling_df.sort_values("mean_all_dims", ascending=True)
        y_pos = np.arange(len(s_sorted))
        
        plt.barh(y_pos - 0.2, s_sorted["mean_success_all_16"], height=0.38, color="#3498db", alpha=0.85, label="Compact Dimension ($n=16$)")
        plt.barh(y_pos + 0.2, s_sorted["mean_success_all_64"], height=0.38, color="#e67e22", alpha=0.85, label="Primary Dimension ($n=64$)")
        plt.yticks(y_pos, s_sorted["label"])
        plt.xlabel("Mean Success Rate Across Both Population Regimes")
        plt.xlim(0.40, 1.02)
        plt.grid(axis="x", linestyle="--", alpha=0.5)
        plt.title("Dimensional Scaling: Performance Comparison Between $n=16$ and $n=64$")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "fig_dim_scaling.png"), dpi=300)
        plt.savefig(os.path.join(FIG_DIR, "fig_dim_scaling.pdf"))
        plt.close()

    # Figure 4: TriScaffold Triples Ranking (dim 64)
    tri = overall_64[overall_64["family"] == "TriScaffold"].sort_values("mean_success_all", ascending=True)
    plt.figure(figsize=(9, 5))
    y_pos = np.arange(len(tri))
    plt.barh(y_pos - 0.2, tri["mean_success_N=10n"], height=0.38, color="#27ae60", alpha=0.9, label="$N=10n$")
    plt.barh(y_pos + 0.2, tri["mean_success_N=50n"], height=0.38, color="#2ecc71", alpha=0.5, hatch="..", label="$N=50n$")
    plt.yticks(y_pos, tri["label"])
    plt.xlabel("Mean Success Rate")
    plt.xlim(0.65, 1.02)
    plt.grid(axis="x", linestyle="--", alpha=0.5)
    plt.title("Ranking of the 10 TriScaffold Multi-Temperature Triples + Global Variants ($n=64$)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_triscaffold_triples_ranking.png"), dpi=300)
    plt.savefig(os.path.join(FIG_DIR, "fig_triscaffold_triples_ranking.pdf"))
    plt.close()

    # Figure 5: Category Performance Breakdown (dim 64)
    sub64 = cell_df[cell_df["dim"] == 64].copy()
    sub64["category"] = sub64["fid"].map(FN_CLASSES)
    cat_summary = sub64.groupby(["category", "variant", "scale"])["success_rate"].mean().reset_index()
    
    key_vars = ["static_scaffold_b2", "scaffold_vfs", "scaffold_ess", "tri_scaf_base", "tri_scaf_t7", "static_trimodel_b2"]
    key_labels = ["Static Scaffold (b2.0)", "Single VFS (S2)", "Single ESS (S3)", "TriScaffold T1", "TriScaffold T7", "Static TriModel"]
    cat_sub = cat_summary[cat_summary["variant"].isin(key_vars) & (cat_summary["scale"] == "N=10n")].copy()
    cats = ["OneMax-like", "LeadingOnes-like", "Rugged", "Ising/Graph", "Epistatic", "Deceptive"]
    pivot_cat = cat_sub.pivot(index="category", columns="variant", values="success_rate").reindex(cats)
    
    plt.figure(figsize=(10, 5))
    x = np.arange(len(cats))
    width = 0.14
    for i, v in enumerate(key_vars):
        if v in pivot_cat.columns:
            plt.bar(x + (i - 2.5) * width, pivot_cat[v], width=width, label=key_labels[i])
            
    plt.xticks(x, cats, rotation=15)
    plt.ylabel("Success Rate under $N=10n$ (640)")
    plt.ylim(0, 1.1)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.title("Success Rate by Problem Category under Sample-Constrained Scale ($n=64, N=10n$)")
    plt.legend(loc="upper right", ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_category_performance.png"), dpi=300)
    plt.savefig(os.path.join(FIG_DIR, "fig_category_performance.pdf"))
    plt.close()


def generate_function_matrix_table(cell_df, dim=64):
    """Generates the full 25-function performance matrix table for a given dimension."""
    key_vars = [
        "static_scaffold_b2", "scaffold_fps", "scaffold_vfs", "scaffold_ess",
        "tri_scaf_base", "tri_scaf_t7", "static_trimodel_b2"
    ]
    sub = cell_df[cell_df["dim"] == dim]
    p10 = sub[sub["scale"] == "N=10n"].pivot(index="fid", columns="variant", values="success_rate")
    p50 = sub[sub["scale"] == "N=50n"].pivot(index="fid", columns="variant", values="success_rate")
    
    tex_rows = []
    for fid in range(1, 26):
        fn_name = FN_NAMES.get(fid, f"f{fid}")
        row_vals_10 = [p10.loc[fid].get(v, np.nan) for v in key_vars]
        row_vals_50 = [p50.loc[fid].get(v, np.nan) for v in key_vars]
        
        s10_str = " & ".join(f"{v:.2f}" if not pd.isna(v) else "--" for v in row_vals_10)
        s50_str = " & ".join(f"{v:.2f}" if not pd.isna(v) else "--" for v in row_vals_50)
        tex_rows.append(f"$f_{{{fid}}}$ & {fn_name} & {s10_str} \\\\")
        
    suffix = "" if dim == 64 else f"_dim{dim}"
    pop_str = "640" if dim == 64 else "160"
    tex_out = r"""\begin{table}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{rlccccccc}
\toprule
FID & Function Name & StaticScaf & S1 (FPS) & S2 (VFS) & S3 (ESS) & T1 (Base) & T7 (Best) & TriModel \\
\midrule
""" + "\n".join(tex_rows) + r"""
\bottomrule
\end{tabular}
\caption{Function-by-function success rates under sample-constrained scale ($n=""" + str(dim) + r""", N=10n$, """ + pop_str + r""" individuals, 5 runs/cell) for key adaptive strategies, multi-temperature TriScaffolds, and baselines.}
\label{tab:function_matrix""" + suffix + r"""_n10n}
\end{table}
"""
    with open(os.path.join(TAB_DIR, f"tab_function_matrix{suffix}_n10n.tex"), "w") as f:
        f.write(tex_out)


def main():
    print("Generating statistical tests, figures, and LaTeX tables for dim=16 and dim=64...")
    cell_df = pd.read_csv(os.path.join(TAB_DIR, "cell_performance.csv"))
    overall_64 = pd.read_csv(os.path.join(TAB_DIR, "overall_summary.csv"))
    overall_16 = pd.read_csv(os.path.join(TAB_DIR, "overall_summary_dim16.csv")) if os.path.exists(os.path.join(TAB_DIR, "overall_summary_dim16.csv")) else pd.DataFrame()
    scaling_df = pd.read_csv(os.path.join(TAB_DIR, "dim_scaling_summary.csv")) if os.path.exists(os.path.join(TAB_DIR, "dim_scaling_summary.csv")) else pd.DataFrame()
    
    # Statistical contrasts
    run_statistical_tests(cell_df, dim=64)
    if not overall_16.empty:
        run_statistical_tests(cell_df, dim=16)
        
    # Publication figures
    generate_figures(overall_64, overall_16, scaling_df, cell_df)
    
    # Function matrices
    generate_function_matrix_table(cell_df, dim=64)
    if not overall_16.empty:
        generate_function_matrix_table(cell_df, dim=16)
        
    print("All report assets generated successfully.")


if __name__ == "__main__":
    main()
