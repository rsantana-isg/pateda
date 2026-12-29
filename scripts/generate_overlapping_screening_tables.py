#!/usr/bin/env python3
"""
Generate LaTeX tables for the Overlapping Trap5 JT Scaffold Screening Study.

Generates:
1. docs/table_overlapping_f1_beta10.tex: F1 score (mean ± std) across all n and m in {5, 20, 50} for beta=1.0.
2. docs/table_overlapping_rec_prec.tex: Recall and Precision breakdown at m=20 and m=50 for n=41 and n=101.
3. docs/table_overlapping_computational_time.tex: Execution times (ms) across n for all 5 algorithms.
4. docs/table_overlapping_beta_comparison.tex: Impact of Boltzmann beta in {0.5, 1.0, 1.5} for n=101.
5. docs/table_overlapping_and_vs_or.tex: Impact of symmetrization (AND vs OR).
"""

import os
import pandas as pd


def generate_table_f1_beta10(df: pd.DataFrame, out_path: str):
    """Generate Table 1: F1 score across all n for m in {5, 20, 50} at beta=1.0."""
    sub = df[df["beta"] == 1.0]
    n_vals = [21, 41, 61, 81, 101]
    m_vals = [5, 20, 50]

    methods = [
        ("JT_Standard_k8", "JT Baseline ($k=8$)"),
        ("JT_Screen_Random", "JT Screen Random ($r=4$)"),
        ("JT_Screen_GTest", "JT Screen G-Test"),
        ("JT_Screen_MinLink", "JT Screen MinLink (Clique)"),
        ("Affinity_Prop", "Affinity Propagation (Ref.)"),
    ]

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{Structure Learning $F_1$ Score ($\text{mean} \pm \text{std}$) on Overlapping Trap-5 under Boltzmann Weighting ($\beta = 1.0$) across problem dimensions $n \in \{21, 41, 61, 81, 101\}$ and repeat counts $m \in \{5, 20, 50\}$. JT screening methods use mutual reciprocity (AND-rule).}")
    lines.append(r"\label{tab:overlapping_f1_beta10}")
    lines.append(r"\begin{tabular}{llrccccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Dimension} & \textbf{Method} & $m=5$ & $m=20$ & $m=50$ \\")
    lines.append(r" & & ($N = 10n$) & ($N = 40n$) & ($N = 100n$) \\")
    lines.append(r"\midrule")

    for n in n_vals:
        n_blocks = (n - 1) // 4
        lines.append(rf"\multirow{{{len(methods)}}}{{*}}{{$n = {n}$ ({n_blocks} blk)}}")
        for m_key, m_name in methods:
            row_vals = []
            for m in m_vals:
                cell = sub[(sub["n"] == n) & (sub["m"] == m)]
                if len(cell) > 0:
                    mean_val = cell[f"{m_key}_f1_mean"].values[0]
                    std_val = cell[f"{m_key}_f1_std"].values[0]
                    row_vals.append(f"${mean_val:.3f} \\pm {std_val:.3f}$")
                else:
                    row_vals.append("--")
            vals_str = " & ".join(row_vals)
            lines.append(rf" & {m_name} & {vals_str} \\")
        if n != n_vals[-1]:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")

    content = "\n".join(lines) + "\n"
    with open(out_path, "w") as f:
        f.write(content)
    print(f"Saved: {out_path}")


def generate_table_rec_prec(df: pd.DataFrame, out_path: str):
    """Generate Table 2: Recall and Precision breakdown at m=20 and m=50 for n=41 and n=101 (beta=1.0)."""
    sub = df[df["beta"] == 1.0]
    dims = [41, 101]
    m_vals = [20, 50]

    methods = [
        ("JT_Standard_k8", "JT Baseline ($k=8$)"),
        ("JT_Screen_Random", "JT Screen Random ($r=4$)"),
        ("JT_Screen_GTest", "JT Screen G-Test"),
        ("JT_Screen_MinLink", "JT Screen MinLink"),
        ("Affinity_Prop", "Affinity Propagation"),
    ]

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{Decomposition of Recall, Precision, and $F_1$ Score on Overlapping Trap-5 for $n \in \{41, 101\}$ at $m=20$ and $m=50$ ($\beta = 1.0$). Disjoint clustering (Affinity Propagation) suffers severe recall truncation due to single-cluster partition of boundary variables, whereas post-selection screening retains high recall and precision.}")
    lines.append(r"\label{tab:overlapping_rec_prec}")
    lines.append(r"\begin{tabular}{ll ccc ccc}")
    lines.append(r"\toprule")
    lines.append(r"\multirow{2}{*}{\textbf{Dim.}} & \multirow{2}{*}{\textbf{Method}} & \multicolumn{3}{c}{\textbf{$m = 20$ ($N = 40n$)}} & \multicolumn{3}{c}{\textbf{$m = 50$ ($N = 100n$)}} \\")
    lines.append(r"\cmidrule(lr){3-5} \cmidrule(lr){6-8}")
    lines.append(r" & & \textbf{Recall} & \textbf{Precision} & \textbf{$F_1$} & \textbf{Recall} & \textbf{Precision} & \textbf{$F_1$} \\")
    lines.append(r"\midrule")

    for n in dims:
        lines.append(rf"\multirow{{{len(methods)}}}{{*}}{{$n = {n}$}}")
        for m_key, m_name in methods:
            c20 = sub[(sub["n"] == n) & (sub["m"] == 20)]
            c50 = sub[(sub["n"] == n) & (sub["m"] == 50)]

            r20 = c20[f"{m_key}_rec_mean"].values[0] if len(c20) > 0 else 0
            p20 = c20[f"{m_key}_prec_mean"].values[0] if len(c20) > 0 else 0
            f20 = c20[f"{m_key}_f1_mean"].values[0] if len(c20) > 0 else 0

            r50 = c50[f"{m_key}_rec_mean"].values[0] if len(c50) > 0 else 0
            p50 = c50[f"{m_key}_prec_mean"].values[0] if len(c50) > 0 else 0
            f50 = c50[f"{m_key}_f1_mean"].values[0] if len(c50) > 0 else 0

            lines.append(
                rf" & {m_name} & {r20:.3f} & {p20:.3f} & \textbf{{{f20:.3f}}} & "
                rf"{r50:.3f} & {p50:.3f} & \textbf{{{f50:.3f}}} \\"
            )
        if n != dims[-1]:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")

    content = "\n".join(lines) + "\n"
    with open(out_path, "w") as f:
        f.write(content)
    print(f"Saved: {out_path}")


def generate_table_computational_time(df: pd.DataFrame, out_path: str):
    """Generate Table 3: Execution times (ms) across all n for each algorithm."""
    # Compute over raw runs or m=50 runs
    sub = df[(df["beta"] == 1.0) & (df["m"] == 50)].sort_values("n")
    n_vals = [21, 41, 61, 81, 101]

    methods = [
        ("time_JT_Standard_k8", "JT Baseline ($k=8$)"),
        ("time_JT_Screen_Random", "JT Screen Random ($r=4$)"),
        ("time_JT_Screen_GTest", "JT Screen G-Test"),
        ("time_JT_Screen_MinLink", "JT Screen MinLink"),
        ("time_Affinity_Prop", "Affinity Propagation"),
    ]

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{Computational Execution Time ($\text{mean} \pm \text{std}$ in milliseconds) per Trial on Overlapping Trap-5 at $m=50$ ($N = 100n$) across problem dimensions $n \in \{21, \dots, 101\}$. All post-selection screening methods execute in under 32~ms even at $n=101$, with G-test requiring under 2.5~ms.}")
    lines.append(r"\label{tab:overlapping_computational_time}")
    lines.append(r"\begin{tabular}{l ccccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Algorithm} & $n = 21$ & $n = 41$ & $n = 61$ & $n = 81$ & $n = 101$ \\")
    lines.append(r"\midrule")

    for col, name in methods:
        row_vals = []
        for n in n_vals:
            cell = sub[sub["n"] == n]
            if len(cell) > 0:
                mean_ms = cell[f"{col}_mean"].values[0] * 1000.0
                std_ms = cell[f"{col}_std"].values[0] * 1000.0
                row_vals.append(f"${mean_ms:.2f} \\pm {std_ms:.2f}$")
            else:
                row_vals.append("--")
        vals_str = " & ".join(row_vals)
        lines.append(rf"{name} & {vals_str} \\")

    lines.append(r"\midrule")
    # Add MI computation time
    mi_vals = []
    for n in n_vals:
        cell = sub[sub["n"] == n]
        if len(cell) > 0:
            mean_ms = cell["time_mi_mean"].values[0] * 1000.0
            std_ms = cell["time_mi_std"].values[0] * 1000.0
            mi_vals.append(f"${mean_ms:.2f} \\pm {std_ms:.2f}$")
        else:
            mi_vals.append("--")
    lines.append(rf"MI Matrix Computation & {' & '.join(mi_vals)} \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")

    content = "\n".join(lines) + "\n"
    with open(out_path, "w") as f:
        f.write(content)
    print(f"Saved: {out_path}")


def generate_table_beta_comparison(df: pd.DataFrame, out_path: str):
    """Generate Table 4: Impact of Boltzmann beta in {0.5, 1.0, 1.5} for n=101 at m=50."""
    sub = df[(df["n"] == 101) & (df["m"] == 50)].sort_values("beta")
    betas = [0.5, 1.0, 1.5]

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{Effect of Boltzmann Selection Temperature $\beta \in \{0.5, 1.0, 1.5\}$ on Signal-to-Noise Ratio (SNR), Attractor Probabilities, and Structure Learning $F_1$ Score for $n=101$ Overlapping Trap-5 ($m=50, N=10{,}100$).}")
    lines.append(r"\label{tab:overlapping_beta_comparison}")
    lines.append(r"\begin{tabular}{l ccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Metric / Algorithm} & $\beta = 0.5$ & $\beta = 1.0$ & $\beta = 1.5$ \\")
    lines.append(r"\midrule")

    # Environmental metrics
    snr_vals = [f"${sub[sub['beta']==b]['snr_mean'].values[0]:.2f}$" for b in betas]
    intra_vals = [f"${sub[sub['beta']==b]['intra_mi_mean_mean'].values[0]:.4f}$" for b in betas]
    inter_vals = [f"${sub[sub['beta']==b]['inter_mi_mean_mean'].values[0]:.4f}$" for b in betas]
    p0_vals = [f"${sub[sub['beta']==b]['p00000_mean_mean'].values[0]*100:.1f}\\%$" for b in betas]
    p1_vals = [f"${sub[sub['beta']==b]['p11111_mean_mean'].values[0]*100:.1f}\\%$" for b in betas]

    lines.append(rf"Signal-to-Noise Ratio (SNR) & {' & '.join(snr_vals)} \\")
    lines.append(rf"Intra-Block Mean MI (Signal) & {' & '.join(intra_vals)} \\")
    lines.append(rf"Inter-Block Mean MI (Noise) & {' & '.join(inter_vals)} \\")
    lines.append(rf"Mean $P(\mathbf{0}_5)$ (Deceptive Basin) & {' & '.join(p0_vals)} \\")
    lines.append(rf"Mean $P(\mathbf{1}_5)$ (Global Basin) & {' & '.join(p1_vals)} \\")
    lines.append(r"\midrule")

    # Algorithm F1
    methods = [
        ("JT_Standard_k8", "JT Baseline ($k=8$)"),
        ("JT_Screen_Random", "JT Screen Random ($r=4$)"),
        ("JT_Screen_GTest", "JT Screen G-Test"),
        ("JT_Screen_MinLink", "JT Screen MinLink"),
        ("Affinity_Prop", "Affinity Propagation (Ref.)"),
    ]

    for m_key, m_name in methods:
        f1_vals = []
        for b in betas:
            mean_v = sub[sub['beta']==b][f"{m_key}_f1_mean"].values[0]
            std_v = sub[sub['beta']==b][f"{m_key}_f1_std"].values[0]
            f1_vals.append(f"${mean_v:.3f} \\pm {std_v:.3f}$")
        lines.append(rf"{m_name} & {' & '.join(f1_vals)} \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")

    content = "\n".join(lines) + "\n"
    with open(out_path, "w") as f:
        f.write(content)
    print(f"Saved: {out_path}")


def generate_table_and_vs_or(df: pd.DataFrame, out_path: str):
    """Generate Table 5: AND vs OR symmetrization contrast across dimensions at m=50, beta=1.0."""
    sub = df[(df["beta"] == 1.0) & (df["m"] == 50)].sort_values("n")
    n_vals = [21, 41, 61, 81, 101]

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{Mutual Reciprocity (AND-rule) versus Union (OR-rule) Symmetrization on Overlapping Trap-5 ($m=50, \beta=1.0$). Mutual reciprocity consistently yields higher precision and $F_1$ across all problem scales.}")
    lines.append(r"\label{tab:overlapping_and_vs_or}")
    lines.append(r"\begin{tabular}{ll ccccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Screening Method} & \textbf{Rule} & $n = 21$ & $n = 41$ & $n = 61$ & $n = 81$ & $n = 101$ \\")
    lines.append(r"\midrule")

    screen_methods = [
        ("JT_Screen_Random", "JT Screen Random ($r=4$)"),
        ("JT_Screen_GTest", "JT Screen G-Test"),
        ("JT_Screen_MinLink", "JT Screen MinLink"),
    ]

    for m_key, m_name in screen_methods:
        lines.append(rf"\multirow{{2}}{{*}}{{{m_name}}}")
        and_vals = [f"${sub[sub['n']==n][f'{m_key}_f1_mean'].values[0]:.3f}$" for n in n_vals]
        or_vals = [f"${sub[sub['n']==n][f'{m_key}_OR_f1_mean'].values[0]:.3f}$" for n in n_vals]
        lines.append(rf" & AND (Reciprocity) & {' & '.join(and_vals)} \\")
        lines.append(rf" & OR (Union) & {' & '.join(or_vals)} \\")
        if m_key != screen_methods[-1][0]:
            lines.append(r"\cmidrule(lr){2-7}")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")

    content = "\n".join(lines) + "\n"
    with open(out_path, "w") as f:
        f.write(content)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    summary_path = "results/overlapping_trap5_jt_screening_study/summary_results.csv"
    docs_dir = "docs"
    os.makedirs(docs_dir, exist_ok=True)
    df = pd.read_csv(summary_path)

    print("Generating LaTeX tables for Overlapping Trap5 Study...")
    generate_table_f1_beta10(df, os.path.join(docs_dir, "table_overlapping_f1_beta10.tex"))
    generate_table_rec_prec(df, os.path.join(docs_dir, "table_overlapping_rec_prec.tex"))
    generate_table_computational_time(df, os.path.join(docs_dir, "table_overlapping_computational_time.tex"))
    generate_table_beta_comparison(df, os.path.join(docs_dir, "table_overlapping_beta_comparison.tex"))
    generate_table_and_vs_or(df, os.path.join(docs_dir, "table_overlapping_and_vs_or.tex"))
    print("All LaTeX tables successfully generated!")
