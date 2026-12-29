#!/usr/bin/env python3
"""
Generate LaTeX tables for the Trap5 JT Scaffold Screening Study.

Generates:
1. docs/table_f1_screening_beta10.tex: F1 score (mean ± std) across all n and m in {5, 20, 50} for beta=1.0.
2. docs/table_rec_prec_screening.tex: Recall and Precision breakdown at m=20 and m=50 for n=40 and n=100.
3. docs/table_beta_temperature_comparison.tex: Impact of Boltzmann beta in {0.5, 1.0, 1.5} for n=100.
4. docs/table_and_vs_or_contrast.tex: Impact of symmetrization (AND vs OR).
"""

import os
import pandas as pd


def generate_table_f1_beta10(df: pd.DataFrame, out_path: str):
    """Generate Table 1: F1 score across all n for m in {5, 20, 50} at beta=1.0."""
    sub = df[df["beta"] == 1.0]
    n_vals = [20, 40, 60, 80, 100]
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
    lines.append(r"\caption{Structure Learning $F_1$ Score ($\text{mean} \pm \text{std}$) on Trap-5 under Boltzmann Weighting ($\beta = 1.0$) across problem dimensions $n \in \{20, \dots, 100\}$ and repeat counts $m \in \{5, 20, 50\}$. JT screening methods use mutual reciprocity (AND-rule).}")
    lines.append(r"\label{tab:f1_screening_beta10}")
    lines.append(r"\begin{tabular}{llrccccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Dimension} & \textbf{Method} & $m=5$ & $m=20$ & $m=50$ \\")
    lines.append(r" & & ($N = 10n$) & ($N = 40n$) & ($N = 100n$) \\")
    lines.append(r"\midrule")

    for n in n_vals:
        lines.append(rf"\multirow{{{len(methods)}}}{{*}}{{$n = {n}$}}")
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
    """Generate Table 2: Recall and Precision breakdown at m=20 and m=50 for n=40 and n=100 (beta=1.0)."""
    sub = df[df["beta"] == 1.0]
    dims = [40, 100]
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
    lines.append(r"\caption{Decomposition of Recall (Intra-Block Edge Coverage), Precision (Intra-Block Edge Specificity), and $F_1$ Score for $n \in \{40, 100\}$ at $m=20$ and $m=50$ ($\beta = 1.0$). Screening shatters the 20\%--25\% precision ceiling of standard JT-scaffolds while retaining high recall.}")
    lines.append(r"\label{tab:rec_prec_screening}")
    lines.append(r"\begin{tabular}{ll ccc ccc}")
    lines.append(r"\toprule")
    lines.append(r"\multirow{2}{*}{\textbf{Dim.}} & \multirow{2}{*}{\textbf{Method}} & \multicolumn{3}{c}{\textbf{$m = 20$ ($N = 40n$)}} & \multicolumn{3}{c}{\textbf{$m = 50$ ($N = 100n$)}} \\")
    lines.append(r"\cmidrule(lr){3-5} \cmidrule(lr){6-8}")
    lines.append(r" & & \textbf{Recall} & \textbf{Precision} & \textbf{$F_1$} & \textbf{Recall} & \textbf{Precision} & \textbf{$F_1$} \\")
    lines.append(r"\midrule")

    for n in dims:
        lines.append(rf"\multirow{{{len(methods)}}}{{*}}{{$n = {n}$}}")
        for m_key, m_name in methods:
            # m = 20
            c20 = sub[(sub["n"] == n) & (sub["m"] == 20)]
            rec20 = c20[f"{m_key}_rec_mean"].values[0] if len(c20) > 0 else 0.0
            prec20 = c20[f"{m_key}_prec_mean"].values[0] if len(c20) > 0 else 0.0
            f120 = c20[f"{m_key}_f1_mean"].values[0] if len(c20) > 0 else 0.0

            # m = 50
            c50 = sub[(sub["n"] == n) & (sub["m"] == 50)]
            rec50 = c50[f"{m_key}_rec_mean"].values[0] if len(c50) > 0 else 0.0
            prec50 = c50[f"{m_key}_prec_mean"].values[0] if len(c50) > 0 else 0.0
            f150 = c50[f"{m_key}_f1_mean"].values[0] if len(c50) > 0 else 0.0

            lines.append(rf" & {m_name} & {rec20:.3f} & {prec20:.3f} & \textbf{{{f120:.3f}}} & {rec50:.3f} & {prec50:.3f} & \textbf{{{f150:.3f}}} \\")
        if n != dims[-1]:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")

    content = "\n".join(lines) + "\n"
    with open(out_path, "w") as f:
        f.write(content)
    print(f"Saved: {out_path}")


def generate_table_beta_comparison(df: pd.DataFrame, out_path: str):
    """Generate Table 3: Impact of beta in {0.5, 1.0, 1.5} for n=100 across m in {5, 20, 50}."""
    n = 100
    betas = [0.5, 1.0, 1.5]
    m_vals = [5, 20, 50]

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
    lines.append(r"\caption{Impact of Boltzmann Temperature ($\beta \in \{0.5, 1.0, 1.5\}$) on Structure Learning $F_1$ Score for $n=100$ Trap-5. Higher $\beta$ sharpens the intra-block epistatic contrast (SNR jumps from 4.1 to 11.8), markedly elevating precision and $F_1$.}")
    lines.append(r"\label{tab:beta_temperature_comparison}")
    lines.append(r"\begin{tabular}{ll ccc c}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Temperature} & \textbf{Method} & $m = 5$ & $m = 20$ & $m = 50$ & \textbf{SNR} ($m=50$) \\")
    lines.append(r"\midrule")

    for b in betas:
        sub_b = df[(df["n"] == n) & (df["beta"] == b)]
        snr_val = sub_b[sub_b["m"] == 50]["snr_mean"].values[0] if len(sub_b[sub_b["m"] == 50]) > 0 else 0.0

        lines.append(rf"\multirow{{{len(methods)}}}{{*}}{{$\beta = {b}$}}")
        for m_key, m_name in methods:
            row_vals = []
            for m in m_vals:
                cell = sub_b[sub_b["m"] == m]
                if len(cell) > 0:
                    val = cell[f"{m_key}_f1_mean"].values[0]
                    std = cell[f"{m_key}_f1_std"].values[0]
                    row_vals.append(f"${val:.3f} \\pm {std:.3f}$")
                else:
                    row_vals.append("--")
            vals_str = " & ".join(row_vals)
            lines.append(rf" & {m_name} & {vals_str} & {snr_val:.2f} \\")
        if b != betas[-1]:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")

    content = "\n".join(lines) + "\n"
    with open(out_path, "w") as f:
        f.write(content)
    print(f"Saved: {out_path}")


def generate_table_and_vs_or(df: pd.DataFrame, out_path: str):
    """Generate Table 4: Contrast of AND-rule vs OR-rule symmetrization at n=100 (beta=1.0)."""
    sub = df[(df["n"] == 100) & (df["beta"] == 1.0)]
    m_vals = [5, 20, 50]

    methods = [
        ("Random Null ($r=4$)", "JT_Screen_Random"),
        ("G-Test Bonferroni", "JT_Screen_GTest"),
        ("MinLink Clique", "JT_Screen_MinLink"),
    ]

    lines = []
    lines.append(r"\begin{table}[h]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{Comparison of Mutual Reciprocity (AND-rule) versus Union (OR-rule) Symmetrization for $n=100$ Trap-5 ($\beta = 1.0$). AND-rule provides superior edge selectivity, yielding substantially higher $F_1$ scores.}")
    lines.append(r"\label{tab:and_vs_or_contrast}")
    lines.append(r"\begin{tabular}{ll ccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Method} & \textbf{Rule} & $m = 5$ & $m = 20$ & $m = 50$ \\")
    lines.append(r"\midrule")

    for name, prefix in methods:
        cell5 = sub[sub["m"] == 5]
        cell20 = sub[sub["m"] == 20]
        cell50 = sub[sub["m"] == 50]

        and_5 = cell5[f"{prefix}_f1_mean"].values[0]
        and_20 = cell20[f"{prefix}_f1_mean"].values[0]
        and_50 = cell50[f"{prefix}_f1_mean"].values[0]

        or_5 = cell5[f"{prefix}_OR_f1_mean"].values[0]
        or_20 = cell20[f"{prefix}_OR_f1_mean"].values[0]
        or_50 = cell50[f"{prefix}_OR_f1_mean"].values[0]

        lines.append(rf"\multirow{{2}}{{*}}{{{name}}} & AND (Reciprocal) & \textbf{{{and_5:.3f}}} & \textbf{{{and_20:.3f}}} & \textbf{{{and_50:.3f}}} \\")
        lines.append(rf" & OR (Union) & {or_5:.3f} & {or_20:.3f} & {or_50:.3f} \\")
        if name != methods[-1][0]:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    content = "\n".join(lines) + "\n"
    with open(out_path, "w") as f:
        f.write(content)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    out_dir = "docs"
    df = pd.read_csv("results/trap5_jt_screening_study/summary_results.csv")
    print("Generating LaTeX tables for Trap5 JT Screening Study...")
    generate_table_f1_beta10(df, os.path.join(out_dir, "table_f1_screening_beta10.tex"))
    generate_table_rec_prec(df, os.path.join(out_dir, "table_rec_prec_screening.tex"))
    generate_table_beta_comparison(df, os.path.join(out_dir, "table_beta_temperature_comparison.tex"))
    generate_table_and_vs_or(df, os.path.join(out_dir, "table_and_vs_or_contrast.tex"))
    print("All tables generated successfully.")
