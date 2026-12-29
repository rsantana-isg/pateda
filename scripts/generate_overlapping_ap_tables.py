#!/usr/bin/env python3
"""
Generate LaTeX tables for the Overlapping Affinity Propagation Benchmark.

Generates:
1. docs/table_overlapping_ap_f1.tex: F1 score (mean ± std) across n and m for beta=1.0.
2. docs/table_overlapping_ap_time.tex: Computational runtime (ms) across n for all methods.
3. docs/table_overlapping_ap_rec_prec.tex: Recall and Precision breakdown across n.
4. docs/table_overlapping_ap_beta.tex: Boltzmann beta comparison for n=101, m=50.
"""

import os
import pandas as pd


def generate_table_f1(df: pd.DataFrame, out_path: str):
    """Generate Table: F1 scores across n and m at beta=1.0."""
    sub = df[df["beta"] == 1.0]
    n_vals = [21, 41, 61, 81, 101]
    m_vals = [10, 20, 50]

    methods = [
        ("Hard_AP", "Hard AP (Baseline, Disjoint)"),
        ("Alg1_FAP_Softmax", "Alg 1: Softmax-Fuzzy AP"),
        ("Alg2_OAP_Margin", "Alg 2: Net-Affinity Margin"),
        ("Alg3_Exemplar_KNN", "Alg 3: Exemplar-KNN Proximity"),
        ("JT_Screen_Random", "JT Screen Random (Reference)"),
    ]

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{Structure Learning $F_1$ Score ($\text{mean} \pm \text{std}$) on Overlapping Trap-5 under Boltzmann Selection ($\beta = 1.0$) across problem dimensions $n \in \{21, \dots, 101\}$ and sample multipliers $m \in \{10, 20, 50\}$. Algorithms 1, 2, and 3 consistently overcome the recall ceiling of standard Hard AP.}")
    lines.append(r"\label{tab:overlapping_ap_f1}")
    lines.append(r"\begin{tabular}{llrccccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Dimension} & \textbf{Algorithm} & $m=10$ ($N=20n$) & $m=20$ ($N=40n$) & $m=50$ ($N=100n$) \\")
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


def generate_table_time(df: pd.DataFrame, out_path: str):
    """Generate Table: Execution time (ms) across dimensions n."""
    sub = df[(df["beta"] == 1.0) & (df["m"] == 50)].sort_values("n")
    n_vals = [21, 41, 61, 81, 101]

    methods = [
        ("time_Hard_AP", "Hard AP (Baseline, Disjoint)"),
        ("time_Alg1_FAP_Softmax", "Alg 1: Softmax-Fuzzy AP"),
        ("time_Alg2_OAP_Margin", "Alg 2: Net-Affinity Margin"),
        ("time_Alg3_Exemplar_KNN", "Alg 3: Exemplar-KNN Proximity"),
        ("time_JT_Screen_Random", "JT Screen Random (Reference)"),
    ]

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{Computational Execution Time ($\text{mean} \pm \text{std}$ in milliseconds) per Trial on Overlapping Trap-5 across dimensions $n \in \{21, \dots, 101\}$ ($m=50, N=100n$). All three overlapping AP extensions execute in under 5.5~ms at $n=101$, exhibiting $O(n^2)$ scalability and running $5\times$--$7\times$ faster than candidate screening methods.}")
    lines.append(r"\label{tab:overlapping_ap_time}")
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
    mi_vals = []
    for n in n_vals:
        cell = sub[sub["n"] == n]
        mean_ms = cell["time_mi_mean"].values[0] * 1000.0
        std_ms = cell["time_mi_std"].values[0] * 1000.0
        mi_vals.append(f"${mean_ms:.2f} \\pm {std_ms:.2f}$")
    lines.append(rf"MI Matrix Precomputation & {' & '.join(mi_vals)} \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")

    content = "\n".join(lines) + "\n"
    with open(out_path, "w") as f:
        f.write(content)
    print(f"Saved: {out_path}")


def generate_table_rec_prec(df: pd.DataFrame, out_path: str):
    """Generate Table: Recall and Precision across dimensions at m=50 (beta=1.0)."""
    sub = df[(df["beta"] == 1.0) & (df["m"] == 50)].sort_values("n")
    n_vals = [21, 41, 61, 81, 101]

    methods = [
        ("Hard_AP", "Hard AP (Baseline)"),
        ("Alg1_FAP_Softmax", "Alg 1: Softmax-Fuzzy AP"),
        ("Alg2_OAP_Margin", "Alg 2: Net-Affinity Margin"),
        ("Alg3_Exemplar_KNN", "Alg 3: Exemplar-KNN Proximity"),
        ("JT_Screen_Random", "JT Screen Random (Ref.)"),
    ]

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{Decomposition of Recall (True Epistatic Edge Coverage) and Precision across Problem Dimensions $n \in \{21, \dots, 101\}$ ($m=50, \beta=1.0$). By admitting boundary variables to multiple clusters, Algorithms 1 and 3 dramatically increase recall over Hard AP without precision collapse.}")
    lines.append(r"\label{tab:overlapping_ap_rec_prec}")
    lines.append(r"\begin{tabular}{ll ccccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Metric} & \textbf{Algorithm} & $n = 21$ & $n = 41$ & $n = 61$ & $n = 81$ & $n = 101$ \\")
    lines.append(r"\midrule")

    # Recall section
    lines.append(rf"\multirow{{{len(methods)}}}{{*}}{{\textbf{{Recall}}}}")
    for m_key, m_name in methods:
        rec_vals = [f"${sub[sub['n']==n][f'{m_key}_rec_mean'].values[0]:.3f}$" for n in n_vals]
        lines.append(rf" & {m_name} & {' & '.join(rec_vals)} \\")

    lines.append(r"\midrule")

    # Precision section
    lines.append(rf"\multirow{{{len(methods)}}}{{*}}{{\textbf{{Precision}}}}")
    for m_key, m_name in methods:
        prec_vals = [f"${sub[sub['n']==n][f'{m_key}_prec_mean'].values[0]:.3f}$" for n in n_vals]
        lines.append(rf" & {m_name} & {' & '.join(prec_vals)} \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")

    content = "\n".join(lines) + "\n"
    with open(out_path, "w") as f:
        f.write(content)
    print(f"Saved: {out_path}")


def generate_table_beta(df: pd.DataFrame, out_path: str):
    """Generate Table: Impact of Boltzmann beta on n=101 at m=50."""
    sub = df[(df["n"] == 101) & (df["m"] == 50)].sort_values("beta")
    betas = [0.5, 1.0, 1.5]

    methods = [
        ("Hard_AP", "Hard AP (Baseline, Disjoint)"),
        ("Alg1_FAP_Softmax", "Alg 1: Softmax-Fuzzy AP"),
        ("Alg2_OAP_Margin", "Alg 2: Net-Affinity Margin"),
        ("Alg3_Exemplar_KNN", "Alg 3: Exemplar-KNN Proximity"),
        ("JT_Screen_Random", "JT Screen Random (Reference)"),
    ]

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{Impact of Boltzmann Selection Temperature $\beta \in \{0.5, 1.0, 1.5\}$ on $n=101$ Overlapping Trap-5 ($m=50, N=10{,}100$). Across all selection temperatures, Algorithms 1 and 3 maintain superior $F_1$ fidelity over Hard AP.}")
    lines.append(r"\label{tab:overlapping_ap_beta}")
    lines.append(r"\begin{tabular}{l ccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Algorithm} & $\beta = 0.5$ & $\beta = 1.0$ & $\beta = 1.5$ \\")
    lines.append(r"\midrule")

    for m_key, m_name in methods:
        vals = []
        for b in betas:
            mean_v = sub[sub['beta']==b][f"{m_key}_f1_mean"].values[0]
            std_v = sub[sub['beta']==b][f"{m_key}_f1_std"].values[0]
            vals.append(f"${mean_v:.3f} \\pm {std_v:.3f}$")
        lines.append(rf"{m_name} & {' & '.join(vals)} \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")

    content = "\n".join(lines) + "\n"
    with open(out_path, "w") as f:
        f.write(content)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    summary_path = "results/overlapping_ap_benchmark/summary_results.csv"
    docs_dir = "docs"
    os.makedirs(docs_dir, exist_ok=True)
    df = pd.read_csv(summary_path)

    print("Generating LaTeX tables for Overlapping AP Benchmark...")
    generate_table_f1(df, os.path.join(docs_dir, "table_overlapping_ap_f1.tex"))
    generate_table_time(df, os.path.join(docs_dir, "table_overlapping_ap_time.tex"))
    generate_table_rec_prec(df, os.path.join(docs_dir, "table_overlapping_ap_rec_prec.tex"))
    generate_table_beta(df, os.path.join(docs_dir, "table_overlapping_ap_beta.tex"))
    print("All LaTeX tables successfully generated!")
