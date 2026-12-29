#!/usr/bin/env python3
"""
Generate LaTeX tables and statistics from Trap5 Structure Learning Study results.
"""

import os
import sys
import numpy as np
import pandas as pd


def generate_latex_tables(summary_csv: str, out_tex_dir: str = "docs"):
    if not os.path.exists(summary_csv):
        print(f"File {summary_csv} not found.")
        return

    # Load summary CSV (with multiindex columns)
    df = pd.read_csv(summary_csv, header=[0, 1])
    
    # Flatten column names for easier manipulation
    cols = []
    for c in df.columns:
        if c[1] == "" or "Unnamed" in c[1]:
            cols.append(c[0])
        else:
            cols.append(f"{c[0]}_{c[1]}")
    df.columns = cols

    os.makedirs(out_tex_dir, exist_ok=True)

    # 1. Table 1: F1 score comparison at m in {1, 5, 10, 20, 50} across n in {20, 40, 60, 80, 100}
    # for both Proportional and Boltzmann
    methods = [
        ("JT_Scaffold_k8_f1_mean", "JT-Scaff ($k=8$)"),
        ("KTree_GTest_f1_mean", r"$k$-Tree GTest"),
        ("Fast_BN_K2_f1_mean", "Fast BN (K2)"),
        ("Affinity_Prop_f1_mean", "Affinity Prop"),
        ("GTest_Direct_f1_mean", "Direct G-Test"),
    ]

    selected_m = [1, 5, 10, 20, 50]
    
    for w in ["proportional", "boltzmann"]:
        sub_w = df[df["weighting"] == w]
        tex_lines = []
        tex_lines.append(r"\begin{table*}[t]")
        tex_lines.append(r"\centering")
        tex_lines.append(r"\small")
        tex_lines.append(r"\setlength{\tabcolsep}{3.5pt}")
        caption_w = "Fitness-Proportional" if w == "proportional" else r"Boltzmann ($\beta=1.0$)"
        tex_lines.append(r"\caption{Structure recovery $F_1$-score ($\text{mean} \pm \text{std}$) under " + caption_w + r" weighting across dimensions $n$ and repeats $m$ ($N = 2nm$).}")
        tex_lines.append(r"\label{tab:f1_" + w + r"}")
        tex_lines.append(r"\begin{tabular}{ccccccc}")
        tex_lines.append(r"\toprule")
        tex_lines.append(r"$n$ & $m$ ($N$) & JT-Scaffold ($k=8$) & $k$-Tree G-Test ($k=5$) & Fast BN (K2) & Affinity Prop & Direct G-Test \\")
        tex_lines.append(r"\midrule")

        for n_val in [20, 40, 60, 80, 100]:
            sub_n = sub_w[sub_w["n"] == n_val]
            for m_val in selected_m:
                row = sub_n[sub_n["m"] == m_val]
                if row.empty:
                    continue
                r = row.iloc[0]
                N_evals = 2 * n_val * m_val
                
                # Format method values
                vals = []
                for m_col, _ in methods:
                    mean_val = r[m_col]
                    std_col = m_col.replace("_mean", "_std")
                    std_val = r[std_col]
                    vals.append(f"{mean_val:.2f} $\\pm$ {std_val:.2f}")

                tex_lines.append(f"{n_val} & {m_val} ({N_evals}) & " + " & ".join(vals) + r" \\")
            if n_val != 100:
                tex_lines.append(r"\midrule")

        tex_lines.append(r"\bottomrule")
        tex_lines.append(r"\end{tabular}")
        tex_lines.append(r"\end{table*}")

        out_path = os.path.join(out_tex_dir, f"table_f1_{w}.tex")
        with open(out_path, "w") as f:
            f.write("\n".join(tex_lines) + "\n")
        print(f"Saved: {out_path}")

    # 2. Table 2: Recall and Precision breakdown at m=20 and m=50
    tex_lines = []
    tex_lines.append(r"\begin{table*}[t]")
    tex_lines.append(r"\centering")
    tex_lines.append(r"\small")
    tex_lines.append(r"\setlength{\tabcolsep}{3.5pt}")
    tex_lines.append(r"\caption{Recall (Rec) and Precision (Prec) at intermediate sample size ($m=20$, $N=40n$) and full sample size ($m=50$, $N=100n$), contrasting Proportional (Prop) vs. Boltzmann (Boltz) weighting.}")
    tex_lines.append(r"\label{tab:rec_prec_contrast}")
    tex_lines.append(r"\begin{tabular}{ccccccccccccc}")
    tex_lines.append(r"\toprule")
    tex_lines.append(r"$n$ & $m$ & Mode & \multicolumn{2}{c}{JT-Scaffold} & \multicolumn{2}{c}{$k$-Tree G-Test} & \multicolumn{2}{c}{Fast BN (K2)} & \multicolumn{2}{c}{Affinity Prop} & \multicolumn{2}{c}{Direct G-Test} \\")
    tex_lines.append(r"\cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11} \cmidrule(lr){12-13}")
    tex_lines.append(r" & & & Rec & Prec & Rec & Prec & Rec & Prec & Rec & Prec & Rec & Prec \\")
    tex_lines.append(r"\midrule")

    for n_val in [20, 40, 60, 80, 100]:
        for m_val in [20, 50]:
            for w_code, w_lbl in [("proportional", "Prop"), ("boltzmann", "Boltz")]:
                sub = df[(df["n"] == n_val) & (df["m"] == m_val) & (df["weighting"] == w_code)]
                if sub.empty:
                    continue
                r = sub.iloc[0]
                row_str = f"{n_val} & {m_val} & {w_lbl} & "
                row_str += f"{r['JT_Scaffold_k8_rec_mean']:.2f} & {r['JT_Scaffold_k8_prec_mean']:.2f} & "
                row_str += f"{r['KTree_GTest_rec_mean']:.2f} & {r['KTree_GTest_prec_mean']:.2f} & "
                row_str += f"{r['Fast_BN_K2_rec_mean']:.2f} & {r['Fast_BN_K2_prec_mean']:.2f} & "
                row_str += f"{r['Affinity_Prop_rec_mean']:.2f} & {r['Affinity_Prop_prec_mean']:.2f} & "
                row_str += f"{r['GTest_Direct_rec_mean']:.2f} & {r['GTest_Direct_prec_mean']:.2f} \\\\"
                tex_lines.append(row_str)
        if n_val != 100:
            tex_lines.append(r"\midrule")

    tex_lines.append(r"\bottomrule")
    tex_lines.append(r"\end{tabular}")
    tex_lines.append(r"\end{table*}")

    out_path = os.path.join(out_tex_dir, "table_rec_prec_contrast.tex")
    with open(out_path, "w") as f:
        f.write("\n".join(tex_lines) + "\n")
    print(f"Saved: {out_path}")

    # 3. Table 3: Block Probabilities and Information Metrics
    tex_lines = []
    tex_lines.append(r"\begin{table*}[t]")
    tex_lines.append(r"\centering")
    tex_lines.append(r"\small")
    tex_lines.append(r"\setlength{\tabcolsep}{6pt}")
    tex_lines.append(r"\caption{Empirical block probabilities and mutual information signal-to-noise metrics as a function of repeats $m$ for $n=100$.}")
    tex_lines.append(r"\label{tab:block_info_n100}")
    tex_lines.append(r"\begin{tabular}{cccccccc}")
    tex_lines.append(r"\toprule")
    tex_lines.append(r"$m$ & Weighting & $N$ & $N_{\text{eff}}$ & $P(00000)$ & $P(11111)$ & Intra MI (bits) & Inter MI (bits) \\")
    tex_lines.append(r"\midrule")

    sub_100 = df[df["n"] == 100]
    for m_val in [1, 2, 5, 10, 20, 35, 50]:
        for w_code, w_lbl in [("proportional", "Proportional"), ("boltzmann", r"Boltzmann ($\beta=1.0$)")]:
            row = sub_100[(sub_100["m"] == m_val) & (sub_100["weighting"] == w_code)]
            if row.empty:
                continue
            r = row.iloc[0]
            N_tot = 2 * 100 * m_val
            row_str = f"{m_val} & {w_lbl} & {N_tot} & {r['neff_mean']:.1f} & "
            row_str += f"{r['p00000_mean_mean']:.3f} & {r['p11111_mean_mean']:.3f} & "
            row_str += f"{r['intra_mi_mean_mean']:.4f} & {r['inter_mi_mean_mean']:.4f} \\\\"
            tex_lines.append(row_str)
        if m_val != 50:
            tex_lines.append(r"\midrule")

    tex_lines.append(r"\bottomrule")
    tex_lines.append(r"\end{tabular}")
    tex_lines.append(r"\end{table*}")

    out_path = os.path.join(out_tex_dir, "table_block_info_n100.tex")
    with open(out_path, "w") as f:
        f.write("\n".join(tex_lines) + "\n")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    generate_latex_tables("results/trap5_structure_study/trap5_structure_study_summary.csv")
