"""
Analyze and compare baseline vs optimized performance of all 14 JT-family EDAs.
"""

import os
import sys
import pandas as pd
import numpy as np

def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base_csv = os.path.join(root, "results", "jt_timing_comparison", "jt_timing_max3sat_n50_baseline.csv")
    opt_csv = os.path.join(root, "results", "jt_timing_comparison", "jt_timing_max3sat_n50.csv")

    if not os.path.exists(base_csv) or not os.path.exists(opt_csv):
        print("Missing CSV files for comparison.")
        return

    df_base = pd.read_csv(base_csv)
    df_opt = pd.read_csv(opt_csv)

    algs = df_base["algorithm"].unique()

    rows = []
    for alg in algs:
        sub_b = df_base[df_base["algorithm"] == alg]
        sub_o = df_opt[df_opt["algorithm"] == alg]

        t_b_mean = sub_b["elapsed_seconds"].mean()
        t_b_std = sub_b["elapsed_seconds"].std()
        t_o_mean = sub_o["elapsed_seconds"].mean()
        t_o_std = sub_o["elapsed_seconds"].std()

        f_b_mean = sub_b["best_fitness"].mean()
        f_o_mean = sub_o["best_fitness"].mean()

        speedup = t_b_mean / max(t_o_mean, 1e-9)
        time_saved = (1.0 - t_o_mean / max(t_b_mean, 1e-9)) * 100.0

        rows.append({
            "algorithm": alg,
            "t_base_mean": t_b_mean,
            "t_base_std": t_b_std,
            "t_opt_mean": t_o_mean,
            "t_opt_std": t_o_std,
            "speedup": speedup,
            "time_saved_pct": time_saved,
            "fit_base": f_b_mean,
            "fit_opt": f_o_mean,
        })

    res_df = pd.DataFrame(rows)
    print("\n======================= JT-EDA OPTIMIZATION ANALYSIS =======================")
    print(f"{'Algorithm':<18} {'Base (s)':>10} {'Opt (s)':>10} {'Speedup':>10} {'Saved %':>10} {'Fit Base':>10} {'Fit Opt':>10}")
    print("-" * 84)
    for _, r in res_df.iterrows():
        print(f"{r['algorithm']:<18} {r['t_base_mean']:10.2f} {r['t_opt_mean']:10.2f} {r['speedup']:9.2f}x {r['time_saved_pct']:9.1f}% {r['fit_base']:10.4f} {r['fit_opt']:10.4f}")
    print("-" * 84)
    avg_speedup = res_df["speedup"].mean()
    total_base_t = res_df["t_base_mean"].sum()
    total_opt_t = res_df["t_opt_mean"].sum()
    total_speedup = total_base_t / total_opt_t
    print(f"Overall Cumulative Speedup: {total_speedup:.2f}x (Average Speedup: {avg_speedup:.2f}x)")
    print("============================================================================\n")

if __name__ == "__main__":
    main()
