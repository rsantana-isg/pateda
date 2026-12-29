"""
Compare results between pop_size=300 and pop_size=600 on Deceptive3 (n=60).
"""

import os
import sys
import json
import pandas as pd
import numpy as np

def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dir_path = os.path.join(root, "results", "jt_timing_comparison")
    f300 = os.path.join(dir_path, "jt_deceptive60_results.json")
    f600 = os.path.join(dir_path, "jt_deceptive60_pop600_results.json")

    if not os.path.exists(f300) or not os.path.exists(f600):
        print("Missing result files.")
        return

    with open(f300) as f:
        d300 = json.load(f)["summary"]
    with open(f600) as f:
        d600 = json.load(f)["summary"]

    algs = list(d300.keys())

    rows = []
    for alg in algs:
        s300 = d300[alg]
        s600 = d600[alg]

        t300 = s300["mean_time"]
        t600 = s600["mean_time"]
        f300_mean = s300["mean_fitness"]
        f600_mean = s600["mean_fitness"]
        f300_max = s300["max_fitness"]
        f600_max = s600["max_fitness"]
        succ300 = s300["success_rate"] * 100.0
        succ600 = s600["success_rate"] * 100.0

        time_ratio = t600 / max(t300, 1e-9)

        rows.append({
            "algorithm": alg,
            "t_300": t300,
            "t_600": t600,
            "t_ratio": time_ratio,
            "f_300_mean": f300_mean,
            "f_600_mean": f600_mean,
            "f_300_max": f300_max,
            "f_600_max": f600_max,
            "succ_300": succ300,
            "succ_600": succ600,
        })

    df = pd.DataFrame(rows)
    df.sort_values(by="t_600", inplace=True)

    print("\n" + "=" * 102)
    print(f"{'Algorithm':<18} {'T_300 (s)':>10} {'T_600 (s)':>10} {'T_ratio':>8} {'Fit300 (m)':>12} {'Fit600 (m)':>12} {'Max300':>8} {'Max600':>8} {'Succ300 %':>10} {'Succ600 %':>10}")
    print("-" * 102)
    for _, r in df.iterrows():
        print(f"{r['algorithm']:<18} {r['t_300']:10.2f} {r['t_600']:10.2f} {r['t_ratio']:7.2f}x {r['f_300_mean']:12.2f} {r['f_600_mean']:12.2f} {r['f_300_max']:8.2f} {r['f_600_max']:8.2f} {r['succ_300']:9.1f}% {r['succ_600']:9.1f}%")
    print("=" * 102 + "\n")

if __name__ == "__main__":
    main()
