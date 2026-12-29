#!/usr/bin/env python3
"""
Summarize GOMEA vs PATEDA EDAs comparison benchmark results.

Parses all JSON result files from results/gomea_eda_comparison/ and generates:
1. results/gomea_eda_comparison/gomea_eda_comparison_results.csv (per-run raw table)
2. results/gomea_eda_comparison/gomea_eda_comparison_summary.csv (aggregated statistics)
"""

import os
import re
import glob
import json
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT_DIR, "results", "gomea_eda_comparison")
OUT_RAW_CSV = os.path.join(RESULTS_DIR, "gomea_eda_comparison_results.csv")
OUT_SUMMARY_CSV = os.path.join(RESULTS_DIR, "gomea_eda_comparison_summary.csv")

FILE_PATTERN = re.compile(
    r"^res_([A-Za-z0-9]+)_d(\d+)_([a-z0-9_]+)_s(\d+)_b(\d+)_(auto|p\d+)_(fihc[01])_w([a-z]+)\.json$"
)

GOMEA_VARIANTS = {"gom_univ", "gom_bmp", "gom_lt", "gom_flt", "gom_slt"}


def parse_all_results():
    pattern = os.path.join(RESULTS_DIR, "res_*.json")
    files = glob.glob(pattern)
    print(f"Found {len(files)} JSON result files in {RESULTS_DIR}")

    records = []
    for f in files:
        fname = os.path.basename(f)
        m = FILE_PATTERN.match(fname)
        if not m:
            continue
        prob, dim, algo, seed, budget, pop_tag, fihc_str, weighting = m.groups()

        try:
            with open(f, "r") as fp:
                d = json.load(fp)
        except Exception as e:
            print(f"Warning: Could not read {f}: {e}")
            continue

        algo_type = "gomea" if algo in GOMEA_VARIANTS else "eda"
        use_fihc = (fihc_str == "fihc1")

        evals = d.get("evaluations")
        evals_best = d.get("evaluations_to_best", evals)
        best_f = float(d.get("best_fitness", 0.0))
        success = bool(d.get("success", False))
        elapsed = float(d.get("elapsed_seconds", 0.0))
        pop_size = d.get("final_pop_size", "auto")

        records.append({
            "problem": prob,
            "dim": int(dim),
            "algorithm": algo,
            "algo_type": algo_type,
            "seed": int(seed),
            "use_fihc": use_fihc,
            "eval_limit": int(budget),
            "evaluations": int(evals) if evals is not None else np.nan,
            "evaluations_to_best": int(evals_best) if evals_best is not None else np.nan,
            "best_fitness": best_f,
            "success": success,
            "elapsed_seconds": elapsed,
            "final_pop_size": pop_size,
            "weighting": weighting,
        })

    df = pd.DataFrame(records)
    df.sort_values(by=["problem", "dim", "algorithm", "use_fihc", "seed"], inplace=True)
    return df


def aggregate_summary(df_raw: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["problem", "dim", "algorithm", "algo_type", "use_fihc"]
    summary_rows = []

    for key, group in df_raw.groupby(group_cols):
        prob, dim, algo, algo_type, use_fihc = key
        n_runs = len(group)
        succ_group = group[group["success"] == True]
        n_success = len(succ_group)
        success_rate = n_success / n_runs if n_runs > 0 else 0.0

        if n_success > 0:
            evals_arr = succ_group["evaluations_to_best"].values
            median_evals = float(np.median(evals_arr))
            mean_evals = float(np.mean(evals_arr))
            std_evals = float(np.std(evals_arr, ddof=1)) if n_success > 1 else 0.0
            min_evals = float(np.min(evals_arr))
            max_evals = float(np.max(evals_arr))
            ci_lo = float(np.percentile(evals_arr, 25))
            ci_hi = float(np.percentile(evals_arr, 75))
        else:
            median_evals = np.nan
            mean_evals = np.nan
            std_evals = np.nan
            min_evals = np.nan
            max_evals = np.nan
            ci_lo = np.nan
            ci_hi = np.nan

        mean_fitness = float(group["best_fitness"].mean())
        std_fitness = float(group["best_fitness"].std(ddof=1)) if n_runs > 1 else 0.0
        median_time = float(group["elapsed_seconds"].median())
        mean_time = float(group["elapsed_seconds"].mean())

        summary_rows.append({
            "problem": prob,
            "dim": dim,
            "algorithm": algo,
            "algo_type": algo_type,
            "use_fihc": use_fihc,
            "n_runs": n_runs,
            "n_success": n_success,
            "success_rate": success_rate,
            "median_evals": median_evals,
            "mean_evals": mean_evals,
            "std_evals": std_evals,
            "min_evals": min_evals,
            "max_evals": max_evals,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "mean_fitness": mean_fitness,
            "std_fitness": std_fitness,
            "median_time": median_time,
            "mean_time": mean_time,
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.sort_values(by=["problem", "dim", "algo_type", "algorithm", "use_fihc"], inplace=True)
    return df_summary


def main():
    df_raw = parse_all_results()
    print(f"Parsed {len(df_raw)} records successfully.")
    df_raw.to_csv(OUT_RAW_CSV, index=False)
    print(f"Saved raw results table to: {OUT_RAW_CSV}")

    df_summary = aggregate_summary(df_raw)
    print(f"Aggregated {len(df_summary)} summary configurations.")
    df_summary.to_csv(OUT_SUMMARY_CSV, index=False)
    print(f"Saved summary table to: {OUT_SUMMARY_CSV}")


if __name__ == "__main__":
    main()
