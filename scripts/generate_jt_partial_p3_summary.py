#!/usr/bin/env python3
"""
Summarize JT-family EDA benchmark results with partial sampling on the P3 benchmark suite.

Parses all JSON result files from results/jt_partial_p3_comparison/ and generates:
1. results/jt_partial_p3_comparison/jt_partial_p3_results.csv (per-run raw table, 7,480 rows)
2. results/jt_partial_p3_comparison/jt_partial_p3_summary.csv (aggregated per problem, dim, algo, k, c, 748 rows)
3. results/jt_partial_p3_comparison/jt_partial_p3_best_config_summary.csv (best (k,c) per problem, dim, algo)
4. results/jt_partial_p3_comparison/p3_vs_jt_comparison.csv (direct comparison table with P3, LTGA, best baseline EDA, best JT EDA)
"""

import os
import re
import glob
import json
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT_DIR, "results", "jt_partial_p3_comparison")
P3_RESULTS_DIR = os.path.join(ROOT_DIR, "results", "p3_eda_comparison")

OUT_RAW_CSV = os.path.join(RESULTS_DIR, "jt_partial_p3_results.csv")
OUT_SUMMARY_CSV = os.path.join(RESULTS_DIR, "jt_partial_p3_summary.csv")
OUT_BEST_CONFIG_CSV = os.path.join(RESULTS_DIR, "jt_partial_p3_best_config_summary.csv")
OUT_COMBINED_CSV = os.path.join(RESULTS_DIR, "p3_vs_jt_comparison.csv")

FILE_PATTERN = re.compile(
    r"^res_([A-Za-z0-9]+)_d(\d+)_([a-z0-9_]+)_s(\d+)_b(\d+)_(auto|p\d+)_(mpc[01])_k(\d+)_c(\d+)_w([a-z]+)\.json$"
)

JT_MODEL_FAMILY = {
    "jt_ebna_k2": "BN-Tabular (K2)",
    "jt_ebna_bic": "BN-Tabular (BIC)",
    "jt_boa": "BN-Tabular (BOA-Metric)",
    "jt_lfda": "BN-Tabular (LFDA)",
    "jt_sartre": "BN-Tabular (SARTRE)",
    "jt_a1_dt": "Dec.Graph (A1-DT)",
    "jt_a2_dg": "Dec.Graph (A2-DG)",
    "jt_a3_fast": "Dec.Graph (A3-Fast)",
    "jt_a4_mdl": "Dec.Graph (A4-MDL)",
    "jt_a5_ndg": "Dec.Graph (A5-NDG)",
    "jt_scaffold_direct": "Scaffold (Direct)",
}


def compute_estimated_evaluations(d: dict) -> int:
    """
    Estimate number of evaluations until the best solution was found:
    evaluations_estimated = evals_previous_stages + (generation_found + 1) * pop_size
    (capped at the stage's actual evaluations).
    This estimate is more accurate than total consumed evaluations while still an over-estimation.
    """
    rd = d.get("runs_detail", [])
    if not rd:
        return int(d.get("evaluations", 0))

    success = bool(d.get("success", False))
    target_idx = None

    if success:
        target_idx = len(rd) - 1
    else:
        best_f = float(d.get("best_fitness", 0.0))
        target_ps = d.get("pop_size")
        for idx, stage in enumerate(rd):
            if abs(stage.get("best_fitness", 0.0) - best_f) < 1e-9 and stage.get("pop_size") == target_ps:
                target_idx = idx
                break
        if target_idx is None:
            for idx, stage in enumerate(rd):
                if abs(stage.get("best_fitness", 0.0) - best_f) < 1e-9:
                    target_idx = idx
                    break
        if target_idx is None:
            target_idx = len(rd) - 1

    prev_evals = sum(rd[i].get("evaluations", 0) for i in range(target_idx))
    target_stage = rd[target_idx]
    ps = int(target_stage.get("pop_size", d.get("pop_size", 50)))
    gen_found = int(target_stage.get("generation_found", 0))
    stage_evals = (gen_found + 1) * ps
    actual_stage_evals = target_stage.get("evaluations", stage_evals)
    stage_evals = min(stage_evals, actual_stage_evals)

    return int(prev_evals + stage_evals)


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
        prob, dim, algo, seed, budget, pop_tag, mpc_str, k_str, c_str, weighting = m.groups()

        try:
            with open(f, "r") as fp:
                d = json.load(fp)
        except Exception as e:
            print(f"Warning: Could not read {f}: {e}")
            continue

        clique_size = int(d.get("clique_size", k_str))
        n_cliques = int(d.get("n_cliques", c_str))
        mpc_val = bool(d.get("mpc", mpc_str == "mpc1"))
        raw_evals = d.get("evaluations")
        evals_est = compute_estimated_evaluations(d)
        best_f = float(d.get("best_fitness", 0.0))
        success = bool(d.get("success", False))
        elapsed = float(d.get("elapsed_seconds", 0.0))
        pop_size = d.get("pop_size", pop_tag)
        gen_found = d.get("generation_found", np.nan)

        records.append({
            "problem": prob,
            "dim": int(dim),
            "algorithm": algo,
            "family": JT_MODEL_FAMILY.get(algo, "JT-EDA"),
            "seed": int(seed),
            "clique_size": clique_size,
            "n_cliques": n_cliques,
            "mpc": mpc_val,
            "weighting": weighting,
            "pop_size": pop_size,
            "eval_limit": int(budget),
            "raw_evaluations": int(raw_evals) if raw_evals is not None else np.nan,
            "evaluations": int(evals_est),
            "best_fitness": best_f,
            "generation_found": gen_found,
            "success": success,
            "elapsed_seconds": elapsed,
        })

    df = pd.DataFrame(records)
    df.sort_values(
        by=["problem", "dim", "algorithm", "clique_size", "n_cliques", "seed"],
        inplace=True,
    )
    return df


def aggregate_summary(df_raw: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["problem", "dim", "algorithm", "family", "clique_size", "n_cliques"]
    summary_rows = []

    for key, group in df_raw.groupby(group_cols):
        prob, dim, algo, family, k_val, c_val = key
        n_runs = len(group)
        succ_group = group[group["success"] == True]
        n_success = len(succ_group)
        success_rate = n_success / n_runs if n_runs > 0 else 0.0

        if n_success > 0:
            evals_arr = succ_group["evaluations"].values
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
        max_fitness = float(group["best_fitness"].max())
        min_fitness = float(group["best_fitness"].min())
        median_time = float(group["elapsed_seconds"].median())
        mean_time = float(group["elapsed_seconds"].mean())

        summary_rows.append({
            "problem": prob,
            "dim": dim,
            "algorithm": algo,
            "family": family,
            "clique_size": k_val,
            "n_cliques": c_val,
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
            "max_fitness": max_fitness,
            "min_fitness": min_fitness,
            "median_time": median_time,
            "mean_time": mean_time,
        })

    df_sum = pd.DataFrame(summary_rows)
    df_sum.sort_values(
        by=["problem", "dim", "algorithm", "clique_size", "n_cliques"], inplace=True
    )
    return df_sum


def extract_best_configs(df_sum: pd.DataFrame) -> pd.DataFrame:
    """
    For each (problem, dim, algorithm), select the best (clique_size, n_cliques) configuration:
    Primary criterion: highest success_rate
    Secondary criterion: lowest median_evals (if successful) or highest mean_fitness
    """
    best_rows = []
    group_cols = ["problem", "dim", "algorithm"]

    for (prob, dim, algo), grp in df_sum.groupby(group_cols):
        # Sort key: (-success_rate, median_evals (with inf for NaN), -mean_fitness)
        def sort_key(row):
            sr = row["success_rate"]
            med_ev = row["median_evals"] if not np.isnan(row["median_evals"]) else float("inf")
            mf = row["mean_fitness"]
            return (-sr, med_ev, -mf)

        sorted_rows = sorted(grp.to_dict("records"), key=sort_key)
        best = sorted_rows[0]
        best_rows.append(best)

    df_best = pd.DataFrame(best_rows)
    df_best.sort_values(by=["problem", "dim", "algorithm"], inplace=True)
    return df_best


def build_comparison_table(df_best_jt: pd.DataFrame) -> pd.DataFrame:
    """
    Merge best JT results per problem-dim with P3 and standard EDA baselines
    from results/p3_eda_comparison/p3_eda_comparison_summary.csv.
    """
    p3_summary_file = os.path.join(P3_RESULTS_DIR, "p3_eda_comparison_summary.csv")
    if not os.path.exists(p3_summary_file):
        print(f"Notice: {p3_summary_file} not found; skipping baseline merge.")
        return pd.DataFrame()

    df_p3_base = pd.read_csv(p3_summary_file)
    # Filter external algorithms (P3, LTGA, pHBOA, FIHC) and pure EDAs (use_fihc == False)
    # External: use_fihc False
    df_p3_base_no_fihc = df_p3_base[df_p3_base["use_fihc"] == False].copy()

    # We want to identify for each problem and dim:
    # 1. P3
    # 2. LTGA
    # 3. Best standard EDA (without FIHC)
    # 4. Best JT EDA
    # 5. Best JT algorithm name, clique_size, n_cliques

    records = []
    problem_dims = df_best_jt[["problem", "dim"]].drop_duplicates().values

    for prob, dim in problem_dims:
        sub_jt = df_best_jt[(df_best_jt["problem"] == prob) & (df_best_jt["dim"] == dim)]
        sub_base = df_p3_base_no_fihc[
            (df_p3_base_no_fihc["problem"] == prob) & (df_p3_base_no_fihc["dim"] == dim)
        ]

        # Best JT
        best_jt = sub_jt.sort_values(
            by=["success_rate", "median_evals", "mean_fitness"],
            ascending=[False, True, False],
        ).iloc[0]

        # P3
        p3_row = sub_base[sub_base["algorithm"] == "p3"]
        p3_sr = p3_row["success_rate"].values[0] if len(p3_row) > 0 else np.nan
        p3_ev = p3_row["median_evals"].values[0] if len(p3_row) > 0 else np.nan

        # LTGA
        ltga_row = sub_base[sub_base["algorithm"] == "ltga"]
        ltga_sr = ltga_row["success_rate"].values[0] if len(ltga_row) > 0 else np.nan
        ltga_ev = ltga_row["median_evals"].values[0] if len(ltga_row) > 0 else np.nan

        # Best standard EDA (algo_type == 'eda')
        base_edas = sub_base[sub_base["algo_type"] == "eda"]
        if len(base_edas) > 0:
            best_base_eda = base_edas.sort_values(
                by=["success_rate", "median_evals", "mean_fitness"],
                ascending=[False, True, False],
            ).iloc[0]
            b_eda_name = best_base_eda["algorithm"]
            b_eda_sr = best_base_eda["success_rate"]
            b_eda_ev = best_base_eda["median_evals"]
        else:
            b_eda_name = np.nan
            b_eda_sr = np.nan
            b_eda_ev = np.nan

        records.append({
            "problem": prob,
            "dim": dim,
            "p3_success_rate": p3_sr,
            "p3_median_evals": p3_ev,
            "ltga_success_rate": ltga_sr,
            "ltga_median_evals": ltga_ev,
            "best_std_eda": b_eda_name,
            "std_eda_success_rate": b_eda_sr,
            "std_eda_median_evals": b_eda_ev,
            "best_jt_eda": best_jt["algorithm"],
            "best_jt_family": best_jt["family"],
            "best_jt_k": best_jt["clique_size"],
            "best_jt_c": best_jt["n_cliques"],
            "jt_eda_success_rate": best_jt["success_rate"],
            "jt_eda_median_evals": best_jt["median_evals"],
            "jt_eda_mean_fitness": best_jt["mean_fitness"],
            "speedup_vs_p3": (best_jt["median_evals"] / p3_ev) if (not np.isnan(best_jt["median_evals"]) and not np.isnan(p3_ev) and p3_ev > 0) else np.nan,
        })

    df_comp = pd.DataFrame(records)
    return df_comp


def main():
    print("Parsing all JSON results from results/jt_partial_p3_comparison/...")
    df_raw = parse_all_results()
    print(f"Total parsed runs: {len(df_raw)}")
    df_raw.to_csv(OUT_RAW_CSV, index=False)
    print(f"Saved raw runs table to: {OUT_RAW_CSV}")

    print("Computing aggregated summary table...")
    df_sum = aggregate_summary(df_raw)
    print(f"Total summary rows: {len(df_sum)}")
    df_sum.to_csv(OUT_SUMMARY_CSV, index=False)
    print(f"Saved summary table to: {OUT_SUMMARY_CSV}")

    print("Extracting best parameter configurations per algorithm...")
    df_best = extract_best_configs(df_sum)
    df_best.to_csv(OUT_BEST_CONFIG_CSV, index=False)
    print(f"Saved best config table to: {OUT_BEST_CONFIG_CSV}")

    print("Building comparative table with P3 and standard EDA baselines...")
    df_comp = build_comparison_table(df_best)
    if not df_comp.empty:
        df_comp.to_csv(OUT_COMBINED_CSV, index=False)
        print(f"Saved comparative table to: {OUT_COMBINED_CSV}")

    print("All tables successfully generated!")


if __name__ == "__main__":
    main()
