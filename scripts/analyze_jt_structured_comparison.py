#!/usr/bin/env python3
"""
Analyse the structured JT-family EDA comparison results.

Reads all JSON results from results/jt_partial_structured_p3_comparison/,
computes estimated evaluations to best, aggregates by algorithm / problem /
dimension / k / c / fihc, and produces:
  - results/jt_partial_structured_p3_comparison/structured_results.csv
  - results/jt_partial_structured_p3_comparison/structured_summary.csv
  - results/jt_partial_structured_p3_comparison/structured_best_config.csv
  - Markdown analysis printed to stdout

Usage:
    python3 scripts/analyze_jt_structured_comparison.py [results_dir]
"""

import sys
import os
import json
import glob
import warnings
from collections import defaultdict
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

DEFAULT_DIR = os.path.join(_ROOT, "results", "jt_partial_structured_p3_comparison")

PROBLEM_ORDER = ["Trap5", "StepTrap7", "HIFF", "Ising", "MAX3SAT"]
PROBLEM_DIMS = {
    "Trap5": [20, 40, 80],
    "StepTrap7": [21, 42, 84],
    "HIFF": [16, 32, 64, 128],
    "Ising": [16, 36, 64, 100],
    "MAX3SAT": [20, 50, 100],
}

ALGO_FAMILIES = {
    "jt_scaffold_direct": "Scaffold",
    "jt_ebna_k2": "Tabular BN",
    "jt_ebna_bic": "Tabular BN",
    "jt_boa": "Tabular BN",
    "jt_lfda": "Tabular BN",
    "jt_sartre": "Tabular BN",
    "jt_a1_dt": "Dec. Graph",
    "jt_a2_dg": "Dec. Graph",
    "jt_a3_fast": "Dec. Graph",
    "jt_a4_mdl": "Dec. Graph",
    "jt_a5_ndg": "Dec. Graph",
    "jt_vid": "VID (Probe)",
    "jt_dsmga": "VID (Probe)",
    "jt_probe": "VID (Probe)",
    "jt_dsm": "VID (Probe)",
}

VID_ALGOS = {"jt_vid", "jt_dsmga", "jt_probe", "jt_dsm"}


def estimate_evaluations(result: Dict[str, Any]) -> int:
    """Compute estimated evaluations to best solution.

    For the sizing stage where the best was found, count:
      prior_stages_evals + min((gen_found + 1) * pop_size, stage_evals)
    """
    runs_detail = result.get("runs_detail", [])
    if not runs_detail:
        return result.get("evaluations", 0)

    best_fitness = result.get("best_fitness", -1)
    vid_evals = result.get("vid_evaluations", 0)

    prior_evals = 0
    for i, rd in enumerate(runs_detail):
        rd_best = rd.get("best_fitness", -1)
        if abs(rd_best - best_fitness) < 1e-9:
            gen_found = rd.get("generation_found", 0)
            ps = rd.get("pop_size", 1)
            stage_evals = rd.get("evaluations", 0)
            est_stage = min((gen_found + 1) * ps, stage_evals)
            return vid_evals + prior_evals + est_stage
        prior_evals += rd.get("evaluations", 0)

    return vid_evals + result.get("evaluations", 0)


def load_results(results_dir: str) -> pd.DataFrame:
    """Load all JSON results into a DataFrame."""
    files = sorted(glob.glob(os.path.join(results_dir, "res_*.json")))
    records = []
    for fpath in files:
        try:
            with open(fpath) as f:
                r = json.load(f)
        except (json.JSONDecodeError, IOError):
            continue

        raw_prob = r.get("raw_problem", "")
        if not raw_prob:
            prob_name = r.get("problem", "")
            for p in PROBLEM_ORDER:
                if prob_name.startswith(p):
                    raw_prob = p
                    break

        solver = r.get("solver", "")
        if solver in VID_ALGOS:
            canonical_solver = "jt_vid"
        else:
            canonical_solver = solver

        rec = {
            "problem": raw_prob,
            "dim": r.get("length", 0),
            "solver": solver,
            "canonical_solver": canonical_solver,
            "family": ALGO_FAMILIES.get(canonical_solver, "Unknown"),
            "seed": r.get("seed", 0),
            "k": r.get("clique_size", 4),
            "c": r.get("n_cliques", 1),
            "fihc": r.get("use_fihc", False),
            "mpc": r.get("mpc", True),
            "weighting": r.get("weighting", "proportional"),
            "pop_size": r.get("pop_size", 0),
            "evaluations": r.get("evaluations", 0),
            "best_fitness": r.get("best_fitness", 0.0),
            "success": r.get("success", False),
            "generation_found": r.get("generation_found", 0),
            "elapsed_seconds": r.get("elapsed_seconds", 0.0),
            "n_interacting_pairs": r.get("n_interacting_pairs", 0),
            "structured": r.get("structured", False),
            "vid_learned": r.get("vid_learned", False),
            "vid_evaluations": r.get("vid_evaluations", 0),
            "eval_limit": r.get("eval_limit", 0),
            "evals_estimated": estimate_evaluations(r),
        }
        records.append(rec)

    df = pd.DataFrame(records)
    print(f"Loaded {len(df)} result records from {len(files)} files", file=sys.stderr)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per (problem, dim, canonical_solver, k, c, fihc)."""
    group_cols = ["problem", "dim", "canonical_solver", "family", "k", "c", "fihc"]
    agg = df.groupby(group_cols).agg(
        n_runs=("success", "size"),
        n_success=("success", "sum"),
        mean_fitness=("best_fitness", "mean"),
        std_fitness=("best_fitness", "std"),
        median_evals=("evals_estimated", "median"),
        mean_evals=("evals_estimated", "mean"),
        median_evals_success=("evals_estimated", lambda x: x[df.loc[x.index, "success"]].median()
                              if df.loc[x.index, "success"].any() else np.nan),
        median_runtime=("elapsed_seconds", "median"),
        mean_vid_evals=("vid_evaluations", "mean"),
    ).reset_index()
    agg["success_rate"] = agg["n_success"] / agg["n_runs"]
    return agg


def best_config_per_algo(summary: pd.DataFrame) -> pd.DataFrame:
    """For each (problem, dim, canonical_solver, fihc), pick the best (k, c) config.

    Best = highest success rate, then lowest median evals among successes.
    """
    rows = []
    for (prob, dim, solver, fihc), grp in summary.groupby(
        ["problem", "dim", "canonical_solver", "fihc"]
    ):
        grp = grp.sort_values(
            ["success_rate", "median_evals_success"],
            ascending=[False, True],
        )
        best = grp.iloc[0]
        rows.append(best)
    return pd.DataFrame(rows).reset_index(drop=True)


def print_success_table(bc: pd.DataFrame, problem: str, fihc: bool, dims: List[int]):
    """Print a success-rate + median-evals table for one problem."""
    fihc_label = "With FIHC" if fihc else "Without FIHC"
    print(f"\n#### {problem} ({fihc_label})\n")

    sub = bc[(bc["problem"] == problem) & (bc["fihc"] == fihc)].copy()
    if sub.empty:
        print("*No data available.*\n")
        return

    algos = sorted(sub["canonical_solver"].unique())
    header = "| Algorithm | Family |"
    sep = "|-----------|--------|"
    for d in dims:
        header += f" n={d} |"
        sep += "------|"
    print(header)
    print(sep)

    for algo in algos:
        family = ALGO_FAMILIES.get(algo, "?")
        row = f"| `{algo}` | {family} |"
        for d in dims:
            cell = sub[(sub["canonical_solver"] == algo) & (sub["dim"] == d)]
            if cell.empty:
                row += " — |"
                continue
            c = cell.iloc[0]
            sr = c["success_rate"]
            ns = int(c["n_success"])
            nr = int(c["n_runs"])
            k_val = int(c["k"])
            c_val = int(c["c"])
            if ns > 0:
                med = int(c["median_evals_success"])
                row += f" **{ns}/{nr}**  {med:,} (k{k_val}c{c_val}) |"
            else:
                mf = c["mean_fitness"]
                row += f" 0/{nr} ({mf:.3f}) (k{k_val}c{c_val}) |"
        print(row)
    print()


def print_reliability_ranking(bc: pd.DataFrame, fihc: bool):
    """Rank algorithms by # of problem-dim instances with 100% and >=50% success."""
    fihc_label = "With FIHC" if fihc else "Without FIHC"
    print(f"\n### Reliability Ranking ({fihc_label})\n")

    sub = bc[bc["fihc"] == fihc].copy()
    total_instances = len(sub.groupby(["problem", "dim"]).size())

    algo_stats = []
    for algo, grp in sub.groupby("canonical_solver"):
        n100 = int((grp["success_rate"] >= 1.0 - 1e-9).sum())
        n50 = int((grp["success_rate"] >= 0.5 - 1e-9).sum())
        family = ALGO_FAMILIES.get(algo, "?")
        algo_stats.append((algo, family, n100, n50))

    algo_stats.sort(key=lambda x: (-x[2], -x[3]))

    print(f"| Rank | Algorithm | Family | 100% Success (of {total_instances}) | >=50% Success (of {total_instances}) |")
    print("|:----:|:----------|:-------|:-------------------:|:------------------------:|")
    for i, (algo, family, n100, n50) in enumerate(algo_stats, 1):
        print(f"| {i} | `{algo}` | {family} | {n100} | {n50} |")
    print()


def print_parameter_analysis(summary: pd.DataFrame, fihc: bool):
    """Aggregate success rates by (k, c) across problems."""
    fihc_label = "With FIHC" if fihc else "Without FIHC"
    print(f"\n### Parameter Analysis: k and c ({fihc_label})\n")

    sub = summary[summary["fihc"] == fihc].copy()
    if sub.empty:
        print("*No data.*\n")
        return

    print("| Problem | k=4,c=1 | k=4,c=4 | k=8,c=1 | k=8,c=4 | Best Config |")
    print("|---------|:-------:|:-------:|:-------:|:-------:|:-----------:|")

    for prob in PROBLEM_ORDER:
        ps = sub[sub["problem"] == prob]
        if ps.empty:
            continue
        cells = {}
        for k_val in [4, 8]:
            for c_val in [1, 4]:
                sel = ps[(ps["k"] == k_val) & (ps["c"] == c_val)]
                if sel.empty:
                    cells[(k_val, c_val)] = "—"
                else:
                    total_success = sel["n_success"].sum()
                    total_runs = sel["n_runs"].sum()
                    rate = total_success / total_runs * 100 if total_runs > 0 else 0
                    cells[(k_val, c_val)] = f"{rate:.1f}%"

        rates = {}
        for k_val in [4, 8]:
            for c_val in [1, 4]:
                sel = ps[(ps["k"] == k_val) & (ps["c"] == c_val)]
                if not sel.empty:
                    total_success = sel["n_success"].sum()
                    total_runs = sel["n_runs"].sum()
                    rates[(k_val, c_val)] = total_success / total_runs if total_runs > 0 else 0
                else:
                    rates[(k_val, c_val)] = 0
        best_kc = max(rates, key=rates.get)
        best_label = f"k={best_kc[0]}, c={best_kc[1]}"

        print(f"| **{prob}** | {cells[(4,1)]} | {cells[(4,4)]} | "
              f"{cells[(8,1)]} | {cells[(8,4)]} | {best_label} |")

    # Overall
    total_cells = {}
    for k_val in [4, 8]:
        for c_val in [1, 4]:
            sel = sub[(sub["k"] == k_val) & (sub["c"] == c_val)]
            total_success = sel["n_success"].sum()
            total_runs = sel["n_runs"].sum()
            rate = total_success / total_runs * 100 if total_runs > 0 else 0
            total_cells[(k_val, c_val)] = f"**{rate:.1f}%**"
    print(f"| **Overall** | {total_cells[(4,1)]} | {total_cells[(4,4)]} | "
          f"{total_cells[(8,1)]} | {total_cells[(8,4)]} | |")
    print()


def print_vid_analysis(df: pd.DataFrame, bc: pd.DataFrame):
    """Specific analysis for VID-based algorithms."""
    print("\n## VID Algorithm Analysis\n")

    vid_df = df[df["canonical_solver"] == "jt_vid"].copy()
    if vid_df.empty:
        print("*No VID results found.*\n")
        return

    print(f"Total VID runs: {len(vid_df)}\n")

    # VID evaluation cost
    print("### VID Probe Cost\n")
    print("| Problem | Dim | Probe Evals | Total Budget | Probe % | Mean Interactions |")
    print("|---------|-----|-------------|-------------|---------|-------------------|")
    for prob in PROBLEM_ORDER:
        for dim in PROBLEM_DIMS.get(prob, []):
            sel = vid_df[(vid_df["problem"] == prob) & (vid_df["dim"] == dim)]
            if sel.empty:
                continue
            vid_ev = sel["vid_evaluations"].mean()
            budget = sel["eval_limit"].iloc[0]
            pct = vid_ev / budget * 100
            n_interact = sel["n_interacting_pairs"].mean()
            print(f"| {prob} | {dim} | {vid_ev:.0f} | {budget:,} | {pct:.1f}% | {n_interact:.1f} |")
    print()

    # VID vs structured (a priori) comparison
    print("### VID vs A Priori Structure (jt_scaffold_direct)\n")
    print("| Problem | Dim | k | c | FIHC | scaffold_direct SR | scaffold_direct Med | jt_vid SR | jt_vid Med |")
    print("|---------|-----|---|---|------|--------------------|---------------------|-----------|------------|")

    for prob in PROBLEM_ORDER:
        for dim in PROBLEM_DIMS.get(prob, []):
            for fihc_val in [False, True]:
                for k_val in [4, 8]:
                    for c_val in [1]:
                        # scaffold_direct
                        sd = bc[
                            (bc["problem"] == prob) & (bc["dim"] == dim) &
                            (bc["canonical_solver"] == "jt_scaffold_direct") &
                            (bc["fihc"] == fihc_val) & (bc["k"] == k_val) & (bc["c"] == c_val)
                        ]
                        # jt_vid
                        vid = bc[
                            (bc["problem"] == prob) & (bc["dim"] == dim) &
                            (bc["canonical_solver"] == "jt_vid") &
                            (bc["fihc"] == fihc_val) & (bc["k"] == k_val) & (bc["c"] == c_val)
                        ]
                        if sd.empty and vid.empty:
                            continue

                        fihc_str = "Yes" if fihc_val else "No"

                        sd_sr = "—"
                        sd_med = "—"
                        if not sd.empty:
                            s = sd.iloc[0]
                            sd_sr = f"{int(s['n_success'])}/{int(s['n_runs'])}"
                            if s['n_success'] > 0:
                                sd_med = f"{int(s['median_evals_success']):,}"

                        vid_sr = "—"
                        vid_med = "—"
                        if not vid.empty:
                            v = vid.iloc[0]
                            vid_sr = f"{int(v['n_success'])}/{int(v['n_runs'])}"
                            if v['n_success'] > 0:
                                vid_med = f"{int(v['median_evals_success']):,}"

                        print(f"| {prob} | {dim} | {k_val} | {c_val} | {fihc_str} | "
                              f"{sd_sr} | {sd_med} | {vid_sr} | {vid_med} |")
    print()


def print_fihc_impact(summary: pd.DataFrame):
    """Compare fihc=0 vs fihc=1 for each algorithm family."""
    print("\n## FIHC Impact Analysis\n")

    print("| Problem | Dim | Algorithm | No FIHC SR | No FIHC Med | FIHC SR | FIHC Med | Effect |")
    print("|---------|-----|-----------|-----------|-------------|---------|----------|--------|")

    for prob in PROBLEM_ORDER:
        for dim in PROBLEM_DIMS.get(prob, []):
            for algo in sorted(summary["canonical_solver"].unique()):
                no_fihc = summary[
                    (summary["problem"] == prob) & (summary["dim"] == dim) &
                    (summary["canonical_solver"] == algo) & (summary["fihc"] == False)
                ]
                with_fihc = summary[
                    (summary["problem"] == prob) & (summary["dim"] == dim) &
                    (summary["canonical_solver"] == algo) & (summary["fihc"] == True)
                ]
                if no_fihc.empty or with_fihc.empty:
                    continue

                # Use best (k,c) config for each
                no_best = no_fihc.sort_values(
                    ["success_rate", "median_evals_success"], ascending=[False, True]
                ).iloc[0]
                with_best = with_fihc.sort_values(
                    ["success_rate", "median_evals_success"], ascending=[False, True]
                ).iloc[0]

                nsr = f"{int(no_best['n_success'])}/{int(no_best['n_runs'])}"
                wsr = f"{int(with_best['n_success'])}/{int(with_best['n_runs'])}"
                nmed = f"{int(no_best['median_evals_success']):,}" if no_best['n_success'] > 0 else "—"
                wmed = f"{int(with_best['median_evals_success']):,}" if with_best['n_success'] > 0 else "—"

                diff = with_best["success_rate"] - no_best["success_rate"]
                if diff > 0.05:
                    effect = "Beneficial"
                elif diff < -0.05:
                    effect = "Harmful"
                else:
                    effect = "Neutral"

                print(f"| {prob} | {dim} | `{algo}` | {nsr} | {nmed} | {wsr} | {wmed} | {effect} |")
    print()


def print_scaling_analysis(bc: pd.DataFrame, fihc: bool):
    """Print evaluation scaling across dimensions for key algorithms."""
    fihc_label = "With FIHC" if fihc else "Without FIHC"
    print(f"\n### Scaling Analysis ({fihc_label})\n")

    key_algos = ["jt_scaffold_direct", "jt_vid", "jt_boa", "jt_ebna_k2", "jt_sartre"]
    sub = bc[bc["fihc"] == fihc].copy()

    for prob in PROBLEM_ORDER:
        dims = PROBLEM_DIMS[prob]
        print(f"\n**{prob}:**\n")
        print("| Algorithm | " + " | ".join(f"n={d}" for d in dims) + " |")
        print("|-----------|" + "|".join("------" for _ in dims) + "|")
        for algo in key_algos:
            row = f"| `{algo}` |"
            for d in dims:
                cell = sub[(sub["canonical_solver"] == algo) & (sub["problem"] == prob) & (sub["dim"] == d)]
                if cell.empty:
                    row += " — |"
                    continue
                c = cell.iloc[0]
                ns = int(c["n_success"])
                nr = int(c["n_runs"])
                if ns > 0:
                    med = int(c["median_evals_success"])
                    marker = "*" if ns < nr else ""
                    row += f" {ns}/{nr}  {med:,}{marker} |"
                else:
                    row += f" 0/{nr} ({c['mean_fitness']:.3f}) |"
            print(row)
    print()


def print_runtime_ranking(df: pd.DataFrame, fihc: bool):
    """Rank algorithms by median wall-clock runtime."""
    fihc_label = "With FIHC" if fihc else "Without FIHC"
    print(f"\n### Runtime Ranking ({fihc_label})\n")

    sub = df[df["fihc"] == fihc].copy()
    rt = sub.groupby("canonical_solver").agg(
        median_runtime=("elapsed_seconds", "median"),
        mean_runtime=("elapsed_seconds", "mean"),
    ).reset_index().sort_values("median_runtime")

    print("| Rank | Algorithm | Median Runtime (s) |")
    print("|:----:|:----------|:------------------:|")
    for i, (_, row) in enumerate(rt.iterrows(), 1):
        print(f"| {i} | `{row['canonical_solver']}` | {row['median_runtime']:.2f}s |")
    print()


def main():
    results_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DIR

    if not os.path.isdir(results_dir):
        print(f"Error: {results_dir} does not exist", file=sys.stderr)
        sys.exit(1)

    # Load
    df = load_results(results_dir)
    if df.empty:
        print("No results found.", file=sys.stderr)
        sys.exit(1)

    # Save raw CSV
    csv_path = os.path.join(results_dir, "structured_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved raw results to {csv_path}", file=sys.stderr)

    # Summarize
    summary = summarize(df)
    summary_path = os.path.join(results_dir, "structured_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"Saved summary to {summary_path} ({len(summary)} rows)", file=sys.stderr)

    # Best config per algo
    bc = best_config_per_algo(summary)
    bc_path = os.path.join(results_dir, "structured_best_config.csv")
    bc.to_csv(bc_path, index=False)
    print(f"Saved best configs to {bc_path} ({len(bc)} rows)", file=sys.stderr)

    # ===== Print analysis =====
    print("# Structured JT EDAs with A Priori Interaction Matrix: Comparative Analysis\n")

    n_total = len(df)
    n_algos = df["canonical_solver"].nunique()
    n_probs = df["problem"].nunique()
    n_dims = df.groupby(["problem", "dim"]).ngroups
    has_fihc = df["fihc"].any()
    has_vid = (df["canonical_solver"] == "jt_vid").any()

    print(f"**Date:** October 2026  ")
    print(f"**Data:** {n_total:,} runs of {n_algos} JT EDA variants across "
          f"{n_probs} problems, {n_dims} dimensions, "
          f"k∈{{4,8}}, c∈{{1,4}}, fihc∈{{0,1}}, 10 seeds.  ")
    print(f"**Evaluation budgets:** 50,000 (n≤36), 200,000 (37≤n≤84), 500,000 (n≥100).  ")
    print()

    # Overview stats
    print("## Overview\n")
    print(f"- Total result files: {n_total:,}")
    print(f"- Algorithms: {sorted(df['canonical_solver'].unique())}")
    print(f"- Problems: {sorted(df['problem'].unique())}")
    print(f"- FIHC variants: {sorted(df['fihc'].unique())}")
    if has_vid:
        n_vid = (df["canonical_solver"] == "jt_vid").sum()
        print(f"- VID (probe-based) runs: {n_vid}")
    print()

    # --- Scenario A: Without FIHC ---
    print("---\n")
    print("## Scenario A: Without Local Search (fihc=0)\n")

    print("### Success Rate and Median Evaluations to Success\n")
    for prob in PROBLEM_ORDER:
        dims = PROBLEM_DIMS[prob]
        print_success_table(bc, prob, fihc=False, dims=dims)

    print_reliability_ranking(bc, fihc=False)
    print_parameter_analysis(summary, fihc=False)
    print_scaling_analysis(bc, fihc=False)
    print_runtime_ranking(df, fihc=False)

    # --- Scenario B: With FIHC ---
    if has_fihc:
        print("---\n")
        print("## Scenario B: With Local Search (fihc=1)\n")

        print("### Success Rate and Median Evaluations to Success\n")
        for prob in PROBLEM_ORDER:
            dims = PROBLEM_DIMS[prob]
            print_success_table(bc, prob, fihc=True, dims=dims)

        print_reliability_ranking(bc, fihc=True)
        print_parameter_analysis(summary, fihc=True)
        print_scaling_analysis(bc, fihc=True)

        print_fihc_impact(summary)

    # --- VID analysis ---
    if has_vid:
        print("---\n")
        print_vid_analysis(df, summary)

    # --- Executive Summary ---
    print("---\n")
    print("## Executive Summary\n")

    # Compute overall success rates per algo
    for fihc_val in [False, True]:
        if fihc_val and not has_fihc:
            continue
        fihc_label = "Without FIHC" if not fihc_val else "With FIHC"
        sub_bc = bc[bc["fihc"] == fihc_val]
        print(f"\n### Overall Performance ({fihc_label})\n")
        print("| Algorithm | Family | 100% SR Instances | >=50% SR Instances | Avg Best Fitness |")
        print("|-----------|--------|:-----------------:|:------------------:|:----------------:|")
        for algo in sorted(sub_bc["canonical_solver"].unique()):
            a_data = sub_bc[sub_bc["canonical_solver"] == algo]
            family = ALGO_FAMILIES.get(algo, "?")
            n100 = int((a_data["success_rate"] >= 1.0 - 1e-9).sum())
            n50 = int((a_data["success_rate"] >= 0.5 - 1e-9).sum())
            avg_fit = a_data["mean_fitness"].mean()
            print(f"| `{algo}` | {family} | {n100} | {n50} | {avg_fit:.4f} |")
    print()


if __name__ == "__main__":
    main()
