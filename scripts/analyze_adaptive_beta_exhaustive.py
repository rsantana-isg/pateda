#!/usr/bin/env python3
"""Analysis and LaTeX Table Generator for PBO Adaptive Boltzmann Exhaustive Benchmark.

Parses all runs from results/pbo_adaptive_beta_exhaustive, extracts performance
metrics (success rates, evaluations, best fitness) across all 25 PBO functions at dim=64
under N=10n and N=50n scales, compares against static baselines, and generates
formatted LaTeX tables and figures for the technical report.
"""
import glob
import json
import os
import re
import sys
import numpy as np
import pandas as pd
from scipy import stats

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from pateda.algorithms.jts import parse_tag, format_tag

EXP_DIR = os.path.join(_ROOT, "results", "pbo_adaptive_beta_exhaustive")
REP_DIR = os.path.join(_ROOT, "results", "pbo_adaptive_beta_exhaustive_report")
TAB_DIR = os.path.join(REP_DIR, "tables")
FIG_DIR = os.path.join(REP_DIR, "figures")
os.makedirs(TAB_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# Ground truth / empirical optimum for dim=16, 64, 100 (from PBO benchmark & previous studies)
FMAX_BY_DIM = {
    16: {
        1: 16.0, 2: 16.0, 3: 136.0, 4: 8.0, 5: 14.0,
        6: 5.0, 7: 16.0, 8: 9.0, 9: 16.0, 10: 16.0,
        11: 8.0, 12: 14.0, 13: 5.0, 14: 16.0, 15: 9.0,
        16: 16.0, 17: 16.0, 18: 5.333333333333333, 19: 16.0, 20: 32.0,
        21: 48.0, 22: 8.0, 23: 4.0, 24: 3.8, 25: -0.2485364927554207
    },
    64: {
        1: 64.0, 2: 64.0, 3: 2080.0, 4: 32.0, 5: 57.0,
        6: 21.0, 7: 64.0, 8: 33.0, 9: 64.0, 10: 64.0,
        11: 32.0, 12: 57.0, 13: 21.0, 14: 64.0, 15: 33.0,
        16: 64.0, 17: 64.0, 18: 5.953488372093023, 19: 64.0, 20: 128.0,
        21: 192.0, 22: 32.0, 23: 8.0, 24: 12.6, 25: -0.3306365310284363
    },
    100: {
        1: 100.0, 2: 100.0, 3: 5050.0, 4: 50.0, 5: 90.0,
        6: 33.0, 7: 100.0, 8: 51.0, 9: 100.0, 10: 100.0,
        11: 50.0, 12: 90.0, 13: 33.0, 14: 100.0, 15: 51.0,
        16: 100.0, 17: 100.0, 18: 5.070993914807302, 19: 100.0, 20: 200.0,
        21: 300.0, 22: 50.0, 23: 10.0, 24: 20.0, 25: -0.2920664942739842
    }
}
FMAX_64 = FMAX_BY_DIM[64]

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

VARIANTS_ORDER = [
    # Single Scaffold
    "scaffold_fps", "scaffold_vfs", "scaffold_ess", "scaffold_dual", "scaffold_rtr",
    # TriScaffold Triples
    "tri_scaf_base", "tri_scaf_s4_spec", "tri_scaf_s4_shared", "tri_scaf_s5_local", "tri_scaf_s5_window",
    "tri_scaf_t4", "tri_scaf_t5", "tri_scaf_t6", "tri_scaf_t7", "tri_scaf_t8", "tri_scaf_t9", "tri_scaf_t10",
]

VARIANT_PRETTY = {
    "scaffold_fps": "Single Scaffold (FPS S1)",
    "scaffold_vfs": "Single Scaffold (VFS S2)",
    "scaffold_ess": "Single Scaffold (ESS S3)",
    "scaffold_dual": "Single Scaffold (Dual S4)",
    "scaffold_rtr": "Single Scaffold (RTR S5)",
    "tri_scaf_base": "TriScaffold T1 (FPS+VFS+ESS)",
    "tri_scaf_s4_spec": "TriScaffold T2 (FPS+VFS+Dual)",
    "tri_scaf_s4_shared": "TriScaffold T2-Shared (FPS+VFS+Dual-Shared)",
    "tri_scaf_s5_local": "TriScaffold T3 (FPS+VFS+RTR)",
    "tri_scaf_s5_window": "TriScaffold T3-Window (FPS+VFS+RTR-Window)",
    "tri_scaf_t4": "TriScaffold T4 (FPS+ESS+Dual)",
    "tri_scaf_t5": "TriScaffold T5 (FPS+ESS+RTR)",
    "tri_scaf_t6": "TriScaffold T6 (FPS+Dual+RTR)",
    "tri_scaf_t7": "TriScaffold T7 (VFS+ESS+Dual)",
    "tri_scaf_t8": "TriScaffold T8 (VFS+ESS+RTR)",
    "tri_scaf_t9": "TriScaffold T9 (VFS+Dual+RTR)",
    "tri_scaf_t10": "TriScaffold T10 (ESS+Dual+RTR)",
}

DIR_RE = re.compile(
    r"^(?P<tag>jts-.+)_f(?P<fid>\d+)_dim(?P<dim>\d+)_p(?P<pop>\d+)_c(?P<cap>\d+)_i(?P<inst>\d+)_s(?P<seed>\d+)$"
)


def load_all_runs():
    rows = []
    trace_rows = []
    subdirs = [d for d in os.listdir(EXP_DIR) if os.path.isdir(os.path.join(EXP_DIR, d))]

    for d in subdirs:
        m = DIR_RE.match(d)
        if not m:
            continue
        folder_path = os.path.join(EXP_DIR, d)
        tag = m["tag"]
        fid = int(m["fid"])
        dim = int(m["dim"])
        pop = int(m["pop"])
        cap = int(m["cap"])
        inst = int(m["inst"])
        seed = int(m["seed"])
        scale = f"N={pop//dim}n"

        # Determine variant key from tag
        v_key = None
        if "MEM.s" in tag:
            if "boltz_fps" in tag: v_key = "scaffold_fps"
            elif "boltz_vfs" in tag: v_key = "scaffold_vfs"
            elif "boltz_ess" in tag: v_key = "scaffold_ess"
            elif "boltz_dual" in tag: v_key = "scaffold_dual"
            elif "boltz_rtr" in tag: v_key = "scaffold_rtr"
        elif "tri_scaffold" in tag:
            if "multi_beta" in tag: v_key = "tri_scaf_base"
            elif "multi_s4_spec" in tag: v_key = "tri_scaf_s4_spec"
            elif "multi_s4_shared" in tag: v_key = "tri_scaf_s4_shared"
            elif "multi_s5_local" in tag: v_key = "tri_scaf_s5_local"
            elif "multi_s5_window" in tag: v_key = "tri_scaf_s5_window"
            elif "multi_t4" in tag: v_key = "tri_scaf_t4"
            elif "multi_t5" in tag: v_key = "tri_scaf_t5"
            elif "multi_t6" in tag: v_key = "tri_scaf_t6"
            elif "multi_t7" in tag: v_key = "tri_scaf_t7"
            elif "multi_t8" in tag: v_key = "tri_scaf_t8"
            elif "multi_t9" in tag: v_key = "tri_scaf_t9"
            elif "multi_t10" in tag: v_key = "tri_scaf_t10"

        if v_key is None:
            continue

        fmax = FMAX_BY_DIM.get(dim, {}).get(fid, np.nan)

        # Parse IOHprofiler JSON
        ioh_files = glob.glob(os.path.join(folder_path, "IOHprofiler_*.json"))
        if ioh_files:
            try:
                with open(ioh_files[0], "r") as f:
                    js = json.load(f)
                runs = js["scenarios"][0]["runs"]
                for i, r in enumerate(runs):
                    best_y = float(r["best"]["y"])
                    first_evals = int(r["best"]["evals"])
                    total_evals = int(r.get("evals", cap))
                    success = bool(np.isclose(best_y, fmax, atol=1e-5) or (best_y >= fmax - 1e-5))

                    rows.append({
                        "variant": v_key,
                        "label": VARIANT_PRETTY.get(v_key, v_key),
                        "family": "SingleScaffold" if "scaffold" in v_key else "TriScaffold",
                        "fid": fid,
                        "fn_name": FN_NAMES.get(fid, f"f{fid}"),
                        "fn_class": FN_CLASSES.get(fid, "Other"),
                        "dim": dim,
                        "scale": scale,
                        "pop": pop,
                        "cap": cap,
                        "run_idx": i,
                        "best_y": best_y,
                        "fmax": fmax,
                        "success": success,
                        "first_hit_evals": first_evals if success else np.nan,
                        "total_evals": total_evals,
                    })
            except Exception as e:
                pass

        # Parse jts_trace.json
        trace_path = os.path.join(folder_path, "jts_trace.json")
        if os.path.exists(trace_path):
            try:
                with open(trace_path, "r") as f:
                    tj = json.load(f)
                for rk, rr in tj.get("runs", {}).items():
                    tr = rr.get("trace", [])
                    lt = rr.get("learn_trace", [])
                    bh = rr.get("beta_history", [])

                    # Parse beta trajectory
                    all_betas = []
                    last_betas = []
                    if lt:
                        for entry in lt:
                            bs = entry.get("betas", [])
                            if bs:
                                all_betas.extend(bs)
                                last_betas = bs
                    elif bh:
                        if isinstance(bh[0], list):
                            for b_sub in bh:
                                all_betas.extend(b_sub)
                            last_betas = [b_sub[-1] for b_sub in bh if b_sub]
                        else:
                            all_betas = list(bh)
                            last_betas = [bh[-1]] if bh else []

                    # Parse acceptance rate
                    acc_hist = rr.get("rtr_acc_history", [])
                    if not acc_hist and tr:
                        acc_hist = [
                            float(np.sum(t.get("n_improved_gen", [0]))) / max(1, float(np.sum(t.get("n_sampled_gen", [1]))))
                            for t in tr if "n_sampled_gen" in t
                        ]

                    gens_count = len(lt) if lt else (len(tr) if tr else len(bh))
                    if gens_count == 0:
                        continue

                    trace_rows.append({
                        "variant": v_key,
                        "fid": fid,
                        "scale": scale,
                        "run_idx": int(rk) - 1,
                        "gens": gens_count,
                        "beta_mean": float(np.mean(all_betas)) if all_betas else np.nan,
                        "beta_last": float(np.mean(last_betas)) if last_betas else np.nan,
                        "acc_mean": float(np.mean(acc_hist)) if acc_hist else np.nan,
                    })
            except Exception:
                pass

    df_runs = pd.DataFrame(rows)
    df_trace = pd.DataFrame(trace_rows)
    return df_runs, df_trace


def load_static_baselines(dims=(16, 64, 100)):
    """Loads static baseline reference runs from results/pbo_tri_model_boltz_b2.0_report/all_runs.csv."""
    base_file = os.path.join(_ROOT, "results", "pbo_tri_model_boltz_b2.0_report", "all_runs.csv")
    if not os.path.exists(base_file):
        return pd.DataFrame()
    df = pd.read_csv(base_file)
    df = df[df["dimension"].isin(dims)]
    df["scale"] = df.apply(lambda r: f"N={int(round(r['pop']/r['dimension']))}n", axis=1)
    df = df[df["scale"].isin(["N=10n", "N=50n"])]

    # Filter to static baseline configs of interest:
    # 1. Single scaffold beta=2.0 (MEM.s)
    # 2. TriModel hybrid beta=2.0 (hyb_improvement)
    scaf_b2 = df[df["tag"].str.contains("boltz2.0") & df["tag"].str.contains("MEM.s")].copy()
    scaf_b2["variant"] = "static_scaffold_b2"
    scaf_b2["label"] = "Static Single Scaffold (beta=2.0)"
    scaf_b2["family"] = "StaticBaseline"

    trimodel_b2 = df[df["tag"].str.contains("boltz2.0") & df["tag"].str.contains("SPLIT.improvement") & df["tag"].str.contains("hyb")].copy()
    trimodel_b2["variant"] = "static_trimodel_b2"
    trimodel_b2["label"] = "Static TriModel (beta=2.0)"
    trimodel_b2["family"] = "StaticBaseline"

    combined = pd.concat([scaf_b2, trimodel_b2], ignore_index=True)
    combined["fid"] = combined["function_id"]
    combined["dim"] = combined["dimension"]
    combined["fn_name"] = combined["fid"].map(FN_NAMES)
    combined["fn_class"] = combined["fid"].map(FN_CLASSES)
    combined["success"] = combined["reached_best"]
    return combined


def compute_summaries(df):
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    # Cell-level aggregation (fid x variant x dim x scale)
    cell = df.groupby(["variant", "label", "family", "dim", "scale", "fid"]).agg(
        success_rate=("success", "mean"),
        mean_evals=("first_hit_evals", lambda s: s.mean(skipna=True)),
        all_evals=("total_evals", "mean"),
        runs_count=("success", "count")
    ).reset_index()

    # Scale-level aggregation (variant x dim x scale across all 25 functions)
    scale_summary = cell.groupby(["variant", "label", "family", "dim", "scale"]).agg(
        mean_success=("success_rate", "mean"),
        solved_functions=("success_rate", lambda s: (s > 0.0).sum()),
        perfect_functions=("success_rate", lambda s: (s == 1.0).sum()),
        mean_evals_solved=("mean_evals", lambda s: s.mean(skipna=True)),
    ).reset_index()

    def build_dim_overall(d_val):
        sub = scale_summary[scale_summary["dim"] == d_val]
        if sub.empty:
            return pd.DataFrame()
        ov = sub.pivot(index=["variant", "label", "family"], columns="scale", values=["mean_success", "mean_evals_solved"])
        ov.columns = [f"{col[0]}_{col[1]}" for col in ov.columns]
        ov = ov.reset_index()
        ov["dim"] = d_val
        ov["mean_success_all"] = 0.5 * (ov.get("mean_success_N=10n", 0) + ov.get("mean_success_N=50n", 0))
        ov = ov.sort_values("mean_success_all", ascending=False).reset_index(drop=True)
        ov["rank"] = ov.index + 1
        return ov

    overall_64 = build_dim_overall(64)
    overall_16 = build_dim_overall(16)
    overall_100 = build_dim_overall(100)

    # Scaling comparison table (dim 16 vs dim 64)
    if not overall_16.empty and not overall_64.empty:
        m16 = overall_16[["variant", "label", "family", "mean_success_N=10n", "mean_success_N=50n", "mean_success_all"]].copy()
        m64 = overall_64[["variant", "label", "family", "mean_success_N=10n", "mean_success_N=50n", "mean_success_all"]].copy()
        scaling = m64.merge(m16, on=["variant", "label", "family"], suffixes=("_64", "_16"))
        scaling["mean_all_dims"] = 0.5 * (scaling["mean_success_all_64"] + scaling["mean_success_all_16"])
        scaling = scaling.sort_values("mean_all_dims", ascending=False).reset_index(drop=True)
        scaling["rank_combined"] = scaling.index + 1
    else:
        scaling = pd.DataFrame()

    return cell, scale_summary, overall_64, overall_16, overall_100, scaling


def format_latex_tables(cell, scale_summary, overall_64, overall_16, overall_100, scaling):
    # Helper to write summary table
    def write_summary_table(ov, dim_val, filename, caption, label):
        if ov.empty:
            return
        tex_rows = []
        for _, r in ov.iterrows():
            s10 = f"{r.get('mean_success_N=10n', 0.0):.3f}"
            s50 = f"{r.get('mean_success_N=50n', 0.0):.3f}"
            s_all = f"{r.get('mean_success_all', 0.0):.3f}"
            e10 = f"{r.get('mean_evals_solved_N=10n', np.nan):,.0f}" if not pd.isna(r.get('mean_evals_solved_N=10n')) else "--"
            e50 = f"{r.get('mean_evals_solved_N=50n', np.nan):,.0f}" if not pd.isna(r.get('mean_evals_solved_N=50n')) else "--"
            tex_rows.append(f"{r['rank']} & {r['label']} & {r['family']} & {s10} & {s50} & \\textbf{{{s_all}}} & {e10} & {e50} \\\\")

        tex_out = r"""\begin{table}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{rllccccc}
\toprule
Rank & Variant & Family & $N=10n$ & $N=50n$ & Overall & Evals ($10n$) & Evals ($50n$) \\
\midrule
""" + "\n".join(tex_rows) + r"""
\bottomrule
\end{tabular}
\caption{""" + caption + r"""}
\label{""" + label + r"""}
\end{table}
"""
        with open(os.path.join(TAB_DIR, filename), "w") as f:
            f.write(tex_out)

    # Helper for TriScaffold ranking table
    def write_triples_table(ov, filename, caption, label):
        if ov.empty:
            return
        triples = ov[ov["family"] == "TriScaffold"].copy()
        triples = triples.sort_values("mean_success_all", ascending=False).reset_index(drop=True)
        triples["rank_tri"] = triples.index + 1
        t_rows = []
        for _, r in triples.iterrows():
            s10 = f"{r.get('mean_success_N=10n', 0.0):.3f}"
            s50 = f"{r.get('mean_success_N=50n', 0.0):.3f}"
            s_all = f"{r.get('mean_success_all', 0.0):.3f}"
            t_rows.append(f"{r['rank_tri']} & {r['label']} & {s10} & {s50} & \\textbf{{{s_all}}} \\\\")

        tex_out = r"""\begin{table}[htbp]
\centering
\small
\setlength{\tabcolsep}{8pt}
\begin{tabular}{rlccc}
\toprule
Rank & TriScaffold Configuration & $N=10n$ & $N=50n$ & Overall Success \\
\midrule
""" + "\n".join(t_rows) + r"""
\bottomrule
\end{tabular}
\caption{""" + caption + r"""}
\label{""" + label + r"""}
\end{table}
"""
        with open(os.path.join(TAB_DIR, filename), "w") as f:
            f.write(tex_out)

    # Write dim 64 tables
    write_summary_table(
        overall_64, 64, "tab_overall_summary.tex",
        "Overall success rate and efficiency across the 25 PBO functions ($n=64$, 5 runs/cell) for all 17 adaptive Boltzmann variants and static baselines.",
        "tab:overall_summary"
    )
    write_triples_table(
        overall_64, "tab_triscaffold_ranking.tex",
        "Ranking of the TriScaffold multi-temperature ensembles across all 25 PBO functions ($n=64$).",
        "tab:triscaffold_ranking"
    )

    # Write dim 16 tables
    if not overall_16.empty:
        write_summary_table(
            overall_16, 16, "tab_overall_summary_dim16.tex",
            "Overall success rate and efficiency across the 25 PBO functions ($n=16$, 5 runs/cell) for all 17 adaptive Boltzmann variants and static baselines.",
            "tab:overall_summary_dim16"
        )
        write_triples_table(
            overall_16, "tab_triscaffold_ranking_dim16.tex",
            "Ranking of the TriScaffold multi-temperature ensembles across all 25 PBO functions ($n=16$).",
            "tab:triscaffold_ranking_dim16"
        )

    # Write dim 100 tables
    if not overall_100.empty:
        write_summary_table(
            overall_100, 100, "tab_overall_summary_dim100.tex",
            "Overall success rate and efficiency across the 25 PBO functions ($n=100$, 5 runs/cell) for evaluated adaptive Boltzmann variants and static baselines.",
            "tab:overall_summary_dim100"
        )
        write_triples_table(
            overall_100, "tab_triscaffold_ranking_dim100.tex",
            "Ranking of the TriScaffold multi-temperature ensembles across all 25 PBO functions ($n=100$).",
            "tab:triscaffold_ranking_dim100"
        )

    # Write Dimensional Scaling Comparison Table (dim 16 vs dim 64)
    if not scaling.empty:
        s_rows = []
        for _, r in scaling.iterrows():
            s16_10 = f"{r['mean_success_N=10n_16']:.3f}"
            s16_50 = f"{r['mean_success_N=50n_16']:.3f}"
            s16_all = f"{r['mean_success_all_16']:.3f}"
            s64_10 = f"{r['mean_success_N=10n_64']:.3f}"
            s64_50 = f"{r['mean_success_N=50n_64']:.3f}"
            s64_all = f"{r['mean_success_all_64']:.3f}"
            s_comb = f"{r['mean_all_dims']:.3f}"
            s_rows.append(
                f"{r['rank_combined']} & {r['label']} & {s16_10} & {s16_50} & {s16_all} & "
                f"{s64_10} & {s64_50} & {s64_all} & \\textbf{{{s_comb}}} \\\\"
            )

        tex_scaling = r"""\begin{table}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{rlccccccc}
\toprule
& & \multicolumn{3}{c}{$n=16$} & \multicolumn{3}{c}{$n=64$} & Combined \\
\cmidrule(lr){3-5} \cmidrule(lr){6-8}
Rank & Variant & $N=10n$ & $N=50n$ & Mean & $N=10n$ & $N=50n$ & Mean & All Regimes \\
\midrule
""" + "\n".join(s_rows) + r"""
\bottomrule
\end{tabular}
\caption{Multi-dimensional performance scaling across the 25 PBO functions: comparing $n=16$ (sample-compact) and $n=64$ (full-scale) across both population regimes ($N=10n$ and $N=50n$).}
\label{tab:dim_scaling}
\end{table}
"""
        with open(os.path.join(TAB_DIR, "tab_dim_scaling.tex"), "w") as f:
            f.write(tex_scaling)


def main():
    print(f"Loading runs from: {EXP_DIR}")
    df_runs, df_trace = load_all_runs()
    print(f"Loaded {len(df_runs)} completed run records, {len(df_trace)} trace records.")

    # Load static baselines
    df_base = load_static_baselines()
    if not df_base.empty:
        print(f"Loaded {len(df_base)} static baseline run records.")
        df_all = pd.concat([df_runs, df_base], ignore_index=True)
    else:
        df_all = df_runs

    if df_all.empty:
        print("No completed runs found yet.")
        return

    # Compute summaries
    cell, scale_summary, overall_64, overall_16, overall_100, scaling = compute_summaries(df_all)

    # Save CSVs
    cell.to_csv(os.path.join(TAB_DIR, "cell_performance.csv"), index=False)
    scale_summary.to_csv(os.path.join(TAB_DIR, "scale_summary.csv"), index=False)
    overall_64.to_csv(os.path.join(TAB_DIR, "overall_summary.csv"), index=False)
    if not overall_16.empty:
        overall_16.to_csv(os.path.join(TAB_DIR, "overall_summary_dim16.csv"), index=False)
    if not overall_100.empty:
        overall_100.to_csv(os.path.join(TAB_DIR, "overall_summary_dim100.csv"), index=False)
    if not scaling.empty:
        scaling.to_csv(os.path.join(TAB_DIR, "dim_scaling_summary.csv"), index=False)
    print(f"Saved summary CSVs to {TAB_DIR}")

    # Format LaTeX tables
    format_latex_tables(cell, scale_summary, overall_64, overall_16, overall_100, scaling)
    print(f"Generated LaTeX tables in {TAB_DIR}")

    # Print top 5 preview (dim 64)
    print("\nTop 5 Variants by Overall Success Rate (dim=64):")
    cols_show = ["rank", "label", "family", "mean_success_N=10n", "mean_success_N=50n", "mean_success_all"]
    avail_cols = [c for c in cols_show if c in overall_64.columns]
    print(overall_64[avail_cols].head(10).to_string(index=False))

    if not overall_16.empty:
        print("\nTop 5 Variants by Overall Success Rate (dim=16):")
        cols_show = ["rank", "label", "family", "mean_success_N=10n", "mean_success_N=50n", "mean_success_all"]
        avail_cols = [c for c in cols_show if c in overall_16.columns]
        print(overall_16[avail_cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
