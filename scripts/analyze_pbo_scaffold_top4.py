"""
analyze_pbo_scaffold_top4.py -- focused comparison of 4 selected algorithms
from the PBO scaffold experiments: P3, JTS-MPC-DiagBP, JTS-AccNMI-G, JTS-NMI-G.

Generates readable tables (4 algorithm columns, portrait orientation with
adequate font sizes) and per-function ECDF/convergence figures.

Usage:
    python3 scripts/analyze_pbo_scaffold_top4.py [data_root] [out_dir]
"""
from __future__ import annotations
import os
import re
import sys
import glob
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as scipy_stats

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = os.path.join(_ROOT, "results", "pbo_scaffold_cluster")
DEFAULT_OUT = os.path.join(_ROOT, "results", "pbo_scaffold_top4")

SELECTED_ALGS = [
    "P3",
    "jt_scaffold_mpc_diagnosed_accumbp",
    "jt_scaffold_accumnmi_gtest",
    "jt_scaffold_nmi_gtest",
]

SHORT = {
    "P3": "P3",
    "jt_scaffold_mpc_diagnosed_accumbp": "MPC-DiagBP",
    "jt_scaffold_accumnmi_gtest": "AccNMI-G",
    "jt_scaffold_nmi_gtest": "NMI-G",
}

COLORS = {
    "P3": "#333333",
    "jt_scaffold_mpc_diagnosed_accumbp": "#C44E52",
    "jt_scaffold_accumnmi_gtest": "#DD8452",
    "jt_scaffold_nmi_gtest": "#4C72B0",
}

POP_MULTS = [10, 50]
POP_LABELS = {10: "10n", 50: "50n"}
EXP_RUNS = 5
DIR_RE = re.compile(
    r"^(?P<alg>(?:jt_scaffold_\w+|P3|LT_GOMEA))"
    r"_f(?P<fid>\d+)_dim(?P<dim>\d+)_p(?P<pop>\d+)_s(?P<seed>\d+)$"
)

plt.rcParams.update({
    "font.size": 13, "axes.labelsize": 15,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10,
})


def pop_mult_of(dim, pop):
    if dim == 0:
        return 0
    m = pop // dim
    return m if m in POP_MULTS else 0


# ---------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------
def scan_jobs(root):
    run_rows = []
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if not os.path.isdir(p):
            continue
        m = DIR_RE.match(d)
        if not m:
            continue
        alg = m["alg"]
        if alg not in SELECTED_ALGS:
            continue
        fid, dim, pop, seed = int(m["fid"]), int(m["dim"]), int(m["pop"]), int(m["seed"])
        pmult = pop_mult_of(dim, pop)
        js = glob.glob(os.path.join(p, "*.json"))
        if not js:
            continue
        try:
            J = json.load(open(js[0]))
            fname = J.get("function_name")
            for ri, r in enumerate(J["scenarios"][0]["runs"]):
                run_rows.append(dict(
                    algorithm=alg, function_id=fid, function_name=fname,
                    dimension=dim, pop_size=pop, pop_mult=pmult, seed=seed,
                    run_idx=ri, best_y=float(r["best"]["y"]),
                    evals=int(r.get("evals", 0))))
        except Exception:
            pass
    return pd.DataFrame(run_rows)


def add_quality_success(runs):
    runs = runs.copy()
    g = runs.groupby(["function_id", "dimension", "pop_mult"])["best_y"]
    fmin = g.transform("min")
    fmax = g.transform("max")
    span = (fmax - fmin).replace(0, np.nan)
    runs["norm_quality"] = ((runs["best_y"] - fmin) / span).fillna(1.0)
    runs["reached_best"] = np.isclose(runs["best_y"], fmax)
    return runs


# ---------------------------------------------------------------------------
# Tables (portrait, readable font)
# ---------------------------------------------------------------------------
def _tex(s):
    return str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_")


def fn_label(runs, fid):
    nm = runs.loc[runs["function_id"] == fid, "function_name"].dropna()
    nm = nm.iloc[0] if len(nm) else ""
    return f"f{fid} {nm}"


def write_final_table(runs, out, dim, pmult):
    sub = runs[(runs["dimension"] == dim) & (runs["pop_mult"] == pmult)]
    if sub.empty:
        return
    plabel = POP_LABELS[pmult]
    grp = sub.groupby(["function_id", "algorithm"])["best_y"]
    mean = grp.mean().unstack()
    std = grp.std().unstack()
    cols = [a for a in SELECTED_ALGS if a in mean.columns]
    mean, std = mean[cols], std[cols]
    best = {int(f): mean.loc[f].max() for f in mean.index}

    lines = [
        f"% Final best fitness, pop={plabel}, n={dim}.",
        "\\small",
        "\\setlength{\\tabcolsep}{5pt}",
        "\\begin{tabular}{l" + "r" * len(cols) + "}",
        "\\hline",
        "Function & " + " & ".join(SHORT[c] for c in cols) + " \\\\",
        "\\hline",
    ]
    for f in mean.index:
        cells = []
        for a in cols:
            m = mean.loc[f, a]
            if np.isnan(m):
                cells.append("--")
                continue
            s = std.loc[f, a]
            s = 0.0 if np.isnan(s) else s
            body = f"{m:.2f} \\pm {s:.2f}"
            if np.isclose(m, best[int(f)]):
                cells.append(f"$\\mathbf{{{body}}}$")
            else:
                cells.append(f"${body}$")
        label = fn_label(runs, int(f))
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]

    path = os.path.join(out, "tables", f"final_{plabel}_dim{dim}.tex")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def write_aocc_table(aocc_df, out, dim, pmult):
    plabel = POP_LABELS[pmult]
    if aocc_df.empty:
        return
    piv = aocc_df.pivot_table(index="function_id", columns="algorithm",
                               values="AOCC")
    cols = [a for a in SELECTED_ALGS if a in piv.columns]
    piv = piv[cols]
    best = {int(f): piv.loc[f].max() for f in piv.index}

    lines = [
        f"% AOCC (higher better), pop={plabel}, n={dim}.",
        "\\setlength{\\tabcolsep}{10pt}",
        "\\begin{tabular}{l" + "r" * len(cols) + "}",
        "\\hline",
        "Function & " + " & ".join(SHORT[c] for c in cols) + " \\\\",
        "\\hline",
    ]
    for f in piv.index:
        cells = []
        for a in cols:
            v = piv.loc[f, a]
            if np.isnan(v):
                cells.append("--")
            elif np.isclose(v, best[int(f)]):
                cells.append(f"$\\mathbf{{{v:.3f}}}$")
            else:
                cells.append(f"${v:.3f}$")
        lines.append(f"f{int(f)} & " + " & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]

    path = os.path.join(out, "tables", f"aocc_{plabel}_dim{dim}.tex")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def write_ranking_table(runs, out, dim):
    runs = runs.copy()
    runs["combo"] = runs["algorithm"] + "__" + runs["pop_mult"].astype(str) + "n"
    d = runs[runs["dimension"] == dim]
    combos = sorted(d["combo"].unique())
    piv = d.groupby(["function_id", "combo"])["best_y"].mean().unstack()
    piv = piv.reindex(columns=[c for c in combos if c in piv.columns])
    ranks = piv.rank(axis=1, ascending=False, method="average")
    avg_rank = ranks.mean(axis=0)
    mean_q = d.groupby("combo")["norm_quality"].mean()
    succ = d.groupby("combo")["reached_best"].mean()
    tab = pd.DataFrame({
        "avg_rank": avg_rank, "mean_norm_quality": mean_q,
        "success_rate": succ,
    }).sort_values("avg_rank")

    lines = [
        f"% Ranking of 4 algorithms x 2 pop sizes, n={dim}.",
        "\\setlength{\\tabcolsep}{10pt}",
        "\\begin{tabular}{lrrr}", "\\hline",
        "Algorithm (pop) & Avg.\\ rank & Norm.\\ quality & Success \\\\",
        "\\hline",
    ]
    for combo, r in tab.iterrows():
        alg, pop = combo.rsplit("__", 1)
        label = f"{SHORT[alg]} ({pop})"
        lines.append(f"{label} & {r['avg_rank']:.2f} & "
                     f"{r['mean_norm_quality']:.3f} & "
                     f"{r['success_rate']:.3f} \\\\")
    lines += ["\\hline", "\\end{tabular}"]

    path = os.path.join(out, "tables", f"ranking_dim{dim}.tex")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # Friedman
    complete = piv.dropna(axis=1, how="any")
    if complete.shape[1] >= 3 and complete.shape[0] >= 3:
        try:
            fr_stat, fr_p = scipy_stats.friedmanchisquare(
                *[complete[c].values for c in complete.columns])
        except Exception:
            fr_stat, fr_p = np.nan, np.nan
    else:
        fr_stat, fr_p = np.nan, np.nan
    with open(os.path.join(out, "tables", f"friedman_dim{dim}.txt"), "w") as fh:
        fh.write(f"Friedman across {complete.shape[1]} combinations "
                 f"({complete.shape[0]} functions, n={dim}):\n"
                 f"  chi2={fr_stat}, p={fr_p}\n")
    return tab


def write_success_table(runs, out, dims):
    runs = runs.copy()
    runs["combo"] = runs["algorithm"] + "__" + runs["pop_mult"].astype(str) + "n"
    sr = runs.groupby(["combo", "dimension"])["reached_best"].mean().unstack()

    lines = [
        "% Success rate per (algorithm, pop) x dimension.",
        "\\setlength{\\tabcolsep}{10pt}",
        "\\begin{tabular}{l" + "r" * len(dims) + "}", "\\hline",
        "Algorithm (pop) & " + " & ".join(f"$n={d}$" for d in dims) + " \\\\",
        "\\hline",
    ]
    for combo in sorted(sr.index):
        alg, pop = combo.rsplit("__", 1)
        label = f"{SHORT[alg]} ({pop})"
        cells = []
        for d in dims:
            v = sr.loc[combo, d] if d in sr.columns else np.nan
            if np.isnan(v):
                cells.append("--")
            else:
                cells.append(f"{v:.3f}")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    path = os.path.join(out, "tables", "success_rate.tex")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Figures: ECDF, convergence, ranking bar chart
# ---------------------------------------------------------------------------
def write_ecdf(runs, data_root, out, dims):
    from iohinspector import (DataManager, get_data_ecdf, get_sequence)
    import polars as pl

    def base_alg(name):
        if not isinstance(name, str):
            return "NA"
        m = re.match(r"^(.+?)_p\d+$", name)
        return m.group(1) if m else name

    fdir = os.path.join(out, "figures")
    os.makedirs(fdir, exist_ok=True)

    for dim in dims:
        fids = sorted(runs[runs["dimension"] == dim]["function_id"].unique())
        for pmult in POP_MULTS:
            plabel = POP_LABELS[pmult]
            pop = pmult * dim
            budget = pop * 101
            eval_values = get_sequence(1, budget, 50, scale_log=True,
                                       cast_to_int=True)
            ecdf_parts = []
            for fid in fids:
                mgr = DataManager()
                for alg in SELECTED_ALGS:
                    pattern = os.path.join(
                        data_root, f"{alg}_f{fid}_dim{dim}_p{pop}_s*")
                    for p in glob.glob(pattern):
                        if os.path.isdir(p) and glob.glob(os.path.join(p, "*.json")):
                            try:
                                mgr.add_folder(p)
                            except Exception:
                                pass
                if len(mgr.overview) == 0:
                    continue
                data = (mgr.select(function_ids=[int(fid)], dimensions=[int(dim)])
                        .load(monotonic=True, include_meta_data=True))
                if len(data) == 0:
                    continue
                lb, ub = float(data["raw_y"].min()), float(data["raw_y"].max())
                if ub <= lb:
                    continue
                ecdf_parts.append(get_data_ecdf(
                    data, maximization=True, scale_f_log=False,
                    f_min=lb, f_max=ub, eval_values=eval_values,
                    return_as_pandas=True))

            if not ecdf_parts:
                continue
            ecdf = pd.concat(ecdf_parts, ignore_index=True)
            ecdf = ecdf[ecdf["algorithm_name"].notna()].copy()
            ecdf["algorithm"] = ecdf["algorithm_name"].map(base_alg)
            ecdf = ecdf[ecdf["algorithm"].isin(SELECTED_ALGS)]
            agg = (ecdf.groupby(["evaluations", "algorithm"])["eaf"]
                   .mean().reset_index())
            fig, ax = plt.subplots(figsize=(7, 5))
            for alg in SELECTED_ALGS:
                grp = agg[agg["algorithm"] == alg]
                if grp.empty:
                    continue
                ax.plot(grp["evaluations"], grp["eaf"],
                        label=SHORT[alg], color=COLORS[alg], linewidth=2)
            ax.set_xscale("log")
            ax.set_xlabel("Evaluations")
            ax.set_ylabel("Proportion of (target, run) pairs")
            ax.set_ylim(0, 1.02)
            ax.legend(frameon=False, fontsize=11)
            fig.tight_layout()
            fig.savefig(os.path.join(fdir, f"ecdf_{plabel}_dim{dim}.pdf"))
            plt.close(fig)
            print(f"    ECDF {plabel} dim={dim} done")


def write_convergence(runs, data_root, out, dims):
    from iohinspector import (DataManager, plot_single_function_fixed_budget)
    import polars as pl

    def base_alg(name):
        if not isinstance(name, str):
            return "NA"
        m = re.match(r"^(.+?)_p\d+$", name)
        return m.group(1) if m else name

    fdir = os.path.join(out, "convergence")
    os.makedirs(fdir, exist_ok=True)

    for dim in dims:
        fids = sorted(runs[runs["dimension"] == dim]["function_id"].unique())
        for pmult in POP_MULTS:
            plabel = POP_LABELS[pmult]
            pop = pmult * dim
            for fid in fids:
                mgr = DataManager()
                for alg in SELECTED_ALGS:
                    pattern = os.path.join(
                        data_root, f"{alg}_f{fid}_dim{dim}_p{pop}_s*")
                    for p in glob.glob(pattern):
                        if os.path.isdir(p) and glob.glob(os.path.join(p, "*.json")):
                            try:
                                mgr.add_folder(p)
                            except Exception:
                                pass
                if len(mgr.overview) == 0:
                    continue
                data = (mgr.select(function_ids=[int(fid)], dimensions=[int(dim)])
                        .load(monotonic=True, include_meta_data=True))
                if len(data) == 0:
                    continue
                data = data.with_columns([
                    pl.col("algorithm_name")
                      .map_elements(base_alg, return_dtype=pl.Utf8)
                      .alias("algorithm")])
                data = data.filter(pl.col("algorithm").is_in(SELECTED_ALGS))
                data = data.with_columns(
                    pl.col("algorithm")
                      .replace(SHORT)
                      .alias("algorithm_name"))
                fig, ax = plt.subplots(figsize=(7, 5))
                try:
                    plot_single_function_fixed_budget(
                        data, maximization=True, measures=["mean"], ax=ax)
                except Exception:
                    plt.close(fig)
                    continue
                ax.set_title("")
                ax.set_xlabel("Evaluations")
                ax.set_ylabel("Best fitness")
                h, l = ax.get_legend_handles_labels()
                keep = [(hh, ll.strip("(),'\" "))
                        for hh, ll in zip(h, l)
                        if ll not in ("None", "variable", "mean")]
                if keep:
                    ax.legend([hh for hh, _ in keep], [ll for _, ll in keep],
                              frameon=False, fontsize=11)
                fig.tight_layout()
                fname = runs.loc[runs["function_id"] == fid,
                                 "function_name"].dropna()
                fname = fname.iloc[0] if len(fname) else f"f{fid}"
                fig.savefig(os.path.join(
                    fdir, f"conv_{plabel}_f{fid}_{fname}_dim{dim}.pdf"))
                plt.close(fig)
            print(f"    convergence {plabel} dim={dim} done")


def write_ranking_figures(runs, out, dims):
    fdir = os.path.join(out, "figures")
    os.makedirs(fdir, exist_ok=True)

    runs = runs.copy()
    runs["combo"] = runs["algorithm"] + "__" + runs["pop_mult"].astype(str) + "n"
    combos = sorted(runs["combo"].unique())

    for dim in dims:
        d = runs[runs["dimension"] == dim]
        piv = d.groupby(["function_id", "combo"])["best_y"].mean().unstack()
        ranks = piv.rank(axis=1, ascending=False, method="average")
        avg_rank = ranks.mean(axis=0).sort_values()

        fig, ax = plt.subplots(figsize=(7, 4))
        labels = []
        colors = []
        for c in avg_rank.index:
            alg = c.rsplit("__", 1)[0]
            pop = c.rsplit("__", 1)[1]
            labels.append(f"{SHORT[alg]} ({pop})")
            colors.append(COLORS[alg])
        ax.barh(range(len(avg_rank)), avg_rank.values, color=colors)
        ax.set_yticks(range(len(avg_rank)))
        ax.set_yticklabels(labels, fontsize=11)
        ax.invert_yaxis()
        ax.set_xlabel(f"Average rank (lower better), n={dim}")
        fig.tight_layout()
        fig.savefig(os.path.join(fdir, f"avg_rank_dim{dim}.pdf"))
        plt.close(fig)

        # success rate
        succ = d.groupby("combo")["reached_best"].mean().reindex(
            avg_rank.index[::-1])
        fig, ax = plt.subplots(figsize=(7, 4))
        labels2 = []
        colors2 = []
        for c in succ.index:
            alg = c.rsplit("__", 1)[0]
            pop = c.rsplit("__", 1)[1]
            labels2.append(f"{SHORT[alg]} ({pop})")
            colors2.append(COLORS[alg])
        ax.barh(range(len(succ)), succ.values, color=colors2)
        ax.set_yticks(range(len(succ)))
        ax.set_yticklabels(labels2, fontsize=11)
        ax.invert_yaxis()
        ax.set_xlabel(f"Success rate, n={dim}")
        ax.set_xlim(0, 1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(fdir, f"success_rate_dim{dim}.pdf"))
        plt.close(fig)


# ---------------------------------------------------------------------------
# AOCC computation
# ---------------------------------------------------------------------------
def compute_aocc(runs, data_root, out, dims):
    from iohinspector import (DataManager, get_aocc, transform_fval)

    def base_alg(name):
        if not isinstance(name, str):
            return "NA"
        m = re.match(r"^(.+?)_p\d+$", name)
        return m.group(1) if m else name

    all_aocc = []
    for dim in dims:
        fids = sorted(runs[runs["dimension"] == dim]["function_id"].unique())
        for pmult in POP_MULTS:
            plabel = POP_LABELS[pmult]
            pop = pmult * dim
            budget = pop * 101
            parts = []
            for fid in fids:
                mgr = DataManager()
                for alg in SELECTED_ALGS:
                    pattern = os.path.join(
                        data_root, f"{alg}_f{fid}_dim{dim}_p{pop}_s*")
                    for p in glob.glob(pattern):
                        if os.path.isdir(p) and glob.glob(os.path.join(p, "*.json")):
                            try:
                                mgr.add_folder(p)
                            except Exception:
                                pass
                if len(mgr.overview) == 0:
                    continue
                data = (mgr.select(function_ids=[int(fid)], dimensions=[int(dim)])
                        .load(monotonic=True, include_meta_data=True))
                if len(data) == 0:
                    continue
                lb, ub = float(data["raw_y"].min()), float(data["raw_y"].max())
                if ub <= lb:
                    continue
                dtr = transform_fval(data, lb=lb, ub=ub, scale_log=False,
                                     maximization=True)
                parts.append(get_aocc(
                    dtr, eval_max=budget,
                    free_vars=["function_id", "algorithm_name"],
                    return_as_pandas=True))
            if parts:
                aocc = pd.concat(parts, ignore_index=True)
                aocc["algorithm"] = aocc["algorithm_name"].map(base_alg)
                aocc = aocc[aocc["algorithm"].isin(SELECTED_ALGS)]
                write_aocc_table(aocc, out, dim, pmult)
                all_aocc.append(aocc)
                print(f"    AOCC {plabel} dim={dim} done")
    if all_aocc:
        pd.concat(all_aocc, ignore_index=True).to_csv(
            os.path.join(out, "tables", "aocc_all.csv"), index=False)


# ---------------------------------------------------------------------------
def main():
    data_root = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA
    out = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT
    os.makedirs(out, exist_ok=True)
    print(f"Data root: {data_root}\nOutput:    {out}\n")

    print("Scanning ...")
    runs = scan_jobs(data_root)
    dims = sorted(runs["dimension"].unique())
    print(f"  {len(SELECTED_ALGS)} algorithms, dims={dims}, "
          f"{runs['function_id'].nunique()} functions, {len(runs)} runs\n")

    runs = add_quality_success(runs)

    print("Tables ...")
    os.makedirs(os.path.join(out, "tables"), exist_ok=True)
    for dim in dims:
        for pmult in POP_MULTS:
            write_final_table(runs, out, dim, pmult)
        write_ranking_table(runs, out, dim)
    write_success_table(runs, out, dims)
    print("  tables written")

    print("Ranking figures ...")
    write_ranking_figures(runs, out, dims)

    print("AOCC ...")
    compute_aocc(runs, data_root, out, dims)

    print("ECDF ...")
    write_ecdf(runs, data_root, out, dims)

    print("Convergence ...")
    write_convergence(runs, data_root, out, dims)

    print(f"\nDone. Output in {out}")


if __name__ == "__main__":
    main()
