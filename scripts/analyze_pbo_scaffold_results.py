"""
analyze_pbo_scaffold_results.py -- analysis of the 19 JT Scaffold variants +
P3 + GOMEA on the PBO suite (results of ``slurm/launch_pbo_scaffold_experiments.py``).

The IOH data folders are named ``{ALG}_f{fid}_dim{dim}_p{pop}_s{seed}``.
Inside the JSON the algorithm name includes the pop suffix: ``{ALG}_p{pop}``.
Grid: 21 algorithms x 2 pop_mult {10n, 50n} x 25 functions x dims {16, 64,
100} x 1 seed-job (5 runs/job) = 6300 folders.

It produces, under ``results/pbo_scaffold_analysis/``:

  completion/   job status, completion heatmap

  groups/<G>/   iohinspector figures & tables, with the 21 algorithms split
                into groups:
                  scaffold_basic  : direct, sparse_gtest, lt, flt
                  scaffold_accum  : accumbp, accumbp_gtest, accumnmi_gtest,
                                    nmi, nmi_gtest
                  scaffold_active : active_probe, active_probe_dyn,
                                    accumbp_probe, mpc_probe
                  scaffold_mpc    : mpc_feedback, mpc_clique_gom,
                                    mpc_diagnosed_accumbp
                  scaffold_meta   : diag_clean, epoch, omnibus
                  baselines       : P3, LT_GOMEA
                Per group & pop_mult: ECDF per dim, final-fitness & AOCC tables.

  champions/    fixed-budget convergence per (function, dim, pop_mult) for a
                curated champion set.

  overall/      cross-cutting analysis over ALL 21 algorithms: master per-run
                table, per-(algorithm, pop_mult, dim) summary, ranking
                (Friedman + Nemenyi), success-rate and avg-rank figures,
                Kruskal-Wallis per (function, dim).

Usage:
    python3 scripts/analyze_pbo_scaffold_results.py [data_root] [out_dir] [phase]
      phase in {all (default), fast, figs}
"""
from __future__ import annotations
import os
import re
import sys
import glob
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as scipy_stats

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = os.path.join(_ROOT, "results", "pbo_scaffold_cluster")
DEFAULT_OUT = os.path.join(_ROOT, "results", "pbo_scaffold_analysis")

POP_MULTS = [10, 50]
EXP_RUNS = 5
DIR_RE = re.compile(
    r"^(?P<alg>(?:jt_scaffold_\w+|P3|LT_GOMEA))"
    r"_f(?P<fid>\d+)_dim(?P<dim>\d+)_p(?P<pop>\d+)_s(?P<seed>\d+)$"
)

plt.rcParams.update({
    "font.size": 13, "axes.labelsize": 15,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 8,
})


# Short display names for readability
SHORT_NAMES = {
    "jt_scaffold_direct": "JTS-Direct",
    "jt_scaffold_sparse_gtest": "JTS-Sparse",
    "jt_scaffold_accumbp": "JTS-AccBP",
    "jt_scaffold_accumbp_gtest": "JTS-AccBP-G",
    "jt_scaffold_nmi": "JTS-NMI",
    "jt_scaffold_nmi_gtest": "JTS-NMI-G",
    "jt_scaffold_lt": "JTS-LT",
    "jt_scaffold_flt": "JTS-FLT",
    "jt_scaffold_active_probe": "JTS-ActProbe",
    "jt_scaffold_active_probe_dyn": "JTS-ActProbeDyn",
    "jt_scaffold_accumbp_probe": "JTS-AccBP-Probe",
    "jt_scaffold_diag_clean": "JTS-DiagClean",
    "jt_scaffold_epoch": "JTS-Epoch",
    "jt_scaffold_mpc_feedback": "JTS-MPC-FB",
    "jt_scaffold_mpc_probe": "JTS-MPC-Probe",
    "jt_scaffold_accumnmi_gtest": "JTS-AccNMI-G",
    "jt_scaffold_mpc_clique_gom": "JTS-MPC-GOM",
    "jt_scaffold_mpc_diagnosed_accumbp": "JTS-MPC-DiagBP",
    "jt_scaffold_omnibus": "JTS-Omnibus",
    "P3": "P3",
    "LT_GOMEA": "LT-GOMEA",
}


# ---------------------------------------------------------------------------
# Algorithm grouping
# ---------------------------------------------------------------------------
GROUPS = {
    "scaffold_basic": [
        "jt_scaffold_direct", "jt_scaffold_sparse_gtest",
        "jt_scaffold_lt", "jt_scaffold_flt",
    ],
    "scaffold_accum": [
        "jt_scaffold_accumbp", "jt_scaffold_accumbp_gtest",
        "jt_scaffold_accumnmi_gtest",
        "jt_scaffold_nmi", "jt_scaffold_nmi_gtest",
    ],
    "scaffold_active": [
        "jt_scaffold_active_probe", "jt_scaffold_active_probe_dyn",
        "jt_scaffold_accumbp_probe", "jt_scaffold_mpc_probe",
    ],
    "scaffold_mpc": [
        "jt_scaffold_mpc_feedback", "jt_scaffold_mpc_clique_gom",
        "jt_scaffold_mpc_diagnosed_accumbp",
    ],
    "scaffold_meta": [
        "jt_scaffold_diag_clean", "jt_scaffold_epoch",
        "jt_scaffold_omnibus",
    ],
    "baselines": ["P3", "LT_GOMEA"],
}

GROUP_TITLE = {
    "scaffold_basic":  "Basic structure learning (Direct, Sparse, LT, FLT)",
    "scaffold_accum":  "Accumulated statistics (AccumBP, NMI variants)",
    "scaffold_active": "Active probing (Active Probe, AccumBP-Probe, MPC-Probe)",
    "scaffold_mpc":    "MPC-based variants (MPC-Feedback, MPC-GOM, MPC-DiagBP)",
    "scaffold_meta":   "Meta / hybrid (DiagClean, Epoch, Omnibus)",
    "baselines":       "Baselines (P3, LT-GOMEA)",
}

GROUP_ORDER = list(GROUPS.keys())

POP_LABELS = {10: "10n", 50: "50n"}


def alg_group(alg):
    for g, members in GROUPS.items():
        if alg in members:
            return g
    return "other"


def pop_mult_of(dim, pop):
    if dim == 0:
        return 0
    m = pop // dim
    return m if m in POP_MULTS else 0


# ---------------------------------------------------------------------------
# 1. Scan jobs from disk
# ---------------------------------------------------------------------------
def scan_jobs(root):
    job_rows, run_rows = [], []
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if not os.path.isdir(p):
            continue
        m = DIR_RE.match(d)
        if not m:
            continue
        alg = m["alg"]
        fid, dim, pop, seed = int(m["fid"]), int(m["dim"]), int(m["pop"]), int(m["seed"])
        pmult = pop_mult_of(dim, pop)
        js = glob.glob(os.path.join(p, "*.json"))
        fname = None
        n_runs = n_reached = 0
        status = "no_json"
        budget = pop * 101
        if js:
            try:
                J = json.load(open(js[0]))
                fname = J.get("function_name")
                runs = J["scenarios"][0]["runs"]
                n_runs = len(runs)
                for ri, r in enumerate(runs):
                    ev = int(r.get("evals", 0))
                    by = float(r["best"]["y"])
                    reached_budget = ev >= budget * 0.9
                    n_reached += int(reached_budget)
                    run_rows.append(dict(
                        algorithm=alg, function_id=fid, function_name=fname,
                        dimension=dim, pop_size=pop, pop_mult=pmult, seed=seed,
                        run_idx=ri, best_y=by, evals=ev,
                        reached_budget=reached_budget))
                status = "ok" if n_runs >= EXP_RUNS else "partial"
            except Exception as e:
                status = f"bad_json:{type(e).__name__}"
        job_rows.append(dict(
            algorithm=alg, function_id=fid, function_name=fname,
            dimension=dim, pop_size=pop, pop_mult=pmult, seed=seed,
            n_runs=n_runs, n_reached=n_reached, status=status,
            expected_runs=EXP_RUNS))
    return pd.DataFrame(job_rows), pd.DataFrame(run_rows)


def write_completion(jobs, runs, out, algs, dims):
    cdir = os.path.join(out, "completion")
    os.makedirs(cdir, exist_ok=True)
    jobs.to_csv(os.path.join(cdir, "job_status.csv"), index=False)

    finished = jobs["status"].eq("ok")
    n_total = len(jobs)
    print(f"  jobs: {n_total} total | {finished.sum()} finished | "
          f"{(jobs['status'] == 'no_json').sum()} no-output | "
          f"{jobs['status'].eq('partial').sum()} partial | "
          f"{jobs['status'].str.startswith('bad').sum()} bad-json")

    inc = jobs[~finished].copy()
    inc.to_csv(os.path.join(cdir, "incomplete_jobs.csv"), index=False)

    # cell-level: (algorithm, pop_mult, dim, fid) -> fraction of runs
    got = (runs.groupby(["algorithm", "pop_mult", "dimension", "function_id"])
           .size().rename("runs_done").reset_index())
    cell = got.copy()
    cell["runs_expected"] = EXP_RUNS
    cell["fraction"] = cell["runs_done"] / cell["runs_expected"]

    full_index = pd.MultiIndex.from_product(
        [algs, POP_MULTS, dims, sorted(runs["function_id"].unique())],
        names=["algorithm", "pop_mult", "dimension", "function_id"]
    ).to_frame(index=False)
    cell = full_index.merge(
        cell, how="left",
        on=["algorithm", "pop_mult", "dimension", "function_id"])
    cell["runs_done"] = cell["runs_done"].fillna(0).astype(int)
    cell["runs_expected"] = EXP_RUNS
    cell["fraction"] = (cell["runs_done"] / cell["runs_expected"]).round(3)
    cell.to_csv(os.path.join(cdir, "completion_cells.csv"), index=False)

    unfinished = cell[cell["fraction"] < 1.0].sort_values(
        ["fraction", "dimension", "algorithm", "function_id"])
    unfinished.to_csv(os.path.join(cdir, "incomplete_cells.csv"), index=False)
    print(f"  cells not 100% complete: {len(unfinished)} of {len(cell)}")

    # completion matrix: algorithm x (pop_mult, dimension)
    mat = cell.pivot_table(
        index="algorithm",
        columns=["pop_mult", "dimension"],
        values="fraction", aggfunc="mean")
    mat.to_csv(os.path.join(cdir, "completion_by_alg.csv"))

    # heatmap
    order = [a for a in algs if a in mat.index]
    mat = mat.loc[order]
    fig, ax = plt.subplots(figsize=(8, max(6, 0.3 * len(order))))
    im = ax.imshow(mat.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(mat.shape[1]))
    col_labels = [f"{m}n, n={d}" for m, d in mat.columns]
    ax.set_xticklabels(col_labels, fontsize=8, rotation=30, ha="right")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([SHORT_NAMES.get(a, a) for a in order], fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                    color="black")
    fig.colorbar(im, ax=ax, label="fraction of runs completed")
    fig.tight_layout()
    for ext in ("pdf", "eps"):
        fig.savefig(os.path.join(cdir, f"completion_heatmap.{ext}"))
    plt.close(fig)
    print(f"  completion heatmap written")
    return cell


# ---------------------------------------------------------------------------
# 2. Quality, success, ranking
# ---------------------------------------------------------------------------
def add_quality_success(runs):
    runs = runs.copy()
    g = runs.groupby(["function_id", "dimension", "pop_mult"])["best_y"]
    fmin = g.transform("min")
    fmax = g.transform("max")
    span = (fmax - fmin).replace(0, np.nan)
    runs["norm_quality"] = ((runs["best_y"] - fmin) / span).fillna(1.0)
    runs["reached_best"] = np.isclose(runs["best_y"], fmax)
    runs["best_ref"] = fmax
    return runs


def _tex(s):
    return str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_")


def _bold_table(index_labels, columns, value_of, is_best, caption):
    lines = [caption, "\\setlength{\\tabcolsep}{6pt}",
             "\\begin{tabular}{l" + "r" * len(columns) + "}", "\\hline",
             "Function & " + " & ".join(_tex(c) for c in columns) + " \\\\",
             "\\hline"]
    for row_key, label in index_labels:
        cells = []
        for col in columns:
            body = value_of(row_key, col)
            if body is None:
                cells.append("--")
            elif is_best(row_key, col):
                cells.append(f"$\\mathbf{{{body}}}$")
            else:
                cells.append(f"${body}$")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def fn_label(runs, fid):
    nm = runs.loc[runs["function_id"] == fid, "function_name"].dropna()
    nm = nm.iloc[0] if len(nm) else ""
    return f"f{fid} {nm}"


def write_final_tables(runs, out, dims):
    for gname, galgs in GROUPS.items():
        for pmult in POP_MULTS:
            sub = runs[(runs["pop_mult"] == pmult) &
                       (runs["algorithm"].isin(galgs))]
            if sub.empty:
                continue
            gdir = os.path.join(out, "groups", gname, POP_LABELS[pmult])
            os.makedirs(gdir, exist_ok=True)
            for dim in dims:
                d = sub[sub["dimension"] == dim]
                if d.empty:
                    continue
                grp = d.groupby(["function_id", "algorithm"])["best_y"]
                mean = grp.mean().unstack()
                std = grp.std().unstack()
                cols = [a for a in galgs if a in mean.columns]
                mean, std = mean[cols], std[cols]
                best = {int(f): mean.loc[f].max() for f in mean.index}

                def value_of(f, a, mean=mean, std=std):
                    m = mean.loc[f, a]
                    if np.isnan(m):
                        return None
                    s = std.loc[f, a]
                    return f"{m:.2f} \\pm {0.0 if np.isnan(s) else s:.2f}"

                def is_best(f, a, mean=mean, best=best):
                    m = mean.loc[f, a]
                    return (not np.isnan(m)) and np.isclose(m, best[int(f)])

                idx = [(f, fn_label(runs, int(f))) for f in mean.index]
                cap = (f"% Final best fitness (mean +- std), {GROUP_TITLE[gname]}, "
                       f"pop={POP_LABELS[pmult]}, n={dim}.")
                with open(os.path.join(gdir, f"table_final_dim{dim}.tex"), "w") as fh:
                    fh.write(_bold_table(idx, cols, value_of, is_best, cap))
    print("  groups/*/*/table_final_dim*.tex written")


def write_summary_and_ranking(runs, out, algs, dims):
    odir = os.path.join(out, "overall")
    os.makedirs(odir, exist_ok=True)
    runs.to_csv(os.path.join(odir, "final_fitness.csv"), index=False)

    # A "combo" is (algorithm, pop_mult) = 21*2 = 42 combinations
    runs = runs.copy()
    runs["combo"] = runs["algorithm"] + "__" + runs["pop_mult"].astype(str) + "n"
    combos = sorted(runs["combo"].unique())

    rows = []
    for (alg, pmult, dim), g in runs.groupby(["algorithm", "pop_mult", "dimension"]):
        rows.append(dict(algorithm=alg, pop_mult=pmult,
                         combo=f"{alg}__{pmult}n", dimension=dim,
                         n_runs=len(g), mean_final=g["best_y"].mean(),
                         mean_norm_quality=g["norm_quality"].mean(),
                         success_rate=g["reached_best"].mean()))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(odir, "summary_by_alg.csv"), index=False)

    sr = (runs.groupby(["combo", "dimension"])["reached_best"].mean()
          .unstack().reindex(combos))
    sr.to_csv(os.path.join(odir, "success_rate.csv"))

    def combo_group(combo):
        alg = combo.rsplit("__", 1)[0]
        g = alg_group(alg)
        return g

    GROUP_COLORS = {
        "scaffold_basic":  "#4C72B0",
        "scaffold_accum":  "#DD8452",
        "scaffold_active": "#55A868",
        "scaffold_mpc":    "#C44E52",
        "scaffold_meta":   "#8172B2",
        "baselines":       "#333333",
        "other":           "#8891A0",
    }

    ranking_frames = []
    for dim in dims:
        d = runs[runs["dimension"] == dim]
        piv = (d.groupby(["function_id", "combo"])["best_y"].mean().unstack())
        piv = piv.reindex(columns=[c for c in combos if c in piv.columns])
        ranks = piv.rank(axis=1, ascending=False, method="average")
        avg_rank = ranks.mean(axis=0)
        mean_q = d.groupby("combo")["norm_quality"].mean()
        succ = d.groupby("combo")["reached_best"].mean()
        tab = pd.DataFrame({
            "avg_rank": avg_rank, "mean_norm_quality": mean_q,
            "success_rate": succ,
            "n_functions": ranks.notna().sum(axis=0),
        }).reindex([c for c in combos if c in avg_rank.index])
        tab = tab.sort_values("avg_rank")
        tab.insert(0, "dimension", dim)
        tab.index.name = "combo"
        tab.to_csv(os.path.join(odir, f"ranking_dim{dim}.csv"))
        ranking_frames.append(tab.reset_index().rename(columns={"index": "combo"}))

        complete = piv.dropna(axis=1, how="any")
        if complete.shape[1] >= 3 and complete.shape[0] >= 3:
            try:
                fr_stat, fr_p = scipy_stats.friedmanchisquare(
                    *[complete[c].values for c in complete.columns])
            except Exception:
                fr_stat, fr_p = np.nan, np.nan
        else:
            fr_stat, fr_p = np.nan, np.nan
        with open(os.path.join(odir, f"friedman_dim{dim}.txt"), "w") as fh:
            fh.write(f"Friedman across {complete.shape[1]} (algorithm, pop) "
                     f"combinations with complete coverage over "
                     f"{complete.shape[0]} functions (n={dim}):\n"
                     f"  chi2={fr_stat}, p={fr_p}\n")
        try:
            import scikit_posthocs as sp
            nem = sp.posthoc_nemenyi_friedman(complete.values)
            nem.index = complete.columns
            nem.columns = complete.columns
            nem.to_csv(os.path.join(odir, f"nemenyi_dim{dim}.csv"))
        except Exception:
            pass

        # avg-rank figure
        tr = tab.dropna(subset=["avg_rank"]).sort_values("avg_rank")
        fig, ax = plt.subplots(figsize=(8, max(6, 0.22 * len(tr))))
        ax.barh(range(len(tr)), tr["avg_rank"].values,
                color=[GROUP_COLORS.get(combo_group(c), "#8891A0")
                       for c in tr.index])
        ax.set_yticks(range(len(tr)))
        ax.set_yticklabels([_combo_label(c) for c in tr.index], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel(f"Average rank over 25 PBO functions (lower better), n={dim}")
        fig.tight_layout()
        for ext in ("pdf", "eps"):
            fig.savefig(os.path.join(odir, f"avg_rank_dim{dim}.{ext}"))
        plt.close(fig)

        # success-rate figure
        srd = succ.reindex([c for c in combos if c in succ.index]).sort_values(
            ascending=False)
        fig, ax = plt.subplots(figsize=(8, max(6, 0.22 * len(srd))))
        ax.barh(range(len(srd)), srd.values,
                color=[GROUP_COLORS.get(combo_group(c), "#8891A0")
                       for c in srd.index])
        ax.set_yticks(range(len(srd)))
        ax.set_yticklabels([_combo_label(c) for c in srd.index], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel(f"Success rate (reached best-in-study), n={dim}")
        ax.set_xlim(0, 1.02)
        fig.tight_layout()
        for ext in ("pdf", "eps"):
            fig.savefig(os.path.join(odir, f"success_rate_dim{dim}.{ext}"))
        plt.close(fig)

    allrank = pd.concat(ranking_frames, ignore_index=True)
    allrank.to_csv(os.path.join(odir, "ranking_all_dims.csv"), index=False)

    for dim in dims:
        tab = pd.read_csv(os.path.join(odir, f"ranking_dim{dim}.csv"), index_col=0)
        n_combos = len(tab)
        lines = [f"% Overall ranking, PBO n={dim}. Sorted by avg rank.",
                 "\\setlength{\\tabcolsep}{8pt}", "\\begin{tabular}{lrrrr}",
                 "\\hline",
                 "Algorithm $\\times$ pop & Avg.\\ rank & Norm.\\ quality & "
                 "Success & \\#fn \\\\", "\\hline"]
        for combo, r in tab.iterrows():
            lines.append(f"{_tex(_combo_label(combo))} & {r['avg_rank']:.2f} & "
                         f"{r['mean_norm_quality']:.3f} & {r['success_rate']:.3f} & "
                         f"{int(r['n_functions'])} \\\\")
        lines += ["\\hline", "\\end{tabular}"]
        with open(os.path.join(odir, f"table_ranking_dim{dim}.tex"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
    print("  overall/ rankings, figures, Friedman written")


def _combo_label(combo):
    parts = combo.rsplit("__", 1)
    alg = parts[0]
    pop = parts[1] if len(parts) > 1 else ""
    short = SHORT_NAMES.get(alg, alg)
    return f"{short} ({pop})" if pop else short


def write_kruskal(runs, out, dims):
    odir = os.path.join(out, "overall")
    runs = runs.copy()
    runs["combo"] = runs["algorithm"] + "__" + runs["pop_mult"].astype(str) + "n"
    rows = []
    for (fid, dim, pmult), sub in runs.groupby(
            ["function_id", "dimension", "pop_mult"]):
        groups = [g["best_y"].values for _, g in sub.groupby("combo")
                  if len(g) > 0]
        if len(groups) < 2:
            continue
        try:
            stat, p = scipy_stats.kruskal(*groups)
        except ValueError:
            stat, p = np.nan, 1.0
        rows.append(dict(function_id=fid, dimension=dim, pop_mult=pmult,
                         H=stat, p_value=1.0 if np.isnan(p) else p))
    pd.DataFrame(rows).to_csv(os.path.join(odir, "kruskal_wallis.csv"), index=False)
    print(f"  overall/kruskal_wallis.csv ({len(rows)} tests)")


# ---------------------------------------------------------------------------
# 3. iohinspector figures (AOCC, ECDF, fixed-budget)
# ---------------------------------------------------------------------------
def phase_b(data_root, out, algs, dims, runs):
    from iohinspector import (DataManager, plot_single_function_fixed_budget,
                              get_data_ecdf, get_sequence, transform_fval, get_aocc)
    import polars as pl

    def base_alg(name):
        if not isinstance(name, str):
            return "NA"
        m = re.match(r"^(.+?)_p\d+$", name)
        return m.group(1) if m else name

    def pop_tag(name):
        if not isinstance(name, str):
            return "NA"
        m = re.search(r"_p(\d+)$", name)
        return m.group(1) if m else "NA"

    # champions: best per group by mean norm_quality + baselines
    champs = set(["P3", "LT_GOMEA"])
    mq = runs.groupby("algorithm")["norm_quality"].mean()
    for gname, galgs in GROUPS.items():
        if gname == "baselines":
            continue
        cand = [a for a in galgs if a in mq.index]
        if cand:
            champs.add(max(cand, key=lambda a: mq[a]))
    champs = sorted(champs)
    print(f"  champions ({len(champs)}): {champs}")

    def load_cell(fid, dim, pop):
        mgr = DataManager()
        pattern = os.path.join(data_root, f"*_f{fid}_dim{dim}_p{pop}_s*")
        for p in glob.glob(pattern):
            if os.path.isdir(p) and glob.glob(os.path.join(p, "*.json")):
                try:
                    mgr.add_folder(p)
                except Exception:
                    pass
        return mgr

    for pmult in POP_MULTS:
        plabel = POP_LABELS[pmult]
        os.makedirs(os.path.join(out, "champions", plabel), exist_ok=True)
        for g in GROUP_ORDER:
            os.makedirs(os.path.join(out, "groups", g, plabel), exist_ok=True)

    for dim in dims:
        fids = sorted(runs[runs["dimension"] == dim]["function_id"].unique())
        for pmult in POP_MULTS:
            plabel = POP_LABELS[pmult]
            pop = pmult * dim
            budget = pop * 101
            eval_values = get_sequence(1, budget, 50, scale_log=True,
                                       cast_to_int=True)
            aocc_parts, ecdf_parts = [], []
            for fid in fids:
                manager = load_cell(int(fid), int(dim), int(pop))
                if len(manager.overview) == 0:
                    continue
                data = (manager
                        .select(function_ids=[int(fid)], dimensions=[int(dim)])
                        .load(monotonic=True, include_meta_data=True))
                if len(data) == 0:
                    continue
                lb, ub = float(data["raw_y"].min()), float(data["raw_y"].max())
                if ub <= lb:
                    continue
                dtr = transform_fval(data, lb=lb, ub=ub, scale_log=False,
                                     maximization=True)
                aocc_parts.append(get_aocc(
                    dtr, eval_max=budget,
                    free_vars=["function_id", "algorithm_name"],
                    return_as_pandas=True))
                ecdf_parts.append(get_data_ecdf(
                    data, maximization=True, scale_f_log=False,
                    f_min=lb, f_max=ub, eval_values=eval_values,
                    return_as_pandas=True))

                # champion convergence
                dd = data.with_columns([
                    pl.col("algorithm_name")
                      .map_elements(base_alg, return_dtype=pl.Utf8)
                      .alias("algorithm")])
                champ_sub = dd.filter(pl.col("algorithm").is_in(champs))
                if len(champ_sub) == 0:
                    continue
                champ_sub = champ_sub.with_columns(
                    pl.col("algorithm").alias("algorithm_name"))
                fig, ax = plt.subplots(figsize=(7, 5))
                try:
                    plot_single_function_fixed_budget(
                        champ_sub, maximization=True, measures=["mean"], ax=ax)
                except Exception:
                    plt.close(fig)
                    continue
                ax.set_title("")
                ax.set_xlabel("Evaluations")
                ax.set_ylabel("Best fitness")
                h, l = ax.get_legend_handles_labels()
                keep = [(hh, SHORT_NAMES.get(ll.strip("(),'\" "),
                         ll.strip("(),'\" ")))
                        for hh, ll in zip(h, l)
                        if ll not in ("None", "variable", "mean")]
                if keep:
                    ax.legend([hh for hh, _ in keep], [ll for _, ll in keep],
                              ncol=2, frameon=False, fontsize=8)
                fig.tight_layout()
                fig.savefig(os.path.join(
                    out, "champions", plabel,
                    f"fixed_budget_f{int(fid)}_dim{dim}.pdf"))
                plt.close(fig)

            # AOCC tables per group
            if aocc_parts:
                aocc = pd.concat(aocc_parts, ignore_index=True)
                aocc["algorithm"] = aocc["algorithm_name"].map(base_alg)
                for gname, galgs in GROUPS.items():
                    sub = aocc[aocc["algorithm"].isin(galgs)]
                    if sub.empty:
                        continue
                    gdir = os.path.join(out, "groups", gname, plabel)
                    sub.to_csv(os.path.join(gdir, f"aocc_dim{dim}.csv"),
                               index=False)
                    piv = sub.pivot_table(index="function_id",
                                          columns="algorithm", values="AOCC")
                    cols = [a for a in galgs if a in piv.columns]
                    piv = piv[cols]
                    best = {int(f): piv.loc[f].max() for f in piv.index}
                    idx = [(f, fn_label(runs, int(f))) for f in piv.index]

                    def vo(f, a, piv=piv):
                        v = piv.loc[f, a]
                        return None if np.isnan(v) else f"{v:.3f}"

                    def ib(f, a, piv=piv, best=best):
                        v = piv.loc[f, a]
                        return (not np.isnan(v)) and np.isclose(v, best[int(f)])

                    cap = (f"% AOCC (higher better), {GROUP_TITLE[gname]}, "
                           f"pop={plabel}, n={dim}.")
                    with open(os.path.join(gdir, f"table_aocc_dim{dim}.tex"),
                              "w") as fh:
                        fh.write(_bold_table(idx, cols, vo, ib, cap))
                aocc.to_csv(os.path.join(out, "overall", f"aocc_{plabel}_dim{dim}.csv"),
                            index=False)

            # ECDF figures per group
            if ecdf_parts:
                ecdf = pd.concat(ecdf_parts, ignore_index=True)
                ecdf = ecdf[ecdf["algorithm_name"].notna()].copy()
                ecdf["algorithm"] = ecdf["algorithm_name"].map(base_alg)
                for gname, galgs in GROUPS.items():
                    sub = ecdf[ecdf["algorithm"].isin(galgs)]
                    if sub.empty:
                        continue
                    agg = (sub.groupby(["evaluations", "algorithm"])["eaf"]
                           .mean().reset_index())
                    fig, ax = plt.subplots(figsize=(7, 5))
                    for alg, grp in agg.groupby("algorithm"):
                        ax.plot(grp["evaluations"], grp["eaf"],
                                label=SHORT_NAMES.get(alg, alg))
                    ax.set_xscale("log")
                    ax.set_xlabel("Evaluations")
                    ax.set_ylabel("Proportion of (target, run) pairs")
                    ax.set_ylim(0, 1.02)
                    ax.legend(ncol=2, frameon=False, fontsize=7)
                    fig.tight_layout()
                    fig.savefig(os.path.join(
                        out, "groups", gname, plabel,
                        f"ecdf_dim{dim}.pdf"))
                    plt.close(fig)
            print(f"  dim {dim}, pop={plabel}: AOCC + ECDF + champions done",
                  flush=True)


# ---------------------------------------------------------------------------
def main():
    data_root = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA
    out = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT
    phase = sys.argv[3].lower() if len(sys.argv) > 3 else "all"
    os.makedirs(out, exist_ok=True)
    print(f"Data root: {data_root}\nOutput:    {out}\nPhase:     {phase}\n")

    print("Scanning jobs ...")
    jobs, runs = scan_jobs(data_root)
    algs = sorted(jobs["algorithm"].unique())
    dims = sorted(jobs["dimension"].unique())
    print(f"  {len(algs)} algorithms, dims={dims}, "
          f"{runs['function_id'].nunique()} functions, {len(runs)} runs\n")

    write_completion(jobs, runs, out, algs, dims)
    runs = add_quality_success(runs)

    if phase in ("all", "fast"):
        print("\nPhase A -- tables, ranking, CSVs:")
        write_final_tables(runs, out, dims)
        write_summary_and_ranking(runs, out, algs, dims)
        write_kruskal(runs, out, dims)

    if phase in ("all", "figs"):
        print("\nPhase B -- iohinspector AOCC / ECDF / convergence figures:")
        phase_b(data_root, out, algs, dims, runs)

    print(f"\nDone. Output in {out}")


if __name__ == "__main__":
    main()
