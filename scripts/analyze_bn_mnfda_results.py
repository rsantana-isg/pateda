"""
analyze_bn_mnfda_results.py -- analysis of the bounded-BN-EDAs vs MN-FDA grid on
the PBO suite (results of ``slurm/launch_bn_mnfda_pbo.py``).

The IOH data folders are named ``{ALG}__{SEL}_f{fid}_dim{dim}_s{seed}`` with
SEL in {FP, BZ, RTS}.  The algorithm set is derived FROM DISK (ground truth,
includes both treewidth budgets k in {4, 8}).  Grid: 48 algorithms x 3
selections x 25 functions x dims {16, 64, 625} = 25200 jobs (16/64: 5 runs/job;
625: 1 run/job x 5 seed-jobs).

It produces, under ``results/pbo_bn_mnfda_analysis/``:

  completion/   how many of the 25200 jobs produced output; which (algorithm,
                dimension, function) cells did NOT finish (killed at n=625 or
                partial runs).  CSVs + a completion heatmap.

  groups/<G>/<SEL>/   iohinspector figures & tables, with the 48 algorithms split
                into FOUR groups to avoid clutter:
                  bnd_k4  : bounded BN variants, k=4  (+ MN-FDA k4 refs)
                  bnd_k8  : bounded BN variants, k=8  (+ MN-FDA k8 refs)
                  mpc_k4  : bounded BN + MPC, k=4     (+ MN-FDA k4 refs)
                  mpc_k8  : bounded BN + MPC, k=8     (+ MN-FDA k8 refs)
                Per group and selection: ECDF per dim, final-fitness table and
                AOCC table per dim (+ AOCC csv).

  champions/<SEL>/    fixed-budget convergence per (function, dim) for a small
                curated champion set (best of each family + MN-FDA), readable.

  overall/      the cross-cutting analysis over ALL 48 algorithms: master per-run
                table, per-(algorithm,selection,dim) summary (mean final, mean
                normalized quality, success rate, mean AOCC, avg rank), overall
                ranking (Friedman average rank + Nemenyi), success-rate and
                average-rank figures, Kruskal-Wallis per (function, dim).

Success is defined per (function, dimension) as reaching the best value found by
ANY run of that (function, dimension) in the experiment (best-known-in-study);
normalized quality scales best_y into [0, 1] with that (function, dim) min/max.

Usage:
    python3 scripts/analyze_bn_mnfda_results.py [data_root] [out_dir] [phase]
      phase in {all (default), fast, figs}
        fast : completion + pandas tables/rankings/CSVs (no trajectory loading)
        figs : only the iohinspector trajectory figures/AOCC/ECDF
        all  : both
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
DEFAULT_DATA = os.path.join(_ROOT, "results", "pbo_bn_mnfda_data_cluster")
DEFAULT_OUT = os.path.join(_ROOT, "results", "pbo_bn_mnfda_analysis")

SELECTION_ORDER = ["FP", "BZ", "RTS"]
BUDGET = {16: 10200, 64: 10200, 625: 101000}     # final evaluation count per run
EXP_RUNS = {16: 5, 64: 5, 625: 1}                # runs recorded per job
DIR_RE = re.compile(r"^(?P<alg>.+)__(?P<sel>FP|BZ|RTS)_f(?P<fid>\d+)"
                    r"_dim(?P<dim>\d+)_s(?P<seed>\d+)$")

plt.rcParams.update({
    "font.size": 13, "axes.labelsize": 15,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 8,
})


# ---------------------------------------------------------------------------
# Algorithm grouping (derived from disk)
# ---------------------------------------------------------------------------
def alg_family(alg):
    """(kind, k) for an algorithm name.  kind in {bnd, mpc, mnfda, mnfdap}."""
    m = re.match(r"BND(\d+)_(.+)", alg)
    if m:
        k = int(m.group(1))
        return ("mpc" if alg.endswith("_MPC") else "bnd"), k
    m = re.match(r"(MNFDAP|MNFDA)_k(\d+)", alg)
    if m:
        return m.group(1).lower(), int(m.group(2))
    return "other", -1


def build_groups(algs):
    """Four algorithm groups; each includes the matching-k MN-FDA references."""
    groups = {"bnd_k4": [], "bnd_k8": [], "mpc_k4": [], "mpc_k8": []}
    mnfda = {k: sorted(a for a in algs if alg_family(a)[0] in ("mnfda", "mnfdap")
                       and alg_family(a)[1] == k) for k in (4, 8)}
    for a in sorted(algs):
        kind, k = alg_family(a)
        if kind == "bnd":
            groups[f"bnd_k{k}"].append(a)
        elif kind == "mpc":
            groups[f"mpc_k{k}"].append(a)
    for g, k in [("bnd_k4", 4), ("bnd_k8", 8), ("mpc_k4", 4), ("mpc_k8", 8)]:
        groups[g] = groups[g] + mnfda[k]
    return groups


# ---------------------------------------------------------------------------
# 1. Scan jobs from disk (completion + per-run table, straight from JSON)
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
        alg, sel = m["alg"], m["sel"]
        fid, dim, seed = int(m["fid"]), int(m["dim"]), int(m["seed"])
        js = glob.glob(os.path.join(p, "*.json"))
        fname = None
        n_runs = n_reached = 0
        status = "no_json"
        if js:
            try:
                J = json.load(open(js[0]))
                fname = J.get("function_name")
                runs = J["scenarios"][0]["runs"]
                n_runs = len(runs)
                for ri, r in enumerate(runs):
                    ev = int(r.get("evals", 0))
                    by = float(r["best"]["y"])
                    reached_budget = ev >= BUDGET[dim]
                    n_reached += int(reached_budget)
                    run_rows.append(dict(algorithm=alg, selection=sel,
                                         function_id=fid, function_name=fname,
                                         dimension=dim, seed=seed, run_idx=ri,
                                         best_y=by, evals=ev,
                                         reached_budget=reached_budget))
                status = "ok" if n_runs >= EXP_RUNS[dim] else "partial"
            except Exception as e:                     # malformed/partial json
                status = f"bad_json:{type(e).__name__}"
        job_rows.append(dict(algorithm=alg, selection=sel, function_id=fid,
                             function_name=fname, dimension=dim, seed=seed,
                             n_runs=n_runs, n_reached=n_reached, status=status,
                             expected_runs=EXP_RUNS[dim]))
    return pd.DataFrame(job_rows), pd.DataFrame(run_rows)


def write_completion(jobs, runs, out, algs, dims):
    cdir = os.path.join(out, "completion")
    os.makedirs(cdir, exist_ok=True)
    jobs.to_csv(os.path.join(cdir, "job_status.csv"), index=False)

    finished = jobs["status"].eq("ok")
    n_total = len(jobs)
    print(f"  jobs: {n_total} total | {finished.sum()} finished (all runs) | "
          f"{(jobs['status'] == 'no_json').sum()} no-output | "
          f"{jobs['status'].eq('partial').sum()} partial | "
          f"{jobs['status'].str.startswith('bad').sum()} bad-json")

    # incomplete jobs (not fully finished)
    inc = jobs[~finished].copy()
    inc.to_csv(os.path.join(cdir, "incomplete_jobs.csv"), index=False)

    # cell-level completion: aggregate over selection+seed -> (algorithm, dim, fid)
    exp_runs_cell = {d: EXP_RUNS[d] * len(SELECTION_ORDER) *
                     (5 if d == 625 else 1) for d in dims}  # seeds*sel*runs
    got = (runs.groupby(["algorithm", "dimension", "function_id"]).size()
           .rename("runs_done").reset_index())
    cell = got.copy()
    cell["runs_expected"] = cell["dimension"].map(exp_runs_cell)
    cell["fraction"] = cell["runs_done"] / cell["runs_expected"]
    # also add cells that produced ZERO runs (fully missing)
    full_index = pd.MultiIndex.from_product(
        [algs, dims, sorted(runs["function_id"].unique())],
        names=["algorithm", "dimension", "function_id"]).to_frame(index=False)
    cell = full_index.merge(cell, how="left",
                            on=["algorithm", "dimension", "function_id"])
    cell["runs_done"] = cell["runs_done"].fillna(0).astype(int)
    cell["runs_expected"] = cell["dimension"].map(exp_runs_cell)
    cell["fraction"] = (cell["runs_done"] / cell["runs_expected"]).round(3)
    cell.to_csv(os.path.join(cdir, "completion_cells.csv"), index=False)

    unfinished = cell[cell["fraction"] < 1.0].sort_values(
        ["fraction", "dimension", "algorithm", "function_id"])
    unfinished.to_csv(os.path.join(cdir, "incomplete_cells.csv"), index=False)
    print(f"  (algorithm,dim,function) cells not 100% complete: {len(unfinished)}"
          f" (of {len(cell)}); written to completion/incomplete_cells.csv")
    if len(unfinished):
        by_dim = unfinished.groupby("dimension").size().to_dict()
        print(f"    incomplete cells by dimension: {by_dim}")

    # completion matrix: algorithm x dimension (mean fraction over functions)
    mat = cell.pivot_table(index="algorithm", columns="dimension",
                           values="fraction", aggfunc="mean")
    mat.to_csv(os.path.join(cdir, "completion_by_alg_dim.csv"))

    # heatmap figure
    order = [a for a in algs if a in mat.index]
    mat = mat.loc[order]
    fig, ax = plt.subplots(figsize=(6, max(8, 0.22 * len(order))))
    im = ax.imshow(mat.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels([f"n={c}" for c in mat.columns])
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=6)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5,
                    color="black")
    fig.colorbar(im, ax=ax, label="fraction of runs completed")
    fig.tight_layout()
    for ext in ("pdf", "eps"):
        fig.savefig(os.path.join(cdir, f"completion_heatmap.{ext}"))
    plt.close(fig)
    print(f"  completion/completion_heatmap.pdf, completion_by_alg_dim.csv")
    return cell


# ---------------------------------------------------------------------------
# 2. Pandas analysis: quality, success, ranking (Phase A)
# ---------------------------------------------------------------------------
def add_quality_success(runs):
    """Add per-(fid,dim) normalized quality in [0,1] and success flag."""
    runs = runs.copy()
    g = runs.groupby(["function_id", "dimension"])["best_y"]
    fmin = g.transform("min")
    fmax = g.transform("max")
    span = (fmax - fmin).replace(0, np.nan)
    runs["norm_quality"] = ((runs["best_y"] - fmin) / span).fillna(1.0)
    runs["reached_best"] = np.isclose(runs["best_y"], fmax)      # best-in-study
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


def write_final_tables(runs, groups, out, dims):
    """Per group x selection x dim: final-fitness mean+-std table (fn x alg)."""
    for gname, galgs in groups.items():
        for sel in SELECTION_ORDER:
            sub = runs[(runs["selection"] == sel) & (runs["algorithm"].isin(galgs))]
            if sub.empty:
                continue
            gdir = os.path.join(out, "groups", gname, sel)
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
                cap = (f"% Final best fitness (mean +- std), group {gname}, "
                       f"selection {sel}, n={dim}. Best per function bold.")
                with open(os.path.join(gdir, f"table_final_dim{dim}.tex"), "w") as fh:
                    fh.write(_bold_table(idx, cols, value_of, is_best, cap))
    print("  groups/*/*/table_final_dim*.tex written")


def write_summary_and_ranking(runs, out, algs, dims):
    odir = os.path.join(out, "overall")
    os.makedirs(odir, exist_ok=True)
    runs.to_csv(os.path.join(odir, "final_fitness.csv"), index=False)

    # An "algorithm" for the overall ranking is a (model, selection) COMBINATION:
    # the three selection methods are distinct configurations, so all 48*3 = 144
    # combinations compete independently.
    runs = runs.copy()
    runs["combo"] = runs["algorithm"] + "__" + runs["selection"]
    combos = sorted(runs["combo"].unique())

    def combo_model(c):
        return c.rsplit("__", 1)[0]

    # per (algorithm, selection, dimension) summary
    rows = []
    for (alg, sel, dim), g in runs.groupby(["algorithm", "selection", "dimension"]):
        rows.append(dict(algorithm=alg, selection=sel,
                         combo=f"{alg}__{sel}", dimension=dim,
                         n_runs=len(g), mean_final=g["best_y"].mean(),
                         mean_norm_quality=g["norm_quality"].mean(),
                         success_rate=g["reached_best"].mean()))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(odir, "summary_by_alg.csv"), index=False)

    # success rate table (combination x dim)
    sr = (runs.groupby(["combo", "dimension"])["reached_best"].mean()
          .unstack().reindex(combos))
    sr.to_csv(os.path.join(odir, "success_rate.csv"))

    # ---- ranking per dim over the 144 (model, selection) combinations ----
    ranking_frames = []
    for dim in dims:
        d = runs[runs["dimension"] == dim]
        # per (fid, combo) mean over runs (seeds)
        piv = (d.groupby(["function_id", "combo"])["best_y"].mean()
               .unstack())
        piv = piv.reindex(columns=[c for c in combos if c in piv.columns])
        # rank per function (1 = best = highest fitness); functions where an alg
        # is missing get NaN -> excluded from that row's ranking (dense).
        ranks = piv.rank(axis=1, ascending=False, method="average")
        avg_rank = ranks.mean(axis=0)
        mean_q = (d.groupby("combo")["norm_quality"].mean())
        succ = (d.groupby("combo")["reached_best"].mean())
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

        # Friedman across algorithms using functions as blocks (complete cols only)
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
            fh.write(f"Friedman across {complete.shape[1]} (model,selection) "
                     f"combinations with complete coverage over "
                     f"{complete.shape[0]} functions (n={dim}):\n"
                     f"  chi2={fr_stat}, p={fr_p}\n")
        # Nemenyi post hoc (optional)
        try:
            import scikit_posthocs as sp
            nem = sp.posthoc_nemenyi_friedman(complete.values)
            nem.index = complete.columns
            nem.columns = complete.columns
            nem.to_csv(os.path.join(odir, f"nemenyi_dim{dim}.csv"))
        except Exception:
            pass

        def fam_color(combo):
            k = alg_family(combo_model(combo))[0]
            return ("#4C72B0" if k in ("mnfda", "mnfdap")
                    else "#DD8452" if k == "mpc" else "#8891A0")

        # avg-rank figure (all 144 combinations, this dim)
        tr = tab.dropna(subset=["avg_rank"]).sort_values("avg_rank")
        fig, ax = plt.subplots(figsize=(8, max(8, 0.135 * len(tr))))
        ax.barh(range(len(tr)), tr["avg_rank"].values,
                color=[fam_color(c) for c in tr.index])
        ax.set_yticks(range(len(tr)))
        ax.set_yticklabels(tr.index, fontsize=4)
        ax.invert_yaxis()
        ax.set_xlabel(f"average rank over {len(combos)} (model,selection) "
                      f"combinations (lower is better), n={dim}")
        fig.tight_layout()
        for ext in ("pdf", "eps"):
            fig.savefig(os.path.join(odir, f"avg_rank_dim{dim}.{ext}"))
        plt.close(fig)

        # success-rate figure
        srd = succ.reindex([c for c in combos if c in succ.index]).sort_values(
            ascending=False)
        fig, ax = plt.subplots(figsize=(8, max(8, 0.135 * len(srd))))
        ax.barh(range(len(srd)), srd.values,
                color=[fam_color(c) for c in srd.index])
        ax.set_yticks(range(len(srd)))
        ax.set_yticklabels(srd.index, fontsize=4)
        ax.invert_yaxis()
        ax.set_xlabel(f"success rate (reached best-in-study), n={dim}")
        ax.set_xlim(0, 1.02)
        fig.tight_layout()
        for ext in ("pdf", "eps"):
            fig.savefig(os.path.join(odir, f"success_rate_dim{dim}.{ext}"))
        plt.close(fig)

    allrank = pd.concat(ranking_frames, ignore_index=True)
    allrank.to_csv(os.path.join(odir, "ranking_all_dims.csv"), index=False)

    # LaTeX master ranking table per dim (top 30 combinations, full data in CSV)
    for dim in dims:
        tab = pd.read_csv(os.path.join(odir, f"ranking_dim{dim}.csv"), index_col=0)
        lines = [f"% Overall ranking of the (model, selection) combinations, PBO "
                 f"n={dim}. Sorted by average rank; top 30 of {len(tab)} shown.",
                 "\\setlength{\\tabcolsep}{8pt}", "\\begin{tabular}{lrrrr}",
                 "\\hline",
                 "Model $\\times$ selection & Avg.\\ rank & Norm.\\ quality & "
                 "Success & \\#fn \\\\", "\\hline"]
        for combo, r in tab.head(30).iterrows():
            lines.append(f"{_tex(combo)} & {r['avg_rank']:.2f} & "
                         f"{r['mean_norm_quality']:.3f} & {r['success_rate']:.3f} & "
                         f"{int(r['n_functions'])} \\\\")
        lines += ["\\hline", "\\end{tabular}"]
        with open(os.path.join(odir, f"table_ranking_dim{dim}.tex"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
    print("  overall/ summary_by_alg.csv, success_rate.csv, ranking_dim*.csv, "
          "friedman/nemenyi, ranking figures written")


def write_kruskal(runs, out, dims):
    odir = os.path.join(out, "overall")
    runs = runs.copy()
    runs["combo"] = runs["algorithm"] + "__" + runs["selection"]
    rows = []
    for (fid, dim), sub in runs.groupby(["function_id", "dimension"]):
        groups = [g["best_y"].values for _, g in sub.groupby("combo")
                  if len(g) > 0]
        if len(groups) < 2:
            continue
        try:
            stat, p = scipy_stats.kruskal(*groups)
        except ValueError:
            stat, p = np.nan, 1.0
        rows.append(dict(function_id=fid, dimension=dim, H=stat,
                         p_value=1.0 if np.isnan(p) else p))
    pd.DataFrame(rows).to_csv(os.path.join(odir, "kruskal_wallis.csv"), index=False)
    print(f"  overall/kruskal_wallis.csv ({len(rows)} tests)")


# ---------------------------------------------------------------------------
# 3. iohinspector trajectory figures (Phase B): AOCC, ECDF, fixed-budget
# ---------------------------------------------------------------------------
def phase_b(data_root, out, groups, algs, dims, runs):
    from iohinspector import (DataManager, plot_single_function_fixed_budget,
                              get_data_ecdf, get_sequence, transform_fval, get_aocc)
    import polars as pl

    def base_alg(n):
        return n.split("__")[0] if isinstance(n, str) else "NA"

    def sel_of(n):
        return (n.split("__")[1] if isinstance(n, str) and "__" in n else "NA")

    # champions: best per {bnd, mpc} by mean norm_quality (pooled) + all MN-FDA
    champs = set(a for a in algs if alg_family(a)[0] in ("mnfda", "mnfdap"))
    mq = runs.groupby("algorithm")["norm_quality"].mean()
    for kind in ("bnd", "mpc"):
        for k in (4, 8):
            cand = [a for a in algs if alg_family(a) == (kind, k) and a in mq.index]
            if cand:
                champs.add(max(cand, key=lambda a: mq[a]))
    champs = sorted(champs)
    print(f"  champions ({len(champs)}): {champs}")

    # DataManager.add_folder rebuilds its overview on each call (O(n^2) over the
    # 25k folders if built once globally).  Instead build a SMALL manager per
    # (function, dimension) -- only that cell's folders (<= 48*3*5) -- which keeps
    # every manager small and the total cost roughly linear.
    def load_cell(fid, dim):
        mgr = DataManager()
        for p in glob.glob(os.path.join(data_root, f"*_f{fid}_dim{dim}_s*")):
            if os.path.isdir(p) and glob.glob(os.path.join(p, "*.json")):
                try:
                    mgr.add_folder(p)
                except Exception:
                    pass
        return mgr

    for sel in SELECTION_ORDER:
        os.makedirs(os.path.join(out, "champions", sel), exist_ok=True)
        for g in groups:
            os.makedirs(os.path.join(out, "groups", g, sel), exist_ok=True)

    # per dim: accumulate AOCC + ECDF parts (tagged by algorithm_name)
    for dim in dims:
        fids = sorted(runs[runs["dimension"] == dim]["function_id"].unique())
        eval_max = BUDGET[dim]
        eval_values = get_sequence(1, eval_max, 50, scale_log=True,
                                   cast_to_int=True)
        aocc_parts, ecdf_parts = [], []
        for fid in fids:
            manager = load_cell(int(fid), int(dim))
            if len(manager.overview) == 0:
                continue
            data = (manager.select(function_ids=[int(fid)], dimensions=[int(dim)])
                    .load(monotonic=True, include_meta_data=True))
            if len(data) == 0:
                continue
            lb, ub = float(data["raw_y"].min()), float(data["raw_y"].max())
            if ub <= lb:
                continue
            dtr = transform_fval(data, lb=lb, ub=ub, scale_log=False,
                                 maximization=True)
            aocc_parts.append(get_aocc(dtr, eval_max=eval_max,
                              free_vars=["function_id", "algorithm_name"],
                              return_as_pandas=True))
            ecdf_parts.append(get_data_ecdf(data, maximization=True,
                              scale_f_log=False, f_min=lb, f_max=ub,
                              eval_values=eval_values, return_as_pandas=True))
            # champions fixed-budget convergence (per fid, dim, sel)
            dd = data.with_columns([
                pl.col("algorithm_name").map_elements(base_alg, return_dtype=pl.Utf8)
                  .alias("algorithm"),
                pl.col("algorithm_name").map_elements(sel_of, return_dtype=pl.Utf8)
                  .alias("selection")])
            for sel in SELECTION_ORDER:
                sub = dd.filter((pl.col("selection") == sel) &
                                (pl.col("algorithm").is_in(champs)))
                if len(sub) == 0:
                    continue
                sub = sub.with_columns(pl.col("algorithm").alias("algorithm_name"))
                fig, ax = plt.subplots(figsize=(7, 5))
                try:
                    plot_single_function_fixed_budget(
                        sub, maximization=True, measures=["mean"], ax=ax)
                except Exception:
                    plt.close(fig)
                    continue
                ax.set_title("")
                ax.set_xlabel("Evaluations")
                ax.set_ylabel("Best fitness")
                h, l = ax.get_legend_handles_labels()
                keep = [(hh, ll.strip("(),'\" ")) for hh, ll in zip(h, l)
                        if ll not in ("None", "variable", "mean")]
                if keep:
                    ax.legend([hh for hh, _ in keep], [ll for _, ll in keep],
                              ncol=2, frameon=False, fontsize=8)
                fig.tight_layout()
                for ext in ("pdf",):
                    fig.savefig(os.path.join(out, "champions", sel,
                                f"fixed_budget_f{int(fid)}_dim{dim}.{ext}"))
                plt.close(fig)

        # ---- AOCC tables per group x selection ----
        if aocc_parts:
            aocc = pd.concat(aocc_parts, ignore_index=True)
            aocc["algorithm"] = aocc["algorithm_name"].map(base_alg)
            aocc["selection"] = aocc["algorithm_name"].map(sel_of)
            for gname, galgs in groups.items():
                for sel in SELECTION_ORDER:
                    sub = aocc[(aocc["selection"] == sel) &
                               (aocc["algorithm"].isin(galgs))]
                    if sub.empty:
                        continue
                    gdir = os.path.join(out, "groups", gname, sel)
                    sub.to_csv(os.path.join(gdir, f"aocc_dim{dim}.csv"), index=False)
                    piv = sub.pivot_table(index="function_id", columns="algorithm",
                                          values="AOCC")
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

                    cap = (f"% AOCC (higher better), group {gname}, selection "
                           f"{sel}, n={dim}. Best per function bold.")
                    with open(os.path.join(gdir, f"table_aocc_dim{dim}.tex"),
                              "w") as fh:
                        fh.write(_bold_table(idx, cols, vo, ib, cap))
            # overall AOCC csv (all algorithms)
            aocc.to_csv(os.path.join(out, "overall", f"aocc_dim{dim}.csv"),
                        index=False)

        # ---- ECDF figures per group x selection ----
        if ecdf_parts:
            ecdf = pd.concat(ecdf_parts, ignore_index=True)
            ecdf = ecdf[ecdf["algorithm_name"].notna()].copy()
            ecdf["algorithm"] = ecdf["algorithm_name"].map(base_alg)
            ecdf["selection"] = ecdf["algorithm_name"].map(sel_of)
            for gname, galgs in groups.items():
                for sel in SELECTION_ORDER:
                    sub = ecdf[(ecdf["selection"] == sel) &
                               (ecdf["algorithm"].isin(galgs))]
                    if sub.empty:
                        continue
                    agg = (sub.groupby(["evaluations", "algorithm"])["eaf"]
                           .mean().reset_index())
                    fig, ax = plt.subplots(figsize=(7, 5))
                    for alg, grp in agg.groupby("algorithm"):
                        ax.plot(grp["evaluations"], grp["eaf"], label=alg)
                    ax.set_xscale("log")
                    ax.set_xlabel("Evaluations")
                    ax.set_ylabel("Proportion of (target, run) pairs")
                    ax.set_ylim(0, 1.02)
                    ax.legend(ncol=2, frameon=False, fontsize=7)
                    fig.tight_layout()
                    for ext in ("pdf",):
                        fig.savefig(os.path.join(out, "groups", gname, sel,
                                    f"ecdf_dim{dim}.{ext}"))
                    plt.close(fig)
        print(f"  dim {dim}: AOCC + ECDF + champion convergence done", flush=True)


# ---------------------------------------------------------------------------
def main():
    data_root = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA
    out = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT
    phase = sys.argv[3].lower() if len(sys.argv) > 3 else "all"
    os.makedirs(out, exist_ok=True)
    print(f"Data root: {data_root}\nOutput:    {out}\nPhase:     {phase}\n")

    print("Scanning jobs (completion + per-run extraction from JSON) ...")
    jobs, runs = scan_jobs(data_root)
    algs = sorted(jobs["algorithm"].unique())
    dims = sorted(jobs["dimension"].unique())
    groups = build_groups(algs)
    print(f"  {len(algs)} algorithms, dims={dims}, "
          f"{runs['function_id'].nunique()} functions, {len(runs)} runs recorded")
    print(f"  groups: {{" + ", ".join(f'{g}:{len(v)}' for g, v in groups.items())
          + "}\n")

    write_completion(jobs, runs, out, algs, dims)
    runs = add_quality_success(runs)

    if phase in ("all", "fast"):
        print("\nPhase A -- tables, ranking, CSVs:")
        write_final_tables(runs, groups, out, dims)
        write_summary_and_ranking(runs, out, algs, dims)
        write_kruskal(runs, out, dims)

    if phase in ("all", "figs"):
        print("\nPhase B -- iohinspector AOCC / ECDF / convergence figures:")
        phase_b(data_root, out, groups, algs, dims, runs)

    print(f"\nDone. Output in {out}")


if __name__ == "__main__":
    main()
