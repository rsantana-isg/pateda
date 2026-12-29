"""
analyze_pbo_accum_compare.py -- effect of the three changes of the accumulate-then-freeze study (E11/E12) against the
earlier pipeline (E9/E10): accumulated bivariate probabilities in generations 2-5 (ACC.0.8), structure fixed from generation 6
(FIX.5), 50% full-sampled rows (RHO.0.5), and no MPC-feedback freeze.

Prerequisites:
    PBO_LAUNCHER=launch_pbo_jts_accum_experiments.py PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv \
        python3 scripts/analyze_pbo_jts.py results/pbo_jts_accum results/pbo_accum_report
    PBO_ACCUM=1 python3 scripts/analyze_pbo_screened.py
Usage:
    PBO_ACCUM=1 python3 scripts/analyze_pbo_accum_compare.py
Output: results/pbo_accum_report/tables/cmp_*.csv

All comparisons are PAIRED: E9 and E11 (E10 and E12) use the same functions, dimensions, populations, evaluation caps and
seeds (11-15; 1-5), and success is measured against the same best-known fitness (identical in both data sets).
Inference is at the function level (success averaged over the six regimes, paired Wilcoxon over the 25 / 15 functions,
Holm within each family, bootstrap intervals over functions), as in the earlier report.
"""
from __future__ import annotations

import json
import os
import re
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

assert os.environ.get("PBO_ACCUM") == "1", "run with PBO_ACCUM=1"
from pbo_screened_data import (BUDGETS, FN_CLASS, FN_NAMES, JTS_ALL, REP, SCREENED_REP, TAB, bootstrap_diff, ert,
                               holm, paired, parse_tag, short_label, success_at, tag_fields)
from analyze_pbo_screened import ablation_labels, add_holm, contrast, fn_level

warnings.filterwarnings("ignore")
OLD_JTS = os.path.join(os.path.dirname(JTS_ALL), "pbo_jts_all")


def save(df, name, index=True):
    df.to_csv(os.path.join(TAB, name + ".csv"), index=index)
    return df


def load(path, exps):
    d = pd.read_csv(path, low_memory=False)
    d = d[d["exps"].isin(exps)].copy()
    tf = {t: tag_fields(t) for t in d["tag"].unique()}
    for k in ("learner", "screener", "form", "variant", "rho", "acc", "fix_at"):
        d[k] = d["tag"].map(lambda t: tf[t][k])
    d["label"] = d["tag"].map(short_label)
    d["succ"] = d["reached_best"].astype(float)
    d["norm_y"] = d["best_y"] / d["fmax"]
    return d


def cell_matrix(d, key="label"):
    return d.groupby(["function_id", "dimension", "pop_mult", key])["succ"].mean().unstack(key)


def groups(labels):
    scr = [l for l in labels if not l.startswith(("DIR", "SG"))]
    return {"DIR (A,B)": ["DIR A", "DIR B"], "SG (A,B)": ["SG A", "SG B"], "all screened": scr,
            "screeners (Null, G-test, MinLink)": [l for l in scr if l.startswith(("Null", "G-test", "MinLink"))],
            "overlapping AP": [l for l in scr if l.startswith("AP-")],
            "screened A": [l for l in scr if l.endswith("A")], "screened B": [l for l in scr if l.endswith("B")]}


# ----------------------------------------------------------------------------------------------------- main grid
def main_grid(d9, d11):
    C9, C11 = cell_matrix(d9), cell_matrix(d11)
    assert set(C9.columns) == set(C11.columns) and C9.index.equals(C11.index)
    F9, F11 = fn_level(C9), fn_level(C11)
    rows = []
    for l in C9.columns:
        m, p, n = paired(F11[l], F9[l])
        lo, hi = bootstrap_diff(F11[l], F9[l])
        rows.append(dict(label=l, e9=F9[l].mean(), e11=F11[l].mean(), diff=m, lo=lo, hi=hi, p=p, p_cells=paired(C11[l], C9[l])[1]))
    t = add_holm(rows)
    save(t.sort_values("diff"), "cmp_learners", index=False)

    # group-level changes
    G = groups(list(C9.columns))
    FG9 = pd.DataFrame({g: F9[c].mean(axis=1) for g, c in G.items()})
    FG11 = pd.DataFrame({g: F11[c].mean(axis=1) for g, c in G.items()})
    FG9["all 28"], FG11["all 28"] = F9.mean(axis=1), F11.mean(axis=1)
    rows = []
    for g in FG9.columns:
        m, p, n = paired(FG11[g], FG9[g])
        lo, hi = bootstrap_diff(FG11[g], FG9[g])
        rows.append(dict(group=g, e9=FG9[g].mean(), e11=FG11[g].mean(), diff=m, lo=lo, hi=hi, p=p))
    save(add_holm(rows), "cmp_groups", index=False)

    # per regime, by group
    rows = []
    for (dim, pm), a in C9.groupby(level=["dimension", "pop_mult"]):
        b = C11.xs((dim, pm), level=("dimension", "pop_mult"))
        a = a.droplevel(["dimension", "pop_mult"])
        for g, c in list(G.items()) + [("all 28", list(C9.columns))]:
            sa, sb = a[c].mean(axis=1), b[c].mean(axis=1)
            m, p, n = paired(sb, sa)
            lo, hi = bootstrap_diff(sb, sa)
            rows.append(dict(dimension=dim, pop_mult=pm, group=g, e9=sa.mean(), e11=sb.mean(), diff=m, lo=lo, hi=hi, p=p))
    save(add_holm(rows), "cmp_regime_groups", index=False)

    # per function, by group
    rows = []
    for f in F9.index:
        row = dict(function_id=f, name=FN_NAMES[f], fn_class=FN_CLASS[f])
        for g, c in list(G.items()) + [("all 28", list(C9.columns))]:
            row[f"{g} e9"] = F9.loc[f, c].mean()
            row[f"{g} e11"] = F11.loc[f, c].mean()
            row[f"{g} diff"] = row[f"{g} e11"] - row[f"{g} e9"]
        rows.append(row)
    pf = pd.DataFrame(rows)
    save(pf, "cmp_per_function", index=False)
    cls = []
    for c, g in pf.groupby("fn_class"):
        row = dict(fn_class=c, n_fn=len(g), functions=",".join(map(str, g["function_id"])))
        for k in ("DIR (A,B)", "SG (A,B)", "all screened", "all 28"):
            row[f"{k} e9"], row[f"{k} e11"] = g[f"{k} e9"].mean(), g[f"{k} e11"].mean()
            row[f"{k} diff"] = row[f"{k} e11"] - row[f"{k} e9"]
        cls.append(row)
    save(pd.DataFrame(cls), "cmp_class", index=False)

    # ordering of controls and screened learners in the two studies (function-level contrasts)
    rows = []
    for tag, FG in (("E9", FG9), ("E11", FG11)):
        for a, b in (("all screened", "DIR (A,B)"), ("all screened", "SG (A,B)"), ("DIR (A,B)", "SG (A,B)"),
                     ("screeners (Null, G-test, MinLink)", "overlapping AP")):
            m, p, n = paired(FG[a], FG[b])
            lo, hi = bootstrap_diff(FG[a], FG[b])
            rows.append(dict(study=tag, a=a, b=b, diff=m, lo=lo, hi=hi, p=p))
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    for st, idx in t.groupby("study").groups.items():
        adj = holm({i: p for i, p in zip(idx, t.loc[idx, "p"])})
        t.loc[idx, "p_holm"] = [adj[i] for i in idx]
    save(t, "cmp_ordering", index=False)

    # efficiency: success / first hit / ERT / s@budget per group and study
    er = []
    for study, d in (("E9", d9), ("E11", d11)):
        for g, c in list(G.items()) + [("all 28", sorted(d["label"].unique()))]:
            sub = d[d["label"].isin(c)]
            for (dim, pm), h in sub.groupby(["dimension", "pop_mult"]):
                row = dict(study=study, group=g, dimension=dim, pop_mult=pm, succ=h["succ"].mean(), ert=ert(h),
                           mean_first_hit=h.loc[h["succ"] > 0, "first_hit_evals"].mean())
                for B in BUDGETS:
                    row[f"s@{B}"] = success_at(h, B).mean()
                er.append(row)
    save(pd.DataFrame(er), "cmp_efficiency", index=False)
    return C9, C11


# ----------------------------------------------------------------------------------------------------- ablations
def ablations(d10, d12):
    n10, _ = ablation_labels(sorted(d10["tag"].unique()), False, "base")
    n12, _ = ablation_labels(sorted(d12["tag"].unique()), True, "base")
    d10 = d10.assign(v=d10["tag"].map(n10))
    d12 = d12.assign(v=d12["tag"].map(n12))
    C10 = d10.groupby(["function_id", "dimension", "pop_mult", "v"])["succ"].mean().unstack("v")
    C12 = d12.groupby(["function_id", "dimension", "pop_mult", "v"])["succ"].mean().unstack("v")
    F10, F12 = fn_level(C10), fn_level(C12)
    common = [v for v in C12.columns if v in C10.columns]
    rho_matched = {"no full-sampling fraction", "5% full rows", "20% full rows"}
    rows = []
    for v in common:
        m, p, n = paired(F12[v], F10[v])
        lo, hi = bootstrap_diff(F12[v], F10[v])
        rows.append(dict(variant=v, e10=F10[v].mean(), e12=F12[v].mean(), diff=m, lo=lo, hi=hi, p=p,
                         rho_matched=v in rho_matched,
                         diff_pm10=(C12.xs(10, level="pop_mult")[v] - C10.xs(10, level="pop_mult")[v]).mean(),
                         diff_pm50=(C12.xs(50, level="pop_mult")[v] - C10.xs(50, level="pop_mult")[v]).mean()))
    t = add_holm(rows)
    save(t, "cmp_ablations", index=False)
    # clean estimate of accumulate+freeze (+ no feedback): the three variants with the same full-sampling fraction in both studies
    pooled10 = F10[list(rho_matched & set(common))].mean(axis=1)
    pooled12 = F12[list(rho_matched & set(common))].mean(axis=1)
    m, p, n = paired(pooled12, pooled10)
    lo, hi = bootstrap_diff(pooled12, pooled10)
    save(pd.DataFrame([dict(e10=pooled10.mean(), e12=pooled12.mean(), diff=m, lo=lo, hi=hi, p=p, n_fn=n,
                            variants=", ".join(sorted(rho_matched & set(common))))]), "cmp_ablations_rho_matched", index=False)
    # effect of the full-sampling fraction under accumulate+freeze (E12 variants against the 50% base)
    save(pd.DataFrame({"E10": F10.mean(), "E12": F12.mean()}), "cmp_ablations_means")
    return F10, F12


# ----------------------------------------------------------------------------------------------------- edges / dynamics
DIR_RE = re.compile(r"^(?P<tag>jts-.+)_f(?P<fid>\d+)_dim(?P<dim>\d+)_p(?P<pop>\d+)_c(?P<cap>\d+)_i(?P<inst>\d+)_s(?P<seed>\d+)$")


def _edges(args):
    root, path, main_block, freeze_idx = args
    m = DIR_RE.match(os.path.basename(path))
    if not m or int(m["seed"]) != main_block:
        return []
    tp = os.path.join(path, "jts_trace.json")
    if not os.path.exists(tp):
        return []
    T = json.load(open(tp))
    out = []
    for rk, r in T["runs"].items():
        lt = [l["n_edges"] for l in r["learn_trace"] if l.get("n_edges") is not None]
        tr = r["trace"]
        def mean_of(key, rows):
            v = [t[key] for t in rows if t.get(key) is not None]
            return float(np.mean(v)) if v else np.nan
        out.append(dict(tag=m["tag"], function_id=int(m["fid"]), dimension=int(m["dim"]), pop=int(m["pop"]), run=rk,
                        first=lt[0], at_freeze=lt[min(freeze_idx, len(lt) - 1)], last=lt[-1], mean=float(np.mean(lt)),
                        acc_partial=mean_of("acc_partial", tr), acc_full=mean_of("acc_full", tr),
                        acc_partial_late=mean_of("acc_partial", tr[len(tr) // 2:]), acc_full_late=mean_of("acc_full", tr[len(tr) // 2:])))
    return out


def edges():
    rows = []
    for study, root, tagfilter in (("E9", OLD_JTS, lambda t: "INIT.arch" in t and "RHO.0.1-" in t and "-S.hyb" in t),
                                   ("E11", JTS_ALL, lambda t: "ACC.0.8" in t)):
        folders = [(root, os.path.join(root, d), 11, 4) for d in os.listdir(root)
                   if d.startswith("jts-") and "_dim" in d and tagfilter(d) and d.endswith("_s11")]
        with Pool(14) as p:
            res = p.map(_edges, folders, chunksize=40)
        df = pd.DataFrame([r for rr in res for r in rr])
        df["study"] = study
        df["label"] = df["tag"].map(short_label)
        df["edges_per_var_at_freeze"] = df["at_freeze"] / df["dimension"]
        rows.append(df)
    df = pd.concat(rows)
    df.to_csv(os.path.join(TAB, "cmp_edges_runs.csv"), index=False)
    g = df.groupby(["study", "label", "dimension"]).agg(first=("first", "mean"), at_freeze=("at_freeze", "mean"), last=("last", "mean"),
                                                        mean=("mean", "mean"), acc_partial=("acc_partial", "mean"), acc_full=("acc_full", "mean"),
                                                        acc_partial_late=("acc_partial_late", "mean"), acc_full_late=("acc_full_late", "mean")).reset_index()
    g["first_per_var"] = g["first"] / g["dimension"]
    g["freeze_per_var"] = g["at_freeze"] / g["dimension"]
    g["last_per_var"] = g["last"] / g["dimension"]
    g["mean_per_var"] = g["mean"] / g["dimension"]
    save(g, "cmp_edges", index=False)
    return g


def runtimes():
    a = pd.read_csv(os.path.join(SCREENED_REP, "tables", "runtimes_runs.csv"))
    b = pd.read_csv(os.path.join(TAB, "runtimes_runs.csv"))
    a = a[a["tag"].map(lambda t: "INIT.arch" in t and "RHO.0.1-" in t and "-S.hyb" in t and parse_tag(t).kmode == "pow")]
    out = []
    for study, d in (("E9", a), ("E11", b)):
        d = d.copy()
        d["cls"] = d["label"].map(lambda l: "DIR" if l.startswith("DIR") else "SG" if l.startswith("SG") else "screened")
        g = d.groupby(["cls", "dimension", "pop_mult"])["seconds"].mean().reset_index()
        g["study"] = study
        out.append(g)
    save(pd.concat(out), "cmp_runtime", index=False)


def main():
    d9 = load(os.path.join(SCREENED_REP, "all_runs.csv"), ["E9"])
    d11 = load(os.path.join(REP, "all_runs.csv"), ["E11"])
    d10 = load(os.path.join(SCREENED_REP, "all_runs.csv"), ["E10"])
    d12 = load(os.path.join(REP, "all_runs.csv"), ["E12"])
    print(f"E9 {len(d9)}, E11 {len(d11)}, E10 {len(d10)}, E12 {len(d12)} runs")
    main_grid(d9, d11)
    ablations(d10, d12)
    edges()
    runtimes()
    print("written", TAB)


if __name__ == "__main__":
    main()
