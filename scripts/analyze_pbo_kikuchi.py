"""
analyze_pbo_kikuchi.py -- statistics of E17: the MN-EDA (Kikuchi-approximation) variant of the best S1 configuration rtr + hyb50w
(results/pbo_jts_kikuchi_v2).  28 configurations: 16 independence-graph learners (chi-square at several levels, FDR, MI k-nearest neighbours, five screeners,
MI k-trees, screened k-trees) and, on three anchor graphs (chi75, gtest, ktree8), the sampler / prior variants gs3, gs30 (Gibbs sweeps), max (maximal cliques only for the
partial sampler) and sc (scaled prior of the region marginals).  Baseline = rtr+hyb50w with the PROBE Bayesian-network scaffold (PROBE R- of E15 v2), SG R+ = the best JT
configuration; references P3, LT-GOMEA, earlier JT scaffold.

Prerequisite:
    PBO_LAUNCHER=launch_pbo_kikuchi_experiments.py \\
      PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv,results/pbo_s2_v2_report/all_runs.csv,results/pbo_bhc_v2_report/all_runs.csv \\
      python3 scripts/analyze_pbo_jts.py results/pbo_jts_kikuchi_v2 results/pbo_kikuchi_report
Usage:  python3 scripts/analyze_pbo_kikuchi.py       # writes results/pbo_kikuchi_report/tables/*.csv
Inference as in the earlier reports (unit = function; paired Wilcoxon, Holm, bootstrap CIs, Friedman).
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import re
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
from pbo_screened_data import (BUDGETS, FN_CLASS, FN_NAMES, bootstrap_diff, ert, friedman_holm, holm, load_cross,  # noqa: E402
                               paired, parse_tag, success_at)

warnings.filterwarnings("ignore")
REP = os.path.join(_ROOT, "results", "pbo_kikuchi_report")
TAB = os.path.join(REP, "tables")
RAW = os.path.join(_ROOT, "results", "pbo_jts_kikuchi_v2")
E15V2 = os.path.join(_ROOT, "results", "pbo_s2_v2_report", "all_runs.csv")
os.makedirs(TAB, exist_ok=True)

REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
GRAPH16 = ["chi75", "chi05", "chi01", "chi001", "fdr05", "mi3", "mi6", "gtest", "rand", "minlink", "apsoft", "apknn", "ktree8", "ktree4", "sk_gtest", "sk_rand"]
ANCHORS = ["chi75", "gtest", "ktree8"]
VARIANTS = ["gs3", "gs30", "max", "sc"]
SAMPLER12 = [f"{a}+{v}" for a in ANCHORS for v in VARIANTS]
KIK = GRAPH16 + SAMPLER12
FAMILY = {**{c: "chi-square" for c in ("chi75", "chi05", "chi01", "chi001", "fdr05")}, **{c: "MI k-NN" for c in ("mi3", "mi6")},
          **{c: "screener" for c in ("gtest", "rand", "minlink", "apsoft", "apknn")}, **{c: "k-tree" for c in ("ktree8", "ktree4")},
          **{c: "screened k-tree" for c in ("sk_gtest", "sk_rand")}}
FAMS = ["chi-square", "MI k-NN", "screener", "k-tree", "screened k-tree"]
BASE = "baseline"
REFS = ["SG R+", "SG R-", "DIR R-"]


def save(df, name, index=True):
    df.to_csv(os.path.join(TAB, name + ".csv"), index=index)
    return df


def _launcher():
    spec = importlib.util.spec_from_file_location("lk", os.path.join(_ROOT, "slurm", "launch_pbo_kikuchi_experiments.py"))
    old = sys.argv
    sys.argv = ["x"]
    old_env = os.environ.get("KIK_SET")
    os.environ["KIK_SET"] = "all"
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
    finally:
        sys.argv = old
        if old_env is None:
            os.environ.pop("KIK_SET", None)
        else:
            os.environ["KIK_SET"] = old_env
    return m


def load_runs() -> pd.DataFrame:
    lk = _launcher()
    name_of = {lk.config_tag(kw): n for n, kw in lk.configs().items()}
    d = pd.read_csv(os.path.join(REP, "all_runs.csv"), low_memory=False)
    d["cfg"] = d["tag"].map(name_of)
    assert d["cfg"].notna().all() and d["cfg"].nunique() == 28, d["cfg"].nunique()
    d["origin"] = "E17"
    fm = d.groupby(["function_id", "dimension"])["fmax"].first()
    e = pd.read_csv(E15V2, low_memory=False)
    extra = []
    for name, pick in ((BASE, lambda c: c.learner == "probe_mpc" and c.init == "rand" and c.acc == 0),
                       ("SG R+", lambda c: c.learner == "sparse_gtest" and c.init == "rand" and c.acc > 0),
                       ("SG R-", lambda c: c.learner == "sparse_gtest" and c.init == "rand" and c.acc == 0),
                       ("DIR R-", lambda c: c.learner == "direct" and c.init == "rand" and c.acc == 0)):
        keep = [t for t in e["tag"].unique() if pick(parse_tag(t))]
        assert len(keep) == 1, (name, keep)
        a = e[e["tag"] == keep[0]].copy()
        a["fmax"] = [fm[(f, n)] for f, n in zip(a["function_id"], a["dimension"])]
        a["reached_best"] = np.isclose(a["best_y"], a["fmax"])
        a["first_hit_evals"] = a["first_hit_evals"].where(a["reached_best"], np.nan)
        a["cfg"], a["origin"] = name, "ref"
        extra.append(a)
    d = pd.concat([d] + extra, ignore_index=True)
    d["succ"] = d["reached_best"].astype(float)
    d["norm_y"] = d["best_y"] / d["fmax"]
    return d


def cells(d):
    return d.groupby(["function_id", "dimension", "pop_mult", "cfg"])["succ"].mean().unstack("cfg")


def contrast(a, b, **extra):
    m, p, n = paired(a, b)
    lo, hi = bootstrap_diff(a, b)
    return dict(diff=m, lo=lo, hi=hi, p=p, n_fn=n, **extra)


def add_holm(rows, by=None):
    df = pd.DataFrame(rows)
    df["p_holm"] = np.nan
    groups = [df.index] if by is None else [g.index for _, g in df.groupby(by)]
    for idx in groups:
        adj = holm({i: p for i, p in zip(idx, df.loc[idx, "p"].fillna(1.0))})
        for i in idx:
            df.loc[i, "p_holm"] = adj[i]
    return df


def core(d):
    C = cells(d)
    F = C.groupby(level="function_id").mean()
    p_all, ranks, _ = friedman_holm(F[KIK + [BASE]])
    rows = []
    for c in KIK + [BASE] + REFS:
        if c != BASE:
            m, p, n = paired(F[c], F[BASE])
            lo, hi = bootstrap_diff(F[c], F[BASE])
        else:
            m, p, lo, hi = 0.0, np.nan, 0.0, 0.0
        base_name = c.split("+")[0]
        row = dict(cfg=c, family=FAMILY.get(base_name, "-") if c in KIK else "-", variant=(c.split("+")[1] if "+" in c else ("graph" if c in GRAPH16 else "-")),
                   succ=F[c].mean(), mean_rank=ranks.get(c, np.nan), diff_base=m, lo=lo, hi=hi, p_base=p, norm_quality=d[d["cfg"] == c]["norm_y"].mean())
        for dim, pm in REGS:
            row[f"r{dim}_{pm}"] = C.xs((dim, pm), level=("dimension", "pop_mult"))[c].mean()
        rows.append(row)
    t = pd.DataFrame(rows)
    m_ = t["cfg"].isin(KIK)
    ph = holm({i: p for i, p in zip(t.index[m_], t.loc[m_, "p_base"].fillna(1.0))})
    t["p_holm_base"] = [ph.get(i, np.nan) for i in t.index]
    save(t.sort_values("succ", ascending=False), "kik_configs", index=False)
    p28, r28, _ = friedman_holm(F[KIK])
    pd.DataFrame([dict(friedman_p=p_all, n_fn=len(F), n_cfg=len(KIK) + 1, friedman28_p=p28, best_rank_cfg=r28.idxmin())]).to_csv(os.path.join(TAB, "kik_friedman.csv"), index=False)
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        p, rk, _ = friedman_holm(Cr[KIK])
        rr.append(dict(dimension=dim, pop_mult=pm, friedman_p=p, best_kik=Cr[KIK].mean().idxmax(), best_kik_mean=Cr[KIK].mean().max(),
                       worst_kik=Cr[KIK].mean().idxmin(), worst_kik_mean=Cr[KIK].mean().min(), baseline=Cr[BASE].mean(), sg=Cr["SG R+"].mean(),
                       n_above_base=int((Cr[KIK].mean() > Cr[BASE].mean()).sum())))
    save(pd.DataFrame(rr), "kik_regime_tests", index=False)
    save(C.groupby(level=["function_id", "dimension", "pop_mult"]).mean(), "kik_cells")
    save(F, "kik_per_function_all")
    return C, F


def factors(C, F):
    # graph learners against the paper default chi75, and the strictness of the chi-square test
    rows = [contrast(F[c], F["chi75"], cfg=c, family=FAMILY[c], succ=F[c].mean(), succ_ref=F["chi75"].mean()) for c in GRAPH16 if c != "chi75"]
    save(add_holm(rows), "kik_graph_vs_chi75", index=False)
    # families
    Ff = {f: F[[c for c in GRAPH16 if FAMILY[c] == f]].mean(axis=1) for f in FAMS}
    rows = []
    for i, a in enumerate(FAMS):
        rows.append(contrast(Ff[a], F[BASE], group_a=a, group_b="baseline", succ_a=Ff[a].mean(), succ_b=F[BASE].mean()))
    for i, a in enumerate(FAMS):
        for b in FAMS[i + 1:]:
            rows.append(contrast(Ff[a], Ff[b], group_a=a, group_b=b, succ_a=Ff[a].mean(), succ_b=Ff[b].mean()))
    save(add_holm(rows), "kik_families", index=False)
    # density/dimensions aside: sparse (screeners, k-NN) vs dense
    # sampler / prior variants against their anchor
    rows = []
    for a in ANCHORS:
        for v in VARIANTS:
            rows.append(contrast(F[f"{a}+{v}"], F[a], anchor=a, variant=v, succ=F[f"{a}+{v}"].mean(), succ_anchor=F[a].mean()))
    for v in VARIANTS:
        x = pd.concat([F[f"{a}+{v}"] for a in ANCHORS], axis=1).mean(axis=1)
        y = pd.concat([F[a] for a in ANCHORS], axis=1).mean(axis=1)
        rows.append(contrast(x, y, anchor="all three", variant=v, succ=x.mean(), succ_anchor=y.mean()))
    save(add_holm(rows, by="anchor"), "kik_variants", index=False)
    # variants by regime (mean over anchors)
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        row = dict(dimension=dim, pop_mult=pm, anchors=Cr[ANCHORS].mean().mean())
        for v in VARIANTS:
            row[v] = Cr[[f"{a}+{v}" for a in ANCHORS]].mean().mean()
        rr.append(row)
    save(pd.DataFrame(rr), "kik_variants_regime", index=False)


def references(d, C, F):
    import pbo_screened_data as psd
    psd.fmax_map = lambda: d[d["instance"] == 1].drop_duplicates(["function_id", "dimension"]).set_index(["function_id", "dimension"])["fmax"]
    X = load_cross()
    XC = X.groupby(["function_id", "dimension", "pop_mult", "name"])["succ"].mean().unstack("name").reindex(C.index)
    R = pd.DataFrame({"P3": XC["P3|S0"], "LT-GOMEA": XC["LT_GOMEA|S0"], "prev JT best (active_probe_dyn, S1)": XC["jt_scaffold_active_probe_dyn|S1"]})
    save(R, "ref_cells")
    Fmean = F[KIK].mean()
    best = Fmean.idxmax()
    best_fam = {f: Fmean[[c for c in GRAPH16 if FAMILY[c] == f]].idxmax() for f in FAMS}
    worst = Fmean.idxmin()
    keep = list(dict.fromkeys([BASE, "SG R+", "SG R-", "DIR R-", "chi75", best, worst] + list(best_fam.values())))
    ALL = pd.concat([C[keep], R], axis=1)
    save(ALL.groupby(level=["dimension", "pop_mult"]).mean().T, "ref_regime")
    FA = ALL.groupby(level="function_id").mean()
    save(FA, "ref_per_function")
    rows = []
    for c in list(dict.fromkeys([best, "chi75", "ktree8", worst, BASE, "SG R+"])):
        for r_ in ["P3", "LT-GOMEA", "prev JT best (active_probe_dyn, S1)", "SG R+", BASE, "DIR R-"]:
            if c == r_:
                continue
            a = F[c]
            b = FA[r_] if r_ in FA else F[r_]
            rows.append(contrast(a, b, config=c, reference=r_, succ=a.mean(), succ_ref=b.mean()))
    save(add_holm(rows), "ref_contrasts", index=False)
    nm = dict(best=best, worst=worst, **{f"best_{f}": v for f, v in best_fam.items()})
    save(pd.DataFrame([nm]), "ref_names", index=False)
    rows = []
    for c in keep:
        for dim, h in d[d["cfg"] == c].groupby("dimension"):
            rows.append(dict(cfg=c, dimension=dim, s10k=success_at(h, 10_200).mean()))
    save(pd.DataFrame(rows).pivot(index="cfg", columns="dimension", values="s10k"), "new_at_10k")
    return X, best, best_fam, worst


def efficiency(d, X):
    rows = []
    for c in sorted(d["cfg"].unique()):
        for (dim, pm), h in d[d["cfg"] == c].groupby(["dimension", "pop_mult"]):
            row = dict(cfg=c, dimension=dim, pop_mult=pm, succ=h["succ"].mean(), ert=ert(h), mean_first_hit=h.loc[h["succ"] > 0, "first_hit_evals"].mean(),
                       norm_quality=h["norm_y"].mean())
            for B in BUDGETS:
                row[f"s@{B}"] = success_at(h, B).mean()
            rows.append(row)
    for nm, key in (("P3", "P3|S0"), ("LT-GOMEA", "LT_GOMEA|S0")):
        for (dim, pm), h in X[X["name"] == key].groupby(["dimension", "pop_mult"]):
            row = dict(cfg=nm, dimension=dim, pop_mult=pm, succ=h["succ"].mean(), ert=ert(h.assign(first_hit_evals=h["evals"])), mean_first_hit=h.loc[h["succ"] > 0, "evals"].mean())
            for B in BUDGETS:
                row[f"s@{B}"] = ((h["succ"] > 0) & (h["evals"] <= B)).mean()
            rows.append(row)
    save(pd.DataFrame(rows), "kik_efficiency", index=False)


def classes(F, best):
    cls = pd.Series(FN_CLASS)
    Lm = pd.DataFrame({"baseline": F[BASE], "SG R+": F["SG R+"], "chi75": F["chi75"], "chi75+sc": F["chi75+sc"], "best": F[best]})
    for f in FAMS:
        Lm[f] = F[[c for c in GRAPH16 if FAMILY[c] == f]].mean(axis=1)
    rows = []
    for c, ids in cls.groupby(cls).groups.items():
        fids = list(ids)
        row = dict(fn_class=c, n_fn=len(fids), functions=",".join(map(str, fids)))
        for k in Lm.columns:
            row[k] = Lm.loc[fids, k].mean()
        rows.append(row)
    save(pd.DataFrame(rows), "kik_class", index=False)
    pf = Lm.copy()
    pf["name"] = [FN_NAMES[i] for i in pf.index]
    pf["class"] = [FN_CLASS[i] for i in pf.index]
    save(pf, "kik_per_function")


# ------------------------------------------------------------------------------------------- dynamics / run time
DIR_RE = re.compile(r"^(?P<tag>jts-.+)_f(?P<fid>\d+)_dim(?P<dim>\d+)_p(?P<pop>\d+)_c(?P<cap>\d+)_i(?P<inst>\d+)_s(?P<seed>\d+)$")


def _dyn(path):
    m = DIR_RE.match(os.path.basename(path))
    tp = os.path.join(path, "jts_trace.json")
    if not m or not os.path.exists(tp):
        return []
    T = json.load(open(tp))
    out = []
    for rk, r in T["runs"].items():
        tr, lt = r["trace"], r["learn_trace"]
        if not tr or not lt:
            continue
        best = np.array([t["best"] for t in tr], dtype=float)
        g = lambda k: np.array([np.nan if x.get(k) is None else x[k] for x in lt], dtype=float)
        e = g("n_edges")
        out.append(dict(tag=m["tag"], function_id=int(m["fid"]), dimension=int(m["dim"]), pop=int(m["pop"]), run=int(rk), gens=len(tr),
                        frac_gens_to_best=float(np.argmax(best >= best.max()) / max(1, len(tr) - 1)),
                        edges_first=e[0], edges_last=e[-1], edges_mean=np.nanmean(e), regions_mean=np.nanmean(g("n_regions")), neg_regions_mean=np.nanmean(g("n_neg_regions")),
                        max_region_mean=np.nanmean(g("max_region")), max_region_max=np.nanmax(g("max_region")), mean_region=np.nanmean(g("mean_region")),
                        best_gen0=float(best[0]), best_final=float(best.max())))
    return out


def dynamics(d, name_of):
    e = d[d["origin"] == "E17"]
    folders = sorted({os.path.join(RAW, f"{t}_f{f}_dim{dm}_p{p}_c{c}_i{i}_s{b}")
                      for t, f, dm, p, c, i, b in zip(e["tag"], e["function_id"], e["dimension"], e["pop"], e["cap"], e["instance"], e["block"])})
    with Pool(14) as pool:
        res = pool.map(_dyn, folders, chunksize=40)
    df = pd.DataFrame([r for rr in res for r in rr])
    df["cfg"] = df["tag"].map(name_of)
    df["pop_mult"] = df["pop"] // df["dimension"]
    for k in ("edges_first", "edges_last", "edges_mean"):
        df[k + "_pv"] = df[k] / df["dimension"]
    df.to_csv(os.path.join(TAB, "dynamics_runs.csv"), index=False)
    cols = ["gens", "frac_gens_to_best", "edges_first_pv", "edges_last_pv", "edges_mean_pv", "regions_mean", "neg_regions_mean", "max_region_mean", "max_region_max", "mean_region"]
    save(df.groupby("cfg")[cols].mean().reindex(KIK), "dynamics_by_cfg")
    save(df.groupby(["cfg", "dimension"])[cols].mean().reset_index(), "dynamics_by_cfg_dim", index=False)
    return df


_TIME_RE = re.compile(r"seed=\s*(\d+)\s+best=\s*([-\d.eE+]+)\s+evals=\s*(\d+)\s+gens=\s*(\d+)\s+time=\s*([\d.]+)s")
_DAT_RE = re.compile(r"^results_(?P<tag>jts-.+)_f(?P<fid>\d+)_dim(?P<dim>\d+)_p(?P<pop>\d+)_c(?P<cap>\d+)_i(?P<inst>\d+)_s(?P<seed>\d+)\.dat$")


def _time(path):
    m = _DAT_RE.match(os.path.basename(path))
    if not m:
        return []
    return [dict(tag=m["tag"], dimension=int(m["dim"]), pop=int(m["pop"]), seconds=float(s.group(5)), evals=int(s.group(3)), gens=int(s.group(4)))
            for s in _TIME_RE.finditer(open(path).read())]


def runtimes(name_of):
    files = glob.glob(os.path.join(RAW, "dat", "results_jts-*.dat"))
    with Pool(14) as pool:
        res = pool.map(_time, files, chunksize=100)
    df = pd.DataFrame([r for rr in res for r in rr])
    df["cfg"] = df["tag"].map(name_of)
    df.to_csv(os.path.join(TAB, "runtimes_runs.csv"), index=False)
    save(df.groupby(["cfg", "dimension"])["seconds"].mean().unstack("dimension").reindex(KIK), "runtime_by_cfg")
    save(df.groupby(["cfg", "dimension", "pop"])["seconds"].mean().unstack(["dimension", "pop"]).reindex(KIK), "runtime_by_cfg_regime")
    save(df.groupby("dimension")[["seconds", "evals", "gens"]].mean(), "runtime_summary")
    return df


def main():
    d = load_runs()
    lk = _launcher()
    name_of = {lk.config_tag(kw): n for n, kw in lk.configs().items()}
    print(f"{len(d)} runs, {d['cfg'].nunique()} configurations, origins {d['origin'].value_counts().to_dict()}")
    C, F = core(d)
    factors(C, F)
    X, best, best_fam, worst = references(d, C, F)
    efficiency(d, X)
    classes(F, best)
    dynamics(d, name_of)
    rt = runtimes(name_of)
    print("best:", best, best_fam, "worst:", worst, "| CPU hours", rt["seconds"].sum() / 3600)


if __name__ == "__main__":
    main()
