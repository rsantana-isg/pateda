"""
analyze_pbo_tri_model.py -- statistics of E20: the TriModel ensemble (univariate + connected tree + JT scaffold, the tree and the scaffold built from the same MI matrix)
with three split rules (uniform, improvement, correlation), ablations (scaffold only, tree+scaffold, univariate+scaffold) and the hybrid sampler (results/pbo_jts_tri_model).
References: baseline rtr+hyb50w (PROBE R-), SG R+, BN B-ihd-P (E16 v2), BN f67-fit (E19), P3, LT-GOMEA, the earlier JT scaffold.

Prerequisite:
    PBO_LAUNCHER=launch_pbo_tri_model_experiments.py \\
      PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv,results/pbo_s2_v2_report/all_runs.csv,results/pbo_bhc_v2_report/all_runs.csv,results/pbo_bhc_split_report/all_runs.csv \\
      python3 scripts/analyze_pbo_jts.py results/pbo_jts_tri_model results/pbo_tri_model_report
Usage:  python3 scripts/analyze_pbo_tri_model.py        # writes results/pbo_tri_model_report/tables/*.csv
Inference as in the earlier reports (unit = function; paired Wilcoxon over the 25 functions, Holm within each family, bootstrap CIs, Friedman).
"""
from __future__ import annotations

import glob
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
# TRI_VARIANT=boltz: the Boltzmann re-run of E20 (whole population, beta 1.5); the E20 truncation runs then enter as the references "trunc <cfg>"
BOLTZ2 = os.environ.get("TRI_VARIANT", "") == "boltz2"      # beta 2.0 re-run: E20 (truncation) and E21 (beta 1.5) enter as references "trunc <cfg>", "b1.5 <cfg>"
BOLTZ = os.environ.get("TRI_VARIANT", "") in ("boltz", "boltz2")
# TRI_VARIANT=boltz2mpc (E23): the beta 2.0 grid with the MPC of every active model added to each generation (M.tri); E22 enters as the paired counterpart "b2.0 <cfg>"
BMPC = os.environ.get("TRI_VARIANT", "") == "boltz2mpc"
REP = os.path.join(_ROOT, "results", "pbo_tri_model_boltz_b2.0_mpc_report" if BMPC else "pbo_tri_model_boltz_b2.0_report" if BOLTZ2 else "pbo_tri_model_boltz_report" if BOLTZ else "pbo_tri_model_report")
TAB = os.path.join(REP, "tables")
RAW = os.path.join(_ROOT, "results", "pbo_jts_tri_model_boltz_b2.0_mpc" if BMPC else "pbo_jts_tri_model_boltz_b2.0" if BOLTZ2 else "pbo_jts_tri_model_boltz" if BOLTZ else "pbo_jts_tri_model")
E21 = os.path.join(_ROOT, "results", "pbo_tri_model_boltz_report", "all_runs.csv")
E22 = os.path.join(_ROOT, "results", "pbo_tri_model_boltz_b2.0_report", "all_runs.csv")
E22RAW = os.path.join(_ROOT, "results", "pbo_jts_tri_model_boltz_b2.0")
E20 = os.path.join(_ROOT, "results", "pbo_tri_model_report", "all_runs.csv")
E15V2 = os.path.join(_ROOT, "results", "pbo_s2_v2_report", "all_runs.csv")
E16V2 = os.path.join(_ROOT, "results", "pbo_bhc_v2_report", "all_runs.csv")
E19 = os.path.join(_ROOT, "results", "pbo_bhc_split_report", "all_runs.csv")
os.makedirs(TAB, exist_ok=True)

CFGS = ["uniform", "improvement", "correlation", "scaf_only", "tree_scaf", "uni_scaf", "hyb_uniform", "hyb_improvement"]
SPLIT3 = ["uniform", "improvement", "correlation"]
BASE = "baseline"
REFS = ["SG R+", "BN B-ihd-P", "BN f67-fit"]
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]


def save(df, name, index=True):
    df.to_csv(os.path.join(TAB, name + ".csv"), index=index)
    return df


def cfg_of(c):
    hyb = c.sampler == "hyb"
    if c.tri_members == "s":
        return "scaf_only"
    if c.tri_members == "ts":
        return "tree_scaf"
    if c.tri_members == "us":
        return "uni_scaf"
    return ("hyb_" if hyb else "") + c.tri_split


def load_runs() -> pd.DataFrame:
    d = pd.read_csv(os.path.join(REP, "all_runs.csv"), low_memory=False)
    cf = {t: parse_tag(t) for t in d["tag"].unique()}
    d["cfg"] = d["tag"].map(lambda t: cfg_of(cf[t]))
    d["origin"] = "E20"
    fm = d.groupby(["function_id", "dimension"])["fmax"].first()
    extra = []
    picks = (("baseline", E15V2, lambda c: c.learner == "probe_mpc" and c.init == "rand" and c.acc == 0 and c.bhc == "none"),
             ("SG R+", E15V2, lambda c: c.learner == "sparse_gtest" and c.init == "rand" and c.acc > 0 and c.bhc == "none"),
             ("BN B-ihd-P", E16V2, lambda c: c.learner == "probe_mpc" and c.bhc == "B" and c.bshare == "ihd" and c.ties == 1 and c.op_split == "none"),
             ("BN f67-fit", E19, lambda c: c.learner == "probe_mpc" and c.bhc == "B" and c.bshare == "fit" and c.ties == 1 and c.op_split == "none"
              and round(c.bfrac, 6) == 0.666667))
    cache = {}
    for name, path, pick in picks:
        if path not in cache:
            cache[path] = pd.read_csv(path, low_memory=False)
        e = cache[path]
        keep = [t for t in e["tag"].unique() if pick(parse_tag(t))]
        assert len(keep) == 1, (name, keep)
        a = e[e["tag"] == keep[0]].copy()
        a["fmax"] = [fm[(f, n)] for f, n in zip(a["function_id"], a["dimension"])]
        a["reached_best"] = np.isclose(a["best_y"], a["fmax"])
        a["first_hit_evals"] = a["first_hit_evals"].where(a["reached_best"], np.nan)
        a["cfg"], a["origin"] = name, "ref"
        extra.append(a)
    if BOLTZ:
        t = pd.read_csv(E20, low_memory=False)
        cft = {x: cfg_of(parse_tag(x)) for x in t["tag"].unique()}
        t["cfg"] = "trunc " + t["tag"].map(cft)
        t["fmax"] = [fm[(f, n)] for f, n in zip(t["function_id"], t["dimension"])]
        t["reached_best"] = np.isclose(t["best_y"], t["fmax"])
        t["first_hit_evals"] = t["first_hit_evals"].where(t["reached_best"], np.nan)
        t["origin"] = "ref"
        extra.append(t)
    if BOLTZ2:
        t = pd.read_csv(E21, low_memory=False)
        cft = {x: cfg_of(parse_tag(x)) for x in t["tag"].unique()}
        t["cfg"] = "b1.5 " + t["tag"].map(cft)
        t["fmax"] = [fm[(f, n)] for f, n in zip(t["function_id"], t["dimension"])]
        t["reached_best"] = np.isclose(t["best_y"], t["fmax"])
        t["first_hit_evals"] = t["first_hit_evals"].where(t["reached_best"], np.nan)
        t["origin"] = "ref"
        extra.append(t)
    if BMPC:
        # drop configurations whose grid is incomplete (a cell needs 5 runs); the ablation is then reported as missing
        n = d.groupby(["tag", "function_id", "dimension", "pop"])["run_idx"].transform("size")
        bad = sorted(d.loc[n < 5, "cfg"].unique())
        if bad:
            print("WARNING: incomplete configurations dropped:", bad)
            d = d[~d["cfg"].isin(bad)]
        t = pd.read_csv(E22, low_memory=False)
        cft = {x: cfg_of(parse_tag(x)) for x in t["tag"].unique()}
        t["cfg"] = "b2.0 " + t["tag"].map(cft)
        t["fmax"] = [fm[(f, n_)] for f, n_ in zip(t["function_id"], t["dimension"])]
        t["reached_best"] = np.isclose(t["best_y"], t["fmax"])
        t["first_hit_evals"] = t["first_hit_evals"].where(t["reached_best"], np.nan)
        t["origin"] = "ref"
        extra.append(t)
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
    p_all, ranks, _ = friedman_holm(F[CFGS + [BASE]])
    rows = []
    for c in CFGS + [BASE] + REFS:
        if c != BASE:
            m, p, n = paired(F[c], F[BASE])
            lo, hi = bootstrap_diff(F[c], F[BASE])
        else:
            m, p, lo, hi = 0.0, np.nan, 0.0, 0.0
        row = dict(cfg=c, succ=F[c].mean(), mean_rank=ranks.get(c, np.nan), diff_base=m, lo=lo, hi=hi, p_base=p, norm_quality=d[d["cfg"] == c]["norm_y"].mean())
        for dim, pm in REGS:
            row[f"r{dim}_{pm}"] = C.xs((dim, pm), level=("dimension", "pop_mult"))[c].mean()
        rows.append(row)
    t = pd.DataFrame(rows)
    m_ = t["cfg"].isin(CFGS)
    ph = holm({i: p for i, p in zip(t.index[m_], t.loc[m_, "p_base"].fillna(1.0))})
    t["p_holm_base"] = [ph.get(i, np.nan) for i in t.index]
    save(t.sort_values("succ", ascending=False), "tri_configs", index=False)
    pd.DataFrame([dict(friedman_p=p_all, n_fn=len(F), n_cfg=len(CFGS) + 1)]).to_csv(os.path.join(TAB, "tri_friedman.csv"), index=False)
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        p, rk, _ = friedman_holm(Cr[CFGS + [BASE]])
        rr.append(dict(dimension=dim, pop_mult=pm, friedman_p=p, best=Cr[CFGS].mean().idxmax(), best_mean=Cr[CFGS].mean().max(), worst=Cr[CFGS].mean().idxmin(),
                       worst_mean=Cr[CFGS].mean().min(), baseline=Cr[BASE].mean(), sg=Cr["SG R+"].mean(), n_above_base=int((Cr[CFGS].mean() > Cr[BASE].mean()).sum())))
    save(pd.DataFrame(rr), "tri_regime_tests", index=False)
    save(C.groupby(level=["function_id", "dimension", "pop_mult"]).mean(), "tri_cells")
    save(F, "tri_per_function_all")
    return C, F


def contrasts(C, F):
    fams = {
        "split rule (full sampling)": [("improvement", "uniform"), ("correlation", "uniform"), ("correlation", "improvement")],
        "split rule (hybrid)": [("hyb_improvement", "hyb_uniform")],
        "ensemble vs scaffold alone": [("uniform", "scaf_only"), ("improvement", "scaf_only"), ("correlation", "scaf_only")],
        "ablation (uniform split)": [("uniform", "tree_scaf"), ("uniform", "uni_scaf"), ("tree_scaf", "scaf_only"), ("uni_scaf", "scaf_only"), ("tree_scaf", "uni_scaf")],
        "hybrid vs full": [("hyb_uniform", "uniform"), ("hyb_improvement", "improvement")],
        "vs baseline": [(c, BASE) for c in CFGS],
        "vs SG R+": [(c, "SG R+") for c in CFGS],
    }
    rows = []
    for fam, prs in fams.items():
        for a, b in prs:
            if a not in F or b not in F:
                continue
            rows.append(contrast(F[a], F[b], family=fam, va=a, vb=b, succ_a=F[a].mean(), succ_b=F[b].mean()))
    save(add_holm(rows, by="family"), "tri_contrasts", index=False)
    # per regime: the means of the configurations
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        rr.append(dict(dimension=dim, pop_mult=pm, **{c: Cr[c].mean() for c in CFGS + [BASE, "SG R+"]}))
    save(pd.DataFrame(rr), "tri_regime_cfgs", index=False)


def vs_trunc(C, F, ref="trunc", out="trunc"):
    """Boltzmann (whole population, beta 1.5) against the E20 truncation (top 50%, proportional) for the same configuration."""
    rows, rr = [], []
    for c in CFGS:
        r = contrast(F[c], F[ref + " " + c], cfg=c, succ=F[c].mean(), succ_trunc=F[ref + " " + c].mean(), p_cells=paired(C[c], C[ref + " " + c])[1])
        rows.append(r)
        for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
            Cr = Cr.droplevel(["dimension", "pop_mult"])
            rr.append(dict(cfg=c, dimension=dim, pop_mult=pm, boltz=Cr[c].mean(), trunc=Cr[ref + " " + c].mean(), diff=Cr[c].mean() - Cr[ref + " " + c].mean(),
                           n_better=int((Cr[c] > Cr[ref + " " + c]).sum()), n_worse=int((Cr[c] < Cr[ref + " " + c]).sum())))
    save(add_holm(rows), out + "_contrasts", index=False)
    save(pd.DataFrame(rr), out + "_regimes", index=False)
    tf = F[[ref + " " + c for c in CFGS]]
    p_all, ranks, _ = friedman_holm(pd.concat([F[CFGS], tf], axis=1))
    save(pd.DataFrame([dict(friedman_p=p_all)]), out + "_friedman", index=False)
    save(pd.DataFrame({"cfg": CFGS, "boltz": [F[c].mean() for c in CFGS], "trunc": [F[ref + " " + c].mean() for c in CFGS]}), out + "_pairs", index=False)
    # per function: boltz minus trunc, averaged over the 8 configurations
    dif = pd.DataFrame({c: F[c] - F[ref + " " + c] for c in CFGS})
    save(dif.assign(mean=dif.mean(axis=1)), out + "_per_function")


def references(d, C, F):
    import pbo_screened_data as psd
    psd.fmax_map = lambda: d[d["instance"] == 1].drop_duplicates(["function_id", "dimension"]).set_index(["function_id", "dimension"])["fmax"]
    X = load_cross()
    XC = X.groupby(["function_id", "dimension", "pop_mult", "name"])["succ"].mean().unstack("name").reindex(C.index)
    R = pd.DataFrame({"P3": XC["P3|S0"], "LT-GOMEA": XC["LT_GOMEA|S0"], "prev JT best (active_probe_dyn, S1)": XC["jt_scaffold_active_probe_dyn|S1"]})
    save(R, "ref_cells")
    Fmean = F[CFGS].mean()
    best, worst = Fmean.idxmax(), Fmean.idxmin()
    keep = list(dict.fromkeys([BASE, "SG R+", "BN f67-fit", best, "scaf_only", "uniform", "improvement", "correlation", worst]))
    ALL = pd.concat([C[keep], R], axis=1)
    save(ALL.groupby(level=["dimension", "pop_mult"]).mean().T, "ref_regime")
    FA = ALL.groupby(level="function_id").mean()
    save(FA, "ref_per_function")
    rows = []
    for c in list(dict.fromkeys([best, "uniform", "improvement", "correlation", "scaf_only", worst])):
        for r_ in ["P3", "LT-GOMEA", "prev JT best (active_probe_dyn, S1)", "SG R+", BASE, "BN f67-fit"]:
            if c == r_:
                continue
            a, b = F[c], FA[r_]
            rows.append(contrast(a, b, config=c, reference=r_, succ=a.mean(), succ_ref=b.mean(), p_cells=paired(C[c], ALL[r_])[1]))
    save(add_holm(rows), "ref_contrasts", index=False)
    save(pd.DataFrame([dict(best=best, worst=worst)]), "ref_names", index=False)
    rows = []
    for c in keep:
        for dim, h in d[d["cfg"] == c].groupby("dimension"):
            rows.append(dict(cfg=c, dimension=dim, s10k=success_at(h, 10_200).mean()))
    save(pd.DataFrame(rows).pivot(index="cfg", columns="dimension", values="s10k"), "new_at_10k")
    return X, best, worst


def efficiency(d, X):
    rows = []
    for c in sorted(d["cfg"].unique()):
        for (dim, pm), h in d[d["cfg"] == c].groupby(["dimension", "pop_mult"]):
            row = dict(cfg=c, dimension=dim, pop_mult=pm, succ=h["succ"].mean(), ert=ert(h), mean_first_hit=h.loc[h["succ"] > 0, "first_hit_evals"].mean(), norm_quality=h["norm_y"].mean())
            for B in BUDGETS:
                row[f"s@{B}"] = success_at(h, B).mean()
            rows.append(row)
    for nm, key in (("P3", "P3|S0"), ("LT-GOMEA", "LT_GOMEA|S0")):
        for (dim, pm), h in X[X["name"] == key].groupby(["dimension", "pop_mult"]):
            row = dict(cfg=nm, dimension=dim, pop_mult=pm, succ=h["succ"].mean(), ert=ert(h.assign(first_hit_evals=h["evals"])), mean_first_hit=h.loc[h["succ"] > 0, "evals"].mean())
            for B in BUDGETS:
                row[f"s@{B}"] = ((h["succ"] > 0) & (h["evals"] <= B)).mean()
            rows.append(row)
    save(pd.DataFrame(rows), "tri_efficiency", index=False)


def classes(F, best):
    cls = pd.Series(FN_CLASS)
    Lm = pd.DataFrame({"baseline": F[BASE], "SG R+": F["SG R+"], "best": F[best]})
    for c in CFGS:
        Lm[c] = F[c]
    rows = []
    for c, ids in cls.groupby(cls).groups.items():
        fids = list(ids)
        row = dict(fn_class=c, n_fn=len(fids), functions=",".join(map(str, fids)))
        for k in Lm.columns:
            row[k] = Lm.loc[fids, k].mean()
        rows.append(row)
    save(pd.DataFrame(rows), "tri_class", index=False)
    pf = Lm.copy()
    pf["name"] = [FN_NAMES[i] for i in pf.index]
    pf["class"] = [FN_CLASS[i] for i in pf.index]
    save(pf, "tri_per_function")
    for c in CFGS:
        save((Lm[c] - Lm["baseline"]).sort_values().to_frame("diff"), f"tri_{c}_vs_base_per_function")
    save((Lm["improvement"] - Lm["uniform"]).sort_values().to_frame("diff"), "tri_improvement_vs_uniform_per_function")
    save((Lm["uniform"] - Lm["scaf_only"]).sort_values().to_frame("diff"), "tri_uniform_vs_scaf_per_function")


# ------------------------------------------------------------------------------------------- dynamics
DIR_RE = re.compile(r"^(?P<tag>jts-.+)_f(?P<fid>\d+)_dim(?P<dim>\d+)_p(?P<pop>\d+)_c(?P<cap>\d+)_i(?P<inst>\d+)_s(?P<seed>\d+)$")
NG = 100


def _dyn(path):
    m = DIR_RE.match(os.path.basename(path))
    tp = os.path.join(path, "jts_trace.json")
    if not m or not os.path.exists(tp):
        return [], []
    T = json.load(open(tp))
    pop = int(m["pop"])
    out, ser = [], []
    for rk, r in T["runs"].items():
        tr = r["trace"]
        if not tr:
            continue
        al = np.array([t.get("alloc") or [np.nan] * 3 for t in tr], dtype=float)
        ns = np.array([t.get("n_sampled_gen") or [np.nan] * 3 for t in tr], dtype=float)
        ni = np.array([t.get("n_improved_gen") or [np.nan] * 3 for t in tr], dtype=float)
        cs = np.array([t.get("cum_sampled") or [np.nan] * 3 for t in tr], dtype=float)
        ci = np.array([t.get("cum_improved") or [np.nan] * 3 for t in tr], dtype=float)
        with np.errstate(all="ignore"):
            rate_cum = ci / np.where(cs > 0, cs, np.nan)
            rate_gen = ni / np.where(ns > 0, ns, np.nan)
        lt = r.get("learn_trace") or []
        cw = np.array([x.get("corr_weights") or [np.nan] * 3 for x in lt], dtype=float) if lt else np.full((1, 3), np.nan)
        k = len(tr)
        third = max(1, k // 3)
        row = dict(tag=m["tag"], function_id=int(m["fid"]), dimension=int(m["dim"]), pop=pop, run=int(rk), gens=k)
        tot = np.nansum(al, axis=0)
        for j, nm in enumerate(("uni", "tree", "scaf")):
            row[f"share_{nm}"] = tot[j] / max(1.0, tot.sum())
            row[f"share_{nm}_first"] = np.nansum(al[:third, j]) / max(1.0, np.nansum(al[:third]))
            row[f"share_{nm}_last"] = np.nansum(al[-third:, j]) / max(1.0, np.nansum(al[-third:]))
            row[f"rate_{nm}"] = np.nansum(ni[:, j]) / max(1.0, np.nansum(ns[:, j]))
            row[f"corr_{nm}"] = np.nanmean(cw[:, j])
        row["min_share"] = np.nanmin(al / max(1.0, pop)) if not np.isnan(al).all() else np.nan
        out.append(row)
        ser.append(dict(tag=m["tag"], dimension=int(m["dim"]), pop=pop, fid=int(m["fid"]), alloc=(al[:NG] / pop).tolist(), rate=rate_gen[:NG].tolist(), corr=cw[:NG].tolist()))
    return out, ser


def dynamics(d):
    e = d[d["origin"] == "E20"]
    folders = sorted({os.path.join(RAW, f"{t}_f{f}_dim{dm}_p{p}_c{c}_i{i}_s{b}")
                      for t, f, dm, p, c, i, b in zip(e["tag"], e["function_id"], e["dimension"], e["pop"], e["cap"], e["instance"], e["block"])})
    with Pool(14) as pool:
        res = pool.map(_dyn, folders, chunksize=40)
    df = pd.DataFrame([r for rr, _ in res for r in rr])
    ser = [s for _, ss in res for s in ss]
    cf = {t: parse_tag(t) for t in df["tag"].unique()}
    df["cfg"] = df["tag"].map(lambda t: cfg_of(cf[t]))
    df["pop_mult"] = df["pop"] // df["dimension"]
    df.to_csv(os.path.join(TAB, "dynamics_runs.csv"), index=False)
    cols = [c for c in df.columns if c.startswith(("share_", "rate_", "corr_"))] + ["min_share"]
    save(df.groupby("cfg")[cols].mean().reindex(CFGS), "dynamics_by_cfg")
    save(df.groupby(["cfg", "dimension"])[cols].mean().reset_index(), "dynamics_by_cfg_dim", index=False)
    save(df.groupby(["cfg", "pop_mult"])[cols].mean().reset_index(), "dynamics_by_cfg_pop", index=False)
    rows = []
    cf2 = {t: cfg_of(parse_tag(t)) for t in {s["tag"] for s in ser}}
    keyd = {}
    for s in ser:
        keyd.setdefault((cf2[s["tag"]], s["dimension"]), []).append(s)
    for (c, dim), L in sorted(keyd.items()):
        k = min(len(s["alloc"]) for s in L)
        A = np.nanmean([np.array(s["alloc"])[:k] for s in L], axis=0)
        Rt = np.nanmean([np.array(s["rate"])[:k] for s in L], axis=0)
        Cw = np.nanmean([np.array(s["corr"])[:k] if len(s["corr"]) >= k else np.full((k, 3), np.nan) for s in L], axis=0)
        for g in range(k):
            rows.append(dict(cfg=c, dimension=dim, gen=g, a_uni=A[g, 0], a_tree=A[g, 1], a_scaf=A[g, 2], r_uni=Rt[g, 0], r_tree=Rt[g, 1], r_scaf=Rt[g, 2],
                             c_uni=Cw[g, 0], c_tree=Cw[g, 1], c_scaf=Cw[g, 2]))
    save(pd.DataFrame(rows), "alloc_series", index=False)
    pf = df[df["cfg"].isin(["improvement", "correlation", "hyb_improvement"])].groupby(["cfg", "function_id"])[["share_uni", "share_tree", "share_scaf", "rate_uni", "rate_tree", "rate_scaf"]].mean().reset_index()
    save(pf, "alloc_per_function", index=False)
    return df


_TIME_RE = re.compile(r"seed=\s*(\d+)\s+best=\s*([-\d.eE+]+)\s+evals=\s*(\d+)\s+gens=\s*(\d+)\s+time=\s*([\d.]+)s")
_DAT_RE = re.compile(r"^results_(?P<tag>jts-.+)_f(?P<fid>\d+)_dim(?P<dim>\d+)_p(?P<pop>\d+)_c(?P<cap>\d+)_i(?P<inst>\d+)_s(?P<seed>\d+)\.dat$")


def _time(path):
    m = _DAT_RE.match(os.path.basename(path))
    if not m:
        return []
    return [dict(tag=m["tag"], dimension=int(m["dim"]), pop=int(m["pop"]), seconds=float(s.group(5)), evals=int(s.group(3)), gens=int(s.group(4)))
            for s in _TIME_RE.finditer(open(path).read())]


def runtimes():
    files = glob.glob(os.path.join(RAW, "dat", "results_jts-*.dat"))
    with Pool(14) as pool:
        res = pool.map(_time, files, chunksize=100)
    df = pd.DataFrame([r for rr in res for r in rr])
    cf = {t: parse_tag(t) for t in df["tag"].unique()}
    df["cfg"] = df["tag"].map(lambda t: cfg_of(cf[t]))
    df.to_csv(os.path.join(TAB, "runtimes_runs.csv"), index=False)
    save(df.groupby(["cfg", "dimension"])["seconds"].mean().unstack("dimension").reindex(CFGS), "runtime_by_cfg")
    save(df.groupby("dimension")[["seconds", "evals", "gens"]].mean(), "runtime_summary")
    return df


def mpc_dynamics(d):
    """Per run: how often the MPC of each model was added / already in the population / duplicated, its fitness against the improvement threshold and
    against the generation best (E23 traces)."""
    e = d[d["origin"] == "E20"]
    folders = sorted({os.path.join(RAW, f"{t}_f{f}_dim{dm}_p{p}_c{c}_i{i}_s{b}")
                      for t, f, dm, p, c, i, b in zip(e["tag"], e["function_id"], e["dimension"], e["pop"], e["cap"], e["instance"], e["block"])})
    with Pool(14) as pool:
        res = pool.map(_mpc, folders, chunksize=40)
    df = pd.DataFrame([r for rr in res for r in rr])
    cf = {t: parse_tag(t) for t in df["tag"].unique()}
    df["cfg"] = df["tag"].map(lambda t: cfg_of(cf[t]))
    df["pop_mult"] = df["pop"] // df["dimension"]
    df.to_csv(os.path.join(TAB, "mpc_runs.csv"), index=False)
    cols = [c for c in df.columns if c.startswith(("added_", "inpop_", "dup_", "above_", "best_"))] + ["any_added", "any_best", "rows_frac"]
    save(df.groupby("cfg")[cols].mean().reindex(CFGS), "mpc_by_cfg")
    save(df.groupby(["cfg", "dimension", "pop_mult"])[cols].mean().reset_index(), "mpc_by_cfg_regime", index=False)
    save(df.groupby(["function_id", "dimension"])[cols].mean().reset_index(), "mpc_by_function", index=False)
    return df


def _mpc(path):
    m = DIR_RE.match(os.path.basename(path))
    tp = os.path.join(path, "jts_trace.json")
    if not m or not os.path.exists(tp):
        return []
    T = json.load(open(tp))
    pop = int(m["pop"])
    out = []
    for rk, r in T["runs"].items():
        tr = r["trace"]
        if not tr or "mpc_added" not in tr[0]:
            continue
        ad = np.array([t["mpc_added"] for t in tr], dtype=float)
        ip = np.array([t["mpc_in_pop"] for t in tr], dtype=float)
        du = np.array([t["mpc_dup"] for t in tr], dtype=float)
        mf = np.array([[np.nan if x is None else x for x in t["mpc_fitness"]] for t in tr], dtype=float)
        ab = np.array([[np.nan if x is None else float(x) for x in t["mpc_above_threshold"]] for t in tr], dtype=float)
        bst = np.array([t["best"] for t in tr], dtype=float)
        thr = np.array([t["threshold"] for t in tr], dtype=float)
        with np.errstate(all="ignore"):
            ib = (mf >= bst[:, None] - 1e-9).astype(float)
            ib[np.isnan(mf)] = np.nan
        row = dict(tag=m["tag"], function_id=int(m["fid"]), dimension=int(m["dim"]), pop=pop, run=int(rk), gens=len(tr))
        for j, nm in enumerate(("uni", "tree", "scaf")):
            row[f"added_{nm}"] = ad[:, j].mean()
            row[f"inpop_{nm}"] = ip[:, j].mean()
            row[f"dup_{nm}"] = du[:, j].mean()
            row[f"above_{nm}"] = np.nanmean(ab[:, j]) if not np.isnan(ab[:, j]).all() else np.nan
            row[f"best_{nm}"] = np.nanmean(ib[:, j]) if not np.isnan(ib[:, j]).all() else np.nan
        row["any_added"] = float((ad.sum(axis=1) > 0).mean())
        row["any_best"] = float((np.nan_to_num(ib, nan=0.0).max(axis=1) > 0).mean())
        row["rows_frac"] = float(ad.sum(axis=1).mean() / pop)
        out.append(row)
    return out


def mpc_speed(d):
    """Evaluations to the first hit of the optimum, E23 against E22, on the cells (function, regime) that both versions solve in all five runs:
    ratio of the mean first-hit evaluations, share of faster cells, paired Wilcoxon."""
    from scipy import stats
    g = d.groupby(["function_id", "dimension", "pop_mult", "cfg"]).agg(h=("succ", "mean"), f=("first_hit_evals", "mean")).reset_index()
    rows, pooled = [], []
    for c in CFGS:
        a = g[g["cfg"] == c].set_index(["function_id", "dimension", "pop_mult"])
        b = g[g["cfg"] == "b2.0 " + c].set_index(["function_id", "dimension", "pop_mult"])
        ok = (a["h"] == 1.0) & (b["h"].reindex(a.index) == 1.0)
        A, B = a.loc[ok, "f"], b.loc[a.index[ok], "f"]
        for (dim, pm) in REGS:
            ix = [i for i in A.index if i[1] == dim and i[2] == pm]
            if len(ix) >= 5:
                x, y = A.loc[ix], B.loc[ix]
                rows.append(dict(cfg=c, dimension=dim, pop_mult=pm, n_cells=len(ix), median_ratio=float((x / y).median()), frac_faster=float((x < y).mean()),
                                 mean_e23=float(x.mean()), mean_e22=float(y.mean()), p=float(stats.wilcoxon(x, y).pvalue) if (x != y).any() else 1.0))
        pooled.append(dict(cfg=c, n_cells=len(A), median_ratio=float((A / B).median()), frac_faster=float((A < B).mean()), p=float(stats.wilcoxon(A, B).pvalue) if (A != B).any() else 1.0))
    save(pd.DataFrame(rows), "mpc_speed_regimes", index=False)
    save(add_holm(pooled), "mpc_speed", index=False)
    # 50n against 10n, pooled over configurations
    r = pd.DataFrame(rows)
    r = r[~r["cfg"].isin(["scaf_only", "tree_scaf"])]        # the configurations with a univariate model
    save(r.groupby("pop_mult").agg(median_ratio=("median_ratio", "median"), frac_faster=("frac_faster", "mean")).reset_index(), "mpc_speed_by_pop", index=False)


def mpc_runtimes():
    """Mean seconds per run in E23 against E22 for the same configuration and dimension."""
    rows = []
    for nm, root in (("E23", RAW), ("E22", E22RAW)):
        files = glob.glob(os.path.join(root, "dat", "results_jts-*.dat"))
        with Pool(14) as pool:
            res = pool.map(_time, files, chunksize=100)
        df = pd.DataFrame([r for rr in res for r in rr])
        cf = {t: parse_tag(t) for t in df["tag"].unique()}
        df["cfg"] = df["tag"].map(lambda t: cfg_of(cf[t]))
        df["exp"] = nm
        rows.append(df)
    df = pd.concat(rows)
    save(df.groupby(["exp", "cfg", "dimension"])["seconds"].mean().unstack(["exp", "dimension"]), "mpc_runtime_vs_e22")


def main():
    d = load_runs()
    CFGS[:] = [c for c in CFGS if c in set(d["cfg"])]
    print(f"{len(d)} runs, {d['cfg'].nunique()} configurations, origins {d['origin'].value_counts().to_dict()}")
    C, F = core(d)
    contrasts(C, F)
    if BOLTZ:
        vs_trunc(C, F)
    if BOLTZ2:
        vs_trunc(C, F, "b1.5", "beta")
    if BMPC:
        vs_trunc(C, F, "b2.0", "mpc")
        mpc_dynamics(d)
        mpc_speed(d)
        mpc_runtimes()
    X, best, worst = references(d, C, F)
    efficiency(d, X)
    classes(F, best)
    dynamics(d)
    rt = runtimes()
    print("best:", best, "worst:", worst, "| CPU hours", rt["seconds"].sum() / 3600)


if __name__ == "__main__":
    main()
