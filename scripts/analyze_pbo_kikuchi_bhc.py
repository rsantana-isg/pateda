"""
analyze_pbo_kikuchi_bhc.py -- statistics of E18: blocked hill climbing (BHC) on the MN-EDA (Kikuchi) variant of rtr+hyb50w (results/pbo_jts_kikuchi_bhc_v2).
36 configurations = 3 independence graphs (chi75, gtest, ktree8sc = k-tree k=8 with the scaled prior) x 2 methods (A: BHC on the new solutions then RTR; B: RTR first,
then BHC on the solutions that entered) x 6 budget-sharing rules (uni, fit, ifit, prob, iprob, rd), plateau moves (TIE.1), plus the three Kikuchi configurations without
BHC (same root).  References: the Bayesian-network baseline rtr+hyb50w (PROBE R-), SG R+, SG R-, the best BN BHC of E16 v2 (B-ihd-P), the best fixed split of E19 (f67-fit), P3,
LT-GOMEA and the earlier JT scaffold.

Prerequisite:
    PBO_LAUNCHER=launch_pbo_kikuchi_bhc_experiments.py \\
      PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv,results/pbo_s2_v2_report/all_runs.csv,results/pbo_bhc_v2_report/all_runs.csv,results/pbo_kikuchi_report/all_runs.csv,results/pbo_bhc_split_report/all_runs.csv \\
      python3 scripts/analyze_pbo_jts.py results/pbo_jts_kikuchi_bhc_v2 results/pbo_kikuchi_bhc_report
Usage:  python3 scripts/analyze_pbo_kikuchi_bhc.py       # writes results/pbo_kikuchi_bhc_report/tables/*.csv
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
REP = os.path.join(_ROOT, "results", "pbo_kikuchi_bhc_report")
TAB = os.path.join(REP, "tables")
RAW = os.path.join(_ROOT, "results", "pbo_jts_kikuchi_bhc_v2")
E15V2 = os.path.join(_ROOT, "results", "pbo_s2_v2_report", "all_runs.csv")
E16V2 = os.path.join(_ROOT, "results", "pbo_bhc_v2_report", "all_runs.csv")
E19 = os.path.join(_ROOT, "results", "pbo_bhc_split_report", "all_runs.csv")
E17 = os.path.join(_ROOT, "results", "pbo_kikuchi_report", "all_runs.csv")
os.makedirs(TAB, exist_ok=True)

GRAPHS = ["chi75", "gtest", "ktree8sc"]
METHODS = ["A", "B"]
SHARES = ["uni", "fit", "ifit", "prob", "iprob", "rd"]
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
JT = "JT baseline"
NB = {g: f"{g}-none" for g in GRAPHS}
BHC = [f"{g}-{m}-{s}" for g in GRAPHS for m in METHODS for s in SHARES]
KBASE = list(NB.values())
REFS = [JT, "SG R+", "SG R-", "BN B-ihd-P", "BN f67-fit"]


def save(df, name, index=True):
    df.to_csv(os.path.join(TAB, name + ".csv"), index=index)
    return df


def graph_of(c):
    if c.kik_graph == "ktree":
        assert c.kik_prior == "scaled"
        return "ktree8sc"
    return {"chi": "chi75", "gtest": "gtest"}[c.kik_graph]


def cfg_of(c):
    g = graph_of(c)
    return f"{g}-none" if c.bhc == "none" else f"{g}-{c.bhc}-{c.bshare}"


def _ref_from(path, pick, name, fm):
    e = pd.read_csv(path, low_memory=False)
    keep = [t for t in e["tag"].unique() if pick(parse_tag(t))]
    assert len(keep) == 1, (name, keep)
    a = e[e["tag"] == keep[0]].copy()
    a["fmax"] = [fm[(f, n)] for f, n in zip(a["function_id"], a["dimension"])]
    a["reached_best"] = np.isclose(a["best_y"], a["fmax"])
    a["first_hit_evals"] = a["first_hit_evals"].where(a["reached_best"], np.nan)
    a["cfg"], a["origin"] = name, "ref"
    return a


def load_runs() -> pd.DataFrame:
    d = pd.read_csv(os.path.join(REP, "all_runs.csv"), low_memory=False)
    d = d[d["learner"] == "kikuchi"].copy() if "learner" in d else d
    cf = {t: parse_tag(t) for t in d["tag"].unique()}
    d["cfg"] = d["tag"].map(lambda t: cfg_of(cf[t]))
    d["graph"] = d["tag"].map(lambda t: graph_of(cf[t]))
    d["method"] = d["tag"].map(lambda t: cf[t].bhc)
    d["share"] = d["tag"].map(lambda t: cf[t].bshare)
    d["origin"] = "E18"
    fm = d.groupby(["function_id", "dimension"])["fmax"].first()
    extra = [
        _ref_from(E15V2, lambda c: c.learner == "probe_mpc" and c.init == "rand" and c.acc == 0, JT, fm),
        _ref_from(E15V2, lambda c: c.learner == "sparse_gtest" and c.init == "rand" and c.acc > 0, "SG R+", fm),
        _ref_from(E15V2, lambda c: c.learner == "sparse_gtest" and c.init == "rand" and c.acc == 0, "SG R-", fm),
        _ref_from(E16V2, lambda c: c.learner == "probe_mpc" and c.bhc == "B" and c.bshare == "ihd" and c.ties == 1 and c.op_split == "none" and abs(c.bfrac - 0.2) < 1e-9,
                  "BN B-ihd-P", fm),
        _ref_from(E19, lambda c: c.learner == "probe_mpc" and c.bhc == "B" and c.bshare == "fit" and c.ties == 1 and c.op_split == "none" and abs(c.bfrac - 0.666667) < 1e-6,
                  "BN f67-fit", fm),
    ]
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


def Fm(F, g=None, m=None, s=None):
    """per-function success averaged over the BHC configurations with the given graph / method / rule (None = all)."""
    cols = [f"{a}-{b}-{c}" for a in GRAPHS for b in METHODS for c in SHARES if (g is None or a == g) and (m is None or b == m) and (s is None or c == s)]
    return F[cols].mean(axis=1)


def core(d):
    C = cells(d)
    F = C.groupby(level="function_id").mean()
    p_all, ranks, _ = friedman_holm(F[BHC + KBASE])
    rows = []
    for c in BHC + KBASE + REFS:
        own = NB[c.split("-")[0]] if c in BHC or c in KBASE else None
        row = dict(cfg=c, graph=c.split("-")[0] if (c in BHC or c in KBASE) else "-", method=c.split("-")[1] if c in BHC else "-",
                   share=c.split("-")[2] if c in BHC else "-", succ=F[c].mean(), mean_rank=ranks.get(c, np.nan), norm_quality=d[d["cfg"] == c]["norm_y"].mean())
        for tag, ref in (("jt", JT), ("own", own)):
            if ref is None or c == ref:
                row.update({f"diff_{tag}": np.nan, f"lo_{tag}": np.nan, f"hi_{tag}": np.nan, f"p_{tag}": np.nan})
                continue
            m, p, n = paired(F[c], F[ref])
            lo, hi = bootstrap_diff(F[c], F[ref])
            row.update({f"diff_{tag}": m, f"lo_{tag}": lo, f"hi_{tag}": hi, f"p_{tag}": p})
        for dim, pm in REGS:
            row[f"r{dim}_{pm}"] = C.xs((dim, pm), level=("dimension", "pop_mult"))[c].mean()
        rows.append(row)
    t = pd.DataFrame(rows)
    for tag in ("jt", "own"):
        m_ = t["cfg"].isin(BHC)
        ph = holm({i: p for i, p in zip(t.index[m_], t.loc[m_, f"p_{tag}"].fillna(1.0))})
        t[f"p_holm_{tag}"] = [ph.get(i, np.nan) for i in t.index]
    save(t.sort_values("succ", ascending=False), "kbhc_configs", index=False)
    pd.DataFrame([dict(friedman_p=p_all, n_fn=len(F), n_cfg=len(BHC) + 3)]).to_csv(os.path.join(TAB, "kbhc_friedman.csv"), index=False)
    p36, r36, _ = friedman_holm(F[BHC])
    pd.DataFrame([dict(friedman_p=p36, best_rank_cfg=r36.idxmin())]).to_csv(os.path.join(TAB, "kbhc_friedman36.csv"), index=False)
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        row = dict(dimension=dim, pop_mult=pm, best_bhc=Cr[BHC].mean().idxmax(), best_bhc_mean=Cr[BHC].mean().max(), worst_bhc=Cr[BHC].mean().idxmin(),
                   worst_bhc_mean=Cr[BHC].mean().min(), jt=Cr[JT].mean(), sg=Cr["SG R+"].mean(), n_above_jt=int((Cr[BHC].mean() > Cr[JT].mean()).sum()))
        for g in GRAPHS:
            row[f"nobhc_{g}"] = Cr[NB[g]].mean()
            row[f"bhc_{g}"] = Cr[[c for c in BHC if c.startswith(g)]].mean().mean()
            row[f"n_above_own_{g}"] = int((Cr[[c for c in BHC if c.startswith(g)]].mean() > Cr[NB[g]].mean()).sum())
        rr.append(row)
    save(pd.DataFrame(rr), "kbhc_regime_tests", index=False)
    save(C.groupby(level=["function_id", "dimension", "pop_mult"]).mean(), "kbhc_cells")
    save(F, "kbhc_per_function_all")
    g = pd.DataFrame({f"{g_}-{m}": {s: F[f"{g_}-{m}-{s}"].mean() for s in SHARES} for g_ in GRAPHS for m in METHODS}).T
    save(g, "kbhc_grid")
    return C, F


def factorial(C, F):
    # BHC against the own no-BHC configuration
    rows = []
    for g in GRAPHS:
        for scope, m in (("A+B", None), ("A", "A"), ("B", "B")):
            a = Fm(F, g=g, m=m)
            rows.append(contrast(a, F[NB[g]], graph=g, scope=scope, succ=a.mean(), succ_nobhc=F[NB[g]].mean()))
    a = Fm(F)
    nb = F[KBASE].mean(axis=1)
    rows.append(contrast(a, nb, graph="all", scope="A+B", succ=a.mean(), succ_nobhc=nb.mean()))
    for m in METHODS:
        a = Fm(F, m=m)
        rows.append(contrast(a, nb, graph="all", scope=m, succ=a.mean(), succ_nobhc=nb.mean()))
    save(add_holm(rows), "kbhc_vs_nobhc", index=False)
    # method effect (B - A)
    rows = []
    for g in [None] + GRAPHS:
        lab = "all" if g is None else g
        a, b = Fm(F, g=g, m="B"), Fm(F, g=g, m="A")
        rows.append(contrast(a, b, graph=lab, scope="all rules", succ_b=a.mean(), succ_a=b.mean()))
        for s in SHARES:
            a, b = Fm(F, g=g, m="B", s=s), Fm(F, g=g, m="A", s=s)
            rows.append(contrast(a, b, graph=lab, scope=s, succ_b=a.mean(), succ_a=b.mean()))
    save(add_holm(rows, by="graph"), "kbhc_method_effect", index=False)
    # rule against uniform
    rows = []
    for g in [None] + GRAPHS:
        for m, ml in ((None, "A+B"), ("A", "A"), ("B", "B")):
            for s in SHARES[1:]:
                a, b = Fm(F, g=g, m=m, s=s), Fm(F, g=g, m=m, s="uni")
                rows.append(contrast(a, b, graph="all" if g is None else g, share=s, scope=f"method {ml}", succ=a.mean(), succ_uni=b.mean()))
    save(add_holm(rows, by=["graph", "scope"]), "kbhc_share_vs_uni", index=False)
    rows = []
    for g in [None] + GRAPHS:
        for nm, ss in {"fitness (fit, ifit)": ["fit", "ifit"], "probability (prob, iprob)": ["prob", "iprob"], "informed (all but uni)": SHARES[1:]}.items():
            x = pd.concat([Fm(F, g=g, s=s) for s in ss], axis=1).mean(axis=1)
            y = Fm(F, g=g, s="uni")
            rows.append(contrast(x, y, graph="all" if g is None else g, group=nm, kind="vs uniform", succ=x.mean(), succ_ref=y.mean()))
        for a_, b_ in (("fit", "ifit"), ("prob", "iprob"), ("fit", "prob")):
            rows.append(contrast(Fm(F, g=g, s=a_), Fm(F, g=g, s=b_), graph="all" if g is None else g, group=f"{a_} vs {b_}", kind="direction",
                                 succ=Fm(F, g=g, s=a_).mean(), succ_ref=Fm(F, g=g, s=b_).mean()))
    save(add_holm(rows, by="graph"), "kbhc_share_groups", index=False)
    # graph effect among BHC variants and among baselines
    rows = []
    for a_, b_ in (("gtest", "chi75"), ("ktree8sc", "chi75"), ("ktree8sc", "gtest")):
        x, y = Fm(F, g=a_), Fm(F, g=b_)
        rows.append(contrast(x, y, a_=a_, b_=b_, kind="BHC variants", succ_a=x.mean(), succ_b=y.mean()))
        rows.append(contrast(F[NB[a_]], F[NB[b_]], a_=a_, b_=b_, kind="no BHC", succ_a=F[NB[a_]].mean(), succ_b=F[NB[b_]].mean()))
    save(add_holm(rows, by="kind"), "kbhc_graph_effect", index=False)
    # method x graph x regime
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        for g in GRAPHS:
            for m in METHODS:
                rr.append(dict(dimension=dim, pop_mult=pm, graph=g, method=m, succ=Cr[[f"{g}-{m}-{s}" for s in SHARES]].mean().mean(), nobhc=Cr[NB[g]].mean(), jt=Cr[JT].mean()))
    save(pd.DataFrame(rr), "kbhc_method_regime", index=False)


def references(d, C, F):
    import pbo_screened_data as psd
    psd.fmax_map = lambda: d[d["instance"] == 1].drop_duplicates(["function_id", "dimension"]).set_index(["function_id", "dimension"])["fmax"]
    X = load_cross()
    XC = X.groupby(["function_id", "dimension", "pop_mult", "name"])["succ"].mean().unstack("name").reindex(C.index)
    R = pd.DataFrame({"P3": XC["P3|S0"], "LT-GOMEA": XC["LT_GOMEA|S0"], "prev JT best (active_probe_dyn, S1)": XC["jt_scaffold_active_probe_dyn|S1"]})
    save(R, "ref_cells")
    Fmean = F[BHC].mean()
    best = Fmean.idxmax()
    bests = {g: Fmean[[c for c in BHC if c.startswith(g)]].idxmax() for g in GRAPHS}
    worst = Fmean.idxmin()
    keep = list(dict.fromkeys([JT, "SG R+", "BN B-ihd-P", "BN f67-fit"] + KBASE + [best] + list(bests.values()) + [worst]))
    ALL = pd.concat([C[keep], R], axis=1)
    save(ALL.groupby(level=["dimension", "pop_mult"]).mean().T, "ref_regime")
    FA = ALL.groupby(level="function_id").mean()
    save(FA, "ref_per_function")
    rows = []
    for c in list(dict.fromkeys([best] + list(bests.values()) + KBASE)):
        for r_ in ["P3", "LT-GOMEA", "prev JT best (active_probe_dyn, S1)", "SG R+", JT, "BN B-ihd-P", "BN f67-fit"]:
            a, b = F[c], FA[r_]
            rows.append(contrast(a, b, config=c, reference=r_, succ=a.mean(), succ_ref=b.mean(), p_cells=paired(C[c], ALL[r_])[1]))
    save(add_holm(rows), "ref_contrasts", index=False)
    save(pd.DataFrame([dict(best=best, worst=worst, **{f"best_{g}": v for g, v in bests.items()})]), "ref_names", index=False)
    rows = []
    for c in keep:
        for dim, h in d[d["cfg"] == c].groupby("dimension"):
            rows.append(dict(cfg=c, dimension=dim, s10k=success_at(h, 10_200).mean()))
    save(pd.DataFrame(rows).pivot(index="cfg", columns="dimension", values="s10k"), "new_at_10k")
    return X, best, bests, worst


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
    save(pd.DataFrame(rows), "kbhc_efficiency", index=False)


def classes(F, best):
    cls = pd.Series(FN_CLASS)
    Lm = pd.DataFrame({JT: F[JT], "SG R+": F["SG R+"], "best": F[best]})
    for g in GRAPHS:
        Lm[f"{g} no BHC"] = F[NB[g]]
        Lm[f"{g} BHC"] = Fm(F, g=g, m="B")
    rows = []
    for c, ids in cls.groupby(cls).groups.items():
        fids = list(ids)
        row = dict(fn_class=c, n_fn=len(fids), functions=",".join(map(str, fids)))
        for k in Lm.columns:
            row[k] = Lm.loc[fids, k].mean()
        rows.append(row)
    save(pd.DataFrame(rows), "kbhc_class", index=False)
    pf = Lm.copy()
    pf["name"] = [FN_NAMES[i] for i in pf.index]
    pf["class"] = [FN_CLASS[i] for i in pf.index]
    save(pf, "kbhc_per_function")
    for g in GRAPHS:
        save((Lm[f"{g} BHC"] - Lm[f"{g} no BHC"]).sort_values().to_frame("diff"), f"kbhc_{g}_vs_nobhc_per_function")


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
        tr = r["trace"]
        if not tr:
            continue
        g = lambda k: np.array([np.nan if t.get(k) is None else t[k] for t in tr], dtype=float)
        used, moves, impr, gain, nnew, nins, bn = g("bhc_used"), g("bhc_moves"), g("bhc_improved"), g("bhc_gain"), g("n_new"), g("n_inserted"), g("bhc_n")
        h = max(1, len(tr) // 2)
        out.append(dict(tag=m["tag"], function_id=int(m["fid"]), dimension=int(m["dim"]), pop=int(m["pop"]), run=int(rk), gens=len(tr),
                        accept_rate=np.nansum(moves) / max(1.0, np.nansum(used)), improved_rate=np.nansum(impr) / max(1.0, np.nansum(bn)),
                        gain_total=np.nansum(gain), gain_first=np.nansum(gain[:h]), gain_last=np.nansum(gain[h:]), n_climbed=np.nanmean(bn), n_new=np.nanmean(nnew),
                        insert_frac=np.nansum(nins) / max(1.0, np.nansum(nnew)), insert_first=np.nansum(nins[:h]) / max(1.0, np.nansum(nnew[:h])),
                        insert_last=np.nansum(nins[h:]) / max(1.0, np.nansum(nnew[h:])), fallback_frac=np.nanmean(g("bhc_fallback")), max_b=np.nanmean(g("bhc_max_b")),
                        budget=np.nanmean(g("bhc_budget"))))
    return out


def dynamics(d):
    e = d[(d["origin"] == "E18") & (d["method"] != "none")]
    folders = sorted({os.path.join(RAW, f"{t}_f{f}_dim{dm}_p{p}_c{c}_i{i}_s{b}")
                      for t, f, dm, p, c, i, b in zip(e["tag"], e["function_id"], e["dimension"], e["pop"], e["cap"], e["instance"], e["block"])})
    with Pool(14) as pool:
        res = pool.map(_dyn, folders, chunksize=40)
    df = pd.DataFrame([r for rr in res for r in rr])
    cf = {t: parse_tag(t) for t in df["tag"].unique()}
    df["cfg"] = df["tag"].map(lambda t: cfg_of(cf[t]))
    df["graph"] = df["tag"].map(lambda t: graph_of(cf[t]))
    df["method"] = df["tag"].map(lambda t: cf[t].bhc)
    df["share"] = df["tag"].map(lambda t: cf[t].bshare)
    df["pop_mult"] = df["pop"] // df["dimension"]
    df.to_csv(os.path.join(TAB, "dynamics_runs.csv"), index=False)
    cols = ["gens", "accept_rate", "improved_rate", "n_climbed", "n_new", "insert_frac", "insert_first", "insert_last", "fallback_frac", "max_b", "budget"]
    save(df.groupby("cfg")[cols].mean().reindex(BHC), "dynamics_by_cfg")
    save(df.groupby(["graph", "method"])[cols].mean(), "dynamics_by_graph_method")
    save(df.groupby(["graph", "method", "dimension"])[cols].mean().reset_index(), "dynamics_by_graph_method_dim", index=False)
    save(df.groupby(["share"])[cols].mean().reindex(SHARES), "dynamics_by_share")
    save(df.groupby(["graph", "method", "dimension"])[["gain_first", "gain_last", "used" if "used" in df else "n_climbed"]].mean().reset_index(), "gain_halves", index=False)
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
    save(df.groupby(["cfg", "dimension"])["seconds"].mean().unstack("dimension").reindex(BHC + KBASE), "runtime_by_cfg")
    save(df.groupby("dimension")[["seconds", "evals", "gens"]].mean(), "runtime_summary")
    return df


def repro(d):
    """the three no-BHC cells of this root against the same tags of E17 v2 (results/pbo_kikuchi_report), same seeds."""
    o = pd.read_csv(E17, low_memory=False)
    a = d[d["origin"] == "E18"]
    key = ["function_id", "dimension", "pop", "block", "run_idx"]
    rows = []
    for t in sorted(set(a["tag"]) & set(o["tag"])):
        x = a[a["tag"] == t].set_index(key)["best_y"]
        y = o[o["tag"] == t].set_index(key)["best_y"]
        j = pd.concat([x.rename("a"), y.rename("b")], axis=1).dropna()
        bad = j[~np.isclose(j.a, j.b)]
        rows.append(dict(cfg=cfg_of(parse_tag(t)), n_runs=len(j), identical=float(np.isclose(j.a, j.b).mean()), n_differ=len(bad),
                         mean_diff_differing=float((bad.a - bad.b).mean()) if len(bad) else 0.0))
    save(pd.DataFrame(rows), "repro_check", index=False)


def main():
    d = load_runs()
    print(f"{len(d)} runs, {d['cfg'].nunique()} configurations, origins {d['origin'].value_counts().to_dict()}")
    C, F = core(d)
    factorial(C, F)
    X, best, bests, worst = references(d, C, F)
    efficiency(d, X)
    classes(F, best)
    repro(d)
    dynamics(d)
    rt = runtimes()
    print("best:", best, bests, "worst:", worst, "| CPU hours", rt["seconds"].sum() / 3600)


if __name__ == "__main__":
    main()
