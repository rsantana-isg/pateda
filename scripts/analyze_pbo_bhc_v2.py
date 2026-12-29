"""
analyze_pbo_bhc_v2.py -- statistics of the second round of E16 (model-informed blocked hill climbing on the S1 best sampler rtr + hyb50w, current code):
16 variants = method {A: BHC on the new solutions, then RTR; B: RTR first, then BHC on the solutions that entered} x 8 budget-sharing rules
{uni, fit, ifit, prob, iprob, rd, hd, ihd} x tie handling {S: strict improvement (TIE.0), P: plateau moves accepted (TIE.1)} = 32 configurations
+ the baseline rtr+hyb50w (same root, tag without BHC) (results/pbo_jts_bhc_v2).  References: SG R+, SG R-, DIR R- (E15 v2), P3, LT-GOMEA, the earlier JT
scaffold.  Also compares the strict variants with the first-round E16 (results/pbo_jts_bhc) re-scored on the same best-known fitness.

Prerequisite:
    PBO_LAUNCHER=launch_pbo_bhc_v2_experiments.py \\
      PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv,results/pbo_s2_v2_report/all_runs.csv \\
      python3 scripts/analyze_pbo_jts.py results/pbo_jts_bhc_v2 results/pbo_bhc_v2_report
Usage:  python3 scripts/analyze_pbo_bhc_v2.py        # writes results/pbo_bhc_v2_report/tables/*.csv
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
from scipy import stats

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
from pbo_screened_data import (BUDGETS, FN_CLASS, FN_NAMES, bootstrap_diff, ert, friedman_holm, holm, load_cross,  # noqa: E402
                               paired, parse_tag, success_at)

warnings.filterwarnings("ignore")
REP = os.path.join(_ROOT, "results", "pbo_bhc_v2_report")
TAB = os.path.join(REP, "tables")
RAW = os.path.join(_ROOT, "results", "pbo_jts_bhc_v2")
E15V2 = os.path.join(_ROOT, "results", "pbo_s2_v2_report", "all_runs.csv")
V1_BHC = os.path.join(_ROOT, "results", "pbo_bhc_report", "all_runs.csv")
V1_RAW = os.path.join(_ROOT, "results", "pbo_jts_bhc")
S1_RUNS = os.path.join(_ROOT, "results", "pbo_s1_report", "all_runs.csv")
os.makedirs(TAB, exist_ok=True)

SHARES = ["uni", "fit", "ifit", "prob", "iprob", "rd", "hd", "ihd"]
METHODS = ["A", "B"]
TIES = ["S", "P"]
BASE = "baseline"
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
SHARE_GROUPS = {"fitness (fit, ifit)": ["fit", "ifit"], "probability (prob, iprob)": ["prob", "iprob"], "distance to MPC (hd, ihd)": ["hd", "ihd"],
                "informed (all but uni)": SHARES[1:]}


def save(df, name, index=True):
    df.to_csv(os.path.join(TAB, name + ".csv"), index=index)
    return df


def cfg_name(m, s, t):
    return f"{m}-{s}-{t}"


BHC = [cfg_name(m, s, t) for t in TIES for m in METHODS for s in SHARES]
REFS = ["SG R+", "SG R-", "DIR R-"]


def _label(tag_cfg):
    return {0: "S", 1: "P"}[int(tag_cfg.ties)]


def load_runs() -> pd.DataFrame:
    d = pd.read_csv(os.path.join(REP, "all_runs.csv"), low_memory=False)
    cf = {t: parse_tag(t) for t in d["tag"].unique()}
    d["method"] = d["tag"].map(lambda t: cf[t].bhc)
    d["share"] = d["tag"].map(lambda t: cf[t].bshare)
    d["tie"] = d["tag"].map(lambda t: _label(cf[t]))
    d["cfg"] = [BASE if m == "none" else cfg_name(m, s, t) for m, s, t in zip(d["method"], d["share"], d["tie"])]
    d["origin"] = "E16v2"
    fm = d.groupby(["function_id", "dimension"])["fmax"].first()
    e = pd.read_csv(E15V2, low_memory=False)
    extra = []
    for name, pick in (("SG R+", lambda c: c.learner == "sparse_gtest" and c.init == "rand" and c.acc > 0),
                       ("SG R-", lambda c: c.learner == "sparse_gtest" and c.init == "rand" and c.acc == 0),
                       ("DIR R-", lambda c: c.learner == "direct" and c.init == "rand" and c.acc == 0)):
        keep = [t for t in e["tag"].unique() if pick(parse_tag(t))]
        assert len(keep) == 1, (name, keep)
        a = e[e["tag"] == keep[0]].copy()
        a["fmax"] = [fm[(f, n)] for f, n in zip(a["function_id"], a["dimension"])]
        a["reached_best"] = np.isclose(a["best_y"], a["fmax"])
        a["first_hit_evals"] = a["first_hit_evals"].where(a["reached_best"], np.nan)
        a["cfg"], a["origin"], a["method"], a["share"], a["tie"] = name, "ref", "-", "-", "-"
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


def Fm(F, m=None, t=None, s=None):
    """per-function success averaged over the BHC configurations with the given method / tie / rule (None = all)."""
    cols = [cfg_name(a, b, c) for c in TIES for a in METHODS for b in SHARES
            if (m is None or a == m) and (t is None or c == t) and (s is None or b == s)]
    return F[cols].mean(axis=1)


def core(d):
    C = cells(d)
    F = C.groupby(level="function_id").mean()
    p_all, ranks, _ = friedman_holm(F[BHC + [BASE]])
    rows = []
    for c in BHC + [BASE] + REFS:
        if c != BASE:
            m, p, n = paired(F[c], F[BASE])
            lo, hi = bootstrap_diff(F[c], F[BASE])
        else:
            m, p, lo, hi = 0.0, np.nan, 0.0, 0.0
        isb = c in BHC
        row = dict(cfg=c, method=c.split("-")[0] if isb else "-", share=c.split("-")[1] if isb else "-", tie=c.split("-")[2] if isb else "-",
                   succ=F[c].mean(), mean_rank=ranks.get(c, np.nan), diff_base=m, lo=lo, hi=hi, p_base=p, norm_quality=d[d["cfg"] == c]["norm_y"].mean())
        for dim, pm in REGS:
            row[f"r{dim}_{pm}"] = C.xs((dim, pm), level=("dimension", "pop_mult"))[c].mean()
        rows.append(row)
    t = pd.DataFrame(rows)
    m_ = t["cfg"].isin(BHC)
    ph = holm({i: p for i, p in zip(t.index[m_], t.loc[m_, "p_base"].fillna(1.0))})
    t["p_holm_base"] = [ph.get(i, np.nan) for i in t.index]
    save(t.sort_values("succ", ascending=False), "bhc_configs", index=False)
    pd.DataFrame([dict(friedman_p=p_all, n_fn=len(F), n_cfg=len(BHC) + 1)]).to_csv(os.path.join(TAB, "bhc_friedman.csv"), index=False)
    p32, r32, _ = friedman_holm(F[BHC])
    pd.DataFrame([dict(friedman_p=p32, best_rank_cfg=r32.idxmin())]).to_csv(os.path.join(TAB, "bhc_friedman32.csv"), index=False)
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        p, rk, _ = friedman_holm(Cr[BHC])
        rr.append(dict(dimension=dim, pop_mult=pm, friedman_p=p, best_bhc=Cr[BHC].mean().idxmax(), best_bhc_mean=Cr[BHC].mean().max(),
                       worst_bhc=Cr[BHC].mean().idxmin(), worst_bhc_mean=Cr[BHC].mean().min(), baseline=Cr[BASE].mean(), sg=Cr["SG R+"].mean(),
                       n_bhc_above_base=int((Cr[BHC].mean() > Cr[BASE].mean()).sum())))
    save(pd.DataFrame(rr), "bhc_regime_tests", index=False)
    save(C.groupby(level=["function_id", "dimension", "pop_mult"]).mean(), "bhc_cells")
    save(F, "bhc_per_function_all")
    g = pd.DataFrame({f"{m}-{t_}": {s: F[cfg_name(m, s, t_)].mean() for s in SHARES} for t_ in TIES for m in METHODS}).T
    save(g, "bhc_grid")
    return C, F


def factorial(C, F):
    # tie effect (plateau - strict)
    rows = [contrast(Fm(F, t="P"), Fm(F, t="S"), scope="all", succ_p=Fm(F, t="P").mean(), succ_s=Fm(F, t="S").mean())]
    for m in METHODS:
        rows.append(contrast(Fm(F, m=m, t="P"), Fm(F, m=m, t="S"), scope=f"method {m}", succ_p=Fm(F, m=m, t="P").mean(), succ_s=Fm(F, m=m, t="S").mean()))
    for s in SHARES:
        rows.append(contrast(Fm(F, s=s, t="P"), Fm(F, s=s, t="S"), scope=f"rule {s}", succ_p=Fm(F, s=s, t="P").mean(), succ_s=Fm(F, s=s, t="S").mean()))
    for m in METHODS:
        for s in SHARES:
            a, b = F[cfg_name(m, s, "P")], F[cfg_name(m, s, "S")]
            rows.append(contrast(a, b, scope=f"{m}-{s}", succ_p=a.mean(), succ_s=b.mean()))
    save(add_holm(rows), "bhc_tie_effect", index=False)
    # method effect (B - A) within each tie level
    rows = []
    for t in TIES:
        rows.append(contrast(Fm(F, m="B", t=t), Fm(F, m="A", t=t), tie=t, scope="all rules", succ_b=Fm(F, m="B", t=t).mean(), succ_a=Fm(F, m="A", t=t).mean()))
        for s in SHARES:
            a, b = Fm(F, m="B", t=t, s=s), Fm(F, m="A", t=t, s=s)
            rows.append(contrast(a, b, tie=t, scope=s, succ_b=a.mean(), succ_a=b.mean()))
    save(add_holm(rows, by="tie"), "bhc_method_effect", index=False)
    # interaction method x tie
    ddiff = (Fm(F, m="B", t="P") - Fm(F, m="A", t="P")) - (Fm(F, m="B", t="S") - Fm(F, m="A", t="S"))
    try:
        pint = stats.wilcoxon(ddiff).pvalue if not np.allclose(ddiff, 0) else 1.0
    except ValueError:
        pint = 1.0
    r = np.random.default_rng(0)
    bm = ddiff.values[r.integers(0, len(ddiff), (4000, len(ddiff)))].mean(axis=1)
    save(pd.DataFrame([dict(interaction=ddiff.mean(), lo=float(np.percentile(bm, 2.5)), hi=float(np.percentile(bm, 97.5)), p=pint)]), "bhc_method_x_tie", index=False)
    # rule vs uniform within (tie, method) scopes
    rows = []
    for t, tl in ((None, "both"), ("S", "S"), ("P", "P")):
        for m, ml in ((None, "A+B"), ("A", "A"), ("B", "B")):
            for s in SHARES[1:]:
                a, b = Fm(F, m=m, t=t, s=s), Fm(F, m=m, t=t, s="uni")
                rows.append(contrast(a, b, share=s, scope=f"ties {tl}, method {ml}", succ=a.mean(), succ_uni=b.mean()))
    save(add_holm(rows, by="scope"), "bhc_share_vs_uni", index=False)
    # groups of rules and direction of the criterion (pooled and per tie)
    rows = []
    for t, tl in ((None, "both ties"), ("S", "strict"), ("P", "plateau")):
        for nm, ss in SHARE_GROUPS.items():
            g = pd.concat([Fm(F, t=t, s=s) for s in ss], axis=1).mean(axis=1)
            rows.append(contrast(g, Fm(F, t=t, s="uni"), scope=tl, group=nm, kind="vs uniform", succ=g.mean(), succ_ref=Fm(F, t=t, s="uni").mean()))
        for a, b in (("fit", "ifit"), ("prob", "iprob"), ("hd", "ihd")):
            rows.append(contrast(Fm(F, t=t, s=a), Fm(F, t=t, s=b), scope=tl, group=f"{a} vs {b}", kind="direction", succ=Fm(F, t=t, s=a).mean(), succ_ref=Fm(F, t=t, s=b).mean()))
        for a, b in (("fit", "prob"), ("fit", "hd"), ("prob", "hd"), ("rd", "uni")):
            rows.append(contrast(Fm(F, t=t, s=a), Fm(F, t=t, s=b), scope=tl, group=f"{a} vs {b}", kind="criterion", succ=Fm(F, t=t, s=a).mean(), succ_ref=Fm(F, t=t, s=b).mean()))
    save(add_holm(rows, by="scope"), "bhc_share_groups", index=False)
    # additive models
    y, X = [], []
    cols = ["intercept", "method=B", "tie=P"] + [f"share={s}" for s in SHARES[1:]]
    for t in TIES:
        for m in METHODS:
            for s in SHARES:
                y.append(F[cfg_name(m, s, t)].mean())
                X.append([1.0, float(m == "B"), float(t == "P")] + [float(s == x) for x in SHARES[1:]])
    y, X = np.array(y), np.array(X)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    X2 = np.column_stack([X, X[:, 1] * X[:, 2]])
    b2, *_ = np.linalg.lstsq(X2, y, rcond=None)
    r2b = 1 - np.sum((y - X2 @ b2) ** 2) / np.sum((y - y.mean()) ** 2)
    save(pd.DataFrame({"term": cols, "coef": beta}), "bhc_additive_coefs", index=False)
    save(pd.DataFrame([dict(r2=r2, r2_with_method_x_tie=r2b, max_abs_resid=np.abs(y - pred).max(), coef_method_x_tie=b2[-1])]), "bhc_additive_fit", index=False)
    # method / tie by regime
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        for t in TIES:
            for m in METHODS:
                rr.append(dict(dimension=dim, pop_mult=pm, method=m, tie=t, succ=Cr[[cfg_name(m, s, t) for s in SHARES]].mean().mean(), baseline=Cr[BASE].mean()))
    save(pd.DataFrame(rr), "bhc_method_regime", index=False)


def references(d, C, F):
    import pbo_screened_data as psd
    psd.fmax_map = lambda: d[d["instance"] == 1].drop_duplicates(["function_id", "dimension"]).set_index(["function_id", "dimension"])["fmax"]
    X = load_cross()
    XC = X.groupby(["function_id", "dimension", "pop_mult", "name"])["succ"].mean().unstack("name").reindex(C.index)
    R = pd.DataFrame({"P3": XC["P3|S0"], "LT-GOMEA": XC["LT_GOMEA|S0"], "prev JT best (active_probe_dyn, S1)": XC["jt_scaffold_active_probe_dyn|S1"]})
    save(R, "ref_cells")
    Fmean = F[BHC].mean()
    best = Fmean.idxmax()
    bests = {f"{m}-{t}": Fmean[[cfg_name(m, s, t) for s in SHARES]].idxmax() for m in METHODS for t in TIES}
    worst = Fmean.idxmin()
    keep = list(dict.fromkeys([BASE, "SG R+", "SG R-", best] + list(bests.values()) + [worst]))
    ALL = pd.concat([C[keep], R], axis=1)
    save(ALL.groupby(level=["dimension", "pop_mult"]).mean().T, "ref_regime")
    FA = ALL.groupby(level="function_id").mean()
    save(FA, "ref_per_function")
    rows = []
    for c in list(dict.fromkeys([best] + list(bests.values()) + [BASE, "SG R+", worst])):
        for r_ in ["P3", "LT-GOMEA", "prev JT best (active_probe_dyn, S1)", "SG R+", BASE]:
            if c == r_:
                continue
            a, b = F[c], FA[r_]
            rows.append(contrast(a, b, config=c, reference=r_, succ=a.mean(), succ_ref=b.mean(), p_cells=paired(C[c], ALL[r_])[1]))
    save(add_holm(rows), "ref_contrasts", index=False)
    nm = dict(best=best, worst=worst, **{f"best_{k}": v for k, v in bests.items()})
    save(pd.DataFrame([nm]), "ref_names", index=False)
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
    save(pd.DataFrame(rows), "bhc_efficiency", index=False)


def classes(F, best):
    cls = pd.Series(FN_CLASS)
    Lm = pd.DataFrame({"baseline": F[BASE], "SG R+": F["SG R+"], "best": F[best]})
    for m in METHODS:
        for t in TIES:
            Lm[f"{m}-{t}"] = Fm(F, m=m, t=t)
    rows = []
    for c, ids in cls.groupby(cls).groups.items():
        fids = list(ids)
        row = dict(fn_class=c, n_fn=len(fids), functions=",".join(map(str, fids)))
        for k in Lm.columns:
            row[k] = Lm.loc[fids, k].mean()
        rows.append(row)
    save(pd.DataFrame(rows), "bhc_class", index=False)
    pf = Lm.copy()
    pf["name"] = [FN_NAMES[i] for i in pf.index]
    pf["class"] = [FN_CLASS[i] for i in pf.index]
    save(pf, "bhc_per_function")
    for k in ("A-S", "B-S", "A-P", "B-P"):
        save((Lm[k] - Lm["baseline"]).sort_values().to_frame("diff"), f"bhc_{k}_vs_base_per_function")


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
        best = np.array([t["best"] for t in tr], dtype=float)
        g = lambda k: np.array([np.nan if t.get(k) is None else t[k] for t in tr], dtype=float)
        used, moves, impr, gain, nnew, nins, bn = g("bhc_used"), g("bhc_moves"), g("bhc_improved"), g("bhc_gain"), g("n_new"), g("n_inserted"), g("bhc_n")
        h = max(1, len(tr) // 2)
        out.append(dict(tag=m["tag"], function_id=int(m["fid"]), dimension=int(m["dim"]), pop=int(m["pop"]), run=int(rk), gens=len(tr),
                        frac_gens_to_best=float(np.argmax(best >= best.max()) / max(1, len(tr) - 1)),
                        used=np.nansum(used), accept_rate=np.nansum(moves) / max(1.0, np.nansum(used)),
                        accept_rate_first=np.nansum(moves[:h]) / max(1.0, np.nansum(used[:h])), accept_rate_last=np.nansum(moves[h:]) / max(1.0, np.nansum(used[h:])),
                        improved_rate=np.nansum(impr) / max(1.0, np.nansum(bn)),
                        gain_total=np.nansum(gain), gain_first=np.nansum(gain[:h]), gain_last=np.nansum(gain[h:]),
                        n_climbed=np.nanmean(bn), n_new=np.nanmean(nnew), insert_frac=np.nansum(nins) / max(1.0, np.nansum(nnew)),
                        fallback_frac=np.nanmean(g("bhc_fallback")), max_b=np.nanmean(g("bhc_max_b")), budget=np.nanmean(g("bhc_budget"))))
    return out


def dynamics(d):
    e = d[d["origin"] == "E16v2"]
    e = e[e["method"] != "none"]
    folders = sorted({os.path.join(RAW, f"{t}_f{f}_dim{dm}_p{p}_c{c}_i{i}_s{b}")
                      for t, f, dm, p, c, i, b in zip(e["tag"], e["function_id"], e["dimension"], e["pop"], e["cap"], e["instance"], e["block"])})
    with Pool(14) as pool:
        res = pool.map(_dyn, folders, chunksize=40)
    df = pd.DataFrame([r for rr in res for r in rr])
    cf = {t: parse_tag(t) for t in df["tag"].unique()}
    df["method"] = df["tag"].map(lambda t: cf[t].bhc)
    df["share"] = df["tag"].map(lambda t: cf[t].bshare)
    df["tie"] = df["tag"].map(lambda t: _label(cf[t]))
    df["cfg"] = [cfg_name(m, s, t) for m, s, t in zip(df["method"], df["share"], df["tie"])]
    df["pop_mult"] = df["pop"] // df["dimension"]
    df.to_csv(os.path.join(TAB, "dynamics_runs.csv"), index=False)
    cols = ["gens", "frac_gens_to_best", "accept_rate", "accept_rate_first", "accept_rate_last", "improved_rate", "n_climbed", "n_new", "insert_frac", "fallback_frac", "max_b", "budget"]
    save(df.groupby("cfg")[cols].mean().reindex(BHC), "dynamics_by_cfg")
    save(df.groupby(["method", "tie"])[cols].mean(), "dynamics_by_method_tie")
    save(df.groupby(["share"])[cols].mean().reindex(SHARES), "dynamics_by_share")
    save(df.groupby(["method", "tie", "dimension"])[cols].mean().reset_index(), "dynamics_by_method_tie_dim", index=False)
    save(df.groupby(["method", "tie", "pop_mult"])[cols].mean().reset_index(), "dynamics_by_method_tie_pop", index=False)
    save(df.groupby(["method", "tie", "dimension"])[["gain_first", "gain_last", "used"]].mean().reset_index(), "gain_halves", index=False)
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
    df["cfg"] = df["tag"].map(lambda t: BASE if cf[t].bhc == "none" else cfg_name(cf[t].bhc, cf[t].bshare, _label(cf[t])))
    df.to_csv(os.path.join(TAB, "runtimes_runs.csv"), index=False)
    save(df.groupby(["cfg", "dimension"])["seconds"].mean().unstack("dimension").reindex(BHC + [BASE]), "runtime_by_cfg")
    save(df.groupby("dimension")[["seconds", "evals", "gens"]].mean(), "runtime_summary")
    return df


# ------------------------------------------------------------------------------------------- first round
def drift(d, C, F):
    """strict variants (TIE.0) of this round against the first round (same grid, older code: random slots for the full rows, unscaled prior,
    P(Pa) from the old population, ...), re-scored with the best-known fitness of this round."""
    v = pd.read_csv(V1_BHC, low_memory=False)
    fm = d.groupby(["function_id", "dimension"])["fmax"].first()
    cf = {t: parse_tag(t) for t in v["tag"].unique()}
    v["fmax"] = [fm[(f, n)] for f, n in zip(v["function_id"], v["dimension"])]
    v["succ"] = np.isclose(v["best_y"], v["fmax"]).astype(float)
    v["cfg"] = [cfg_name(cf[t].bhc, cf[t].bshare, "S") for t in v["tag"]]
    s1 = pd.read_csv(S1_RUNS, low_memory=False)
    keep = [t for t in s1["tag"].unique() if (lambda c: c.learner == "probe_mpc" and c.replacement == "rts" and c.sampler == "hyb" and c.full_at == "worst"
                                              and c.weighting == "prop" and c.bhc == "none" and c.init == "rand" and c.acc == 0)(parse_tag(t))]
    b1 = s1[s1["tag"].isin(keep)].copy()
    b1["fmax"] = [fm[(f, n)] for f, n in zip(b1["function_id"], b1["dimension"])]
    b1["succ"] = np.isclose(b1["best_y"], b1["fmax"]).astype(float)
    b1["cfg"] = BASE
    v = pd.concat([v, b1], ignore_index=True)
    Cv = cells(v)
    Fv = Cv.groupby(level="function_id").mean()
    common = [c for c in F.columns if c in Fv.columns]
    rows = []
    for c in common:
        a_, b_ = F[c], Fv[c]
        row = contrast(a_, b_, cfg=c, succ_v2=a_.mean(), succ_v1=b_.mean())
        for dim, pm in REGS:
            row[f"d{dim}_{pm}"] = C.xs((dim, pm), level=("dimension", "pop_mult"))[c].mean() - Cv.xs((dim, pm), level=("dimension", "pop_mult"))[c].mean()
        rows.append(row)
    save(add_holm(rows), "v1_vs_v2_configs", index=False)
    rows = []
    bhc_common = [c for c in common if c in BHC]
    for name, cols in [("all strict variants", bhc_common)] + [(f"method {m}", [c for c in bhc_common if c.startswith(m)]) for m in METHODS]:
        x, y = F[cols].mean(axis=1), Fv[cols].mean(axis=1)
        rows.append(contrast(x, y, scope=name, succ_v2=x.mean(), succ_v1=y.mean()))
    save(add_holm(rows), "v1_vs_v2_groups", index=False)
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Crv = Cv.xs((dim, pm), level=("dimension", "pop_mult"))
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        for m in METHODS:
            cols = [c for c in bhc_common if c.startswith(m)]
            rr.append(dict(dimension=dim, pop_mult=pm, method=m, v1=Crv[cols].mean().mean(), v2=Cr[cols].mean().mean()))
        rr.append(dict(dimension=dim, pop_mult=pm, method="baseline", v1=Crv[BASE].mean(), v2=Cr[BASE].mean()))
    save(pd.DataFrame(rr), "v1_vs_v2_regime", index=False)
    # the baseline cell of this root against the PROBE R- cell of E15 v2: same code, tag and seeds
    e = pd.read_csv(E15V2, low_memory=False)
    tag = "jts-L.probe_mpc-A.0.01-S.hyb-K.1-M.single-R.rts-W.prop-RHO.0.5-AL.0-FA.worst"
    a = d[d["tag"] == tag].set_index(["function_id", "dimension", "pop", "block", "run_idx"])["best_y"]
    b = e[e["tag"] == tag].set_index(["function_id", "dimension", "pop", "block", "run_idx"])["best_y"]
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    save(pd.DataFrame([dict(n_runs=len(j), identical=float(np.isclose(j.a, j.b).mean()))]), "baseline_vs_e15v2", index=False)


def main():
    d = load_runs()
    print(f"{len(d)} runs, {d['cfg'].nunique()} configurations, origins {d['origin'].value_counts().to_dict()}")
    C, F = core(d)
    factorial(C, F)
    X, best, bests, worst = references(d, C, F)
    efficiency(d, X)
    classes(F, best)
    drift(d, C, F)
    dynamics(d)
    rt = runtimes()
    print("best:", best, bests, "worst:", worst, "| CPU hours", rt["seconds"].sum() / 3600)


if __name__ == "__main__":
    main()
