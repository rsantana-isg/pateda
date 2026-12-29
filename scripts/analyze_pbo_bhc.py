"""
analyze_pbo_bhc.py -- statistics of the E16 study: model-informed blocked hill climbing (BHC) on top of the S1 best sampler (rtr + hyb50w).
16 variants = method {A: BHC on the new solutions, then RTR; B: RTR first, then BHC on the solutions that entered}
x 8 budget-sharing rules {uni, fit, ifit, prob, iprob, rd, hd, ihd} (results/pbo_jts_bhc), compared with the baseline rtr+hyb50w
(learner PROBE, random initialisation, current probabilities: the S1 anchor "PROBE R-", same seeds / caps / sampler without BHC).
References: SG R- and DIR R- (best E15 configurations), P3, LT-GOMEA, earlier JT scaffold.

Prerequisite:
    PBO_LAUNCHER=launch_pbo_bhc_experiments.py \
      PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv \
      python3 scripts/analyze_pbo_jts.py results/pbo_jts_bhc results/pbo_bhc_report
Usage:  python3 scripts/analyze_pbo_bhc.py       # writes results/pbo_bhc_report/tables/*.csv
Inference as in the earlier reports: unit = function (success averaged over the six dimension x population regimes), paired Wilcoxon
over the 25 functions, Holm within each family, bootstrap intervals over functions, Friedman for rankings.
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
                               load_legacy, paired, parse_tag, success_at)

warnings.filterwarnings("ignore")
# Folders: the first-round study by default; for the second round (results/pbo_jts_bhc_v2) set
#   PBO_BHC_RAW=results/pbo_jts_bhc_v2  PBO_BHC_RUNS=<dir of its all_runs.csv>  PBO_BHC_REP=results/pbo_bhc_v2_report_t0  PBO_BHC_TIES=0
#   (and again with TIE 1 and another REP)
# The v2 grid has two tie-handling levels (TIE.0 strict, TIE.1 plateau moves) that share the labels A-fit, ...; they must be analysed
# separately, so PBO_BHC_TIES selects one level (the run stops if a root holds both and no level is given).  The baseline cell of a v2 root
# (BHC.none, same tag as the PROBE R- anchor) is used as the baseline when present.
_abs = lambda p: p if os.path.isabs(p) else os.path.join(_ROOT, p)
REP = _abs(os.environ.get("PBO_BHC_REP", os.path.join("results", "pbo_bhc_report")))
TAB = os.path.join(REP, "tables")
RAW = _abs(os.environ.get("PBO_BHC_RAW", os.path.join("results", "pbo_jts_bhc")))
TIES = os.environ.get("PBO_BHC_TIES")
RUNS = _abs(os.environ.get("PBO_BHC_RUNS", REP))          # folder holding all_runs.csv (analyze_pbo_jts.py output); default: REP
S1_RUNS = os.path.join(_ROOT, "results", "pbo_s1_report", "all_runs.csv")
E15_RUNS = os.path.join(_ROOT, "results", "pbo_s2_report", "all_runs.csv")
os.makedirs(TAB, exist_ok=True)

SHARES = ["uni", "fit", "ifit", "prob", "iprob", "rd", "hd", "ihd"]
METHODS = ["A", "B"]
BASE = "baseline"          # rtr+hyb50w (PROBE R-)
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
SHARE_GROUPS = {"fitness (fit, ifit)": ["fit", "ifit"], "probability (prob, iprob)": ["prob", "iprob"], "distance to MPC (hd, ihd)": ["hd", "ihd"],
                "informed (all but uni)": SHARES[1:]}


def save(df, name, index=True):
    df.to_csv(os.path.join(TAB, name + ".csv"), index=index)
    return df


def cfg_name(m, s):
    return f"{m}-{s}"


def load_runs() -> pd.DataFrame:
    d = pd.read_csv(os.path.join(RUNS, "all_runs.csv"), low_memory=False)
    cf = {t: parse_tag(t) for t in d["tag"].unique()}
    d["method"] = d["tag"].map(lambda t: cf[t].bhc)
    d["share"] = d["tag"].map(lambda t: cf[t].bshare)
    d["ties"] = d["tag"].map(lambda t: int(cf[t].ties))
    has_base = bool((d["method"] == "none").any())
    bhc_rows = d["method"] != "none"
    if TIES is None:
        if d.loc[bhc_rows, "ties"].nunique() > 1:
            raise SystemExit("this root holds BHC runs with several tie levels (TIE.0 and TIE.1) that share the same labels: "
                             "set PBO_BHC_TIES=0 or 1 and use one report folder (PBO_BHC_REP) per level")
    else:
        d = d[(~bhc_rows) | (d["ties"] == int(TIES))].copy()
    d["cfg"] = [BASE if m == "none" else cfg_name(m, s) for m, s in zip(d["method"], d["share"])]
    d["origin"] = "E16"
    fm = d.groupby(["function_id", "dimension"])["fmax"].first()
    extra = []
    for path, pick, name in (([] if has_base else [(S1_RUNS, lambda c: c.learner == "probe_mpc" and c.init == "rand" and c.acc == 0, BASE)]) +
                             [(E15_RUNS, lambda c: c.learner == "sparse_gtest" and c.init == "rand" and c.acc == 0, "SG R-"),
                              (E15_RUNS, lambda c: c.learner == "direct" and c.init == "rand" and c.acc == 0, "DIR R-")]):
        s = pd.read_csv(path, low_memory=False)
        keep = []
        for t in s["tag"].unique():
            c = parse_tag(t)
            if c.replacement == "rts" and c.sampler == "hyb" and c.full_at == "worst" and c.weighting == "prop" and c.bhc == "none" and pick(c):
                keep.append(t)
        assert len(keep) == 1, (name, keep)
        a = s[s["tag"] == keep[0]].copy()
        a["fmax"] = [fm[(f, n)] for f, n in zip(a["function_id"], a["dimension"])]
        a["reached_best"] = np.isclose(a["best_y"], a["fmax"])
        a["first_hit_evals"] = a["first_hit_evals"].where(a["reached_best"], np.nan)
        a["cfg"], a["origin"], a["method"], a["share"] = name, "ref", "-", "-"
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


def add_holm(rows):
    df = pd.DataFrame(rows)
    adj = holm({i: p for i, p in enumerate(df["p"].fillna(1.0))})
    df["p_holm"] = [adj[i] for i in range(len(df))]
    return df


BHC = [cfg_name(m, s) for m in METHODS for s in SHARES]


def core(d):
    C = cells(d)
    F = C.groupby(level="function_id").mean()
    p_all, ranks, _ = friedman_holm(F[BHC + [BASE]])
    rows = []
    for c in BHC + [BASE, "SG R-", "DIR R-"]:
        if c != BASE:
            m, p, n = paired(F[c], F[BASE])
            lo, hi = bootstrap_diff(F[c], F[BASE])
        else:
            m, p, lo, hi = 0.0, np.nan, 0.0, 0.0
        row = dict(cfg=c, method=c.split("-")[0] if c in BHC else "-", share=c.split("-")[1] if c in BHC else "-", succ=F[c].mean(),
                   mean_rank=ranks.get(c, np.nan), diff_base=m, lo=lo, hi=hi, p_base=p, norm_quality=d[d["cfg"] == c]["norm_y"].mean())
        for dim, pm in REGS:
            row[f"r{dim}_{pm}"] = C.xs((dim, pm), level=("dimension", "pop_mult"))[c].mean()
        rows.append(row)
    t = pd.DataFrame(rows)
    m_ = t["cfg"].isin(BHC)
    ph = holm({i: p for i, p in zip(t.index[m_], t.loc[m_, "p_base"].fillna(1.0))})
    t["p_holm_base"] = [ph.get(i, np.nan) for i in t.index]
    save(t.sort_values("succ", ascending=False), "bhc_configs", index=False)
    pd.DataFrame([dict(friedman_p=p_all, n_fn=len(F), n_cfg=len(BHC) + 1)]).to_csv(os.path.join(TAB, "bhc_friedman.csv"), index=False)
    p16, r16, _ = friedman_holm(F[BHC])
    pd.DataFrame([dict(friedman_p=p16, best_rank_cfg=r16.idxmin())]).to_csv(os.path.join(TAB, "bhc_friedman16.csv"), index=False)
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        p, rk, _ = friedman_holm(Cr[BHC])
        rr.append(dict(dimension=dim, pop_mult=pm, friedman_p=p, best_bhc=Cr[BHC].mean().idxmax(), best_bhc_mean=Cr[BHC].mean().max(),
                       worst_bhc=Cr[BHC].mean().idxmin(), worst_bhc_mean=Cr[BHC].mean().min(), baseline=Cr[BASE].mean(), sg=Cr["SG R-"].mean(),
                       n_bhc_above_base=int((Cr[BHC].mean() > Cr[BASE].mean()).sum())))
    save(pd.DataFrame(rr), "bhc_regime_tests", index=False)
    save(C.groupby(level=["function_id", "dimension", "pop_mult"]).mean(), "bhc_cells")
    save(F, "bhc_per_function_all")
    save(pd.DataFrame({m: {s: F[cfg_name(m, s)].mean() for s in SHARES} for m in METHODS}), "bhc_grid")
    return C, F


def factorial(C, F):
    """method (B-A), budget-sharing rule (vs uniform), direction pairs; marginal and within method."""
    A = lambda s: F[cfg_name("A", s)]
    B = lambda s: F[cfg_name("B", s)]
    Ma = pd.concat([A(s) for s in SHARES], axis=1).mean(axis=1)
    Mb = pd.concat([B(s) for s in SHARES], axis=1).mean(axis=1)
    rows = [contrast(Mb, Ma, scope="all rules", succ_b=Mb.mean(), succ_a=Ma.mean())]
    for s in SHARES:
        rows.append(contrast(B(s), A(s), scope=s, succ_b=B(s).mean(), succ_a=A(s).mean()))
    save(add_holm(rows), "bhc_method_effect", index=False)
    # rule vs uniform: marginal over methods, within each method
    rows = []
    for s in SHARES[1:]:
        for scope, f in (("both", lambda x: (A(x) + B(x)) / 2), ("A", A), ("B", B)):
            rows.append(contrast(f(s), f("uni"), share=s, scope=scope, succ=f(s).mean(), succ_uni=f("uni").mean()))
    t = pd.DataFrame(rows)
    out = []
    for scope, g in t.groupby("scope"):
        g = g.copy()
        g["p_holm"] = [holm({i: p for i, p in zip(g.index, g["p"].fillna(1.0))})[i] for i in g.index]
        out.append(g)
    save(pd.concat(out), "bhc_share_vs_uni", index=False)
    # informed groups vs uniform and direction pairs
    both = lambda x: (A(x) + B(x)) / 2
    rows = []
    for nm, ss in SHARE_GROUPS.items():
        g = pd.concat([both(s) for s in ss], axis=1).mean(axis=1)
        rows.append(contrast(g, both("uni"), group=nm, kind="vs uniform", succ=g.mean(), succ_ref=both("uni").mean()))
    for a, b in (("fit", "ifit"), ("prob", "iprob"), ("hd", "ihd")):
        rows.append(contrast(both(a), both(b), group=f"{a} vs {b}", kind="direction", succ=both(a).mean(), succ_ref=both(b).mean()))
    for a, b in (("fit", "prob"), ("fit", "hd"), ("prob", "hd"), ("rd", "uni")):
        rows.append(contrast(both(a), both(b), group=f"{a} vs {b}", kind="criterion", succ=both(a).mean(), succ_ref=both(b).mean()))
    save(add_holm(rows), "bhc_share_groups", index=False)
    # share ranking within each method
    for m in METHODS:
        p, rk, _ = friedman_holm(F[[cfg_name(m, s) for s in SHARES]])
        save(pd.DataFrame({"share": SHARES, "mean_rank": [rk[cfg_name(m, s)] for s in SHARES], "succ": [F[cfg_name(m, s)].mean() for s in SHARES]}).assign(friedman_p=p),
             f"bhc_share_rank_{m}", index=False)
    # marginals and regime
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        for m in METHODS:
            rr.append(dict(dimension=dim, pop_mult=pm, method=m, succ=Cr[[cfg_name(m, s) for s in SHARES]].mean().mean(), baseline=Cr[BASE].mean()))
    save(pd.DataFrame(rr), "bhc_method_regime", index=False)
    # additive model on the 16 means
    y, cols, X = [], ["intercept", "method=B"] + [f"share={s}" for s in SHARES[1:]], []
    for m in METHODS:
        for s in SHARES:
            y.append(F[cfg_name(m, s)].mean())
            X.append([1.0, float(m == "B")] + [float(s == x) for x in SHARES[1:]])
    y, X = np.array(y), np.array(X)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    save(pd.DataFrame({"term": cols, "coef": beta}), "bhc_additive_coefs", index=False)
    save(pd.DataFrame([dict(r2=1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2), max_abs_resid=np.abs(y - pred).max())]), "bhc_additive_fit", index=False)


def references(d, C, F):
    X = load_cross()
    XC = X.groupby(["function_id", "dimension", "pop_mult", "name"])["succ"].mean().unstack("name").reindex(C.index)
    R = pd.DataFrame({"P3": XC["P3|S0"], "LT-GOMEA": XC["LT_GOMEA|S0"], "prev JT best (active_probe_dyn, S1)": XC["jt_scaffold_active_probe_dyn|S1"]})
    Fm = F[BHC].mean()
    best, bestA, bestB = Fm.idxmax(), Fm[[c for c in BHC if c[0] == "A"]].idxmax(), Fm[[c for c in BHC if c[0] == "B"]].idxmax()
    worst = Fm.idxmin()
    R["baseline"] = C[BASE]
    R["SG R-"] = C["SG R-"]
    ALL = pd.concat([C[[BASE, "SG R-", best, bestA, bestB, worst]].loc[:, lambda x: ~x.columns.duplicated()], R[["P3", "LT-GOMEA", "prev JT best (active_probe_dyn, S1)"]]], axis=1)
    save(ALL.groupby(level=["dimension", "pop_mult"]).mean().T, "ref_regime")
    FA = ALL.groupby(level="function_id").mean()
    save(FA, "ref_per_function")
    rows = []
    for c in list(dict.fromkeys([best, bestA, bestB, "A-uni", "B-uni", worst, BASE])):
        for r in ["P3", "LT-GOMEA", "prev JT best (active_probe_dyn, S1)", "SG R-", "baseline"]:
            if c == r or (c == BASE and r == "baseline"):
                continue
            a, b = F[c], (FA[r] if r in FA else F[r])
            rows.append(contrast(a, b, config=c, reference=r, succ=a.mean(), succ_ref=b.mean(), p_cells=paired(C[c], (R[r] if r in R else C[r]))[1]))
    save(add_holm(rows), "ref_contrasts", index=False)
    save(pd.DataFrame({"best": [best], "bestA": [bestA], "bestB": [bestB], "worst": [worst]}), "ref_names", index=False)
    rows = []
    for c in dict.fromkeys([BASE, "SG R-", best, bestA, bestB, worst, "A-uni", "B-uni"]):
        for dim, h in d[d["cfg"] == c].groupby("dimension"):
            rows.append(dict(cfg=c, dimension=dim, s10k=success_at(h, 10_200).mean()))
    save(pd.DataFrame(rows).pivot(index="cfg", columns="dimension", values="s10k"), "new_at_10k")
    return X, best, bestA, bestB, worst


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
    Lm = pd.DataFrame({"baseline": F[BASE], "SG R-": F["SG R-"], "best": F[best], "A (mean of 8)": F[[cfg_name("A", s) for s in SHARES]].mean(axis=1),
                       "B (mean of 8)": F[[cfg_name("B", s) for s in SHARES]].mean(axis=1)})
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
    save((Lm["B (mean of 8)"] - Lm["baseline"]).sort_values().to_frame("diff"), "bhc_B_vs_base_per_function")
    save((Lm["A (mean of 8)"] - Lm["baseline"]).sort_values().to_frame("diff"), "bhc_A_vs_base_per_function")


# --------------------------------------------------------------------------------------------- BHC dynamics / run time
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
                        gain_total=np.nansum(gain), gain_first=np.nansum(gain[:h]), gain_last=np.nansum(gain[h:]),
                        frac_climbed=np.nanmean(impr / np.maximum(bn, 1)), n_climbed=np.nanmean(bn), n_new=np.nanmean(nnew),
                        insert_frac=np.nansum(nins) / max(1.0, np.nansum(nnew)), fallback_frac=np.nanmean(g("bhc_fallback")), max_b=np.nanmean(g("bhc_max_b")),
                        budget=np.nanmean(g("bhc_budget")), best_gen0=float(best[0]), best_final=float(best.max())))
    return out


def dynamics(d):
    e = d[d["origin"] == "E16"]
    folders = sorted({os.path.join(RAW, f"{t}_f{f}_dim{dm}_p{p}_c{c}_i{i}_s{b}")
                      for t, f, dm, p, c, i, b in zip(e["tag"], e["function_id"], e["dimension"], e["pop"], e["cap"], e["instance"], e["block"])})
    with Pool(14) as pool:
        res = pool.map(_dyn, folders, chunksize=40)
    df = pd.DataFrame([r for rr in res for r in rr])
    cf = {t: parse_tag(t) for t in df["tag"].unique()}
    df["cfg"] = df["tag"].map(lambda t: cfg_name(cf[t].bhc, cf[t].bshare))
    df["method"] = df["cfg"].str[0]
    df["share"] = df["cfg"].str[2:]
    df["pop_mult"] = df["pop"] // df["dimension"]
    df.to_csv(os.path.join(TAB, "dynamics_runs.csv"), index=False)
    cols = ["gens", "frac_gens_to_best", "accept_rate", "accept_rate_first", "accept_rate_last", "frac_climbed", "n_climbed", "n_new", "insert_frac", "fallback_frac", "max_b", "budget"]
    save(df.groupby("cfg")[cols].mean().reindex(BHC), "dynamics_by_cfg")
    save(df.groupby(["method"])[cols].mean(), "dynamics_by_method")
    save(df.groupby(["share"])[cols].mean().reindex(SHARES), "dynamics_by_share")
    save(df.groupby(["method", "dimension"])[cols].mean().reset_index(), "dynamics_by_method_dim", index=False)
    save(df.groupby(["method", "pop_mult"])[cols].mean().reset_index(), "dynamics_by_method_pop", index=False)
    g = df.groupby(["method", "dimension"])[["gain_first", "gain_last", "used"]].mean().reset_index()
    save(g, "gain_halves", index=False)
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
    df["cfg"] = df["tag"].map(lambda t: cfg_name(cf[t].bhc, cf[t].bshare))
    df.to_csv(os.path.join(TAB, "runtimes_runs.csv"), index=False)
    save(df.groupby(["cfg", "dimension"])["seconds"].mean().unstack("dimension").reindex(BHC), "runtime_by_cfg")
    save(df.groupby("dimension")[["seconds", "evals", "gens"]].mean(), "runtime_summary")
    return df


def main():
    d = load_runs()
    print(f"{len(d)} runs, {d['cfg'].nunique()} configurations, origins {d['origin'].value_counts().to_dict()}")
    C, F = core(d)
    factorial(C, F)
    X, best, bestA, bestB, worst = references(d, C, F)
    efficiency(d, X)
    classes(F, best)
    dynamics(d)
    rt = runtimes()
    print("best:", best, "bestA:", bestA, "bestB:", bestB, "worst:", worst, "| CPU hours", rt["seconds"].sum() / 3600)


if __name__ == "__main__":
    main()
