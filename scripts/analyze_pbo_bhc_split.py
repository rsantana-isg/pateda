"""
analyze_pbo_bhc_split.py -- statistics of E19: BHC (method B, plateau moves, budget sharing fit / ihd) on rtr + hyb50w with an ADAPTIVE split of every generation
among full sampling, partial sampling and BHC (OSPLIT.worst: yardstick = worst fitness of the previous population; splitq5: yardstick = its median, OQ.0.5)
against fixed splits (f20 = 20% sampled = the E16 best, f50, f67 ~ the static 1/3-1/3-1/3) and the baseline rtr+hyb50w (results/pbo_jts_bhc_split).
References: SG R+, SG R-, P3, LT-GOMEA, the earlier JT scaffold; reproduction check of f20 against E16 v2 (same tags and seeds).

Prerequisite:
    PBO_LAUNCHER=launch_pbo_bhc_split_experiments.py \\
      PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv,results/pbo_s2_v2_report/all_runs.csv,results/pbo_bhc_v2_report/all_runs.csv \\
      python3 scripts/analyze_pbo_jts.py results/pbo_jts_bhc_split results/pbo_bhc_split_report
Usage:  python3 scripts/analyze_pbo_bhc_split.py        # writes results/pbo_bhc_split_report/tables/*.csv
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
REP = os.path.join(_ROOT, "results", "pbo_bhc_split_report")
TAB = os.path.join(REP, "tables")
RAW = os.path.join(_ROOT, "results", "pbo_jts_bhc_split")
E15V2 = os.path.join(_ROOT, "results", "pbo_s2_v2_report", "all_runs.csv")
E16V2 = os.path.join(_ROOT, "results", "pbo_bhc_v2_report", "all_runs.csv")
os.makedirs(TAB, exist_ok=True)

VARIANTS = ["f20", "f50", "f67", "split", "splitq5"]
SHARES = ["fit", "ihd"]
BASE = "baseline"
BHC = [f"{v}-{s}" for s in SHARES for v in VARIANTS]
REFS = ["SG R+", "SG R-"]
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
ADAPT = ["split", "splitq5"]
FIXED = ["f20", "f50", "f67"]


def save(df, name, index=True):
    df.to_csv(os.path.join(TAB, name + ".csv"), index=index)
    return df


def variant_of(c):
    if c.bhc == "none":
        return BASE, "-"
    if c.op_split != "none":
        return ("splitq5" if c.op_q > 0 else "split"), c.bshare
    return {0.2: "f20", 0.5: "f50", 0.666667: "f67"}[round(c.bfrac, 6)], c.bshare


def cfg_of(c):
    v, s = variant_of(c)
    return BASE if v == BASE else f"{v}-{s}"


def load_runs() -> pd.DataFrame:
    d = pd.read_csv(os.path.join(REP, "all_runs.csv"), low_memory=False)
    cf = {t: parse_tag(t) for t in d["tag"].unique()}
    d["cfg"] = d["tag"].map(lambda t: cfg_of(cf[t]))
    d["variant"] = d["tag"].map(lambda t: variant_of(cf[t])[0])
    d["share"] = d["tag"].map(lambda t: variant_of(cf[t])[1])
    d["origin"] = "E19"
    fm = d.groupby(["function_id", "dimension"])["fmax"].first()
    e = pd.read_csv(E15V2, low_memory=False)
    extra = []
    for name, pick in (("SG R+", lambda c: c.learner == "sparse_gtest" and c.init == "rand" and c.acc > 0),
                       ("SG R-", lambda c: c.learner == "sparse_gtest" and c.init == "rand" and c.acc == 0)):
        keep = [t for t in e["tag"].unique() if pick(parse_tag(t))]
        assert len(keep) == 1, (name, keep)
        a = e[e["tag"] == keep[0]].copy()
        a["fmax"] = [fm[(f, n)] for f, n in zip(a["function_id"], a["dimension"])]
        a["reached_best"] = np.isclose(a["best_y"], a["fmax"])
        a["first_hit_evals"] = a["first_hit_evals"].where(a["reached_best"], np.nan)
        a["cfg"], a["origin"], a["variant"], a["share"] = name, "ref", "-", "-"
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


def Fv(F, v, s=None):
    """per-function success of a variant, averaged over the sharing rules (or for one rule)."""
    return F[[f"{v}-{x}" for x in (SHARES if s is None else [s])]].mean(axis=1)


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
        row = dict(cfg=c, variant=c.split("-")[0] if isb else "-", share=c.split("-")[1] if isb else "-", succ=F[c].mean(), mean_rank=ranks.get(c, np.nan),
                   diff_base=m, lo=lo, hi=hi, p_base=p, norm_quality=d[d["cfg"] == c]["norm_y"].mean())
        for dim, pm in REGS:
            row[f"r{dim}_{pm}"] = C.xs((dim, pm), level=("dimension", "pop_mult"))[c].mean()
        rows.append(row)
    t = pd.DataFrame(rows)
    m_ = t["cfg"].isin(BHC)
    ph = holm({i: p for i, p in zip(t.index[m_], t.loc[m_, "p_base"].fillna(1.0))})
    t["p_holm_base"] = [ph.get(i, np.nan) for i in t.index]
    save(t.sort_values("succ", ascending=False), "split_configs", index=False)
    pd.DataFrame([dict(friedman_p=p_all, n_fn=len(F), n_cfg=len(BHC) + 1)]).to_csv(os.path.join(TAB, "split_friedman.csv"), index=False)
    # variants pooled over the sharing rules
    rows = []
    for v in VARIANTS:
        a = Fv(F, v)
        r = contrast(a, F[BASE], variant=v, succ=a.mean())
        for dim, pm in REGS:
            r[f"r{dim}_{pm}"] = C.xs((dim, pm), level=("dimension", "pop_mult"))[[f"{v}-{s}" for s in SHARES]].mean().mean()
        rows.append(r)
    save(add_holm(rows), "variant_vs_base", index=False)
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        p, rk, _ = friedman_holm(Cr[BHC + [BASE]])
        rr.append(dict(dimension=dim, pop_mult=pm, friedman_p=p, best=Cr[BHC].mean().idxmax(), best_mean=Cr[BHC].mean().max(), worst=Cr[BHC].mean().idxmin(),
                       worst_mean=Cr[BHC].mean().min(), baseline=Cr[BASE].mean(), sg=Cr["SG R+"].mean(), n_above_base=int((Cr[BHC].mean() > Cr[BASE].mean()).sum())))
    save(pd.DataFrame(rr), "split_regime_tests", index=False)
    save(C.groupby(level=["function_id", "dimension", "pop_mult"]).mean(), "split_cells")
    save(F, "split_per_function_all")
    return C, F


def contrasts(C, F):
    pairs = [("split", "f20"), ("splitq5", "f20"), ("split", "f67"), ("splitq5", "f67"), ("split", "f50"), ("splitq5", "f50"), ("split", "splitq5"),
             ("f50", "f20"), ("f67", "f20"), ("f67", "f50")]
    rows = []
    for scope, s in (("both rules", None), ("fit", "fit"), ("ihd", "ihd")):
        for a, b in pairs:
            x, y = Fv(F, a, s), Fv(F, b, s)
            rows.append(contrast(x, y, scope=scope, va=a, vb=b, succ_a=x.mean(), succ_b=y.mean()))
    save(add_holm(rows, by="scope"), "split_contrasts", index=False)
    rows = []
    for v in VARIANTS:
        x, y = F[f"{v}-fit"], F[f"{v}-ihd"]
        rows.append(contrast(x, y, variant=v, succ_fit=x.mean(), succ_ihd=y.mean()))
    x, y = pd.concat([F[f"{v}-fit"] for v in VARIANTS], axis=1).mean(axis=1), pd.concat([F[f"{v}-ihd"] for v in VARIANTS], axis=1).mean(axis=1)
    rows.append(contrast(x, y, variant="all", succ_fit=x.mean(), succ_ihd=y.mean()))
    save(add_holm(rows), "split_share_effect", index=False)
    # per regime: adaptive minus f20 and minus f67 (pooled over rules)
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        row = dict(dimension=dim, pop_mult=pm)
        for v in VARIANTS + [BASE]:
            row[v] = Cr[[f"{v}-{s}" for s in SHARES]].mean().mean() if v != BASE else Cr[BASE].mean()
        rr.append(row)
    save(pd.DataFrame(rr), "split_regime_variants", index=False)
    # trend with the sampled fraction (f20, f50, f67) per dimension
    rr = []
    for dim, Cr in C.groupby(level="dimension"):
        row = dict(dimension=dim, baseline=Cr[BASE].mean())
        for v in VARIANTS:
            row[v] = Cr[[f"{v}-{s}" for s in SHARES]].mean().mean()
        rr.append(row)
    save(pd.DataFrame(rr), "split_dim_variants", index=False)


def references(d, C, F):
    import pbo_screened_data as psd
    psd.fmax_map = lambda: d[d["instance"] == 1].drop_duplicates(["function_id", "dimension"]).set_index(["function_id", "dimension"])["fmax"]
    X = load_cross()
    XC = X.groupby(["function_id", "dimension", "pop_mult", "name"])["succ"].mean().unstack("name").reindex(C.index)
    R = pd.DataFrame({"P3": XC["P3|S0"], "LT-GOMEA": XC["LT_GOMEA|S0"], "prev JT best (active_probe_dyn, S1)": XC["jt_scaffold_active_probe_dyn|S1"]})
    save(R, "ref_cells")
    Fmean = F[BHC].mean()
    best = Fmean.idxmax()
    bests = {v: Fmean[[f"{v}-{s}" for s in SHARES]].idxmax() for v in VARIANTS}
    worst = Fmean.idxmin()
    keep = list(dict.fromkeys([BASE, "SG R+", best] + list(bests.values()) + [worst]))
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
    save(pd.DataFrame([dict(best=best, worst=worst, **{f"best_{k}": v for k, v in bests.items()})]), "ref_names", index=False)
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
    save(pd.DataFrame(rows), "split_efficiency", index=False)


def classes(F, best):
    cls = pd.Series(FN_CLASS)
    Lm = pd.DataFrame({"baseline": F[BASE], "SG R+": F["SG R+"], "best": F[best]})
    for v in VARIANTS:
        Lm[v] = Fv(F, v)
    rows = []
    for c, ids in cls.groupby(cls).groups.items():
        fids = list(ids)
        row = dict(fn_class=c, n_fn=len(fids), functions=",".join(map(str, fids)))
        for k in Lm.columns:
            row[k] = Lm.loc[fids, k].mean()
        rows.append(row)
    save(pd.DataFrame(rows), "split_class", index=False)
    pf = Lm.copy()
    pf["name"] = [FN_NAMES[i] for i in pf.index]
    pf["class"] = [FN_CLASS[i] for i in pf.index]
    save(pf, "split_per_function")
    for v in VARIANTS:
        save((Lm[v] - Lm["baseline"]).sort_values().to_frame("diff"), f"split_{v}_vs_base_per_function")
    save((Lm["splitq5"] - Lm["f20"]).sort_values().to_frame("diff"), "split_splitq5_vs_f20_per_function")
    save((Lm["split"] - Lm["f20"]).sort_values().to_frame("diff"), "split_split_vs_f20_per_function")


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
        g = lambda k: np.array([np.nan if t.get(k) is None else t[k] for t in tr], dtype=float)
        used, moves, impr, gain, nnew, nins, bn, bud = g("bhc_used"), g("bhc_moves"), g("bhc_improved"), g("bhc_gain"), g("n_new"), g("n_inserted"), g("bhc_n"), g("bhc_budget")
        al = np.array([t["split_alloc"] if t.get("split_alloc") is not None else [np.nan] * 3 for t in tr], dtype=float)
        rt = np.array([t["split_rates"] if t.get("split_rates") is not None else [np.nan] * 3 for t in tr], dtype=float)
        fb = g("split_fallback")
        h = max(1, len(tr) // 2)
        third = max(1, len(tr) // 3)
        row = dict(tag=m["tag"], function_id=int(m["fid"]), dimension=int(m["dim"]), pop=pop, run=int(rk), gens=len(tr),
                   accept_rate=np.nansum(moves) / max(1.0, np.nansum(used)), improved_rate=np.nansum(impr) / max(1.0, np.nansum(bn)),
                   gain_total=np.nansum(gain), n_climbed=np.nanmean(bn), n_new=np.nanmean(nnew), insert_frac=np.nansum(nins) / max(1.0, np.nansum(nnew)),
                   insert_first=np.nansum(nins[:h]) / max(1.0, np.nansum(nnew[:h])), insert_last=np.nansum(nins[h:]) / max(1.0, np.nansum(nnew[h:])),
                   fallback_frac=np.nanmean(g("bhc_fallback")), bhc_frac=np.nanmean(bud) / pop, bhc_frac_first=np.nanmean(bud[:third]) / pop, bhc_frac_last=np.nanmean(bud[-third:]) / pop)
        if not np.isnan(al).all():
            row.update(full_frac=np.nanmean(al[:, 0]) / pop, part_frac=np.nanmean(al[:, 1]) / pop, split_fallback=np.nanmean(fb),
                       full_last=np.nanmean(al[-third:, 0]) / pop, part_last=np.nanmean(al[-third:, 1]) / pop,
                       rate_full=rt[-1, 0], rate_part=rt[-1, 1], rate_bhc=rt[-1, 2], min_bhc_frac=np.nanmin(al[:, 2]) / pop, max_bhc_frac=np.nanmax(al[:, 2]) / pop)
        else:
            row.update(full_frac=np.nan, part_frac=np.nan)
        out.append(row)
        if not np.isnan(al).all():
            k = min(NG, len(tr))
            ser.append(dict(tag=m["tag"], dimension=int(m["dim"]), pop=pop, fid=int(m["fid"]), alloc=(al[:k] / pop).tolist(), rates=rt[:k].tolist()))
    return out, ser


def dynamics(d):
    e = d[d["origin"] == "E19"]
    e = e[e["variant"] != BASE]
    folders = sorted({os.path.join(RAW, f"{t}_f{f}_dim{dm}_p{p}_c{c}_i{i}_s{b}")
                      for t, f, dm, p, c, i, b in zip(e["tag"], e["function_id"], e["dimension"], e["pop"], e["cap"], e["instance"], e["block"])})
    with Pool(14) as pool:
        res = pool.map(_dyn, folders, chunksize=40)
    df = pd.DataFrame([r for rr, _ in res for r in rr])
    ser = [s for _, ss in res for s in ss]
    cf = {t: parse_tag(t) for t in df["tag"].unique()}
    df["cfg"] = df["tag"].map(lambda t: cfg_of(cf[t]))
    df["variant"] = df["cfg"].str.split("-").str[0]
    df["pop_mult"] = df["pop"] // df["dimension"]
    df.to_csv(os.path.join(TAB, "dynamics_runs.csv"), index=False)
    cols = ["accept_rate", "improved_rate", "n_climbed", "n_new", "insert_frac", "insert_first", "insert_last", "fallback_frac", "bhc_frac", "bhc_frac_first",
            "bhc_frac_last", "full_frac", "part_frac", "full_last", "part_last", "split_fallback", "rate_full", "rate_part", "rate_bhc", "min_bhc_frac", "max_bhc_frac"]
    save(df.groupby("cfg")[cols].mean().reindex(BHC), "dynamics_by_cfg")
    save(df.groupby("variant")[cols].mean().reindex(VARIANTS), "dynamics_by_variant")
    save(df.groupby(["variant", "dimension"])[cols].mean().reset_index(), "dynamics_by_variant_dim", index=False)
    save(df.groupby(["variant", "pop_mult"])[cols].mean().reset_index(), "dynamics_by_variant_pop", index=False)
    # per-generation series (mean over runs) per adaptive variant, dimension
    rows = []
    cf2 = {t: variant_of(parse_tag(t))[0] for t in {s["tag"] for s in ser}}
    keyd = {}
    for s in ser:
        keyd.setdefault((cf2[s["tag"]], s["dimension"]), []).append(s)
    for (v, dim), L in sorted(keyd.items()):
        k = min(len(s["alloc"]) for s in L)
        A = np.mean([np.array(s["alloc"])[:k] for s in L], axis=0)
        Rt = np.nanmean([np.array(s["rates"])[:k] for s in L], axis=0)
        for g in range(k):
            rows.append(dict(variant=v, dimension=dim, gen=g, full=A[g, 0], part=A[g, 1], bhc=A[g, 2], rate_full=Rt[g, 0], rate_part=Rt[g, 1], rate_bhc=Rt[g, 2]))
    save(pd.DataFrame(rows), "alloc_series", index=False)
    # per-function mean BHC fraction of the adaptive variants vs the difference to f20
    pf = df[df["variant"].isin(ADAPT)].groupby(["variant", "function_id"])[["bhc_frac"]].mean().reset_index()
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
    save(df.groupby(["cfg", "dimension"])["seconds"].mean().unstack("dimension").reindex(BHC + [BASE]), "runtime_by_cfg")
    save(df.groupby("dimension")[["seconds", "evals", "gens"]].mean(), "runtime_summary")
    return df


def repro(d):
    """f20 cells against the same tags of E16 v2 (same code family, same seeds) and the baseline against the PROBE R- cell of E15 v2."""
    rows = []
    for name, path, tags in (("E16 v2 (B-fit-P, B-ihd-P)", E16V2, None), ("E15 v2 (baseline)", E15V2, None)):
        o = pd.read_csv(path, low_memory=False)
        a = d[d["origin"] == "E19"]
        common = sorted(set(a["tag"]) & set(o["tag"]))
        key = ["function_id", "dimension", "pop", "block", "run_idx"]
        for t in common:
            x = a[a["tag"] == t].set_index(key)["best_y"]
            y = o[o["tag"] == t].set_index(key)["best_y"]
            j = pd.concat([x.rename("a"), y.rename("b")], axis=1).dropna()
            bad = j[~np.isclose(j.a, j.b)]
            rows.append(dict(source=name, cfg=cfg_of(parse_tag(t)), n_runs=len(j), identical=float(np.isclose(j.a, j.b).mean()), mean_diff=float((j.a - j.b).mean()),
                             n_differ=len(bad), mean_diff_differing=float((bad.a - bad.b).mean()) if len(bad) else 0.0,
                             median_diff_differing=float((bad.a - bad.b).median()) if len(bad) else 0.0))
    save(pd.DataFrame(rows), "repro_check", index=False)


def main():
    d = load_runs()
    print(f"{len(d)} runs, {d['cfg'].nunique()} configurations, origins {d['origin'].value_counts().to_dict()}")
    C, F = core(d)
    contrasts(C, F)
    X, best, bests, worst = references(d, C, F)
    efficiency(d, X)
    classes(F, best)
    repro(d)
    dynamics(d)
    rt = runtimes()
    print("best:", best, bests, "worst:", worst, "| CPU hours", rt["seconds"].sum() / 3600)


if __name__ == "__main__":
    main()
