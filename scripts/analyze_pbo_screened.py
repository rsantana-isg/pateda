"""
analyze_pbo_screened.py -- statistics of the screened-scaffold PBO study (experiments E9 and E10 of
slurm/launch_pbo_jts_experiments.py), with P3 / LT-GOMEA / earlier JT scaffolds / legacy BN-EDAs as references.

Prerequisite:   python3 scripts/analyze_pbo_jts.py results/pbo_jts_all results/pbo_screened_report
Usage:          python3 scripts/analyze_pbo_screened.py
Output:         results/pbo_screened_report/tables/*.csv     (consumed by make_pbo_screened_report.py)

Design of the inference
-----------------------
* success = the run reaches fmax of its (function, dimension) pair (fmax: best value seen in any experiment).
* cell = (function, dimension, population multiplier); success averaged over the 5 runs of the cell.
* PRIMARY tests are at the FUNCTION level: success averaged over the six (dimension x population) regimes, then
  paired Wilcoxon over the 25 functions (E9) or 15 functions (E10).  Regimes are not independent replicates of a
  function, so cell-level p-values (also stored, column p_cells) are anti-conservative and are only indicative.
* multiple comparisons: Holm within each family of contrasts.
"""
from __future__ import annotations

import glob
import json
import os
import re
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

from pbo_screened_data import (ACCUM, ABL_EXP, BEST_SCREENED, MAIN_EXP, tname, ALL25, BUDGETS, D15, FIG, FN_CLASS, FN_NAMES, JTS_ALL, REP, SCREENER_ORDER, TAB,
                               bootstrap_diff, cells, ert, friedman_holm, holm, load_cross, load_legacy, load_new,
                               paired, parse_tag, regime_mean, short_label, success_at, wilson)

warnings.filterwarnings("ignore")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)


def save(df, name, index=True):
    df.to_csv(os.path.join(TAB, tname(name) + ".csv"), index=index)
    return df


# ---------------------------------------------------------------------------------------------- helpers
def fn_level(C: pd.DataFrame) -> pd.DataFrame:
    """cell matrix (function, dim, pop_mult) -> function matrix (mean over regimes)."""
    return C.groupby(level="function_id").mean()


def contrast(F: pd.DataFrame, a: str, b: str, C: pd.DataFrame | None = None) -> dict:
    """a - b at the function level (mean diff, bootstrap CI over functions, Wilcoxon p); optional cell-level p."""
    m, p, n = paired(F[a], F[b])
    lo, hi = bootstrap_diff(F[a], F[b])
    out = dict(a=a, b=b, diff=m, lo=lo, hi=hi, p=p, n_fn=n)
    if C is not None:
        out["p_cells"] = paired(C[a], C[b])[1]
    return out


def add_holm(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    adj = holm({i: p for i, p in enumerate(df["p"].fillna(1.0))})
    df["p_holm"] = [adj[i] for i in range(len(df))]
    return df


# ---------------------------------------------------------------------------------------------- E9
def e9(d9: pd.DataFrame, X: pd.DataFrame):
    C = cells(d9)
    F = fn_level(C)
    labels = list(C.columns)
    scr = [l for l in labels if not l.startswith(("DIR", "SG"))]

    # 1. regime table
    rows = []
    for (dim, pm), g in d9.groupby(["dimension", "pop_mult"]):
        for lab, h in g.groupby("label"):
            lo, hi = wilson(h["succ"].sum(), len(h))
            rows.append(dict(label=lab, dimension=dim, pop_mult=pm, succ=C.xs((dim, pm), level=("dimension", "pop_mult"))[lab].mean(),
                             lo=lo, hi=hi, runs=len(h)))
    save(pd.DataFrame(rows), "e9_regime_success", index=False)

    # 2. ranking (function level and per regime)
    p_all, ranks, adj = friedman_holm(F)
    best = ranks.idxmin()
    rk = pd.DataFrame({"succ_cells": C.mean(), "succ_fn": F.mean(), "mean_rank_fn": ranks,
                       "holm_vs_best": adj.reindex(F.columns)}).sort_values("mean_rank_fn")
    rk["best"] = best
    rk.attrs["friedman_p"] = p_all
    save(rk, "e9_ranking")
    reg_rows = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        p, rks, adj_r = friedman_holm(Cr)
        reg_rows.append(dict(dimension=dim, pop_mult=pm, friedman_p=p, best=rks.idxmin(), best_succ=Cr[rks.idxmin()].mean(),
                             dir_a=Cr["DIR A"].mean(), dir_b=Cr["DIR B"].mean(), sg_a=Cr["SG A"].mean(), sg_b=Cr["SG B"].mean(),
                             screened_mean=Cr[scr].mean().mean(), screened_best=Cr[scr].mean().max(),
                             screened_best_label=Cr[scr].mean().idxmax()))
    save(pd.DataFrame(reg_rows), "e9_regime_tests", index=False)
    pd.DataFrame([dict(friedman_p_fn=p_all, n_fn=len(F), n_cfg=F.shape[1])]).to_csv(os.path.join(TAB, tname("e9_friedman") + ".csv"), index=False)

    # 3. factor effects (function-level paired contrasts)
    eff = []
    # 3a selection variant: A (whole population) - B (top half), per learner
    learners = sorted({l[:-2] for l in labels})
    for L in learners:
        r = contrast(F, L + " A", L + " B", C)
        r.update(factor="variant A-B", level=L)
        eff.append(r)
    # 3b form: ktree - graph, per screener and variant
    for s in SCREENER_ORDER:
        for v in "AB":
            r = contrast(F, f"{s}-K {v}", f"{s}-G {v}", C)
            r.update(factor="form K-G", level=f"{s} {v}")
            eff.append(r)
    # 3c screened learner vs unscreened controls (same variant)
    for l in scr:
        v = l[-1]
        for ctrl in ("DIR", "SG"):
            r = contrast(F, l, f"{ctrl} {v}", C)
            r.update(factor=f"screened - {ctrl}", level=l)
            eff.append(r)
    e = add_holm([x for x in eff])
    # Holm is applied per factor family
    e["p_holm"] = np.nan
    for fac, idx in e.groupby("factor").groups.items():
        sub = e.loc[idx]
        adj = holm({i: p for i, p in zip(sub.index, sub["p"].fillna(1.0))})
        e.loc[idx, "p_holm"] = [adj[i] for i in idx]
    save(e, "e9_factor_effects", index=False)

    # 3d group-level contrasts (group means)
    grp = {}
    def gm(cols):
        return F[cols].mean(axis=1)
    FG = pd.DataFrame({
        "screeners": gm([l for l in scr if l.startswith(("Null", "G-test", "MinLink"))]),
        "overlapping AP": gm([l for l in scr if l.startswith("AP-")]),
        "graph form": gm([l for l in scr if "-G " in l]),
        "ktree form": gm([l for l in scr if "-K " in l]),
        "screened A": gm([l for l in scr if l.endswith("A")]),
        "screened B": gm([l for l in scr if l.endswith("B")]),
        "all screened": gm(scr),
        "DIR A": F["DIR A"], "DIR B": F["DIR B"], "SG A": F["SG A"], "SG B": F["SG B"],
        "DIR (A,B)": gm(["DIR A", "DIR B"]), "SG (A,B)": gm(["SG A", "SG B"]),
    })
    grows = []
    for a, b in [("screeners", "overlapping AP"), ("graph form", "ktree form"), ("screened A", "screened B"),
                 ("all screened", "DIR (A,B)"), ("all screened", "SG (A,B)"), ("DIR (A,B)", "SG (A,B)"),
                 ("screened A", "DIR A"), ("screened B", "DIR B"), ("screened A", "SG A"), ("screened B", "SG B")]:
        r = contrast(FG, a, b)
        grows.append(r)
    save(add_holm(grows), "e9_group_contrasts", index=False)
    save(FG.mean().to_frame("succ_fn"), "e9_group_means")

    # screened - DIR by regime (mean over screened learners of the same variant)
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        for v in "AB":
            s_cols = [l for l in scr if l.endswith(v)]
            S = Cr[s_cols].mean(axis=1)
            for ctrl in ("DIR", "SG"):
                m, p, n = paired(S, Cr[f"{ctrl} {v}"])
                lo, hi = bootstrap_diff(S, Cr[f"{ctrl} {v}"])
                rr.append(dict(dimension=dim, pop_mult=pm, variant=v, control=ctrl, screened=S.mean(), control_succ=Cr[f"{ctrl} {v}"].mean(),
                               diff=m, lo=lo, hi=hi, p=p))
    save(add_holm(rr), "e9_screened_vs_control_regime", index=False)

    # 4. per function / class
    Fd = F.copy()
    Fd["name"] = [FN_NAMES[i] for i in Fd.index]
    Fd["class"] = [FN_CLASS[i] for i in Fd.index]
    save(Fd, "e9_per_function")
    byreg = C.groupby(level=["function_id", "dimension", "pop_mult"]).mean()
    save(byreg, "e9_cells")
    cls = []
    for c, ids in pd.Series(FN_CLASS).groupby(pd.Series(FN_CLASS)).groups.items():
        fids = list(ids)
        row = dict(fn_class=c, n_fn=len(fids), functions=",".join(map(str, fids)))
        for lab in ["DIR A", "DIR B", "SG A", "SG B"]:
            row[lab] = F.loc[fids, lab].mean()
        for v in "AB":
            row[f"screened {v}"] = F.loc[fids, [l for l in scr if l.endswith(v)]].mean().mean()
        row["best screened"] = F.loc[fids, scr].mean().max()
        row["best screened label"] = F.loc[fids, scr].mean().idxmax()
        for ref in ("P3|S0", "LT_GOMEA|S0"):
            sub = X[(X["name"] == ref) & (X["function_id"].isin(fids))]
            row[ref.split("|")[0]] = sub["succ"].mean()
        cls.append(row)
    save(pd.DataFrame(cls).sort_values("fn_class"), "e9_class", index=False)

    # 5. efficiency
    er = []
    for (lab, dim, pm), g in d9.groupby(["label", "dimension", "pop_mult"]):
        row = dict(label=lab, dimension=dim, pop_mult=pm, succ=g["succ"].mean(), ert=ert(g),
                   mean_first_hit=g.loc[g["succ"] > 0, "first_hit_evals"].mean(),
                   median_first_hit=g.loc[g["succ"] > 0, "first_hit_evals"].median(),
                   norm_quality=g["norm_y"].mean(), cap=g["cap"].iloc[0])
        for B in BUDGETS:
            row[f"s@{B}"] = success_at(g, B).mean()
        er.append(row)
    save(pd.DataFrame(er), "e9_efficiency", index=False)

    # 6. oracle / complementarity per regime
    orc = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        best_single = Cr.mean().max()
        oracle_screened = Cr[scr].max(axis=1).mean()
        oracle_all = Cr.max(axis=1).mean()
        unsolved = Cr.index[(Cr.max(axis=1) == 0)].tolist()
        orc.append(dict(dimension=dim, pop_mult=pm, best_single=best_single, best_single_label=Cr.mean().idxmax(),
                        oracle_screened=oracle_screened, oracle_all_e9=oracle_all, unsolved_by_all=",".join(map(str, unsolved)),
                        n_unsolved=len(unsolved)))
    save(pd.DataFrame(orc), "e9_oracle", index=False)
    return C, F, scr


# ---------------------------------------------------------------------------------------------- references
def references(C: pd.DataFrame, F: pd.DataFrame, scr: list[str], X: pd.DataFrame, d_all: pd.DataFrame):
    # equal-cap references (cap = 101 x pop; same functions / dimensions / populations / 5 runs per cell)
    XC = X.groupby(["function_id", "dimension", "pop_mult", "name"])["succ"].mean().unstack("name")
    XC = XC.reindex(C.index)
    overall = XC.mean().sort_values(ascending=False)
    jt = [n for n in overall.index if n.startswith("jt_scaffold") and "clique_gom" not in n]
    best_jt = jt[0]
    best_s0 = [n for n in jt if n.endswith("|S0")][0]
    best_s1 = [n for n in jt if n.endswith("|S1")][0]
    refs = {"P3": XC["P3|S0"], "LT-GOMEA": XC["LT_GOMEA|S0"], f"prev JT best ({best_jt})": XC[best_jt],
            f"prev JT full-sampling ({best_s0})": XC[best_s0]}
    if best_s1 != best_jt:
        refs[f"prev JT partial ({best_s1})"] = XC[best_s1]
    R = pd.DataFrame(refs)
    save(XC.mean().sort_values(ascending=False).to_frame("succ_cells"), "ref_cross_all")
    save(XC.groupby(level=["dimension", "pop_mult"]).mean().T, "ref_cross_regime")

    new_best = F[scr].mean().idxmax()
    cols = {BEST_SCREENED: C[new_best], "DIR A": C["DIR A"], "DIR B": C["DIR B"], "SG A": C["SG A"], "SG B": C["SG B"]}
    ALL = pd.concat([pd.DataFrame(cols), R], axis=1)
    ALL.attrs["best_screened"] = new_best
    reg = ALL.groupby(level=["dimension", "pop_mult"]).mean()
    reg["best_screened_label"] = new_best
    save(reg, "ref_equal_cap_regime")
    FA = ALL.groupby(level="function_id").mean()
    save(FA, "ref_equal_cap_per_function")
    rows = []
    for a in ["DIR A", "DIR B", BEST_SCREENED, "SG A"]:
        for b in [c for c in R.columns]:
            r = contrast(FA, a, b, ALL)
            rows.append(r)
    save(add_holm(rows), "ref_contrasts", index=False)
    save(pd.DataFrame({"best_screened": [new_best], "best_jt": [best_jt], "best_s0": [best_s0], "best_s1": [best_s1]}), "ref_names", index=False)

    # previous JTS E7 (pop 10n, same cap): reference rows at the 10n regimes
    e7 = d_all[(d_all["exps"].str.contains("E7")) & (d_all["cap"] == 101 * d_all["pop"])].copy()
    if not e7.empty:                   # the accumulate-then-freeze data set has no earlier-pipeline E7 cells
        e7["lab"] = e7["tag"].map({t: f"E7 {t.split('-')[1][2:]}|{t.split('-S.')[1].split('-')[0]}|{t.split('-M.')[1].split('-')[0]}" for t in e7["tag"].unique()})
        e7t = e7.groupby(["lab", "dimension"])["reached_best"].mean().unstack("dimension")
        save(e7t, "ref_e7_prev_jts")

    # legacy BN-EDAs / MN-FDA / Aff-EDA at 10.2K evaluations: success vs new success-at-10.2K
    L = load_legacy()
    ls = L.groupby(["dimension", "alg", "sel"]).agg(succ=("succ", "mean"), n=("succ", "size")).reset_index()
    ls = ls[ls["n"] >= 100]          # 125 runs = 25 functions x 5; drop incomplete algorithms
    top = ls.sort_values(["dimension", "succ"], ascending=[True, False]).groupby("dimension").head(5)
    save(top, "ref_legacy_top", index=False)
    return ALL, R, new_best


def anytime(d9: pd.DataFrame, X: pd.DataFrame, best_names: dict):
    """success vs evaluations for key configs and references, per dimension (mean over 25 functions & both pops)."""
    rows = []
    keep = ["DIR A", "DIR B", "SG A", "SG B", best_names["best_screened"]]
    for lab in keep:
        g = d9[d9["label"] == lab]
        for dim, h in g.groupby("dimension"):
            for B in BUDGETS:
                rows.append(dict(name=lab, dimension=dim, budget=B, succ=success_at(h, B).mean()))
    for nm, key in [("P3", "P3|S0"), ("LT-GOMEA", "LT_GOMEA|S0"), ("prev JT best", best_names["best_jt"]),
                    ("prev JT full-sampling", best_names["best_s0"])]:
        g = X[X["name"] == key]
        for dim, h in g.groupby("dimension"):
            for B in BUDGETS:
                rows.append(dict(name=nm, dimension=dim, budget=B,
                                 succ=((h["succ"] > 0) & (h["evals"] <= B)).mean()))
    L = load_legacy()
    cnt = L.groupby(["dimension", "alg", "sel"])["succ"].agg(["mean", "size"]).reset_index()
    ls = cnt[cnt["size"] >= 100].rename(columns={"mean": "succ"}).sort_values("succ", ascending=False)
    for dim in (16, 64, 100):
        top = ls[ls["dimension"] == dim].iloc[0]
        h = L[(L["dimension"] == dim) & (L["alg"] == top["alg"]) & (L["sel"] == top["sel"])]
        rows.append(dict(name=f"legacy best ({top['alg']}-{top['sel']})", dimension=dim, budget=10_200, succ=h["succ"].mean()))
    save(pd.DataFrame(rows), "anytime", index=False)


# ---------------------------------------------------------------------------------------------- E10
BASE_NAME = ("base (Null-K, 50% full rows, accumulate then freeze, pow-k, MPC worst slot)" if ACCUM
             else "base (Null-K, hybrid 10%, pow-k, MPC worst slot, feedback)")


ABL_NICE = {"learner=scr_rand_ktree_fb_bic": "restricted greedy fit (BIC)", "learner=scr_rand_ktree_bic": "restricted greedy fit (BIC)",
            "learner=scr_rand_ktree": "no MPC feedback",
            "sampler=part, rho=0.0": "no full-sampling fraction", "rho=0.05": "5% full rows", "rho=0.2": "20% full rows",
            "full_at=rand": "full rows in random slots", "kmode=fixed": "k = 1", "kmode=geo": "k geometric",
            "kmode=poi": "k Poisson", "kmode=rank": "k rank-scaled", "kmode=slot": "k per-slot adaptive",
            "init=rand": "random seeding", "ties=1": "ties accepted", "cs=uniform": "uniform clique choice",
            "cs=entropy": "max-entropy clique choice", "mpc=single": "MPC in random row (legacy rule)", "mpc=none": "no MPC"}


def ablation_labels(tags, accum: bool, base_name=None):
    """tag -> ablation name (difference to the base tag of the experiment); the base maps to ``base_name``."""
    def is_base(c):
        if accum:      # accumulate-then-freeze base: 50% full rows, ACC.0.8, FIX.5, no MPC-feedback freeze
            return (c.learner == "scr_rand_ktree" and c.sampler == "hyb" and c.rho == 0.5 and c.full_at == "worst"
                    and c.mpc == "worst" and c.init == "arch" and c.kmode == "pow" and c.ties == 0 and c.cs == "inv"
                    and c.acc == 0.8 and c.fix_at == 5)
        return (c.learner == "scr_rand_ktree_fb" and c.sampler == "hyb" and c.rho == 0.1 and c.full_at == "worst"
                and c.mpc == "worst" and c.init == "arch" and c.kmode == "pow" and c.ties == 0 and c.cs == "inv")
    base = [t for t in sorted(tags) if is_base(parse_tag(t))][0]
    bc = parse_tag(base)
    base_name = base_name or (BASE_NAME if accum == ACCUM else "base")

    def desc(t):
        c = parse_tag(t)
        keys = [f"{k}={getattr(c, k)}" for k in vars(c) if getattr(c, k) != getattr(bc, k)]
        key = ", ".join(keys)
        return base_name if not keys else ABL_NICE.get(key, key)
    return {t: desc(t) for t in tags}, base_name


def e10(d10: pd.DataFrame):
    names, b = ablation_labels(sorted(d10["tag"].unique()), ACCUM)
    d10 = d10.copy()
    d10["v"] = d10["tag"].map(names)
    C = d10.groupby(["function_id", "dimension", "pop_mult", "v"])["succ"].mean().unstack("v")
    F = C.groupby(level="function_id").mean()
    rows = []
    for v in C.columns:
        if v == b:
            continue
        r = contrast(F, v, b, C)
        r["succ"] = F[v].mean()
        r["succ_base"] = F[b].mean()
        for pm in (10, 50):
            Cp = C.xs(pm, level="pop_mult")
            r[f"diff_pm{pm}"] = (Cp[v] - Cp[b]).mean()
        rows.append(r)
    out = add_holm(rows).sort_values("diff", ascending=False)
    save(out, "e10_ablation", index=False)
    save(F, "e10_per_function")
    save(C.groupby(level="pop_mult").mean().T, "e10_by_pop")
    # evaluations to first hit in solved cells
    er = d10.groupby("v").apply(lambda g: pd.Series(dict(succ=g["succ"].mean(), ert=ert(g),
                                                          mean_first_hit=g.loc[g["succ"] > 0, "first_hit_evals"].mean())))
    save(er, "e10_efficiency")
    return F, C, b


# ---------------------------------------------------------------------------------------------- dynamics / runtime
DIR_RE = re.compile(r"^(?P<tag>jts-.+)_f(?P<fid>\d+)_dim(?P<dim>\d+)_p(?P<pop>\d+)_c(?P<cap>\d+)_i(?P<inst>\d+)_s(?P<seed>\d+)$")


def _dyn(path):
    m = DIR_RE.match(os.path.basename(path))
    tp = os.path.join(path, "jts_trace.json")
    if not m or not os.path.exists(tp):
        return []
    T = json.load(open(tp))
    out = []
    for rk, rr in T.get("runs", {}).items():
        tr, lt = rr.get("trace", []), rr.get("learn_trace", [])
        if not tr:
            continue
        def mean_of(key, rows=tr, skip=0):
            v = [t[key] for t in rows[skip:] if t.get(key) is not None]
            return float(np.mean(v)) if v else np.nan
        half = len(tr) // 2
        best = [t["best"] for t in tr]
        out.append(dict(tag=m["tag"], function_id=int(m["fid"]), dimension=int(m["dim"]), pop=int(m["pop"]),
                        seed=int(m["seed"]) + int(rk) - 1, gens=len(tr),
                        acc_partial=mean_of("acc_partial"), acc_full=mean_of("acc_full"),
                        acc_partial_late=mean_of("acc_partial", skip=half), acc_full_late=mean_of("acc_full", skip=half),
                        k_mean=mean_of("k"), n_full=mean_of("n_full"),
                        reuse_frac=float(np.mean([bool(l.get("reused")) for l in lt])) if lt else np.nan,
                        edges_mean=float(np.mean([l["n_edges"] for l in lt if l.get("n_edges") is not None])) if lt else np.nan,
                        block=int(m["seed"]), exp=MAIN_EXP if int(m["seed"]) == 11 else ABL_EXP,
                        best_gen=int(np.argmax(np.array(best) >= max(best))), best_final=max(best)))
    return out


def dynamics(d_all: pd.DataFrame):
    folders = sorted({os.path.join(JTS_ALL, f"{t}_f{f}_dim{dm}_p{p}_c{c}_i{i}_s{b}")
                      for t, f, dm, p, c, i, b in zip(d_all["tag"], d_all["function_id"], d_all["dimension"], d_all["pop"],
                                                      d_all["cap"], d_all["instance"], d_all["block"])})
    with Pool(14) as pool:
        res = pool.map(_dyn, folders, chunksize=30)
    df = pd.DataFrame([r for rr in res for r in rr])
    df["label"] = df["tag"].map(short_label)
    df["pop_mult"] = df["pop"] // df["dimension"]
    df["edges_per_var"] = df["edges_mean"] / df["dimension"]
    df.to_csv(os.path.join(TAB, "dynamics_runs.csv"), index=False)
    d9 = df[df["exp"] == MAIN_EXP]
    g = d9.groupby(["label", "dimension"])[["acc_partial", "acc_full", "acc_partial_late", "acc_full_late", "k_mean",
                                            "reuse_frac", "edges_per_var"]].mean()
    save(g, "dynamics_e9")
    return df


_TIME_RE = re.compile(r"seed=\s*(\d+)\s+best=\s*([-\d.eE+]+)\s+evals=\s*(\d+)\s+gens=\s*(\d+)\s+time=\s*([\d.]+)s")
_DAT_RE = re.compile(r"^results_(?P<tag>jts-.+)_f(?P<fid>\d+)_dim(?P<dim>\d+)_p(?P<pop>\d+)_c(?P<cap>\d+)_i(?P<inst>\d+)_s(?P<seed>\d+)\.dat$")


def _time(path):
    m = _DAT_RE.match(os.path.basename(path))
    if not m:
        return []
    out = []
    for s in _TIME_RE.finditer(open(path).read()):
        out.append(dict(tag=m["tag"], function_id=int(m["fid"]), dimension=int(m["dim"]), pop=int(m["pop"]), cap=int(m["cap"]),
                        seed=int(s.group(1)), seconds=float(s.group(5))))
    return out


def runtimes(tags: set):
    files = [f for f in glob.glob(os.path.join(JTS_ALL, "dat", "results_jts-*.dat"))
             if _DAT_RE.match(os.path.basename(f)) and _DAT_RE.match(os.path.basename(f))["tag"] in tags]
    with Pool(14) as pool:
        res = pool.map(_time, files, chunksize=50)
    df = pd.DataFrame([r for rr in res for r in rr])
    df["label"] = df["tag"].map(short_label)
    df["pop_mult"] = df["pop"] // df["dimension"]
    df.to_csv(os.path.join(TAB, "runtimes_runs.csv"), index=False)
    return df


BN_EDA = {"BOA", "BOA_mp6", "EBNA", "EBNA_BIC", "EBNA_K2", "EBNA_PC", "LFDA", "LFDA_mp6", "SARTRE", "SARTRE_mp6", "HSARTRE",
          "HBOA", "A1_dt", "A2_mi", "A3_fast", "A4_mdl", "A5_ndg", "BINOTEARS", "HBINOTEARS", "PCBN"}
AFF = {"AffEDA", "AffEDASparse"}
MKEDA = {"MKEDA", "MKEDA2", "MKEDA3", "MKEDA4"}
MNFDA = {a for a in ["MNFDA", "MNFDAF3", "MNFDAF4", "MNFDAF5", "MNFDAP3", "MNFDAP4", "MNFDAP5", "MNFDAS3", "MNFDAS4", "MNFDAS5",
                     "MNFDASparse3", "MNFDASparse4", "MNFDASparse5", "MNFDASSparse3", "MNFDASSparse4", "MNFDASSparse5"]}


def legacy_families(d9: pd.DataFrame):
    """Best member (>=100 runs) of each legacy family per dimension at its 10.2K-evaluation budget, and the new
    learners' success within the same 10.2K evaluations (first hit <= 10 200, any population)."""
    L = load_legacy()
    g = L.groupby(["dimension", "alg", "sel"])["succ"].agg(["mean", "size"]).reset_index().rename(columns={"mean": "succ", "size": "n"})
    g = g[g["n"] >= 100]
    fam = {"BN-EDA": BN_EDA, "Aff-EDA (hard AP)": AFF, "MK-EDA": MKEDA, "MN-FDA family": MNFDA, "UMDA/PBIL/MIMIC/Tree": {"UMDA", "PBIL", "MIMIC", "TreeEDA", "BMDA", "FDA"}}
    rows = []
    for fname, algs in fam.items():
        for dim, h in g[g["alg"].isin(algs)].groupby("dimension"):
            b = h.sort_values("succ", ascending=False).iloc[0]
            rows.append(dict(family=fname, dimension=dim, alg=b["alg"], sel=b["sel"], succ=b["succ"], n=int(b["n"])))
    save(pd.DataFrame(rows), "ref_legacy_families", index=False)
    rows = []
    for lab, h in d9.groupby("label"):
        for dim, k in h.groupby("dimension"):
            rows.append(dict(label=lab, dimension=dim, s10k=success_at(k, 10_200).mean()))
    save(pd.DataFrame(rows).pivot(index="label", columns="dimension", values="s10k"), "new_at_10k")


def main():
    d_all = pd.read_csv(os.path.join(REP, "all_runs.csv"), low_memory=False)
    d9 = load_new((MAIN_EXP,))
    d10 = load_new((ABL_EXP,))
    X = load_cross()
    print(f"{MAIN_EXP} {len(d9)} runs ({d9['tag'].nunique()} configs), {ABL_EXP} {len(d10)} runs ({d10['tag'].nunique()} configs)")
    C, F, scr = e9(d9, X)
    ALL, R, new_best = references(C, F, scr, X, d_all)
    names = pd.read_csv(os.path.join(TAB, "ref_names.csv")).iloc[0].to_dict()
    anytime(d9, X, names)
    e10(d10)
    legacy_families(d9)
    dyn = dynamics(d_all[d_all["exps"].isin([MAIN_EXP, ABL_EXP])])
    rt = runtimes(set(d9["tag"]) | set(d10["tag"]))
    print("dynamics rows", len(dyn), "runtime rows", len(rt), "total CPU hours", rt["seconds"].sum() / 3600)
    print("tables written to", TAB)


if __name__ == "__main__":
    main()
