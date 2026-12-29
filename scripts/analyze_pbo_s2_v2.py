"""
analyze_pbo_s2_v2.py -- statistics of the second round of the E15 screening / model-learning factorial (current code, results/pbo_jts_s2_screening_v2):
15 learners (PROBE = the S1 anchor, DIR, SG, 6 classical screened scaffolds, 6 overlapping-AP scaffolds) x init {rand, arch} x probabilities {none, acc}
= 60 configurations on the S1 best sampler (rtr + hyb50w), all in one root, with P3 / LT-GOMEA / earlier JT scaffolds as references.  It also compares
every configuration with its first-round counterpart (results/pbo_jts_s2_screening, pbo_jts_s2_ap_screening, pbo_jts_s1_variants) re-based on the
same best-known fitness, to quantify the effect of the changes of the code between the rounds (scaled parent prior of the BN partial sampler, ...).

Prerequisite:
    PBO_LAUNCHER=launch_pbo_s2_screening_v2_experiments.py \
      PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv \
      python3 scripts/analyze_pbo_jts.py results/pbo_jts_s2_screening_v2 results/pbo_s2_v2_report
Usage:  python3 scripts/analyze_pbo_s2_v2.py         # writes results/pbo_s2_v2_report/tables/*.csv
Inference as in the earlier reports (unit = function; paired Wilcoxon, Holm, bootstrap CIs, Friedman).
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
REP = os.path.join(_ROOT, "results", "pbo_s2_v2_report")
V1_RUNS = [os.path.join(_ROOT, "results", r, "all_runs.csv") for r in ("pbo_s2_report", "pbo_s2_ap_report")]
TAB = os.path.join(REP, "tables")
FIG = os.path.join(REP, "figures")
RAWS = {"v2": os.path.join(_ROOT, "results", "pbo_jts_s2_screening_v2")}
S1_RUNS = os.path.join(_ROOT, "results", "pbo_s1_report", "all_runs.csv")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

LEARNER = {"scr_rand_graph": "Null-G", "scr_rand_ktree": "Null-K", "scr_gtest_graph": "G-test-G", "scr_gtest_ktree": "G-test-K",
           "scr_minlink_graph": "MinLink-G", "scr_minlink_ktree": "MinLink-K", "direct": "DIR", "sparse_gtest": "SG", "probe_mpc": "PROBE",
           "scr_apsoft_graph": "APsoft-G", "scr_apsoft_ktree": "APsoft-K", "scr_apmargin_graph": "APmargin-G", "scr_apmargin_ktree": "APmargin-K",
           "scr_apknn_graph": "APknn-G", "scr_apknn_ktree": "APknn-K"}
SCREENED = ["Null-G", "Null-K", "G-test-G", "G-test-K", "MinLink-G", "MinLink-K"]
APS = ["APsoft-G", "APsoft-K", "APmargin-G", "APmargin-K", "APknn-G", "APknn-K"]
ORDER = ["PROBE", "DIR", "SG"] + SCREENED + APS
GROUPS = {"AP": APS, "APsoft": ["APsoft-G", "APsoft-K"], "APmargin": ["APmargin-G", "APmargin-K"], "APknn": ["APknn-G", "APknn-K"],
          "AP graph": ["APsoft-G", "APmargin-G", "APknn-G"], "AP k-tree": ["APsoft-K", "APmargin-K", "APknn-K"], "classical screened": SCREENED,
          "controls": ["DIR", "SG"], "Null": ["Null-G", "Null-K"], "G-test": ["G-test-G", "G-test-K"], "MinLink": ["MinLink-G", "MinLink-K"],
          "graph": ["Null-G", "G-test-G", "MinLink-G"], "k-tree": ["Null-K", "G-test-K", "MinLink-K"], "screened": SCREENED}
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
ANCHOR = "PROBE R-"


def save(df, name, index=True):
    df.to_csv(os.path.join(TAB, name + ".csv"), index=index)
    return df


def cfg_of(lrn, init, acc):
    return f"{lrn} {'A' if init == 'arch' else 'R'}{'+' if acc else '-'}"


def load_runs() -> pd.DataFrame:
    d = pd.read_csv(os.path.join(REP, "all_runs.csv"), low_memory=False)
    d["origin"] = "v2"
    lv = {}
    for t in d["tag"].unique():
        c = parse_tag(t)
        lv[t] = (LEARNER[c.learner], c.init, c.acc > 0)
    d["lrn"] = d["tag"].map(lambda t: lv[t][0])
    d["init"] = d["tag"].map(lambda t: lv[t][1])
    d["prob"] = d["tag"].map(lambda t: "acc" if lv[t][2] else "none")
    d["cfg"] = [cfg_of(a_, b_, c_ == "acc") for a_, b_, c_ in zip(d["lrn"], d["init"], d["prob"])]
    d["succ"] = d["reached_best"].astype(float)
    d["norm_y"] = d["best_y"] / d["fmax"]
    return d


def load_v1(d) -> pd.DataFrame:
    """First-round runs (E15 + AP + the S1 anchor cells) re-based on the best-known fitness of this round."""
    fm = d.groupby(["function_id", "dimension"])["fmax"].first()
    parts = []
    for path in V1_RUNS:
        parts.append(pd.read_csv(path, low_memory=False))
    s1 = pd.read_csv(os.path.join(_ROOT, "results", "pbo_s1_report", "all_runs.csv"), low_memory=False)
    keep = []
    for t in s1["tag"].unique():
        c = parse_tag(t)
        if c.replacement == "rts" and c.sampler == "hyb" and c.full_at == "worst" and c.weighting == "prop" and c.learner == "probe_mpc":
            keep.append(t)
    parts.append(s1[s1["tag"].isin(keep)])
    v = pd.concat(parts, ignore_index=True)
    v["fmax"] = [fm[(f, n)] for f, n in zip(v["function_id"], v["dimension"])]
    v["reached_best"] = np.isclose(v["best_y"], v["fmax"])
    v["first_hit_evals"] = v["first_hit_evals"].where(v["reached_best"], np.nan)
    lv = {t: parse_tag(t) for t in v["tag"].unique()}
    v["lrn"] = v["tag"].map(lambda t: LEARNER[lv[t].learner])
    v["init"] = v["tag"].map(lambda t: lv[t].init)
    v["prob"] = v["tag"].map(lambda t: "acc" if lv[t].acc > 0 else "none")
    v["cfg"] = [cfg_of(a_, b_, c_ == "acc") for a_, b_, c_ in zip(v["lrn"], v["init"], v["prob"])]
    v["succ"] = v["reached_best"].astype(float)
    return v


def cfg_levels(d):
    return d[["cfg", "lrn", "init", "prob"]].drop_duplicates().set_index("cfg")


def cells(d):
    return d.groupby(["function_id", "dimension", "pop_mult", "cfg"])["succ"].mean().unstack("cfg")


def S(F, K, **cond):
    """per-function success averaged over the configurations whose factor levels satisfy cond (value or list)."""
    m = np.ones(len(K), dtype=bool)
    for f, lv in cond.items():
        m &= K[f].isin(lv if isinstance(lv, (list, tuple)) else [lv]).values
    return F[list(K.index[m])].mean(axis=1)


def contrast(a, b, **extra):
    m, p, n = paired(a, b)
    lo, hi = bootstrap_diff(a, b)
    return dict(diff=m, lo=lo, hi=hi, p=p, n_fn=n, **extra)


def add_holm(rows):
    df = pd.DataFrame(rows)
    adj = holm({i: p for i, p in enumerate(df["p"].fillna(1.0))})
    df["p_holm"] = [adj[i] for i in range(len(df))]
    return df


def interaction(s11, s10, s01, s00):
    dd = (s11 - s10) - (s01 - s00)
    try:
        p = stats.wilcoxon(dd).pvalue if not np.allclose(dd, 0) else 1.0
    except ValueError:
        p = 1.0
    r = np.random.default_rng(0)
    idx = r.integers(0, len(dd), (4000, len(dd)))
    bm = dd.values[idx].mean(axis=1)
    return dict(interaction=dd.mean(), lo=float(np.percentile(bm, 2.5)), hi=float(np.percentile(bm, 97.5)), p=p)


# --------------------------------------------------------------------------------------------- core
def core(d):
    C = cells(d)
    F = C.groupby(level="function_id").mean()
    K = cfg_levels(d).loc[F.columns]
    p_all, ranks, adj = friedman_holm(F)
    rows = []
    for c in F.columns:
        if c != ANCHOR:
            m, p, n = paired(F[c], F[ANCHOR])
            lo, hi = bootstrap_diff(F[c], F[ANCHOR])
        else:
            m, p, lo, hi = 0.0, np.nan, 0.0, 0.0
        row = dict(cfg=c, succ=F[c].mean(), mean_rank=ranks[c], holm_vs_best=adj.get(c, np.nan), diff_anchor=m, lo=lo, hi=hi, p_anchor=p,
                   norm_quality=d[d["cfg"] == c]["norm_y"].mean(), **K.loc[c].to_dict())
        for dim, pm in REGS:
            row[f"r{dim}_{pm}"] = C.xs((dim, pm), level=("dimension", "pop_mult"))[c].mean()
        rows.append(row)
    t = pd.DataFrame(rows).sort_values("succ", ascending=False)
    mask = t["cfg"] != ANCHOR
    ph = holm({i: p for i, p in zip(t.index[mask], t.loc[mask, "p_anchor"].fillna(1.0))})
    t["p_holm_anchor"] = [ph.get(i, np.nan) for i in t.index]
    best = ranks.idxmin()
    t["best"] = best
    save(t, "s2_configs", index=False)
    pd.DataFrame([dict(friedman_p=p_all, n_fn=len(F), n_cfg=F.shape[1], best_cfg=best, best_succ=F[best].mean(),
                       best_succ_cfg=F.mean().idxmax())]).to_csv(os.path.join(TAB, "s2_friedman.csv"), index=False)
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        p, rk, _ = friedman_holm(Cr)
        rr.append(dict(dimension=dim, pop_mult=pm, friedman_p=p, best_rank=rk.idxmin(), best_mean_cfg=Cr.mean().idxmax(), best_mean=Cr.mean().max(),
                       anchor=Cr[ANCHOR].mean(), worst_mean_cfg=Cr.mean().idxmin(), worst_mean=Cr.mean().min()))
    save(pd.DataFrame(rr), "s2_regime_tests", index=False)
    save(C.groupby(level=["function_id", "dimension", "pop_mult"]).mean(), "s2_cells")
    save(F, "s2_per_function_all")
    # learner x (init, prob) grid
    g = pd.DataFrame({l: {f"{i}{p}": F[cfg_of(l, 'arch' if i == 'A' else 'rand', p == '+')].mean() for i in "RA" for p in "-+"} for l in ORDER}).T
    save(g, "s2_grid")
    return C, F, K


def learner_effects(C, F, K):
    """learner main effect: marginal over the four init x probabilities cells."""
    rows = []
    for l in ORDER:
        s = S(F, K, lrn=l)
        row = dict(learner=l, succ=s.mean(), n_cfg=int((K.lrn == l).sum()))
        for ref in ("PROBE", "DIR", "SG"):
            if l != ref:
                c = contrast(s, S(F, K, lrn=ref))
                row.update({f"diff_{ref}": c["diff"], f"lo_{ref}": c["lo"], f"hi_{ref}": c["hi"], f"p_{ref}": c["p"]})
        for dim, pm in REGS:
            row[f"r{dim}_{pm}"] = C.xs((dim, pm), level=("dimension", "pop_mult"))[list(K.index[K.lrn == l])].mean(axis=1).mean()
        rows.append(row)
    t = pd.DataFrame(rows)
    for ref in ("PROBE", "DIR", "SG"):
        col = f"p_{ref}"
        m = t[col].notna()
        adj = holm({i: p for i, p in zip(t.index[m], t.loc[m, col])})
        t[f"holm_{ref}"] = [adj.get(i, np.nan) for i in t.index]
    save(t, "s2_learners", index=False)
    # same at the best cell of each learner (best-of-four cells is optimistic: reported for orientation only)
    # group contrasts
    rows = []
    pairs = [("screened", "DIR"), ("screened", "SG"), ("screened", "PROBE"), ("DIR", "PROBE"), ("SG", "PROBE"), ("SG", "DIR"),
             ("graph", "k-tree"), ("G-test", "Null"), ("MinLink", "Null"), ("MinLink", "G-test"),
             ("AP", "classical screened"), ("AP", "DIR"), ("AP", "SG"), ("AP", "PROBE"), ("AP", "controls"),
             ("APsoft", "APmargin"), ("APknn", "APmargin"), ("APknn", "APsoft"), ("AP graph", "AP k-tree")]
    for a, b in pairs:
        la, lb = GROUPS.get(a, [a]), GROUPS.get(b, [b])
        x, y = S(F, K, lrn=la), S(F, K, lrn=lb)
        rows.append(contrast(x, y, group_a=a, group_b=b, succ_a=x.mean(), succ_b=y.mean()))
    save(add_holm(rows), "s2_group_contrasts", index=False)
    # graph vs k-tree within each screener
    rows = []
    for sc in ("Null", "G-test", "MinLink", "APsoft", "APmargin", "APknn"):
        g_, k_ = f"{sc}-G", f"{sc}-K"
        x, y = S(F, K, lrn=g_), S(F, K, lrn=k_)
        rows.append(contrast(x, y, screener=sc, succ_graph=x.mean(), succ_ktree=y.mean()))
    save(add_holm(rows), "s2_form", index=False)
    # learner effect by regime (marginal)
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        for l in ORDER:
            cols = list(K.index[K.lrn == l])
            rr.append(dict(dimension=dim, pop_mult=pm, learner=l, succ=Cr[cols].mean(axis=1).mean(),
                           diff_PROBE=paired(Cr[cols].mean(axis=1), Cr[list(K.index[K.lrn == "PROBE"])].mean(axis=1))[0]))
    save(pd.DataFrame(rr), "s2_learner_regime", index=False)


def factor_effects(C, F, K):
    """init (arch - rand) and probabilities (acc - none): overall, within learner, within learner group; and their interaction."""
    rows = []
    scopes = [("all", ORDER)] + [(l, [l]) for l in ORDER] + [("screened", SCREENED), ("controls (DIR, SG)", ["DIR", "SG"]),
                                                              ("controls + PROBE", ["DIR", "SG", "PROBE"]), ("AP", APS)]
    for name, ls in scopes:
        a = S(F, K, lrn=ls, init="arch")
        b = S(F, K, lrn=ls, init="rand")
        rows.append(contrast(a, b, factor="init", level="arch vs rand", scope=name, succ=a.mean(), succ_vs=b.mean()))
    t = add_holm(rows)
    save(t, "s2_init_effects", index=False)
    rows = []
    for name, ls in scopes:
        a = S(F, K, lrn=ls, prob="acc")
        b = S(F, K, lrn=ls, prob="none")
        rows.append(contrast(a, b, factor="prob", level="acc vs none", scope=name, succ=a.mean(), succ_vs=b.mean()))
    save(add_holm(rows), "s2_prob_effects", index=False)
    # effect of probabilities / init at each level of the other factor
    rows = []
    for name, ls in scopes:
        for ini in ("rand", "arch"):
            a, b = S(F, K, lrn=ls, init=ini, prob="acc"), S(F, K, lrn=ls, init=ini, prob="none")
            rows.append(contrast(a, b, factor="prob", scope=name, within_init=ini, succ=a.mean(), succ_vs=b.mean()))
        for pr in ("none", "acc"):
            a, b = S(F, K, lrn=ls, init="arch", prob=pr), S(F, K, lrn=ls, init="rand", prob=pr)
            rows.append(contrast(a, b, factor="init", scope=name, within_prob=pr, succ=a.mean(), succ_vs=b.mean()))
    save(add_holm(rows), "s2_conditional_effects", index=False)
    # init x probabilities interaction
    rows = []
    for name, ls in scopes:
        s = lambda i, p: S(F, K, lrn=ls, init=i, prob=p)
        rows.append(dict(scope=name, **interaction(s("arch", "acc"), s("arch", "none"), s("rand", "acc"), s("rand", "none"))))
    save(add_holm(rows), "s2_init_x_prob", index=False)
    # learner x probabilities interaction: does acc help screened learners more than the controls?
    rows = []
    for name, la, lb in (("screened vs controls (DIR, SG)", SCREENED, ["DIR", "SG"]), ("screened vs DIR", SCREENED, ["DIR"]),
                         ("screened vs PROBE", SCREENED, ["PROBE"]), ("screened vs controls+PROBE", SCREENED, ["DIR", "SG", "PROBE"]),
                         ("AP vs controls (DIR, SG)", APS, ["DIR", "SG"]), ("AP vs classical screened", APS, SCREENED), ("AP vs PROBE", APS, ["PROBE"])):
        for fac, lv0, lv1 in (("prob", "none", "acc"), ("init", "rand", "arch")):
            ea = S(F, K, lrn=la, **{fac: lv1}) - S(F, K, lrn=la, **{fac: lv0})
            eb = S(F, K, lrn=lb, **{fac: lv1}) - S(F, K, lrn=lb, **{fac: lv0})
            dd = ea - eb
            try:
                p = stats.wilcoxon(dd).pvalue if not np.allclose(dd, 0) else 1.0
            except ValueError:
                p = 1.0
            lo, hi = bootstrap_diff(ea, eb)
            rows.append(dict(contrast=name, factor=fac, effect_screened=ea.mean(), effect_other=eb.mean(), interaction=dd.mean(), lo=lo, hi=hi, p=p))
    save(add_holm(rows), "s2_learner_x_factor", index=False)
    # factor marginal means
    mm = []
    for fac, lv in (("init", ["rand", "arch"]), ("prob", ["none", "acc"])):
        for a in lv:
            mm.append(dict(factor=fac, level=a, succ=S(F, K, **{fac: a}).mean(), succ_screened=S(F, K, lrn=SCREENED, **{fac: a}).mean(), succ_ap=S(F, K, lrn=APS, **{fac: a}).mean(),
                           succ_controls=S(F, K, lrn=["DIR", "SG", "PROBE"], **{fac: a}).mean()))
    save(pd.DataFrame(mm), "s2_marginal_means", index=False)


def additive_model(F, K):
    y = F.mean()[K.index].values
    cols, X = ["intercept"], [np.ones(len(K))]
    for l in ORDER[1:]:
        cols.append(f"learner={l}")
        X.append((K["lrn"] == l).astype(float).values)
    for fac, a in (("init", "arch"), ("prob", "acc")):
        cols.append(f"{fac}={a}")
        X.append((K[fac] == a).astype(float).values)
    X = np.column_stack(X)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    # + learner-class x probabilities (screened vs control) interaction
    scr = K["lrn"].isin(SCREENED + APS).astype(float).values
    X2 = np.column_stack([X, scr * (K["prob"] == "acc").astype(float).values, scr * (K["init"] == "arch").astype(float).values])
    b2, *_ = np.linalg.lstsq(X2, y, rcond=None)
    pred2 = X2 @ b2
    r2b = 1 - np.sum((y - pred2) ** 2) / np.sum((y - y.mean()) ** 2)
    save(pd.DataFrame({"term": cols, "coef": beta}), "s2_additive_coefs", index=False)
    save(pd.DataFrame([dict(r2_additive=r2, r2_plus_class_interactions=r2b, max_abs_residual=np.abs(y - pred).max(), n_cfg=len(y),
                            coef_acc_screened_extra=b2[-2], coef_arch_screened_extra=b2[-1])]), "s2_additive_fit", index=False)


# --------------------------------------------------------------------------------------------- references
def references(d, C, F, K):
    import pbo_screened_data as psd
    psd.fmax_map = lambda: d[d["instance"] == 1].drop_duplicates(["function_id", "dimension"]).set_index(["function_id", "dimension"])["fmax"]
    X = load_cross()
    XC = X.groupby(["function_id", "dimension", "pop_mult", "name"])["succ"].mean().unstack("name").reindex(C.index)
    e9 = pd.read_csv(os.path.join(_ROOT, "results", "pbo_screened_report", "tables", "e9_cells.csv"), index_col=[0, 1, 2])
    e11 = pd.read_csv(os.path.join(_ROOT, "results", "pbo_accum_report", "tables", "e11_cells.csv"), index_col=[0, 1, 2])
    refs = {"P3": XC["P3|S0"], "LT-GOMEA": XC["LT_GOMEA|S0"], "prev JT best (active_probe_dyn, S1)": XC["jt_scaffold_active_probe_dyn|S1"],
            "E9 best (direct B)": e9["DIR B"].reindex(C.index), "E9 best screened (Null-G A)": e9["Null-G A"].reindex(C.index),
            "E11 best (G-test-G A)": e11["G-test-G A"].reindex(C.index)}
    R = pd.DataFrame(refs)
    save(R, "ref_cells")                       # P3 / LT-GOMEA / earlier JT / E9 / E11 success per (function, dimension, population)
    Fm = F.mean()
    best = Fm.idxmax()
    best_scr = Fm[[c for c in F.columns if K.loc[c, "lrn"] in SCREENED]].idxmax()
    best_e15 = Fm[[c for c in F.columns if K.loc[c, "lrn"] not in ["PROBE"] + APS]].idxmax()
    best_ap = Fm[[c for c in F.columns if K.loc[c, "lrn"] in APS]].idxmax()
    best_scr = Fm[[c for c in F.columns if K.loc[c, "lrn"] in SCREENED]].idxmax()
    R["best E15 config"] = C[best_e15]
    ALL = pd.concat([C[[ANCHOR, best_e15, best_scr, best_ap]].rename(columns={ANCHOR: "S1 best (PROBE R-)", best_e15: f"best E15 ({best_e15})",
                                                                      best_scr: f"best screened ({best_scr})", best_ap: f"best AP ({best_ap})"}), R], axis=1)
    ALL = ALL.loc[:, ~ALL.columns.duplicated()]
    save(ALL.groupby(level=["dimension", "pop_mult"]).mean().T, "ref_regime")
    FA = ALL.groupby(level="function_id").mean()
    save(FA, "ref_per_function")
    top = list(dict.fromkeys([ANCHOR, best_e15, best_scr, best_ap] + list(Fm.sort_values(ascending=False).index[:3])))
    rows = []
    for c in top:
        for r in R.columns:
            a, b = F[c], FA[r]
            rows.append(contrast(a, b, config=c, reference=r, succ=a.mean(), succ_ref=b.mean(), p_cells=paired(C[c], R[r])[1]))
    save(add_holm(rows), "ref_contrasts", index=False)
    save(pd.DataFrame({"best": [best], "best_e15": [best_e15], "best_scr": [best_scr], "best_ap": [best_ap]}), "ref_names", index=False)
    L = pd.read_csv(os.path.join(REP, "legacy_runs.csv"), low_memory=False)
    L["succ"] = L["reached_best"].astype(float)
    g = L.groupby(["dimension", "alg", "sel"])["succ"].agg(["mean", "size"]).reset_index().rename(columns={"mean": "succ", "size": "n"})
    g = g[g["n"] >= 100]
    save(g.sort_values(["dimension", "succ"], ascending=[True, False]).groupby("dimension").head(3), "ref_legacy_top", index=False)
    rows = []
    for c in dict.fromkeys([ANCHOR, best_e15, best_scr, best_ap, "DIR R-", "SG R-", "G-test-G R+"]):
        for dim, h in d[d["cfg"] == c].groupby("dimension"):
            rows.append(dict(cfg=c, dimension=dim, s10k=success_at(h, 10_200).mean()))
    save(pd.DataFrame(rows).pivot(index="cfg", columns="dimension", values="s10k"), "new_at_10k")
    return X, XC, best, best_e15, best_scr, best_ap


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
            row = dict(cfg=nm, dimension=dim, pop_mult=pm, succ=h["succ"].mean(), ert=ert(h.assign(first_hit_evals=h["evals"])),
                       mean_first_hit=h.loc[h["succ"] > 0, "evals"].mean())
            for B in BUDGETS:
                row[f"s@{B}"] = ((h["succ"] > 0) & (h["evals"] <= B)).mean()
            rows.append(row)
    save(pd.DataFrame(rows), "s2_efficiency", index=False)


def classes(F, K, best, best_e15, best_scr, best_ap):
    cls = pd.Series(FN_CLASS)
    Lm = pd.DataFrame({l: F[list(K.index[K.lrn == l])].mean(axis=1) for l in ORDER})
    Lm["screened"] = F[[c for c in F.columns if K.loc[c, "lrn"] in SCREENED]].mean(axis=1)
    Lm["AP"] = F[[c for c in F.columns if K.loc[c, "lrn"] in APS]].mean(axis=1)
    rows = []
    for c, ids in cls.groupby(cls).groups.items():
        fids = list(ids)
        row = dict(fn_class=c, n_fn=len(fids), functions=",".join(map(str, fids)))
        for k in Lm.columns:
            row[k] = Lm.loc[fids, k].mean()
        rows.append(row)
    save(pd.DataFrame(rows), "s2_class", index=False)
    pf = Lm.copy()
    pf["name"] = [FN_NAMES[i] for i in pf.index]
    pf["class"] = [FN_CLASS[i] for i in pf.index]
    save(pf, "s2_per_function")
    save((F[best_e15] - F[ANCHOR]).sort_values().to_frame("diff"), "s2_best_vs_anchor_per_function")
    save((Lm["screened"] - Lm["DIR"]).sort_values().to_frame("diff"), "s2_screened_vs_dir_per_function")
    save((Lm["AP"] - Lm["screened"]).sort_values().to_frame("diff"), "s2_ap_vs_screened_per_function")
    save((Lm["AP"] - Lm["DIR"]).sort_values().to_frame("diff"), "s2_ap_vs_dir_per_function")
    save((F[best_ap] - F[ANCHOR]).sort_values().to_frame("diff"), "s2_best_ap_vs_anchor_per_function")


# --------------------------------------------------------------------------------------------- dynamics / runtime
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
        if not tr:
            continue
        best = np.array([t["best"] for t in tr], dtype=float)

        def mean_of(key, rows):
            v = [t[key] for t in rows if t.get(key) is not None]
            return float(np.mean(v)) if v else np.nan
        half = len(tr) // 2
        edges = [l["n_edges"] for l in lt if l.get("n_edges") is not None]
        out.append(dict(tag=m["tag"], function_id=int(m["fid"]), dimension=int(m["dim"]), pop=int(m["pop"]), run=int(rk), gens=len(tr),
                        frac_gens_to_best=float(np.argmax(best >= best.max()) / max(1, len(tr) - 1)),
                        acc_partial=mean_of("acc_partial", tr), acc_full=mean_of("acc_full", tr),
                        mean_k=mean_of("k", tr), edges_first=edges[0] if edges else np.nan, edges_last=edges[-1] if edges else np.nan,
                        edges_mean=float(np.mean(edges)) if edges else np.nan, best_gen0=float(best[0]), mean_gen0=float(tr[0].get("mean", np.nan)),
                        mean_pop_fitness_late=mean_of("mean", tr[half:]), best_final=float(best.max())))
    return out


def _lv(df):
    lv = {t: parse_tag(t) for t in df["tag"].unique()}
    df["lrn"] = df["tag"].map(lambda t: LEARNER[lv[t].learner])
    df["init"] = df["tag"].map(lambda t: lv[t].init)
    df["prob"] = df["tag"].map(lambda t: "acc" if lv[t].acc > 0 else "none")
    df["cfg"] = [cfg_of(a, b, c == "acc") for a, b, c in zip(df["lrn"], df["init"], df["prob"])]
    df["pop_mult"] = df["pop"] // df["dimension"]


def dynamics(d):
    e = d[d["origin"].isin(RAWS)]
    folders = sorted({os.path.join(RAWS[o], f"{t}_f{f}_dim{dm}_p{p}_c{c}_i{i}_s{b}")
                      for o, t, f, dm, p, c, i, b in zip(e["origin"], e["tag"], e["function_id"], e["dimension"], e["pop"], e["cap"], e["instance"], e["block"])})
    with Pool(14) as pool:
        res = pool.map(_dyn, folders, chunksize=40)
    df = pd.DataFrame([r for rr in res for r in rr])
    _lv(df)
    fm = d.groupby(["function_id", "dimension"])["fmax"].first()
    df["fmax"] = [fm[(f, n)] for f, n in zip(df["function_id"], df["dimension"])]
    df["gen0_best_norm"] = df["best_gen0"] / df["fmax"]
    df["gen0_mean_norm"] = df["mean_gen0"] / df["fmax"]
    df["edges_per_var_mean"] = df["edges_mean"] / df["dimension"]
    df["edges_per_var_first"] = df["edges_first"] / df["dimension"]
    df["edges_per_var_last"] = df["edges_last"] / df["dimension"]
    df.to_csv(os.path.join(TAB, "dynamics_runs.csv"), index=False)
    cols = ["acc_partial", "acc_full", "frac_gens_to_best", "edges_per_var_first", "edges_per_var_last", "edges_per_var_mean", "gen0_best_norm", "gen0_mean_norm", "gens"]
    save(df.groupby(["lrn"])[cols].mean().reindex([l for l in ORDER if l != "PROBE"]), "dynamics_by_learner")
    save(df.groupby(["lrn", "dimension"])[cols].mean().reset_index(), "dynamics_by_learner_dim", index=False)
    save(df.groupby(["init"])[cols].mean(), "dynamics_by_init")
    save(df.groupby(["prob"])[cols].mean(), "dynamics_by_prob")
    save(df.groupby(["cfg"])[cols].mean(), "dynamics_by_cfg")
    # effect of the archive initialisation on the first generation: paired by (function, dimension, population, learner, probabilities, run)
    g = df.groupby(["function_id", "dimension", "pop_mult", "lrn", "prob", "init"])[["best_gen0", "mean_gen0"]].mean().unstack("init")
    g = g.dropna()
    rows = []
    for dim, h in g.groupby(level="dimension"):
        rows.append(dict(dimension=dim, n=len(h), frac_best_arch_gt=float((h[("best_gen0", "arch")] > h[("best_gen0", "rand")]).mean()),
                         frac_best_arch_lt=float((h[("best_gen0", "arch")] < h[("best_gen0", "rand")]).mean()),
                         frac_mean_arch_gt=float((h[("mean_gen0", "arch")] > h[("mean_gen0", "rand")]).mean())))
    save(pd.DataFrame(rows), "init_gen0", index=False)
    # final population fitness of the second half relative to the generation-0 best of the same run (convergence)
    return df


_TIME_RE = re.compile(r"seed=\s*(\d+)\s+best=\s*([-\d.eE+]+)\s+evals=\s*(\d+)\s+gens=\s*(\d+)\s+time=\s*([\d.]+)s")
_DAT_RE = re.compile(r"^results_(?P<tag>jts-.+)_f(?P<fid>\d+)_dim(?P<dim>\d+)_p(?P<pop>\d+)_c(?P<cap>\d+)_i(?P<inst>\d+)_s(?P<seed>\d+)\.dat$")


def _time(path):
    m = _DAT_RE.match(os.path.basename(path))
    if not m:
        return []
    return [dict(tag=m["tag"], function_id=int(m["fid"]), dimension=int(m["dim"]), pop=int(m["pop"]), seconds=float(s.group(5)))
            for s in _TIME_RE.finditer(open(path).read())]


def runtimes():
    files = [f for r in RAWS.values() for f in glob.glob(os.path.join(r, "dat", "results_jts-*.dat"))]
    with Pool(14) as pool:
        res = pool.map(_time, files, chunksize=100)
    df = pd.DataFrame([r for rr in res for r in rr])
    _lv(df)
    df.to_csv(os.path.join(TAB, "runtimes_runs.csv"), index=False)
    save(df.groupby(["lrn", "dimension"])["seconds"].mean().unstack("dimension").reindex([l for l in ORDER if l != "PROBE"]), "runtime_by_learner")
    return df


def drift(d, C, F, K):
    """v2 (current code) minus v1 (first round) for the same configurations, seeds, caps and best-known fitness."""
    v = load_v1(d)
    Cv = cells(v)
    Fv = Cv.groupby(level="function_id").mean()
    common = [c for c in F.columns if c in Fv.columns]
    rows = []
    for c in common:
        a_, b_ = F[c], Fv[c]
        row = contrast(a_, b_, cfg=c, succ_v2=a_.mean(), succ_v1=b_.mean(), **K.loc[c].to_dict())
        for dim, pm in REGS:
            row[f"d{dim}_{pm}"] = C.xs((dim, pm), level=("dimension", "pop_mult"))[c].mean() - Cv.xs((dim, pm), level=("dimension", "pop_mult"))[c].mean()
        rows.append(row)
    save(add_holm(rows), "v1_vs_v2_configs", index=False)
    rows = []
    for name, ls in [("all", ORDER)] + [(l, [l]) for l in ORDER] + [("classical screened", SCREENED), ("AP", APS), ("controls (DIR, SG)", ["DIR", "SG"])]:
        cols = [c for c in common if K.loc[c, "lrn"] in ls]
        x, y = F[cols].mean(axis=1), Fv[cols].mean(axis=1)
        rows.append(contrast(x, y, scope=name, succ_v2=x.mean(), succ_v1=y.mean()))
    save(add_holm(rows), "v1_vs_v2_learners", index=False)
    rows = []
    for fac, lv in (("init", ["rand", "arch"]), ("prob", ["none", "acc"])):
        for l_ in lv:
            cols = [c for c in common if K.loc[c, fac] == l_]
            x, y = F[cols].mean(axis=1), Fv[cols].mean(axis=1)
            rows.append(contrast(x, y, factor=fac, level=l_, succ_v2=x.mean(), succ_v1=y.mean()))
    save(add_holm(rows), "v1_vs_v2_factors", index=False)
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Crv = Cv.xs((dim, pm), level=("dimension", "pop_mult"))
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        rr.append(dict(dimension=dim, pop_mult=pm, base_v2=Cr[ANCHOR].mean(), base_v1=Crv[ANCHOR].mean(), all_v2=Cr[common].mean().mean(), all_v1=Crv[common].mean().mean()))
    save(pd.DataFrame(rr), "v1_vs_v2_regime", index=False)
    save(pd.DataFrame({"v2": F[ANCHOR], "v1": Fv[ANCHOR], "diff": F[ANCHOR] - Fv[ANCHOR]}), "v1_vs_v2_baseline_per_function")
    # ranking agreement between the rounds
    rv = F[common].mean().rank(ascending=False)
    rw = Fv[common].mean().rank(ascending=False)
    rho, p = stats.spearmanr(F[common].mean(), Fv[common].mean())
    save(pd.DataFrame([dict(spearman=rho, p=p, n=len(common), best_v2=F[common].mean().idxmax(), best_v1=Fv[common].mean().idxmax(),
                            top5_overlap=len(set(F[common].mean().nlargest(5).index) & set(Fv[common].mean().nlargest(5).index)))]), "v1_vs_v2_ranking", index=False)
    # run time and f18/64 re-basing
    fm_old = pd.read_csv(V1_RUNS[0], usecols=["function_id", "dimension", "fmax"]).groupby(["function_id", "dimension"])["fmax"].first()
    fm_new = d.groupby(["function_id", "dimension"])["fmax"].first()
    ch = fm_new[fm_new.values != fm_old.reindex(fm_new.index).values]
    save(pd.DataFrame({"fmax_v2": ch, "fmax_v1": fm_old.reindex(ch.index)}), "fmax_changed")


def main():
    d = load_runs()
    if len(sys.argv) > 1 and sys.argv[1] == "refcells":      # quick mode: only the reference tables
        C, F, K = core(d)
        references(d, C, F, K)
        return
    print(f"{len(d)} runs, {d['cfg'].nunique()} configurations, origins {d['origin'].value_counts().to_dict()}")
    C, F, K = core(d)
    learner_effects(C, F, K)
    factor_effects(C, F, K)
    additive_model(F, K)
    X, XC, best, best_e15, best_scr, best_ap = references(d, C, F, K)
    efficiency(d, X)
    classes(F, K, best, best_e15, best_scr, best_ap)
    drift(d, C, F, K)
    dyn = dynamics(d)
    rt = runtimes()
    print("best:", best, "| best E15:", best_e15, "| best screened:", best_scr, "| best AP:", best_ap, "| CPU hours", rt["seconds"].sum() / 3600)


if __name__ == "__main__":
    main()
