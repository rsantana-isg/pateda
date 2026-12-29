"""
analyze_pbo_s1.py -- statistics of the S1 one-factor and factorial experiments (E13: baseline + 6 single changes, E14: the
other 41 combinations of the full 2 x 3 x 2 x 2 x 2 = 48 factorial) with P3 / LT-GOMEA / the earlier JT scaffolds as references.

Prerequisite:
    PBO_LAUNCHER=launch_pbo_s1_variants_experiments.py \
      PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,results/pbo_accum_report/all_runs.csv \
      python3 scripts/analyze_pbo_jts.py results/pbo_jts_s1_variants results/pbo_s1_report
Usage:  python3 scripts/analyze_pbo_s1.py            # writes results/pbo_s1_report/tables/*.csv

Factors (baseline level first)
    replacement    por   | rtr                    strict parent-offspring | restricted tournament (window max(2, pop/20))
    sampling       part  | hyb50 | hyb50w         partial only | 50% full rows in random slots | 50% full rows in worst slots
    selection      trunc | boltz                  top half + proportional weights | whole population + Boltzmann (beta 1.5)
    init           rand  | arch                   random | archive (first-improvement 1-flip HC + random)
    probabilities  none  | acc                    current-generation probabilities | accumulated (0.8) in all generations

Inference as in the earlier reports: unit = function (success averaged over the six dimension x population regimes), paired
Wilcoxon over the 25 functions, Holm within each family, bootstrap intervals over functions, Friedman for rankings.  All
configurations use the same functions, dimensions, populations, caps and seeds (1-5), so every comparison is paired.
"""
from __future__ import annotations

import glob
import itertools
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
                               load_legacy, paired, parse_tag, success_at, wilson)

warnings.filterwarnings("ignore")
REP = os.path.join(_ROOT, "results", "pbo_s1_report")
TAB = os.path.join(REP, "tables")
FIG = os.path.join(REP, "figures")
RAW = os.path.join(_ROOT, "results", "pbo_jts_s1_variants")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

FACTORS = {"replacement": ["por", "rtr"], "sampling": ["part", "hyb50", "hyb50w"], "selection": ["trunc", "boltz"],
           "init": ["rand", "arch"], "probabilities": ["none", "acc"]}
SHORT = {"replacement": "rep", "sampling": "samp", "selection": "sel", "init": "init", "probabilities": "prob"}
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]


def save(df, name, index=True):
    df.to_csv(os.path.join(TAB, name + ".csv"), index=index)
    return df


def levels_of(tag: str) -> dict:
    c = parse_tag(tag)
    return dict(replacement="rtr" if c.replacement == "rts" else "por",
                sampling="part" if c.sampler == "part" else ("hyb50w" if c.full_at == "worst" else "hyb50"),
                selection="boltz" if c.weighting != "prop" else "trunc",
                init=c.init, probabilities="acc" if c.acc > 0 else "none")


def cfg_name(lv: dict) -> str:
    ch = []
    if lv["replacement"] != "por":
        ch.append("rtr")
    if lv["sampling"] != "part":
        ch.append(lv["sampling"])
    if lv["selection"] != "trunc":
        ch.append("boltz")
    if lv["init"] != "rand":
        ch.append("arch")
    if lv["probabilities"] != "none":
        ch.append("acc")
    return "+".join(ch) or "base"


def load_runs() -> pd.DataFrame:
    d = pd.read_csv(os.path.join(REP, "all_runs.csv"), low_memory=False)
    lv = {t: levels_of(t) for t in d["tag"].unique()}
    for f in FACTORS:
        d[f] = d["tag"].map(lambda t: lv[t][f])
    d["cfg"] = d["tag"].map(lambda t: cfg_name(lv[t]))
    d["succ"] = d["reached_best"].astype(float)
    d["norm_y"] = d["best_y"] / d["fmax"]
    return d


def cfg_levels(d):
    return d[["cfg"] + list(FACTORS)].drop_duplicates().set_index("cfg")


def cells(d):
    return d.groupby(["function_id", "dimension", "pop_mult", "cfg"])["succ"].mean().unstack("cfg")


def S(F, K, **cond):
    """per-function success averaged over the configurations whose factor levels satisfy ``cond``."""
    m = np.ones(len(K), dtype=bool)
    for f, lv in cond.items():
        m &= (K[f] == lv).values
    return F[list(K.index[m])].mean(axis=1)


def contrast(a: pd.Series, b: pd.Series, **extra):
    m, p, n = paired(a, b)
    lo, hi = bootstrap_diff(a, b)
    return dict(diff=m, lo=lo, hi=hi, p=p, n_fn=n, **extra)


def add_holm(rows):
    df = pd.DataFrame(rows)
    adj = holm({i: p for i, p in enumerate(df["p"].fillna(1.0))})
    df["p_holm"] = [adj[i] for i in range(len(df))]
    return df


# --------------------------------------------------------------------------------------------- core tables
def core(d):
    C = cells(d)
    F = C.groupby(level="function_id").mean()
    K = cfg_levels(d).loc[F.columns]
    p_all, ranks, adj = friedman_holm(F)
    # configurations
    rows = []
    for c in F.columns:
        m, p, n = paired(F[c], F["base"]) if c != "base" else (0.0, np.nan, 25)
        lo, hi = bootstrap_diff(F[c], F["base"]) if c != "base" else (0.0, 0.0)
        row = dict(cfg=c, succ=F[c].mean(), mean_rank=ranks[c], holm_vs_best=adj.get(c, np.nan), diff_base=m, lo=lo, hi=hi, p_base=p,
                   n_changes=0 if c == "base" else c.count("+") + 1, **K.loc[c].to_dict())
        for dim, pm in REGS:
            row[f"r{dim}_{pm}"] = C.xs((dim, pm), level=("dimension", "pop_mult"))[c].mean()
        rows.append(row)
    t = pd.DataFrame(rows).sort_values("succ", ascending=False)
    mask = t["cfg"] != "base"
    ph = holm({i: p for i, p in zip(t.index[mask], t.loc[mask, "p_base"].fillna(1.0))})
    t["p_holm_base"] = [ph.get(i, np.nan) for i in t.index]
    t["best"] = ranks.idxmin()
    save(t, "s1_configs", index=False)
    pd.DataFrame([dict(friedman_p=p_all, n_fn=len(F), n_cfg=F.shape[1], best_cfg=ranks.idxmin(), best_succ=F[ranks.idxmin()].mean())]).to_csv(
        os.path.join(TAB, "s1_friedman.csv"), index=False)
    # per-regime tests
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        p, rk, _ = friedman_holm(Cr)
        rr.append(dict(dimension=dim, pop_mult=pm, friedman_p=p, best=rk.idxmin(), best_succ=Cr[rk.idxmin()].mean(),
                       base=Cr["base"].mean(), best_mean_cfg=Cr.mean().idxmax(), best_mean=Cr.mean().max()))
    save(pd.DataFrame(rr), "s1_regime_tests", index=False)
    save(C.groupby(level=["function_id", "dimension", "pop_mult"]).mean(), "s1_cells")
    save(F, "s1_per_function_all")
    return C, F, K


def single_changes(C, F, K):
    singles = ["rtr", "hyb50", "hyb50w", "boltz", "arch", "acc"]
    rows = [contrast(F[s], F["base"], change=s, succ=F[s].mean(), base=F["base"].mean(), p_cells=paired(C[s], C["base"])[1]) for s in singles]
    save(add_holm(rows), "s1_single_changes", index=False)
    rr = []
    for (dim, pm), Cr in C.groupby(level=["dimension", "pop_mult"]):
        Cr = Cr.droplevel(["dimension", "pop_mult"])
        for s in singles:
            m, p, n = paired(Cr[s], Cr["base"])
            lo, hi = bootstrap_diff(Cr[s], Cr["base"])
            rr.append(dict(dimension=dim, pop_mult=pm, change=s, succ=Cr[s].mean(), base=Cr["base"].mean(), diff=m, lo=lo, hi=hi, p=p))
    save(add_holm(rr), "s1_single_changes_regime", index=False)


def main_effects(F, K):
    rows = []
    for fac, lv in FACTORS.items():
        for a in lv[1:]:
            rows.append(contrast(S(F, K, **{fac: a}), S(F, K, **{fac: lv[0]}), factor=fac, level=a, versus=lv[0],
                                 succ=S(F, K, **{fac: a}).mean(), succ_vs=S(F, K, **{fac: lv[0]}).mean()))
    rows.append(contrast(S(F, K, sampling="hyb50w"), S(F, K, sampling="hyb50"), factor="sampling", level="hyb50w", versus="hyb50",
                         succ=S(F, K, sampling="hyb50w").mean(), succ_vs=S(F, K, sampling="hyb50").mean()))
    save(add_holm(rows), "s1_main_effects", index=False)
    # marginal means
    mm = []
    for fac, lv in FACTORS.items():
        for a in lv:
            mm.append(dict(factor=fac, level=a, n_cfg=int((K[fac] == a).sum()), succ=S(F, K, **{fac: a}).mean()))
    save(pd.DataFrame(mm), "s1_marginal_means", index=False)


def interactions(F, K):
    rows = []
    for (f1, l1), (f2, l2) in itertools.combinations(list(FACTORS.items()), 2):
        for a in l1[1:]:
            for b in l2[1:]:
                s11 = S(F, K, **{f1: a, f2: b})
                s10 = S(F, K, **{f1: a, f2: l2[0]})
                s01 = S(F, K, **{f1: l1[0], f2: b})
                s00 = S(F, K, **{f1: l1[0], f2: l2[0]})
                dd = (s11 - s10) - (s01 - s00)
                try:
                    p = stats.wilcoxon(dd).pvalue if not np.allclose(dd, 0) else 1.0
                except ValueError:
                    p = 1.0
                r = np.random.default_rng(0)
                idx = r.integers(0, len(dd), (4000, len(dd)))
                bm = dd.values[idx].mean(axis=1)
                rows.append(dict(factor1=f1, level1=a, factor2=f2, level2=b, effect1_without=(s10 - s00).mean(), effect1_with=(s11 - s01).mean(),
                                 effect2_without=(s01 - s00).mean(), effect2_with=(s11 - s10).mean(), interaction=dd.mean(),
                                 lo=float(np.percentile(bm, 2.5)), hi=float(np.percentile(bm, 97.5)), p=p))
    save(add_holm(rows), "s1_interactions", index=False)
    # conditional effect of every other factor within each sampling level
    cond = []
    for fac, lv in FACTORS.items():
        if fac == "sampling":
            continue
        for s in FACTORS["sampling"]:
            a, b = S(F, K, **{fac: lv[1], "sampling": s}), S(F, K, **{fac: lv[0], "sampling": s})
            cond.append(contrast(a, b, factor=fac, level=lv[1], within_sampling=s, succ=a.mean(), succ_vs=b.mean()))
    save(add_holm(cond), "s1_conditional_effects", index=False)
    # effect of the sampling factor within each replacement level
    cs = []
    for rep in FACTORS["replacement"]:
        for a, b in (("hyb50", "part"), ("hyb50w", "part"), ("hyb50w", "hyb50")):
            x, y = S(F, K, sampling=a, replacement=rep), S(F, K, sampling=b, replacement=rep)
            cs.append(contrast(x, y, within_replacement=rep, level=a, versus=b, succ=x.mean(), succ_vs=y.mean()))
    save(add_holm(cs), "s1_sampling_within_replacement", index=False)


def additive_model(F, K):
    """main-effects regression of the 48 configuration means: how much of the variation among configurations is additive."""
    y = F.mean()[K.index].values
    cols = ["intercept"]
    X = [np.ones(len(K))]
    for fac, lv in FACTORS.items():
        for a in lv[1:]:
            cols.append(f"{fac}={a}")
            X.append((K[fac] == a).astype(float).values)
    X = np.column_stack(X)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    # plus the replacement x sampling interaction
    X2 = np.column_stack([X] + [((K["replacement"] == "rtr") & (K["sampling"] == s)).astype(float).values for s in ("hyb50", "hyb50w")])
    beta2, *_ = np.linalg.lstsq(X2, y, rcond=None)
    pred2 = X2 @ beta2
    r2b = 1 - np.sum((y - pred2) ** 2) / np.sum((y - y.mean()) ** 2)
    save(pd.DataFrame({"term": cols, "coef": beta}), "s1_additive_coefs", index=False)
    save(pd.DataFrame([dict(r2_main_effects=r2, r2_plus_rtr_x_sampling=r2b, max_abs_residual=np.abs(y - pred).max(),
                            max_abs_residual_plus=np.abs(y - pred2).max(), n_cfg=len(y))]), "s1_additive_fit", index=False)
    res = pd.DataFrame({"cfg": K.index, "actual": y, "additive": pred, "residual": y - pred, "additive_plus_interaction": pred2}).sort_values("residual")
    save(res, "s1_additive_residuals", index=False)


# --------------------------------------------------------------------------------------------- references
def references(d, C, F, K):
    X = load_cross()
    XC = X.groupby(["function_id", "dimension", "pop_mult", "name"])["succ"].mean().unstack("name").reindex(C.index)
    best = F.mean().idxmax()
    refs = {"P3": XC["P3|S0"], "LT-GOMEA": XC["LT_GOMEA|S0"], "prev JT best (active_probe_dyn, S1)": XC["jt_scaffold_active_probe_dyn|S1"],
            "prev JT full-sampling (sparse_gtest, S0)": XC["jt_scaffold_sparse_gtest|S0"]}
    # best of the earlier studies
    e9 = pd.read_csv(os.path.join(_ROOT, "results", "pbo_screened_report", "tables", "e9_cells.csv"), index_col=[0, 1, 2])
    e11 = pd.read_csv(os.path.join(_ROOT, "results", "pbo_accum_report", "tables", "e11_cells.csv"), index_col=[0, 1, 2])
    refs["E9 best (direct B)"] = e9["DIR B"].reindex(C.index)
    refs["E9 best screened (Null-G A)"] = e9["Null-G A"].reindex(C.index)
    refs["E11 best (G-test-G A)"] = e11["G-test-G A"].reindex(C.index)
    R = pd.DataFrame(refs)
    ALL = pd.concat([C[["base", best]].rename(columns={"base": "S1 baseline", best: f"best S1 variant ({best})"}), R], axis=1)
    save(ALL.groupby(level=["dimension", "pop_mult"]).mean().T, "ref_regime")
    FA = ALL.groupby(level="function_id").mean()
    save(FA, "ref_per_function")
    top = list(F.mean().sort_values(ascending=False).index[:3]) + ["base"]
    rows = []
    for c in top:
        for r in R.columns:
            a, b = F[c], FA[r]
            rows.append(contrast(a, b, config=c, reference=r, succ=a.mean(), succ_ref=b.mean(), p_cells=paired(C[c], R[r])[1]))
    save(add_holm(rows), "ref_contrasts", index=False)
    save(pd.DataFrame({"best": [best]}), "ref_names", index=False)
    # baseline reproduction check against the earlier S1 active_probe_dyn runs
    old = X[X["name"] == "jt_scaffold_active_probe_dyn|S1"].set_index(["function_id", "dimension", "pop_mult", "run_idx"])
    new = d[d["cfg"] == "base"].set_index(["function_id", "dimension", "pop_mult", "run_idx"])
    j = new[["best_y", "first_hit_evals", "succ"]].join(old[["best_y", "evals", "succ"]], rsuffix="_old", how="inner")
    chk = dict(runs=len(j), best_y_identical=float((j["best_y"] == j["best_y_old"]).mean()), success_identical=float((j["succ"] == j["succ_old"]).mean()),
               first_hit_identical_when_solved=float((j.loc[j["succ"] > 0, "first_hit_evals"] == j.loc[j["succ"] > 0, "evals"]).mean()),
               mean_success_new=float(j["succ"].mean()), mean_success_old=float(j["succ_old"].mean()))
    cc = pd.concat([C["base"], XC["jt_scaffold_active_probe_dyn|S1"]], axis=1, keys=["new", "old"])
    chk["cells"] = len(cc)
    chk["cells_identical"] = float((cc.new == cc.old).mean())
    save(pd.DataFrame([chk]), "baseline_check", index=False)
    # legacy families at 10.2K and the S1 configs' success within 10.2K
    L = load_legacy()
    g = L.groupby(["dimension", "alg", "sel"])["succ"].agg(["mean", "size"]).reset_index().rename(columns={"mean": "succ", "size": "n"})
    g = g[g["n"] >= 100]
    save(g.sort_values(["dimension", "succ"], ascending=[True, False]).groupby("dimension").head(3), "ref_legacy_top", index=False)
    rows = []
    for c in ["base", "rtr", "hyb50w", "rtr+hyb50w", best]:
        for dim, h in d[d["cfg"] == c].groupby("dimension"):
            rows.append(dict(cfg=c, dimension=dim, s10k=success_at(h, 10_200).mean()))
    save(pd.DataFrame(rows).drop_duplicates().pivot(index="cfg", columns="dimension", values="s10k"), "new_at_10k")
    return X, XC, best


def efficiency(d, X, best):
    keep = list(dict.fromkeys(["base", "rtr", "hyb50", "hyb50w", "boltz", "arch", "acc", "rtr+hyb50", "rtr+hyb50w", best]))
    rows = []
    for c in keep:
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
    save(pd.DataFrame(rows), "s1_efficiency", index=False)


def classes(F, K, best):
    cls = pd.Series(FN_CLASS)
    keep = ["base", "rtr", "hyb50", "hyb50w", "boltz", "arch", "acc", "rtr+hyb50", "rtr+hyb50w", best]
    rows = []
    for c, ids in cls.groupby(cls).groups.items():
        fids = list(ids)
        row = dict(fn_class=c, n_fn=len(fids), functions=",".join(map(str, fids)))
        for k in dict.fromkeys(keep):
            row[k] = F.loc[fids, k].mean()
        rows.append(row)
    save(pd.DataFrame(rows), "s1_class", index=False)
    pf = F[list(dict.fromkeys(keep))].copy()
    pf["name"] = [FN_NAMES[i] for i in pf.index]
    pf["class"] = [FN_CLASS[i] for i in pf.index]
    save(pf, "s1_per_function")
    # the 3 largest gains / losses of the best configuration over the baseline per function
    dd = (F[best] - F["base"]).sort_values()
    save(dd.to_frame("diff"), "s1_best_vs_base_per_function")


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
        out.append(dict(tag=m["tag"], function_id=int(m["fid"]), dimension=int(m["dim"]), pop=int(m["pop"]), run=int(rk),
                        gens=len(tr), gen_best=int(np.argmax(best >= best.max())), frac_gens_to_best=float(np.argmax(best >= best.max()) / max(1, len(tr) - 1)),
                        acc_partial=mean_of("acc_partial", tr), acc_full=mean_of("acc_full", tr),
                        acc_partial_late=mean_of("acc_partial", tr[half:]), acc_full_late=mean_of("acc_full", tr[half:]),
                        mean_k=mean_of("k", tr), edges_first=edges[0] if edges else np.nan, edges_last=edges[-1] if edges else np.nan,
                        edges_mean=float(np.mean(edges)) if edges else np.nan,
                        mean_pop_fitness_late=mean_of("mean", tr[half:]), best_final=float(best.max())))
    return out


def dynamics(d):
    folders = sorted({os.path.join(RAW, f"{t}_f{f}_dim{dm}_p{p}_c{c}_i{i}_s{b}")
                      for t, f, dm, p, c, i, b in zip(d["tag"], d["function_id"], d["dimension"], d["pop"], d["cap"], d["instance"], d["block"])})
    with Pool(14) as pool:
        res = pool.map(_dyn, folders, chunksize=40)
    df = pd.DataFrame([r for rr in res for r in rr])
    lv = {t: levels_of(t) for t in df["tag"].unique()}
    for f in FACTORS:
        df[f] = df["tag"].map(lambda t: lv[t][f])
    df["cfg"] = df["tag"].map(lambda t: cfg_name(lv[t]))
    df["pop_mult"] = df["pop"] // df["dimension"]
    df["edges_per_var_mean"] = df["edges_mean"] / df["dimension"]
    df.to_csv(os.path.join(TAB, "dynamics_runs.csv"), index=False)
    g = df.groupby(["cfg", "dimension"])[["acc_partial", "acc_full", "acc_partial_late", "acc_full_late", "frac_gens_to_best", "edges_per_var_mean"]].mean().reset_index()
    save(g, "dynamics_by_cfg", index=False)
    # by factor level (marginal over the other factors)
    rows = []
    for fac, lvls in FACTORS.items():
        for a in lvls:
            h = df[df[fac] == a]
            rows.append(dict(factor=fac, level=a, acc_partial=h["acc_partial"].mean(), acc_partial_late=h["acc_partial_late"].mean(),
                             acc_full=h["acc_full"].mean(), frac_gens_to_best=h["frac_gens_to_best"].mean(),
                             edges_per_var=h["edges_per_var_mean"].mean()))
    save(pd.DataFrame(rows), "dynamics_by_factor", index=False)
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
    files = glob.glob(os.path.join(RAW, "dat", "results_jts-*.dat"))
    with Pool(14) as pool:
        res = pool.map(_time, files, chunksize=100)
    df = pd.DataFrame([r for rr in res for r in rr])
    lv = {t: levels_of(t) for t in df["tag"].unique()}
    for f in FACTORS:
        df[f] = df["tag"].map(lambda t: lv[t][f])
    df["cfg"] = df["tag"].map(lambda t: cfg_name(lv[t]))
    df["pop_mult"] = df["pop"] // df["dimension"]
    df.to_csv(os.path.join(TAB, "runtimes_runs.csv"), index=False)
    return df


def main():
    d = load_runs()
    print(f"{len(d)} runs, {d['cfg'].nunique()} configurations, {d['exps'].value_counts().to_dict()}")
    C, F, K = core(d)
    single_changes(C, F, K)
    main_effects(F, K)
    interactions(F, K)
    additive_model(F, K)
    X, XC, best = references(d, C, F, K)
    efficiency(d, X, best)
    classes(F, K, best)
    dyn = dynamics(d)
    rt = runtimes()
    print("best configuration:", best, "| dynamics rows", len(dyn), "| runtime rows", len(rt), "| CPU hours", rt["seconds"].sum() / 3600)
    print("tables in", TAB)


if __name__ == "__main__":
    main()
