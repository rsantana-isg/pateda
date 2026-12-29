"""
analyze_pbo_jts_stats.py -- tables and figures of the JTS report (ROADMAP_New_Algs.md, Phase 4).

Reads results/pbo_jts_report/{all_runs,trace_runs,legacy_runs}.csv (analyze_pbo_jts.py) and writes
results/pbo_jts_report/tables/*.csv and figures/*.pdf.  Every number of the report comes from here.

Usage:  python3 scripts/analyze_pbo_jts_stats.py [section ...]      (default: all sections)
"""
from __future__ import annotations

import itertools
import os
import sys
import warnings
from scipy import stats

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
import jts_report_data as J  # noqa: E402
from jts_report_data import (BUDGETS, D15, EASY5, FIG, TAB, boot_mean, cell_table, friedman_holm,  # noqa: E402
                             success_at, wilson)

warnings.filterwarnings("ignore")
SECTIONS = {}


def section(f):
    SECTIONS[f.__name__] = f
    return f


def save(df, name):
    os.makedirs(TAB, exist_ok=True)
    df.to_csv(os.path.join(TAB, name + ".csv"), index=False)
    return df


def fn_matrix(d, by="tag", fns=None, key=None):
    """functions x configs matrix of cell success (mean over runs of the cell)."""
    g = d.groupby([by, "function_id"])["reached_best"].mean().unstack(by)
    if fns is not None:
        g = g.loc[[f for f in fns if f in g.index]]
    return g


def per_config(d, by_cols, fns, extra=None):
    """one row per config key: success averaged over `fns` (functions), Wilson and bootstrap CI over
    functions, budget metrics.  Rows are kept only when all functions are present."""
    rows = []
    for key, g in d[d["function_id"].isin(fns)].groupby(list(by_cols)):
        key = key if isinstance(key, tuple) else (key,)
        fm = g.groupby("function_id")["reached_best"].mean()
        if len(fm) < len(fns):
            continue
        lo, hi = wilson(int(g["reached_best"].sum()), len(g))
        blo, bhi = boot_mean(fm.values)
        sol = g[g["reached_best"]]
        cens = np.where(g["reached_best"], g["first_hit_evals"], g["cap"])
        r = dict(zip(by_cols, key), succ=fm.mean(), wilson_lo=lo, wilson_hi=hi, boot_lo=blo, boot_hi=bhi,
                 n_fn=len(fm), n_runs=len(g), med_evals=sol["first_hit_evals"].median() if len(sol) else np.nan,
                 cens_evals=float(np.mean(cens)))
        for B in BUDGETS:
            r[f"s@{B}"] = float(g.assign(x=success_at(g, B)).groupby("function_id")["x"].mean().mean())
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------- headline (E7)
@section
def e7_headline(d, **_):
    s = d[d["exps"].str.contains("E7")]
    out = per_config(s, ["label", "tag", "dimension", "pop", "cap"], J.ALL25)
    out["budget"] = np.where(out["cap"] == 101 * out["pop"], "legacy-matched (101 gen)", "long (E3 cap)")
    save(out.sort_values(["dimension", "cap", "label"]), "e7_headline")
    # per function (long cap) and oracle portfolio of REF0/REF1
    long = s[s["cap"] > 101 * s["pop"]]
    pf = long.groupby(["label", "dimension", "function_id"])["reached_best"].mean().reset_index()
    save(pf, "e7_per_function")
    return out


# ---------------------------------------------------------------------------------------- E1a / E1b
FACT = ["learner", "sampler", "mpc", "replacement"]


@section
def e1a(d, **_):
    s = d[d["exps"].str.contains("E1a") & d["function_id"].isin(D15)].copy()
    s["cfg"] = s["tag"]
    # 1) all 32 (config, pop) with CIs
    out = per_config(s, ["label", "tag", "learner", "sampler", "mpc", "replacement", "pop_mult"], D15)
    save(out.sort_values(["pop_mult", "succ"], ascending=[True, False]), "e1a_configs")
    # 2) Friedman + Holm-Wilcoxon vs REF0 per pop
    rows = []
    for pm, g in s.groupby("pop_mult"):
        M = fn_matrix(g, "label", D15)
        ref = "SG full noMPC trunc"
        p, ranks, adj = friedman_holm(M, ref)
        for c in M.columns:
            rows.append(dict(pop_mult=pm, label=c, mean_rank=ranks[c], friedman_p=p,
                             holm_p_vs_ref=adj.get(c, np.nan) if c != ref else np.nan))
    save(pd.DataFrame(rows), "e1a_friedman")
    # 3) marginal factor effects (paired over the other factors), bootstrap over functions
    rows = []
    cell = s.groupby(["function_id", "pop_mult"] + FACT)["reached_best"].mean().reset_index()
    for f in FACT:
        levels = sorted(cell[f].unique())
        others = [x for x in FACT if x != f]
        for a, b in itertools.combinations(levels, 2):
            A = cell[cell[f] == a].set_index(["function_id", "pop_mult"] + others)["reached_best"]
            B = cell[cell[f] == b].set_index(["function_id", "pop_mult"] + others)["reached_best"]
            diff = (A - B).dropna().groupby("function_id").mean()
            lo, hi = boot_mean(diff.values)
            rows.append(dict(factor=f, a=a, b=b, mean_diff=diff.mean(), boot_lo=lo, boot_hi=hi,
                             wins=int((diff > 0).sum()), losses=int((diff < 0).sum()), n_fn=len(diff)))
    save(pd.DataFrame(rows), "e1a_marginals")
    # 4) the interaction that matters: sampler x mpc x replacement, by pop
    it = s.groupby(["pop_mult", "sampler", "mpc", "replacement"]).apply(
        lambda g: g.groupby("function_id")["reached_best"].mean().mean()).rename("succ").reset_index()
    save(it, "e1a_interactions")
    # 5) logistic regression with function-cluster robust errors
    import statsmodels.formula.api as smf
    m = smf.logit("reached_best ~ C(learner) + C(sampler)*C(mpc) + C(sampler)*C(replacement) + C(pop_mult)",
                  data=s.assign(reached_best=s["reached_best"].astype(int))).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": s["function_id"]})
    ci = m.conf_int()
    lr = pd.DataFrame({"term": m.params.index, "odds_ratio": np.exp(m.params.values),
                       "or_lo": np.exp(ci[0].values), "or_hi": np.exp(ci[1].values), "p": m.pvalues.values})
    save(lr, "e1a_logit")
    # 6) per function: best of the 32 and full-vs-part gap
    pf = s.groupby(["function_id", "sampler", "mpc", "replacement", "learner", "pop_mult"])["reached_best"].mean()
    save(pf.reset_index(), "e1a_per_function")
    return out


@section
def e1b(d, **_):
    s = d[d["exps"].str.contains("E1b") & d["function_id"].isin(D15)]
    out = per_config(s, ["label", "tag", "dimension", "pop_mult"], D15)
    save(out, "e1b_confirm")
    return out

# ---------------------------------------------------------------------------------------- sweeps E2/E4/E5/E6
REF0L, REF1L = "SG full noMPC trunc", "SG part MPC por"


def sweep(d, exps, name, extra=(), dims=(64, 100), pops=(10, 50), fns=D15):
    """configs of experiments `exps` plus the reference labels `extra` (from E1a/E1b), legacy-matched caps."""
    m = d["exps"].map(lambda e: any(x in e.split(",") for x in exps))
    m |= d["label"].isin(extra) & d["exps"].map(lambda e: any(x in e.split(",") for x in ("E1a", "E1b")))
    s = d[m & (d["cap"] == 101 * d["pop"]) & d["function_id"].isin(fns) & d["dimension"].isin(dims)
          & d["pop_mult"].isin(pops) & (d["instance"] == 1)]
    rows = []
    for (dim, pm), g in s.groupby(["dimension", "pop_mult"]):
        M = fn_matrix(g, "label", fns)
        pr0, rk0, a0 = friedman_holm(M, REF0L)
        _, _, a1 = friedman_holm(M, REF1L)
        for c in M.columns:
            gg = g[g["label"] == c]
            fm = gg.groupby("function_id")["reached_best"].mean()
            lo, hi = boot_mean(fm.values)
            wl, wh = wilson(int(gg["reached_best"].sum()), len(gg))
            r = dict(dimension=dim, pop_mult=pm, label=c, succ=fm.mean(), boot_lo=lo, boot_hi=hi,
                     wilson_lo=wl, wilson_hi=wh, n_runs=len(gg), mean_rank=rk0[c], friedman_p=pr0,
                     holm_vs_ref0=a0.get(c, np.nan), holm_vs_ref1=a1.get(c, np.nan),
                     med_evals=gg.loc[gg["reached_best"], "first_hit_evals"].median(),
                     cens_evals=float(np.mean(np.where(gg["reached_best"], gg["first_hit_evals"], gg["cap"]))))
            for ref, nm in ((REF0L, "ref0"), (REF1L, "ref1")):
                if ref in M.columns and c != ref:
                    df_ = M[c] - M[ref]
                    r[f"wins_{nm}"], r[f"losses_{nm}"] = int((df_ > 0).sum()), int((df_ < 0).sum())
            rows.append(r)
    out = pd.DataFrame(rows)
    save(out, name)
    # per-function matrix (for heatmaps)
    pfm = s.groupby(["dimension", "pop_mult", "label", "function_id"])["reached_best"].mean().reset_index()
    save(pfm, name + "_per_function")
    return out


@section
def e2(d, **_):
    return sweep(d, ["E2"], "e2_sweep", extra=(REF0L, REF1L))


@section
def e4(d, **_):
    return sweep(d, ["E4"], "e4_sweep", extra=(REF0L, REF1L, "NMI part MPC por"))


@section
def e5(d, **_):
    return sweep(d, ["E5"], "e5_sweep", extra=(REF0L, REF1L, "SG hyb(rho=0.5) MPC por"))


@section
def e6(d, **_):
    return sweep(d, ["E6"], "e6_sweep", extra=(REF1L,), pops=(10,))

# ---------------------------------------------------------------------------------------- E3 population split
@section
def e3(d, **_):
    s = d[d["exps"].str.contains("E3") & (d["instance"] == 1)]
    fns = D15 + EASY5
    out = per_config(s, ["label", "tag", "dimension", "pop_mult", "pop", "cap"], fns)
    # area under the success@B curve over log10(B) in [2K, 200K] (normalised)
    xs = np.log10([b for b in BUDGETS if b <= 200_000])
    cols = [f"s@{b}" for b in BUDGETS if b <= 200_000]
    out["ausc"] = [np.trapz(r[cols].values.astype(float), xs) / (xs[-1] - xs[0]) for _, r in out.iterrows()]
    save(out, "e3_pop_split")
    # best pop per budget and config
    rows = []
    for (lab, dim), g in out.groupby(["label", "dimension"]):
        for b in BUDGETS:
            if f"s@{b}" in g and b <= g["cap"].max():
                r = g.loc[g[f"s@{b}"].idxmax()]
                rows.append(dict(label=lab, dimension=dim, budget=b, best_pop_mult=int(r["pop_mult"]),
                                 succ=r[f"s@{b}"]))
    save(pd.DataFrame(rows), "e3_best_pop_per_budget")
    # expected run-length (ERT) per function: sum of min(first hit, cap) over runs / #successes
    rows = []
    for (lab, pm, f), g in s.groupby(["label", "pop_mult", "function_id"]):
        spent = np.where(g["reached_best"], g["first_hit_evals"], g["cap"]).sum()
        k = int(g["reached_best"].sum())
        rows.append(dict(label=lab, pop_mult=pm, function_id=f, fn_class=J.FN_CLASS[f], k=k, n=len(g),
                         ert=spent / k if k else np.nan, succ=k / len(g)))
    ert = pd.DataFrame(rows)
    save(ert, "e3_ert")
    # pop that minimises ERT per function; summary by class
    best = ert.dropna(subset=["ert"]).loc[lambda x: x.groupby(["label", "function_id"])["ert"].idxmin()]
    save(best, "e3_best_pop_per_function")
    cls = best.groupby(["label", "fn_class"]).agg(n_fn=("function_id", "count"),
                                                  median_best_pop=("pop_mult", "median"),
                                                  median_ert=("ert", "median")).reset_index()
    save(cls, "e3_best_pop_per_class")
    # log-log slope of ERT in pop (per config and class): ERT ~ pop^alpha, solved cells only
    rows = []
    for (lab, c), g in ert.dropna(subset=["ert"]).groupby(["label", "fn_class"]):
        gg = g.groupby("pop_mult")["ert"].median()
        if len(gg) >= 4:
            a = np.polyfit(np.log(gg.index.values.astype(float)), np.log(gg.values), 1)[0]
            rows.append(dict(label=lab, fn_class=c, alpha=a, n_pops=len(gg)))
    save(pd.DataFrame(rows), "e3_pop_exponent")
    return out


# ---------------------------------------------------------------------------------------- E8 instances
@section
def e8(d, **_):
    s = d[d["exps"].str.contains("E8")]
    fns = sorted(s["function_id"].unique())
    rows = []
    for (lab, inst), g in s.groupby(["label", "instance"]):
        fm = g.groupby("function_id")["reached_best"].mean()
        rows.append(dict(label=lab, instance=inst, succ=fm.mean(), n_fn=len(fm), n_runs=len(g)))
    save(pd.DataFrame(rows), "e8_instances")
    pf = s.groupby(["label", "instance", "function_id"])["reached_best"].mean().reset_index()
    save(pf, "e8_per_function")
    return pf

# ---------------------------------------------------------------------------------------- sanity vs old reports
OLD = os.path.join(_ROOT, "results", "pbo_scaffold_cross_strategy", "all_runs.csv")


@section
def sanity(d, **_):
    """G4: REF0/REF1 of this study against the older JT runs (same IOH instance, same fmax)."""
    o = pd.read_csv(OLD, low_memory=False)
    fm = d[d["instance"] == 1].groupby(["function_id", "dimension"])["fmax"].first().rename("fmax").reset_index()
    o = o.merge(fm, on=["function_id", "dimension"])
    o["reached"] = np.isclose(o["best_y"], o["fmax"])
    pairs = [("S0_Baseline", "jt_scaffold_sparse_gtest", "SG full noMPC trunc"),
             ("S1_Partial", "jt_scaffold_sparse_gtest", "SG part MPC por"),
             ("S1_Partial", "jt_scaffold_direct", "DIR part MPC por"),
             ("S1_Partial", "jt_scaffold_sparse_gtest", "SG part MPC por AL0"),
             ("S1_Partial", "jt_scaffold_direct", "DIR part MPC por AL0")]
    rows = []
    for strat, alg, lab in pairs:
        for dim in (16, 64, 100):
            for pm in (10, 50):
                oo = o[(o.strategy == strat) & (o.algorithm == alg) & (o.dimension == dim) & (o.pop_mult == pm)]
                nn = d[(d.label == lab) & (d.dimension == dim) & (d.pop_mult == pm) & (d["cap"] == 101 * d["pop"])
                       & (d.instance == 1)]
                if len(oo) == 0 or len(nn) == 0:
                    continue
                fn = sorted(set(oo.function_id) & set(nn.function_id))
                if len(fn) < 10:
                    continue
                a = oo[oo.function_id.isin(fn)].groupby("function_id")["reached"].mean()
                b = nn[nn.function_id.isin(fn)].groupby("function_id")["reached_best"].mean()
                diff = (b - a).values
                try:
                    pw = stats.wilcoxon(b.values, a.values).pvalue if not np.allclose(diff, 0) else 1.0
                except ValueError:
                    pw = 1.0
                rows.append(dict(config=lab, dimension=dim, pop_mult=pm, n_fn=len(fn), old=a.mean(), new=b.mean(),
                                 diff=b.mean() - a.mean(), mean_abs_fn_diff=float(np.abs(diff).mean()),
                                 wilcoxon_p=pw, old_runs=len(oo), new_runs=len(nn)))
    save(pd.DataFrame(rows), "sanity_old_vs_new")
    return pd.DataFrame(rows)

@section
def align(d, **_):
    """AL.1 (aligned rows, JTS default; all cluster 'part' results) vs AL.0 (legacy S1 sampling; local runs)."""
    o = pd.read_csv(OLD, low_memory=False)
    fm = d[d["instance"] == 1].groupby(["function_id", "dimension"])["fmax"].first().rename("fmax").reset_index()
    o = o.merge(fm, on=["function_id", "dimension"])
    o["reached"] = np.isclose(o["best_y"], o["fmax"])
    rows, pfs = [], []
    for lab0, lab1, alg in (("DIR part MPC por AL0", "DIR part MPC por", "jt_scaffold_direct"),
                            ("SG part MPC por AL0", "SG part MPC por", "jt_scaffold_sparse_gtest")):
        for dim in (16, 64, 100):
            a0 = d[(d.label == lab0) & (d.dimension == dim) & (d.instance == 1) & (d.pop_mult == 10)]
            a1 = d[(d.label == lab1) & (d.dimension == dim) & (d.instance == 1) & (d.pop_mult == 10)
                   & (d["cap"] == 101 * d["pop"])]
            ol = o[(o.strategy == "S1_Partial") & (o.algorithm == alg) & (o.dimension == dim) & (o.pop_mult == 10)]
            fns = sorted(set(a0.function_id) & set(a1.function_id))
            if len(fns) < 3:
                continue
            p0 = a0[a0.function_id.isin(fns)].groupby("function_id")["reached_best"].mean()
            p1 = a1[a1.function_id.isin(fns)].groupby("function_id")["reached_best"].mean()
            po = ol[ol.function_id.isin(fns)].groupby("function_id")["reached"].mean()
            diff = p0 - p1
            try:
                pw = stats.wilcoxon(p0.values, p1.values).pvalue if not np.allclose(diff, 0) else 1.0
            except ValueError:
                pw = 1.0
            rows.append(dict(learner=lab1.split()[0], dimension=dim, n_fn=len(fns), al0=p0.mean(), al1=p1.mean(),
                             old_S1=po.mean() if len(po) else np.nan, diff=diff.mean(), wilcoxon_p=pw,
                             al0_runs=len(a0[a0.function_id.isin(fns)]), al1_runs=len(a1[a1.function_id.isin(fns)])))
            for f in fns:
                pfs.append(dict(learner=lab1.split()[0], dimension=dim, function_id=f, al0=p0[f], al1=p1[f],
                                old_S1=po.get(f, np.nan)))
    save(pd.DataFrame(pfs), "align_per_function")
    out = pd.DataFrame(rows)
    save(out, "align_summary")
    return out


# ---------------------------------------------------------------------------------------- functions / classes / complementarity
@section
def functions(d, **_):
    s = d[d["exps"].str.contains("E7")]
    rows = []
    for (dim, cap_kind), g in s.assign(cap_kind=np.where(s["cap"] == 101 * s["pop"], "short", "long")).groupby(
            ["dimension", "cap_kind"]):
        pf = g.groupby(["label", "function_id"])["reached_best"].mean().unstack("label")
        ref0, ref1 = "SG full noMPC trunc", "SG part MPC por"
        pf["oracle(SG full, SG part)"] = pf[[ref0, ref1]].max(axis=1)
        for fid, r in pf.iterrows():
            r = r.to_dict()
            r.update(dimension=dim, cap_kind=cap_kind, function_id=fid, fn_class=J.FN_CLASS[fid])
            rows.append(r)
    out = pd.DataFrame(rows)
    save(out, "e7_function_matrix")
    summ = []
    for (dim, ck), g in out.groupby(["dimension", "cap_kind"]):
        base = g[["SG full noMPC trunc", "DIR part MPC por", "SG part MPC por"]]
        summ.append(dict(dimension=dim, cap_kind=ck, **base.mean().to_dict(),
                         oracle=g["oracle(SG full, SG part)"].mean(),
                         unsolved_by_all=int((base.max(axis=1) == 0).sum()),
                         unsolved_fns=",".join(str(int(x)) for x in g.loc[base.max(axis=1) == 0, "function_id"])))
    save(pd.DataFrame(summ), "e7_summary_oracle")
    return out


@section
def classes(d, **_):
    """success by function class and configuration, from the legacy-matched sweeps (D15)."""
    labs = {"SG full noMPC trunc": "full", "SG part MPC por": "part", "SG hyb(rho=0.5) MPC por": "hybrid",
            "DC part MPC por asc=0.1": "diagclean"}
    m = d["label"].isin(labs) & (d["cap"] == 101 * d["pop"]) & d["function_id"].isin(D15) & (d["instance"] == 1) \
        & d["dimension"].isin((64, 100)) & d["pop_mult"].isin((10, 50))
    s = d[m].assign(cfg=lambda x: x["label"].map(labs))
    s = s.drop_duplicates(["tag", "function_id", "dimension", "pop", "block", "run_idx"])
    pf = s.groupby(["dimension", "pop_mult", "cfg", "function_id"])["reached_best"].mean().reset_index()
    pf["fn_class"] = pf["function_id"].map(J.FN_CLASS)
    cl = pf.groupby(["dimension", "pop_mult", "cfg", "fn_class"]).agg(
        succ=("reached_best", "mean"), n_fn=("function_id", "nunique")).reset_index()
    save(cl, "classes")
    return cl


@section
def complementarity(d, **_):
    """fraction of the full/partial complementarity gap closed by each configuration (D15, legacy-matched)."""
    s = d[(d["cap"] == 101 * d["pop"]) & d["function_id"].isin(D15) & (d["instance"] == 1)
          & d["dimension"].isin((64, 100)) & d["pop_mult"].isin((10, 50))]
    rows = []
    for (dim, pm), g in s.groupby(["dimension", "pop_mult"]):
        pf = g.groupby(["label", "function_id"])["reached_best"].mean().unstack("label")
        if REF0L not in pf or REF1L not in pf:
            continue
        pf = pf.loc[[f for f in D15 if f in pf.index]]
        base = pf[[REF0L, REF1L]]
        oracle = base.max(axis=1).mean()
        best_single = base.mean().max()
        for c in pf.columns:
            v = pf[c].dropna()
            if len(v) < len(D15):
                continue
            rows.append(dict(dimension=dim, pop_mult=pm, label=c, succ=v.mean(), oracle=oracle,
                             best_single=best_single,
                             gap_closed=(v.mean() - best_single) / (oracle - best_single) if oracle - best_single >= 0.03 else np.nan,
                             beats_oracle_fns=int((pf[c] > base.max(axis=1)).sum())))
    out = pd.DataFrame(rows)
    save(out, "complementarity")
    return out


@section
def dynamics(d, **_):
    t = J.load_traces()
    t = t.merge(d[["tag", "function_id", "dimension", "pop", "cap", "instance", "block", "run_idx", "reached_best",
                   "label", "exps", "pop_mult"]], on=["tag", "function_id", "dimension", "pop", "cap", "instance",
                                                       "block", "run_idx"], how="inner")
    t = t[(t["cap"] == 101 * t["pop"]) & (t["instance"] == 1) & t["function_id"].isin(D15)]
    t["gen_best_frac"] = t["gen_best"] / t["gens"].clip(lower=1)
    g = t.groupby(["dimension", "pop_mult", "label"]).agg(
        runs=("reached_best", "size"), succ=("reached_best", "mean"), gens=("gens", "mean"),
        mpc_gen_frac=("mpc_gen_frac", "mean"), mpc_beats=("mpc_beats_best", "mean"),
        first_beat=("mpc_first_beat", lambda x: x[x >= 0].median() if (x >= 0).any() else np.nan),
        never_beat=("mpc_first_beat", lambda x: float((x < 0).mean())),
        gen_best_frac=("gen_best_frac", "mean"), k_last=("k_last", "mean"), k_max=("k_max", "mean"),
        rho_last=("rho_last", "mean")).reset_index()
    save(g, "dynamics")
    # MPC row beats the incumbent: success vs not
    rows = []
    for (dim, pm, lab), x in t[t["label"].isin([REF1L, "SG hyb(rho=0.5) MPC por", "DC part MPC por asc=0.1"])].groupby(
            ["dimension", "pop_mult", "label"]):
        for ok, y in x.groupby("reached_best"):
            rows.append(dict(dimension=dim, pop_mult=pm, label=lab, solved=bool(ok), runs=len(y),
                             mpc_gen_frac=y["mpc_gen_frac"].mean(), gen_best_frac=y["gen_best_frac"].mean()))
    save(pd.DataFrame(rows), "dynamics_solved")
    return g

# ---------------------------------------------------------------------------------------- legacy EDAs / acceptance
LEGACY_SEL = ("FP", "BZ", "RTS")


@section
def legacy(d, **_):
    """Legacy EDAs (10 200 evaluations; archived data) vs JTS success@10.2K (legacy-matched caps)."""
    lg = J.load_legacy()
    lg = lg[(lg["total_evals"] <= 10_200 + 1) & lg["dimension"].isin((16, 64, 100))]
    rows = []
    for dim in (16, 64, 100):
        L = lg[lg.dimension == dim]
        # best selection per algorithm (mean over functions), complete cells only (25 functions x 5 runs x >=1 seed)
        pf = L.groupby(["alg", "sel", "function_id"])["reached_best"].mean().reset_index()
        full = pf.groupby(["alg", "sel"])["function_id"].nunique()
        pf = pf.merge(full.rename("nfn").reset_index(), on=["alg", "sel"])
        pf = pf[pf.nfn == 25]
        r = pf.groupby(["alg", "sel"])["reached_best"].mean().reset_index().rename(columns={"reached_best": "succ"})
        best = r.sort_values("succ", ascending=False).groupby("alg").head(1)
        for _, x in best.iterrows():
            rows.append(dict(dimension=dim, source="legacy", name=x["alg"], sel=x["sel"], succ=x["succ"], n_fn=25))
    lab = {"SG full noMPC trunc": "JTS REF0 (SG full)", "SG part MPC por": "JTS REF1 (SG part, AL.1)",
           "DIR part MPC por": "JTS DIR part (AL.1)"}
    e7 = d[d["exps"].str.contains("E7") & (d["cap"] == 101 * d["pop"]) & d["label"].isin(lab)]
    for (dim, l), g in e7.groupby(["dimension", "label"]):
        pf = g.groupby("function_id")["reached_best"].mean()
        rows.append(dict(dimension=dim, source="JTS", name=lab[l], sel="-", succ=pf.mean(), n_fn=len(pf)))
        # success@10.2K among the same runs (first hit within the legacy budget)
        pb = g.assign(h=J.success_at(g, 10_200)).groupby("function_id")["h"].mean()
        rows.append(dict(dimension=dim, source="JTS@10.2K", name=lab[l], sel="-", succ=pb.mean(), n_fn=len(pb)))
    out = pd.DataFrame(rows)
    save(out.sort_values(["dimension", "succ"], ascending=[True, False]), "legacy_vs_jts")
    return out


@section
def acceptance(d, **_):
    """Phase 5 targets (ROADMAP_New_Algs.md) against every E7 configuration and the best E1b / E3 point."""
    e7 = d[d["exps"].str.contains("E7")]
    rows = []
    for (lab, dim, cap), g in e7.groupby(["label", "dimension", "cap"]):
        pf = g.groupby("function_id")["reached_best"].mean()
        row = dict(label=lab, dimension=dim, cap=cap, succ=pf.mean(), n_fn=len(pf))
        for B in BUDGETS:
            row[f"s@{B}"] = g.assign(h=J.success_at(g, B)).groupby("function_id")["h"].mean().mean()
        hard = {f: pf.get(f, np.nan) for f in (14, 17, 18)}
        row.update({f"f{f}": v for f, v in hard.items()})
        rows.append(row)
    out = pd.DataFrame(rows)
    save(out, "acceptance_e7")
    return out


@section
def evals_ratio(d, **_):
    """Median first-hit evaluations on cells (function, n) solved by both, config / REF1(DIR part, AL.1), E7 long cap."""
    e7 = d[d["exps"].str.contains("E7") & (d["cap"] > 101 * d["pop"]) & d["reached_best"]]
    cell = e7.groupby(["label", "dimension", "function_id"])["first_hit_evals"].agg(["median", "size"]).reset_index()
    ref = cell[cell.label == "DIR part MPC por"].rename(columns={"median": "ref"})[["dimension", "function_id", "ref"]]
    rows = []
    for lab, g in cell.groupby("label"):
        for dim, gg in g.groupby("dimension"):
            m = gg.merge(ref[ref.dimension == dim], on=["dimension", "function_id"])
            if len(m) == 0:
                continue
            rows.append(dict(label=lab, dimension=dim, n_cells=len(m), median_ratio=float((m["median"] / m["ref"]).median()),
                             geo_ratio=float(np.exp(np.log(m["median"] / m["ref"]).mean())),
                             frac_cells_le_half=float(((m["median"] / m["ref"]) <= 0.5).mean())))
    out = pd.DataFrame(rows)
    save(out, "evals_ratio")
    return out


@section
def e5base(d, **_):
    """E5: every G-test level against its own base (same sampler/MPC/replacement, default level 0.01), paired over D15
    functions; Holm over all comparisons of the family."""
    from scipy import stats
    pf = pd.read_csv(os.path.join(TAB, "e5_sweep_per_function.csv"))
    rows = []
    for (dim, pm), g in pf.groupby(["dimension", "pop_mult"]):
        M = g.pivot(index="function_id", columns="label", values="reached_best")
        for lab in M.columns:
            if " a=" not in lab:
                continue
            base = lab.split(" a=")[0]
            if base not in M.columns:
                continue
            diff = M[lab] - M[base]
            p = 1.0 if np.allclose(diff, 0) else stats.wilcoxon(M[lab], M[base]).pvalue
            rows.append(dict(dimension=dim, pop_mult=pm, base=base, label=lab, alpha=float(lab.split(" a=")[1]),
                             base_succ=M[base].mean(), succ=M[lab].mean(), diff=diff.mean(),
                             wins=int((diff > 0).sum()), losses=int((diff < 0).sum()), p=p))
    out = pd.DataFrame(rows)
    order = out["p"].sort_values()
    m = len(order)
    adj = pd.Series({i: min(1.0, v * (m - k)) for k, (i, v) in enumerate(order.items())}).cummax().clip(upper=1.0)
    out["holm"] = adj.reindex(out.index)
    save(out, "e5_within_base")
    return out



if __name__ == "__main__":
    want = sys.argv[1:] or list(SECTIONS)
    d = J.load_runs()
    for k in want:
        print("==", k)
        SECTIONS[k](d)
