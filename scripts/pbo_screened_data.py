"""
pbo_screened_data.py -- shared loading/labelling helpers of the screened-scaffold PBO report
(analyze_pbo_screened.py, make_pbo_screened_report.py).

Data: results/pbo_screened_report/all_runs.csv (built by scripts/analyze_pbo_jts.py from results/pbo_jts_all),
      results/pbo_scaffold_cross_strategy/all_runs.csv (earlier JT scaffolds, P3, LT-GOMEA at the same caps),
      results/pbo_screened_report/legacy_runs.csv (BN-EDAs / MN-FDA / Aff-EDA at 10.2K evaluations).

Success = reaching fmax of the (function, dimension) pair.  Unit of inference = the cell
(function, dimension, population multiplier): success averaged over its runs.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
from pateda.algorithms.jts import parse_tag  # noqa: E402
from jts_report_data import (FN_CLASS, FN_NAMES, wilson, boot_mean, friedman_holm)  # noqa: E402,F401

# PBO_ACCUM=1 switches every helper to the accumulate-then-freeze study (E11/E12, results/pbo_accum_report);
# the default is the screened-scaffold study (E9/E10, results/pbo_screened_report).
ACCUM = os.environ.get("PBO_ACCUM") == "1"
MAIN_EXP, ABL_EXP = ("E11", "E12") if ACCUM else ("E9", "E10")
REP = os.path.join(_ROOT, "results", "pbo_accum_report" if ACCUM else "pbo_screened_report")
SCREENED_REP = os.path.join(_ROOT, "results", "pbo_screened_report")
TAB = os.path.join(REP, "tables")
FIG = os.path.join(REP, "figures")
OLD_CROSS = os.path.join(_ROOT, "results", "pbo_scaffold_cross_strategy", "all_runs.csv")
JTS_ALL = os.path.join(_ROOT, "results", "pbo_jts_accum" if ACCUM else "pbo_jts_all")

ALL25 = list(range(1, 26))
D15 = [2, 3, 7, 11, 12, 14, 15, 16, 17, 18, 19, 22, 23, 24, 25]
BUDGETS = [2_000, 5_000, 10_200, 20_000, 50_000, 100_000, 200_000, 500_000]

SCREENER = {"rand": "Null", "gtest": "G-test", "minlink": "MinLink",
            "apsoft": "AP-Soft", "apmargin": "AP-Margin", "apknn": "AP-kNN"}
SCREENER_ORDER = ["Null", "G-test", "MinLink", "AP-Soft", "AP-Margin", "AP-kNN"]
FAMILY = {"Null": "screener", "G-test": "screener", "MinLink": "screener",
          "AP-Soft": "overlapping AP", "AP-Margin": "overlapping AP", "AP-kNN": "overlapping AP"}
PARAM_FIELDS = ("learner", "sampler", "rho", "full_at", "mpc", "replacement", "weighting", "sel", "init",
                "kmode", "k_div", "k_beta", "ties", "cs", "k_blocks", "k_gamma", "k_mean", "acc", "fix_at")


def parse_learner(name: str):
    """scr_<screener>_<form>[_fb][_bic]  ->  (screener, form, fb, bic); controls -> (name, '-', False, False)."""
    if not name.startswith("scr_"):
        return name, "-", False, False
    parts = name.split("_")
    return SCREENER[parts[1]], ("G" if parts[2] == "graph" else "K"), "fb" in parts[3:], "bic" in parts[3:]


def tag_fields(tag: str) -> dict:
    c = parse_tag(tag)
    d = {f: getattr(c, f) for f in PARAM_FIELDS}
    scr, form, fb, bic = parse_learner(c.learner)
    d.update(screener=scr, form=form, fb=fb, bic=bic)
    d["variant"] = "A" if c.sel >= 1.0 else "B"
    return d


def short_label(tag: str) -> str:
    f = tag_fields(tag)
    if f["screener"] in ("direct", "sparse_gtest"):
        base = {"direct": "DIR", "sparse_gtest": "SG"}[f["screener"]]
    else:
        # in the accumulate-then-freeze study no learner has the MPC-feedback freeze, so "noFB" is not informative
        base = f"{f['screener']}-{f['form']}" + ("" if (f["fb"] or ACCUM) else " noFB") + (" BIC" if f["bic"] else "")
    return f"{base} {f['variant']}"


def load_new(exps=None) -> pd.DataFrame:
    exps = exps or (MAIN_EXP, ABL_EXP)
    d = pd.read_csv(os.path.join(REP, "all_runs.csv"), low_memory=False)
    d = d[d["exps"].isin(exps)].copy()
    tf = {t: tag_fields(t) for t in d["tag"].unique()}
    for k in next(iter(tf.values())):
        d[k] = d["tag"].map(lambda t: tf[t][k])
    d["label"] = d["tag"].map(short_label)
    d["fn_class"] = d["function_id"].map(FN_CLASS)
    d["succ"] = d["reached_best"].astype(float)
    d["norm_y"] = d["best_y"] / d["fmax"]
    return d


def fmax_map() -> pd.Series:
    d = pd.read_csv(os.path.join(REP, "all_runs.csv"), usecols=["function_id", "dimension", "instance", "fmax"])
    d = d[d["instance"] == 1].drop_duplicates(["function_id", "dimension"])
    return d.set_index(["function_id", "dimension"])["fmax"]


def load_cross() -> pd.DataFrame:
    """Earlier JT-scaffold strategies + P3 + LT-GOMEA (cap = 101 x pop), success re-based on the common fmax."""
    c = pd.read_csv(OLD_CROSS, low_memory=False)
    fm = fmax_map()
    c["fmax"] = [fm.get((f, d), np.nan) for f, d in zip(c["function_id"], c["dimension"])]
    c["succ"] = np.isclose(c["best_y"], c["fmax"]).astype(float)
    c["name"] = c["algorithm"] + "|" + c["strategy"].str.split("_").str[0]
    return c


def load_legacy() -> pd.DataFrame:
    l = pd.read_csv(os.path.join(REP, "legacy_runs.csv"), low_memory=False)
    l["succ"] = l["reached_best"].astype(float)
    return l


def cells(d: pd.DataFrame, key: str = "label") -> pd.DataFrame:
    """success matrix: rows = (function, dimension, pop_mult), columns = key."""
    g = d.groupby(["function_id", "dimension", "pop_mult", key])["succ"].mean().unstack(key)
    return g


def regime_mean(d: pd.DataFrame, key: str = "label") -> pd.DataFrame:
    """mean cell success per (dimension, pop_mult) and key."""
    c = cells(d, key)
    return c.groupby(level=["dimension", "pop_mult"]).mean()


def paired(a: pd.Series, b: pd.Series):
    """mean difference a-b over matched cells and two-sided Wilcoxon p."""
    from scipy import stats
    m = pd.concat([a, b], axis=1).dropna()
    if len(m) < 3:
        return np.nan, np.nan, len(m)
    diff = m.iloc[:, 0] - m.iloc[:, 1]
    if np.allclose(diff, 0):
        return 0.0, 1.0, len(m)
    try:
        p = stats.wilcoxon(m.iloc[:, 0], m.iloc[:, 1]).pvalue
    except ValueError:
        p = 1.0
    return float(diff.mean()), float(p), len(m)


def holm(pvals: dict) -> dict:
    s = pd.Series(pvals).sort_values()
    m = len(s)
    adj = pd.Series({k: min(1.0, v * (m - i)) for i, (k, v) in enumerate(s.items())}).cummax().clip(upper=1.0)
    return adj.to_dict()


def bootstrap_diff(a: pd.Series, b: pd.Series, n_boot=4000, seed=0):
    m = pd.concat([a, b], axis=1).dropna()
    diff = (m.iloc[:, 0] - m.iloc[:, 1]).values
    if len(diff) == 0:
        return (np.nan, np.nan)
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(diff), (n_boot, len(diff)))
    mm = diff[idx].mean(axis=1)
    return float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))


def ert(d: pd.DataFrame):
    """expected running time: total evaluations (failures charged in full) / number of successes."""
    s = d["succ"].sum()
    if s == 0:
        return np.nan
    ev = np.where(d["succ"] > 0, d["first_hit_evals"], d["total_evals"])
    return float(np.nansum(ev) / s)


def success_at(d: pd.DataFrame, budget: int) -> pd.Series:
    return ((d["succ"] > 0) & (d["first_hit_evals"] <= budget)).astype(float)


def tname(name: str) -> str:
    """Tables of the E9/E10 code are named e9_*/e10_*/dynamics_e9; in the accumulate-then-freeze study they are
    e11_*/e12_*/dynamics_e11."""
    if ACCUM:
        for old, new in (("e9_", "e11_"), ("e10_", "e12_"), ("dynamics_e9", "dynamics_e11")):
            if name.startswith(old):
                return new + name[len(old):]
    return name


BEST_SCREENED = f"best screened ({MAIN_EXP})"
