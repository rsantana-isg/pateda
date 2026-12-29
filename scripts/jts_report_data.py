"""
jts_report_data.py -- shared loading and metric helpers of the JTS report
(analyze_pbo_jts_stats.py, make_pbo_jts_report.py).

Success = reaching fmax of the (function, dimension) pair (see analyze_pbo_jts.py).
Unit of analysis for rankings and tests: the (function) cell -- success averaged over the runs of a cell --
so that every function weighs the same and runs are never treated as independent function samples.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(_ROOT, "results", "pbo_jts_report")
TAB = os.path.join(REP, "tables")
FIG = os.path.join(REP, "figures")

D15 = [2, 3, 7, 11, 12, 14, 15, 16, 17, 18, 19, 22, 23, 24, 25]
EASY5 = [1, 4, 6, 13, 21]
ALL25 = list(range(1, 26))
BUDGETS = [2_000, 5_000, 10_200, 20_000, 50_000, 100_000, 200_000, 500_000]

FN_NAMES = {1: "OneMax", 2: "LeadingOnes", 3: "Linear", 4: "OneMaxDummy1", 5: "OneMaxDummy2",
            6: "OneMaxNeutrality", 7: "OneMaxEpistasis", 8: "OneMaxRuggedness1", 9: "OneMaxRuggedness2",
            10: "OneMaxRuggedness3", 11: "LeadingOnesDummy1", 12: "LeadingOnesDummy2",
            13: "LeadingOnesNeutrality", 14: "LeadingOnesEpistasis", 15: "LeadingOnesRuggedness1",
            16: "LeadingOnesRuggedness2", 17: "LeadingOnesRuggedness3", 18: "LABS", 19: "IsingRing",
            20: "IsingTorus", 21: "IsingTriangular", 22: "MIS", 23: "NQueens", 24: "ConcatenatedTrap",
            25: "LeadingOnesTrailingZeros"}

# function-property classes used by the attribution analysis (4.4.1); documented in the report
FN_CLASS = {1: "onemax-like", 4: "onemax-like", 5: "onemax-like", 6: "onemax-like", 21: "ising/graph",
            8: "rugged", 9: "rugged", 10: "rugged", 20: "ising/graph",
            2: "leadingones-like", 3: "linear", 11: "leadingones-like", 12: "leadingones-like",
            13: "leadingones-like", 25: "leadingones-like",
            7: "epistatic", 14: "epistatic", 15: "rugged", 16: "rugged", 17: "rugged",
            18: "labs", 19: "ising/graph", 22: "ising/graph", 23: "constraint", 24: "deceptive-trap"}

LEARNER_ABBR = {"sparse_gtest": "SG", "nmi": "NMI", "direct": "DIR", "diag_clean": "DC", "accumnmi_gtest": "AN"}


def load_runs(low=True):
    d = pd.read_csv(os.path.join(REP, "all_runs.csv"), low_memory=False)
    d["fn_class"] = d["function_id"].map(FN_CLASS)
    d["label"] = d["tag"].map(label)
    return d


def load_traces():
    return pd.read_csv(os.path.join(REP, "trace_runs.csv"), low_memory=False)


def load_legacy():
    return pd.read_csv(os.path.join(REP, "legacy_runs.csv"), low_memory=False)


def label(tag: str) -> str:
    """Compact, readable name of a JTS tag."""
    from pateda.algorithms.jts import parse_tag
    c = parse_tag(tag)
    s = {"full": "full", "part": "part", "hyb": "hyb"}[c.sampler]
    if c.sampler in ("part", "hyb") and str(c.k_blocks) != "1":
        s += f"(k={c.k_blocks})"
    if c.sampler == "hyb":
        s += f"(rho={c.rho:g}" + (f",{c.rho_sched}{c.rho_g}" if c.rho_sched != "fixed" else "") + ")"
    m = {"none": "noMPC", "single": "MPC"}.get(c.mpc, c.mpc)
    out = f"{LEARNER_ABBR.get(c.learner, c.learner)} {s} {m} {c.replacement}"
    if c.g_alpha != 0.01:
        out += f" a={c.g_alpha:g}"
    if c.weighting != "prop":
        out += f" {c.weighting}"
    if c.tw_k is not None and c.tw_k != 8:
        out += f" tw={c.tw_k}"
    if c.restart and c.restart != "none":
        out += f" rst={c.restart}"
    if c.order_prior:
        out += f" op={c.order_prior}"
    if c.learner == "diag_clean":
        out += f" asc={c.ascent:g}"
    if c.align != 1:
        out += f" AL{c.align}"
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def cell_table(d, by=("tag", "dimension", "pop", "cap", "instance")):
    """success per (config, function): mean over the runs of the function, plus run counts."""
    g = d.groupby(list(by) + ["function_id"])
    t = g["reached_best"].agg(succ="mean", k="sum", n="count").reset_index()
    return t


def config_summary(d, by=("tag", "dimension", "pop", "cap", "instance")):
    """per config: mean over functions of cell success, pooled Wilson CI, function count."""
    t = cell_table(d, by)
    rows = []
    for key, g in t.groupby(list(by)):
        lo, hi = wilson(g["k"].sum(), g["n"].sum())
        rows.append(dict(zip(by, key), succ=g["succ"].mean(), lo=lo, hi=hi, n_fn=len(g), n_runs=int(g["n"].sum())))
    return pd.DataFrame(rows)


def success_at(d, B):
    """indicator of 'solved with first hit <= B' per run (failures and later hits are 0)."""
    return (d["reached_best"] & (d["first_hit_evals"] <= B)).astype(float)


def boot_mean(vals, n_boot=2000, seed=0):
    """percentile bootstrap CI of the mean of per-function values."""
    v = np.asarray(vals, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (np.nan, np.nan)
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(v), (n_boot, len(v)))
    m = v[idx].mean(axis=1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def friedman_holm(M, ref=None):
    """M: DataFrame functions x configs (cell success).  Friedman test p-value, mean ranks and
    Holm-corrected paired Wilcoxon p-values of every config against `ref` (or all vs best)."""
    M = M.dropna()
    if M.shape[0] < 3 or M.shape[1] < 3:
        return np.nan, pd.Series(dtype=float), pd.Series(dtype=float)
    try:
        p = stats.friedmanchisquare(*[M[c].values for c in M.columns]).pvalue
    except ValueError:
        p = np.nan
    ranks = M.rank(axis=1, ascending=False).mean()
    ref = ref if ref in M.columns else ranks.idxmin()
    pv = {}
    for c in M.columns:
        if c == ref:
            continue
        diff = M[c].values - M[ref].values
        if np.allclose(diff, 0):
            pv[c] = 1.0
        else:
            try:
                pv[c] = stats.wilcoxon(M[c].values, M[ref].values).pvalue
            except ValueError:
                pv[c] = 1.0
    s = pd.Series(pv).sort_values()
    m = len(s)
    adj = pd.Series({k: min(1.0, v * (m - i)) for i, (k, v) in enumerate(s.items())})
    adj = adj.cummax().clip(upper=1.0)
    return p, ranks, adj.rename(ref)
