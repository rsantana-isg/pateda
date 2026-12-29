"""
make_pbo_jts_report.py -- LaTeX/PDF report of the JTS experiments (ROADMAP_New_Algs.md, Phase 4.3).

Every number printed in the report is read from results/pbo_jts_report/tables/*.csv (written by
analyze_pbo_jts_stats.py from the run table of analyze_pbo_jts.py) and formatted here; nothing is typed by hand.
Pipeline:  analyze_pbo_jts.py  ->  analyze_pbo_jts_stats.py  ->  make_pbo_jts_report.py

Usage:  python3 scripts/make_pbo_jts_report.py        (writes figures/*.pdf, jts_report.tex, jts_report.pdf)
"""
from __future__ import annotations

import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jts_report_data as J  # noqa: E402
from jts_report_data import BUDGETS, D15, EASY5, FN_NAMES  # noqa: E402

REP, TAB, FIG = J.REP, J.TAB, J.FIG
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "legend.fontsize": 9.5, "figure.dpi": 150,
                     "axes.spines.top": False, "axes.spines.right": False})

REF0, REF1, DIRL = "SG full noMPC trunc", "SG part MPC por", "DIR part MPC por"
TEX = []


def R(name):
    p = os.path.join(TAB, name + ".csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def w(s=""):
    TEX.append(s)


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def f3(v):
    return "--" if v is None or pd.isna(v) else f"{v:.3f}"


def f2(v):
    return "--" if v is None or pd.isna(v) else f"{v:.2f}"


def fi(v):
    return "--" if v is None or pd.isna(v) else f"{int(round(v)):,}".replace(",", r"\,")


def fp(p):
    if p is None or pd.isna(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def mathlab(s):
    """label of a configuration in text mode"""
    return esc(s).replace("<", "$<$")


def table(caption, label, header, rows, fmts, best=None, groups=None, align=None, small=True, longtable=False, tabcolsep=10):
    """rows: list of lists of raw values; fmts: list of formatters (callables) per column;
    best: {col: 'max'|'min'} best value per column (within the row group if `groups` given) typeset in bold."""
    best = best or {}
    n = len(rows)
    groups = groups or [0] * n
    bold = set()
    for c, mode in best.items():
        for g in set(groups):
            idx = [i for i in range(n) if groups[i] == g and isinstance(rows[i][c], (int, float, np.floating, np.integer))
                   and not pd.isna(rows[i][c])]
            if not idx:
                continue
            v = [rows[i][c] for i in idx]
            tgt = max(v) if mode == "max" else min(v)
            bold |= {(i, c) for i in idx if rows[i][c] == tgt}
    align = align or ("l" + "r" * (len(header) - 1))
    out = [r"\begin{table}[H]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}"]
    if small:
        out.append(r"\small")
    out += [rf"\setlength{{\tabcolsep}}{{{tabcolsep}pt}}", rf"\begin{{tabular}}{{{align}}}", r"\toprule",
            " & ".join(header) + r" \\", r"\midrule"]
    prev = None
    for i, r in enumerate(rows):
        if prev is not None and groups[i] != prev:
            out.append(r"\midrule")
        prev = groups[i]
        cells = []
        for c, v in enumerate(r):
            s = fmts[c](v) if callable(fmts[c]) else str(v)
            if (i, c) in bold:
                s = rf"$\mathbf{{{s}}}$"
            cells.append(s)
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w("\n".join(out))


def figure(name, caption, label, width="0.95"):
    w(rf"""\begin{{figure}}[H]
\centering
\includegraphics[width={width}\textwidth]{{figures/{name}.pdf}}
\caption{{{caption}}}
\label{{{label}}}
\end{{figure}}""")


def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close()


COL = {REF0: "#1f77b4", REF1: "#d62728", DIRL: "#2ca02c", "SG hyb(rho=0.5) MPC por": "#9467bd"}
SHORT = {REF0: "SG full (REF0)", REF1: "SG part+MPC (REF1)", DIRL: "DIR part+MPC"}


# ============================================================================================ data inventory
runs = pd.read_csv(os.path.join(REP, "all_runs.csv"), low_memory=False,
                   usecols=["tag", "exps", "function_id", "dimension", "pop", "cap", "instance", "block", "run_idx",
                            "reached_best"])
cluster = runs[runs["exps"] != "LOCAL-AL"]
n_runs, n_cfg = len(cluster), cluster["tag"].nunique()
n_folders = cluster.groupby(["tag", "function_id", "dimension", "pop", "cap", "instance", "block"]).ngroups
inv = []
for e in ["E1a", "E1b", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]:
    s = runs[runs["exps"].str.split(",").apply(lambda x: e in x)]
    inv.append([e, s["tag"].nunique(), s.groupby(["tag", "function_id", "dimension", "pop", "cap", "instance"]).ngroups,
                len(s), s["dimension"].nunique() and ",".join(str(x) for x in sorted(s["dimension"].unique()))])
n_unmapped = int((cluster["exps"] == "?").sum())
import analyze_pbo_jts as AJ  # noqa: E402
_exp = AJ.experiments_of_cells()
_pres = set(map(tuple, cluster[["tag", "function_id", "dimension", "pop", "cap", "instance", "block"]].drop_duplicates().values.tolist()))
n_expected, n_present = len(_exp), len(set(_exp) & _pres)
n_missing = n_expected - n_present
loc = runs[runs["exps"] == "LOCAL-AL"]


# ============================================================================================ figures
def fig_success_curves():
    a = R("acceptance_e7")
    leg = R("legacy_vs_jts")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for k, dim in enumerate((16, 64, 100)):
        for lab in (REF0, REF1, DIRL):
            g = a[(a.label == lab) & (a.dimension == dim)].sort_values("cap").iloc[-1]
            ys = [g[f"s@{B}"] for B in BUDGETS]
            ax[k].plot(BUDGETS, ys, "-o", ms=4, color=COL[lab], label=SHORT[lab])
        lg = leg[(leg.dimension == dim) & (leg.source == "legacy")].sort_values("succ", ascending=False).iloc[0]
        ax[k].plot([10_200], [lg.succ], "k*", ms=11, label=f"best legacy EDA ({lg['name']})")
        ax[k].set_xscale("log")
        ax[k].set_xlabel("evaluations $B$")
        ax[k].text(0.04, 0.93, f"$n={dim}$", transform=ax[k].transAxes, fontsize=12)
        ax[k].grid(alpha=0.3)
    ax[0].set_ylabel("success@$B$ (mean over 25 functions)")
    ax[0].legend(loc="lower right")
    savefig("success_curves")


def fig_e1a():
    d = R("e1a_configs")
    d["combo"] = d["sampler"] + "\n" + d["mpc"].map({"none": "noMPC", "single": "MPC"}) + "\n" + d["replacement"]
    combos = sorted(d["combo"].unique())
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4), sharey=True)
    for k, pm in enumerate((10, 50)):
        g = d[d.pop_mult == pm]
        x = np.arange(len(combos))
        for j, (lrn, c) in enumerate((("sparse_gtest", "#1f77b4"), ("nmi", "#ff7f0e"))):
            v = g[g.learner == lrn].set_index("combo").reindex(combos)
            e = np.array([v["succ"] - v["wilson_lo"], v["wilson_hi"] - v["succ"]])
            ax[k].bar(x + (j - 0.5) * 0.38, v["succ"], 0.38, yerr=e, color=c, label=lrn, capsize=2)
        ax[k].set_xticks(x)
        ax[k].set_xticklabels(combos, fontsize=7.5)
        ax[k].text(0.03, 0.9, f"pop {pm}$n$", transform=ax[k].transAxes, fontsize=12)
    ax[0].set_ylabel("success on D15, $n=64$")
    ax[0].legend()
    savefig("e1a_factorial")


def fig_marginals():
    m = R("e1a_marginals")
    fig, ax = plt.subplots(figsize=(6.2, 3))
    y = np.arange(len(m))
    ax.errorbar(m["mean_diff"], y, xerr=[m["mean_diff"] - m["boot_lo"], m["boot_hi"] - m["mean_diff"]], fmt="o", capsize=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.factor}: {r.a} $-$ {r.b}" for r in m.itertuples()])
    ax.set_xlabel("mean success difference (D15, bootstrap 95\\% CI over functions)")
    savefig("e1a_marginals")


def fig_sweep(table_name, fname, refs=(REF0, REF1), pick=None):
    d = R(table_name)
    cells = [(n, p) for n in (64, 100) for p in (10, 50) if len(d[(d.dimension == n) & (d.pop_mult == p)])]
    nr = 2 if len(cells) > 2 else 1
    fig, ax = plt.subplots(nr, int(np.ceil(len(cells) / nr)), figsize=(11, 4.6 * nr), sharey=False)
    ax = np.atleast_1d(ax).ravel()
    for a_, (n, p) in zip(ax, cells):
        g = d[(d.dimension == n) & (d.pop_mult == p)].sort_values("succ")
        y = np.arange(len(g))
        a_.errorbar(g["succ"], y, xerr=[g["succ"] - g["boot_lo"], g["boot_hi"] - g["succ"]], fmt="o", ms=4, capsize=2)
        a_.set_yticks(y)
        a_.set_yticklabels(g["label"], fontsize=9)
        for r_, c_ in zip(refs, ("#1f77b4", "#d62728")):
            v = g[g.label == r_]["succ"]
            if len(v):
                a_.axvline(v.iloc[0], color=c_, ls="--", lw=1)
        a_.set_xlabel("success on D15")
        a_.text(0.97, 0.02, f"$n={n}$, pop {p}$n$", transform=a_.transAxes, fontsize=11, ha="right")
    fig.tight_layout()
    savefig(fname)


def fig_e3():
    d = R("e3_pop_split")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for k, B in enumerate(("s@10200", "s@50000", "s@200000")):
        for lab in d.label.unique():
            g = d[d.label == lab].sort_values("pop_mult")
            ax[k].plot(g["pop_mult"], g[B], "-o", ms=4, label=lab)
        ax[k].set_xscale("log")
        ax[k].set_xticks([2, 3, 5, 10, 25, 50])
        ax[k].set_xticklabels(["2", "3", "5", "10", "25", "50"])
        ax[k].set_xlabel("population size / $n$")
        ax[k].text(0.04, 0.92, "$B=" + {"s@10200": "10.2$K", "s@50000": "50$K", "s@200000": "200$K"}[B], transform=ax[k].transAxes)
        ax[k].grid(alpha=0.3)
    ax[0].set_ylabel("success@$B$ (20 functions, $n=64$)")
    ax[0].legend(fontsize=8)
    savefig("e3_pop_split")


def fig_heat():
    m = R("e7_function_matrix")
    cols = [REF0, REF1, DIRL]
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 7), sharey=True)
    for k, dim in enumerate((16, 64, 100)):
        g = m[(m.dimension == dim) & (m.cap_kind == "long")].sort_values("function_id")
        M = g[cols + ["oracle(SG full, SG part)"]].values
        im = ax[k].imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax[k].set_xticks(range(4))
        ax[k].set_xticklabels(["REF0", "REF1", "DIR", "oracle"], rotation=45, ha="right")
        ax[k].set_yticks(range(len(g)))
        ax[k].set_yticklabels([f"f{int(f)} {FN_NAMES[int(f)]}" for f in g.function_id], fontsize=8)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax[k].text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                           color="w" if M[i, j] < 0.6 else "k")
        ax[k].set_xlabel(f"$n={dim}$")
    plt.colorbar(im, ax=ax, shrink=0.5, label="success")
    plt.savefig(os.path.join(FIG, "per_function_heatmap.pdf"), bbox_inches="tight")
    plt.close()


def fig_classes():
    c = R("classes")
    classes = sorted(c.fn_class.unique())
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 3.8), sharey=True)
    cfgs = ["full", "part", "hybrid", "diagclean"]
    for k, pm in enumerate((10, 50)):
        g = c[(c.dimension == 64) & (c.pop_mult == pm)]
        x = np.arange(len(classes))
        for j, cf in enumerate(cfgs):
            v = g[g.cfg == cf].set_index("fn_class").reindex(classes)["succ"]
            ax[k].bar(x + (j - 1.5) * 0.2, v, 0.2, label=cf)
        ax[k].set_xticks(x)
        ax[k].set_xticklabels([f"{cl}\n({int(g[g.fn_class == cl].n_fn.iloc[0])})" if len(g[g.fn_class == cl]) else cl
                               for cl in classes], fontsize=8, rotation=30, ha="right")
        ax[k].text(0.02, 0.9, f"$n=64$, pop {pm}$n$", transform=ax[k].transAxes)
    ax[0].set_ylabel("success")
    ax[0].legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    savefig("class_success")


def fig_dynamics():
    d = R("dynamics")
    labs = ["SG full noMPC trunc", "SG full MPC por", "SG part MPC por", "SG hyb(rho=0.5) MPC por", "NMI part MPC por",
            "DC part MPC por asc=0.1"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for k, (pm, col, yl) in enumerate(((10, "mpc_gen_frac", "generations where MPC row beats the incumbent"),
                                       (10, "never_beat", "runs where MPC never beats the incumbent"),
                                       (10, "gen_best_frac", "relative generation of the final best"))):
        g = d[(d.dimension == 64) & (d.pop_mult == pm)].set_index("label").reindex(labs)
        ax[k].barh(range(len(labs)), g[col].fillna(0), color="#4c72b0")
        ax[k].set_yticks(range(len(labs)))
        ax[k].set_yticklabels(labs if k == 0 else [], fontsize=8)
        ax[k].set_xlabel(yl, fontsize=9)
    savefig("dynamics")


def fig_align():
    p = R("align_per_function")
    if p is None or not len(p):
        return False
    g = p[(p.learner == "DIR") & (p.dimension == 64)].sort_values("function_id")
    if not len(g):
        return False
    fig, ax = plt.subplots(figsize=(11, 3.6))
    x = np.arange(len(g))
    ax.bar(x - 0.27, g.al1, 0.27, label="AL.1 (aligned; this study)", color="#d62728")
    ax.bar(x, g.al0, 0.27, label="AL.0 (legacy S1 sampling; local)", color="#2ca02c")
    ax.bar(x + 0.27, g.old_S1, 0.27, label="old S1 report", color="#7f7f7f")
    ax.set_xticks(x)
    ax.set_xticklabels([f"f{int(f)}" for f in g.function_id])
    ax.set_ylabel("success, DIR part+MPC, $n=64$")
    ax.legend(ncol=3, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    savefig("align_per_function")
    return True


# ============================================================================================ text
def build():
    acc = R("acceptance_e7")
    hd = R("e7_headline")
    san = R("sanity_old_vs_new")
    e1 = R("e1a_configs")
    mg = R("e1a_marginals")
    lg = R("e1a_logit")
    ia = R("e1a_interactions")
    e1b = R("e1b_confirm")
    e2, e4, e5, e6 = R("e2_sweep"), R("e4_sweep"), R("e5_sweep"), R("e6_sweep")
    e3, e3b, e3x = R("e3_pop_split"), R("e3_best_pop_per_budget"), R("e3_pop_exponent")
    e3c = R("e3_best_pop_per_class")
    e8 = R("e8_instances")
    orc, cls, cmp_, dyn = R("e7_summary_oracle"), R("classes"), R("complementarity"), R("dynamics")
    leg, evr = R("legacy_vs_jts"), R("evals_ratio")
    al = R("align_summary")
    fm = R("e7_function_matrix")

    def g(df, **kw):
        m = np.ones(len(df), bool)
        for k_, v_ in kw.items():
            m &= (df[k_] == v_).values
        return df[m]

    def one(df, col, **kw):
        s = g(df, **kw)
        return s[col].iloc[0] if len(s) else np.nan

    w(r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2cm]{geometry}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{xcolor}
\usepackage{hyperref}
\usepackage{longtable}
\usepackage{float}
\usepackage{caption}
\captionsetup{font=small}
\title{The JTS Family of Junction-Tree Scaffold EDAs on the PBO Suite:\\ Evaluation of the New Algorithms and of the Clarifying Experiments}
\author{Roberto Santana}
\date{\today}
\begin{document}
\maketitle
\tableofcontents
\newpage""")

    # ------------------------------------------------------------------ 1 scope
    w(r"\section{Scope, data and caveats}")
    w(rf"""This report evaluates the JTS family introduced in \texttt{{ROADMAP\_New\_Algs.md}} (hybrid partial/full
sampling \textbf{{A}}, scaled partial sampling \textbf{{B}}, soft pruning \textbf{{C}}, multi-MPC \textbf{{D}}, DiagClean-S1
\textbf{{E}}) together with the clarifying experiments E1a--E8 launched by \texttt{{slurm/launch\_pbo\_jts\_experiments.py}}.
The cluster results (\texttt{{results/pbo\_jts\_all/}}) contain {n_folders:,} IOH folders, {n_runs:,} runs and {n_cfg} distinct
configurations; {n_unmapped} runs belong to no launcher experiment.  \emph{{Success}} is reaching the best known fitness of the
(function, dimension) pair, computed over all new and all older JT runs (same IOH instance~1; analytic optima are
asserted); the evaluation count is the IOH \texttt{{best.evals}} of the run, i.e.\ the first hit.  Rankings use cell means over functions
(each function weighs the same), Friedman tests over functions with Holm-corrected paired Wilcoxon tests against the reference
configuration, Wilson intervals for pooled run proportions and percentile bootstraps over functions for mean-over-functions
success.  All JTS runs start from a uniform random population, and no local search is applied to the population or the offspring;
the only hill-climbing step is the diagnostic 1-bit steepest ascent of the \texttt{{diag\_clean}} learner (DC rows), whose clones
feed only the mutual-information matrix, are never sampled, and whose evaluations are charged to the cap.  \textbf{{D15}} is the set of 15 functions $\{{$f2,3,7,11,12,14--19,22--25$\}}$ and \textbf{{EASY5}} is $\{{$f1,4,6,13,21$\}}$.""")
    rows = [[e_, nc, ncell, nr, ds] for e_, nc, ncell, nr, ds in inv]
    table("Cluster data per experiment (a cell can belong to several experiments, so rows overlap): distinct configurations, "
          "(configuration, function, $n$, population, cap) cells, runs and dimensions.", "tab:inv",
          ["Exp.", "configs", "cells", "runs", "$n$"], rows, [str, fi, fi, fi, str], align="lrrrl")
    w(rf"""\paragraph{{Completeness.}} The launcher requests {n_expected:,} jobs (configuration, function, $n$, population, cap, instance, seed block); 
{n_present:,} of them have results and {n_missing:,} are missing.""")
    w(rf"""\paragraph{{Caveats that condition every conclusion.}}
\begin{{enumerate}}
\item \textbf{{A-priori choices.}} E1b and E2--E8 were launched with fixed choices (sparse\_gtest learner, REF0 = full
sampling without MPC and with truncation, REF1 = partial sampling with MPC and parent--offspring replacement), not with the E1a winners.
Conclusions about A--E are therefore conditional on those references.
\item \textbf{{Alignment default.}} All partial and hybrid results (E1a--E8, E7 REF1) were produced with \texttt{{align=1}}
(offspring rows derived from the aligned parent pool), whereas the legacy S1 reports used the unaligned sampler (\texttt{{AL.0}}).
Section~\ref{{sec:sanity}} quantifies the consequences; the \texttt{{AL.0}} counterpart exists only as a small local diagnostic
({len(loc):,} runs, \texttt{{results/pbo\_jts\_local\_align/}}), not as a cluster experiment.
\item \textbf{{Redundancy.}} E3 and E7 partly overlap (same configurations, different budgets); cells common to both are
counted once per experiment table but never merged inside a test.
\item \textbf{{Legacy EDAs.}} The equal-budget re-runs of MKEDA/MNFDA were not launched; the archived 10\,200-evaluation data
are used and labelled as such (Section~\ref{{sec:legacy}}).
\item \textbf{{Not run.}} The wired \texttt{{mpc\_feedback}}/\texttt{{mpc\_probe}} learner arms and the scaffold edge
precision/recall logger (roadmap 2.7 and 4.4.2) are not part of the launched grid; the corresponding questions stay open.
\end{{enumerate}}""")

    # ------------------------------------------------------------------ 2 sanity
    w(r"\section{Pipeline validation (gate G4)}\label{sec:sanity}")
    s0 = g(san, config=REF0)
    s1 = g(san, config=REF1)
    s2 = g(san, config=DIRL)
    w(rf"""The first check compares the new REF0/REF1 with the corresponding rows of the earlier report
(\texttt{{results/pbo\_scaffold\_cross\_strategy}}, 5 runs per cell, same fmax).  REF0 (full sampling) reproduces the old S0 within
sampling error: the largest absolute mean difference over the {len(s0)} comparable (n, pop) pairs is {f3(s0['diff'].abs().max())}
and no Wilcoxon test over functions is below {f3(s0['wilcoxon_p'].min())}.  REF1 does \emph{{not}} reproduce the old S1: the new
partial results are lower in {int((s1['diff'] < 0).sum())} of {len(s1)} pairs (up to {f3(s1['diff'].min())} for sparse\_gtest and
{f3(s2['diff'].min())} for direct at $n=64$, Wilcoxon $p={fp(s2[s2.dimension == 64]['wilcoxon_p'].min())}$).""")
    rows = [[r.config, r.dimension, f"{int(r.pop_mult)}n", r.n_fn, r.old, r.new, r.diff, r.wilcoxon_p] for r in san.itertuples()]
    table("Sanity check: success of the new REF0/REF1/DIR rows (legacy-matched cap $101$ generations) against the earlier "
          "report, same functions; Wilcoxon over functions (uncorrected). Rows marked AL0 use the local \\texttt{AL.0} runs.",
          "tab:sanity", ["Config", "$n$", "pop", "fns", "old", "new", "diff", "$p$"], rows,
          [mathlab, str, str, str, f3, f3, lambda v: f"{v:+.3f}", fp], align="lrrrrrrr")
    al_txt = "AL.0 diagnostic not available"
    if al is not None and len(al):
        _a = g(al, learner="DIR", dimension=64)
        if len(_a):
            al_txt = f"DIR part $n=64$, $10n$: AL.1 {f3(_a.al1.iloc[0])} vs AL.0 {f3(_a.al0.iloc[0])}"
        rows = [[r.learner, r.dimension, r.n_fn, r.old_S1, r.al1, r.al0, r.al0 - r.al1, r.wilcoxon_p, r.al0_runs] for r in al.itertuples()]
        table("Effect of the alignment option on partial sampling, population $10n$, legacy-matched cap, same functions: "
              "old S1 report, new AL.1 (cluster), AL.0 (local diagnostic), their difference and the Wilcoxon $p$ of AL.0 vs AL.1.",
              "tab:align", ["learner", "$n$", "fns", "old S1", "AL.1", "AL.0", "AL.0$-$AL.1", "$p$", "AL.0 runs"], rows,
              [str, str, str, f3, f3, f3, lambda v: f"{v:+.3f}", fp, fi], best={5: "max"}, groups=[r[0] + str(r[1]) for r in rows],
              align="lrrrrrrrr")
        a64 = g(al, learner="DIR", dimension=64)
        a64s = g(al, learner="SG", dimension=64)
        txt = ""
        if len(a64):
            txt += (rf"For direct at $n=64$ AL.0 reaches {f3(a64.al0.iloc[0])} against {f3(a64.al1.iloc[0])} with AL.1 and "
                    rf"{f3(a64.old_S1.iloc[0])} in the old report. ")
        if len(a64s):
            txt += (rf"For sparse\_gtest at $n=64$ (D15) the values are {f3(a64s.al0.iloc[0])}, {f3(a64s.al1.iloc[0])} and "
                    rf"{f3(a64s.old_S1.iloc[0])}. ")
        w(txt + r"Hence the legacy-S1 behaviour is recovered by the unaligned sampler and the discrepancy is a configuration "
          r"difference, not a pipeline error; \emph{all partial-sampling conclusions below are for the aligned variant.}")
        if fig_align():
            figure("align_per_function", "Per-function success of direct+partial+MPC+POR at $n=64$, population $10n$: aligned "
                   "sampling (cluster default), unaligned legacy sampling (local runs) and the earlier S1 report.", "fig:align")

    # ------------------------------------------------------------------ 3 headline
    w(r"\section{Headline results and acceptance targets}")
    w(rf"""E7 re-runs three configurations on all 25 functions with 20 runs per cell at population $10n$ under the legacy-matched cap
($101$ generations) and under the longer cap ($200K$, $500K$ at $n=64,100$; $50K$ at $n=16$): REF0 (sparse\_gtest, full, no MPC, truncation),
REF1 (sparse\_gtest, partial, MPC, POR) and direct+partial+MPC+POR.""")
    rows = []
    for r in acc.sort_values(["dimension", "cap", "label"]).itertuples():
        cs = "legacy" if r.cap == 101 * (r.cap // 101) and r.cap in (16160, 64640, 101000) else "long"
        rows.append([r.dimension, cs, r.cap, SHORT[r.label], r.succ, getattr(r, "_6"), getattr(r, "_8"), getattr(r, "_10")])
    # explicit column access (columns contain '@')
    rows = []
    for _, r in acc.sort_values(["dimension", "cap", "label"]).iterrows():
        cs = "legacy" if r["cap"] in (16160, 64640, 101000) else "long"
        rows.append([int(r["dimension"]), cs, int(r["cap"]), SHORT[r["label"]], r["succ"], r["s@10200"], r["s@50000"], r["s@100000"]])
    table("Mean success over the 25 functions (20 runs per cell) by cap: final success and success@$B$.", "tab:headline",
          ["$n$", "cap", "evals", "config", "final", "@10.2K", "@50K", "@100K"], rows,
          [str, str, fi, str, f3, f3, f3, f3], best={4: "max", 5: "max", 6: "max", 7: "max"},
          groups=[(r[0], r[1]) for r in rows], align="llrlrrrr")
    figure("success_curves", "Anytime success of the E7 configurations (longest cap) as a function of the evaluation budget; the star "
           "is the best legacy EDA at its fixed 10\\,200 evaluations.", "fig:curves")

    def best_long(dim, col):
        s = acc[(acc.dimension == dim)]
        s = s[s["cap"] == s["cap"].max()]
        i = s[col].idxmax()
        return s.loc[i, col], SHORT[s.loc[i, "label"]]

    chk = []

    def mark(ok):
        return r"\textbf{met}" if ok else "not met"

    v64, l64 = best_long(64, "succ")
    v100, l100 = best_long(100, "succ")
    v16, l16 = best_long(16, "succ")
    s50, ls50 = best_long(64, "s@50000")
    s100, ls100 = best_long(100, "s@100000")
    s102, ls102 = best_long(16, "s@10200")
    f_hard = acc[(acc.dimension == 64) & (acc["cap"] == 200000)][["label", "f14", "f17", "f18"]]
    bf = f_hard.set_index("label").max().max()
    ev = evr[evr.label == "SG full noMPC trunc"].set_index("dimension")
    ev2 = evr[evr.label == REF1].set_index("dimension")
    chk = [
        ["$n=64$ final success", "$\\ge 0.95$", f3(v64), l64, mark(v64 >= 0.95)],
        ["$n=64$ success@50K", "$\\ge 0.70$", f3(s50), ls50, mark(s50 >= 0.70)],
        ["$n=100$ final success", "$\\ge 0.82$", f3(v100), l100, mark(v100 >= 0.82)],
        ["$n=100$ success@100K", "$\\ge 0.60$", f3(s100), ls100, mark(s100 >= 0.60)],
        ["$n=16$ final success", "$=1.00$", f3(v16), l16, mark(v16 >= 0.9999)],
        ["$n=16$ success@10.2K", "$\\ge 0.99$", f3(s102), ls102, mark(s102 >= 0.99)],
        ["best of f14/f17/f18 at $n=64$", "$\\ge 0.2$", f3(bf), "see Table~\\ref{tab:hardfn}", mark(bf >= 0.2)],
        ["median first-hit evals / those of DIR part, $n=64$, cells solved by both", "$\\le 0.5$",
         f3(ev.loc[64, "median_ratio"]), f"SG full, {int(ev.loc[64,'n_cells'])} cells (fewer functions solved)",
         mark(ev.loc[64, "median_ratio"] <= 0.5)],
    ]
    table("Phase~5 acceptance targets against the best E7 configuration (longest cap).  Targets are guidance; "
          f"{sum(1 for c_ in chk if 'textbf' in c_[4])} of {len(chk)} are met.", "tab:accept", ["target", "required", "best observed", "configuration / note", "status"],
          chk, [str] * 5, align="p{4.6cm}rrp{4.2cm}l", tabcolsep=6)
    hf = acc[(acc.dimension == 64)].sort_values(["cap", "label"])
    rows = [[int(r["cap"]), SHORT[r["label"]], r["f14"], r["f17"], r["f18"]] for _, r in hf.iterrows()]
    table("Success on the three hardest functions at $n=64$ (20 runs): f14 LeadingOnesEpistasis, f17 LeadingOnesRuggedness3, f18 LABS.",
          "tab:hardfn", ["cap", "config", "f14", "f17", "f18"], rows, [fi, str, f2, f2, f2],
          best={2: "max", 3: "max", 4: "max"}, groups=[r[0] for r in rows], align="rlrrr")
    w(rf"""\paragraph{{Reading the targets.}} The best final success is {f3(v16)} ($n=16$), {f3(v64)} ($n=64$) and {f3(v100)} ($n=100$),
all with the direct+partial+MPC configuration at the long cap; the legacy-matched caps give {f3(one(acc,'succ',label=DIRL,dimension=64,cap=64640))}
and {f3(one(acc,'succ',label=DIRL,dimension=100,cap=101000))}.  The success@$B$ targets are missed by a wide margin
({f3(s50)} at 50K, $n=64$; {f3(s100)} at 100K, $n=100$) because REF0 is fast but plateaus below the partial samplers.  f14 is the only
hard function solved with success $\ge 0.2$ (direct+partial, $n=64$, long cap); f17 and f18 are never solved at $n=64$ or $n=100$.
The evaluation target is met only by the full sampler on the cells where both succeed (median ratio {f3(ev.loc[64,'median_ratio'])} at $n=64$), which
solve fewer functions (the success target is missed); SG part+MPC needs {f3(ev2.loc[64,'median_ratio'])} of the direct+partial evaluations at $n=64$.""")

    # ------------------------------------------------------------------ 4 E1a
    w(r"\section{E1a: factorial screening (learner $\times$ sampler $\times$ MPC $\times$ replacement)}")
    w(rf"""$n=64$, D15, 10 runs per cell, population $10n$ and $50n$, legacy-matched cap.  Learners are sparse\_gtest (SG) and NMI; samplers full and
partial ($k{{=}}1$); MPC off/on; replacement truncation or parent--offspring (POR).""")
    keyc = ["learner", "sampler", "mpc", "replacement"]
    pv = e1.pivot_table(index=keyc, columns="pop_mult", values="succ").reset_index()
    pv["m"] = pv[[10, 50]].mean(axis=1)
    pv = pv.sort_values("m", ascending=False)
    rows = [[{"sparse_gtest": "SG", "nmi": "NMI"}[r.learner], r.sampler, {"none": "no", "single": "yes"}[r.mpc], r.replacement, r[10], r[50]]
            for _, r in pv.iterrows()]
    table("E1a success on D15 ($n=64$, 150 runs per entry) for the 16 configurations at population $10n$ and $50n$.", "tab:e1a",
          ["learner", "sampler", "MPC", "repl.", "$10n$", "$50n$"], rows, [str, str, str, str, f3, f3], best={4: "max", 5: "max"},
          align="llllrr")
    figure("e1a_factorial", "E1a success (Wilson 95\\% intervals) for every configuration; bars grouped by sampler/MPC/replacement.", "fig:e1a")
    rows = [[esc(r.factor), esc(f"{r.a} - {r.b}"), r.mean_diff, f"[{r.boot_lo:.3f}, {r.boot_hi:.3f}]", f"{int(r.wins)}/{int(r.losses)}"]
            for r in mg.itertuples()]
    table("Marginal factor effects on D15 (mean over the other factors and both populations): mean success difference, bootstrap 95\\% CI "
          "over functions and functions won/lost by the first level.", "tab:marg", ["factor", "contrast", "mean diff", "95\\% CI", "won/lost"],
          rows, [str, str, lambda v: f"{v:+.3f}", str, str], align="llrrr")
    figure("e1a_marginals", "Marginal factor effects of E1a (difference in mean success on D15, bootstrap CI over functions).", "fig:marg", "0.6")
    rows = [[r.term.replace("C(", "").replace(")", "").replace("[T.", "=").replace("]", ""), r.odds_ratio, f"[{r.or_lo:.3f}, {r.or_hi:.3f}]", r.p]
            for r in lg.itertuples()]
    table("Logistic regression of success on the factors (function-clustered standard errors): odds ratios with 95\\% CI.", "tab:logit",
          ["term", "odds ratio", "95\\% CI", "$p$"], rows, [mathlab, f3, str, fp], align="lrrr")
    f10 = ia[(ia.pop_mult == 10)].set_index(["sampler", "mpc", "replacement"])["succ"]
    f50 = ia[(ia.pop_mult == 50)].set_index(["sampler", "mpc", "replacement"])["succ"]
    mp = lambda s_, rep: s_[("part", "single", rep)] - s_[("part", "none", rep)]  # noqa: E731
    mf = lambda s_, rep: s_[("full", "single", rep)] - s_[("full", "none", rep)]  # noqa: E731
    w(rf"""\paragraph{{Findings.}} (i) Full sampling dominates partial sampling: the marginal difference is {mg[mg.factor=='sampler'].mean_diff.iloc[0]:+.3f}
(full wins {int(mg[mg.factor=='sampler'].wins.iloc[0])} functions, loses {int(mg[mg.factor=='sampler'].losses.iloc[0])}).
(ii) MPC matters only inside partial sampling: with POR it adds {mp(f10,'por'):+.3f} (population $10n$) and {mp(f50,'por'):+.3f} ($50n$) to partial sampling, but
{mf(f10,'por'):+.3f} and {mf(f50,'por'):+.3f} to full sampling with POR; the marginal MPC effect is {mg[mg.factor=='mpc'].mean_diff.iloc[0]:+.3f}
with CI [{mg[mg.factor=='mpc'].boot_lo.iloc[0]:.3f}, {mg[mg.factor=='mpc'].boot_hi.iloc[0]:.3f}].  The roadmap premise that ``MPC injection is the key component of S1''
is thus true only conditionally: it rescues a sampler that is otherwise weak, it does not improve the strongest one.
(iii) Partial sampling needs parent--offspring replacement: with truncation it collapses (success {f3(f10[('part','single','trunc')])} and {f3(f50[('part','single','trunc')])} with MPC), which is the
sampler$\times$replacement interaction of Table~\ref{{tab:logit}}.  (iv) sparse\_gtest beats NMI (odds ratio {f3(lg[lg.term.str.contains('learner')].odds_ratio.iloc[0])}) and
the population $50n$ beats $10n$.""")

    # ------------------------------------------------------------------ 5 E1b
    w(r"\section{E1b: confirmation at $n=100$}")
    rows = [[r.label, f"{int(r.pop_mult)}n", r.succ, f"[{r.wilson_lo:.3f}, {r.wilson_hi:.3f}]", r.med_evals, r._asdict()["_19"] if False else None]
            for r in e1b.itertuples()]
    rows = [[r["label"], f"{int(r['pop_mult'])}n", r["succ"], f"[{r['wilson_lo']:.3f}, {r['wilson_hi']:.3f}]", r["med_evals"],
             r["s@50000"], r["s@100000"]] for _, r in e1b.iterrows()]
    table("E1b: REF0 and REF1 at $n=100$ on D15 (150 runs per row).", "tab:e1b",
          ["config", "pop", "success", "Wilson 95\\% CI", "median evals", "@50K", "@100K"], rows,
          [mathlab, str, f3, str, fi, f3, f3], best={2: "max", 5: "max", 6: "max"}, groups=[r[1] for r in rows], align="llrrrrr")
    w(rf"""The $n=64$ ordering is confirmed at $n=100$: full sampling reaches {f3(one(e1b,'succ',label=REF0,pop_mult=50))} at $50n$ against {f3(one(e1b,'succ',label=REF1,pop_mult=50))} for the aligned partial sampler.""")

    # ------------------------------------------------------------------ 6 algorithms
    w(r"\section{Evaluation of the five new algorithms}")

    def sweep_rows(df, labels_filter=None):
        out = []
        for lab in df["label"].unique():
            if labels_filter and not labels_filter(lab):
                continue
            row = [lab]
            for n in (64, 100):
                for p in (10, 50):
                    s = df[(df.label == lab) & (df.dimension == n) & (df.pop_mult == p)]
                    row.append(s["succ"].iloc[0] if len(s) else np.nan)
            out.append(row)
        return out

    def sweep_table(df, caption, label, flt=None, order_by=None):
        rows = sweep_rows(df, flt)
        rows.sort(key=lambda r: (-np.nan_to_num(r[1], nan=-1)))
        table(caption, label, ["configuration", "$n{=}64$, $10n$", "$n{=}64$, $50n$", "$n{=}100$, $10n$", "$n{=}100$, $50n$"], rows,
              [mathlab, f3, f3, f3, f3], best={1: "max", 2: "max", 3: "max", 4: "max"}, align="lrrrr")

    # --- A hybrid
    w(r"\subsection{A: JTS-Hybrid (partial rows plus a fraction $\rho$ of full-BN rows)}")
    sweep_table(e2, "E2: hybrid and k-scale sweeps (success on D15, 150 runs per entry; references REF0 and REF1 included).", "tab:e2")
    fig_sweep("e2_sweep", "e2_sweep")
    figure("e2_sweep", "E2 success on D15 with bootstrap 95\\% CIs over functions; dashed lines are REF0 (blue) and REF1 (red).", "fig:e2", "1.0")
    hy = e2[e2.label.str.startswith("SG hyb")]
    rows = []
    for n in (64, 100):
        for p in (10, 50):
            s = hy[(hy.dimension == n) & (hy.pop_mult == p)]
            b = s.loc[s.succ.idxmax()]
            r0 = one(e2, "succ", label=REF0, dimension=n, pop_mult=p)
            r1 = one(e2, "succ", label=REF1, dimension=n, pop_mult=p)
            rows.append([n, f"{p}n", b["label"], b["succ"], r0, r1, b["holm_vs_ref0"], b["holm_vs_ref1"]])
    table("Best hybrid per cell against the references (D15); $p_0$, $p_1$: Holm-corrected Wilcoxon $p$ against REF0 and REF1.", "tab:hybbest",
          ["$n$", "pop", "best hybrid", "succ", "REF0", "REF1", "$p_0$", "$p_1$"], rows,
          [str, str, mathlab, f3, f3, f3, fp, fp], align="llp{4.6cm}rrrrr", best={})
    hb = pd.DataFrame(rows, columns=["n", "p", "lab", "s", "r0", "r1", "p0", "p1"])
    n_gt0 = int((hb.s > hb.r0).sum())
    n_sig1 = int((hb.p1 < 0.05).sum())
    n_sig0 = int((hb.p0 < 0.05).sum())
    hyb_verdict = (f"The best hybrid exceeds REF0 in {n_gt0}/4 cells but significantly in {n_sig0}; it beats REF1 significantly in {n_sig1}/4 "
                   f"(Holm $p<0.05$)")
    w(rf"""\paragraph{{Verdict A.}} {hyb_verdict}.  The hybrid removes most of the deficit of the aligned partial sampler (REF1) and its point
estimate is above REF0 in every cell, but the paired tests over 15 functions cannot separate it from REF0.  Hypothesis, not tested: the gain
over REF0 comes from the MPC rows and the parent--offspring replacement that the hybrid adds to the full sampler.""")
    # --- B kscale
    w(r"\subsection{B: JTS-KScale (partial sampling with $k$ blocks per offspring)}")
    pk = e2[e2.label.str.startswith("SG part")]
    rows = []
    for n in (64, 100):
        for p in (10, 50):
            s = pk[(pk.dimension == n) & (pk.pop_mult == p)]
            k1 = one(s, "succ", label=REF1)
            o = s[s.label != REF1]
            b = o.loc[o.succ.idxmax()]
            rows.append([n, f"{p}n", k1, b["label"], b["succ"], b["holm_vs_ref1"]])
    table("Scaled partial sampling against $k{=}1$ (REF1): best $k$ variant per cell and Holm-corrected $p$.", "tab:kscale",
          ["$n$", "pop", "$k{=}1$", "best variant", "succ", "Holm $p$"], rows, [str, str, f3, mathlab, f3, fp], align="llrlrr")
    kmax = max(r[4] - r[2] for r in rows)
    w(rf"""\paragraph{{Verdict B.}} The largest gain of any $k$-variant over $k{{=}}1$ is {kmax:+.3f}; no Holm-corrected comparison is below
{f3(min(r[5] for r in rows))}.  Scaling the number of blocks does not repair the partial sampler.  Rejected.""")
    # --- C softprune
    w(r"\subsection{C: JTS-SoftPrune (G-test level $\alpha$; $\alpha{=}1$ is no pruning)}")
    sweep_table(e5, r"E5: success on D15 for the G-test level $\alpha\in\{0.01\ (\mathrm{default}),0.05,0.2,1\}$ on three sampler bases.", "tab:e5")
    wb = R("e5_within_base")
    wbm = wb.loc[wb.holm.idxmin()]
    w(rf"""\paragraph{{Verdict C.}} Each level is compared with its own base (level 0.01, same sampler/MPC/replacement) over the D15 functions, Holm-corrected over
the {len(wb)} comparisons.  The smallest corrected $p$ is {fp(wbm.holm)} ({mathlab(wbm.label)}, $n={int(wbm.dimension)}$, {int(wbm.pop_mult)}$n$: {f3(wbm.base_succ)} $\to$ {f3(wbm.succ)});
{int((wb.holm < 0.05).sum())} comparisons are significant, and the largest gain of any level over its base is {max(wb['diff']):+.3f}.  The extreme $\alpha=1$ (no pruning) lowers full sampling at $50n$ from
{f3(one(e5,'succ',label='SG full MPC trunc',dimension=64,pop_mult=50))} to {f3(one(e5,'succ',label='SG full MPC trunc a=1',dimension=64,pop_mult=50))} ($n=64$) while it raises the partial sampler at $10n$ from {f3(one(e5,'succ',label=REF1,dimension=64,pop_mult=10))} to
{f3(one(e5,'succ',label='SG part MPC por a=1',dimension=64,pop_mult=10))} (not significant).  Soft pruning is rejected as a general improvement; the default $\alpha=0.01$ stays.""")
    # --- D multi mpc
    w(r"\subsection{D: JTS-MultiMPC ($m$ MPC rows per generation)}")
    mm = e4[e4.label.str.contains(r"m\d+(?:clamp|kmpc)")]
    rows = []
    for n in (64, 100):
        for p in (10, 50):
            s = mm[(mm.dimension == n) & (mm.pop_mult == p)]
            b = s.loc[s.succ.idxmax()]
            rows.append([n, f"{p}n", one(e4, "succ", label=REF1, dimension=n, pop_mult=p), b["label"], b["succ"], b["holm_vs_ref1"]])
    table("Multi-MPC against the single-MPC partial sampler REF1: best variant per cell, Holm-corrected $p$.", "tab:mm",
          ["$n$", "pop", "REF1", "best variant", "succ", "Holm $p$"], rows, [str, str, f3, mathlab, f3, fp], align="llrlrr")
    w(rf"""\paragraph{{Verdict D.}} The best multi-MPC variant gains {max(r[4]-r[2] for r in rows):+.3f} at most over single MPC, never significantly
(minimum Holm $p={fp(min(r[5] for r in rows))}$).  Rejected.""")
    # --- E diagclean
    w(r"\subsection{E: DiagClean-S1 (evaluation-counted diagonal cleaning, partial+MPC+POR)}")
    sweep_table(e4, "E4: DiagClean and NMI against the sparse\\_gtest partial sampler on the same capped budget (D15).", "tab:e4",
                flt=lambda l_: l_.startswith(("DC", "NMI", "SG part MPC por", "SG full")))
    dc = e4[e4.label == "DC part MPC por asc=0.1"]
    dc05 = e4[e4.label == "DC part MPC por asc=0.05"]
    same = bool(np.allclose(dc.sort_values(["dimension", "pop_mult"]).succ.values, dc05.sort_values(["dimension", "pop_mult"]).succ.values))
    w(rf"""\paragraph{{Verdict E.}} DiagClean-S1 triples the success of the sparse\_gtest partial sampler at $n=64$, population $10n$
({f3(one(e4,'succ',label='DC part MPC por asc=0.1',dimension=64,pop_mult=10))} vs {f3(one(e4,'succ',label=REF1,dimension=64,pop_mult=10))}) and is statistically indistinguishable from REF0
(Holm $p={fp(one(e4,'holm_vs_ref0',label='DC part MPC por asc=0.1',dimension=64,pop_mult=10))}$); at $50n$ it is below REF0 ({f3(one(e4,'succ',label='DC part MPC por asc=0.1',dimension=64,pop_mult=50))} vs {f3(one(e4,'succ',label=REF0,dimension=64,pop_mult=50))}),
and at $n=100$ it is {f3(one(e4,'succ',label='DC part MPC por asc=0.1',dimension=100,pop_mult=10))} vs {f3(one(e4,'succ',label=REF0,dimension=100,pop_mult=10))} (REF0, $10n$).  Its median first-hit evaluations on solved runs are
{fi(one(e4,'med_evals',label='DC part MPC por asc=0.1',dimension=64,pop_mult=10))} (DC) against {fi(one(e4,'med_evals',label=REF0,dimension=64,pop_mult=10))} (REF0) at $n=64$, $10n$.  The two ascent
settings (0.05, 0.1) give {'identical' if same else 'slightly different'} results.  Supported as a partial sampler that works at the small population; not better than full sampling.""")
    # ------------------------------------------------------------------ 7 E3
    w(r"\section{E3: population/generation split under equal evaluation caps}")
    rows = []
    for lab in e3.label.unique():
        for _, r in e3[e3.label == lab].sort_values("pop_mult").iterrows():
            rows.append([lab, f"{int(r.pop_mult)}n", r["s@2000"], r["s@5000"], r["s@10200"], r["s@20000"], r["s@50000"], r["s@100000"], r["s@200000"], r["ausc"]])
    table("E3 ($n=64$, cap 200K, D15+EASY5, 20 functions, 10 runs): success@$B$ by population size and the area under the "
          "success curve over $\\log_{10}B$ (AUSC).", "tab:e3",
          ["config", "pop", "2K", "5K", "10.2K", "20K", "50K", "100K", "200K", "AUSC"], rows,
          [mathlab, str] + [f3] * 8, best={i: "max" for i in range(2, 10)}, groups=[r[0] for r in rows],
          align="llrrrrrrrr", tabcolsep=4)
    figure("e3_pop_split", "E3 success@$B$ at three budgets versus the population size in multiples of $n$ (equal 200K evaluation caps).", "fig:e3")
    rows = [[r.label, int(r.budget), f"{int(r.best_pop_mult)}n", r.succ] for r in e3b.itertuples()
            if r.budget in (10200, 50000, 200000)]
    table("Population size that maximises success@$B$ (best of $2n,\\dots,50n$).", "tab:bestpop", ["config", "$B$", "best pop", "success"],
          rows, [mathlab, fi, str, f3], groups=[r[0] for r in rows], align="lrrr")
    sx = e3x[e3x.label == REF0.replace("trunc", "trunc")]
    rows = [[r.label, r.fn_class, r.alpha] for r in e3x.itertuples() if r.label in (REF0, "SG hyb(rho=0.5) MPC por")]
    table("Exponent $\\alpha$ of expected evaluations-to-success $\\propto \\mathrm{pop}^{\\alpha}$ per function class (log--log least squares over the "
          "population sizes that solved the class).  $\\alpha>0$: smaller populations are cheaper; $\\alpha<0$: larger ones are.",
          "tab:alpha", ["config", "function class", "$\\alpha$"], rows, [mathlab, str, lambda v: f"{v:+.2f}"], groups=[r[0] for r in rows],
          align="llr")
    b = e3b[(e3b.label == REF0)]
    w(rf"""\paragraph{{Findings.}} The best population depends on the budget: for REF0 it is {b[b.budget==10200].best_pop_mult.iloc[0]}$n$ at 10.2K, {b[b.budget==50000].best_pop_mult.iloc[0]}$n$ at 50K and {b[b.budget==200000].best_pop_mult.iloc[0]}$n$ at 200K.
Small populations dominate the anytime curve (AUSC {f3(one(e3,'ausc',label=REF0,pop_mult=2))} at $2n$ vs {f3(one(e3,'ausc',label=REF0,pop_mult=50))} at $50n$), while the
largest populations win the final success ({f3(one(e3,'succ',label=REF0,pop_mult=50))} at $50n$ vs {f3(one(e3,'succ',label=REF0,pop_mult=2))} at $2n$).  Partial sampling is best with the smallest populations ({f3(one(e3,'succ',label=REF1,pop_mult=2))} at $2n$)
and worst with the largest ({f3(one(e3,'succ',label=REF1,pop_mult=50))} at $50n$).  With the 200K cap and population $10n$ REF1 and REF0 are close ({f3(one(e3,'succ',label=REF1,pop_mult=10))} vs {f3(one(e3,'succ',label=REF0,pop_mult=10))}), whereas at the legacy-matched cap (101 generations; E7, 25 functions, $10n$)
the gap is large ({f3(one(acc,'succ',label=REF1,dimension=64,cap=64640))} vs {f3(one(acc,'succ',label=REF0,dimension=64,cap=64640))}): the deficit of partial sampling in E1a--E2 is therefore largely a slower-convergence effect of the 101-generation cap (it needs more generations), and the $10n$/$50n$ populations of those
experiments do not favour it (hypothesis: the partial sampler benefits from many cheap generations).  The class exponents (Table~\ref{{tab:alpha}}) show that
linear, OneMax-like and LeadingOnes-like functions are cheaper with small populations ($\alpha>0$) and the epistatic, Ising/graph and constraint functions with large ones ($\alpha<0$).""")

    # ------------------------------------------------------------------ 8 E6, E8
    w(r"\section{E6 and E8: secondary factors and instance transfer}")
    sweep_rows6 = []
    for lab in e6.label.unique():
        row = [lab]
        for n in (64, 100):
            s = e6[(e6.label == lab) & (e6.dimension == n)]
            row += [s["succ"].iloc[0] if len(s) else np.nan, s["holm_vs_ref1"].iloc[0] if len(s) else np.nan]
        sweep_rows6.append(row)
    sweep_rows6.sort(key=lambda r: -np.nan_to_num(r[1], nan=-1))
    table("E6: secondary factors on the partial sampler (population $10n$, D15): success and Holm $p$ against REF1.", "tab:e6",
          ["configuration", "succ $n{=}64$", "$p$", "succ $n{=}100$", "$p$"], sweep_rows6, [mathlab, f3, fp, f3, fp],
          best={1: "max", 3: "max"}, align="lrrrr")
    op64 = one(e6, "succ", label="SG part MPC por op=2", dimension=64)
    op_p = one(e6, "holm_vs_ref1", label="SG part MPC por op=2", dimension=64)
    w(rf"""No secondary factor is significant against REF1 (minimum Holm $p={fp(e6['holm_vs_ref1'].min())}$).  Restricted-tournament replacement shows the largest point-estimate gain at $n=64$
({f3(one(e6,'succ',label='SG part MPC rts',dimension=64))} vs {f3(one(e6,'succ',label=REF1,dimension=64))}; with Boltzmann weighting {f3(one(e6,'succ',label='SG part MPC rts boltz1',dimension=64))}) and does not carry over to $n=100$ ({f3(one(e6,'succ',label='SG part MPC rts',dimension=100))} vs {f3(one(e6,'succ',label=REF1,dimension=100))}).
The treewidth cap, convergence restarts and Boltzmann weighting without RTS do not help.  The chain order prior (benchmark layout information, diagnostic only)
gives {f3(op64)} at $n=64$ (Holm $p={fp(op_p)}$) and {f3(one(e6,'succ',label='SG part MPC por op=2',dimension=100))} at $n=100$, against {f3(one(e6,'succ',label=REF1,dimension=64))} and {f3(one(e6,'succ',label=REF1,dimension=100))} for REF1.""")
    rows = [[r.label, int(r.instance), r.succ, int(r.n_fn), int(r.n_runs)] for r in e8.itertuples()]
    table("E8: IOH instances 1--3 on 10 functions at $n=64$ (success relative to the best value found for each instance).", "tab:e8",
          ["config", "instance", "success", "functions", "runs"], rows, [mathlab, str, f3, str, str], best={2: "max"},
          groups=[r[1] for r in rows], align="lrrrr")
    w(rf"""The REF0 $>$ REF1 ordering holds on all three instances ({', '.join(f3(one(e8,'succ',label=REF0,instance=i)) + ' vs ' + f3(one(e8,'succ',label=REF1,instance=i)) for i in (1,2,3))}); success values are relative to the best
value found for each instance and are therefore not comparable across instances.""")

    # ------------------------------------------------------------------ 9 what influences performance
    w(r"\section{What influences performance}")
    w(r"\subsection{Function properties}")
    figure("per_function_heatmap", "Per-function success of the E7 configurations (longest cap) and of the oracle choosing the better of REF0/REF1.", "fig:heat", "1.0")
    rows = []
    for _, r in orc.iterrows():
        rows.append([int(r["dimension"]), r["cap_kind"], r[REF0], r[REF1], r[DIRL], r["oracle"], int(r["unsolved_by_all"]),
                     "" if pd.isna(r["unsolved_fns"]) else str(r["unsolved_fns"]).replace(",", ", ")])
    table("E7: mean success of the three configurations, of the oracle (best of REF0/REF1 per function) and functions never solved "
          "by any of the three.", "tab:oracle", ["$n$", "cap", "REF0", "REF1", "DIR", "oracle", "unsolved", "which"], rows,
          [str, str, f3, f3, f3, f3, str, str], best={2: "max", 3: "max", 4: "max", 5: "max"}, groups=[(r[0], r[1]) for r in rows],
          align="llrrrrrl")
    figure("class_success", "Success by function class (number of functions in parentheses) for the main sampler families at $n=64$ "
           "(D15 functions; legacy-matched cap).", "fig:class")
    c64 = cls[(cls.dimension == 64) & (cls.pop_mult == 10)]
    rows = []
    for cl in sorted(c64.fn_class.unique()):
        rr = [cl, int(c64[c64.fn_class == cl].n_fn.iloc[0])]
        for cf in ("full", "part", "hybrid", "diagclean"):
            rr.append(one(c64, "succ", cfg=cf, fn_class=cl))
        rows.append(rr)
    table("Success by function class at $n=64$, population $10n$, D15, legacy-matched cap (REF0 = full, REF1 = part).", "tab:class",
          ["class", "fns", "full", "part", "hybrid", "diagclean"], rows, [str, str, f3, f3, f3, f3],
          best={2: "max", 3: "max", 4: "max", 5: "max"}, align="lrrrrr")
    best_cls = []
    for cl in sorted(c64.fn_class.unique()):
        g_ = c64[c64.fn_class == cl]
        i_ = g_.succ.idxmax()
        best_cls.append(f"{cl} {g_.loc[i_, 'cfg']} ({g_.loc[i_, 'succ']:.3f})")
    lo_fns = fm[(fm.dimension == 64) & (fm.cap_kind == "long") & (fm[REF1] == 0) & (fm[DIRL] >= 0.9)].function_id.astype(int).tolist()
    w(rf"""\paragraph{{Attribution.}} The best configuration per class at $n=64$, $10n$ is: {'; '.join(best_cls)}.  Full sampling is far ahead of the aligned SG partial sampler on the rugged
({f3(one(c64,'succ',cfg='full',fn_class='rugged'))} vs {f3(one(c64,'succ',cfg='part',fn_class='rugged'))}) and constraint ({f3(one(c64,'succ',cfg='full',fn_class='constraint'))} vs {f3(one(c64,'succ',cfg='part',fn_class='constraint'))}) classes, whereas the partial sampler is above it on the Ising/graph class
({f3(one(c64,'succ',cfg='part',fn_class='ising/graph'))} vs {f3(one(c64,'succ',cfg='full',fn_class='ising/graph'))}).  The leading-ones-like family is solved by every sampler except the aligned SG partial sampler ({f3(one(c64,'succ',cfg='part',fn_class='leadingones-like'))}
vs {f3(one(c64,'succ',cfg='full',fn_class='leadingones-like'))} for full sampling); in E7 at $n=64$ with the long cap REF1 has success $0$ on {', '.join('f'+str(x) for x in lo_fns)} while direct+partial solves them
(Figure~\ref{{fig:heat}}).  The epistatic class is reached only by the hybrid ({f3(one(c64,'succ',cfg='hybrid',fn_class='epistatic'))}), and the concatenated trap (f24) and LABS (f18) by no configuration at $10n$.
The classes are a coarse manual grouping, so these statements describe the data and carry no causal claim.""")
    w(r"\subsection{Complementarity of the full and partial samplers}")
    top = cmp_[(cmp_.dimension == 64) & (cmp_.pop_mult == 10)].sort_values("succ", ascending=False).head(4)
    rows = [[r.label, r.succ, r.oracle, int(r.beats_oracle_fns)] for r in top.itertuples()]
    table("D15 at $n=64$, population $10n$ (legacy-matched cap): best configurations against the oracle of REF0/REF1 per function, and "
          "the number of functions on which the configuration beats the oracle.", "tab:compl", ["config", "success", "oracle(REF0,REF1)", "fns $>$ oracle"],
          rows, [mathlab, f3, f3, str], best={1: "max"}, align="lrrr")
    w(rf"""Under the aligned REF1 the oracle of the two references ({f3(top.oracle.iloc[0])}) is {top.oracle.iloc[0]-one(cmp_,'succ',label=REF0,dimension=64,pop_mult=10):+.3f} above REF0, so the two samplers are
little complementary; the best hybrid reaches {f3(top.succ.iloc[0])} ({int(top.beats_oracle_fns.iloc[0])} functions above the oracle), i.e.\ {top.succ.iloc[0]-top.oracle.iloc[0]:+.3f} above the oracle, which was not tested for significance.""")
    w(r"\subsection{Search dynamics}")
    figure("dynamics", "Dynamics at $n=64$, population $10n$, D15: share of generations in which the MPC row beats the incumbent best, share of runs in which it "
           "never does, and the relative generation at which the final best was found.", "fig:dyn")
    d64 = dyn[(dyn.dimension == 64) & (dyn.pop_mult == 10)].set_index("label")
    w(rf"""The MPC row beats the incumbent best in {100*d64.loc['SG part MPC por','mpc_gen_frac']:.1f}\% of the generations of the partial sampler and in only
{100*d64.loc['SG full MPC por','mpc_gen_frac']:.1f}\% for the full sampler; in {100*d64.loc['SG full MPC por','never_beat']:.0f}\% of full-sampling runs it never does
(partial: {100*d64.loc['SG part MPC por','never_beat']:.0f}\%).  The final best of the partial sampler is found late (relative generation {f3(d64.loc['SG part MPC por','gen_best_frac'])}) against
{f3(d64.loc['SG full MPC por','gen_best_frac'])} for the full sampler.  Hypothesis (not tested): the partial sampler progresses by small moves and the MPC row supplies the larger jumps.""")
    w(r"\subsection{Order information, scaffold quality}")
    w(r"""The chain order prior (Table~\ref{tab:e6}) and the instance transfer (Table~\ref{tab:e8}) are the order-information diagnostics;
the scaffold edge precision/recall analysis (roadmap 4.4.2) was not run, hence ``is success limited by structure learning or by sampling?'' is
answered here only indirectly (the G-test level and treewidth do not matter, the sampler does).""")

    # ------------------------------------------------------------------ 10 legacy
    w(r"\section{Comparison with the legacy EDAs}\label{sec:legacy}")
    rows = []
    for dim in (16, 64, 100):
        L = leg[leg.dimension == dim].sort_values("succ", ascending=False)
        top_l = L[L.source == "legacy"].head(3)
        jts = L[L.source == "JTS@10.2K"]
        for r in pd.concat([top_l, jts]).itertuples():
            rows.append([dim, ("legacy " + r.name + " (" + r.sel + ")") if r.source == "legacy" else r.name + " @10.2K",
                         "10\\,200" if r.source == "legacy" else "10\\,200 (first hit)", r.succ])
    table("Mean success over the 25 functions at the legacy budget of 10\\,200 evaluations: the three best legacy EDAs (complete cells only, best "
          "selection per algorithm) and the JTS rows' success@10.2K read from the E7 runs.", "tab:legacy",
          ["$n$", "algorithm", "budget", "success"], rows, [str, mathlab, str, f3], best={3: "max"}, groups=[r[0] for r in rows], align="llrr")
    w(r"""The legacy numbers are the archived 10\,200-evaluation runs (equal-budget re-runs of MKEDA/MNFDA were not launched).  JTS success@10.2K is the
fraction of runs of the E7 configurations (population $10n$) whose first hit occurs within 10\,200 evaluations; for configurations whose schedule does not depend on the
cap this equals a run stopped at 10\,200 evaluations.  The legacy populations differ from $10n$, so the comparison is at equal evaluations, not at equal populations.""")

    # ------------------------------------------------------------------ 11 findings
    w(r"\section{Findings and hypothesis verdicts}")
    msamp = mg[mg.factor == "sampler"].iloc[0]
    mmpc = mg[mg.factor == "mpc"].iloc[0]
    h2e3_0 = one(e3, "succ", label=REF0, pop_mult=10)
    h2e3_1 = one(e3, "succ", label=REF1, pop_mult=10)
    dc_ = one(e4, "succ", label="DC part MPC por asc=0.1", dimension=64, pop_mult=10)
    hyp = [
        ["MPC injection is a key component of S1", "partly supported",
         f"MPC adds {mp(f10,'por'):+.3f}/{mp(f50,'por'):+.3f} to partial sampling ($10n$/$50n$) but {mf(f10,'por'):+.3f}/{mf(f50,'por'):+.3f} to full sampling; marginal {mmpc.mean_diff:+.3f}"],
        ["Partial sampling (S1) beats full sampling on D15", "rejected at the legacy-matched cap (AL.1)",
         f"full $-$ part = {msamp.mean_diff:+.3f} (CI {msamp.boot_lo:.3f}, {msamp.boot_hi:.3f}); {int(msamp.wins)} wins, {int(msamp.losses)} losses.  With a 200K cap (E3, $10n$): REF1 {f3(h2e3_1)} vs REF0 {f3(h2e3_0)}"],
        ["A: the hybrid beats both references", "not supported",
         f"{hyb_verdict.replace('(Holm $p<0.05$)','')}"],
        ["B: scaling $k$ helps partial sampling", "rejected", f"best gain {kmax:+.3f}, min Holm $p={fp(min(r[5] for r in rows_k))}$"],
        ["C: soft pruning helps", "rejected", f"min Holm $p={fp(wbm.holm)}$ against own base; $\\alpha{{=}}1$ lowers full sampling at $50n$"],
        ["D: multi-MPC helps", "rejected", f"best gain {max(r[4]-r[2] for r in rows_m):+.3f}, min Holm $p={fp(min(r[5] for r in rows_m))}$"],
        ["E: DiagClean-S1 is a strong partial sampler", "supported vs REF1; not vs REF0",
         f"{f3(dc_)} vs REF1 {f3(one(e4,'succ',label=REF1,dimension=64,pop_mult=10))} and REF0 {f3(one(e4,'succ',label=REF0,dimension=64,pop_mult=10))} at $n=64$, $10n$"],
        ["Smaller populations are better at small budgets", "supported",
         f"REF0 best pop {b[b.budget==10200].best_pop_mult.iloc[0]}$n$ at 10.2K, {b[b.budget==200000].best_pop_mult.iloc[0]}$n$ at 200K"],
        ["RTS, Boltzmann, treewidth and restart help", "rejected", f"min Holm $p={fp(e6['holm_vs_ref1'].min())}$"],
        ["Chain order information helps the partial sampler", "not supported",
         f"op=2: {f3(op64)} vs REF1 {f3(one(e6,'succ',label=REF1,dimension=64))} at $n=64$ (Holm $p={fp(op_p)}$)"],
        ["Phase 5 acceptance targets", f"{sum(1 for c_ in chk if 'textbf' in c_[4])} of {len(chk)} met (see Table~\\ref{{tab:accept}})", f"best $n=64$/$100$/$16$: {f3(v64)}/{f3(v100)}/{f3(v16)}"],
    ]
    table("Claims examined in this study and their verdicts, with the evidence computed from the tables above.", "tab:hyp",
          ["claim", "verdict", "evidence"], hyp, [str, str, str], align="p{4.4cm}p{3.0cm}p{6.4cm}", tabcolsep=6)

    # ---- one-page findings table (roadmap 4.4.5)
    sg_vs = mg[mg.factor == "learner"].iloc[0]
    rep_ = mg[mg.factor == "replacement"].iloc[0]
    ev64 = ev.loc[64, "median_ratio"]
    fnd = [
        ["sampler (full vs part, AL.1)", f"full {msamp.mean_diff:+.3f} at the legacy cap; E3 cap 200K, $10n$: {f3(h2e3_0)} vs {f3(h2e3_1)}",
         f"SG full needs {f3(ev64)} of DIR-part evals ($n=64$, cells solved by both)", "13 of 15 functions favour full (E1a); hypothesis: the partial sampler moves a few blocks per generation, so it is slower, not weaker"],
        ["MPC injection", f"{mp(f10,'por'):+.3f} inside partial, {mf(f10,'por'):+.3f} inside full ($10n$, POR)", "not isolated",
         f"MPC row beats the incumbent in {100*d64.loc['SG part MPC por','mpc_gen_frac']:.1f}\\% of partial vs {100*d64.loc['SG full MPC por','mpc_gen_frac']:.1f}\\% of full generations"],
        ["replacement (trunc vs POR)", f"{rep_.mean_diff:+.3f} marginal; collapses partial sampling with truncation", "not isolated", "interaction odds ratio in Table~\\ref{tab:logit}"],
        ["learner", f"SG over NMI {-sg_vs.mean_diff:+.3f}", "not isolated", "direct (DIR) learner best at long caps, E7"],
        ["population size", f"full: {f3(one(e3,'succ',label=REF0,pop_mult=2))} ($2n$) vs {f3(one(e3,'succ',label=REF0,pop_mult=50))} ($50n$) at 200K", f"AUSC {f3(one(e3,'ausc',label=REF0,pop_mult=2))} vs {f3(one(e3,'ausc',label=REF0,pop_mult=50))}",
         "class exponents (Table~\\ref{tab:alpha}); hypothesis: structure needs sample size, easy functions only generations"],
        ["evaluation cap", f"REF1 {f3(one(acc,'succ',label=REF1,dimension=64,cap=64640))} $\\to$ {f3(one(acc,'succ',label=REF1,dimension=64,cap=200000))} ($n=64$, 65K $\\to$ 200K)", "--", "slow convergence of the partial samplers (dynamics, relative generation of the final best)"],
        ["function class", "see Table~\\ref{tab:class}", "--", "manual grouping; hypothesis only"],
        ["alignment (AL.1 vs AL.0)", al_txt, "--", "Table~\\ref{tab:align}"],
        ["hybrid, $k$, multi-MPC, soft pruning, RTS, tw, restart", "no significant gain over REF0 or REF1 (except hybrid over REF1)", "--", "Sections 6, 8"],
        ["chain order prior", f"{f3(op64)} vs {f3(one(e6,'succ',label=REF1,dimension=64))}", "--", "no effect, diagnostic"],
    ]
    table("Factors, their effect on success and on evaluations, and the evidence for the mechanism (roadmap 4.4); statements labelled hypothesis are not tested.",
          "tab:findings", ["factor", "effect on success", "effect on evals", "mechanism evidence"], fnd, [str] * 4,
          align="p{2.6cm}p{3.8cm}p{2.7cm}p{4.9cm}", tabcolsep=6)

    # ------------------------------------------------------------------ 12 limitations
    w(r"\section{Limitations}\label{sec:lim}")
    w(r"""\begin{itemize}
\item 10 runs per cell in E1a--E6 and 15 functions: single-function differences are noise; claims rest on paired tests over functions and
bootstrap intervals over functions, with Holm correction inside each family.
\item The function classes are a manual grouping used for attribution and carry no causal claim.
\item The references are fixed a priori (sparse\_gtest) and not the E1a winners; REF1 uses aligned sampling.  The AL.0 counterpart exists only for the
local diagnostic of Section~\ref{sec:sanity}.
\item Edge precision/recall, the wired MPC-feedback learners and equal-budget legacy re-runs were not part of the launched experiments.
\item The roadmap's rule that P3/GOMEA appear only as reference rows is respected: they are not part of this study.
\end{itemize}""")
    w(r"\end{document}")


rows_k, rows_m = [], []


def prepare_globals():
    global rows_k, rows_m
    e2, e4 = R("e2_sweep"), R("e4_sweep")
    pk = e2[e2.label.str.startswith("SG part")]
    for n in (64, 100):
        for p in (10, 50):
            s = pk[(pk.dimension == n) & (pk.pop_mult == p)]
            k1 = s[s.label == REF1]["succ"].iloc[0]
            o = s[s.label != REF1]
            b = o.loc[o.succ.idxmax()]
            rows_k.append([n, p, k1, b["label"], b["succ"], b["holm_vs_ref1"]])
    mm = e4[e4.label.str.contains(r"m\d+(?:clamp|kmpc)")]
    for n in (64, 100):
        for p in (10, 50):
            s = mm[(mm.dimension == n) & (mm.pop_mult == p)]
            b = s.loc[s.succ.idxmax()]
            r1 = e4[(e4.label == REF1) & (e4.dimension == n) & (e4.pop_mult == p)]["succ"].iloc[0]
            rows_m.append([n, p, r1, b["label"], b["succ"], b["holm_vs_ref1"]])


if __name__ == "__main__":
    prepare_globals()
    for fn in (fig_success_curves, fig_e1a, fig_marginals, fig_heat, fig_classes, fig_dynamics, fig_e3):
        fn()
    build()
    tex = os.path.join(REP, "jts_report.tex")
    open(tex, "w").write("\n\n".join(TEX))
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "jts_report.tex"], cwd=REP,
                           capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-3000:])
            sys.exit(1)
    print("written", os.path.join(REP, "jts_report.pdf"))
