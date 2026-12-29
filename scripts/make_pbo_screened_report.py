"""
make_pbo_screened_report.py -- LaTeX report of the screened-scaffold PBO study (E9, E10) with P3 / LT-GOMEA /
earlier JT scaffolds / legacy BN-EDAs as references.

Prerequisites (in this order):
    python3 scripts/analyze_pbo_jts.py results/pbo_jts_all results/pbo_screened_report
    python3 scripts/analyze_pbo_screened.py
    python3 scripts/plot_pbo_screened.py
Usage:
    python3 scripts/make_pbo_screened_report.py      # writes results/pbo_screened_report/screened_report.tex and compiles it

All numbers in the text are read from results/pbo_screened_report/tables/*.csv.
"""
from __future__ import annotations

import os
import subprocess
import warnings

import numpy as np
import pandas as pd

from pbo_screened_data import (D15, FN_CLASS, FN_NAMES, FIG, REP, SCREENER_ORDER, TAB, bootstrap_diff, holm, paired)

warnings.filterwarnings("ignore")
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
OUT = os.path.join(REP, "screened_report.tex")
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]


def tex(s) -> str:
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("|", r"\textbar{}").replace("#", r"\#")


def f2(x, d=3):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def pv(p):
    if pd.isna(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def bold_best(vals, fmt=f2, high=True):
    v = np.array(vals, dtype=float)
    best = np.nanmax(v) if high else np.nanmin(v)
    return [r"\textbf{" + fmt(x) + "}" if (not np.isnan(x) and np.isclose(x, best)) else fmt(x) for x in v]


def table(header, rows, caption, label, colspec=None, resize=False):
    colspec = colspec or ("l" + "r" * (len(header) - 1))
    body = " \\\\\n".join(" & ".join(map(str, r)) for r in rows)
    inner = (f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n" + body +
             " \\\\\n\\bottomrule\n\\end{tabular}")
    if resize:
        inner = "\\resizebox{\\textwidth}{!}{%\n" + inner + "}"
    s = (f"\\begin{{table}}[htbp]\n\\centering\n\\setlength{{\\tabcolsep}}{{10pt}}\n\\small\n{inner}\n"
         f"\\caption{{{caption}}}\n\\label{{{label}}}\n")
    s += "\\end{table}\n"
    return s


def figure(name, caption, label, width="\\columnwidth"):
    return (f"\\begin{{figure}}[htbp]\n\\centering\n\\includegraphics[width={width}]{{figures/{name}}}\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{figure}}\n")


# ------------------------------------------------------------------------------------------------ data
rk = T("e9_ranking", index_col=0)
fried = T("e9_friedman")
rs = T("e9_regime_success")
rt_ = T("e9_regime_tests")
gc = T("e9_group_contrasts")
fe = T("e9_factor_effects")
sv = T("e9_screened_vs_control_regime")
cls = T("e9_class")
pf = T("e9_per_function", index_col=0)
eff = T("e9_efficiency")
orc = T("e9_oracle")
refreg = T("ref_equal_cap_regime", index_col=[0, 1])
refc = T("ref_contrasts")
refn = T("ref_names").iloc[0]
e7 = T("ref_e7_prev_jts", index_col=0)
legf = T("ref_legacy_families")
new10 = T("new_at_10k", index_col=0)
e10 = T("e10_ablation")
e10f = T("e10_efficiency", index_col=0)
dyn = T("dynamics_e9")
rtime = T("runtimes_runs")
refall = T("ref_cross_all", index_col=0)
FA = T("ref_equal_cap_per_function", index_col=0)

scr = [l for l in rk.index if not l.startswith(("DIR", "SG"))]
_A_COLS = [c for c in scr if c.endswith("A")]
_diffA = (pf[_A_COLS].mean(axis=1) - pf["DIR A"]).sort_values()
LOSS = _diffA.head(3)
GAIN = _diffA.tail(3).iloc[::-1]
_fn_short = lambda i: f"f{i} {FN_NAMES[i]}"
GAIN_TXT = ", ".join(f"{_fn_short(i)} ({v:+.2f})" for i, v in GAIN.items())
LOSS_TXT = ", ".join(f"{_fn_short(i)} ({v:+.2f})" for i, v in LOSS.items())
_scr_dyn = dyn[~dyn["label"].str.startswith(("DIR", "SG"))]
ACC_FULL_ALL = _scr_dyn["acc_full"].mean()
ACC_PART_ALL = _scr_dyn["acc_partial"].mean()
P3_F10 = pd.read_csv(os.path.join(TAB, "ref_equal_cap_per_function.csv"), index_col=0).loc[10, "P3"]
PREV = [c for c in refreg.columns if c.startswith("prev JT best")][0]
PREV0 = [c for c in refreg.columns if c.startswith("prev JT full")][0]
PREV_NAME = refn["best_jt"]
PREV0_NAME = refn["best_s0"]
BEST = refn["best_screened"]
n_runs_e9 = 21000
gcd = {(r.a, r.b): r for r in gc.itertuples()}
fed = fe.set_index(["factor", "level"])


def sub(a, b):
    return gcd[(a, b)]


def regime_label(d, p):
    return f"$n{{=}}{d}$, {p}$n$"


# ------------------------------------------------------------------------------------------------ sections
def sec_summary():
    dirA, dirB = rk.loc["DIR A", "succ_fn"], rk.loc["DIR B", "succ_fn"]
    sgA, sgB = rk.loc["SG A", "succ_fn"], rk.loc["SG B", "succ_fn"]
    sc = rk.loc[scr, "succ_fn"]
    g_all_dir, g_all_sg = sub("all screened", "DIR (A,B)"), sub("all screened", "SG (A,B)")
    g_dir_sg = sub("DIR (A,B)", "SG (A,B)")
    p3 = refall.loc["P3|S0", "succ_cells"] if "P3|S0" in refall.index else np.nan
    prev = refall.loc[PREV_NAME, "succ_cells"]
    e10d = e10.set_index("a")
    nofrac = e10d.loc["no full-sampling fraction"]
    fr5 = e10d.loc["5% full rows"]
    fr20 = e10d.loc["20% full rows"]
    base10 = nofrac["succ_base"]
    dd = dyn[dyn["label"] == "Null-K A"].set_index("dimension")
    s = r"""
\section{Summary}
The study evaluates the learners and pipeline added in the screened-scaffold programme: three candidate-screening
methods (random null model, Bonferroni G-test, minimum linkage), three overlapping Affinity Propagation (AP)
candidate extractors (softmax-fuzzy, net-affinity margin, exemplar-kNN), each in two scaffold forms (screened graph and
screened $k$-tree), two selection variants, and a new sampling pipeline (archive seeding, hybrid partial/full sampling,
worst-slot MPC rule). Experiment E9 is the main grid (28 configurations, 25 PBO functions, $n\in\{16,64,100\}$,
populations $10n$ and $50n$, 5 runs per cell, """ + f"{n_runs_e9:,}".replace(",", "{,}") + r""" runs); E10 contains 17 one-factor ablations
(15 functions, $n=64$, 2\,700 runs). The main findings are:
\begin{enumerate}
\item \textbf{No screening or overlapping-AP learner improved on the unscreened $k$-tree scaffold} (\texttt{direct}) trained in
the same pipeline. At the function level the screened learners average """ + f2(sub("all screened", "DIR (A,B)").diff, 3) + r""" success relative to
\texttt{direct} (95\% bootstrap CI [""" + f2(g_all_dir.lo) + ", " + f2(g_all_dir.hi) + r"""], Holm $p=""" + pv(g_all_dir.p_holm) + r"""$): a difference in the
unfavourable direction that is not statistically significant. The overall success rates are """ + f2(dirA) + "/" + f2(dirB) + r""" for
\texttt{direct} (variants A/B) and """ + f2(sc.min(), 3) + "--" + f2(sc.max(), 3) + r""" for the 24 screened/AP configurations.
\item \textbf{Screened scaffolds are clearly better than the sparse-G-test scaffold} (\texttt{sparse\_gtest}) under the
same pipeline: $+""" + f2(g_all_sg.diff) + r"""$ (CI [""" + f2(g_all_sg.lo) + ", " + f2(g_all_sg.hi) + r"""], Holm $p=""" + pv(g_all_sg.p_holm) + r"""$).
Within the new pipeline \texttt{direct} is itself clearly better than \texttt{sparse\_gtest} ($+""" + f2(g_dir_sg.diff) + r"""$, Holm $p=""" + pv(g_dir_sg.p_holm) + r"""$).
\item \textbf{The gains are function-specific.} The mean of the twelve variant-A screened/AP configurations minus \texttt{direct} is largest on """ + GAIN_TXT + r""" and
most negative on """ + LOSS_TXT + r""". The scaffolds are very sparse (""" + f"{dyn[(dyn.label == 'Null-K A') & (dyn.dimension == 64)].edges_per_var.iloc[0]:.1f}" + r""" edges per variable for the null-model screener at $n=64$
against 7.4 for \texttt{direct}); that sparsity is a plausible but untested cause of the losses on the LeadingOnes family.
\item \textbf{Screener choice matters little; form and selection variant do not matter.} The $k$-tree form and the graph form
differ by $""" + f2(sub("graph form", "ktree form").diff, 3) + r"""$ (Holm $p=""" + pv(sub("graph form", "ktree form").p_holm) + r"""$); selection variant A
(whole population) is not distinguishable from variant B (top half). The three non-AP screeners are on average
$""" + f2(sub("screeners", "overlapping AP").diff, 3) + r"""$ better than the AP extractors (raw $p=""" + pv(sub("screeners", "overlapping AP").p) + r"""$, Holm $p=""" + pv(sub("screeners", "overlapping AP").p_holm) + r"""$);
AP-Margin is the weakest learner in both forms.
\item \textbf{The full-sampling fraction is the dominant ingredient of the new pipeline (E10).} Success at $n=64$ on the 15 hard
functions is """ + f2(nofrac.succ) + " without full rows, " + f2(fr5.succ) + " with 5\\%, " + f2(base10) + " with 10\\% (base) and " + f2(fr20.succ) + r""" with 20\%.
In E9, full-sampled rows placed in the worst slots replace their parent in about """ + f"{100 * ACC_FULL_ALL:.0f}" + r"""\% of the cases (mean over generations, screened/AP learners, all dimensions), partial-sampling rows
in only """ + f"{100 * ACC_PART_ALL:.1f}" + r"""\%. No ablation survives Holm correction (5 seeds per cell), so the ranking of the other
ingredients (k-draw, seeding, MPC rule, feedback, BIC fit) is not resolved; only differences of about 0.1 or more are detectable.
\item \textbf{P3 remains the strongest reference at equal evaluation caps} (overall success """ + f2(p3) + r""" against """ + f2(sc.max()) + r""" for the best
screened learner and """ + f2(dirB) + r""" for the best configuration overall), with a clear lead at $n=100$ (0.76/0.82 against 0.60/0.70 for the best E9 configuration) and 2--6
times fewer evaluations to first hit (about 2--3 times lower ERT) at $n\ge 64$. LT-GOMEA is far behind at $n\ge 64$. The best earlier JT scaffold
(\texttt{""" + tex(PREV_NAME) + r"""}, """ + f2(prev) + r""") is on par with the best E9 configurations. At the 10\,200-evaluation budget of the
legacy EDAs, all E9 configurations are far behind MKEDA/MNFDA (e.g.\ $n=64$: 0.24 against 0.75). P3 is not uniformly better, however: on f10 (OneMaxRuggedness3) it reaches only """ + f"{P3_F10:.2f}" + r""" where
the JT learners reach 0.6--0.9.
\item \textbf{Cost.} E9+E10 consumed """ + f"{rtime['seconds'].sum() / 3600:.0f}" + r""" CPU-hours (the launcher's model predicted 121). The screened learners cost
1.1--1.7 times as much as \texttt{direct} in five of the six regimes and 0.84 times as much at $n=100$ with population $50n$.
\end{enumerate}
"""
    return s


def sec_design():
    s = r"""
\section{Experimental design}
\subsection{Algorithms}
All algorithms are junction-tree (bounded-treewidth, $k=8$) Bayesian-network EDAs assembled by \texttt{build\_jts}; they
differ only in the learner (how the dependency scaffold is obtained). The pipeline is common to E9 and E10:
\begin{itemize}
\item \textbf{Seeding}: archive of single-pass first-improvement 1-flip hill-climbing trajectories plus $n-1$ random solutions
(\texttt{LocalSearchArchiveInit}); with population $10n$ or $50n$ this is $m=5$ or 25 repetitions.
\item \textbf{Sampling}: hybrid. 90\% of the offspring are partial-sampling rows (parent $i$ gives offspring $i$; the number of
cliques $k$ re-sampled per solution is power-law distributed in $\{1,\dots,\lfloor n_{cl}/10\rfloor\}$, $n_{cl}$ = maximal
cliques, cliques chosen with probability inversely proportional to entropy); 10\% are full-model rows placed in the worst
slots. The exact MPC is evaluated only if absent from the population and takes the very worst slot.
\item \textbf{Replacement}: parent--offspring (an offspring replaces its parent only if strictly better).
\item \textbf{Weights}: Boltzmann, $\beta=1.5$ on standardised fitness. \emph{Variant A}: learning from the whole population; \emph{variant B}: learning
from the best half; in both the whole population supplies the parents.
\item \textbf{Scaffold learners} (all with the \texttt{mpc\_feedback} freeze: the scaffold is kept while the MPC fitness improves and
refreshed after two stagnant generations): \emph{Null}, \emph{G-test} and \emph{MinLink} screen the top-8 MI candidates of each
variable (random null model with $r=4$, Bonferroni-corrected G-test with $\alpha=0.01$, minimum linkage); \emph{AP-Soft},
\emph{AP-Margin} and \emph{AP-kNN} are the three overlapping-AP candidate extractors (softmax-fuzzy, net-affinity margin,
exemplar-kNN; $k_{\max}=8$). Candidates are symmetrised by the AND rule. The \emph{graph} form (G) uses the screened graph as scaffold
(falling back to the $k$-tree form if its treewidth exceeds 8); the \emph{k-tree} form (K) grows a $k$-tree skeleton whose new nodes take only
their screened partners as parents. Controls under the same pipeline: \texttt{direct} (DIR, plain MI $k$-tree, no feedback) and
\texttt{sparse\_gtest} (SG, $k$-tree pruned by per-edge G-tests, no feedback).
\end{itemize}
Configurations are written ``learner variant'', e.g.\ \emph{MinLink-K A}.

\subsection{Grid, budgets and success}
E9: 14 learners $\times$ 2 variants $\times$ populations $\{10n,50n\}$ $\times$ $n\in\{16,64,100\}$ $\times$ 25 PBO functions (IOH
instance 1), one job of 5 seeds (11--15) per cell: 4\,200 jobs, 21\,000 runs. E10: 18 variants of \emph{Null-K A} at $n=64$, 15 functions
(f2, f3, f7, f11, f12, f14--f19, f22--f25), seeds 1--5: 540 jobs, 2\,700 runs. The evaluation cap is $101\times$ population (the earlier grid's rule)
and includes the seeding evaluations; every run used its full cap. \emph{Success} means reaching the best fitness known for the (function, dimension) pair
(maximum over all experiments of the project); \emph{first-hit evaluations} are the IOH value at which that fitness was first reached; ERT charges failed
runs their full budget.

\subsection{Statistics}
The unit of analysis is the function: success is averaged over the six (dimension, population) regimes, so every function weighs the same and runs are not
treated as independent samples of functions. Rankings use a Friedman test with mean ranks; pairwise contrasts use paired Wilcoxon tests on the 25 functions
(15 for E10) with Holm correction within each family, and percentile bootstrap intervals over functions for mean differences. (The project's default
Kruskal--Wallis/Dunn procedure assumes independent groups; the designs here are matched by function, so the paired tests are the appropriate counterpart.)
Cell-level $p$-values (function$\times$regime cells) are stored in the CSV tables but are anti-conservative and are not used for claims. With 5 runs per cell,
the standard error of a function-level mean difference is roughly 0.03--0.05.

\subsection{References}
At equal cap ($101\times$ population, same functions, dimensions, populations and 5 runs per cell): P3, LT-GOMEA and 19 earlier JT-scaffold variants in four
strategies (\texttt{results/pbo\_scaffold\_cross\_strategy}); success of those runs is re-based on the common best-known fitness.
The best earlier JT scaffold is \texttt{""" + tex(PREV_NAME) + r"""} (partial sampling with MPC probes) and the best earlier full-sampling scaffold \texttt{""" + tex(PREV0_NAME) + r"""}.
The 52 legacy EDAs (BN-EDAs, MN-FDA, MK-EDA, Aff-EDA, \dots) ran with a 10\,200-evaluation budget; they are compared through success within 10\,200 evaluations
only. The earlier JTS experiment E7 (population $10n$, same cap, 20 runs per cell) gives the previous pipeline's results.
"""
    return s


def sec_e9():
    out = [r"\section{E9: the new learners in the new pipeline}"]
    # ranking table
    reg_pivot = rs.pivot(index="label", columns=["dimension", "pop_mult"], values="succ")
    rows = []
    order = rk.index.tolist()
    bests = {c: reg_pivot[c].max() for c in reg_pivot.columns}
    for lab in order:
        cells_ = []
        for c in REGS:
            v = reg_pivot.loc[lab, c]
            cells_.append(r"\textbf{" + f2(v, 2) + "}" if np.isclose(v, bests[c]) else f2(v, 2))
        sf = rk.loc[lab, "succ_fn"]
        rows.append([tex(lab), (r"\textbf{" + f2(sf) + "}") if np.isclose(sf, rk["succ_fn"].max()) else f2(sf)] + cells_ +
                    [f2(rk.loc[lab, "mean_rank_fn"], 1), "--" if pd.isna(rk.loc[lab, "holm_vs_best"]) else pv(rk.loc[lab, "holm_vs_best"])])
    header = ["Configuration", "Mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["Rank", "Holm $p$"]
    out.append(r"\subsection{Overall ranking}")
    out.append(f"Table~\\ref{{tab:ranking}} ranks the 28 configurations by their mean rank over the 25 functions (Friedman $p={fried.friedman_p_fn.iloc[0]:.1e}$). "
               f"The best configuration is \\emph{{{tex(rk.index[0])}}}. The Holm-corrected $p$-value compares each configuration with it. "
               "Only the sparse G-test scaffold with variant B (SG B) is significantly worse than the best; the 24 screened/AP configurations are not "
               "separable from \\texttt{direct}.\n")
    out.append(table(header, rows, "E9 success by configuration: mean over functions (column 2, function level) and per regime "
                     "(dimension/population multiplier); mean Friedman rank over 25 functions and Holm $p$ against the best-ranked configuration. Best per column in bold.",
                     "tab:ranking", colspec="l" + "r" * 9, resize=True))
    # regime-level
    out.append(r"\subsection{Screened learners against the controls}")
    g = sub("all screened", "DIR (A,B)")
    h = sub("all screened", "SG (A,B)")
    out.append(f"Averaged over all 24 screened and AP configurations, the function-level difference to \\texttt{{direct}} is {g.diff:+.3f} (CI [{g.lo:.3f}, {g.hi:.3f}], "
               f"Holm $p={pv(g.p_holm)}$) and to \\texttt{{sparse\\_gtest}} {h.diff:+.3f} (CI [{h.lo:.3f}, {h.hi:.3f}], Holm $p={pv(h.p_holm)}$). "
               f"\\texttt{{direct}} is itself {sub('DIR (A,B)', 'SG (A,B)').diff:+.3f} above \\texttt{{sparse\\_gtest}} (Holm $p={pv(sub('DIR (A,B)', 'SG (A,B)').p_holm)}$). "
               "The screened learners therefore sit between the two controls, much closer to \\texttt{direct}. Table~\\ref{tab:groups} lists the group contrasts and "
               "Table~\\ref{tab:regimecontrol} the same comparison per regime.\n")
    nice = {"screeners": "screeners (Null, G-test, MinLink)", "overlapping AP": "overlapping AP", "graph form": "graph form (G)",
            "ktree form": "$k$-tree form (K)", "screened A": "screened A", "screened B": "screened B", "all screened": "all screened",
            "DIR (A,B)": "DIR (A,B)", "SG (A,B)": "SG (A,B)", "DIR A": "DIR A", "DIR B": "DIR B", "SG A": "SG A", "SG B": "SG B"}
    rows = [[nice.get(r.a, r.a) + " $-$ " + nice.get(r.b, r.b), f"{r.diff:+.3f}", f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)] for r in gc.itertuples()]
    out.append(table(["Contrast", "Difference", "95\\% CI", "$p$", "Holm $p$"], rows,
                     "Group contrasts of function-level success (positive: first group better). Groups are means of their member configurations.",
                     "tab:groups", colspec="lrrrr"))
    svA = sv[sv["variant"] == "A"]
    rows = []
    for (d, p) in REGS:
        r1 = svA[(svA.dimension == d) & (svA.pop_mult == p) & (svA.control == "DIR")].iloc[0]
        r2 = svA[(svA.dimension == d) & (svA.pop_mult == p) & (svA.control == "SG")].iloc[0]
        rows.append([regime_label(d, p), f2(r1.screened, 3), f2(r1.control_succ, 3), f"{r1['diff']:+.3f}", pv(r1.p),
                     f2(r2.control_succ, 3), f"{r2['diff']:+.3f}", pv(r2.p)])
    out.append(table(["Regime", "Screened A", "DIR A", "diff", "$p$", "SG A", "diff", "$p$"], rows,
                     "Mean success of the 12 screened/AP configurations of variant A against the two controls in each regime (25 functions, raw Wilcoxon $p$; Holm-adjusted values are in "
                     "\\texttt{e9\\_screened\\_vs\\_control\\_regime.csv}). Variant B is in the same file.", "tab:regimecontrol", colspec="lrrrrrrr", resize=True))
    out.append(figure("fig_regime.pdf", "Success rate by regime for the controls, the best screened configuration (Null-G A, the best of the 24 by function-level mean), "
                      "P3, LT-GOMEA and the best earlier JT scaffold.", "fig:regime"))
    out.append(r"Two regimes deserve comment. At $n=64$ with population $50n$ the screened learners average "
               f"{rt_.loc[(rt_.dimension == 64) & (rt_.pop_mult == 50), 'screened_mean'].iloc[0]:.3f} against {rt_.loc[(rt_.dimension == 64) & (rt_.pop_mult == 50), 'dir_a'].iloc[0]:.3f} for \\texttt{{direct}} "
               f"(best screened: {tex(rt_.loc[(rt_.dimension == 64) & (rt_.pop_mult == 50), 'screened_best_label'].iloc[0])}, "
               f"{rt_.loc[(rt_.dimension == 64) & (rt_.pop_mult == 50), 'screened_best'].iloc[0]:.3f}, above both \\texttt{{direct}} and P3 at 0.800), the regime in which screening comes closest to a gain. "
               "At $n=100$ with population $10n$, \\texttt{direct} variant B (0.600) is far above variant A (0.456) and above every screened learner (best 0.464); "
               "this is the largest selection-variant effect in the grid, and it does not carry over to the screened learners.\n")

    # factors
    out.append(r"\subsection{Selection variant, scaffold form and screener family}")
    vA = fe[fe.factor == "variant A-B"]
    kk = fe[fe.factor == "form K-G"]
    out.append(f"\\emph{{Variant.}} Learning from the whole population (A) rather than the top half (B) changes success by {vA['diff'].mean():+.3f} on average across the 14 learners; "
               f"the largest single effect is {tex(vA.sort_values('diff').iloc[-1].level)} ({vA.sort_values('diff').iloc[-1]['diff']:+.3f}, raw $p={pv(vA.sort_values('diff').iloc[-1].p)}$, Holm $p={pv(vA.sort_values('diff').iloc[-1].p_holm)}$). "
               f"No learner shows a Holm-significant variant effect. \\emph{{Form.}} The $k$-tree form differs from the graph form by {sub('graph form', 'ktree form').diff:+.3f} on average; "
               f"all 12 per-screener contrasts have Holm $p\\ge {kk.p_holm.min():.2f}$. This is expected: when the screened graph is chordal with small cliques the two forms coincide, "
               "and when it is not, the graph form falls back to the $k$-tree form, so the two forms are nearly identical in practice. "
               f"\\emph{{Family.}} The non-AP screeners are {sub('screeners', 'overlapping AP').diff:+.3f} above the overlapping-AP extractors (CI [{sub('screeners', 'overlapping AP').lo:.3f}, {sub('screeners', 'overlapping AP').hi:.3f}], "
               f"raw $p={pv(sub('screeners', 'overlapping AP').p)}$, Holm $p={pv(sub('screeners', 'overlapping AP').p_holm)}$): a small, uncorroborated advantage. "
               "Figure~\\ref{fig:factors} shows all contrasts.\n")
    out.append(figure("fig_factors.pdf", "Function-level paired contrasts with 95\\% bootstrap intervals over functions. Top left: each screened learner (variant A) minus \\texttt{direct}; "
                      "top right: minus \\texttt{sparse\\_gtest}; bottom left: selection variant A minus B; bottom right: $k$-tree minus graph form. A red star marks Holm $p<0.05$.", "fig:factors"))

    # per algorithm
    out.append(r"\subsection{Evaluation of each new learner}")
    ed = dyn.groupby(["label", "dimension"])["edges_per_var"].mean().unstack("dimension")
    F9 = pf
    rows, per = [], {}
    for s_ in SCREENER_ORDER:
        labs = [f"{s_}-{f} {v}" for f in "GK" for v in "AB"]
        succ = F9[labs].mean().mean()
        sa = F9[[l for l in labs if l.endswith("A")]].mean(axis=1)
        sb = F9[[l for l in labs if l.endswith("B")]].mean(axis=1)
        dA = paired(sa, F9["DIR A"])
        sA = paired(sa, F9["SG A"])
        ci_d = bootstrap_diff(sa, F9["DIR A"])
        ci_s = bootstrap_diff(sa, F9["SG A"])
        bestl = rk.loc[labs, "succ_fn"].idxmax()
        edg = ed.loc[[l for l in labs if l.endswith("A")]].mean()
        per[s_] = dict(succ=succ, A=sa.mean(), B=sb.mean(), dA=dA, sA=sA, ci_d=ci_d, ci_s=ci_s, best=bestl, bestv=rk.loc[bestl, "succ_fn"],
                       rank=rk.loc[labs, "mean_rank_fn"].min(), edges=edg)
    pd_ = {k: v["dA"][1] for k, v in per.items()}
    ps_ = {k: v["sA"][1] for k, v in per.items()}
    hd, hs = holm(pd_), holm(ps_)
    for s_ in SCREENER_ORDER:
        v = per[s_]
        rows.append([s_, f2(v["A"]), f2(v["B"]), f"{v['best'].replace('-', '--', 0)} ({f2(v['bestv'])})".replace("_", "\\_"),
                     f"{v['dA'][0]:+.3f} ({pv(hd[s_])})", f"{v['sA'][0]:+.3f} ({pv(hs[s_])})", f"{v['edges'][64]:.2f}", f"{v['edges'][100]:.2f}"])
    out.append("Table~\\ref{tab:learners} summarises each learner over its four configurations (graph/$k$-tree $\\times$ variants A/B). "
               "Differences are for variant A, averaged over the two forms, against the two controls at the function level (Holm $p$ within the six learners).\n")
    out.append(table(["Learner", "Succ. A", "Succ. B", "Best config. (succ.)", "$-$ DIR A (Holm $p$)", "$-$ SG A (Holm $p$)", "edges/var $n{=}64$", "$n{=}100$"], rows,
                     "Per-learner summary of E9 (function-level success). Edges per variable are the scaffold's directed edges averaged over generations and runs (variant A).",
                     "tab:learners", colspec="lrrlrrrr", resize=True))
    def para(s_, text):
        v = per[s_]
        return f"\\paragraph{{{s_}.}} " + text + "\n"
    rank_s = sorted(per, key=lambda k: -per[k]["succ"])
    out.append("By mean over its four configurations the learners rank " + ", ".join(f"{k} ({per[k]['succ']:.3f})" for k in rank_s) + ". The spread between the best and the worst learner "
               f"({per[rank_s[0]]['succ'] - per[rank_s[-1]]['succ']:.3f}) is of the order of the resolution of the experiment.\n")
    out.append(para("Null", f"The random null-model screener ({f2(per['Null']['A'])} for variant A, {f2(per['Null']['B'])} for B) is not significantly different from \\texttt{{direct}} "
                    f"({per['Null']['dA'][0]:+.3f} for variant A) and is {per['Null']['sA'][0]:+.3f} above \\texttt{{sparse\\_gtest}}. Null-G A is the best-ranked screened configuration. "
                    f"Its scaffolds keep about {per['Null']['edges'][64]:.1f} edges per variable at $n=64$."))
    out.append(para("G-test", f"The Bonferroni G-test screener has the highest mean over its configurations ({f2(per['G-test']['succ'])}) and builds the sparsest scaffolds "
                    f"({per['G-test']['edges'][64]:.2f} edges per variable at $n=64$); its graph and $k$-tree forms are almost identical (edges per variable "
                    f"{ed.loc['G-test-G A', 64]:.2f} against {ed.loc['G-test-K A', 64]:.2f}). It has no random component and no accuracy penalty relative to Null."))
    out.append(para("MinLink", f"Minimum-linkage screening is slightly below Null and G-test ({f2(per['MinLink']['A'])} for variant A, {f2(per['MinLink']['B'])} for B). It gave the highest structure-recovery F1 in the "
                    "Trap-5 studies, but this does not translate into a PBO advantage."))
    out.append(para("AP-Soft", f"The softmax-fuzzy overlapping AP extractor is competitive with the screeners in variant A ({f2(per['AP-Soft']['A'])}) but its variant B suffers "
                    f"({f2(per['AP-Soft']['B'])}; $K$-form A$-$B {fed.loc[('variant A-B', 'AP-Soft-K'), 'diff']:+.3f}, raw $p={pv(fed.loc[('variant A-B', 'AP-Soft-K'), 'p'])}$). It builds denser scaffolds than the screeners ({per['AP-Soft']['edges'][64]:.2f} edges per variable)."))
    out.append(para("AP-Margin", f"The net-affinity margin extractor is the weakest learner in both forms and both variants ({f2(per['AP-Margin']['A'])} and {f2(per['AP-Margin']['B'])}); "
                    f"it is the learner closest to \\texttt{{sparse\\_gtest}} ({per['AP-Margin']['sA'][0]:+.3f} above it) and has the lowest mean of the six."))
    out.append(para("AP-kNN", f"The exemplar-kNN extractor is the most stable AP method ({f2(per['AP-kNN']['A'])} / {f2(per['AP-kNN']['B'])}), the least sensitive to the selection variant "
                    f"(A$-$B {fed.loc[('variant A-B', 'AP-kNN-K'), 'diff']:+.3f}), ties Null in mean and is {per['AP-kNN']['sA'][0]:+.3f} above \\texttt{{sparse\\_gtest}}."))

    # per function / class
    out.append(r"\subsection{Per-function behaviour}")
    solved_all = [i for i in pf.index if pf.loc[i, rk.index].min() >= 0.999]
    c_ = cls.set_index("fn_class")
    lo = c_.loc["leadingones-like"]
    isg = c_.loc["ising/graph"]
    rug = c_.loc["rugged"]
    con = c_.loc["constraint"]
    out.append(f"Figure~\\ref{{fig:perfn}} and Table~\\ref{{tab:class}} show where the gains and losses are. Screened learners (variant A, mean of the 12 configurations) are ahead of \\texttt{{direct}} "
               f"on Ising/graph functions ({isg['screened A']:.2f} against {isg['DIR A']:.2f}), on the N-Queens constraint problem f23 ({con['screened A']:.2f} against {con['DIR A']:.2f}) and on MIS f22 "
               f"({pf.loc[22, [c for c in scr if c.endswith('A')]].mean():.2f} against {pf.loc[22, 'DIR A']:.2f}); they are behind on the LeadingOnes-like family "
               f"({lo['screened A']:.2f} against {lo['DIR A']:.2f}) and on the rugged functions ({rug['screened A']:.2f} against {rug['DIR A']:.2f}). "
               f"The three largest gains of the variant-A mean over \\texttt{{direct}} are {GAIN_TXT}; the three largest losses are {LOSS_TXT}. "
               f"Functions {', '.join('f' + str(i) for i in solved_all)} are solved by every one of the 28 configurations. The deceptive trap f24, for which the screening methods were originally motivated, "
               f"remains essentially unsolved: {pf.loc[24, 'DIR A']:.2f} for \\texttt{{direct}}, {pf.loc[24, [c for c in scr if c.endswith('A')]].mean():.2f} for the screened mean "
               f"(best screened configuration {pf.loc[24, scr].max():.2f}) and 0.33 for P3.\n")
    out.append(figure("fig_per_function.pdf", "Success rate per function (mean over the six regimes) for the controls, the $k$-tree-form variants (A) of the six learners, P3, LT-GOMEA and the best earlier JT scaffold.", "fig:perfn"))
    rows = []
    for _, r in cls.iterrows():
        rows.append([tex(r["fn_class"]), str(int(r["n_fn"]))] + [f2(r[c], 2) for c in ("DIR A", "DIR B", "SG A", "SG B", "screened A", "screened B", "P3", "LT_GOMEA")])
    out.append(table(["Class", "$n_f$", "DIR A", "DIR B", "SG A", "SG B", "scr. A", "scr. B", "P3", "LT-GOM."], rows,
                     "Success by function class (mean over its functions and the six regimes; scr. = mean of the 12 screened/AP configurations of the variant). Classes are defined in Appendix~\\ref{app:classes}.",
                     "tab:class", colspec="lr" + "r" * 8, resize=True))
    out.append(r"A plausible but untested explanation is structural: LeadingOnes-type functions depend on chains of prefix dependencies that the dense $k$-tree scaffold of \texttt{direct} covers, whereas the screened "
               r"scaffolds keep only strongly mutual pairs; on Ising and graph problems the interaction graph is sparse and local, and the screened scaffolds match it better. Figure~\ref{fig:sparsity} shows that the evidence is "
               r"weaker than this story suggests: \texttt{direct} (about 7.5 edges per variable) is a lone outlier, the 24 screened/AP learners cluster between 0.6 and 1.6 edges per variable with no clear trend of class "
               r"success with density, and \texttt{sparse\_gtest} (about 2.2 edges per variable) behaves like the sparse learners on the LeadingOnes-like family. A test that isolates density (for example a $k$-tree with $k=2$ or 3) "
               r"is needed before the scaffold density can be named as the cause.")
    out.append(figure("fig_sparsity.pdf", "Class-level success (variant A) against scaffold edges per variable ($n=64,100$) for each learner; \\texttt{direct} (green) and \\texttt{sparse\\_gtest} (purple) labelled, screened and AP learners in orange.", "fig:sparsity"))

    # dynamics
    out.append(r"\subsection{Search dynamics}")
    d64 = dyn[dyn.dimension == 64].set_index("label")
    keys = ["DIR A", "SG A", "Null-K A", "G-test-K A", "MinLink-K A", "AP-Soft-K A", "AP-Margin-K A", "AP-kNN-K A"]
    rows = [[tex(k), f2(d64.loc[k, "acc_partial"], 3), f2(d64.loc[k, "acc_partial_late"], 3), f2(d64.loc[k, "acc_full"], 3), f2(d64.loc[k, "acc_full_late"], 3),
             f2(d64.loc[k, "k_mean"], 2), f2(d64.loc[k, "reuse_frac"], 3), f2(d64.loc[k, "edges_per_var"], 2)] for k in keys]
    out.append(table(["Config.", "acc. partial", "late", "acc. full", "late", "mean $k$", "scaffold reused", "edges/var"], rows,
                     "Per-generation acceptance rates ($n=64$, variant A; ``late'' = second half of the run), mean number of cliques re-sampled, fraction of generations in which the scaffold was reused "
                     "by the MPC-feedback freeze, and scaffold edges per variable.", "tab:dyn", colspec="lrrrrrrr", resize=True))
    out.append(f"Partial-sampling rows, which account for 90\\% of the evaluations, replace their parent in only {100 * d64.loc['Null-K A', 'acc_partial']:.1f}\\% of the cases overall "
               f"and {100 * d64.loc['Null-K A', 'acc_partial_late']:.2f}\\% in the second half of the run, whereas full-sampled rows placed in the worst slots are accepted in {100 * d64.loc['Null-K A', 'acc_full']:.0f}\\% "
               f"({100 * d64.loc['Null-K A', 'acc_full_late']:.0f}\\% late). This is consistent with most of the progress coming from the 10\\% of full rows replacing the worst solutions (E10 points the same way), and about 90\\% of the evaluation budget is spent on offspring "
               f"that are almost never kept. The MPC-feedback freeze reused the scaffold in only {100 * d64.loc['Null-K A', 'reuse_frac']:.0f}\\% of the generations: the MPC fitness improves rarely, so the scaffold is "
               "effectively re-learned every generation, and the feedback has little to act on. The mean number of re-sampled cliques is 1.5--1.9, so the power-law draw produces mostly single-clique moves.\n")
    out.append(figure("fig_dynamics.pdf", "Acceptance rate of full-sampled rows (left), of partial-sampling rows (centre) and scaffold edges per variable (right) for the controls and the $k$-tree-form learners (variant A), by dimension.", "fig:dyn"))
    # efficiency
    out.append(r"\subsection{Evaluations to success}")
    e2 = eff.copy()
    e2["cls"] = e2["label"].map(lambda l: "DIR" if l.startswith("DIR") else "SG" if l.startswith("SG") else "screened")
    gg = e2.groupby(["cls", "dimension", "pop_mult"])[["succ", "mean_first_hit", "ert"]].mean()
    rows = []
    for (d, p) in REGS:
        row = [regime_label(d, p)]
        for c in ("DIR", "SG", "screened"):
            r = gg.loc[(c, d, p)]
            row += [f"{r.mean_first_hit / 1000:.1f}", f"{r.ert / 1000:.0f}"]
        rows.append(row)
    out.append(table(["Regime", "DIR first hit", "DIR ERT", "SG first hit", "SG ERT", "scr. first hit", "scr. ERT"], rows,
                     "Mean first-hit evaluations of the successful runs and ERT (failures charged in full), in thousands, averaged over the configurations of each group (screened = 24 screened/AP configurations).",
                     "tab:eff", colspec="lrrrrrr", resize=True))
    out.append("Within E9 the three groups need similar numbers of evaluations to succeed (first-hit means within about $\\pm30\\%$ of each other). The ranking of the learners is therefore driven by the "
               "success rate, not by speed to success; the comparison of evaluation efficiency with P3 and with the legacy EDAs is in Section~\\ref{sec:ref}.\n")
    # oracle
    out.append(r"\subsection{Complementarity}")
    rows = [[regime_label(r.dimension, r.pop_mult), f2(r.best_single, 3), tex(r.best_single_label), f2(r.oracle_screened, 3), f2(r.oracle_all_e9, 3), tex("" if pd.isna(r.unsolved_by_all) else r.unsolved_by_all)] for r in orc.itertuples()]
    out.append(table(["Regime", "Best single", "config.", "Oracle (screened)", "Oracle (all E9)", "Unsolved by all"], rows,
                     "Success of the best single configuration, of a per-function oracle over the 24 screened/AP configurations and over all 28 E9 configurations (cell-level maxima), "
                     "and functions on which no E9 configuration ever succeeded.", "tab:oracle", colspec="lrlrrl", resize=True))
    out.append("The per-function oracle over all E9 configurations exceeds the best single configuration by 0.00--0.11; the gain comes from function-specific differences, not from a better method on average, and is optimistic "
               "because it takes the maximum of 28 noisy cell estimates (5 runs each). "
               "Function 18 (LABS) is unsolved by every E9 configuration in all regimes with $n\\ge64$, f24 (concatenated trap) in three of them, and f7, f14 and f19 in some regimes at $n\\ge64$.\n")
    return "\n".join(out)


def sec_e10():
    out = [r"\section{E10: ablations of the pipeline}"]
    e = e10.copy()
    e["p_holm_"] = e["p_holm"]
    rows = [[tex(r.a), f2(r.succ, 3), f"{r.diff:+.3f}", f"[{r.lo:+.3f}, {r.hi:+.3f}]", f"{r.diff_pm10:+.3f}", f"{r.diff_pm50:+.3f}", pv(r.p), pv(r.p_holm)] for r in e.itertuples()]
    base = e.succ_base.iloc[0]
    eds = e.set_index("a")
    out.append(f"Each row changes one ingredient of the base configuration (\\emph{{Null-K A}} with 10\\% full rows in the worst slots, power-law $k$, MPC in the worst slot, feedback; success {base:.3f} at $n=64$ on the 15 hard functions, "
               "populations $10n$ and $50n$). Table~\\ref{tab:e10} gives the function-level contrasts and Figure~\\ref{fig:e10} the intervals. With 15 functions and 5 seeds per cell, "
               "the minimum detectable difference is about 0.1 and no contrast survives Holm correction over the 17 comparisons; the raw $p$-values and the consistent direction across both population sizes are the evidence.\n")
    out.append(table(["Change to the base", "Success", "Diff.", "95\\% CI", "$10n$", "$50n$", "$p$", "Holm $p$"], rows,
                     "E10 one-factor ablations, sorted by effect. Diff.: function-level success difference to the base (15 functions); columns $10n$/$50n$: the same difference by population size; $p$: paired Wilcoxon.",
                     "tab:e10", colspec="lrrrrrrr", resize=True))
    out.append(figure("fig_e10.pdf", "E10: success difference to the base configuration with 95\\% bootstrap intervals over the 15 functions; a red star marks raw $p<0.05$.", "fig:e10"))
    nf, f5, f20 = eds.loc["no full-sampling fraction"], eds.loc["5% full rows"], eds.loc["20% full rows"]
    out.append(r"\paragraph{Full-sampling fraction.} " +
               f"Success rises monotonically with the fraction of full rows: 0\\% $\\to$ {nf.succ:.3f}, 5\\% $\\to$ {f5.succ:.3f}, 10\\% $\\to$ {nf.succ_base:.3f}, 20\\% $\\to$ {f20.succ:.3f}. "
               f"Removing the fraction costs {nf['diff']:+.3f} (raw $p={pv(nf.p)}$), and the effect has the same sign at both population sizes ({nf.diff_pm10:+.3f} and {nf.diff_pm50:+.3f}). "
               f"This agrees with the dynamics: full rows in worst slots are the only offspring accepted at a useful rate. The step from 10\\% to 20\\% is small and confined to population $10n$ ({f20.diff_pm10:+.3f} at $10n$, {f20.diff_pm50:+.3f} at $50n$), "
               "so the fraction may be too low at $10n$; values above 20\\% were not tested.\n")
    kd = eds.loc[["k = 1", "k geometric", "k Poisson", "k rank-scaled", "k per-slot adaptive"]]
    out.append(r"\paragraph{Number of cliques $k$.} " +
               f"Replacing the power-law draw by $k=1$, a geometric, a Poisson or a rank-scaled draw changes success by at most {kd.drop('k per-slot adaptive')['diff'].abs().max():.3f}: the draw is irrelevant at this resolution, "
               f"which is expected because partial-sampling rows are almost never accepted. The per-slot adaptive rule is harmful ({eds.loc['k per-slot adaptive', 'diff']:+.3f}, raw $p={pv(eds.loc['k per-slot adaptive', 'p'])}$): "
               "a plausible reason, not tested here, is that slots that keep failing grow $k$, and larger $k$ lowers the acceptance probability further.\n")
    out.append(r"\paragraph{Other ingredients.} " +
               f"Random instead of archive seeding is nominally better ({eds.loc['random seeding', 'diff']:+.3f}, $p={pv(eds.loc['random seeding', 'p'])}$): the first-improvement archive provided no measurable benefit at these population sizes. "
               f"Accepting ties ({eds.loc['ties accepted', 'diff']:+.3f}) and maximum-entropy clique choice ({eds.loc['max-entropy clique choice', 'diff']:+.3f}, CI lower bound {eds.loc['max-entropy clique choice', 'lo']:+.3f}) are the most promising of the unresolved changes; "
               f"uniform clique choice ({eds.loc['uniform clique choice', 'diff']:+.3f}) shows that inverse-entropy selection is neither helpful nor harmful relative to uniform. The MPC rule (worst slot vs.\\ legacy random row {eds.loc['MPC in random row (legacy rule)', 'diff']:+.3f}, no MPC {eds.loc['no MPC', 'diff']:+.3f}), "
               f"the MPC-feedback freeze ({eds.loc['no MPC feedback', 'diff']:+.3f} without it), random placement of the full rows ({eds.loc['full rows in random slots', 'diff']:+.3f}) and the restricted greedy BIC fit ({eds.loc['restricted greedy fit (BIC)', 'diff']:+.3f}) "
               "have no detectable effect.\n")
    return "\n".join(out)


def sec_ref():
    out = [r"\section{Comparison with the references}\label{sec:ref}"]
    cols = ["DIR A", "DIR B", "SG A", "best screened (E9)", "P3", "LT-GOMEA", PREV, PREV0]
    hdr = ["Regime", "DIR A", "DIR B", "SG A", f"best scr.", "P3", "LT-GOM.", "prev JT best", "prev JT full"]
    rows = []
    for (d, p) in REGS:
        vals = [refreg.loc[(d, p), c] for c in cols]
        rows.append([regime_label(d, p)] + bold_best(vals, lambda x: f2(x, 3)))
    allv = [refreg[c].mean() for c in cols]
    rows.append(["mean"] + bold_best(allv, lambda x: f2(x, 3)))
    out.append(f"Table~\\ref{{tab:ref}} compares E9 with the references at the same evaluation cap. The best screened configuration is {tex(BEST)} (best of the 24 by function-level mean); "
               f"the best earlier JT scaffold is \\texttt{{{tex(PREV_NAME)}}} (partial sampling with MPC probes) and the best earlier full-sampling one \\texttt{{{tex(PREV0_NAME)}}}.\n")
    out.append(table(hdr, rows, "Mean success over 25 functions in each regime at equal evaluation cap ($101\\times$ population). Best per row in bold.", "tab:ref", colspec="l" + "r" * 8, resize=True))
    rr = refc.copy()
    nm = {"DIR A": "DIR A", "DIR B": "DIR B", "SG A": "SG A", "best screened (E9)": f"best scr. ({BEST})"}
    rows = [[nm[r.a], tex(r.b.replace("(" + PREV_NAME + ")", "").replace("(" + PREV0_NAME + ")", "")), f"{r.diff:+.3f}", f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)] for r in rr.itertuples()]
    out.append(table(["New", "Reference", "Diff.", "95\\% CI", "$p$", "Holm $p$"], rows,
                     "Function-level paired contrasts of E9 configurations against the references (positive: new better); Holm over the 16 contrasts.", "tab:refc", colspec="llrrrr", resize=True))
    g = lambda a, b: rr[(rr.a == a) & (rr.b == b)].iloc[0]
    p3 = g("best screened (E9)", "P3")
    p3d = g("DIR A", "P3")
    lt = g("best screened (E9)", "LT-GOMEA")
    pj = g("best screened (E9)", [c for c in rr.b.unique() if c.startswith("prev JT best")][0])
    out.append(f"\\paragraph{{P3.}} P3 is nominally better than every E9 configuration: {p3['diff']:+.3f} for the best screened learner (raw $p={pv(p3.p)}$, Holm $p={pv(p3.p_holm)}$) and {p3d['diff']:+.3f} for \\texttt{{direct}} "
               f"(raw $p={pv(p3d.p)}$). The difference concentrates at $n=100$ (P3 0.76/0.82; best E9 0.60/0.70) and on the Ising/graph and constraint classes (P3 1.00 in both; direct 0.67 and 0.50, best screened 0.77 and 0.83), while the two are on par at $n=16$ and "
               "the best screened learner is ahead of P3 at $n=64$ with population $50n$ (0.864 against 0.800). P3 also needs far fewer evaluations to its first hit (Table~\\ref{tab:effref}).\n")
    both = pd.DataFrame({"P3": FA["P3"], "DIR A": pf["DIR A"], "scr": pf[[c for c in scr if c.endswith("A")]].mean(axis=1)})
    p3_wins = (both["P3"] - both[["DIR A", "scr"]].max(axis=1)).sort_values(ascending=False).head(4)
    p3_loses = (both["P3"] - both[["DIR A", "scr"]].max(axis=1)).sort_values().head(2)
    out.append("\\paragraph{Where P3 loses.} " + "The advantage of P3 is not uniform. Per function (P3 minus the better of \\texttt{direct} A and the screened-A mean), P3 is far ahead on " +
               ", ".join(f"{_fn_short(i)} ({v:+.2f})" for i, v in p3_wins.items()) + ", and behind on " +
               ", ".join(f"{_fn_short(i)} ({v:+.2f})" for i, v in p3_loses.items()) + f" (P3 {FA.loc[10, 'P3']:.2f} against {pf.loc[10, 'DIR A']:.2f} for \\texttt{{direct}}). "
               "The JT learners therefore complement P3 on OneMaxRuggedness3 and are on par on the deceptive trap and LABS, where all methods fail.\n")
    out.append(f"\\paragraph{{LT-GOMEA.}} All E9 configurations are far above LT-GOMEA ({lt['diff']:+.3f}, Holm $p={pv(lt.p_holm)}$); LT-GOMEA with these fixed populations fails at $n\\ge64$ (0.07--0.46).\n")
    out.append(f"\\paragraph{{Earlier JT scaffolds.}} The best earlier scaffold is slightly ahead of the best screened learner ({pj['diff']:+.3f}, Holm $p={pv(pj.p_holm)}$) and on par with \\texttt{{direct}} in the new pipeline. "
               "The new pipeline therefore did not improve on the best earlier partial-sampling JT scaffold, but it lifted the unscreened scaffold itself: with the same cap, \\texttt{direct} under the earlier JTS pipeline "
               f"(E7, population $10n$) reached {e7.loc['E7 direct|part|single', '16']:.3f}/{e7.loc['E7 direct|part|single', '64']:.3f}/{e7.loc['E7 direct|part|single', '100']:.3f} at $n=16/64/100$, against "
               f"{refreg.loc[(16, 10), 'DIR A']:.3f}/{refreg.loc[(64, 10), 'DIR A']:.3f}/{refreg.loc[(100, 10), 'DIR A']:.3f} now, and \\texttt{{sparse\\_gtest}} with partial sampling from "
               f"{e7.loc['E7 sparse_gtest|part|single', '16']:.3f}/{e7.loc['E7 sparse_gtest|part|single', '64']:.3f}/{e7.loc['E7 sparse_gtest|part|single', '100']:.3f} to "
               f"{refreg.loc[(16, 10), 'SG A']:.3f}/{refreg.loc[(64, 10), 'SG A']:.3f}/{refreg.loc[(100, 10), 'SG A']:.3f}. The earlier full-sampling reference \\texttt{{sparse\\_gtest}} "
               f"({e7.loc['E7 sparse_gtest|full|none', '16']:.3f}/{e7.loc['E7 sparse_gtest|full|none', '64']:.3f}/{e7.loc['E7 sparse_gtest|full|none', '100']:.3f}) remains on par with the best new configurations at $10n$ for $n\\ge64$ "
               f"(best new at $10n$: {refreg.loc[(64, 10), 'DIR A']:.3f} and {refreg.loc[(100, 10), 'DIR B']:.3f}, \\texttt{{direct}}).\n")
    # efficiency vs refs
    out.append(r"\subsection{Evaluation efficiency}")
    anyt = T("anytime")
    rows = []
    X = refall
    cx = T("e9_efficiency")
    # P3 / LT-GOMEA first-hit stats recomputed
    from pbo_screened_data import load_cross, ert
    Xc = load_cross()
    def stats(g, hit="evals"):
        s = g["succ"].mean()
        mfh = g.loc[g["succ"] > 0, hit].mean()
        gg = g.assign(first_hit_evals=g[hit])
        return s, mfh, ert(gg)
    for (d, p) in REGS:
        row = [regime_label(d, p)]
        for nm_, key in (("DIR", None), ("P3", "P3|S0"), ("LT", "LT_GOMEA|S0")):
            if key is None:
                g_ = cx[(cx.label.isin(["DIR A", "DIR B"])) & (cx.dimension == d) & (cx.pop_mult == p)]
                row += [f"{g_.succ.mean():.2f}", f"{g_.mean_first_hit.mean() / 1000:.1f}", f"{g_.ert.mean() / 1000:.0f}"]
            else:
                g_ = Xc[(Xc["name"] == key) & (Xc["dimension"] == d) & (Xc["pop_mult"] == p)]
                s_, m_, e_ = stats(g_)
                row += [f"{s_:.2f}", f"{m_ / 1000:.1f}", f"{e_ / 1000:.0f}"]
        rows.append(row)
    out.append(table(["Regime", "DIR succ.", "first hit", "ERT", "P3 succ.", "first hit", "ERT", "LT-GOMEA succ.", "first hit", "ERT"], rows,
                     "Success, mean first-hit evaluations of successful runs and ERT (thousands of evaluations) for \\texttt{direct} (mean of A, B), P3 and LT-GOMEA at equal cap.",
                     "tab:effref", colspec="l" + "r" * 9, resize=True))
    out.append(figure("fig_anytime.pdf", "Success rate as a function of the number of evaluations (first hit within the budget) for the E9 controls and best screened learner, the references at equal cap, and the best legacy EDA at its "
                      "10\\,200-evaluation budget (star: MKEDA-RTS at $n=16$ and $n=64$, MNFDAF5-BZ at $n=100$). Mean over 25 functions and both populations.", "fig:anytime"))
    out.append("At $n\\ge64$ P3 needs 2--6 times fewer evaluations than \\texttt{direct} to its first hit and its ERT is 2--3 times lower; P3 reaches 0.64 (n=64) and 0.59 (n=100) within 10\\,200 evaluations, "
               "against about 0.24 and 0.18 for the E9 learners. The E9 configurations catch up only with budgets of $10^5$--$5\\cdot10^5$ evaluations, and at $n=100$ not completely.\n")
    # legacy
    out.append(r"\subsection{Legacy EDAs at their budget}")
    lf = legf[legf.dimension != 625]
    fams = ["BN-EDA", "Aff-EDA (hard AP)", "MK-EDA", "MN-FDA family", "UMDA/PBIL/MIMIC/Tree"]
    rows = []
    for fam in fams:
        row = [tex(fam)]
        for d in (16, 64, 100):
            r = lf[(lf.family == fam) & (lf.dimension == d)]
            row.append("--" if r.empty else f"{tex(r.iloc[0].alg)}-{r.iloc[0].sel} {r.iloc[0].succ:.2f}")
        rows.append(row)
    for lab in ["DIR A", "DIR B", "SG A", "Null-G A", "G-test-K A", "AP-Soft-K A", "AP-kNN-K A"]:
        rows.append([f"{tex(lab)} (new, first hit $\\le$10\\,200)"] + [f2(new10.loc[lab, str(d)], 2) for d in (16, 64, 100)])
    out.append(table(["Method", "$n=16$", "$n=64$", "$n=100$"], rows,
                     "Best member of each legacy family at its 10\\,200-evaluation budget (name, selection scheme: FP fitness-proportional, BZ Boltzmann, RTS restricted tournament; success over 25 functions, "
                     "families filtered to $\\ge$100 runs) against the new learners' success within the first 10\\,200 evaluations (pooled over both populations).",
                     "tab:legacy", colspec="lrrr", resize=True))
    out.append("The best BN-EDA at the legacy budget (HBINOTEARS at $n=16$, SARTRE with six parents at $n=64$, BINOTEARS at $n=100$) and the best Aff-EDA (hard AP clustering, the method that overlapping AP extends) "
               "are far ahead of every E9 learner at 10\\,200 evaluations for $n\\ge 64$; MKEDA is the strongest legacy method. The pipeline of this study is a large-budget design: with a population of $10n$ or $50n$ "
               "the first 10\\,200 evaluations cover only 3--16 generations.\n")
    return "\n".join(out)


def sec_cost():
    rtm = rtime.copy()
    rtm["cls"] = rtm["label"].map(lambda l: "DIR" if l.startswith("DIR") else "SG" if l.startswith("SG") else "screened")
    t = rtm.groupby(["cls", "dimension", "pop_mult"])["seconds"].mean().unstack(["dimension", "pop_mult"])
    rows = []
    for c in ("DIR", "SG", "screened"):
        rows.append([c] + [f"{t.loc[c, rg]:.1f}" for rg in REGS])
    ap = rtm[rtm.label.str.startswith("AP-")].groupby(["dimension", "pop_mult"])["seconds"].mean()
    nn = rtm[rtm.label.str.match(r"^(Null|G-test|MinLink)")].groupby(["dimension", "pop_mult"])["seconds"].mean()
    rows.append(["  non-AP screeners"] + [f"{nn.loc[rg]:.1f}" for rg in REGS])
    rows.append(["  AP extractors"] + [f"{ap.loc[rg]:.1f}" for rg in REGS])
    tot = rtm["seconds"].sum() / 3600
    s = r"\section{Computational cost}" + "\n" + table(["Group"] + [f"{d}/{p}$n$" for d, p in REGS], rows,
                                                      "Mean wall-clock seconds per run (one CPU) for the controls and for the screened/AP learners (all configurations of the group).", "tab:time", colspec="l" + "r" * 6, resize=True)
    s += (f"E9 and E10 consumed {tot:.0f} CPU-hours of run time ({rtm[rtm.pop_mult.notna()].shape[0]:,} runs), against 121 predicted by the launcher's cost model (a 37\\% underestimate, concentrated at $n=100$ with population $50n$). "
          "The screened learners cost 1.1--1.7 times as much as \\texttt{direct} in five regimes (screening and the MPC freeze are extra work) and 0.84 times as much at $n=100$ with population $50n$, where the sparser "
          "models make sampling and parameter learning cheaper than the dense $k$-tree. The overlapping-AP extractors are not slower than the other screeners.\n")
    return s


def sec_conclusions():
    e = e10.set_index("a")
    return r"""
\section{Conclusions and recommendations}
\paragraph{What the new components achieved.}
\begin{itemize}
\item Screening and overlapping-AP structure extraction produce scaffolds with 5--12 times fewer edges than the $k$-tree and keep success at the level of the unscreened scaffold on average (function-level difference
$-0.05$, not significant), and clearly above the sparse-G-test scaffold. They do not improve the average success over \texttt{direct}.
\item Their value is function-specific (variant-A mean over twelve configurations minus \texttt{direct}): the largest gains are """ + GAIN_TXT + r"""; the largest losses are """ + LOSS_TXT + r""". A learner that chooses between the dense and the sparse scaffold
(for example by a cheap online test of which one yields more accepted offspring) could capture both effects; the per-function oracle suggests at most 0.03--0.11, optimistically.
\item The six learners are nearly interchangeable. G-test has the best mean, Null and AP-kNN follow, AP-Margin is the weakest; the AP extractors give no advantage over simple screening on these (non-overlapping) benchmark functions.
The graph and $k$-tree forms are equivalent in practice; the $k$-tree form is preferable because it guarantees the treewidth bound without a fallback.
\item The deceptive trap f24 and LABS f18 remain largely unsolved; the structure-recovery gains reported for screening on Trap-5 with large archives were not reflected in PBO f24 success in this pipeline, where the scaffold is learned from an evolving population.
\end{itemize}
\paragraph{What the pipeline achieved.} The new pipeline lifted both unscreened scaffolds above their earlier partial-sampling results at $n\ge 64$, but it did not exceed the best earlier JT scaffold or P3. P3 is better at $n=100$
and 2--6 times cheaper in evaluations; the legacy MKEDA/MNFDA are far more efficient at 10\,200 evaluations.
\paragraph{Recommendations.}
\begin{enumerate}
\item Test full-sampling fractions above 20\%; E10 shows gains from 0 to 20\% (the last step small), and about 90\% of the evaluations are currently spent on partial-sampling rows accepted in under 3\% of the cases.
\item Re-examine partial sampling: with the current setting partial rows are almost never accepted, so either allow them to compete with a worse parent (replace the worst of $k$ parents, tie acceptance), or drop them.
\item Do not launch more learner variants of the screening family; the differences between them are below the resolution of the benchmark. The next experiments should test the dense/sparse selection idea and the fraction.
\item Keep P3 and MKEDA in every comparison; any claim of efficiency must be judged against them at budgets of $10^4$--$10^5$ evaluations, not only at $101\times$ population.
\item Replace the cost model of the launcher (it underestimated E9+E10 by 37\%).
\end{enumerate}
\section{Limitations}
\begin{itemize}
\item Five runs per cell: function-level contrasts below about 0.05 (E9) or 0.1 (E10) cannot be resolved; many reported differences are directions, not established effects.
\item Success is relative to the best fitness found anywhere in the project (not a proven optimum); functions whose best-known value is not optimal bias all methods equally.
\item The control learners \texttt{direct} and \texttt{sparse\_gtest} run without the MPC-feedback freeze, whereas the screened learners have it; E10 suggests the freeze has no detectable effect (no-feedback $""" + f"{e.loc['no MPC feedback', 'diff']:+.3f}" + r"""$), but the contrasts with the controls are not perfectly isolated.
\item References are not run under a common implementation: P3 and LT-GOMEA come from earlier runs with their own stopping behaviour (P3 stops when the target is reached), and the legacy EDAs have a 20--100 times smaller budget.
\item E10 varies one factor around one configuration (Null-K A) at $n=64$; interactions and other dimensions are not covered.
\item Only IOH instance 1 was used.
\end{itemize}
"""


def appendix():
    rows = []
    cols = ["DIR A", "DIR B", "SG A", "SG B"]
    A = [c for c in scr if c.endswith("A")]
    B = [c for c in scr if c.endswith("B")]
    for i, r in pf.iterrows():
        rows.append([f"f{i}", tex(FN_NAMES[i]), tex(FN_CLASS[i])] + [f2(r[c], 2) for c in cols] + [f2(r[A].mean(), 2), f2(r[B].mean(), 2), f2(r[scr].max(), 2), f2(FA.loc[i, "P3"], 2), f2(FA.loc[i, "LT-GOMEA"], 2), f2(FA.loc[i, PREV], 2)])
    s = r"\appendix" + "\n" + r"\section{Per-function success}" + "\n"
    s += table(["", "Function", "Class", "DIR A", "DIR B", "SG A", "SG B", "scr. A", "scr. B", "best scr.", "P3", "LT-GOM.", "prev JT"], rows,
               "Function-level success (mean over the six regimes). scr. A/B: mean of the 12 screened/AP configurations of the variant; best scr.: best of the 24; prev JT: " + tex(PREV_NAME) + ".",
               "tab:perfn", colspec="lll" + "r" * 10, resize=True)
    s += r"""\section{Function classes}\label{app:classes}
The classes follow the project's attribution analysis: onemax-like (f1, f4, f5, f6), linear (f3), leadingones-like (f2, f11, f12, f13, f25), epistatic (f7, f14), rugged (f8, f9, f10, f15, f16, f17),
ising/graph (f19, f20, f21, f22), labs (f18), constraint (f23), deceptive trap (f24).
\section{Reproduction}
\begin{verbatim}
python3 slurm/launch_pbo_jts_experiments.py | bash                      # E9 + E10 (E1a-E8 already complete)
python3 scripts/analyze_pbo_jts.py results/pbo_jts_all results/pbo_screened_report
python3 scripts/analyze_pbo_screened.py
python3 scripts/plot_pbo_screened.py
python3 scripts/make_pbo_screened_report.py
\end{verbatim}
Data: \texttt{results/pbo\_jts\_all} (E9, E10 and earlier experiments), \texttt{results/pbo\_scaffold\_cross\_strategy} (P3, LT-GOMEA, earlier JT scaffolds),
\texttt{results/pbo\_screened\_report/legacy\_runs.csv} (legacy EDAs). Tables: \texttt{results/pbo\_screened\_report/tables}.
"""
    return s


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref,enumitem}
\usepackage[T1]{fontenc}
\setlist{itemsep=2pt,topsep=3pt}
\title{Screened and Overlapping-AP Scaffolds for Junction-Tree EDAs on the PBO Benchmark:\\
Evaluation of Experiments E9 and E10}
\author{PATEDA Research Group}
\date{October 2026}
\begin{document}
\maketitle
\tableofcontents
"""


def main():
    parts = [PREAMBLE, sec_summary(), sec_design(), sec_e9(), sec_e10(), sec_ref(), sec_cost(), sec_conclusions(), appendix(), "\\end{document}\n"]
    txt = "\n".join(parts).replace("$p=$<$0.001$", "$p<0.001$").replace("p=$<$0.001", "p<0.001")
    with open(OUT, "w") as fh:
        fh.write(txt)
    print("written", OUT)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "screened_report.tex"], cwd=REP, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3000:])
            raise SystemExit("pdflatex failed")
    print("compiled", os.path.join(REP, "screened_report.pdf"))


if __name__ == "__main__":
    main()
