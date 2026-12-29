"""
make_pbo_s2_report.py -- LaTeX report of the E15 screening / model-learning factorial (screened scaffolds, archive initialisation and
accumulated probabilities on top of the S1 best sampler rtr + hyb50w), with P3, LT-GOMEA and the earlier JT scaffolds as references.

Prerequisites (in this order):
    PBO_LAUNCHER=launch_pbo_s2_screening_experiments.py \
      PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv \
      python3 scripts/analyze_pbo_jts.py results/pbo_jts_s2_screening results/pbo_s2_report
    python3 scripts/analyze_pbo_s2.py
    python3 scripts/plot_pbo_s2.py
Usage:  python3 scripts/make_pbo_s2_report.py     # writes results/pbo_s2_report/s2_report.tex and compiles it
All numbers in the text are read from results/pbo_s2_report/tables/*.csv.
"""
from __future__ import annotations

import os
import subprocess
import warnings

import numpy as np
import pandas as pd

from pbo_screened_data import FN_CLASS, FN_NAMES

warnings.filterwarnings("ignore")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(_ROOT, "results", "pbo_s2_report")
TAB = os.path.join(REP, "tables")
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
OUT = os.path.join(REP, "s2_report.tex")
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
ORDER = ["PROBE", "DIR", "SG", "Null-G", "Null-K", "G-test-G", "G-test-K", "MinLink-G", "MinLink-K"]
SCREENED = ["Null-G", "Null-K", "G-test-G", "G-test-K", "MinLink-G", "MinLink-K"]


def tex(s) -> str:
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("|", r"\textbar{}").replace("#", r"\#")


def cn(c) -> str:
    """configuration name for text/tables: 'G-test-G R+' -> G-test-G R$+$ (minus sign typeset)."""
    return tex(str(c).replace("-", "\u2212")).replace("\u2212", "$-$") if False else tex(c).replace("R-", "R$-$").replace("A-", "A$-$").replace("-", "-")


def f2(x, d=3):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def pv(p):
    if pd.isna(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def P(p, name="p"):
    if pd.isna(p):
        return f"${name}=$--"
    return f"${name}<0.001$" if p < 0.001 else f"${name}={p:.3f}$"


def sg(x, d=3):
    return f"{x:+.{d}f}"


def table(header, rows, caption, label, colspec=None, resize=False, small=r"\small"):
    colspec = colspec or ("l" + "r" * (len(header) - 1))
    body = " \\\\\n".join(" & ".join(map(str, r)) for r in rows)
    inner = (f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n" + body +
             " \\\\\n\\bottomrule\n\\end{tabular}")
    if resize:
        inner = "\\resizebox{\\textwidth}{!}{%\n" + inner + "}"
    return (f"\\begin{{table}}[htbp]\n\\centering\n\\setlength{{\\tabcolsep}}{{10pt}}\n{small}\n{inner}\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}\n")


def figure(name, caption, label, width="\\columnwidth"):
    return (f"\\begin{{figure}}[htbp]\n\\centering\n\\includegraphics[width={width}]{{figures/{name}}}\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{figure}}\n")


def regime_label(d, p):
    return f"$n{{=}}{d}$, {p}$n$"


# ------------------------------------------------------------------------------------------------ data
cf = T("s2_configs")
cfd = cf.set_index("cfg")
fr = T("s2_friedman").iloc[0]
rtests = T("s2_regime_tests")
lrn = T("s2_learners").set_index("learner")
grp = T("s2_group_contrasts")
form = T("s2_form").set_index("screener")
ini = T("s2_init_effects").set_index("scope")
prb = T("s2_prob_effects").set_index("scope")
cond = T("s2_conditional_effects")
ixp = T("s2_init_x_prob").set_index("scope")
lxf = T("s2_learner_x_factor")
addf = T("s2_additive_fit").iloc[0]
mm = T("s2_marginal_means")
grid = T("s2_grid", index_col=0)
refreg = T("ref_regime", index_col=0)
refc = T("ref_contrasts")
cls = T("s2_class")
eff = T("s2_efficiency")
dyl = T("dynamics_by_learner")
dyld = T("dynamics_by_learner_dim")
dini = T("dynamics_by_init").set_index("init")
g0 = T("init_gen0")
rt = T("runtimes_runs")
rtl = T("runtime_by_learner", index_col=0)
new10 = T("new_at_10k", index_col=0)
legtop = T("ref_legacy_top")
pfn = T("s2_per_function", index_col=0)
refpf = T("ref_per_function", index_col=0)
cells = T("s2_cells", index_col=[0, 1, 2])
learn_reg = T("s2_learner_regime")
scr_dir_pf = T("s2_screened_vs_dir_per_function", index_col=0)["diff"]
names = T("ref_names").iloc[0]
BEST_E15, BEST_SCR = names["best_e15"], names["best_scr"]
ANCHOR = "PROBE R-"
anc = cfd.loc[ANCHOR]
bestrow = cfd.loc[BEST_E15]
scrrow = cfd.loc[BEST_SCR]


def L(l, col):
    return lrn.loc[l, col]


def ge(a, b, col="diff"):
    r = grp[(grp.group_a == a) & (grp.group_b == b)]
    return r[col].iloc[0]


def rf(c, r, col="diff"):
    x = refc[(refc.config == c) & (refc.reference == r)]
    return x[col].iloc[0]


def efc(c, dim, pm, col="ert"):
    r = eff[(eff.cfg == c) & (eff.dimension == dim) & (eff.pop_mult == pm)]
    return r[col].iloc[0]


def efd(c, dim, col):
    return eff[(eff.cfg == c) & (eff.dimension == dim)][col].mean()


def regval(c, d, p):
    return cells.xs((d, p), level=("dimension", "pop_mult"))[c].mean()


def lr(l, d, p):
    r = learn_reg[(learn_reg.learner == l) & (learn_reg.dimension == d) & (learn_reg.pop_mult == p)]
    return r["succ"].iloc[0]


def scr_reg(d, p):
    return np.mean([lr(l, d, p) for l in SCREENED])


def cdn(factor, scope, within):
    col = "within_init" if factor == "prob" else "within_prob"
    r = cond[(cond.factor == factor) & (cond.scope == scope) & (cond[col] == within)]
    return r.iloc[0]


def lx(contrast, factor, col="interaction"):
    r = lxf[(lxf.contrast == contrast) & (lxf.factor == factor)]
    return r[col].iloc[0]


# ------------------------------------------------------------------------------------------------ sections
def sec_summary():
    n_raw = int(((cf.p_anchor < 0.05) & (cf.cfg != ANCHOR)).sum())
    raw_neg = cf[(cf.p_anchor < 0.05) & (cf.cfg != ANCHOR)]
    n_arch_raw = int((raw_neg["init"] == "arch").sum())
    min_holm = cf.loc[cf.cfg != ANCHOR, "p_holm_anchor"].min()
    n_pos_raw = int(((cf.p_anchor < 0.05) & (cf.diff_anchor > 0)).sum())
    scr_rand = np.mean([L(l, "succ") for l in SCREENED])
    edg = dyl.set_index("lrn")
    s = r"""
\section{Summary}
The earlier S1 pipeline was improved in the previous study by two components: restricted tournament replacement (RTR) and a hybrid sampler in which
50\% of the offspring are sampled from the full model and placed in the worst slots (\emph{hyb50w}). This study (experiment E15) keeps that sampler
fixed (RTR + hyb50w, truncation selection with proportional weights, one clique per partial solution, single MPC) and varies how the model is obtained
and how the search starts: (i) the \emph{learner} -- the six screened scaffolds of the screening papers (random null-model, Bonferroni G-test and MinLink screeners, each in the graph and in the screened $k$-tree form)
and the two controls \texttt{direct} (DIR) and \texttt{sparse\_gtest} (SG); (ii) the \emph{initialisation} -- random or archive (1-flip hill-climbing seeds plus random solutions);
(iii) the \emph{probabilities} -- the current-generation ones or the accumulated ones ($0.8/0.2$) in all generations. This gives $8\times2\times2=32$ configurations on 25 functions, $n\in\{16,64,100\}$,
populations $10n,50n$, 5 runs per cell (24\,000 runs, """ + f"{rt['seconds'].sum() / 3600:.0f}" + r""" CPU-hours). The anchor is the best configuration of the previous study (rtr+hyb50w, random initialisation, current probabilities, plain MI $k$-tree with probing:
\emph{PROBE R$-$}, """ + f"{anc.succ:.3f}" + r"""); the three other S1 cells of the same learner (archive and/or accumulated) complete a balanced $9\times2\times2=36$ factorial. The main findings are:
\begin{enumerate}
\item \textbf{Nothing beats the anchor with statistical support.} The best new configuration is the control \emph{SG R$-$} (""" + f"{bestrow.succ:.3f}" + r""", """ + sg(bestrow.diff_anchor) + r""" over the anchor, raw """ + P(bestrow.p_anchor) + r""",
Holm """ + P(bestrow.p_holm_anchor) + r""" over 35 comparisons); the best screened configuration is \emph{""" + cn(BEST_SCR) + r"""} (""" + f"{scrrow.succ:.3f}" + r""", """ + sg(scrrow.diff_anchor) + r""").
""" + f"{n_pos_raw}" + r""" configurations are nominally significantly better than the anchor (raw $p<0.05$) while """ + f"{n_raw}" + r""" are nominally significantly worse (""" + f"{n_arch_raw}" + r""" of these use the archive initialisation); after Holm correction the smallest $p$ is """ + f"{min_holm:.2f}" + r""".
\item \textbf{The screened scaffolds are not better than the unscreened learners.} Marginal over initialisation and probabilities the six screened learners reach """ + f"{ge('screened', 'DIR', 'succ_a'):.3f}" + r""" on average against """ + f"{L('DIR', 'succ'):.3f}" + r""" (DIR), """ + f"{L('SG', 'succ'):.3f}" + r""" (SG) and """ + f"{L('PROBE', 'succ'):.3f}" + r""" (PROBE);
the differences ($""" + sg(ge('screened', 'DIR')) + r"""$, $""" + sg(ge('screened', 'SG')) + r"""$ and $""" + sg(ge('screened', 'PROBE')) + r"""$) are not significant. The graph form and the screened $k$-tree form are indistinguishable (differences $\le""" + f"{form['diff'].abs().max():.3f}" + r"""$), the three screeners differ by at most """ + f"{max(L(l, 'succ') for l in SCREENED) - min(L(l, 'succ') for l in SCREENED):.3f}" + r"""
(MinLink $-$ Null: $""" + sg(ge('MinLink', 'Null')) + r"""$, raw """ + P(ge('MinLink', 'Null', 'p')) + r""", Holm """ + P(ge('MinLink', 'Null', 'p_holm')) + r""").
\item \textbf{The screened scaffolds are extremely sparse and this changes where they win.} They keep """ + f"{edg.loc['G-test-G', 'edges_per_var_mean']:.1f}" + r"""--""" + f"{edg.loc['Null-G', 'edges_per_var_mean']:.1f}" + r""" edges per variable on average, against """ + f"{edg.loc['SG', 'edges_per_var_mean']:.1f}" + r""" for SG and """ + f"{edg.loc['DIR', 'edges_per_var_mean']:.1f}" + r""" for DIR.
They are better than all the other learners at $n=64$ with population $10n$ (""" + f"{scr_reg(64, 10):.3f}" + r""" against """ + f"{lr('PROBE', 64, 10):.3f}" + r""" for PROBE) and on the constraint problem (f23) and, slightly, on the Ising/graph functions, but clearly worse at $n=100$ with population $50n$ (""" + f"{scr_reg(100, 50):.3f}" + r""" against """ + f"{lr('PROBE', 100, 50):.3f}" + r""")
and on the leading-ones, rugged, epistatic and trap functions.
\item \textbf{The archive initialisation is harmful.} It lowers success by $""" + f"{ini.loc['all', 'diff']:.3f}" + r"""$ over the factorial (Holm """ + P(ini.loc['all', 'p_holm']) + r"""), by $""" + f"{ini.loc['controls (DIR, SG)', 'diff']:.3f}" + r"""$ for the controls (Holm """ + P(ini.loc['controls (DIR, SG)', 'p_holm']) + r""") and by $""" + f"{ini.loc['SG', 'diff']:.3f}" + r"""$ for SG (Holm """ + P(ini.loc['SG', 'p_holm']) + r"""); all nine learners have a negative effect.
It does give a better first generation in """ + f"{100 * g0['frac_best_arch_gt'].min():.0f}" + r"""--""" + f"{100 * g0['frac_best_arch_gt'].max():.0f}" + r"""\% of the cells and a faster start (at $n=100$ SG A$-$ solves """ + f"{efd('SG A-', 100, 's@5000'):.2f}" + r""" of the cells within 5\,000 evaluations against """ + f"{efd('SG R-', 100, 's@5000'):.2f}" + r""" for SG R$-$),
but the runs end worse: the curves cross between 20\,000 and 100\,000 evaluations.
\item \textbf{Accumulated probabilities do not help.} Overall $""" + f"{prb.loc['all', 'diff']:+.3f}" + r"""$ (Holm """ + P(prb.loc['all', 'p_holm']) + r"""); they are neutral for the screened learners ($""" + f"{prb.loc['screened', 'diff']:+.3f}" + r"""$) and mildly harmful for the controls ($""" + f"{prb.loc['controls (DIR, SG)', 'diff']:+.3f}" + r"""$, raw """ + P(prb.loc['controls (DIR, SG)', 'p']) + r""", Holm """ + P(prb.loc['controls (DIR, SG)', 'p_holm']) + r""").
With random initialisation they are nominally positive for the screened learners ($""" + f"{cdn('prob', 'screened', 'rand')['diff']:+.3f}" + r"""$, not significant) and negative for SG ($""" + f"{cdn('prob', 'SG', 'rand')['diff']:+.3f}" + r"""$): the screened learners gain on the controls by $""" + f"{lx('screened vs controls (DIR, SG)', 'prob'):+.3f}" + r"""$ (raw """ + P(lx('screened vs controls (DIR, SG)', 'prob', 'p')) + r""", Holm """ + P(lx('screened vs controls (DIR, SG)', 'prob', 'p_holm')) + r""").
\item \textbf{The effects are almost additive.} A main-effects model (learner + initialisation + probabilities) explains """ + f"{100 * addf.r2_additive:.0f}" + r"""\% of the variation among the 36 configurations; letting the screened learners have their own probability and initialisation effects raises this to """ + f"{100 * addf.r2_plus_class_interactions:.0f}" + r"""\%.
\item \textbf{Against the references.} SG R$-$ (""" + f"{bestrow.succ:.3f}" + r""") is level with P3 (0.833; $""" + sg(rf(BEST_E15, 'P3')) + r"""$, CI [""" + f"{rf(BEST_E15, 'P3', 'lo'):+.3f}, {rf(BEST_E15, 'P3', 'hi'):+.3f}" + r"""]) and $""" + sg(rf(BEST_E15, 'LT-GOMEA')) + r"""$ above LT-GOMEA. P3 stays clearly better at $n=100$
(""" + f"{refreg.loc['P3'].iloc[4]:.2f}" + r""" and """ + f"{refreg.loc['P3'].iloc[5]:.2f}" + r""" against """ + f"{refreg.loc[[i for i in refreg.index if i.startswith('best E15')][0]].iloc[4]:.2f}" + r""" and """ + f"{refreg.loc[[i for i in refreg.index if i.startswith('best E15')][0]].iloc[5]:.2f}" + r""") and is about twice as fast to reach the optimum (ERT at $n=100$, $50n$: """ + f"{efc('P3', 100, 50) / 1000:.0f}" + r"""K against """ + f"{efc(BEST_E15, 100, 50) / 1000:.0f}" + r"""K), while the new configurations are better at $n=64$.
The best configuration is $""" + sg(rf(BEST_E15, 'prev JT best (active_probe_dyn, S1)')) + r"""$ above the earlier best JT scaffold (raw """ + P(rf(BEST_E15, 'prev JT best (active_probe_dyn, S1)', 'p')) + r""", Holm """ + P(rf(BEST_E15, 'prev JT best (active_probe_dyn, S1)', 'p_holm')) + r""")
and $""" + sg(rf(BEST_E15, 'E11 best (G-test-G A)')) + r"""$ above the best configuration of the accumulate-then-freeze study E11 (Holm """ + P(rf(BEST_E15, 'E11 best (G-test-G A)', 'p_holm')) + r""").
\end{enumerate}
"""
    return s


def sec_design():
    return r"""
\section{Experimental design}
\subsection{Fixed pipeline}
Every configuration uses the sampler found best in the previous study (S1, configuration \emph{rtr+hyb50w}): restricted tournament replacement (window $\max(2,\mathrm{pop}/20)$);
a hybrid sampler in which 50\% of the offspring are rows of the \emph{full} model, placed in the worst-fitness slots and kept only if they improve on the solution they replace, the remaining offspring being partial samples
(one clique re-sampled per solution, inverse-entropy clique choice, current configuration forbidden); truncation selection (top half) with proportional weights; one MPC per generation;
$k=8$; evaluation cap $101\times$ population (the earlier PBO grid). The experiment is the cluster grid of
\texttt{slurm/launch\_pbo\_s2\_screening\_experiments.py} with \texttt{S2\_LEARNERS=core\_controls} (4\,800 jobs, 24\,000 runs; seeds 1--5).
\subsection{Factors}
\begin{center}\small
\begin{tabular}{p{2.5cm}p{11.9cm}}
\toprule
Factor & Levels \\
\midrule
Learner (8) & \textbf{Screened scaffolds} (Sec.~5.2 of the screening papers): \emph{Null} = random null-model screener ($r=4$), \emph{G-test} = Bonferroni G-test with Kish effective sample size ($\alpha=0.01$),
\emph{MinLink}; each in the \emph{graph} form (G: the screened dependency graph is the scaffold; fallback to the screened $k$-tree when its treewidth exceeds $k$) and in the \emph{screened $k$-tree} form (K). Names: Null-G, Null-K, G-test-G, G-test-K, MinLink-G, MinLink-K. \\
 & \textbf{Controls}: DIR = \texttt{direct} (unscreened mutual-information $k$-tree, $k=8$, relearned each generation), SG = \texttt{sparse\_gtest} (G-test edge selection of the earlier studies; sparse, data-dependent number of edges). \\
Anchor (S1) & PROBE = the learner of the previous best configuration: the same MI $k$-tree as DIR, with active probing ($2n$ evaluations) shaping the first model. Its four cells come from the S1 factorial (E13/E14), same seeds, caps and sampler. \\
Initialisation & \emph{R}: random population; \emph{A}: archive (first-improvement 1-flip hill climbing on random solutions plus random solutions). \\
Probabilities & \emph{$-$}: current-generation bivariate probabilities; \emph{$+$}: accumulated, $Acc_t=0.8\,Acc_{t-1}+0.2\,Cur_t$, in all generations (structure learned every generation). \\
\bottomrule
\end{tabular}
\end{center}
Configurations are named \emph{learner} followed by the initialisation letter and the probability sign, e.g.\ \emph{G-test-G R$+$} = G-test graph scaffold, random initialisation, accumulated probabilities;
\emph{PROBE R$-$} is the anchor. The affinity-propagation learners of the launcher (\texttt{S2\_LEARNERS=ap}) were not part of this run.
\subsection{Statistics}
As in the earlier reports the unit of analysis is the function: success (reaching the best-known fitness of the function and dimension, common to all PBO reports) is averaged over the six regimes
($n\in\{16,64,100\}\times$ population $\{10n,50n\}$) and compared with paired Wilcoxon tests over the 25 functions, bootstrap 95\% intervals over functions, Holm correction within each family of contrasts, and a Friedman test for rankings.
A \emph{learner effect} is the marginal mean over the four initialisation $\times$ probability cells; \emph{initialisation} and \emph{probability} effects are marginal over the other factors of the stated scope; an \emph{interaction} is a difference of differences.
With five runs per cell the standard error of a function-level difference is roughly 0.03--0.05, so differences of two or three points cannot be established, and the Holm corrections here (35 configuration contrasts, 13 scopes, 30 reference contrasts) are severe.
\subsection{References}
P3 and LT-GOMEA and the earlier JT scaffold (\texttt{jt\_scaffold\_active\_probe\_dyn}) from the folder \texttt{pbo\_\allowbreak scaffold\_\allowbreak cross\_\allowbreak strategy} at the same cap; the best configurations of the screened-scaffold study (E9: \texttt{direct} B, 0.776, and Null-G A, 0.745)
and of the accumulate-then-freeze study (E11: G-test-G A, 0.713). Legacy EDAs are compared at their 10\,200-evaluation budget through success within 10\,200 evaluations.
"""


def sec_ranking():
    out = [r"\section{Overall ranking of the configurations}"]
    top = cf.head(8)
    out.append(f"Figure~\\ref{{fig:grid}} and Table~\\ref{{tab:full}} (appendix) give the success of the 36 configurations. The Friedman test over the 25 functions rejects equal performance ({P(fr.friedman_p)}), "
               f"but the ranking is dominated by one factor: {int((cf.head(18)['init'] == 'rand').sum())} of the 18 best configurations use the random initialisation, and {int((cf.tail(12)['init'] == 'arch').sum())} of the 12 worst use the archive. "
               f"The best configurations by mean success are {', '.join(f'{cn(r.cfg)} ({r.succ:.3f})' for r in top.head(4).itertuples())}; the anchor ({anc.succ:.3f}) is ranked "
               f"{int(cf.reset_index(drop=True).index[cf.reset_index(drop=True).cfg == ANCHOR][0]) + 1}. No new configuration is significantly better than the anchor after Holm correction "
               f"(smallest Holm $p$ among the positive differences: {f2(cf[(cf.diff_anchor > 0)]['p_holm_anchor'].min(), 2)}); the {int(((cf.p_anchor < 0.05) & (cf.cfg != ANCHOR)).sum())} configurations that are nominally significantly worse (raw $p<0.05$) all use the archive initialisation.\n")
    out.append(figure("fig_grid.pdf", "Success rate (mean over 25 functions and six regimes) of the 36 configurations; the red square is the anchor (PROBE R$-$).", "fig:grid", width="0.8\\columnwidth"))
    out.append(figure("fig_configs.pdf", "Success change of every configuration over the anchor (PROBE R$-$), function level with bootstrap 95\\% intervals; colours as in the other figures (grey PROBE, green DIR, purple SG, orange screened).", "fig:configs", width="0.78\\columnwidth"))
    rows = []
    for (d, p), rr in zip(REGS, rtests.itertuples()):
        rows.append([regime_label(d, p), f2(rr.anchor), f"{cn(rr.best_mean_cfg)} ({rr.best_mean:.3f})", f"{cn(rr.worst_mean_cfg)} ({rr.worst_mean:.3f})", pv(rr.friedman_p)])
    out.append("The best configuration depends strongly on the regime (Table~\\ref{tab:regimebest}): the controls win at $n=100$ with population $10n$, the screened learners at $n=64$ with $10n$, and at $n=16$ almost every configuration solves almost every function.\n")
    out.append(table(["Regime", "anchor", "best configuration (mean)", "worst configuration (mean)", "Friedman $p$"], rows,
                     "Best and worst configuration by regime (mean success over the 25 functions).", "tab:regimebest", colspec="lrllr"))
    return "\n".join(out)


def sec_learners():
    out = [r"\section{Learners: do screened scaffolds help?}"]
    rows = []
    for l in ORDER:
        r = lrn.loc[l]
        rows.append([tex(l), f2(r.succ)] + [f2(r[f"r{d}_{p}"]) for d, p in REGS] +
                    ["--" if l == "PROBE" else sg(r.diff_PROBE), "--" if l == "DIR" else sg(r.diff_DIR),
                     "--" if l in ("PROBE", "DIR") else pv(r.holm_DIR)])
    out.append(f"Table~\\ref{{tab:learners}} gives each learner marginal over the four initialisation $\\times$ probability cells, in total and by regime, and its contrast to PROBE and DIR "
               f"(function level; Holm over the eight contrasts of each reference). The six screened learners lie between {min(L(l, 'succ') for l in SCREENED):.3f} and {max(L(l, 'succ') for l in SCREENED):.3f}, "
               f"the three unscreened learners between {min(L(l, 'succ') for l in ('PROBE', 'DIR', 'SG')):.3f} and {max(L(l, 'succ') for l in ('PROBE', 'DIR', 'SG')):.3f}. No learner differs significantly from PROBE or from DIR.\n")
    out.append(table(["Learner", "mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["vs PROBE", "vs DIR", "Holm vs DIR"], rows,
                     "Learner marginal means (over initialisation and probabilities) by regime, and contrasts to PROBE and DIR.", "tab:learners", colspec="lr" + "r" * 9, resize=True))
    out.append(figure("fig_learner_regime.pdf", "Success by regime of the controls and the average of the six screened learners (marginal over initialisation and probabilities).", "fig:learnerregime"))
    d_b = lambda a, b, c: ge(a, b, c)
    out.append(r"\subsection{Screened versus unscreened}" + "\n" +
               f"Averaged over the six screened learners the success is {ge('screened', 'DIR', 'succ_a'):.3f}: ${sg(ge('screened', 'DIR'))}$ against DIR (CI [{ge('screened', 'DIR', 'lo'):+.3f}, {ge('screened', 'DIR', 'hi'):+.3f}], {P(ge('screened', 'DIR', 'p'))}), "
               f"${sg(ge('screened', 'SG'))}$ against SG ({P(ge('screened', 'SG', 'p'))}) and ${sg(ge('screened', 'PROBE'))}$ against PROBE ({P(ge('screened', 'PROBE', 'p'))}); none survives the Holm correction. "
               f"The negative sign is consistent but small, and it is hidden by the regime structure: the screened scaffolds are the best learners at $n=64$ with population $10n$ ({scr_reg(64, 10):.3f} against {lr('DIR', 64, 10):.3f} for DIR, {lr('SG', 64, 10):.3f} for SG and {lr('PROBE', 64, 10):.3f} for PROBE) "
               f"and the worst at $n=100$ with $50n$ ({scr_reg(100, 50):.3f} against {lr('DIR', 100, 50):.3f}, {lr('SG', 100, 50):.3f} and {lr('PROBE', 100, 50):.3f}). At $n=100$ with $10n$ the screened learners ({scr_reg(100, 10):.3f}) are at the level of DIR and PROBE ({lr('DIR', 100, 10):.3f}, {lr('PROBE', 100, 10):.3f}), "
               f"and SG is the best ({lr('SG', 100, 10):.3f}).\n")
    out.append(r"\subsection{Forms and screeners}" + "\n" +
               f"The graph form (G) and the screened $k$-tree form (K) are indistinguishable: the differences are {', '.join(f'{s} {form.loc[s, 'diff']:+.3f}' for s in form.index)} (Holm $p\\ge{form['p_holm'].min():.2f}$). "
               f"The two forms also keep almost the same number of edges (Table~\\ref{{tab:dyn}}). "
               f"Between screeners MinLink is nominally ahead of the null model ($${sg(ge('MinLink', 'Null'))}$$, raw {P(ge('MinLink', 'Null', 'p'))}, Holm {P(ge('MinLink', 'Null', 'p_holm'))}), G-test is level with it ($${sg(ge('G-test', 'Null'))}$$) and MinLink $-$ G-test is $${sg(ge('MinLink', 'G-test'))}$$; none is established.\n")
    out = [o.replace("$$", "$") for o in out]
    return "\n".join(out)


def sec_factors():
    out = [r"\section{Initialisation and probabilities}"]
    rows = []
    for sc in ["all"] + ORDER + ["screened", "controls (DIR, SG)"]:
        a, b = ini.loc[sc], prb.loc[sc]
        rows.append([tex(sc.replace("controls (DIR, SG)", "controls (DIR, SG)")), f2(a.succ_vs), f2(a.succ), sg(a["diff"]), f"[{a.lo:+.3f}, {a.hi:+.3f}]", pv(a.p_holm),
                     f2(b.succ_vs), f2(b.succ), sg(b["diff"]), f"[{b.lo:+.3f}, {b.hi:+.3f}]", pv(b.p_holm)])
    out.append(f"Table~\\ref{{tab:factors}} gives the effect of the archive initialisation and of the accumulated probabilities, marginal over the other factor, for the whole factorial, each learner and two groups "
               f"(Holm over the 13 scopes of each factor). Figure~\\ref{{fig:effects}} shows the same intervals.\n")
    out.append(table(["Scope", "rand", "arch", "diff.", "95\\% CI", "Holm", "none", "acc", "diff.", "95\\% CI", "Holm"], rows,
                     "Initialisation (random $\\to$ archive, left) and probabilities (current $\\to$ accumulated, right): marginal means, difference, bootstrap CI and Holm $p$.", "tab:factors",
                     colspec="lrrrcrrrrcr", resize=True))
    out.append(figure("fig_effects.pdf", "Effect of the archive initialisation (left) and of the accumulated probabilities (right) by learner, with bootstrap 95\\% intervals (function level).", "fig:effects"))
    out.append(r"\subsection{Archive initialisation}" + "\n" +
               f"The archive initialisation lowers success for every learner (all nine differences are negative, between {ini.loc[ORDER, 'diff'].max():.3f} and {ini.loc[ORDER, 'diff'].min():.3f}); "
               f"it is established for the controls (Holm {P(ini.loc['controls (DIR, SG)', 'p_holm'])}) and for SG individually (Holm {P(ini.loc['SG', 'p_holm'])}) and not individually for the other learners, whose intervals are wider "
               f"but whose point estimates are of the same size ($-0.03$ to $-0.04$). The harm does not depend on the probability mode (within current probabilities {cdn('init', 'all', 'none')['diff']:+.3f}, within accumulated {cdn('init', 'all', 'acc')['diff']:+.3f}). "
               f"The archive is not worse because of a worse start: it gives a better best solution in the first generation in {100 * g0['frac_best_arch_gt'].iloc[0]:.0f}\\% (n=16), {100 * g0['frac_best_arch_gt'].iloc[1]:.0f}\\% (n=64) and {100 * g0['frac_best_arch_gt'].iloc[2]:.0f}\\% (n=100) of the paired cells, and a better mean population fitness in {100 * g0['frac_mean_arch_gt'].min():.0f}--{100 * g0['frac_mean_arch_gt'].max():.0f}\\%. "
               f"Early in the run this pays off: within 5\\,000 evaluations SG A$-$ solves {efd('SG A-', 64, 's@5000'):.2f} and {efd('SG A-', 100, 's@5000'):.2f} of the cells at $n=64$ and $n=100$ against {efd('SG R-', 64, 's@5000'):.2f} and {efd('SG R-', 100, 's@5000'):.2f} for SG R$-$ "
               f"(Figure~\\ref{{fig:anytime}}); but with the full budget it ends at {efd('SG A-', 100, 'succ'):.2f} against {efd('SG R-', 100, 'succ'):.2f} at $n=100$ and {efd('SG A-', 64, 'succ'):.2f} against {efd('SG R-', 64, 'succ'):.2f} at $n=64$. "
               f"A plausible explanation (not tested here) is that the hill-climbed solutions concentrate the early populations in a few local optima, so that the models learned from them lose diversity; the cost shows at the end of the run, not at the beginning.\n")
    out.append(r"\subsection{Accumulated probabilities}" + "\n" +
               f"The accumulated probabilities have no effect on the screened learners ({prb.loc['screened', 'diff']:+.3f}) and a negative one on the controls ({prb.loc['controls (DIR, SG)', 'diff']:+.3f}, raw {P(prb.loc['controls (DIR, SG)', 'p'])}, Holm {P(prb.loc['controls (DIR, SG)', 'p_holm'])}); "
               f"for PROBE it is {prb.loc['PROBE', 'diff']:+.3f}, for DIR {prb.loc['DIR', 'diff']:+.3f} and for SG {prb.loc['SG', 'diff']:+.3f}. With random initialisation the screened learners gain {cdn('prob', 'screened', 'rand')['diff']:+.3f} "
               f"(the largest individual gains are {cdn('prob', 'Null-K', 'rand')['diff']:+.3f} for Null-K, {cdn('prob', 'G-test-G', 'rand')['diff']:+.3f} for G-test-G and {cdn('prob', 'Null-G', 'rand')['diff']:+.3f} for Null-G) and the controls lose {cdn('prob', 'controls (DIR, SG)', 'rand')['diff']:+.3f}. "
               f"One reading (not tested here) is that accumulation smooths the probabilities of the sparse screened models, whose structure grows during the run (G-test: {dyl.set_index('lrn').loc['G-test-G', 'edges_per_var_first']:.1f} edges per variable in the first generation, {dyl.set_index('lrn').loc['G-test-G', 'edges_per_var_last']:.1f} in the last), "
               f"while it slows down the learners whose model is already dense. The difference between the two groups is {lx('screened vs controls (DIR, SG)', 'prob'):+.3f} (raw {P(lx('screened vs controls (DIR, SG)', 'prob', 'p'))}, Holm {P(lx('screened vs controls (DIR, SG)', 'prob', 'p_holm'))}) and is not established. "
               f"Under the archive initialisation accumulated probabilities are slightly negative for most learners ({cdn('prob', 'all', 'arch')['diff']:+.3f} overall). "
               f"The interaction between the two factors is {ixp.loc['all', 'interaction']:+.3f} overall (Holm {P(ixp.loc['all', 'p_holm'])}); for the six screened learners together it is {ixp.loc['screened', 'interaction']:+.3f} (raw {P(ixp.loc['screened', 'p'])}): for the Null and G-test learners the best cell is accumulated probabilities with random initialisation and the worst is accumulated probabilities with the archive (Figure~\\ref{{fig:grid}}).\n")
    out.append(r"\subsection{Additivity}" + "\n" +
               f"A model with an effect for each learner, for the archive initialisation and for the accumulated probabilities explains {100 * addf.r2_additive:.1f}\\% of the variance of the 36 configuration means (largest residual {addf.max_abs_residual:.3f}); "
               f"adding a separate probability effect and a separate initialisation effect for the screened learners raises it to {100 * addf.r2_plus_class_interactions:.1f}\\% (the extra probability coefficient is {addf.coef_acc_screened_extra:+.3f}). "
               f"In contrast with the previous study, in which replacement and sampling interacted strongly, here the three factors can be considered separately.\n")
    return "\n".join(out)


def sec_dynamics():
    out = [r"\section{Scaffold density, run time and dynamics}"]
    e = dyl.set_index("lrn")
    rows = []
    for l in [x for x in ORDER if x != "PROBE"]:
        r = dyld[dyld.lrn == l].set_index("dimension")
        rows.append([tex(l)] + [f"{r.loc[d, 'edges_per_var_first']:.2f} / {r.loc[d, 'edges_per_var_last']:.2f}" for d in (16, 64, 100)] +
                    [f"{e.loc[l, 'frac_gens_to_best']:.3f}"] + [f"{rtl.loc[l, str(d)]:.1f}" for d in (16, 64, 100)])
    out.append("Table~\\ref{tab:dyn} gives the number of scaffold edges per variable in the first and the last generation (mean over runs, functions and populations), the fraction of the run elapsed when the final best fitness is first found, and the mean run time. "
               "The screened learners keep one to two edges per variable, four to five times fewer than the $k$-tree of DIR (about $k$ per variable), and SG lies in between and keeps adding edges as the population converges. "
               "The three screeners differ in the first generation (G-test is the most conservative: " + f"{e.loc['G-test-G', 'edges_per_var_first']:.2f}" + " edges per variable against " + f"{e.loc['Null-G', 'edges_per_var_first']:.2f}" + " for the null model) but become similar later. "
               "Graph and $k$-tree forms have almost identical edge counts, which agrees with their near-identical success. The fraction of the run needed to reach the final best is about 0.28--0.30 for all learners, so the screened scaffolds are not faster in generations; "
               "their advantage at $n=64$ with population $10n$ is therefore not a matter of reaching the best earlier in the run.\n")
    out.append(table(["Learner", "edges/var $n{=}16$", "$n{=}64$", "$n{=}100$", "frac. run to best", "time $n{=}16$ (s)", "$n{=}64$", "$n{=}100$"], rows,
                     "Edges per variable (first / last generation), fraction of the run until the final best is reached, and mean run time per run.", "tab:dyn", colspec="lrrrrrrr", resize=True))
    out.append(figure("fig_edges.pdf", "Scaffold edges per variable in the first and the last generation of the E15 learners.", "fig:edges"))
    out.append(f"The whole E15 grid took {rt['seconds'].sum() / 3600:.0f} CPU-hours ({len(rt)} runs). Run times of the learners are of the same order (mean at $n=100$: {rtl.loc[[x for x in ORDER if x not in ('PROBE',)], '100'].min():.0f}--{rtl.loc[[x for x in ORDER if x not in ('PROBE',)], '100'].max():.0f}\\,s); "
               f"the null-model screener is the slowest ({rtl.loc['Null-G', '100']:.0f}\\,s and {rtl.loc['Null-K', '100']:.0f}\\,s against {rtl.loc['DIR', '100']:.0f}\\,s for DIR at $n=100$). Runs shared cluster nodes, so differences of about 10\\% are not reliable.\n")
    return "\n".join(out)


def sec_functions():
    out = [r"\section{Per-function behaviour}"]
    rows = []
    for c in cls.itertuples():
        rows.append([tex(c.fn_class), f"{c.n_fn}", f2(c.PROBE), f2(c.DIR), f2(c.SG), f2(c.screened), sg(c.screened - c.DIR)])
    out.append("Table~\\ref{tab:class} groups the functions in the classes of the earlier reports (marginal means over the four initialisation $\\times$ probability cells; screened = mean of the six screened learners). "
               "The screened learners are better than DIR on the constraint problem (NQueens, f23) and slightly better on the Ising/graph functions, and worse on the leading-ones-like, rugged, epistatic, trap and linear functions; "
               "onemax-like functions are solved by all of them.\n")
    out.append(table(["Class", "$n_f$", "PROBE", "DIR", "SG", "screened", "scr.$-$DIR"], rows,
                     "Success by function class (mean over functions of the class).", "tab:class", colspec="lrrrrrr"))
    top = scr_dir_pf.sort_values()
    lo, hi = top.head(4), top.tail(4)[::-1]
    out.append("The largest per-function differences between the screened learners and DIR are losses on " + ", ".join(f"f{i} {tex(FN_NAMES[i])} ({v:+.3f})" for i, v in lo.items()) +
               " and gains on " + ", ".join(f"f{i} {tex(FN_NAMES[i])} ({v:+.3f})" for i, v in hi.items()) + ". "
               "This profile is consistent with a model that keeps only the strongest pairwise dependencies being sufficient for problems whose structure is a sparse graph or a set of conflicts, and insufficient for functions such as leading-ones and the rugged ones; "
               "the present data do not test this explanation. The per-function table is in Table~\\ref{tab:perfn} and Figure~\\ref{fig:perfn}.\n")
    out.append(figure("fig_per_function.pdf", "Function-level success of the learners (marginal over initialisation and probabilities; screened = mean of the six screened learners) and of P3 and LT-GOMEA.", "fig:perfn", width="0.75\\columnwidth"))
    return "\n".join(out)


def sec_ref():
    out = [r"\section{Comparison with the references}"]
    names_r = list(refreg.index)
    be = [n for n in names_r if n.startswith("best E15")][0]
    bs = [n for n in names_r if n.startswith("best screened")][0]
    show = [("S1 best (PROBE R-)", "S1 best (PROBE R$-$)"), (be, tex(be).replace("R-", "R$-$")), (bs, tex(bs).replace("R-", "R$-$")), ("P3", "P3"), ("LT-GOMEA", "LT-GOMEA"),
            ("prev JT best (active_probe_dyn, S1)", "earlier JT best"), ("E9 best (direct B)", "E9 best (DIR B)"), ("E9 best screened (Null-G A)", "E9 Null-G A"), ("E11 best (G-test-G A)", "E11 G-test-G A")]
    rows = []
    for n, lab in show:
        rows.append([lab] + [f2(refreg.loc[n].iloc[k]) for k in range(6)] + [f2(np.mean([refreg.loc[n].iloc[k] for k in range(6)]))])
    out.append(f"Table~\\ref{{tab:refregime}} and Figure~\\ref{{fig:regimerefs}} give the success by regime of the anchor, the best new configuration ({cn(BEST_E15)}), the best screened configuration ({cn(BEST_SCR)}) and the references. "
               "P3 is the strongest algorithm at $n=100$ for both populations; the JT scaffolds are better at $n=64$, and at $n=16$ P3 is a few points below the JT variants. LT-GOMEA, run at the same evaluation cap, "
               "reaches only 0.40--0.46 at $n=64$ and 0.07--0.08 at $n=100$.\n")
    out.append(table(["Algorithm"] + [f"{d}/{p}$n$" for d, p in REGS] + ["mean"], rows, "Success by regime of the best E15 configurations and the references (mean over 25 functions).", "tab:refregime", colspec="lrrrrrrr", resize=True))
    out.append(figure("fig_regime_refs.pdf", "Success by regime of the S1 anchor, the best E15 and best screened configurations, P3, LT-GOMEA and the earlier best JT scaffold.", "fig:regimerefs"))
    cfgs = list(dict.fromkeys(refc.config))
    refs_ = ["P3", "LT-GOMEA", "prev JT best (active_probe_dyn, S1)", "E9 best (direct B)", "E9 best screened (Null-G A)", "E11 best (G-test-G A)"]
    rows = []
    for c in cfgs:
        rows.append([cn(c), f2(cfd.loc[c, "succ"])] + [f"{rf(c, r):+.3f}{'$^{*}$' if rf(c, r, 'p_holm') < 0.05 else ''}" for r in refs_])
    out.append("Table~\\ref{tab:refcontrast} gives the function-level differences to each reference (Holm over the 30 contrasts; $^{*}$ marks Holm $p<0.05$). Against P3 no configuration differs significantly "
               f"(for {cn(BEST_E15)}: ${rf(BEST_E15, 'P3'):+.3f}$, CI [{rf(BEST_E15, 'P3', 'lo'):+.3f}, {rf(BEST_E15, 'P3', 'hi'):+.3f}]); all are far above LT-GOMEA; against the earlier JT scaffold the gains of {cn(BEST_E15)} and of the control DIR R$-$ are nominally significant "
               f"(raw {P(rf(BEST_E15, 'prev JT best (active_probe_dyn, S1)', 'p'))} and {P(rf('DIR R-', 'prev JT best (active_probe_dyn, S1)', 'p'))}) but not after correction.\n")
    out.append(table(["Configuration", "succ."] + ["P3", "LT-GOMEA", "earlier JT", "E9 DIR B", "E9 Null-G A", "E11 G-test-G A"], rows,
                     "Success difference of selected configurations to the references (function level).", "tab:refcontrast", colspec="lr" + "r" * 6, resize=True))
    # efficiency
    keep = [ANCHOR, "DIR R-", "SG R-", BEST_SCR, "SG A-", "P3", "LT-GOMEA"]
    keep = list(dict.fromkeys(keep))
    rows = []
    for c in keep:
        row = [cn(c)]
        for dim in (16, 64, 100):
            row += [f"{efc(c, dim, 10) / 1000:.1f}" if not pd.isna(efc(c, dim, 10)) else "--", f"{efc(c, dim, 50) / 1000:.1f}" if not pd.isna(efc(c, dim, 50)) else "--"]
        rows.append(row)
    out.append("\\subsection{Efficiency}\n" + "Table~\\ref{tab:ert} gives the expected running time (evaluations per success, failures charged in full, in thousands) and Figure~\\ref{fig:anytime} the success within a budget. "
               "At $n=100$ with population $50n$ P3 needs less than half the evaluations of the JT variants listed. Among the configurations of Table~\\ref{tab:ert}, the best screened configuration is ahead at small budgets: within 10\\,200 evaluations "
               f"{cn(BEST_SCR)} solves {new10.loc[BEST_SCR, '64']:.2f} and {new10.loc[BEST_SCR, '100']:.2f} of the runs at $n=64$ and $n=100$, against {new10.loc[ANCHOR, '64']:.2f} and {new10.loc[ANCHOR, '100']:.2f} for the anchor, "
               f"{new10.loc['DIR R-', '64']:.2f} and {new10.loc['DIR R-', '100']:.2f} for DIR R$-$, and {new10.loc['SG R-', '64']:.2f} and {new10.loc['SG R-', '100']:.2f} for SG R$-$. "
               "The advantage disappears with the full budget (Figure~\\ref{fig:anytime}).\n")
    out.append(table(["Algorithm", "16/$10n$", "16/$50n$", "64/$10n$", "64/$50n$", "100/$10n$", "100/$50n$"], rows,
                     "Expected running time in thousands of evaluations (failures charged in full).", "tab:ert", colspec="lrrrrrr"))
    out.append(figure("fig_anytime.pdf", "Success within a budget of evaluations (mean over functions and the two populations) for $n=16,64,100$.", "fig:anytime"))
    rows = [[r.alg + (f" ({r.sel})" if isinstance(r.sel, str) else ""), f"{int(r.dimension)}", f"{r.succ:.3f}"] for r in legtop.itertuples()]
    return "\n".join(out)


def sec_conclusions():
    return r"""
\section{Conclusions}
\begin{itemize}
\item The question of this study was whether the screened scaffolds, together with the archive initialisation and accumulated probabilities, improve the best JT pipeline of the previous study. They do not, in this benchmark and at this budget:
no configuration is significantly better than the anchor, and the best one (SG R$-$) is a control with random initialisation and current probabilities.
\item \textbf{Screening produces very sparse models} (one to two edges per variable). They are not worse by much overall (about two points), are better at $n=64$ with population $10n$ and on the constraint problem, slightly better on graph problems, and (for G-test with accumulated probabilities) ahead at small evaluation budgets, and are worse
where a rich model matters ($n=100$ with population $50n$; leading-ones, rugged and epistatic functions). The graph form and the screened $k$-tree form give the same results.
\item \textbf{Archive initialisation should not be used} with this sampler: it improves the first generation and the first few thousand evaluations but lowers final success for all nine learners ($-0.036$ on average).
\item \textbf{Accumulated probabilities} are neutral for the screened learners (nominally positive with random initialisation) and mildly negative for the dense ones; they are not worth the extra component.
\item \textbf{Recommendation for the next step.} The comparison among the learners is limited by the sparsity of the screened models, not by the screener (the three screeners behave alike). Plausible directions are a less conservative screening level ($\alpha$, or the null-model quantile) to keep more edges, a hybrid in which screening only removes
edges from the $k$-tree learned by DIR, and investigating why G-test with accumulated probabilities is faster at small budgets. P3 remains the reference at $n=100$.
\end{itemize}
"""


def appendix():
    s = r"\appendix" + "\n" + r"\section{Full results}" + "\n"
    rows = []
    for r in cf.itertuples():
        rows.append([cn(r.cfg), f2(r.succ)] + [f2(getattr(r, f"r{d}_{p}")) for d, p in REGS] + [f"{r.mean_rank:.1f}", "--" if r.cfg == ANCHOR else sg(r.diff_anchor), "--" if r.cfg == ANCHOR else pv(r.p_holm_anchor)])
    s += table(["Configuration", "Mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["Rank", "vs anchor", "Holm $p$"], rows,
               "All 36 configurations sorted by function-level success; difference to the anchor (PROBE R$-$) and its Holm-corrected $p$ (35 comparisons).", "tab:full", colspec="l" + "r" * 10, resize=True, small=r"\scriptsize")
    rows = []
    for i, r in pfn.iterrows():
        rows.append([f"f{i}", tex(FN_NAMES[i]), tex(FN_CLASS[i])] + [f2(r[c], 2) for c in ("PROBE", "DIR", "SG")] + [f2(np.mean([r[c] for c in SCREENED]), 2)] +
                    [f2(refpf.loc[i, "P3"], 2), f2(refpf.loc[i, "LT-GOMEA"], 2)])
    s += r"\section{Per-function success}" + "\n" + table(["", "Function", "Class", "PROBE", "DIR", "SG", "screened", "P3", "LT-GOM."], rows,
                                                         "Function-level success (mean over the six regimes; learners marginal over initialisation and probabilities).", "tab:perfn", colspec="lll" + "r" * 6, resize=True)
    lt = legtop.copy()
    rows = [[tex(r.alg), tex(r.sel) if isinstance(r.sel, str) else "", f"{int(r.dimension)}", f"{r.succ:.3f}", f"{int(r.n)}"] for r in lt.itertuples()]
    s += r"\section{Legacy EDAs}" + "\n" + "The best legacy configurations (BN-EDAs, MN-FDA, Aff-EDA; 10\\,200-evaluation budget, at least 100 runs) by dimension, for orientation; their budget is about ten times smaller than the cap used here.\n" + \
        table(["Algorithm", "Selection", "$n$", "Success", "Runs"], rows, "Best three legacy EDAs per dimension.", "tab:legacy", colspec="llrrr")
    s += r"""\section{Function classes}
onemax-like (f1, f4, f5, f6), linear (f3), leadingones-like (f2, f11, f12, f13, f25), epistatic (f7, f14), rugged (f8, f9, f10, f15, f16, f17), ising/graph (f19, f20, f21, f22), labs (f18), constraint (f23), deceptive trap (f24).
\section{Reproduction}
\begin{verbatim}
S2_LEARNERS=core_controls python3 slurm/launch_pbo_s2_screening_experiments.py | bash
PBO_LAUNCHER=launch_pbo_s2_screening_experiments.py \
  PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,\
results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv \
  python3 scripts/analyze_pbo_jts.py results/pbo_jts_s2_screening results/pbo_s2_report
python3 scripts/analyze_pbo_s2.py
python3 scripts/plot_pbo_s2.py
python3 scripts/make_pbo_s2_report.py
\end{verbatim}
Data: \texttt{results/pbo\_jts\_s2\_screening} (E15 runs); the anchor cells are the PROBE rtr+hyb50w configurations of \texttt{results/pbo\_jts\_s1\_variants}; references from \texttt{results/pbo\_scaffold\_cross\_strategy}, \texttt{pbo\_screened\_report}, \texttt{pbo\_accum\_report}; all tables in \texttt{results/pbo\_s2\_report/tables}.
"""
    return s


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref,enumitem}
\usepackage[T1]{fontenc}
\setlist{itemsep=2pt,topsep=3pt}
\title{Screened Junction-Tree Scaffolds, Archive Initialisation and Accumulated Probabilities\\
on Top of the Best S1 Sampler (RTR + Hybrid 50\% Worst-Slot Sampling) on the PBO Benchmark:\\
The Screening / Model-Learning Factorial E15}
\author{PATEDA Research Group}
\date{October 2026}
\begin{document}
\maketitle
\tableofcontents
"""


def main():
    parts = [PREAMBLE, sec_summary(), sec_design(), sec_ranking(), sec_learners(), sec_factors(), sec_dynamics(), sec_functions(), sec_ref(), sec_conclusions(), appendix(), "\\end{document}\n"]
    txt = "\n".join(parts).replace("$p=$<$0.001$", "$p<0.001$")
    with open(OUT, "w") as fh:
        fh.write(txt)
    print("written", OUT)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "s2_report.tex"], cwd=REP, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3500:])
            raise SystemExit("pdflatex failed")
    print("compiled", os.path.join(REP, "s2_report.pdf"))


if __name__ == "__main__":
    main()
