"""
make_pbo_kikuchi_report.py -- LaTeX report of E17: the MN-EDA (Kikuchi approximation) variant of the best S1 configuration rtr + hyb50w -- structure learners for the independence
graph, Gibbs sweeps, maximal cliques and the prior of the region marginals -- with P3, LT-GOMEA and the best JT scaffolds as references.

Prerequisites (in this order):
    PBO_LAUNCHER=launch_pbo_kikuchi_experiments.py \\
      PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv,results/pbo_s2_v2_report/all_runs.csv,results/pbo_bhc_v2_report/all_runs.csv \\
      python3 scripts/analyze_pbo_jts.py results/pbo_jts_kikuchi_v2 results/pbo_kikuchi_report
    python3 scripts/analyze_pbo_kikuchi.py
    python3 scripts/plot_pbo_kikuchi.py
Usage:  python3 scripts/make_pbo_kikuchi_report.py     # writes results/pbo_kikuchi_report/kikuchi_report.tex and compiles it
All numbers in the text are read from results/pbo_kikuchi_report/tables/*.csv.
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
REP = os.path.join(_ROOT, "results", "pbo_kikuchi_report")
TAB = os.path.join(REP, "tables")
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
OUT = os.path.join(REP, "kikuchi_report.tex")
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
GRAPH16 = ["chi75", "chi05", "chi01", "chi001", "fdr05", "mi3", "mi6", "gtest", "rand", "minlink", "apsoft", "apknn", "ktree8", "ktree4", "sk_gtest", "sk_rand"]
ANCHORS = ["chi75", "gtest", "ktree8"]
VARIANTS = ["gs3", "gs30", "max", "sc"]
KIK = GRAPH16 + [f"{a}+{v}" for a in ANCHORS for v in VARIANTS]
FAMS = ["chi-square", "MI k-NN", "screener", "k-tree", "screened k-tree"]
FAMILY = {**{c: "chi-square" for c in ("chi75", "chi05", "chi01", "chi001", "fdr05")}, **{c: "MI k-NN" for c in ("mi3", "mi6")},
          **{c: "screener" for c in ("gtest", "rand", "minlink", "apsoft", "apknn")}, **{c: "k-tree" for c in ("ktree8", "ktree4")},
          **{c: "screened k-tree" for c in ("sk_gtest", "sk_rand")}}
BASE = "baseline"
VLAB = {"gs3": "3 Gibbs sweeps", "gs30": "30 Gibbs sweeps", "max": "maximal cliques only", "sc": "scaled prior"}


def tex(s) -> str:
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("|", r"\textbar{}").replace("#", r"\#").replace("+", "+")


def cn(c) -> str:
    return tex(c).replace("R-", "R$-$").replace("R+", "R$+$")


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
    inner = (f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n" + body + " \\\\\n\\bottomrule\n\\end{tabular}")
    if resize:
        inner = "\\resizebox{\\textwidth}{!}{%\n" + inner + "}"
    return f"\\begin{{table}}[htbp]\n\\centering\n\\setlength{{\\tabcolsep}}{{10pt}}\n{small}\n{inner}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}\n"


def figure(name, caption, label, width="\\columnwidth"):
    return f"\\begin{{figure}}[htbp]\n\\centering\n\\includegraphics[width={width}]{{figures/{name}}}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{figure}}\n"


def regime_label(d, p):
    return f"$n{{=}}{d}$, {p}$n$"


# ------------------------------------------------------------------------------------------------ data
cf = T("kik_configs")
cfd = cf.set_index("cfg")
fr = T("kik_friedman").iloc[0]
rtests = T("kik_regime_tests")
gvc = T("kik_graph_vs_chi75").set_index("cfg")
fams = T("kik_families")
var = T("kik_variants")
vreg = T("kik_variants_regime")
refreg = T("ref_regime", index_col=0)
refc = T("ref_contrasts")
eff = T("kik_efficiency")
cls = T("kik_class").set_index("fn_class")
dyn = T("dynamics_by_cfg", index_col=0)
dyd = T("dynamics_by_cfg_dim")
rt = T("runtimes_runs")
rtc = T("runtime_by_cfg", index_col=0)
rts = T("runtime_summary", index_col=0)
new10 = T("new_at_10k", index_col=0)
pfn = T("kik_per_function", index_col=0)
refpf = T("ref_per_function", index_col=0)
names = T("ref_names").iloc[0]
BEST, WORST = names["best"], names["worst"]
base = cfd.loc[BASE]
sgr = cfd.loc["SG R+"]
kik = cf[cf.cfg.isin(KIK)]
best = cfd.loc[BEST]
g16 = cf[cf.cfg.isin(GRAPH16)]


def rf(c, r, col="diff"):
    x = refc[(refc.config == c) & (refc.reference == r)]
    return x[col].iloc[0]


def efc(c, dim, pm, col="ert"):
    r = eff[(eff.cfg == c) & (eff.dimension == dim) & (eff.pop_mult == pm)]
    return r[col].iloc[0]


def efd(c, dim, col):
    return eff[(eff.cfg == c) & (eff.dimension == dim)][col].mean()


def vv(anchor, variant, col="diff"):
    r = var[(var.anchor == anchor) & (var.variant == variant)]
    return r[col].iloc[0]


def fm(a, b="baseline", col="diff"):
    r = fams[(fams.group_a == a) & (fams.group_b == b)]
    return r[col].iloc[0]


def famsucc(f):
    return cfd.loc[[c for c in GRAPH16 if FAMILY[c] == f], "succ"].mean()


# ------------------------------------------------------------------------------------------------ sections
def sec_summary():
    n_raw = int(((kik.p_base < 0.05) & (kik.diff_base < 0)).sum())
    n_holm = int(((kik.p_holm_base < 0.05) & (kik.diff_base < 0)).sum())
    n_pos = int((kik.diff_base > 0).sum())
    g = gvc
    return r"""
\section{Summary}
This report analyses experiment E17: the junction-tree scaffold Bayesian network of the best S1 configuration (restricted tournament replacement plus a hybrid sampler with 50\% full-model rows in the worst slots, \emph{rtr+hyb50w}, PROBE scaffold; the \emph{baseline}) is replaced by the Markov-network model of the MN-EDA, a Kikuchi approximation $k(x)=\prod_R p(x_R)^{c_R}$ over the cliques of an independence graph (Santana, 2005).
Full rows are obtained with the MN-EDA Gibbs sampler (10 sweeps of the $n$ variables, started from the current solution of the slot), partial rows by re-sampling one region per solution (inverse-entropy choice, current configuration forbidden, regions drawn from their marginals), there is no MPC, and the rest of the pipeline is the baseline.
The study varies the \emph{structure learner} of the independence graph (16 learners: the paper's chi-square test at four levels and with FDR control, MI nearest neighbours, five post-selection screeners, MI $k$-trees and screened $k$-trees), and, on three anchor graphs (chi75, gtest, ktree8), the number of Gibbs sweeps, the use of maximal cliques only and the prior of the region marginals: 28 configurations on 25 functions, $n\in\{16,64,100\}$, populations $10n,50n$, 5 runs per cell (""" + f"{len(rt):,}" + r""" runs, """ + f"{rt['seconds'].sum() / 3600:.0f}" + r""" CPU-hours). The baseline (""" + f"{base.succ:.3f}" + r""") and the best JT configuration SG R$+$ (""" + f"{sgr.succ:.3f}" + r""") are taken from the second round of E15. The main findings are:
\begin{enumerate}
\item \textbf{No Kikuchi configuration beats the baseline.} The 28 configurations range from """ + f"{kik.succ.min():.3f}" + r""" (""" + cn(WORST) + r""") to """ + f"{kik.succ.max():.3f}" + r""" (""" + cn(BEST) + r"""), i.e. between """ + sg(kik.diff_base.max()) + r""" and """ + sg(kik.diff_base.min()) + r""" against the baseline; """ + f"{n_pos}" + r""" configurations are above it. """ + f"{n_raw}" + r""" differences are nominally significant (raw $p<0.05$) and """ + f"{n_holm}" + r""" after Holm correction over the 28 comparisons (all of them dense $k$-tree configurations).
\item \textbf{The prior of the region marginals has the largest effect.} The paper's prior (a pseudo-count of one in every cell) weighs more as the region tables grow. Replacing it by one pseudo-count per region (\emph{sc}) improves the three anchors by """ + sg(vv('all three', 'sc')) + r""" on average (CI [""" + f"{vv('all three', 'sc', 'lo'):+.3f}, {vv('all three', 'sc', 'hi'):+.3f}" + r"""], Holm """ + P(vv('all three', 'sc', 'p_holm')) + r"""): chi75 """ + sg(vv('chi75', 'sc')) + r""", gtest """ + sg(vv('gtest', 'sc')) + r""" and, for the dense $k$-tree with 9-variable regions, ktree8 """ + sg(vv('ktree8', 'sc')) + r""" (Holm """ + P(vv('ktree8', 'sc', 'p_holm')) + r"""). The best configuration, """ + cn(BEST) + r""", is the paper's graph with the scaled prior.
\item \textbf{Sparse graphs are better than dense ones.} Against the paper's learner (chi75, """ + f"{cfd.loc['chi75', 'succ']:.3f}" + r"""), the null-model screener reaches """ + f"{cfd.loc['rand', 'succ']:.3f}" + r""" (""" + sg(g.loc['rand', 'diff']) + r""", raw """ + P(g.loc['rand', 'p']) + r""", Holm """ + P(g.loc['rand', 'p_holm']) + r"""), MI nearest neighbours with three neighbours """ + f"{cfd.loc['mi3', 'succ']:.3f}" + r""" and the other screeners """ + f"{min(cfd.loc[c, 'succ'] for c in ('gtest', 'minlink', 'apknn', 'apsoft')):.3f}--{max(cfd.loc[c, 'succ'] for c in ('gtest', 'minlink', 'apknn', 'apsoft')):.3f}" + r""", while the dense MI $k$-tree with $k=8$ is the worst graph (""" + f"{cfd.loc['ktree8', 'succ']:.3f}" + r""", """ + sg(g.loc['ktree8', 'diff']) + r""" against chi75). The strictness of the chi-square test has a small effect (""" + f"{cfd.loc['chi75', 'succ']:.3f}" + r""" at level 0.75 to """ + f"{cfd.loc['chi001', 'succ']:.3f}" + r""" at 0.001, not significant). No difference between graph learners is significant after Holm correction.
\item \textbf{Gibbs sweeps and clique restriction.} Three sweeps are worse than ten (mean """ + sg(vv('all three', 'gs3')) + r""", Holm """ + P(vv('all three', 'gs3', 'p_holm')) + r"""); thirty are not different (""" + sg(vv('all three', 'gs30')) + r""") and cost about """ + f"{rtc.loc['chi75+gs30', '100'] / rtc.loc['chi75', '100']:.1f}" + r""" times more time at $n=100$. Offering only maximal cliques to the partial sampler makes no difference (""" + sg(vv('all three', 'max')) + r""").
\item \textbf{By regime.} At $n=16$ most configurations are at the level of the baseline. At $n=64$ with population $10n$ """ + f"{int(rtests.n_above_base.iloc[2])}" + r""" configurations are above the baseline (best """ + cn(rtests.best_kik.iloc[2]) + r""", """ + f"{rtests.best_kik_mean.iloc[2]:.3f}" + r""" against """ + f"{rtests.baseline.iloc[2]:.3f}" + r"""); at the other regimes with $n\ge64$ none is. At $n=100$ with population $50n$ the best Kikuchi configuration reaches """ + f"{refreg.loc[BEST].iloc[5]:.3f}" + r""" against """ + f"{refreg.loc[BASE].iloc[5]:.3f}" + r""" for the baseline and """ + f"{refreg.loc['P3'].iloc[5]:.3f}" + r""" for P3.
\item \textbf{The reference algorithms.} """ + cn(BEST) + r""" is """ + sg(rf(BEST, 'P3')) + r""" against P3 (CI [""" + f"{rf(BEST, 'P3', 'lo'):+.3f}, {rf(BEST, 'P3', 'hi'):+.3f}" + r"""]), """ + sg(rf(BEST, 'prev JT best (active_probe_dyn, S1)')) + r""" against the earlier JT scaffold, """ + sg(rf(BEST, 'SG R+')) + r""" against SG R$+$ and """ + sg(rf(BEST, 'LT-GOMEA')) + r""" against LT-GOMEA (Holm """ + P(rf(BEST, 'LT-GOMEA', 'p_holm')) + r""").
\end{enumerate}
"""


def sec_design():
    return r"""
\section{Experimental design}\label{sec:design}
\subsection{The Kikuchi variant of rtr+hyb50w}
\textbf{Model.} Each generation the model is learned from the selected population (top half, proportional weights). An independence graph over the variables is learned by one of the learners below; its maximal cliques form the set $R_0$, which is closed under intersection and given integer counting numbers $c_R=1-\sum_{S\supset R}c_S$ so that every variable has total counting number one (Santana, 2005, Algorithms 1--2); regions with $c_R=0$ are dropped
(regions of negative counting number are the overlaps). The region marginals $p(x_R)$ are estimated from the selected solutions with a Laplace prior. The Kikuchi approximation is not normalised, so sampling is done by Gibbs sampling from its local conditionals.
\textbf{Full rows (50\% of the offspring, in the worst slots).} The chain of a full row starts from the current solution of its slot and runs 10 sweeps of the $n$ variables in random order (all chains in parallel). \textbf{Partial rows (the other 50\%).} For each parent one region is chosen with probability proportional to one minus its normalised entropy (all regions, including the overlaps), and its configuration is replaced by one drawn from the region marginal, different from the current one.
There is no MPC, no learner-side evaluation, and the replacement is restricted tournament replacement; the evaluation cap is $101\times$ population. The implementation was checked by unit tests (identical output of the fast Gibbs sampler and the original MN-EDA sampler, convergence of the sampler to the normalised Kikuchi distribution on a small model, partial sampling changing exactly one region to a different configuration, region choice following the entropy weights).
\subsection{Factors}
\begin{center}\small
\begin{tabular}{p{2.3cm}p{12.2cm}}
\toprule
Learner & Independence graph \\
\midrule
chi75, chi05, chi01, chi001 & chi-square test of pairwise independence at level 0.75 (the paper's), 0.05, 0.01, 0.001, then the 9 highest-MI neighbours of every variable (neighbourhood cap) \\
fdr05 & chi-square test with Benjamini--Hochberg false-discovery-rate control at 0.05, same cap \\
mi3, mi6 & no test: the 3 (6) highest-MI neighbours of every variable \\
gtest, rand, minlink & Bonferroni G-test with Kish effective sample size ($\alpha=0.01$), random null-model, and clique-cohesion screeners over the top-8 MI candidates, AND-rule graph \\
apsoft, apknn & overlapping affinity-propagation screeners (soft-max memberships; exemplar-weighted MI) over the top-8 candidates \\
ktree8, ktree4 & MI-guided $k$-tree, $k=8$ ($k=4$): the regions are the $(k+1)$-cliques, i.e.\ a junction-tree Kikuchi model \\
sk\_gtest, sk\_rand & screened $k$-tree ($k=8$), grown on the G-test (null-model) screened graph \\
\midrule
Variant (anchors chi75, gtest, ktree8) & \textbf{gs3 / gs30}: 3 / 30 Gibbs sweeps instead of 10; \textbf{max}: only maximal cliques are offered to the partial sampler; \textbf{sc}: scaled prior of the region marginals, one pseudo-count per region instead of one per cell (for a 9-variable region, 512 cells, and 320 selected solutions the paper's prior holds more than half of the mass of the table). \\
\bottomrule
\end{tabular}
\end{center}
Variants are named \emph{anchor}+\emph{variant}, e.g.\ \emph{ktree8+sc}.
\subsection{Baseline, references and statistics}
The \textbf{baseline} is rtr+hyb50w with the PROBE Bayesian-network scaffold (PROBE R$-$ of the second round of E15, same sampler, caps and seeds); \textbf{SG R$+$} is the best JT configuration of that round. P3, LT-GOMEA and the earlier JT scaffold (\texttt{jt\_scaffold\_active\_probe\_dyn}) are taken at the same cap.
Statistics are those of the earlier reports: the unit is the function (success averaged over the six regimes $n\in\{16,64,100\}\times\{10n,50n\}$), paired Wilcoxon tests over the 25 functions, bootstrap 95\% intervals over functions, Holm correction within each family of contrasts, and a Friedman test for rankings. With five runs per cell a function-level difference has a standard error of roughly 0.03--0.05, and the corrections here (28 comparisons with the baseline) are severe.
"""


def sec_ranking():
    out = [r"\section{Overall ranking}"]
    rk = cf[cf.cfg.isin(KIK + [BASE])].sort_values("succ", ascending=False).reset_index(drop=True)
    out.append(f"Table~\\ref{{tab:full}} (appendix) and Figure~\\ref{{fig:configs}} give the success of the 28 configurations. The Friedman test over the 25 functions rejects equal performance of the configurations and the baseline ({P(fr.friedman_p)}) and among the 28 configurations alone ({P(fr.friedman28_p)}). "
               f"The best configurations by mean success are {', '.join(f'{cn(r.cfg)} ({r.succ:.3f})' for r in rk.drop(rk.index[rk.cfg == BASE]).head(5).itertuples())}; the baseline ({base.succ:.3f}) is ranked first of the 29. "
               f"The four worst are {', '.join(cn(c) for c in rk.tail(4).cfg)}, i.e. the dense $k$-tree graph ($k=8$) with the paper's prior in all its sampler variants (mean success {np.mean([cfd.loc[c, 'succ'] for c in ('ktree8', 'ktree8+gs3', 'ktree8+gs30', 'ktree8+max')]):.3f}). "
               f"{int(((kik.p_holm_base < 0.05) & (kik.diff_base < 0)).sum())} configurations are significantly below the baseline after Holm correction (smallest Holm $p={kik.p_holm_base.min():.3f}$), all dense $k$-trees; the best {cn(BEST)} is {sg(best.diff_base)} below it (raw {P(best.p_base)}, Holm {P(best.p_holm_base)}).\n")
    out.append(figure("fig_configs.pdf", "Success change of every configuration over the baseline (rtr+hyb50w with the PROBE scaffold), function level with bootstrap 95\\% intervals (colours by family of graph learner; variants on the anchors take the colour of their anchor).", "fig:configs", width="0.78\\columnwidth"))
    rows = []
    for (d, p), rr in zip(REGS, rtests.itertuples()):
        rows.append([regime_label(d, p), f2(rr.baseline), f2(rr.sg), f"{cn(rr.best_kik)} ({rr.best_kik_mean:.3f})", f"{cn(rr.worst_kik)} ({rr.worst_kik_mean:.3f})", f"{int(rr.n_above_base)}", pv(rr.friedman_p)])
    out.append("Table~\\ref{tab:regimebest} gives the baseline, SG R$+$, the best and the worst configuration by regime and the number of Kikuchi configurations above the baseline. At $n=16$ the configurations cannot be ranked; at $n=64$ and $n=100$ the differences are large "
               f"(worst configuration {rtests.worst_kik_mean.iloc[2:].min():.3f}--{rtests.worst_kik_mean.iloc[2:].max():.3f}), and only at $n=64$ with population $10n$ are some configurations above the baseline.\n")
    out.append(table(["Regime", "baseline", "SG R$+$", "best configuration (mean)", "worst configuration (mean)", "above base.", "Friedman $p$"], rows,
                     "Baseline, SG R$+$ and best and worst Kikuchi configuration by regime (mean success over 25 functions); ``above base.'' = number of the 28 configurations above the baseline; Friedman test among the 28.", "tab:regimebest", colspec="lrrllrr"))
    return "\n".join(out)


def sec_graph():
    out = [r"\section{Independence-graph learners}"]
    rows = []
    for c in GRAPH16:
        r = cfd.loc[c]
        rows.append([cn(c), tex(FAMILY[c]), f2(r.succ)] + [f2(r[f"r{d}_{p}"]) for d, p in REGS] + [sg(r.diff_base), pv(r.p_holm_base), "--" if c == "chi75" else sg(gvc.loc[c, "diff"]), "--" if c == "chi75" else pv(gvc.loc[c, "p_holm"])])
    out.append(f"Table~\\ref{{tab:graph}} and Figure~\\ref{{fig:graph}} give the 16 graph learners with the default sampler and the paper's prior. They span {g16.succ.min():.3f}--{g16.succ.max():.3f}. Against the paper's learner chi75 ({cfd.loc['chi75', 'succ']:.3f}) the best are the null-model screener ({sg(gvc.loc['rand', 'diff'])}, raw {P(gvc.loc['rand', 'p'])}), "
               f"minlink ({sg(gvc.loc['minlink', 'diff'])}), the G-test ({sg(gvc.loc['gtest', 'diff'])}), apknn ({sg(gvc.loc['apknn', 'diff'])}), mi3 ({sg(gvc.loc['mi3', 'diff'])}) and the screened $k$-trees ({sg(gvc.loc['sk_rand', 'diff'])}, {sg(gvc.loc['sk_gtest', 'diff'])}); "
               f"none of the 15 contrasts survives the Holm correction (smallest Holm $p={gvc['p_holm'].min():.2f}$), and the dense $k$-tree is the worst ({sg(gvc.loc['ktree8', 'diff'])}, raw {P(gvc.loc['ktree8', 'p'])}). "
               f"Making the chi-square test stricter helps a little ({', '.join(f'{c} {sg(gvc.loc[c, 'diff'])}' for c in ('chi05', 'chi01', 'chi001', 'fdr05'))}); the FDR-controlled test and the 0.001 level are equivalent here (the graphs keep {dyn.loc['fdr05', 'edges_mean_pv']:.2f} and {dyn.loc['chi001', 'edges_mean_pv']:.2f} edges per variable). "
               f"Using the {int(6)} instead of the {int(3)} nearest MI neighbours (mi6 against mi3) loses {abs(cfd.loc['mi6', 'succ'] - cfd.loc['mi3', 'succ']):.3f}: the sparser graph is better.\n")
    out.append(table(["Learner", "family", "mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["vs baseline", "Holm", "vs chi75", "Holm"], rows,
                     "Independence-graph learners (default sampler, paper prior): success by regime, difference to the baseline and to chi75 (function level; Holm over the 28 and the 15 contrasts respectively).", "tab:graph", colspec="llr" + "r" * 10, resize=True))
    out.append(figure("fig_graph.pdf", "Success of the 16 graph learners (colour: family) against the baseline and SG R$+$.", "fig:graph"))
    rows = []
    for r in fams.itertuples():
        rows.append([tex(r.group_a), tex(r.group_b), f2(r.succ_a), f2(r.succ_b), sg(r.diff), f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)])
    out.append(r"\subsection{Families}" + "\n" +
               f"Table~\\ref{{tab:fams}} compares the five families (mean of their members). The screeners ({famsucc('screener'):.3f}) and the screened $k$-trees ({famsucc('screened k-tree'):.3f}) are the best, the chi-square family ({famsucc('chi-square'):.3f}) and the MI nearest-neighbour family ({famsucc('MI k-NN'):.3f}) follow, and the plain MI $k$-trees are last ({famsucc('k-tree'):.3f}); "
               f"the dense $k$-tree family is significantly below the baseline (Holm {P(fams[(fams.group_a == 'k-tree') & (fams.group_b == 'baseline')].p_holm.iloc[0])}) while no other family is, and the contrasts among families are not significant after correction (smallest Holm $p={fams[fams.group_b != 'baseline'].p_holm.min():.2f}$).\n")
    out.append(table(["Group A", "Group B", "A", "B", "A$-$B", "95\\% CI", "$p$", "Holm"], rows, "Families of graph learners: each against the baseline, and against each other (function level; Holm over the 15 contrasts).", "tab:fams", colspec="llrrrcrr", small=r"\footnotesize"))
    return "\n".join(out)


def sec_variants():
    out = [r"\section{Sampling and prior variants}"]
    rows = []
    for a in ANCHORS:
        for v in VARIANTS:
            r = var[(var.anchor == a) & (var.variant == v)].iloc[0]
            rows.append([a, tex(VLAB[v]), f2(r.succ_anchor), f2(r.succ), sg(r["diff"]), f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)])
    for v in VARIANTS:
        r = var[(var.anchor == "all three") & (var.variant == v)].iloc[0]
        rows.append(["mean of the three", tex(VLAB[v]), f2(r.succ_anchor), f2(r.succ), sg(r["diff"]), f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)])
    out.append(f"Table~\\ref{{tab:variants}} and Figure~\\ref{{fig:variants}} give the effect of each variant on each anchor graph and on average (Holm within each anchor). "
               f"\\textbf{{Scaled prior.}} It is the only variant with a clear effect: {sg(vv('all three', 'sc'))} on average (Holm {P(vv('all three', 'sc', 'p_holm'))}), {sg(vv('chi75', 'sc'))} for chi75 (Holm {P(vv('chi75', 'sc', 'p_holm'))}), {sg(vv('gtest', 'sc'))} for gtest (not significant) and {sg(vv('ktree8', 'sc'))} for ktree8 (Holm {P(vv('ktree8', 'sc', 'p_holm'))}). "
               f"The gain grows with the size of the region tables (mean region size of the three anchors: {dyn.loc['gtest', 'mean_region']:.1f}, {dyn.loc['chi75', 'mean_region']:.1f} and {dyn.loc['ktree8', 'mean_region']:.1f} variables, largest regions {dyn.loc['gtest', 'max_region_mean']:.0f}, {dyn.loc['chi75', 'max_region_mean']:.0f} and {dyn.loc['ktree8', 'max_region_mean']:.0f}), which is what is expected if the cause is the weight of the prior on large tables; "
               f"this was not tested separately. With the scaled prior the dense $k$-tree is as good as the sparse graphs ({cfd.loc['ktree8+sc', 'succ']:.3f} against {cfd.loc['gtest+sc', 'succ']:.3f} for gtest+sc and {cfd.loc['chi75+sc', 'succ']:.3f} for chi75+sc), so the weakness of the dense graph in the first part of the study is a weakness of the estimation of its large tables, not of its structure. "
               f"\\textbf{{Gibbs sweeps.}} Three sweeps are worse than ten ({sg(vv('all three', 'gs3'))}, Holm {P(vv('all three', 'gs3', 'p_holm'))}), thirty are no better ({sg(vv('all three', 'gs30'))}; chi75 {sg(vv('chi75', 'gs30'))}, raw {P(vv('chi75', 'gs30', 'p'))}) and cost {rtc.loc['chi75+gs30', '100'] / rtc.loc['chi75', '100']:.1f}--{rtc.loc['ktree8+gs30', '100'] / rtc.loc['ktree8', '100']:.1f} times more run time at $n=100$. "
               f"\\textbf{{Maximal cliques only.}} No effect ({sg(vv('all three', 'max'))}). \n")
    out.append(table(["Anchor", "variant", "anchor", "variant mean", "diff.", "95\\% CI", "$p$", "Holm"], rows, "Sampling and prior variants against their anchor graph (function level; Holm within each anchor).", "tab:variants", colspec="llrrrcrr", small=r"\footnotesize"))
    out.append(figure("fig_variants.pdf", "Success change of each variant over its anchor graph (bars: difference, whiskers: bootstrap 95\\% interval).", "fig:variants", width="0.75\\columnwidth"))
    rows = []
    for r in vreg.itertuples():
        rows.append([regime_label(r.dimension, r.pop_mult), f2(r.anchors)] + [f2(getattr(r, v)) for v in VARIANTS])
    gains = [(r.dimension, r.pop_mult, r.sc - r.anchors) for r in vreg.itertuples()]
    out.append(f"By regime (Table~\\ref{{tab:varreg}}, mean of the three anchors) the scaled prior gains " + ", ".join(f"{sg(g)} at {regime_label(d, p)}" for d, p, g in gains) + "; it is slightly worse only at $n=16$ with population $10n$, where almost every configuration is near the ceiling, and the gains are largest at $n=64$ and $n=100$ with population $10n$.\n")
    out.append(table(["Regime", "anchors", "gs3", "gs30", "max", "sc"], rows, "Success by regime of the anchor graphs (mean of chi75, gtest, ktree8) and of each variant.", "tab:varreg", colspec="lrrrrr"))
    return "\n".join(out)


def sec_density():
    from scipy import stats
    out = [r"\section{Model density, run time and dynamics}"]
    rho_e, p_e = stats.spearmanr(dyn.loc[GRAPH16, "edges_mean_pv"], cfd.loc[GRAPH16, "succ"])
    rho_r, p_r = stats.spearmanr(dyn.loc[GRAPH16, "max_region_mean"], cfd.loc[GRAPH16, "succ"])
    rows = []
    for c in GRAPH16:
        r = dyn.loc[c]
        d = dyd[dyd.cfg == c].set_index("dimension")
        rows.append([cn(c), f"{r.edges_mean_pv:.2f}", f"{r.regions_mean:.0f}", f"{r.neg_regions_mean:.0f}", f"{r.mean_region:.1f}", f"{r.max_region_mean:.1f}", f"{r.max_region_max:.1f}", f"{r.frac_gens_to_best:.3f}"] + [f"{rtc.loc[c, str(dm)]:.1f}" for dm in (16, 64, 100)])
    out.append("Table~\\ref{tab:dens} gives, for the 16 graph learners with the default settings, the number of edges per variable of the independence graph (pairs of variables in a common region), the number of regions (and of regions with negative counting number), the mean region size, the largest region size (mean over the run, and maximum over all runs), the fraction of the run elapsed when the final best is first found, and the mean run time. "
               f"The paper's chi75 graph keeps {dyn.loc['chi75', 'edges_mean_pv']:.1f} edges per variable and {dyn.loc['chi75', 'regions_mean']:.0f} regions (of which {dyn.loc['chi75', 'neg_regions_mean']:.0f} overlaps), more than all the screeners ({dyn.loc[['gtest', 'rand', 'minlink', 'apsoft', 'apknn'], 'edges_mean_pv'].min():.1f}--{dyn.loc[['gtest', 'rand', 'minlink', 'apsoft', 'apknn'], 'edges_mean_pv'].max():.1f}) "
               f"and than the $k$-nearest-neighbour graph with three neighbours ({dyn.loc['mi3', 'edges_mean_pv']:.1f}); the MI $k$-tree with $k=8$ has the largest regions ({dyn.loc['ktree8', 'max_region_mean']:.0f} variables, {2 ** int(dyn.loc['ktree8', 'max_region_mean'])} cells). "
               f"Across the 16 learners the success decreases with the number of edges per variable (Spearman {rho_e:+.2f}, $p={p_e:.4f}$) and with the size of the largest region ({rho_r:+.2f}, $p={p_r:.3f}$; Figure~\\ref{{fig:density}}); this is a correlation across learners and does not separate density from region size. "
               f"The run time follows the density: at $n=100$ the sparse screeners take {rtc.loc[['gtest', 'sk_gtest', 'minlink'], '100'].min():.0f}--{rtc.loc[['gtest', 'sk_gtest', 'minlink'], '100'].max():.0f}\\,s, chi75 {rtc.loc['chi75', '100']:.0f}\\,s and ktree8 {rtc.loc['ktree8', '100']:.0f}\\,s (30 Gibbs sweeps: {rtc.loc['chi75+gs30', '100']:.0f}\\,s and {rtc.loc['ktree8+gs30', '100']:.0f}\\,s); runs shared cluster nodes, so differences of about 10\\% are not reliable. "
               f"The fraction of the run needed to reach the final best is {dyn.loc[GRAPH16, 'frac_gens_to_best'].min():.2f}--{dyn.loc[GRAPH16, 'frac_gens_to_best'].max():.2f} for all learners. The grid took {rt['seconds'].sum() / 3600:.0f} CPU-hours ({len(rt):,} runs).\n")
    out.append(table(["Learner", "edges/var", "regions", "overlaps", "mean size", "largest (mean)", "largest (max)", "frac. run to best", "time $n{=}16$ (s)", "$n{=}64$", "$n{=}100$"], rows,
                     "Model density (mean over runs, generations, functions and populations), fraction of the run until the final best is reached, and mean run time per run.", "tab:dens", colspec="lrrrrrrrrrr", resize=True))
    out.append(figure("fig_density.pdf", "Success of the 16 graph learners against the number of edges per variable (left) and the mean largest region size (right).", "fig:density"))
    return "\n".join(out)


def sec_functions():
    out = [r"\section{Per-function behaviour}"]
    rows = []
    for k in cls.index:
        c = cls.loc[k]
        rows.append([tex(k), f"{int(c.n_fn)}", f2(c["baseline"]), f2(c["SG R+"]), f2(c["chi75"]), f2(c["chi75+sc"])] + [f2(c[f]) for f in ("screener", "k-tree")] + [f2(c["best"]), sg(c["best"] - c["baseline"])])
    d = (cls["best"] - cls["baseline"]).sort_values()
    out.append("Table~\\ref{tab:class} groups the functions in the classes of the earlier reports (mean over the functions of the class; family columns are means of their members). "
               f"The best Kikuchi configuration ({cn(BEST)}) is below the baseline on {', '.join(f'{tex(k)} ({sg(v)})' for k, v in d[d < -0.005].items())} and above it on {', '.join(f'{tex(k)} ({sg(v)})' for k, v in d[d > 0.005].items()) or 'no class'}; the other classes are level (differences up to 0.005 in absolute value). "
               "The per-function table is Table~\\ref{tab:perfn} and Figure~\\ref{fig:perfn}; the results by function for each of the six regimes and the effect of the variants on each function are in the appendix figures.\n")
    out.append(table(["Class", "$n_f$", "baseline", "SG R$+$", "chi75", "chi75+sc", "screeners", "$k$-trees", "best", "best$-$base."], rows, "Success by function class (mean over the functions of the class).", "tab:class", colspec="lrrrrrrrrr", resize=True))
    out.append(figure("fig_per_function.pdf", "Function-level success of the baseline, SG R$+$, chi75 with and without the scaled prior, the five families of graph learners (mean of their members), the best Kikuchi configuration, P3 and LT-GOMEA.", "fig:perfn", width="0.85\\columnwidth"))
    return "\n".join(out)


def sec_ref():
    out = [r"\section{Comparison with the references}"]
    show = [(BASE, "baseline (BN, PROBE)"), ("SG R+", "SG R$+$"), ("DIR R-", "DIR R$-$"), ("chi75", "chi75"), (BEST, cn(BEST)), (names["best_screener"], cn(names["best_screener"])), (names["best_k-tree"], cn(names["best_k-tree"])),
            ("P3", "P3"), ("LT-GOMEA", "LT-GOMEA"), ("prev JT best (active_probe_dyn, S1)", "earlier JT best")]
    seen, rows = set(), []
    for n, lab in show:
        if n in seen or n not in refreg.index:
            continue
        seen.add(n)
        rows.append([lab] + [f2(refreg.loc[n].iloc[k]) for k in range(6)] + [f2(np.mean([refreg.loc[n].iloc[k] for k in range(6)]))])
    out.append(f"Table~\\ref{{tab:refregime}} and Figure~\\ref{{fig:regime}} give the success by regime of the baseline, SG R$+$, the paper's configuration, the best Kikuchi configurations and the references. P3 is the strongest algorithm at $n=100$; the JT configurations with Bayesian-network scaffolds are better at $n=64$ with population $50n$. "
               f"The best Kikuchi configuration of each regime is below the Bayesian-network baseline at $n=100$ with population $50n$ ({rtests.best_kik_mean.iloc[5]:.3f} for {cn(rtests.best_kik.iloc[5])} against {rtests.baseline.iloc[5]:.3f}) and above it only at $n=64$ with population $10n$ ({rtests.best_kik_mean.iloc[2]:.3f} for {cn(rtests.best_kik.iloc[2])} against {rtests.baseline.iloc[2]:.3f}); the paper's configuration with the scaled prior ({cn(BEST)}) is {refreg.loc[BEST].iloc[2]:.3f} and {refreg.loc[BEST].iloc[5]:.3f} in these two regimes. LT-GOMEA at the same cap is far below all JT and Kikuchi configurations at $n\\ge64$.\n")
    out.append(table(["Algorithm"] + [f"{d}/{p}$n$" for d, p in REGS] + ["mean"], rows, "Success by regime of selected Kikuchi configurations and the references (mean over 25 functions).", "tab:refregime", colspec="lrrrrrrr", resize=True))
    out.append(figure("fig_regime.pdf", "Success by regime of the baseline, SG R$+$, chi75, the best Kikuchi configurations, P3 and LT-GOMEA.", "fig:regime"))
    cfgs = list(dict.fromkeys(refc.config))
    refs_ = [BASE, "SG R+", "DIR R-", "P3", "LT-GOMEA", "prev JT best (active_probe_dyn, S1)"]
    rows = []
    for c in cfgs:
        rows.append([cn(c), f2(cfd.loc[c, "succ"])] + [("--" if c == r_ else (f"{rf(c, r_):+.3f}{'$^{*}$' if rf(c, r_, 'p_holm') < 0.05 else ''}" if not refc[(refc.config == c) & (refc.reference == r_)].empty else "--")) for r_ in refs_])
    out.append(f"Table~\\ref{{tab:refcontrast}} gives function-level differences (Holm over {len(refc)} contrasts; $^{{*}}$ marks Holm $p<0.05$). For {cn(BEST)}: {sg(rf(BEST, 'P3'))} against P3 (CI [{rf(BEST, 'P3', 'lo'):+.3f}, {rf(BEST, 'P3', 'hi'):+.3f}]), {sg(rf(BEST, 'prev JT best (active_probe_dyn, S1)'))} against the earlier JT scaffold "
               f"(CI [{rf(BEST, 'prev JT best (active_probe_dyn, S1)', 'lo'):+.3f}, {rf(BEST, 'prev JT best (active_probe_dyn, S1)', 'hi'):+.3f}]), {sg(rf(BEST, BASE))} against the baseline, {sg(rf(BEST, 'DIR R-'))} against DIR R$-$ and {sg(rf(BEST, 'SG R+'))} against SG R$+$.\n")
    out.append(table(["Configuration", "succ.", "baseline", "SG R$+$", "DIR R$-$", "P3", "LT-GOMEA", "earlier JT"], rows, "Success difference of selected configurations to the references (function level).", "tab:refcontrast", colspec="lr" + "r" * 6, resize=True))
    keep = list(dict.fromkeys([BASE, "SG R+", "chi75", BEST, "ktree8", "ktree8+sc", "P3", "LT-GOMEA"]))
    rows = []
    for c in keep:
        row = [cn(c)]
        for dim in (16, 64, 100):
            row += [f"{efc(c, dim, 10) / 1000:.1f}" if not pd.isna(efc(c, dim, 10)) else "--", f"{efc(c, dim, 50) / 1000:.1f}" if not pd.isna(efc(c, dim, 50)) else "--"]
        rows.append(row)
    out.append("\\subsection{Efficiency}\n" + "Table~\\ref{tab:ert} gives the expected running time (evaluations per success, failures charged in full, in thousands) and Figure~\\ref{fig:anytime} the success within a budget. "
               f"At $n=64$ with population $10n$ {cn(BEST)} needs {efc(BEST, 64, 10) / 1000:.0f}K evaluations per success against {efc(BASE, 64, 10) / 1000:.0f}K for the baseline and {efc('P3', 64, 10) / 1000:.0f}K for P3; at $n=100$ with $50n$ the figures are {efc(BEST, 100, 50) / 1000:.0f}K, {efc(BASE, 100, 50) / 1000:.0f}K and {efc('P3', 100, 50) / 1000:.0f}K. "
               f"Within 10\\,200 evaluations at $n=64$ and $n=100$ {cn(BEST)} solves {new10.loc[BEST, '64']:.2f} and {new10.loc[BEST, '100']:.2f} of the runs, against {new10.loc[BASE, '64']:.2f} and {new10.loc[BASE, '100']:.2f} for the baseline.\n")
    out.append(table(["Algorithm", "16/$10n$", "16/$50n$", "64/$10n$", "64/$50n$", "100/$10n$", "100/$50n$"], rows, "Expected running time in thousands of evaluations (failures charged in full; -- = no success).", "tab:ert", colspec="lrrrrrr"))
    out.append(figure("fig_anytime.pdf", "Success within a budget of evaluations (mean over functions and the two populations) for $n=16,64,100$.", "fig:anytime"))
    return "\n".join(out)


def sec_conclusions():
    return r"""
\section{Conclusions}
\begin{itemize}
\item \textbf{The MN-EDA variant does not improve the best JT configuration.} No Kikuchi configuration is above the Bayesian-network baseline rtr+hyb50w (the best, """ + cn(BEST) + r""", is """ + sg(best.diff_base) + r""" below it), and only the dense $k$-tree graphs are significantly worse after correction. At $n=64$ with population $10n$ several configurations are above the baseline, at $n=100$ with population $50n$ all are well below it.
\item \textbf{Estimate the region marginals with a scaled prior.} The paper's prior (a pseudo-count of one per cell) is a handicap for large region tables; one pseudo-count per region improves the three anchors by """ + sg(vv('all three', 'sc')) + r""" on average and makes the dense $k$-tree competitive (""" + sg(vv('ktree8', 'sc')) + r"""). The best configuration is the paper's graph with this prior.
\item \textbf{Prefer sparse graphs} (screeners, three MI neighbours, screened $k$-trees) to the paper's chi-square graph with a lax level and to dense $k$-trees; the differences among the sparse learners are small and not significant, and sparse graphs also run faster (at $n=100$ about " + f"{rtc.loc['chi75', '100'] / rtc.loc['gtest', '100']:.1f}" + r" times faster than chi75 and " + f"{rtc.loc['ktree8', '100'] / rtc.loc['gtest', '100']:.1f}" + r" times faster than ktree8 for the G-test graph).
\item \textbf{Ten Gibbs sweeps from the current solution are enough}: three are worse and thirty do not help, at several times the cost. Restricting the partial sampler to maximal cliques makes no difference.
\item \textbf{What this study does not say.} The scaled prior was tested on three anchors only and the explanation of its effect (the weight of the prior on large tables) was not tested directly; the interaction of the prior with the graph learner was not explored beyond the anchors, and the BHC variant of this model (E18) and the combination of the best graphs with the scaled prior are open. The comparison with the baseline is also between two different families of model, with the same sampler and budget but different learning pipelines (the baseline spends $2n$ evaluations on probing; the Kikuchi variants none).
\item P3 remains the reference at $n=100$, and SG R$+$ (""" + f"{sgr.succ:.3f}" + r""") the best JT configuration.
\end{itemize}
"""


def appendix():
    s = r"\appendix" + "\n" + r"\section{Full results}" + "\n"
    rows = []
    for r in cf.itertuples():
        if r.cfg in ("SG R-", "DIR R-"):
            continue
        rows.append([cn(r.cfg), f2(r.succ)] + [f2(getattr(r, f"r{d}_{p}")) for d, p in REGS] + [f"{r.mean_rank:.1f}" if not pd.isna(r.mean_rank) else "--", "--" if r.cfg == BASE else sg(r.diff_base), "--" if r.cfg == BASE or pd.isna(r.p_holm_base) else pv(r.p_holm_base)])
    rows.sort(key=lambda x: -float(x[1]))
    s += table(["Configuration", "Mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["Rank", "vs baseline", "Holm $p$"], rows,
               "The 28 Kikuchi configurations, SG R$+$ and the baseline sorted by function-level success; difference to the baseline and Holm-corrected $p$ (28 comparisons); rank = Friedman mean rank among the 28 configurations and the baseline (SG R$+$ not ranked).", "tab:full", colspec="l" + "r" * 10, resize=True, small=r"\scriptsize")
    rows = []
    for i, r in pfn.iterrows():
        rows.append([f"f{i}", tex(FN_NAMES[i]), tex(FN_CLASS[i]), f2(r["baseline"], 2), f2(r["SG R+"], 2), f2(r["chi75"], 2), f2(r["chi75+sc"], 2), f2(r["screener"], 2), f2(r["k-tree"], 2), f2(r["best"], 2), f2(refpf.loc[i, "P3"], 2), f2(refpf.loc[i, "LT-GOMEA"], 2)])
    s += r"\section{Per-function success}" + "\n" + table(["", "Function", "Class", "baseline", "SG R$+$", "chi75", "chi75+sc", "screeners", "$k$-trees", "best", "P3", "LT-GOM."], rows,
                                                         "Function-level success (mean over the six regimes; screeners and $k$-trees are means of their members).", "tab:perfn", colspec="lll" + "r" * 9, resize=True)
    s += r"\section{Success by function, graph learner, dimension and population size}" + "\n" + \
        "Figures~\\ref{fig:reg_16_10}--\\ref{fig:reg_100_50} give, for each of the six regimes, the success of every function for the baseline, SG R$+$, the 16 graph learners (default settings and paper prior), P3 and LT-GOMEA (5 runs per cell for every column).\n" + \
        "\n".join(figure(f"fig_regime_{d}_{p}.pdf", f"Success by function and approach at $n={d}$, population ${p}n$.", f"fig:reg_{d}_{p}", width="0.98\\columnwidth") for d, p in REGS)
    s += r"\section{Effect of the variants by function}" + "\n" + \
        "Figures~\\ref{fig:anchor_chi75}--\\ref{fig:anchor_ktree8} give the function-level success (mean over the six regimes) of each anchor graph and of its four variants; the last column is the baseline.\n" + \
        "\n".join(figure(f"fig_anchor_{a}.pdf", f"Function-level success of {a} and its variants (gs3, gs30, max, sc); last column: baseline.", f"fig:anchor_{a}", width="0.75\\columnwidth") for a in ANCHORS)
    s += r"""\section{Function classes}
onemax-like (f1, f4, f5, f6), linear (f3), leadingones-like (f2, f11, f12, f13, f25), epistatic (f7, f14), rugged (f8, f9, f10, f15, f16, f17), ising/graph (f19, f20, f21, f22), labs (f18), constraint (f23), deceptive trap (f24).
\section{Reproduction}
\begin{verbatim}
python3 slurm/launch_pbo_kikuchi_experiments.py | bash
PBO_LAUNCHER=launch_pbo_kikuchi_experiments.py \
  PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,\
results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,\
results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv,\
results/pbo_s2_v2_report/all_runs.csv,results/pbo_bhc_v2_report/all_runs.csv \
  python3 scripts/analyze_pbo_jts.py results/pbo_jts_kikuchi_v2 results/pbo_kikuchi_report
python3 scripts/analyze_pbo_kikuchi.py
python3 scripts/plot_pbo_kikuchi.py
python3 scripts/make_pbo_kikuchi_report.py
\end{verbatim}
Data: \texttt{results/pbo\_jts\_kikuchi\_v2} (the 28 Kikuchi configurations); the baseline, SG R$+$, SG R$-$ and DIR R$-$ from \texttt{results/pbo\_s2\_v2\_report}; references from \texttt{results/pbo\_scaffold\_cross\_strategy}; all tables in \texttt{results/pbo\_kikuchi\_report/tables}.
"""
    return s


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref,enumitem}
\usepackage[T1]{fontenc}
\setlist{itemsep=2pt,topsep=3pt}
\title{A Markov-Network (Kikuchi Approximation) Variant of the Best S1 Sampler (RTR + Hybrid 50\% Worst-Slot Sampling) on the PBO Benchmark:\\
Structure Learners for the Independence Graph, Gibbs Sweeps and the Prior of the Region Marginals\\
The MN-EDA Study E17}
\author{PATEDA Research Group}
\date{October 2026}
\begin{document}
\maketitle
\tableofcontents
"""


def main():
    parts = [PREAMBLE, sec_summary(), sec_design(), sec_ranking(), sec_graph(), sec_variants(), sec_density(), sec_functions(), sec_ref(), sec_conclusions(), appendix(), "\\end{document}\n"]
    txt = "\n".join(parts).replace("$$", "$")
    with open(OUT, "w") as fh:
        fh.write(txt)
    print("written", OUT)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "kikuchi_report.tex"], cwd=REP, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3500:])
            raise SystemExit("pdflatex failed")
    print("compiled", os.path.join(REP, "kikuchi_report.pdf"))


if __name__ == "__main__":
    main()
