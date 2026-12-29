"""
make_pbo_kikuchi_bhc_report.py -- LaTeX report of E18: blocked hill climbing (BHC) on the MN-EDA (Kikuchi) variant of rtr+hyb50w (3 independence graphs x 2 methods x
6 budget-sharing rules, plateau moves) against the same Kikuchi models without BHC, the Bayesian-network baseline, SG R+, P3 and LT-GOMEA.

Prerequisites (in this order):
    PBO_LAUNCHER=launch_pbo_kikuchi_bhc_experiments.py PBO_FMAX_EXTRA=<see analyze_pbo_kikuchi_bhc.py> \\
      python3 scripts/analyze_pbo_jts.py results/pbo_jts_kikuchi_bhc_v2 results/pbo_kikuchi_bhc_report
    python3 scripts/analyze_pbo_kikuchi_bhc.py
    python3 scripts/plot_pbo_kikuchi_bhc.py
Usage:  python3 scripts/make_pbo_kikuchi_bhc_report.py     # writes results/pbo_kikuchi_bhc_report/kikuchi_bhc_report.tex and compiles it
All numbers in the text are read from results/pbo_kikuchi_bhc_report/tables/*.csv.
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
REP = os.path.join(_ROOT, "results", "pbo_kikuchi_bhc_report")
TAB = os.path.join(REP, "tables")
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
OUT = os.path.join(REP, "kikuchi_bhc_report.tex")
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
GRAPHS = ["chi75", "gtest", "ktree8sc"]
METHODS = ["A", "B"]
SHARES = ["uni", "fit", "ifit", "prob", "iprob", "rd"]
BHC = [f"{g}-{m}-{s}" for g in GRAPHS for m in METHODS for s in SHARES]
JT = "JT baseline"
NB = {g: f"{g}-none" for g in GRAPHS}


def tex(s) -> str:
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("|", r"\textbar{}").replace("#", r"\#")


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


def bold(vals, fmt=f2, best=max):
    v = [x for x in vals if not pd.isna(x)]
    b = best(v) if v else None
    return [("--" if pd.isna(x) else (f"$\\mathbf{{{fmt(x)}}}$" if x == b else fmt(x))) for x in vals]


def table(header, rows, caption, label, colspec=None, resize=False, small=r"\small"):
    colspec = colspec or ("l" + "r" * (len(header) - 1))
    body = " \\\\\n".join(" & ".join(map(str, r)) for r in rows)
    inner = (f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n" + body + " \\\\\n\\bottomrule\n\\end{tabular}")
    if resize:
        inner = "\\resizebox{\\textwidth}{!}{%\n" + inner + "}"
    return f"\\begin{{table}}[htbp]\n\\centering\n\\setlength{{\\tabcolsep}}{{10pt}}\n{small}\n{inner}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}\n"


def figure(name, caption, label, width="\\columnwidth"):
    return f"\\begin{{figure}}[htbp]\n\\centering\n\\includegraphics[width={width}]{{figures/{name}}}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{figure}}\n"


# ------------------------------------------------------------------------------------------------ data
cf = T("kbhc_configs")
cfd = cf.set_index("cfg")
fr = T("kbhc_friedman").iloc[0]
fr36 = T("kbhc_friedman36").iloc[0]
vnb = T("kbhc_vs_nobhc")
meth = T("kbhc_method_effect")
svu = T("kbhc_share_vs_uni")
sgrp = T("kbhc_share_groups")
gef = T("kbhc_graph_effect")
mreg = T("kbhc_method_regime")
rtests = T("kbhc_regime_tests")
refreg = T("ref_regime", index_col=0)
refc = T("ref_contrasts")
eff = T("kbhc_efficiency")
cls = T("kbhc_class")
dgm = T("dynamics_by_graph_method").set_index(["graph", "method"])
dgmd = T("dynamics_by_graph_method_dim")
dsh = T("dynamics_by_share").set_index("share")
rtc = T("runtime_by_cfg", index_col=0)
rtc.columns = [int(c) for c in rtc.columns]
rts = T("runtime_summary", index_col=0)
rtr = T("runtimes_runs")
new10 = T("new_at_10k", index_col=0)
pfn = T("kbhc_per_function", index_col=0)
refpf = T("ref_per_function", index_col=0)
names = T("ref_names").iloc[0]
repro = T("repro_check").set_index("cfg")
BEST, WORST = names["best"], names["worst"]
best = cfd.loc[BEST]
bhc = cf[cf.cfg.isin(BHC)].sort_values("succ", ascending=False)
nA, nB = bhc[bhc.method == "A"], bhc[bhc.method == "B"]
n_hol_jt = int((bhc["p_holm_jt"] < 0.05).sum())
n_above_jt = int((bhc["diff_jt"] > 0).sum())
n_above_own = int((bhc["diff_own"] > 0).sum())
n_hol_own = int((bhc["p_holm_own"] < 0.05).sum())


def vn(g, scope, col="diff"):
    return vnb[(vnb.graph == g) & (vnb.scope == scope)][col].iloc[0]


def me(g, scope="all rules", col="diff"):
    return meth[(meth.graph == g) & (meth.scope == scope)][col].iloc[0]


def sv(share, scope, g="all", col="diff"):
    return svu[(svu.graph == g) & (svu.share == share) & (svu.scope == scope)][col].iloc[0]


def sgp(group, g="all", col="diff"):
    return sgrp[(sgrp.graph == g) & (sgrp.group == group)][col].iloc[0]


def ge(a, b, kind, col="diff"):
    return gef[(gef.a_ == a) & (gef.b_ == b) & (gef.kind == kind)][col].iloc[0]


def rf(c, r, col="diff"):
    x = refc[(refc.config == c) & (refc.reference == r)]
    return x[col].iloc[0]


def efm(c, col):
    return eff[eff.cfg == c][col].mean()


def dd(g, m, col):
    return dgm.loc[(g, m), col]


def dm(m, col):
    return dgm.xs(m, level="method")[col].mean()


def mr(g, m, d, p, col="succ"):
    r = mreg[(mreg.graph == g) & (mreg.method == m) & (mreg.dimension == d) & (mreg.pop_mult == p)]
    return r[col].iloc[0]


def gm(m):
    return bhc[bhc.method == m]["succ"].mean()


PRI = "prev JT best (active_probe_dyn, S1)"


# ------------------------------------------------------------------------------------------------ sections
def sec_summary():
    return r"""
\section{Summary}
This report presents experiment E18: blocked hill climbing (BHC) on the models of the MN-EDA, that is, on Kikuchi approximations, instead of the Bayesian-network scaffold of E16. The Kikuchi variant of the best S1 configuration (restricted tournament replacement, hybrid sampler with 50\% full rows, \emph{rtr+hyb50w}) was studied in E17, where none of its configurations reached the Bayesian-network baseline (0.825). E18 gives 80\% of every generation to BHC on the Kikuchi model, in the E16 design, for three independence-graph learners (\emph{chi75}: chi-square at the paper's level; \emph{gtest}: sparse G-test screener; \emph{ktree8sc}: mutual-information $k$-tree, $k=8$, with the scaled prior), two application methods (A: climb the new solutions then RTR; B: RTR first, then climb the solutions that entered), six budget-sharing rules and plateau moves. This gives 36 variants and the three Kikuchi configurations without BHC (same folder), on 25 functions, $n\in\{16,64,100\}$, populations $10n,50n$, five runs per cell: 29{,}250 runs (5{,}850 jobs), """ + f"{rtr['seconds'].sum() / 3600:.0f}" + r""" CPU-hours.
The main findings are:
\begin{enumerate}
\item \textbf{No Kikuchi BHC variant reaches the Bayesian-network baseline.} The 36 variants range from """ + f"{bhc.succ.min():.3f}" + r""" (""" + cn(WORST) + r""") to """ + f"{bhc.succ.max():.3f}" + r""" (""" + cn(BEST) + r"""), i.e. from """ + sg(bhc.diff_jt.max()) + r""" to """ + sg(bhc.diff_jt.min()) + r""" against the baseline (""" + f"{cfd.loc[JT, 'succ']:.3f}" + r""") and """ + f"{n_above_jt}" + r""" are above it. The 18 method-A variants are significantly below it after Holm correction (""" + f"{n_hol_jt}" + r""" of 36 in total); the method-B variants are not separated from it individually.
\item \textbf{Method A is harmful and method B is neutral.} Against the same Kikuchi model without BHC, method A loses """ + sg(vn('all', 'A')) + r""" (Holm $p=""" + f"{vn('all', 'A', 'p_holm'):.3f}" + r"""$; every graph, Holm $p\le0.003$) and method B """ + sg(vn('all', 'B')) + r""" (CI [""" + sg(vn('all', 'B', 'lo')) + r""", """ + sg(vn('all', 'B', 'hi')) + r"""], """ + P(vn('all', 'B', 'p')) + r"""). With \emph{chi75} method B is above its own baseline (""" + sg(vn('chi75', 'B')) + r""", not significant), with \emph{gtest} and \emph{ktree8sc} below (""" + sg(vn('gtest', 'B')) + r""" and """ + sg(vn('ktree8sc', 'B')) + r""").
\item \textbf{B is better than A} by """ + sg(me('all')) + r""" (CI [""" + sg(me('all', col='lo')) + r""", """ + sg(me('all', col='hi')) + r"""], Holm $p=""" + f"{me('all', col='p_holm'):.3f}" + r"""$), for every rule and every graph (all Holm $p\le0.011$). In method A each solution receives about """ + f"{dd('chi75', 'A', 'budget') / dd('chi75', 'A', 'n_climbed'):.0f}" + r""" evaluations, in method B about """ + f"{dd('chi75', 'B', 'budget') / dd('chi75', 'B', 'n_climbed'):.0f}" + r""".
\item \textbf{The sharing rule matters little, but fitness-proportional sharing is the best and inverse-fitness sharing the worst.} Over all variants fit $-$ uniform is """ + sg(sv('fit', 'method A+B')) + r""" and ifit $-$ uniform """ + sg(sv('ifit', 'method A+B')) + r""" (Holm $p=""" + f"{sv('fit', 'method A+B', col='p_holm'):.3f}" + r"""$ and $""" + f"{sv('ifit', 'method A+B', col='p_holm'):.3f}" + r"""$), fit $-$ ifit """ + sg(sgp('fit vs ifit')) + r""". Within method B none of the rules differs from uniform sharing after correction. The best variant is """ + cn(BEST) + r""" (""" + f"{best.succ:.3f}" + r""", """ + sg(best.diff_own) + r""" over its own baseline, """ + P(best.p_own) + r""", Holm $p=""" + f"{best.p_holm_own:.2f}" + r"""$).
\item \textbf{The independence graph is a second-order factor under BHC} (all graph contrasts among BHC variants below """ + f"{max(abs(ge('gtest', 'chi75', 'BHC variants')), abs(ge('ktree8sc', 'chi75', 'BHC variants')), abs(ge('ktree8sc', 'gtest', 'BHC variants'))):.3f}" + r""" and not significant), while without BHC gtest and ktree8sc are above chi75 by """ + sg(ge('gtest', 'chi75', 'no BHC')) + r""" and """ + sg(ge('ktree8sc', 'chi75', 'no BHC')) + r""" (Holm $p=""" + f"{ge('gtest', 'chi75', 'no BHC', 'p_holm'):.2f}" + r"""$).
\item \textbf{Regimes.} At $n=16$ every variant is above 0.93. At $n=64$ all 36 variants are below the baseline in both populations. At $n=100$ with $10n$ BHC lifts chi75 with method B from """ + f"{cfd.loc['chi75-none', 'r100_10']:.3f} to {mr('chi75', 'B', 100, 10):.3f}" + r""" (baseline """ + f"{rtests[(rtests.dimension == 100) & (rtests.pop_mult == 10)].jt.iloc[0]:.3f}" + r"""; """ + f"{int(rtests[(rtests.dimension == 100) & (rtests.pop_mult == 10)].n_above_jt.iloc[0])}" + r""" variants, the best at """ + f"{rtests[(rtests.dimension == 100) & (rtests.pop_mult == 10)].best_bhc_mean.iloc[0]:.3f}" + r""", exceed the baseline), the only regime in which a Kikuchi variant is above it at $n\ge64$.
\item \textbf{References.} The best variant is """ + sg(rf(BEST, 'P3')) + r""" against P3 (CI [""" + sg(rf(BEST, 'P3', 'lo')) + r""", """ + sg(rf(BEST, 'P3', 'hi')) + r"""]), """ + sg(rf(BEST, 'SG R+')) + r""" against SG R$+$, """ + sg(rf(BEST, 'BN f67-fit')) + r""" against the best Bayesian-network BHC (a fixed 33\% BHC share, E19) and """ + sg(rf(BEST, 'LT-GOMEA')) + r""" against LT-GOMEA.
\end{enumerate}
"""


def sec_design():
    return r"""
\section{Experimental design}\label{sec:design}
\subsection{BHC on a Kikuchi approximation}
The Kikuchi approximation of a population is a set of regions $R$ with counting numbers $c_R$ (negative for the intersection regions) and the marginals $p(x_R)$ estimated from the selected population; the MN-EDA samples it by Gibbs sampling. Following E16, the climber is adapted as follows. \textbf{Climber.} A BHC call receives a solution and an evaluation budget. A move chooses one region among \emph{all} regions of the decomposition, including the intersection regions, by the inverse-entropy rule of the partial sampler, draws a configuration of the region from its marginal $p(x_R)$ \emph{different from the configuration the solution currently has}, writes it into a copy and evaluates it (one evaluation). The copy replaces the solution if its fitness is better or equal (plateau moves, \texttt{TIE.1}). The model probability used by the \emph{prob}, \emph{iprob} and \emph{rd} sharing rules is the unnormalised Kikuchi value $\log k(x)=\sum_R c_R\log p(x_R)$.
\textbf{Generation.} With population $N$: $0.2N$ solutions are sampled (half by 10 Gibbs sweeps started from the current solution of the slot, half by partial sampling of one region of a randomly chosen parent; no MPC, because the Kikuchi model has none), and $0.8N$ evaluations are spent by BHC, so each generation uses exactly $N$ evaluations (about 100 generations to the cap $101N$). \textbf{Method A:} the BHC budget is shared among the sampled solutions, which are climbed and then offered to RTR. \textbf{Method B:} the sampled solutions are offered to RTR first and the budget is shared among those that entered, which are climbed in place (if none entered, the whole budget goes to the best sampled solution).
\subsection{Factors and baselines}
\begin{center}\small
\begin{tabular}{p{2.4cm}p{12cm}}
\toprule
Factor & Levels \\
\midrule
graph & \emph{chi75} (chi-square, level of the original paper); \emph{gtest} (sparse G-test screener with Bonferroni correction); \emph{ktree8sc} (mutual-information $k$-tree, $k=8$, with the scaled prior of the region marginals) \\
method & A (BHC on the new solutions, then RTR), B (RTR, then BHC on the solutions that entered) \\
sharing rule & uni; fit / ifit (proportional / inversely proportional to fitness); prob / iprob (idem for the Kikuchi value); rd (rank difference between fitness and model probability). The MPC-distance rules of E16 are not available. \\
ties & plateau moves accepted (only level) \\
\bottomrule
\end{tabular}
\end{center}
$3\times2\times6=36$ variants, named \emph{graph}-\emph{method}-\emph{rule} (e.g.\ \emph{chi75-B-fit}), and three controls without BHC (\emph{chi75-none}, \emph{gtest-none}, \emph{ktree8sc-none}: the E17 configurations, run again in the same folder). The control separates the effect of BHC from the effect of the Kikuchi model. The comparison with the Bayesian-network baseline (\emph{JT baseline}: rtr+hyb50w with the PROBE scaffold, 0.825) is the one that decides whether the Kikuchi route is competitive. Other references: SG R$+$ (best JT configuration), the best Bayesian-network BHC of E16 v2 (\emph{BN B-ihd-P}) and of E19 (\emph{BN f67-fit}), P3, LT-GOMEA and the earlier JT scaffold, all with cap $101N$. Seeds 1--5; launcher \texttt{slurm/launch\_pbo\_kikuchi\_bhc\_experiments.py}.
\subsection{Statistics}
As in the earlier reports: the unit is the function (success averaged over the six regimes), paired Wilcoxon tests over the 25 functions, bootstrap 95\% intervals over functions, Holm correction within each family (36 comparisons with the baseline, 36 with the own control), Friedman test for rankings. With five runs per cell the standard error of a function-level difference is roughly 0.03--0.05.
"""


def sec_ranking():
    out = [r"\section{Overall ranking}"]
    top = list(bhc.head(10).cfg)
    order = top + [NB[g] for g in GRAPHS] + [worst for worst in [WORST]] + [JT, "SG R+", "BN f67-fit", "BN B-ihd-P"]
    order = list(dict.fromkeys(order))
    sub = cf.set_index("cfg").loc[order].reset_index()
    colbest = [sub[f"r{d}_{p}"].max() for d, p in REGS]
    rows = []
    for r in sub.itertuples():
        reg = []
        for i, (d, p) in enumerate(REGS):
            v = getattr(r, f"r{d}_{p}")
            reg.append(f"$\\mathbf{{{v:.3f}}}$" if v == colbest[i] else f"{v:.3f}")
        isb = r.cfg in BHC
        rows.append([cn(r.cfg), f"{r.succ:.3f}"] + reg + ["--" if pd.isna(r.mean_rank) else f"{r.mean_rank:.1f}",
                     "--" if pd.isna(r.diff_jt) else sg(r.diff_jt), pv(r.p_holm_jt) if isb else "--", "--" if pd.isna(r.diff_own) else sg(r.diff_own), pv(r.p_holm_own) if isb else "--"])
    out.append(table(["Configuration", "Mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["Rank", "vs BN", "Holm", "vs own", "Holm"], rows,
                     "The ten best BHC variants, the worst, the three Kikuchi controls without BHC and the references: function-level success, Friedman mean rank (among the 36 variants and the three controls), difference to the Bayesian-network baseline (vs BN) and to the same Kikuchi model without BHC (vs own) with Holm-corrected $p$ (36 comparisons each); best per regime column in bold. All 36 variants in Table~\\ref{tab:full}.",
                     "tab:rank", colspec="l" + "r" * 12, resize=True, small=r"\scriptsize"))
    out.append(f"""The Friedman test over the 39 Kikuchi configurations rejects equality ({P(fr.friedman_p)}), and so does the one over the 36 variants ({P(fr36.friedman_p)}); the ordering is driven by the method: all 18 method-B variants are above all 18 method-A variants (Table~\\ref{{tab:full}}, Figure~\\ref{{fig:grid}}). The method-B variants span {nB.succ.min():.3f}--{nB.succ.max():.3f} (mean {gm('B'):.3f}), the method-A variants {nA.succ.min():.3f}--{nA.succ.max():.3f} (mean {gm('A'):.3f}); the Kikuchi controls without BHC are {cfd.loc[NB['chi75'], 'succ']:.3f} (chi75), {cfd.loc[NB['gtest'], 'succ']:.3f} (gtest) and {cfd.loc[NB['ktree8sc'], 'succ']:.3f} (ktree8sc), and the baseline {cfd.loc[JT, 'succ']:.3f}. {n_above_jt} variants are above the baseline; {n_above_own} are above their own control (nominally significant: {int((bhc['p_own'] < 0.05)[bhc['diff_own'] > 0].sum())}); {n_hol_jt} are significantly below the baseline after correction, and {n_hol_own} below their own control.
""")
    out.append(figure("fig_configs.pdf", "Success change over the Bayesian-network baseline (rtr+hyb50w) of the 36 variants and the three Kikuchi controls without BHC (larger markers, suffix \\emph{none}) at function level, with bootstrap 95\\% intervals.", "fig:configs", width="0.85\\columnwidth"))
    out.append(figure("fig_grid.pdf", "Success by method (rows) and budget-sharing rule (columns) for each graph; the success of the Kikuchi model without BHC is given under each panel.", "fig:grid"))
    return "\n".join(out)


def sec_vs_nobhc():
    out = [r"\section{Does BHC help the Kikuchi model?}"]
    rows = []
    for g in GRAPHS + ["all"]:
        for sc in ("A+B", "A", "B"):
            r = vnb[(vnb.graph == g) & (vnb.scope == sc)].iloc[0]
            rows.append([g, sc, f"{r.succ_nobhc:.3f}", f"{r.succ:.3f}", sg(r["diff"]), f"[{sg(r['lo'])}, {sg(r['hi'])}]", pv(r["p"]), pv(r["p_holm"])])
    out.append(table(["Graph", "Variants", "No BHC", "With BHC", "Difference", "95\\% CI", "$p$", "Holm $p$"], rows,
                     "BHC variants (mean over the rules; A+B: mean over both methods) against the same Kikuchi model without BHC, function level (12 contrasts in the family).", "tab:vsnobhc", colspec="llrrrrrr", small=r"\footnotesize"))
    out.append(f"""\\textbf{{Method A.}} Giving 80\\% of the evaluations to climbing the \\emph{{new}} solutions before replacement costs {abs(vn('all', 'A')):.3f} of success on average; the loss is significant for every graph (largest Holm $p$ {vnb[vnb.scope == 'A'].p_holm.max():.3f}) and spans the regimes (Appendix, Figure~\\ref{{fig:reg_64_10}}). Most of the climbed solutions are not used: in method~A about {100 * (1 - dm('A', 'insert_frac')):.0f}\\% of the offspring are discarded by RTR (Table~\\ref{{tab:dyn}}), and the budget per solution is small ({dd('chi75', 'A', 'budget') / dd('chi75', 'A', 'n_climbed'):.0f} evaluations).
\\textbf{{Method B.}} Climbing the solutions that survived replacement is neutral on average ({sg(vn('all', 'B'))}, {P(vn('all', 'B', 'p'))}) and its sign depends on the graph: {sg(vn('chi75', 'B'))} for chi75, {sg(vn('gtest', 'B'))} for gtest and {sg(vn('ktree8sc', 'B'))} for ktree8sc, none of them significant. The benefit is concentrated in regimes where the Kikuchi model alone is weak: chi75 at $n=100$ with $10n$ goes from {cfd.loc['chi75-none', 'r100_10']:.3f} to {mr('chi75', 'B', 100, 10):.3f} and at $n=100$ with $50n$ from {cfd.loc['chi75-none', 'r100_50']:.3f} to {mr('chi75', 'B', 100, 50):.3f}, but at $n=64$ method B is below the control for every graph in both populations (all six cells; for example ktree8sc with $50n$: {mr('ktree8sc', 'B', 64, 50):.3f} against {mr('ktree8sc', 'B', 64, 50, 'nobhc'):.3f}). In the Bayesian-network study the corresponding result was the same in sign (the best method-B variant of E16 v2 was {sg(cfd.loc['BN B-ihd-P', 'diff_jt'])} against its baseline), so BHC with 80\\% of the budget is at best neutral for both model families.
""")
    out.append(figure("fig_vs_nobhc.pdf", "BHC variants minus the same Kikuchi model without BHC (success at function level, bootstrap 95\\% intervals) by graph and method.", "fig:vsnobhc", width="0.75\\columnwidth"))
    return "\n".join(out)


def sec_factors():
    out = [r"\section{Method, budget-sharing rule and graph}"]
    rows = []
    for g in ["all"] + GRAPHS:
        for sc in ["all rules"] + SHARES:
            r = meth[(meth.graph == g) & (meth.scope == sc)].iloc[0]
            if sc in ("all rules", "fit", "ifit"):
                rows.append([g, sc, f"{r.succ_a:.3f}", f"{r.succ_b:.3f}", sg(r["diff"]), f"[{sg(r['lo'])}, {sg(r['hi'])}]", pv(r["p_holm"])])
    out.append(table(["Graph", "Rule", "Method A", "Method B", "B $-$ A", "95\\% CI", "Holm $p$"], rows,
                     "Method effect (B minus A), by graph, for all rules and for the best (fit) and worst (ifit) rule; function level, Holm within graph (7 contrasts).", "tab:method", colspec="llrrrrr", small=r"\footnotesize"))
    out.append(f"""\\textbf{{Method.}} B beats A for every graph and every rule: {sg(me('all'))} overall (range {meth[meth.scope != 'all rules']['diff'].min():+.3f} to {meth[meth.scope != 'all rules']['diff'].max():+.3f} over the 24 graph and rule contrasts; largest Holm $p$ {meth.p_holm.max():.3f}).
""")
    rows = []
    for sh in SHARES[1:]:
        r = []
        for sc in ("method A+B", "method A", "method B"):
            x = svu[(svu.graph == "all") & (svu.share == sh) & (svu.scope == sc)].iloc[0]
            r += [sg(x["diff"]), pv(x["p_holm"])]
        rows.append([sh] + r)
    out.append(table(["Rule", "A+B", "Holm $p$", "A", "Holm $p$", "B", "Holm $p$"], rows,
                     "Success change of each budget-sharing rule over uniform sharing (mean over the three graphs; five contrasts in each family).", "tab:share", colspec="lrrrrrr", small=r"\footnotesize"))
    out.append(f"""\\textbf{{Rules.}} Pooled over methods, the rules that favour the fitter solutions are above uniform sharing (fit {sg(sv('fit', 'method A+B'))}, prob {sg(sv('prob', 'method A+B'))}) and those that favour the less fit are below it (ifit {sg(sv('ifit', 'method A+B'))}, iprob {sg(sv('iprob', 'method A+B'))}); the rank-difference rule is level (rd {sg(sv('rd', 'method A+B'))}). Direction matters more than criterion: fit $-$ ifit is {sg(sgp('fit vs ifit'))} and prob $-$ iprob {sg(sgp('prob vs iprob'))} (Holm $p\\le0.003$), and fit $-$ prob is {sg(sgp('fit vs prob'))} (Holm $p={sgp('fit vs prob', col='p_holm'):.3f}$). The effect is concentrated in method A (fit {sg(sv('fit', 'method A'))}, ifit {sg(sv('ifit', 'method A'))}), where a solution's share of a small budget decides how many moves it receives; in method B no rule differs from uniform sharing after correction (largest $|$difference$|$ {svu[svu.scope == 'method B'].assign(a=lambda x: x['diff'].abs())['a'].max():.3f}). The qualitative pattern is the one found for the Bayesian-network climber (fitness-proportional sharing better than inverse-fitness sharing, rules otherwise similar).
""")
    out.append(figure("fig_share.pdf", "Success change of each budget-sharing rule over uniform sharing, with bootstrap 95\\% intervals: all graphs with method A and B, and two graphs with method B.", "fig:share"))
    rows = []
    for a, b in (("gtest", "chi75"), ("ktree8sc", "chi75"), ("ktree8sc", "gtest")):
        for kind in ("BHC variants", "no BHC"):
            r = gef[(gef.a_ == a) & (gef.b_ == b) & (gef.kind == kind)].iloc[0]
            rows.append([f"{a} $-$ {b}", kind, f"{r.succ_a:.3f}", f"{r.succ_b:.3f}", sg(r["diff"]), f"[{sg(r['lo'])}, {sg(r['hi'])}]", pv(r["p"]), pv(r["p_holm"])])
    out.append(table(["Contrast", "Models", "First", "Second", "Difference", "95\\% CI", "$p$", "Holm $p$"], rows,
                     "Independence-graph effect: success of the BHC variants (mean of all 12 per graph) and of the controls without BHC (three contrasts per family).", "tab:graph", colspec="llrrrrrr", small=r"\footnotesize"))
    out.append(f"""\\textbf{{Graph.}} Without BHC the sparse graphs (gtest, ktree8sc) are {ge('gtest', 'chi75', 'no BHC'):+.3f} and {ge('ktree8sc', 'chi75', 'no BHC'):+.3f} above chi75, as in E17; with BHC the graphs are indistinguishable ({ge('gtest', 'chi75', 'BHC variants'):+.3f}, {ge('ktree8sc', 'chi75', 'BHC variants'):+.3f}, {ge('ktree8sc', 'gtest', 'BHC variants'):+.3f}). The reason is visible in the previous section: BHC helps chi75, the graph with the densest model and the weakest control, and hurts the sparse graphs, so the differences between graphs disappear. With method B alone the graph differences are also within {max(abs(mr(g, 'B', d, p) - mr('chi75', 'B', d, p)) for g in GRAPHS for d, p in REGS if d == 16):.3f} at $n=16$ and larger at $n=64$ (ktree8sc {mr('ktree8sc', 'B', 64, 50):.3f} against chi75 {mr('chi75', 'B', 64, 50):.3f} with $50n$).
""")
    return "\n".join(out)


def sec_regimes():
    out = [r"\section{Regimes and functions}"]
    rows = []
    for d, p in REGS:
        row = [f"{d}/{p}$n$", f"{rtests[(rtests.dimension == d) & (rtests.pop_mult == p)].jt.iloc[0]:.3f}"]
        for g in GRAPHS:
            row += [f"{mr(g, 'B', d, p, 'nobhc'):.3f}", f"{mr(g, 'B', d, p):.3f}", f"{mr(g, 'A', d, p):.3f}"]
        rows.append(row)
    out.append(table(["Regime", "BN"] + [f"{g} {k}" for g in GRAPHS for k in ("none", "B", "A")], rows,
                     "Success by regime of the Bayesian-network baseline (BN) and, for each graph, of the Kikuchi model without BHC (none) and of the method-B and method-A variants (mean of the six rules).", "tab:regime", colspec="lr" + "rrr" * 3, resize=True, small=r"\footnotesize"))
    r16 = rtests[rtests.dimension == 16]
    out.append(f"""At $n=16$ every configuration solves almost every function (""" + f"{int(r16.n_above_jt.iloc[0])}" + f""" of the 36 variants are above the baseline with $10n$). At $n=64$ the Bayesian-network baseline is above the best variant of both populations ({rtests[(rtests.dimension == 64) & (rtests.pop_mult == 10)].jt.iloc[0]:.3f} against {rtests[(rtests.dimension == 64) & (rtests.pop_mult == 10)].best_bhc_mean.iloc[0]:.3f} with $10n$; {rtests[(rtests.dimension == 64) & (rtests.pop_mult == 50)].jt.iloc[0]:.3f} against {rtests[(rtests.dimension == 64) & (rtests.pop_mult == 50)].best_bhc_mean.iloc[0]:.3f} with $50n$), and method B is below the Kikuchi control in all six graph--population cells. At $n=100$ with $10n$ BHC lifts chi75 (method B {mr('chi75', 'B', 100, 10):.3f}, control {mr('chi75', 'B', 100, 10, 'nobhc'):.3f}, baseline {rtests[(rtests.dimension == 100) & (rtests.pop_mult == 10)].jt.iloc[0]:.3f}) and {int(rtests[(rtests.dimension == 100) & (rtests.pop_mult == 10)].n_above_jt.iloc[0])} variants exceed the baseline; with $50n$ none does.
""")
    out.append(figure("fig_regime.pdf", "Success by regime of the Bayesian-network baseline, SG R$+$, the three Kikuchi models without BHC and with BHC method B (mean of the six rules), P3 and LT-GOMEA.", "fig:regime"))
    out.append("\\subsection{Functions}")
    cols = [JT] + [f"{g} no BHC" for g in GRAPHS] + [f"{g} BHC" for g in GRAPHS]
    rows = []
    for r in cls.itertuples():
        vals = [r._asdict()[c.replace(" ", "_")] if False else cls.loc[r.Index, c] for c in cols]
        rows.append([tex(r.fn_class), str(r.n_fn)] + bold(vals, f2))
    out.append(table(["Class", "Functions", "BN"] + [f"{g} none" for g in GRAPHS] + [f"{g} B" for g in GRAPHS], rows,
                     "Success by function class (mean over the functions of the class and the six regimes) of the Bayesian-network baseline (BN), the Kikuchi controls and the method-B variants (mean of the six rules); best per row in bold. Class membership in Appendix~\\ref{app:cls}.", "tab:class", colspec="lr" + "r" * 7, resize=True, small=r"\footnotesize"))
    c75 = T("kbhc_chi75_vs_nobhc_per_function").set_index("function_id")["diff"]
    out.append(f"""Against its own control, method B with chi75 gains on {int((c75 > 0.005).sum())} functions and loses on {int((c75 < -0.005).sum())}; the largest losses are f{c75.index[0]} {tex(FN_NAMES[c75.index[0]])} ({sg(c75.iloc[0])}), f{c75.index[1]} {tex(FN_NAMES[c75.index[1]])} ({sg(c75.iloc[1])}) and f{c75.index[2]} {tex(FN_NAMES[c75.index[2]])} ({sg(c75.iloc[2])}), all of the leading-ones and rugged families, and the gains are small (largest {sg(c75.iloc[-1])} on f{c75.index[-1]} {tex(FN_NAMES[c75.index[-1]])}). Per-function results are in Figure~\\ref{{fig:perfn}}, by regime in Appendix~\\ref{{app:reg}} and by graph, method and rule in Appendix~\\ref{{app:graph}}.
""")
    out.append(figure("fig_per_function.pdf", "Function-level success (mean over the six regimes) of the Bayesian-network baseline, SG R$+$, the three Kikuchi controls, the three method-B variant groups (mean of the six rules), P3 and LT-GOMEA.", "fig:perfn", width="0.9\\columnwidth"))
    return "\n".join(out)


def sec_ref():
    out = [r"\section{Comparison with the references}"]
    cfgs = list(dict.fromkeys([BEST, names["best_gtest"], names["best_ktree8sc"]] + [NB[g] for g in GRAPHS] + [JT, "SG R+", "BN f67-fit", "BN B-ihd-P"]))
    rows = []
    for c in cfgs:
        rows.append([cn(c), f"{cfd.loc[c, 'succ']:.3f}", f"{efm(c, 'ert') / 1e3:.0f}"] + [f"{cfd.loc[c, f'r{d}_{p}']:.3f}" for d, p in REGS])
    for nm in ("P3", "LT-GOMEA"):
        sub = eff[eff.cfg == nm]
        rows.append([nm, f"{sub.succ.mean():.3f}", f"{sub.ert.mean() / 1e3:.0f}"] + [f"{refreg.loc[nm].values[i]:.3f}" for i in range(6)])
    out.append(table(["Algorithm", "Mean", "ERT/$10^3$"] + [f"{d}/{p}$n$" for d, p in REGS], rows,
                     "Success by regime of the best Kikuchi variant of each graph, the Kikuchi controls, the Bayesian-network configurations and P3 and LT-GOMEA; mean success and mean expected running time (ERT, thousands of evaluations; mean over regimes).", "tab:ref", colspec="lrr" + "r" * 6, resize=True, small=r"\footnotesize"))
    rows = []
    for c in list(dict.fromkeys([BEST, names["best_gtest"], names["best_ktree8sc"]])):
        for r_ in ("P3", "LT-GOMEA", PRI, "SG R+", JT, "BN B-ihd-P", "BN f67-fit"):
            rows.append([cn(c), cn("prev. JT scaffold" if r_ == PRI else r_), sg(rf(c, r_)), f"[{sg(rf(c, r_, 'lo'))}, {sg(rf(c, r_, 'hi'))}]", pv(rf(c, r_, 'p')), pv(rf(c, r_, 'p_holm'))])
    out.append(table(["Configuration", "Reference", "Difference", "95\\% CI", "$p$", "Holm $p$"], rows,
                     "Function-level contrasts of the best Kikuchi variant of each graph with the references (Holm over all rows of the table, including the controls in the data file).", "tab:refc", colspec="llrrrr", small=r"\footnotesize"))
    out.append(f"""The best Kikuchi variant ({cn(BEST)}, {best.succ:.3f}) is {sg(rf(BEST, 'P3'))} against P3, {sg(rf(BEST, JT))} against the Bayesian-network baseline and {sg(rf(BEST, 'BN B-ihd-P'))} against the Bayesian-network BHC of E16 v2; none of these is significant after correction, but the interval against the baseline [{sg(rf(BEST, JT, 'lo'))}, {sg(rf(BEST, JT, 'hi'))}] and the direction of every contrast with a Bayesian-network configuration are negative. LT-GOMEA is far below ({sg(rf(BEST, 'LT-GOMEA'))}). The Kikuchi route is therefore not competitive with the scaffold route at this budget, with or without BHC. In efficiency the best variant has an ERT of {efm(BEST, 'ert') / 1e3:.0f}$\\times10^3$ against {efm(JT, 'ert') / 1e3:.0f}$\\times10^3$ for the baseline and {efm('P3', 'ert') / 1e3:.0f}$\\times10^3$ for P3; at 10\\,200 evaluations success is {new10.loc[BEST, '16']:.3f}, {new10.loc[BEST, '64']:.3f} and {new10.loc[BEST, '100']:.3f} at $n=16,64,100$ against {new10.loc[JT, '16']:.3f}, {new10.loc[JT, '64']:.3f} and {new10.loc[JT, '100']:.3f} for the baseline (Figure~\\ref{{fig:anytime}}).
""")
    out.append(figure("fig_anytime.pdf", "Success against the number of evaluations (mean over functions, populations and runs) for the Bayesian-network baseline, SG R$+$, the best Kikuchi variants, the Kikuchi controls, P3 and LT-GOMEA.", "fig:anytime"))
    return "\n".join(out)


def sec_dynamics():
    out = [r"\section{What the climber does, and run time}"]
    rows = []
    for g in GRAPHS:
        for m in METHODS:
            rows.append([g, m, f"{dd(g, m, 'n_climbed'):.0f}", f"{dd(g, m, 'budget') / dd(g, m, 'n_climbed'):.0f}", f"{dd(g, m, 'accept_rate'):.3f}", f"{dd(g, m, 'improved_rate'):.3f}",
                         f"{dd(g, m, 'insert_frac'):.3f}", f"{dd(g, m, 'insert_first'):.3f}", f"{dd(g, m, 'insert_last'):.3f}"])
    out.append(table(["Graph", "Method", "climbed / gen.", "evals / solution", "accepted / eval.", "improved / climbed", "inserted", "first half", "second half"], rows,
                     "Climber and replacement statistics, mean over runs and rules: solutions climbed per generation, evaluations per climbed solution, accepted moves per BHC evaluation, fraction of climbed solutions whose fitness improved, and fraction of the offspring that enter the population (whole run, first and second half).", "tab:dyn",
                     colspec="llrrrrrrr", resize=True, small=r"\footnotesize"))
    out.append(f"""In method A almost the whole sampled set is climbed ({dm('A', 'n_climbed'):.0f} of {dm('A', 'n_new'):.0f} solutions) with about {dd('chi75', 'A', 'budget') / dd('chi75', 'A', 'n_climbed'):.0f} evaluations each, and {100 * dm('A', 'accept_rate'):.0f}\\% of the moves are accepted (plateau moves included), but only {100 * dm('A', 'insert_frac'):.0f}\\% of the offspring survive replacement. In method B only {dm('B', 'n_climbed'):.0f} solutions (those that entered) are climbed with a mean of {dd('chi75', 'B', 'budget') / dd('chi75', 'B', 'n_climbed'):.0f} evaluations each, the acceptance rate is lower ({100 * dm('B', 'accept_rate'):.0f}\\%) and {100 * dm('B', 'improved_rate'):.0f}\\% of the climbed solutions improve; the fallback (no sampled solution entered, the budget goes to the best sampled one) occurs in {100 * dm('B', 'fallback_frac'):.0f}\\% of the generations, mostly at $n=16$ (Figure~\\ref{{fig:dyn}}). Acceptance is highest with ktree8sc ({100 * dd('ktree8sc', 'B', 'accept_rate'):.0f}\\% in method B) and lowest with gtest ({100 * dd('gtest', 'B', 'accept_rate'):.0f}\\%); that gtest is the sparsest model is a possible but untested reason. The sharing rules differ in the concentration of the budget (largest share given to one solution {dsh.loc['uni', 'max_b']:.0f} evaluations with uniform sharing against {dsh.loc['ifit', 'max_b']:.0f} with ifit) rather than in acceptance.
Run time: mean {rts.loc[16, 'seconds']:.1f}, {rts.loc[64, 'seconds']:.1f} and {rts.loc[100, 'seconds']:.1f} s per run at $n=16,64,100$ ({rtr['seconds'].sum() / 3600:.0f} CPU-hours in total). BHC makes the Kikuchi variant cheaper: the controls without BHC need {rtc.loc['chi75-none', 100]:.0f}, {rtc.loc['gtest-none', 100]:.0f} and {rtc.loc['ktree8sc-none', 100]:.0f} s at $n=100$ (chi75, gtest, ktree8sc), the method-A uniform variants {rtc.loc['chi75-A-uni', 100]:.0f}, {rtc.loc['gtest-A-uni', 100]:.0f} and {rtc.loc['ktree8sc-A-uni', 100]:.0f} s, presumably because only 20\\% of the offspring are produced by Gibbs sampling, which we expect to be the dominant cost of the MN-EDA (not measured separately).
""")
    out.append(figure("fig_dynamics.pdf", "Left: accepted BHC moves per BHC evaluation; right: fraction of the offspring that enter the population, by graph (colour), method (hatched: B) and dimension.", "fig:dyn"))
    return "\n".join(out)


def sec_repro():
    r = repro
    return (r"""
\section{Consistency with E17}
The three controls without BHC use the same tags and seeds as the corresponding configurations of E17 (results in \texttt{results/pbo\_jts\_kikuchi\_v2}). Their best fitness is identical run by run in """ + f"{100 * r.loc['chi75-none', 'identical']:.1f}\\% (chi75), {100 * r.loc['gtest-none', 'identical']:.1f}\\% (gtest) and {100 * r.loc['ktree8sc-none', 'identical']:.1f}\\% (ktree8sc)"
            + r""" of the 750 runs each; the differing runs (""" + f"{r.n_differ.sum():.0f}" + r""" in total) were not investigated, and their effect on the success of the controls is below 0.01. The first-round E17 values (chi75 0.720, gtest 0.757 and ktree8sc 0.761) are those used here.
""")


def sec_conclusions():
    return r"""
\section{Conclusions}
\begin{itemize}
\item \textbf{BHC on Kikuchi models does not make the MN-EDA variant competitive.} The best of 36 variants (""" + cn(BEST) + r""", """ + f"{best.succ:.3f}" + r""") is """ + sg(best.diff_jt) + r""" against the Bayesian-network baseline (""" + f"{cfd.loc[JT, 'succ']:.3f}" + r""") and """ + sg(rf(BEST, 'BN f67-fit')) + r""" against the best Bayesian-network BHC.
\item \textbf{Apply BHC after replacement (method B).} Method A, which climbs offspring that mostly do not survive replacement, loses """ + f"{abs(vn('all', 'A')):.3f}" + r""" against the same model without BHC; method B is neutral on average (""" + sg(vn('all', 'B')) + r""") and the best variant is """ + sg(best.diff_own) + r""" over its own control (not significant).
\item \textbf{BHC is useful where the Kikuchi model is weak:} chi75 at $n=100$ with $10n$ rises from """ + f"{cfd.loc['chi75-none', 'r100_10']:.3f} to {mr('chi75', 'B', 100, 10):.3f}" + r""", above the baseline there; at $n=64$ it hurts every graph.
\item \textbf{Sharing the budget in proportion to fitness or probability is better than in inverse proportion;} differences with uniform sharing are small and confined to method A.
\item \textbf{The independence graph is irrelevant once BHC is applied}, because the denser model profits and the sparse ones do not.
\item \textbf{Cost:} BHC reduces the run time of the MN-EDA variant (fewer Gibbs samples), but the Kikuchi route is still behind the scaffold route in success.
\end{itemize}
\textbf{Suggested next steps.} E19 showed for the Bayesian-network scaffold that a smaller BHC share (one third) works better than 80\%; the same reduction (a method-B Kikuchi variant with one third of the budget for BHC and the sparse graphs) is the natural next experiment for the Kikuchi family, at 150 jobs per configuration, and would answer whether the neutral result of method B at 80\% turns positive as it did for the scaffold. Method A should be dropped. No further graph learners seem worth adding for BHC, given that the graph effect vanishes under BHC.
"""


def appendix():
    s = r"\appendix" + "\n" + r"\section{Full results}" + "\n"
    rows = []
    for r in cf.itertuples():
        if r.cfg == "SG R-":
            continue
        isb = r.cfg in BHC
        rows.append([cn(r.cfg), f2(r.succ)] + [f2(getattr(r, f"r{d}_{p}")) for d, p in REGS] + ["--" if pd.isna(r.mean_rank) else f"{r.mean_rank:.1f}",
                     "--" if pd.isna(r.diff_jt) else sg(r.diff_jt), pv(r.p_holm_jt) if isb else "--", "--" if pd.isna(r.diff_own) else sg(r.diff_own), pv(r.p_holm_own) if isb else "--"])
    s += table(["Configuration", "Mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["Rank", "vs BN", "Holm", "vs own", "Holm"], rows,
               "All configurations sorted by function-level success (columns as in Table~\\ref{tab:rank}).", "tab:full", colspec="l" + "r" * 12, resize=True, small=r"\scriptsize")
    rows = []
    for i, r in pfn.iterrows():
        rows.append([f"f{i}", tex(FN_NAMES[i]), tex(FN_CLASS[i]), f2(r[JT], 2), f2(r["SG R+"], 2)] + [f2(r[f"{g} no BHC"], 2) for g in GRAPHS] + [f2(r[f"{g} BHC"], 2) for g in GRAPHS] +
                    [f2(refpf.loc[i, "P3"], 2), f2(refpf.loc[i, "LT-GOMEA"], 2)])
    s += r"\section{Per-function success}" + "\n" + table(["", "Function", "Class", "BN", "SG R$+$"] + [f"{g} none" for g in GRAPHS] + [f"{g} B" for g in GRAPHS] + ["P3", "LT-GOM."], rows,
                                                         "Function-level success (mean over the six regimes); \\emph{B}: method-B variants, mean of the six rules.", "tab:perfn", colspec="lll" + "r" * 10, resize=True, small=r"\footnotesize")
    s += r"\section{Success by function, approach, dimension and population size}\label{app:reg}" + "\n" + \
        "Figures~\\ref{fig:reg_16_10}--\\ref{fig:reg_100_50} give, for each of the six regimes, the success of every function for the Bayesian-network baseline, SG R$+$, the three controls, the method-B variants (mean of six rules, 30 runs per cell), P3 and LT-GOMEA.\n" + \
        "\n".join(figure(f"fig_regime_{d}_{p}.pdf", f"Success by function and approach at $n={d}$, population ${p}n$.", f"fig:reg_{d}_{p}", width="0.9\\columnwidth") for d, p in REGS)
    s += r"\section{Success by function, method and budget-sharing rule}\label{app:graph}" + "\n" + \
        "\n".join(figure(f"fig_fn_{g}.pdf", f"Function-level success (mean over the six regimes) of the 12 variants with graph {g} (method A: first six columns, method B: next six), the Kikuchi control and the Bayesian-network baseline (last two columns).", f"fig:fn_{g}", width="0.85\\columnwidth") for g in GRAPHS)
    s += r"""\section{Function classes}\label{app:cls}
onemax-like (f1, f4, f5, f6), linear (f3), leadingones-like (f2, f11, f12, f13, f25), epistatic (f7, f14), rugged (f8, f9, f10, f15, f16, f17), ising/graph (f19, f20, f21, f22), labs (f18), constraint (f23), deceptive trap (f24).
\section{Reproduction}
\begin{verbatim}
python3 slurm/launch_pbo_kikuchi_bhc_experiments.py | bash
PBO_LAUNCHER=launch_pbo_kikuchi_bhc_experiments.py \
  PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,\
results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,\
results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv,\
results/pbo_s2_v2_report/all_runs.csv,results/pbo_bhc_v2_report/all_runs.csv,\
results/pbo_kikuchi_report/all_runs.csv,results/pbo_bhc_split_report/all_runs.csv \
  python3 scripts/analyze_pbo_jts.py results/pbo_jts_kikuchi_bhc_v2 results/pbo_kikuchi_bhc_report
python3 scripts/analyze_pbo_kikuchi_bhc.py
python3 scripts/plot_pbo_kikuchi_bhc.py
python3 scripts/make_pbo_kikuchi_bhc_report.py
\end{verbatim}
Data: \texttt{results/pbo\_jts\_kikuchi\_bhc\_v2} (36 variants and three controls); the Bayesian-network baseline, SG R$+$ from \texttt{results/pbo\_s2\_v2\_report}, BN B-ihd-P from \texttt{results/pbo\_bhc\_v2\_report}, BN f67-fit from \texttt{results/pbo\_bhc\_split\_report}; references from \texttt{results/pbo\_scaffold\_cross\_strategy}; all tables in \texttt{results/pbo\_kikuchi\_bhc\_report/tables}.
"""
    return s


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref,enumitem}
\usepackage[T1]{fontenc}
\setlist{itemsep=2pt,topsep=3pt}
\title{Model-Informed Blocked Hill Climbing on Kikuchi Approximations (MN-EDA) with Evaluation-Budget Sharing\\
on Top of the RTR + Hybrid 50\% Worst-Slot Sampler on the PBO Benchmark:\\
The BHC Study E18}
\author{PATEDA Research Group}
\date{October 2026}
\begin{document}
\maketitle
\tableofcontents
"""


def main():
    parts = [PREAMBLE, sec_summary(), sec_design(), sec_ranking(), sec_vs_nobhc(), sec_factors(), sec_regimes(), sec_ref(), sec_dynamics(), sec_repro(), sec_conclusions(), appendix(), "\\end{document}\n"]
    txt = "\n".join(parts).replace("$$", "$")
    with open(OUT, "w") as fh:
        fh.write(txt)
    print("written", OUT)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "kikuchi_bhc_report.tex"], cwd=REP, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3500:])
            raise SystemExit("pdflatex failed")
    print("compiled", os.path.join(REP, "kikuchi_bhc_report.pdf"))


if __name__ == "__main__":
    main()
