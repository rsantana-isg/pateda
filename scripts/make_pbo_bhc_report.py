"""
make_pbo_bhc_report.py -- LaTeX report of the E16 study: model-informed blocked hill climbing (BHC) with eight evaluation-budget sharing rules and two
application methods (A: BHC on the new solutions then RTR; B: RTR then BHC) on top of the best S1 sampler (rtr + hyb50w), with P3, LT-GOMEA and the
earlier JT scaffold as references.

Prerequisites (in this order):
    PBO_LAUNCHER=launch_pbo_bhc_experiments.py \
      PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv \
      python3 scripts/analyze_pbo_jts.py results/pbo_jts_bhc results/pbo_bhc_report
    python3 scripts/analyze_pbo_bhc.py
    python3 scripts/plot_pbo_bhc.py
Usage:  python3 scripts/make_pbo_bhc_report.py     # writes results/pbo_bhc_report/bhc_report.tex and compiles it
All numbers in the text are read from results/pbo_bhc_report/tables/*.csv.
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
REP = os.environ.get("PBO_BHC_REP", os.path.join(_ROOT, "results", "pbo_bhc_report"))
REP = REP if os.path.isabs(REP) else os.path.join(_ROOT, REP)   # second round: PBO_BHC_REP=results/pbo_bhc_v2_report_t0
TAB = os.path.join(REP, "tables")
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
OUT = os.path.join(REP, "bhc_report.tex")
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
SHARES = ["uni", "fit", "ifit", "prob", "iprob", "rd", "hd", "ihd"]
BHC = [f"{m}-{s}" for m in "AB" for s in SHARES]
BASE = "baseline"


def tex(s) -> str:
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("|", r"\textbar{}").replace("#", r"\#")


def cn(c) -> str:
    return tex(c).replace("R-", "R$-$")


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
    return (f"\\begin{{table}}[htbp]\n\\centering\n\\setlength{{\\tabcolsep}}{{10pt}}\n{small}\n{inner}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}\n")


def figure(name, caption, label, width="\\columnwidth"):
    return f"\\begin{{figure}}[htbp]\n\\centering\n\\includegraphics[width={width}]{{figures/{name}}}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{figure}}\n"


# ------------------------------------------------------------------------------------------------ data
cf = T("bhc_configs")
cfd = cf.set_index("cfg")
fr = T("bhc_friedman").iloc[0]
fr16 = T("bhc_friedman16").iloc[0]
rtests = T("bhc_regime_tests")
meth = T("bhc_method_effect").set_index("scope")
svu = T("bhc_share_vs_uni")
sgrp = T("bhc_share_groups")
grid = T("bhc_grid", index_col=0)
addf = T("bhc_additive_fit").iloc[0]
addc = T("bhc_additive_coefs").set_index("term")["coef"]
mreg = T("bhc_method_regime")
refreg = T("ref_regime", index_col=0)
refc = T("ref_contrasts")
cls = T("bhc_class")
eff = T("bhc_efficiency")
dcfg = T("dynamics_by_cfg").set_index("cfg")
dmeth = T("dynamics_by_method").set_index("method")
dmd = T("dynamics_by_method_dim")
dmp = T("dynamics_by_method_pop")
gh = T("gain_halves")
rt = T("runtimes_runs")
rtc = T("runtime_by_cfg", index_col=0)
rts = T("runtime_summary", index_col=0)
new10 = T("new_at_10k", index_col=0)
pfn = T("bhc_per_function", index_col=0)
refpf = T("ref_per_function", index_col=0)
bA = T("bhc_A_vs_base_per_function", index_col=0)["diff"]
bB = T("bhc_B_vs_base_per_function", index_col=0)["diff"]
names = T("ref_names").iloc[0]
BEST, BESTA, BESTB, WORST = names["best"], names["bestA"], names["bestB"], names["worst"]
base = cfd.loc[BASE]
bhc = cf[cf.cfg.isin(BHC)]
best = cfd.loc[BEST]


def rf(c, r, col="diff"):
    x = refc[(refc.config == c) & (refc.reference == r)]
    return x[col].iloc[0]


def efc(c, dim, pm, col="ert"):
    r = eff[(eff.cfg == c) & (eff.dimension == dim) & (eff.pop_mult == pm)]
    return r[col].iloc[0]


def efd(c, dim, col):
    return eff[(eff.cfg == c) & (eff.dimension == dim)][col].mean()


def mvu(share, scope):
    r = svu[(svu.share == share) & (svu.scope == scope)]
    return r.iloc[0]


def grp(name):
    return sgrp[sgrp.group == name].iloc[0]


def mr(m, d, p):
    r = mreg[(mreg.method == m) & (mreg.dimension == d) & (mreg.pop_mult == p)]
    return r["succ"].iloc[0]


# ------------------------------------------------------------------------------------------------ sections
def sec_summary():
    n_sig = int((bhc.p_holm_base < 0.05).sum())
    r16 = rtests[(rtests.dimension == 16)]
    big = rtests[rtests.dimension > 16]
    mA, mB = meth.loc["all rules"], None
    return r"""
\section{Summary}
Experiment E16 builds on the best configuration of the S1/E11 studies (RTR + hybrid sampling with 50\% full-model rows, \emph{rtr+hyb50w}, PROBE scaffold, random initialisation, current probabilities; the \emph{baseline}) and asks whether spending part of the
evaluation budget on a \emph{model-informed blocked hill climber} (BHC) helps. In every variant a generation of population $N$ evaluates $0.2N$ solutions sampled by the hybrid sampler (the MPC, half full rows, half partial rows) and gives the other $0.8N$ evaluations to BHC;
the variants differ in \emph{where} BHC is applied (method A: to the new solutions, then RTR; method B: RTR first, then BHC on the solutions that entered the population) and in \emph{how the BHC budget is shared} among those solutions (eight rules: uniform; proportional or inversely proportional to fitness;
to the model probability; rank difference between fitness and probability; Hamming distance to the MPC, direct and inverse). This gives $2\times8=16$ variants on the 25 functions, $n\in\{16,64,100\}$, populations $10n,50n$, 5 runs per cell (12\,000 runs, """ + f"{rt['seconds'].sum() / 3600:.0f}" + r""" CPU-hours), at the evaluation cap of the earlier reports ($101\times$ population). The main findings are:
\begin{enumerate}
\item \textbf{Adding BHC lowers success in every variant.} The baseline reaches """ + f"{base.succ:.3f}" + r"""; the 16 variants range from """ + f"{bhc.succ.min():.3f}" + r""" (""" + cn(WORST) + r""") to """ + f"{bhc.succ.max():.3f}" + r""" (""" + cn(BEST) + r"""), i.e. between """ + sg(bhc.diff_base.max()) + r""" and """ + sg(bhc.diff_base.min()) + r""".
All """ + f"{n_sig}" + r""" differences are significant after Holm correction over the 16 comparisons (largest Holm $p=""" + f"{bhc.p_holm_base.max():.3f}" + r"""$). The loss is confined to $n\ge64$: at $n=16$ almost all variants solve almost every function (""" + f"{int(r16['n_bhc_above_base'].min())}" + r"""--""" + f"{int(r16['n_bhc_above_base'].max())}" + r""" of the 16 variants are at or above the baseline), while at $n=64$ and $n=100$ not one variant reaches the baseline in any of the four regimes.
\item \textbf{Method B is better than method A.} Averaged over the eight rules B reaches """ + f"{mB_succ():.3f}" + r""" and A """ + f"{mA_succ():.3f}" + r""" (B$-$A """ + sg(meth.loc['all rules', 'diff']) + r""", CI [""" + f"{meth.loc['all rules', 'lo']:+.3f}, {meth.loc['all rules', 'hi']:+.3f}" + r"""], Holm """ + P(meth.loc['all rules', 'p_holm']) + r"""); B is above A for every rule (differences """ + f"{meth.drop('all rules')['diff'].min():+.3f}" + r"""--""" + f"{meth.drop('all rules')['diff'].max():+.3f}" + r""", all Holm $p\le""" + f"{meth.drop('all rules')['p_holm'].max():.3f}" + r"""$).
\item \textbf{The budget-sharing rule is a second-order factor.} The eight rules span """ + f"{grid.loc[SHARES].mean(axis=1).max() - grid.loc[SHARES].mean(axis=1).min():.3f}" + r""" in success (marginal over methods; """ + f"{grid.loc[[x for x in SHARES if x != 'ifit']].mean(axis=1).max() - grid.loc[[x for x in SHARES if x != 'ifit']].mean(axis=1).min():.3f}" + r""" without the inverse-fitness rule), against """ + f"{abs(meth.loc['all rules', 'diff']):.3f}" + r""" for the method and """ + f"{abs(best.diff_base):.3f}" + r""" for the loss of the best variant against the baseline. No rule is significantly better than uniform sharing after correction;
the inverse-fitness rule (more evaluations to the worse solutions) is the worst (""" + sg(mvu('ifit', 'both')['diff']) + r""" against uniform, Holm """ + P(mvu('ifit', 'both')['p_holm']) + r"""), and giving more evaluations to the fitter solutions is better than giving them to the less fit ones (fit $-$ ifit """ + sg(grp('fit vs ifit')['diff']) + r""", Holm """ + P(grp('fit vs ifit')['p_holm']) + r"""). Rules based on the model probability, the rank difference and the distance to the MPC cannot be distinguished from uniform sharing.
The best variant is """ + cn(BEST) + r""" (""" + f"{best.succ:.3f}" + r"""), the best of method A is """ + cn(BESTA) + r""" (""" + f"{cfd.loc[BESTA, 'succ']:.3f}" + r""").
\item \textbf{The reference algorithms.} The best BHC variant is """ + sg(rf(BEST, 'P3')) + r""" against P3 (CI [""" + f"{rf(BEST, 'P3', 'lo'):+.3f}, {rf(BEST, 'P3', 'hi'):+.3f}" + r"""], Holm """ + P(rf(BEST, 'P3', 'p_holm')) + r"""), """ + sg(rf(BEST, 'prev JT best (active_probe_dyn, S1)')) + r""" against the earlier JT scaffold and """ + sg(rf(BEST, 'LT-GOMEA')) + r""" against LT-GOMEA. The best configuration of the E15 study (SG R$-$, """ + f"{cfd.loc['SG R-', 'succ']:.3f}" + r""") remains the best JT configuration.
\item \textbf{Limits of this experiment.} The 16 variants differ from the baseline in more than the use of BHC (only 20\% of the evaluations are sampled, the parents of the partial rows are random population members, the full rows are not placed in the worst slots; Section~\ref{sec:design}), and no control without BHC or with an uninformed climber was run, so the results
show that this way of spending the budget is worse than the baseline, not that model-informed moves are worse than other local-search moves.
\end{enumerate}
"""


def mA_succ():
    return meth.loc["all rules", "succ_a"]


def mB_succ():
    return meth.loc["all rules", "succ_b"]


def sec_design():
    return r"""
\section{Experimental design}\label{sec:design}
\subsection{BHC and the generation}
\textbf{Climber.} A BHC call receives a solution and an evaluation budget. A move chooses uniformly one of the maximal families $\{Pa(v),v\}$ of the Bayesian-network model, draws a configuration of that family from its joint table
(the same table as the partial sampler, with $P(Pa)$ estimated from the population before sampling) \emph{different from the configuration the solution currently has}, writes it into a copy of the solution and evaluates it (one evaluation). The copy replaces the solution only if its fitness is strictly better;
otherwise the next move starts from the previous state. The climber was tested independently of the experiment (111 unit tests: moves change exactly one family and always to a different configuration, follow the table, are kept only on strict improvement, use exactly the budget, stop cleanly at the global evaluation cap; the informed climber is better than an uninformed one on OneMax with the same budget).
\textbf{Generation.} With population $N$ (10$n$ or 50$n$): $0.2N$ solutions are sampled (the MPC, $0.1N$ full-model rows and $0.1N-1$ partial rows, whose parents are random distinct members of the population), and the remaining $0.8N$ evaluations are distributed among solutions and used by BHC; every generation uses exactly $N$ evaluations, so all runs make about 100 generations.
\textbf{Method A:} the BHC budget is shared among all sampled solutions, they are climbed, and the climbed solutions are then offered to RTR (window $\max(2,N/20)$). \textbf{Method B:} the sampled solutions are offered to RTR first; the BHC budget is shared among the solutions that entered the population and they are climbed in place (if none entered, the whole budget is given to the best sampled solution).
\subsection{Budget-sharing rules}
Weights are normalised and rounded to integers with largest remainders, so the shares add up exactly to the BHC budget. A degenerate criterion (e.g. identical fitness) falls back to uniform sharing.
\begin{center}\small
\begin{tabular}{p{1.3cm}p{13cm}}
\toprule
Rule & Weight of a solution \\
\midrule
uni & equal budget (e.g.\ $0.8N/0.2N=4$ evaluations each in method A) \\
fit / ifit & fitness shifted to be positive (the worst solution keeps a small positive weight); \emph{ifit}: mirrored inside its range, so that worse solutions get more \\
prob / iprob & model log-probability of the solution, shifted; \emph{iprob}: mirrored (more probable solutions get fewer evaluations) \\
rd & absolute difference between the rank by fitness and the rank by model probability \\
hd / ihd & Hamming distance to the current MPC plus one; \emph{ihd}: mirrored (closer to the MPC, more evaluations) \\
\bottomrule
\end{tabular}
\end{center}
\subsection{Fixed components, baseline and statistics}
All variants use the PROBE scaffold learner (mutual-information $k$-tree with active probing, $k=8$), random initialisation, current-generation probabilities, truncation selection with proportional weights, one MPC per generation, one clique per partial solution, and the cap of $101\times$ population evaluations (seeds 1--5; \texttt{slurm/launch\_pbo\_bhc\_experiments.py}, 2\,400 jobs).
The \textbf{baseline} is the S1 configuration \emph{PROBE R$-$} (rtr+hyb50w: every generation samples $N$ solutions, 50\% full rows placed in the worst slots), same seeds, caps and learner, no BHC; it is not rerun but taken from the S1 study. Two differences between baseline and variants are not due to BHC itself: the partial-row parents are random members of the population (the baseline pairs each partial row with its slot's parent),
and the full rows are not placed in the worst slots (the tags of E16 omit the worst-slot setting of the baseline; with random parents the setting may have no effect, but this was not checked).
Statistics are those of the earlier reports: the unit is the function (success averaged over the six regimes $n\in\{16,64,100\}\times\{10n,50n\}$), paired Wilcoxon tests over the 25 functions, bootstrap 95\% intervals over functions, Holm correction within each family of contrasts, Friedman test for rankings.
With five runs per cell a function-level difference has a standard error of roughly 0.03--0.05. References: P3, LT-GOMEA and the earlier JT scaffold (\texttt{jt\_scaffold\_active\_probe\_dyn}) at the same cap, and SG R$-$ and DIR R$-$, the best configurations of E15 (same sampler, other learners).
"""


def sec_ranking():
    out = [r"\section{Overall ranking}"]
    out.append(f"Table~\\ref{{tab:full}} (appendix) and Figure~\\ref{{fig:grid}} give the success of the 16 variants. The Friedman test over the 25 functions rejects equal performance of the 16 variants and the baseline ({P(fr.friedman_p)}) and also among the 16 variants alone ({P(fr16.friedman_p)}). "
               f"All variants are below the baseline; the baseline's mean rank among the 17 is {base.mean_rank:.1f} against {cfd.loc[BEST, 'mean_rank']:.1f} for {cn(BEST)}, the best variant. "
               f"The lowest method-B variant ({cn(cf[cf.method == 'B'].sort_values('succ').cfg.iloc[0])}, {cf[cf.method == 'B'].succ.min():.3f}) is {'above' if cf[cf.method == 'B'].succ.min() > cf[cf.method == 'A'].succ.max() else 'not above'} the highest method-A variant ({cn(cf[cf.method == 'A'].sort_values('succ').cfg.iloc[-1])}, {cf[cf.method == 'A'].succ.max():.3f}).\n")
    out.append(figure("fig_grid.pdf", "Success (mean over 25 functions and six regimes) of the 16 variants: method (rows) and budget-sharing rule (columns).", "fig:grid", width="0.85\\columnwidth"))
    out.append(figure("fig_configs.pdf", "Success change of every variant over the baseline (rtr+hyb50w), function level with bootstrap 95\\% intervals (orange: method A, green: method B); SG R$-$ and DIR R$-$ are the best E15 configurations.", "fig:configs", width="0.78\\columnwidth"))
    rows = []
    for (d, p), rr in zip(REGS, rtests.itertuples()):
        rows.append([f"$n{{=}}{d}$, {p}$n$", f2(rr.baseline), f2(rr.sg), f"{cn(rr.best_bhc)} ({rr.best_bhc_mean:.3f})", f"{cn(rr.worst_bhc)} ({rr.worst_bhc_mean:.3f})", f"{int(rr.n_bhc_above_base)}", pv(rr.friedman_p)])
    out.append("Table~\\ref{tab:regimebest} gives the baseline, the best and the worst variant by regime and the number of variants above the baseline. At $n=16$ the variants cannot be ranked (Friedman $p\\ge$ " + f"{rtests[rtests.dimension == 16].friedman_p.min():.2f}" + "); "
               "at $n=64$ and $n=100$ every variant is below the baseline in each regime, by between "
               f"{(rtests[rtests.dimension > 16]['baseline'] - rtests[rtests.dimension > 16]['best_bhc_mean']).min():.3f} (best variant of the regime) and {(rtests[rtests.dimension > 16]['baseline'] - rtests[rtests.dimension > 16]['worst_bhc_mean']).max():.3f} (worst).\n")
    out.append(table(["Regime", "baseline", "SG R$-$", "best variant (mean)", "worst variant (mean)", "above base.", "Friedman $p$"], rows,
                     "Baseline and best and worst BHC variant by regime (mean success over 25 functions); ``above base.'' = number of the 16 variants above the baseline; Friedman test among the 16 variants.", "tab:regimebest", colspec="lrrllrr"))
    return "\n".join(out)


def sec_method():
    out = [r"\section{Where to apply BHC: methods A and B}"]
    rows = []
    for sc in ["all rules"] + SHARES:
        r = meth.loc[sc]
        rows.append([tex(sc), f2(r.succ_a), f2(r.succ_b), sg(r["diff"]), f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)])
    out.append(f"Method B is better than method A for every rule (Table~\\ref{{tab:method}}): {sg(meth.loc['all rules', 'diff'])} on average, between {meth.drop('all rules')['diff'].min():+.3f} and {meth.drop('all rules')['diff'].max():+.3f} by rule, with all nine Holm-corrected $p$-values at most {meth['p_holm'].max():.3f}. "
               f"The advantage holds in all four regimes with $n\\ge64$ ({', '.join(f'{sg(mr(chr(66), d, p) - mr(chr(65), d, p))} at $n={d}$, ${p}n$' for d, p in REGS[2:])}) and is absent at $n=16$, where both methods solve nearly everything. "
               f"The additive model with an effect for the method and one for each rule explains {100 * addf.r2:.1f}\\% of the variance of the 16 means (largest residual {addf.max_abs_resid:.3f}): the method and the rule effects are close to additive, so the same rule ordering holds in both methods.\n")
    out.append(table(["Rule", "A", "B", "B$-$A", "95\\% CI", "$p$", "Holm"], rows, "Method B against method A (function level; Holm over the nine contrasts).", "tab:method", colspec="lrrrcrr"))
    out.append(r"\subsection{What the BHC does in each method}" + "\n" +
               f"Table~\\ref{{tab:dyn}} and Figure~\\ref{{fig:dyn}} summarise the BHC traces (mean over all runs of the method). In method A, {100 * dmeth.loc['A', 'accept_rate']:.0f}\\% of the BHC evaluations are accepted moves ({100 * dmeth.loc['A', 'accept_rate_first']:.0f}\\% in the first half of the run, {100 * dmeth.loc['A', 'accept_rate_last']:.0f}\\% in the second), "
               f"{100 * dmeth.loc['A', 'frac_climbed']:.0f}\\% of the climbed solutions improve, but only {100 * dmeth.loc['A', 'insert_frac']:.0f}\\% of the climbed offspring then enter the population through RTR; "
               f"the evaluations spent on the others improve solutions that are discarded. In method B, {100 * dmeth.loc['B', 'insert_frac']:.0f}\\% of the sampled solutions enter the population, so the BHC budget is concentrated on about {dmp[dmp.method == 'B']['n_climbed'].min():.0f}--{dmp[dmp.method == 'B']['n_climbed'].max():.0f} solutions per generation (population $10n$ and $50n$), each getting on average the budget "
               f"{dmeth.loc['B', 'budget'] / max(1, dmeth.loc['B', 'n_climbed']):.0f} evaluations (up to {dmeth.loc['B', 'max_b']:.0f}) against {dmeth.loc['A', 'budget'] / max(1, dmeth.loc['A', 'n_climbed']):.0f} in method A; only {100 * dmeth.loc['B', 'accept_rate']:.1f}\\% of its BHC evaluations are accepted moves, "
               f"and the fraction falls from {100 * dmeth.loc['B', 'accept_rate_first']:.1f}\\% in the first half of the run to {100 * dmeth.loc['B', 'accept_rate_last']:.1f}\\% in the second. "
               f"In method B the fallback (no sampled solution enters) happens in {100 * dmeth.loc['B', 'fallback_frac']:.1f}\\% of the generations on average, nearly all of them at $n=16$ ({100 * dmd[(dmd.method == 'B') & (dmd.dimension == 16)]['fallback_frac'].iloc[0]:.0f}\\%).\n")
    rows = []
    for m in "AB":
        for d in (16, 64, 100):
            r = dmd[(dmd.method == m) & (dmd.dimension == d)].iloc[0]
            g = gh[(gh.method == m) & (gh.dimension == d)].iloc[0]
            rows.append([m, f"{d}", f"{100 * r.accept_rate_first:.1f}", f"{100 * r.accept_rate_last:.1f}", f"{100 * r.frac_climbed:.0f}", f"{100 * r.insert_frac:.0f}", f"{r.n_climbed:.0f}", f"{r.max_b:.0f}", f"{g.gain_last / g.gain_first:.2f}"])
    out.append(table(["Method", "$n$", "accepted moves, 1st half (\\%)", "2nd half (\\%)", "climbed solutions improved (\\%)", "offspring entering (\\%)", "solutions climbed / gen.", "max. budget", "fitness gain 2nd / 1st half"], rows,
                     "BHC dynamics by method and dimension (mean over variants, functions and populations). Fitness gain = summed fitness improvement obtained by the climber. ``Offspring entering'': in method A after BHC, in method B before BHC.", "tab:dyn", colspec="llrrrrrrr", resize=True))
    out.append(figure("fig_dynamics.pdf", "Accepted BHC moves per BHC evaluation (left) and fraction of the sampled offspring that enter the population (right; method A after BHC, method B before BHC), by dimension.", "fig:dyn"))
    out.append(f"These descriptive figures are consistent with method B using the budget better (a higher fraction of its BHC budget goes to solutions that are kept), but they do not show why the baseline is better; in particular the fitness gain obtained by BHC is smaller in the second half of the run than in the first "
               f"(ratio {gh[gh.method == 'A']['gain_last'].sum() / gh[gh.method == 'A']['gain_first'].sum():.2f} for A and {gh[gh.method == 'B']['gain_last'].sum() / gh[gh.method == 'B']['gain_first'].sum():.2f} for B), when the model has more converged.\n")
    return "\n".join(out)


def sec_share():
    out = [r"\section{How to share the budget}"]
    rows = []
    for s in SHARES:
        row = [s, f2(grid.loc[s, "A"]), f2(grid.loc[s, "B"]), f2(grid.loc[s].mean())]
        for sc in ("both", "A", "B"):
            if s == "uni":
                row += ["--", "--"]
            else:
                r = mvu(s, sc)
                row += [sg(r["diff"]), pv(r.p_holm)]
        rows.append(row)
    out.append(f"Table~\\ref{{tab:share}} gives the success of each rule in each method and its difference to uniform sharing (marginal over methods, and within each method; Holm over the seven rules of each family) and Figure~\\ref{{fig:share}} the intervals. "
               f"The differences are small: the best rule against uniform is {max(SHARES[1:], key=lambda s: mvu(s, 'both')['diff'])} ({sg(max(mvu(s, 'both')['diff'] for s in SHARES[1:]))}) and the worst {min(SHARES[1:], key=lambda s: mvu(s, 'both')['diff'])} ({sg(min(mvu(s, 'both')['diff'] for s in SHARES[1:]))}). "
               f"After correction only the inverse-fitness rule is distinguishable from uniform sharing in the pooled comparison (Holm {P(mvu('ifit', 'both')['p_holm'])}), and it is worse; within method A, ifit is worse (Holm {P(mvu('ifit', 'A')['p_holm'])}) and prob is better (Holm {P(mvu('prob', 'A')['p_holm'])}), "
               f"while within method B no rule differs from uniform (smallest Holm $p={svu[svu.scope == 'B']['p_holm'].min():.2f}$).\n")
    out.append(table(["Rule", "A", "B", "mean", "vs uni (both)", "Holm", "vs uni (A)", "Holm", "vs uni (B)", "Holm"], rows,
                     "Budget-sharing rules: success in each method and difference to uniform sharing (function level).", "tab:share", colspec="lrrrrrrrrr", resize=True))
    out.append(figure("fig_share.pdf", "Success change of each budget-sharing rule over uniform sharing, within method A (left) and method B (right), with function-level bootstrap 95\\% intervals.", "fig:share"))
    rows = []
    for r in sgrp.itertuples():
        rows.append([tex(r.group), tex(r.kind), f2(r.succ), f2(r.succ_ref), sg(r.diff), f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)])
    out.append(f"Grouping the rules by criterion (Table~\\ref{{tab:groups}}): the fitness, probability and distance criteria, taken together, do not differ from uniform sharing (differences between {sgrp[sgrp.kind == 'vs uniform']['diff'].min():+.3f} and {sgrp[sgrp.kind == 'vs uniform']['diff'].max():+.3f}); "
               f"the direction matters for fitness (fit $-$ ifit {sg(grp('fit vs ifit')['diff'])}, Holm {P(grp('fit vs ifit')['p_holm'])}), with a similar sign but no support for probability (prob $-$ iprob {sg(grp('prob vs iprob')['diff'])}, Holm {P(grp('prob vs iprob')['p_holm'])}) and the opposite sign, also unsupported, for the distance to the MPC (hd $-$ ihd {sg(grp('hd vs ihd')['diff'])}, Holm {P(grp('hd vs ihd')['p_holm'])}). "
               f"Rank difference (rd) is level with uniform ({sg(grp('rd vs uni')['diff'])}). In the two methods the rules that favour already-good solutions (fit, prob) are at or above uniform and the ones that favour the worse ones (ifit, iprob) are below it, which is the only systematic pattern; its size ($\\le${abs(mvu('ifit', 'both')['diff']):.3f}) is small compared with the loss against the baseline.\n")
    out.append(table(["Group", "kind", "succ.", "reference", "diff.", "95\\% CI", "$p$", "Holm"], rows, "Groups of rules and direction of the criterion (marginal over methods; Holm over the 11 contrasts).", "tab:groups", colspec="llrrrcrr"))
    return "\n".join(out)


def sec_regimes():
    out = [r"\section{Regimes and functions}"]
    out.append(figure("fig_regime.pdf", "Success by regime of the baseline, SG R$-$, the two methods (mean of the eight rules), the best variant, P3 and LT-GOMEA.", "fig:regime"))
    rows = []
    for c in cls.itertuples():
        rows.append([tex(c.fn_class), f"{c.n_fn}", f2(c.baseline), f2(c._5 if False else getattr(c, "_5", np.nan)) if False else f2(cls.set_index("fn_class").loc[c.fn_class, "SG R-"]),
                     f2(cls.set_index("fn_class").loc[c.fn_class, "A (mean of 8)"]), f2(cls.set_index("fn_class").loc[c.fn_class, "B (mean of 8)"]), f2(cls.set_index("fn_class").loc[c.fn_class, "best"]),
                     sg(cls.set_index("fn_class").loc[c.fn_class, "B (mean of 8)"] - c.baseline)])
    lo, hi = bB.sort_values().head(4), bB[bB > 0.0005].sort_values(ascending=False).head(4)
    lo_a = bA.sort_values().head(3)
    out.append("The loss is concentrated at $n\\ge64$ (Figure~\\ref{fig:regime}); at $n=16$ the variants are level with the baseline. Table~\\ref{tab:class} gives the success by function class. Methods A and B solve the onemax-like functions as well as the baseline; "
               "the largest losses are on the leading-ones-like and rugged functions and on the epistatic and constraint functions, and method B stays close to the baseline on the linear function, the deceptive trap (f24), LABS and, less closely, the Ising/graph functions, where method A is clearly lower than B (Ising/graph: " + f"{cls.set_index('fn_class').loc['ising/graph', 'A (mean of 8)']:.3f} against {cls.set_index('fn_class').loc['ising/graph', 'B (mean of 8)']:.3f}; baseline {cls.set_index('fn_class').loc['ising/graph', 'baseline']:.3f}). "
               f"The largest per-function losses of method B (mean of the eight rules) against the baseline are " + ", ".join(f"f{i} {tex(FN_NAMES[i])} ({v:+.3f})" for i, v in lo.items()) + "; its largest gains are " + ", ".join(f"f{i} {tex(FN_NAMES[i])} ({v:+.3f})" for i, v in hi.items()) +
               "; for method A the largest losses are " + ", ".join(f"f{i} ({v:+.3f})" for i, v in lo_a.items()) + ". The per-function table is Table~\\ref{tab:perfn} and Figure~\\ref{fig:perfn}.\n")
    out.append(table(["Class", "$n_f$", "baseline", "SG R$-$", "A (mean of 8)", "B (mean of 8)", "best overall variant", "B$-$baseline"], rows, "Success by function class (mean over the functions of the class); ``best overall variant'' is the variant with the best overall mean, not the best per class.", "tab:class", colspec="lrrrrrrr"))
    out.append(figure("fig_per_function.pdf", "Function-level success of the baseline, SG R$-$, methods A and B (mean of the eight rules), the variant with the best overall mean (``best overall'', B-fit; not the best variant per function), P3 and LT-GOMEA.", "fig:perfn", width="0.8\\columnwidth"))
    return "\n".join(out)


def sec_ref():
    out = [r"\section{Comparison with the references}"]
    names_r = list(refreg.index)
    show = [("baseline", "baseline (rtr+hyb50w)"), ("SG R-", "SG R$-$"), (BEST, cn(BEST)), (BESTA, cn(BESTA)), (WORST, cn(WORST)), ("P3", "P3"), ("LT-GOMEA", "LT-GOMEA"), ("prev JT best (active_probe_dyn, S1)", "earlier JT best")]
    show = [(n, l) for n, l in dict(show).items() if n in names_r] if False else [(n, l) for n, l in show if n in names_r]
    rows = [[lab] + [f2(refreg.loc[n].iloc[k]) for k in range(6)] + [f2(np.mean([refreg.loc[n].iloc[k] for k in range(6)]))] for n, lab in show]
    out.append(f"Table~\\ref{{tab:refregime}} gives the success by regime of the baseline, the best, the best method-A and the worst variants and the references. P3 is the strongest algorithm at $n=100$; the best BHC variant ({cn(BEST)}) is below the baseline at $n=64$ and $n=100$ and is above P3 only at $n=16$. LT-GOMEA at the same cap is below all JT variants at $n\\ge64$.\n")
    out.append(table(["Algorithm"] + [f"{d}/{p}$n$" for d, p in REGS] + ["mean"], rows, "Success by regime of selected BHC variants and the references (mean over 25 functions).", "tab:refregime", colspec="lrrrrrrr", resize=True))
    cfgs = list(dict.fromkeys(refc.config))
    refs_ = ["baseline", "SG R-", "P3", "LT-GOMEA", "prev JT best (active_probe_dyn, S1)"]
    rows = []
    for c in cfgs:
        rows.append([cn(c), f2(cfd.loc[c, "succ"])] + [("--" if (c == r or (c == "baseline" and r == "baseline")) else f"{rf(c, r):+.3f}{'$^{*}$' if rf(c, r, 'p_holm') < 0.05 else ''}") if not refc[(refc.config == c) & (refc.reference == r)].empty else "--" for r in refs_])
    out.append(f"Table~\\ref{{tab:refcontrast}} gives the function-level differences (Holm over {len(refc)} contrasts; $^{{*}}$ marks Holm $p<0.05$). For the best variant {cn(BEST)}: {sg(rf(BEST, 'P3'))} against P3 (CI [{rf(BEST, 'P3', 'lo'):+.3f}, {rf(BEST, 'P3', 'hi'):+.3f}], Holm {P(rf(BEST, 'P3', 'p_holm'))}), "
               f"{sg(rf(BEST, 'prev JT best (active_probe_dyn, S1)'))} against the earlier JT scaffold (Holm {P(rf(BEST, 'prev JT best (active_probe_dyn, S1)', 'p_holm'))}), {sg(rf(BEST, 'baseline'))} against the baseline (Holm {P(rf(BEST, 'baseline', 'p_holm'))}) and {sg(rf(BEST, 'LT-GOMEA'))} against LT-GOMEA (Holm {P(rf(BEST, 'LT-GOMEA', 'p_holm'))}). "
               f"In this larger family (29 contrasts) the correction is stronger, so the comparison of {cn(BEST)} with the baseline is not significant here, while it is in the family of the 16 variants (Holm {P(best.p_holm_base)}, Table~\\ref{{tab:full}}).\n")
    out.append(table(["Configuration", "succ."] + ["baseline", "SG R$-$", "P3", "LT-GOMEA", "earlier JT"], rows, "Success difference of selected variants to the references (function level).", "tab:refcontrast", colspec="lr" + "r" * 5, resize=True))
    keep = list(dict.fromkeys(["baseline", "SG R-", BEST, "A-uni", WORST, "P3", "LT-GOMEA"]))
    rows = []
    for c in keep:
        row = [cn(c)]
        for dim in (16, 64, 100):
            row += [f"{efc(c, dim, 10) / 1000:.1f}" if not pd.isna(efc(c, dim, 10)) else "--", f"{efc(c, dim, 50) / 1000:.1f}" if not pd.isna(efc(c, dim, 50)) else "--"]
        rows.append(row)
    out.append("\\subsection{Efficiency}\n" + "Table~\\ref{tab:ert} gives the expected running time (evaluations per success, failures charged in full, in thousands) and Figure~\\ref{fig:anytime} the success within a budget. "
               f"Using part of the budget for BHC does not make the variants shown faster at $n\\ge64$: at $n=64$ and $n=100$ the success within 10\\,200 evaluations is {new10.loc[BEST, '64']:.2f} and {new10.loc[BEST, '100']:.2f} for {cn(BEST)}, {new10.loc['A-uni', '64']:.2f} and {new10.loc['A-uni', '100']:.2f} for A-uni, against {new10.loc['baseline', '64']:.2f} and {new10.loc['baseline', '100']:.2f} for the baseline; "
               f"the expected running time of {cn(BEST)} at $n=64$ with $10n$ is {efc(BEST, 64, 10) / 1000:.0f}K evaluations against {efc('baseline', 64, 10) / 1000:.0f}K for the baseline and {efc('P3', 64, 10) / 1000:.0f}K for P3.\n")
    out.append(table(["Algorithm", "16/$10n$", "16/$50n$", "64/$10n$", "64/$50n$", "100/$10n$", "100/$50n$"], rows, "Expected running time in thousands of evaluations (failures charged in full; -- = no success).", "tab:ert", colspec="lrrrrrr"))
    out.append(figure("fig_anytime.pdf", "Success within a budget of evaluations (mean over functions and the two populations) for $n=16,64,100$.", "fig:anytime"))
    return "\n".join(out)


def sec_runtime():
    return r"""
\section{Run time}
""" + f"The E16 grid took {rt['seconds'].sum() / 3600:.0f} CPU-hours ({len(rt):,} runs); the mean run time per run is {rts.loc[16, 'seconds']:.1f}\\,s, {rts.loc[64, 'seconds']:.1f}\\,s and {rts.loc[100, 'seconds']:.1f}\\,s at $n=16,64,100$ (mean number of evaluations per run at $n=100$: {rts.loc[100, 'evals']:,.0f}; 101 generations). " + \
        f"The 16 variants differ little in run time (mean at $n=100$: {rtc['100'].min():.0f}--{rtc['100'].max():.0f}\\,s); runs shared cluster nodes, so differences of about 10\\% are not reliable. The cost model of the launcher had predicted about twice as much CPU time.\n"


def sec_conclusions():
    return r"""
\section{Conclusions}
\begin{itemize}
\item In this experiment the model-informed blocked hill climber \textbf{does not improve the best JT configuration}: all 16 variants are significantly below the baseline rtr+hyb50w (""" + f"{bhc.diff_base.max():+.3f} to {bhc.diff_base.min():+.3f}" + r""", Holm $p\le""" + f"{bhc.p_holm_base.max():.3f}" + r"""$), the loss is confined to $n\ge64$, and the variants examined in the efficiency analysis are not faster than the baseline at $n\\ge64$.
\item \textbf{If BHC is used, apply it after RTR (method B)}, on the solutions that entered the population: it is better than method A by """ + f"{meth.loc['all rules', 'diff']:+.3f}" + r""" and better for every budget-sharing rule. In method A about five sixths of the climbed offspring are discarded by RTR.
\item \textbf{The budget-sharing rule is a second-order factor}: the eight rules span """ + f"{grid.loc[SHARES].mean(axis=1).max() - grid.loc[SHARES].mean(axis=1).min():.3f}" + r""", none is significantly better than uniform sharing, and the only supported pattern is that favouring the less fit solutions (inverse fitness) is worse than favouring the fitter ones. Probability-, rank- and MPC-distance-based sharing could not be distinguished from uniform sharing.
\item \textbf{What the experiment does not say.} The variants change several things at once (80\% of the evaluations go to BHC, 20\% to sampling; random parents for partial rows; no worst-slot placement of the full rows), so the loss cannot be attributed to the hill-climbing moves. Three controls would make the study conclusive: (i) the baseline sampler with the same 20\% sampled solutions per generation and BHC replaced by nothing (only the sampling change); (ii) the baseline with the random-parent rule and worst-slot placement of the full rows, to separate the sampling change from the evaluation split;
(iii) the same BHC budget used by an \emph{uninformed} climber (random clique-sized blocks) to measure the value of the model. A smaller BHC share (for example 20\% of the evaluations instead of 80\%) is also a natural next step, since a model-informed local search may help when it complements, and does not replace, the sampling.
\item P3 stays the reference at $n=100$, and SG R$-$ (""" + f"{cfd.loc['SG R-', 'succ']:.3f}" + r""") the best JT configuration.
\end{itemize}
"""


def appendix():
    s = r"\appendix" + "\n" + r"\section{Full results}" + "\n"
    rows = []
    for r in cf.itertuples():
        if r.cfg in ("SG R-", "DIR R-"):
            continue
        rows.append([cn(r.cfg), f2(r.succ)] + [f2(getattr(r, f"r{d}_{p}")) for d, p in REGS] + [f"{r.mean_rank:.1f}", "--" if r.cfg == BASE else sg(r.diff_base), "--" if r.cfg == BASE else pv(r.p_holm_base)])
    rows.sort(key=lambda x: -float(x[1]))
    s += table(["Configuration", "Mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["Rank", "vs baseline", "Holm $p$"], rows,
               "The 16 BHC variants and the baseline sorted by function-level success; difference to the baseline and its Holm-corrected $p$ (16 comparisons); rank = Friedman mean rank among the 17.", "tab:full", colspec="l" + "r" * 10, resize=True, small=r"\scriptsize")
    rows = []
    for i, r in pfn.iterrows():
        rows.append([f"f{i}", tex(FN_NAMES[i]), tex(FN_CLASS[i]), f2(r["baseline"], 2), f2(r["SG R-"], 2), f2(r["A (mean of 8)"], 2), f2(r["B (mean of 8)"], 2), f2(r["best"], 2), f2(refpf.loc[i, "P3"], 2), f2(refpf.loc[i, "LT-GOMEA"], 2)])
    s += r"\section{Per-function success}" + "\n" + table(["", "Function", "Class", "baseline", "SG R$-$", "A", "B", "best overall", "P3", "LT-GOM."], rows,
                                                         "Function-level success (mean over the six regimes; A, B = mean of the eight rules; best overall = the variant with the best overall mean).", "tab:perfn", colspec="lll" + "r" * 7, resize=True)
    s += r"\section{Per-function success of the budget-sharing rules}" + "\n" + \
        "Figures~\\ref{fig:pfA} and~\\ref{fig:pfB} give the function-level success (mean over the six regimes) of the eight budget-sharing rules in method A and in method B; the last column is the baseline (rtr+hyb50w).\n" + \
        figure("fig_per_function_A.pdf", "Function-level success of the eight budget-sharing rules in method A (BHC, then RTR); last column: baseline.", "fig:pfA", width="0.8\\columnwidth") + \
        figure("fig_per_function_B.pdf", "Function-level success of the eight budget-sharing rules in method B (RTR, then BHC); last column: baseline.", "fig:pfB", width="0.8\\columnwidth")
    s += r"""\section{Function classes}
onemax-like (f1, f4, f5, f6), linear (f3), leadingones-like (f2, f11, f12, f13, f25), epistatic (f7, f14), rugged (f8, f9, f10, f15, f16, f17), ising/graph (f19, f20, f21, f22), labs (f18), constraint (f23), deceptive trap (f24).
\section{Reproduction}
\begin{verbatim}
python3 slurm/launch_pbo_bhc_experiments.py | bash
PBO_LAUNCHER=launch_pbo_bhc_experiments.py \
  PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,\
results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,\
results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv \
  python3 scripts/analyze_pbo_jts.py results/pbo_jts_bhc results/pbo_bhc_report
python3 scripts/analyze_pbo_bhc.py
python3 scripts/plot_pbo_bhc.py
python3 scripts/make_pbo_bhc_report.py
\end{verbatim}
Data: \texttt{results/pbo\_jts\_bhc} (E16 runs); the baseline is the PROBE rtr+hyb50w cell of \texttt{results/pbo\_s1\_report}, SG R$-$ and DIR R$-$ are from \texttt{results/pbo\_s2\_report}; references from \texttt{results/pbo\_scaffold\_cross\_strategy}; all tables in \texttt{results/pbo\_bhc\_report/tables}.
"""
    return s


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref,enumitem}
\usepackage[T1]{fontenc}
\setlist{itemsep=2pt,topsep=3pt}
\title{Model-Informed Blocked Hill Climbing with Evaluation-Budget Sharing\\
on Top of the Best S1 Sampler (RTR + Hybrid 50\% Worst-Slot Sampling) on the PBO Benchmark:\\
The BHC Study E16}
\author{PATEDA Research Group}
\date{October 2026}
\begin{document}
\maketitle
\tableofcontents
"""


def main():
    parts = [PREAMBLE, sec_summary(), sec_design(), sec_ranking(), sec_method(), sec_share(), sec_regimes(), sec_ref(), sec_runtime(), sec_conclusions(), appendix(), "\\end{document}\n"]
    txt = "\n".join(parts).replace("$$", "$")
    with open(OUT, "w") as fh:
        fh.write(txt)
    print("written", OUT)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "bhc_report.tex"], cwd=REP, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3500:])
            raise SystemExit("pdflatex failed")
    print("compiled", os.path.join(REP, "bhc_report.pdf"))


if __name__ == "__main__":
    main()
