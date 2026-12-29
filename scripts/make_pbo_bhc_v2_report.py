"""
make_pbo_bhc_v2_report.py -- LaTeX report of the second round of E16: model-informed blocked hill climbing (BHC) with eight evaluation-budget sharing rules,
two application methods (A: BHC on the new solutions then RTR; B: RTR then BHC) and two tie-handling modes (strict improvement / plateau moves) on top of the
best S1 sampler (rtr + hyb50w), run with the current code; with P3, LT-GOMEA and the best JT scaffolds as references and a comparison with the first round.

Prerequisites (in this order):
    PBO_LAUNCHER=launch_pbo_bhc_v2_experiments.py \\
      PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv,results/pbo_s2_v2_report/all_runs.csv \\
      python3 scripts/analyze_pbo_jts.py results/pbo_jts_bhc_v2 results/pbo_bhc_v2_report
    python3 scripts/analyze_pbo_bhc_v2.py
    python3 scripts/plot_pbo_bhc_v2.py
Usage:  python3 scripts/make_pbo_bhc_v2_report.py     # writes results/pbo_bhc_v2_report/bhc_v2_report.tex and compiles it
All numbers in the text are read from results/pbo_bhc_v2_report/tables/*.csv.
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
REP = os.path.join(_ROOT, "results", "pbo_bhc_v2_report")
TAB = os.path.join(REP, "tables")
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
OUT = os.path.join(REP, "bhc_v2_report.tex")
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
SHARES = ["uni", "fit", "ifit", "prob", "iprob", "rd", "hd", "ihd"]
METHODS, TIES = ["A", "B"], ["S", "P"]
BHC = [f"{m}-{s}-{t}" for t in TIES for m in METHODS for s in SHARES]
BASE = "baseline"
TL = {"S": "strict", "P": "plateau"}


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
cf = T("bhc_configs")
cfd = cf.set_index("cfg")
fr = T("bhc_friedman").iloc[0]
fr32 = T("bhc_friedman32").iloc[0]
rtests = T("bhc_regime_tests")
tie_eff = T("bhc_tie_effect").set_index("scope")
meth = T("bhc_method_effect")
mxt = T("bhc_method_x_tie").iloc[0]
svu = T("bhc_share_vs_uni")
sgrp = T("bhc_share_groups")
grid = T("bhc_grid", index_col=0)
addf = T("bhc_additive_fit").iloc[0]
mreg = T("bhc_method_regime")
refreg = T("ref_regime", index_col=0)
refc = T("ref_contrasts")
eff = T("bhc_efficiency")
cls = T("bhc_class")
dmt = T("dynamics_by_method_tie").set_index(["method", "tie"])
dmtd = T("dynamics_by_method_tie_dim")
dmtp = T("dynamics_by_method_tie_pop")
gh = T("gain_halves")
rt = T("runtimes_runs")
rtc = T("runtime_by_cfg", index_col=0)
rts = T("runtime_summary", index_col=0)
new10 = T("new_at_10k", index_col=0)
pfn = T("bhc_per_function", index_col=0)
refpf = T("ref_per_function", index_col=0)
names = T("ref_names").iloc[0]
v_cfg = T("v1_vs_v2_configs")
v_grp = T("v1_vs_v2_groups").set_index("scope")
v_reg = T("v1_vs_v2_regime")
same = T("baseline_vs_e15v2").iloc[0]
BEST, WORST = names["best"], names["worst"]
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


def mr(m, t, d, p):
    r = mreg[(mreg.method == m) & (mreg.tie == t) & (mreg.dimension == d) & (mreg.pop_mult == p)]
    return r["succ"].iloc[0]


def gm(m=None, t=None):
    """mean success of the configurations of a method / tie (None = all)."""
    c = [x for x in BHC if (m is None or x.split("-")[0] == m) and (t is None or x.split("-")[2] == t)]
    return cfd.loc[c, "succ"].mean()


def meff(tie, scope="all rules"):
    r = meth[(meth.tie == tie) & (meth.scope == scope)]
    return r.iloc[0]


def sv(scope, share):
    r = svu[(svu.scope == scope) & (svu.share == share)]
    return r.iloc[0]


def grp(scope, group):
    r = sgrp[(sgrp.scope == scope) & (sgrp.group == group)]
    return r.iloc[0]


def regime_label(d, p):
    return f"$n{{=}}{d}$, {p}$n$"


def n_below(col="p_base", holm=False):
    c = bhc["p_holm_base"] if holm else bhc[col]
    return int(((c < 0.05) & (bhc.diff_base < 0)).sum())


# ------------------------------------------------------------------------------------------------ sections
def sec_summary():
    n_b_above = int(((bhc.method == "B") & (bhc.diff_base > 0)).sum())
    sgp = rf(BEST, "SG R+")
    b_raw = int(((bhc.method == "B") & (bhc.p_base < 0.05)).sum())
    a_raw = int(((bhc.method == "A") & (bhc.p_base < 0.05)).sum())
    return r"""
\section{Summary}
This report is the second round of experiment E16, run with the current code. Starting from the best configuration of the S1 study (restricted tournament replacement plus a hybrid sampler with 50\% full-model rows in the worst slots, \emph{rtr+hyb50w}, PROBE scaffold, random initialisation, current probabilities; the \emph{baseline}),
it asks whether spending part of the evaluation budget on a \emph{model-informed blocked hill climber} (BHC) helps. In every variant a generation of population $N$ evaluates $0.2N$ sampled solutions (the MPC, half full rows, half partial rows, parents drawn at random) and gives the other $0.8N$ evaluations to BHC.
Variants differ in \emph{where} BHC is applied (method A: to the new solutions, then RTR; method B: RTR first, then BHC on the solutions that entered the population), in \emph{how the BHC budget is shared} among those solutions (eight rules: uniform; proportional or inversely proportional to fitness, to the model probability and to the Hamming distance to the MPC; rank difference between fitness and probability)
and, new in this round, in the \emph{tie handling} of the climber (strict improvement, S, or plateau moves accepted, P). This gives $2\times8\times2=32$ variants on 25 functions, $n\in\{16,64,100\}$, populations $10n,50n$, 5 runs per cell (""" + f"{len(rt):,}" + r""" runs, """ + f"{rt['seconds'].sum() / 3600:.0f}" + r""" CPU-hours), with the baseline (""" + f"{base.succ:.3f}" + r""") in the same folder.
The main findings are:
\begin{enumerate}
\item \textbf{BHC does not improve on the baseline, but with method B the loss is no longer established.} The 32 variants range from """ + f"{bhc.succ.min():.3f}" + r""" (""" + cn(WORST) + r""") to """ + f"{bhc.succ.max():.3f}" + r""" (""" + cn(BEST) + r"""), i.e. between """ + sg(bhc.diff_base.max()) + r""" and """ + sg(bhc.diff_base.min()) + r""" against the baseline.
All 16 method-B variants are below it by """ + f"{abs(bhc[bhc.method == 'B'].diff_base.max()):.3f}" + r"""--""" + f"{abs(bhc[bhc.method == 'B'].diff_base.min()):.3f}" + r""" and none differs significantly (""" + f"{b_raw}" + r""" nominal, smallest Holm $p=""" + f"{bhc[bhc.method == 'B'].p_holm_base.min():.2f}" + r"""$); the 16 method-A variants are lower still ("""  + f"{abs(bhc[bhc.method == 'A'].diff_base.max()):.3f}" + r"""--""" + f"{abs(bhc[bhc.method == 'A'].diff_base.min()):.3f}" + r""" below, """ + f"{a_raw}" + r""" of them nominally significant, """ + f"{n_below(holm=True)}" + r""" after Holm correction).
\item \textbf{Method B is better than method A.} B$-$A is """ + sg(meff('S')['diff']) + r""" with strict improvement and """ + sg(meff('P')['diff']) + r""" with plateau moves (Holm """ + P(meff('S')['p_holm']) + r""" and """ + P(meff('P')['p_holm']) + r"""); B is above A for every rule in both modes (all Holm $p\le""" + f"{meth.p_holm.max():.3f}" + r"""$).
\item \textbf{Plateau moves help a little.} Averaged over the 16 variant pairs success increases by """ + sg(tie_eff.loc['all', 'diff']) + r""" (CI [""" + f"{tie_eff.loc['all', 'lo']:+.3f}, {tie_eff.loc['all', 'hi']:+.3f}" + r"""], raw """ + P(tie_eff.loc['all', 'p']) + r""", Holm """ + P(tie_eff.loc['all', 'p_holm']) + r"""): """ + sg(tie_eff.loc['method B', 'diff']) + r""" for method B (raw """ + P(tie_eff.loc['method B', 'p']) + r""") and """ + sg(tie_eff.loc['method A', 'diff']) + r""" for method A. The best variant is """ + cn(BEST) + r""" (""" + f"{best.succ:.3f}" + r"""), a method-B variant with plateau moves.
\item \textbf{The budget-sharing rule is a second-order factor.} The eight rules span """ + f"{grid.mean().max() - grid.mean().min():.3f}" + r""" (marginal over methods and tie modes). Only the inverse-fitness rule (more evaluations to the worse solutions) is distinguishable from uniform sharing (""" + sg(sv('ties both, method A+B', 'ifit')['diff']) + r""", Holm """ + P(sv('ties both, method A+B', 'ifit')['p_holm']) + r"""); giving more evaluations to the fitter solutions is better than giving them to the less fit ones (fit $-$ ifit """ + sg(grp('both ties', 'fit vs ifit')['diff']) + r""", Holm """ + P(grp('both ties', 'fit vs ifit')['p_holm']) + r"""). The other rules cannot be distinguished from uniform sharing.
\item \textbf{By regime.} At $n=16$ almost every variant solves almost every function (""" + f"{int(rtests.n_bhc_above_base.iloc[0])}" + r""" of the 32 variants are above the baseline with population $10n$). At $n=64$ and $n=100$ no variant is above the baseline in any regime; the best variants are level with it only at $n=64$ with $10n$ (""" + f"{rtests.best_bhc_mean.iloc[2]:.3f}" + r""" against """ + f"{rtests.baseline.iloc[2]:.3f}" + r""") and $n=100$ with $10n$ (""" + f"{rtests.best_bhc_mean.iloc[4]:.3f}" + r""" against """ + f"{rtests.baseline.iloc[4]:.3f}" + r""").
\item \textbf{The reference algorithms.} The best variant is """ + sg(rf(BEST, 'P3')) + r""" against P3 (CI [""" + f"{rf(BEST, 'P3', 'lo'):+.3f}, {rf(BEST, 'P3', 'hi'):+.3f}" + r"""]), """ + sg(rf(BEST, 'prev JT best (active_probe_dyn, S1)')) + r""" against the earlier JT scaffold, """ + sg(sgp) + r""" against SG R$+$ (the best JT configuration of E15) and """ + sg(rf(BEST, 'LT-GOMEA')) + r""" against LT-GOMEA (Holm """ + P(rf(BEST, 'LT-GOMEA', 'p_holm')) + r""").
\item \textbf{Second round against first round.} The strict variants of this round improve on the first round by """ + sg(v_grp.loc['all strict variants', 'diff']) + r""" on average (method A """ + sg(v_grp.loc['method A', 'diff']) + r""", method B """ + sg(v_grp.loc['method B', 'diff']) + r"""); all 16 differences are significant after Holm correction (largest Holm $p=""" + f"{v_cfg[v_cfg.cfg != BASE].p_holm.max():.3f}" + r"""$), while the baseline did not change (""" + f"{v_cfg.set_index('cfg').loc[BASE, 'succ_v1']:.3f} to {v_cfg.set_index('cfg').loc[BASE, 'succ_v2']:.3f}" + r"""). The code differs in several respects (full rows in the worst slots, scaled prior of the parent marginals, clique tables estimated from the selected population, ...), so the gain cannot be attributed to a single change.
\end{enumerate}
"""


def sec_design():
    return r"""
\section{Experimental design}\label{sec:design}
\subsection{BHC and the generation}
\textbf{Climber.} A BHC call receives a solution and an evaluation budget. A move chooses uniformly one of the maximal families $\{Pa(v),v\}$ of the Bayesian-network model, draws a configuration of that family from its joint table (with the parent marginal estimated from the population that trained the model, with a Dirichlet prior of one pseudo-count in total)
\emph{different from the configuration the solution currently has}, writes it into a copy of the solution and evaluates it (one evaluation). With \textbf{strict} tie handling (S, tag \texttt{TIE.0}) the copy replaces the solution only if its fitness is strictly better; with \textbf{plateau} moves (P, \texttt{TIE.1}) it also replaces it when the fitness is equal, so that the solution can drift along neutral plateaus.
Otherwise the next move starts from the previous state. The climber was tested independently of the experiment (111 unit tests).
\textbf{Generation.} With population $N$ (10$n$ or 50$n$): $0.2N$ solutions are sampled (the MPC, $0.1N$ full-model rows placed in the worst slots, and $0.1N-1$ partial rows whose parents are random distinct members of the population) and the remaining $0.8N$ evaluations are distributed among solutions and used by BHC;
every generation uses exactly $N$ evaluations, so all runs make about 100 generations. \textbf{Method A:} the BHC budget is shared among all sampled solutions, they are climbed, and the climbed solutions are then offered to RTR (window $\max(2,N/20)$). \textbf{Method B:} the sampled solutions are offered to RTR first; the budget is shared among the solutions that entered the population and they are climbed in place (if none entered, the whole budget goes to the best sampled solution).
\subsection{Budget-sharing rules}
Weights are normalised and rounded to integers with largest remainders, so the shares add up exactly to the BHC budget; a degenerate criterion falls back to uniform sharing.
\begin{center}\small
\begin{tabular}{p{1.3cm}p{13cm}}
\toprule
Rule & Weight of a solution \\
\midrule
uni & equal budget (e.g.\ 4 evaluations each in method A) \\
fit / ifit & fitness shifted to be positive; \emph{ifit}: mirrored inside its range, so that worse solutions get more \\
prob / iprob & model log-probability of the solution, shifted; \emph{iprob}: mirrored \\
rd & absolute difference between the rank by fitness and the rank by model probability \\
hd / ihd & Hamming distance to the MPC plus one; \emph{ihd}: mirrored (closer to the MPC, more evaluations) \\
\bottomrule
\end{tabular}
\end{center}
\subsection{Fixed components, baseline and statistics}
All variants use the PROBE scaffold learner (mutual-information $k$-tree, $k=8$, with probing), random initialisation, current-generation probabilities, truncation selection with proportional weights, one MPC per generation, one clique per partial solution, and the cap of $101\times$ population evaluations (seeds 1--5; \texttt{slurm/launch\_pbo\_bhc\_v2\_experiments.py}, 4\,950 jobs). The \textbf{baseline} is the configuration rtr+hyb50w without BHC (the PROBE R$-$ cell of E15 v2: same tag, caps and seeds, run in the same folder);
its """ + f"{same.n_runs:.0f}" + r""" runs coincide with those of E15 v2 in """ + f"{100 * same.identical:.1f}" + r"""\% of the cases (one run differs; the cause was not investigated). Two differences between baseline and variants are not due to BHC itself: the parents of the partial rows are random members of the population (the baseline pairs each partial row with its slot's parent) and only 20\% of the evaluations are spent in sampling.
Statistics are those of the earlier reports: the unit is the function (success averaged over the six regimes $n\in\{16,64,100\}\times\{10n,50n\}$), paired Wilcoxon tests over the 25 functions, bootstrap 95\% intervals over functions, Holm correction within each family of contrasts, Friedman test for rankings. With five runs per cell a function-level difference has a standard error of roughly 0.03--0.05, and the corrections here (32 comparisons with the baseline) are severe.
References: P3, LT-GOMEA and the earlier JT scaffold (\texttt{jt\_scaffold\_active\_probe\_dyn}) at the same cap, and SG R$+$, SG R$-$ and DIR R$-$, configurations of the second round of E15 with the same sampler and other learners (SG R$+$ is the best JT configuration so far).
\subsection{Names}
Variants are named \emph{method}-\emph{rule}-\emph{tie}, e.g.\ \emph{B-ihd-P} = method B, inverse-Hamming-distance sharing, plateau moves.
"""


def sec_ranking():
    out = [r"\section{Overall ranking}"]
    rk = cf[cf.cfg.isin(BHC + [BASE])].sort_values("succ", ascending=False).reset_index(drop=True)
    out.append(f"Table~\\ref{{tab:full}} (appendix) and Figure~\\ref{{fig:grid}} give the success of the 32 variants. The Friedman test over the 25 functions rejects equal performance of the variants and the baseline ({P(fr.friedman_p)}) and among the 32 variants alone ({P(fr32.friedman_p)}). "
               f"The ranking is dominated by the method: the 16 best variants are all method B ({int((rk[rk.cfg != BASE].head(16).method == 'B').sum())} of 16) and the 16 worst all method A ({int((rk[rk.cfg != BASE].tail(16).method == 'A').sum())} of 16). "
               f"The baseline has the highest mean success of the 33 ({base.succ:.3f} against {best.succ:.3f} for {cn(BEST)}), but {int((bhc.mean_rank < base.mean_rank).sum())} variants have a better Friedman mean rank (baseline {base.mean_rank:.1f}, {cn(BEST)} {best.mean_rank:.1f}); mean rank and mean success need not agree, since the rank only orders the 33 methods on each function. "
               f"Among the method-B variants, those with plateau moves are the top eight (mean success {gm('B', 'P'):.3f} against {gm('B', 'S'):.3f}).\n")
    out.append(figure("fig_grid.pdf", "Success (mean over 25 functions and six regimes) of the 32 variants: method and tie mode (rows) and budget-sharing rule (columns).", "fig:grid", width="0.85\\columnwidth"))
    out.append(figure("fig_configs.pdf", "Success change of every variant over the baseline (rtr+hyb50w), function level with bootstrap 95\\% intervals (light orange: A strict, dark orange: A plateau, light green: B strict, dark green: B plateau; purple: SG R$+$, SG R$-$, DIR R$-$, the best configurations of E15 v2).", "fig:configs", width="0.78\\columnwidth"))
    rows = []
    for (d, p), rr in zip(REGS, rtests.itertuples()):
        rows.append([regime_label(d, p), f2(rr.baseline), f2(rr.sg), f"{cn(rr.best_bhc)} ({rr.best_bhc_mean:.3f})", f"{cn(rr.worst_bhc)} ({rr.worst_bhc_mean:.3f})", f"{int(rr.n_bhc_above_base)}", pv(rr.friedman_p)])
    out.append("Table~\\ref{tab:regimebest} gives the baseline, SG R$+$, the best and the worst variant by regime and the number of variants above the baseline. At $n=16$ the variants cannot be ranked; at $n=64$ and $n=100$ the baseline is at least as good as the best variant in each regime "
               f"(differences between the best variant and the baseline: " + ", ".join(f"{sg(rr.best_bhc_mean - rr.baseline)}" for rr in rtests.iloc[2:].itertuples()) + " for the four regimes).\n")
    out.append(table(["Regime", "baseline", "SG R$+$", "best variant (mean)", "worst variant (mean)", "above base.", "Friedman $p$"], rows,
                     "Baseline, SG R$+$ and best and worst BHC variant by regime (mean success over 25 functions); ``above base.'' = number of the 32 variants above the baseline; Friedman test among the 32 variants.", "tab:regimebest", colspec="lrrllrr"))
    return "\n".join(out)


def sec_method_tie():
    out = [r"\section{Where to apply BHC, and tie handling}"]
    rows = []
    for t in TIES:
        for sc in ["all rules"] + SHARES:
            r = meff(t, sc)
            rows.append([TL[t], tex(sc), f2(r.succ_a), f2(r.succ_b), sg(r["diff"]), f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)])
    out.append(f"Method B is better than method A for every rule and in both tie modes (Table~\\ref{{tab:method}}): {sg(meff('S')['diff'])} (strict) and {sg(meff('P')['diff'])} (plateau) on average, by between {meth['diff'].min():+.3f} and {meth['diff'].max():+.3f} by rule, with all Holm-corrected $p$-values at most {meth.p_holm.max():.3f}. "
               f"The advantage holds in all four regimes with $n\\ge64$ (strict: {', '.join(f'{sg(mr(chr(66), chr(83), d, p) - mr(chr(65), chr(83), d, p))} at $n={d}$, ${p}n$' for d, p in REGS[2:])}) and is absent at $n=16$, where every variant solves nearly everything. "
               f"The interaction between method and tie handling is {sg(mxt.interaction)} (CI [{mxt.lo:+.3f}, {mxt.hi:+.3f}], {P(mxt.p)}): the benefit of plateau moves is somewhat larger in method B but this is not established. "
               f"A main-effects model (method, tie mode and rule) explains {100 * addf.r2:.1f}\\% of the variance of the 32 means (largest residual {addf.max_abs_resid:.3f}); adding the method $\\times$ tie term raises it to {100 * addf.r2_with_method_x_tie:.1f}\\%.\n")
    out.append(table(["Tie mode", "Rule", "A", "B", "B$-$A", "95\\% CI", "$p$", "Holm"], rows, "Method B against method A in each tie mode (function level; Holm over the nine contrasts of each mode).", "tab:method", colspec="llrrrcrr", small=r"\footnotesize"))
    rows = []
    for sc in ["all", "method A", "method B"] + [f"rule {s}" for s in SHARES]:
        r = tie_eff.loc[sc]
        rows.append([tex(sc), f2(r.succ_s), f2(r.succ_p), sg(r["diff"]), f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)])
    out.append(r"\subsection{Strict improvement versus plateau moves}" + "\n" +
               f"Table~\\ref{{tab:tie}} and Figure~\\ref{{fig:tie}} compare the two tie modes. Plateau moves give a better mean success in all {int((tie_eff.loc[[x for x in tie_eff.index if x.startswith('rule')], 'diff'] > 0).sum())} of the 8 rules and in both methods ({sg(tie_eff.loc['method A', 'diff'])} for A, {sg(tie_eff.loc['method B', 'diff'])} for B; overall {sg(tie_eff.loc['all', 'diff'])}, "
               f"raw {P(tie_eff.loc['all', 'p'])}), but with the Holm correction over the {len(tie_eff)} contrasts of the table the overall effect gives Holm {P(tie_eff.loc['all', 'p_holm'])} and none of the individual contrasts reaches significance. "
               f"The gain is {tie_eff.loc['method B', 'diff'] / max(1e-9, tie_eff.loc['method A', 'diff']):.1f} times larger for method B, whose climber works on solutions that already entered the population. "
               f"In both methods the accepted moves are much more frequent with plateau moves (Table~\\ref{{tab:dyn}}), i.e. the climber moves along flat regions of the landscape. By function class (Table~\\ref{{tab:class}}) the largest gains of plateau moves in method B are {', '.join(f'{tex(k)} ({sg(v)})' for k, v in (cls.set_index('fn_class')['B-P'] - cls.set_index('fn_class')['B-S']).sort_values(ascending=False).head(3).items())}; the per-function table is in the appendix.\n")
    out.append(table(["Scope", "strict", "plateau", "P$-$S", "95\\% CI", "$p$", "Holm"], rows, f"Plateau moves against strict improvement (function level; Holm over the {len(tie_eff)} contrasts of the analysis, of which the overall, method and rule contrasts are shown).", "tab:tie", colspec="lrrrcrr"))
    out.append(figure("fig_tie.pdf", "Success change of plateau moves over strict improvement: overall, by method and by budget-sharing rule, with function-level bootstrap 95\\% intervals.", "fig:tie", width="0.7\\columnwidth"))
    return "\n".join(out)


def sec_share():
    out = [r"\section{How to share the budget}"]
    sc = "ties both, method A+B"
    rows = []
    for s in SHARES:
        row = [s] + [f2(grid.loc[f"{m}-{t}", s]) for m, t in (("A", "S"), ("B", "S"), ("A", "P"), ("B", "P"))] + [f2(grid[s].mean())]
        if s == "uni":
            row += ["--", "--"]
        else:
            r = sv(sc, s)
            row += [sg(r["diff"]), pv(r.p_holm)]
        rows.append(row)
    out.append(f"Table~\\ref{{tab:share}} gives the success of each rule in each method and tie mode and its difference to uniform sharing (marginal over methods and tie modes; Holm over the seven rules) and Figure~\\ref{{fig:share}} the intervals within each method and tie mode. "
               f"The differences are small: the best rule against uniform is {max(SHARES[1:], key=lambda s: sv(sc, s)['diff'])} ({sg(max(sv(sc, s)['diff'] for s in SHARES[1:]))}) and the worst {min(SHARES[1:], key=lambda s: sv(sc, s)['diff'])} ({sg(min(sv(sc, s)['diff'] for s in SHARES[1:]))}). "
               f"After correction only the inverse-fitness rule is distinguishable from uniform sharing (Holm {P(sv(sc, 'ifit')['p_holm'])}), and it is worse; within the four method and tie-mode scopes no rule differs from uniform sharing after correction (smallest Holm $p={svu[svu.scope != sc][svu[svu.scope != sc].scope.str.startswith('ties S') | svu[svu.scope != sc].scope.str.startswith('ties P')].p_holm.min():.2f}$ over all scopes with a single tie mode).\n")
    out.append(table(["Rule", "A, strict", "B, strict", "A, plateau", "B, plateau", "mean", "vs uni", "Holm"], rows, "Budget-sharing rules: success by method and tie mode, mean, and difference to uniform sharing (marginal over methods and tie modes).", "tab:share", colspec="lrrrrrrr"))
    out.append(figure("fig_share.pdf", "Success change of each budget-sharing rule over uniform sharing within each method and tie mode, with function-level bootstrap 95\\% intervals.", "fig:share"))
    g = sgrp[sgrp.scope == "both ties"]
    rows = [[tex(r.group), tex(r.kind), f2(r.succ), f2(r.succ_ref), sg(r.diff), f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)] for r in g.itertuples()]
    out.append(f"Grouping the rules by criterion (Table~\\ref{{tab:groups}}): the fitness, probability and distance criteria, taken together, do not differ from uniform sharing (differences between {g[g.kind == 'vs uniform']['diff'].min():+.3f} and {g[g.kind == 'vs uniform']['diff'].max():+.3f}); the direction matters for fitness "
               f"(fit $-$ ifit {sg(grp('both ties', 'fit vs ifit')['diff'])}, Holm {P(grp('both ties', 'fit vs ifit')['p_holm'])}; strict {sg(grp('strict', 'fit vs ifit')['diff'])}, plateau {sg(grp('plateau', 'fit vs ifit')['diff'])}), with the same sign but no support for probability (prob $-$ iprob {sg(grp('both ties', 'prob vs iprob')['diff'])}, Holm {P(grp('both ties', 'prob vs iprob')['p_holm'])}) "
               f"and the opposite sign, also unsupported, for the distance to the MPC (hd $-$ ihd {sg(grp('both ties', 'hd vs ihd')['diff'])}, Holm {P(grp('both ties', 'hd vs ihd')['p_holm'])}). The rules that favour already-good solutions (fit, prob) are at or above uniform sharing and those that favour the worse ones (ifit, iprob) are below it; the size of the effect ($\\le{abs(sv(sc, 'ifit')['diff']):.3f}$) is small compared with the effect of the method.\n")
    out.append(table(["Group", "kind", "succ.", "reference", "diff.", "95\\% CI", "$p$", "Holm"], rows, "Groups of rules and direction of the criterion (marginal over methods and tie modes; Holm over the 11 contrasts).", "tab:groups", colspec="llrrrcrr"))
    return "\n".join(out)


def sec_regimes():
    out = [r"\section{Regimes and functions}"]
    out.append(figure("fig_regime.pdf", "Success by regime of the baseline, SG R$+$, the four method and tie-mode groups (mean of the eight rules), the best variant, P3 and LT-GOMEA.", "fig:regime"))
    c = cls.set_index("fn_class")
    rows = []
    for k in c.index:
        rows.append([tex(k), f"{int(c.loc[k, 'n_fn'])}", f2(c.loc[k, "baseline"]), f2(c.loc[k, "SG R+"]), f2(c.loc[k, "A-S"]), f2(c.loc[k, "A-P"]), f2(c.loc[k, "B-S"]), f2(c.loc[k, "B-P"]), f2(c.loc[k, "best"]), sg(c.loc[k, "B-P"] - c.loc[k, "baseline"])])
    lossB = (c["B-P"] - c["baseline"]).sort_values()
    gainB = lossB[lossB > 0.005]
    out.append("Table~\\ref{tab:class} gives the success by function class (mean over the functions of the class). The loss against the baseline is concentrated at $n\\ge64$ (Figure~\\ref{fig:regime}). "
               f"For the best group (B with plateau moves) the largest losses by class are {', '.join(f'{tex(k)} ({sg(v)})' for k, v in lossB.head(3).items())}, and the classes where it is above the baseline by more than 0.005 are {', '.join(f'{tex(k)} ({sg(v)})' for k, v in gainB.items()) or 'none'}. "
               f"Method A is below method B in every class except labs and the onemax-like functions, where all variants are equal. The per-function table is in the appendix and Figure~\\ref{{fig:perfn}}; the results by function for each regime and for each method and tie mode are in the appendix figures.\n")
    out.append(table(["Class", "$n_f$", "baseline", "SG R$+$", "A strict", "A plateau", "B strict", "B plateau", "best", "B-P$-$base."], rows, "Success by function class (mean over the functions of the class; method and tie-mode columns are means of the eight rules).", "tab:class", colspec="lrrrrrrrrr", resize=True))
    out.append(figure("fig_per_function.pdf", "Function-level success of the baseline, SG R$+$, the four method and tie-mode groups (mean of the eight rules), the best variant, P3 and LT-GOMEA.", "fig:perfn", width="0.8\\columnwidth"))
    return "\n".join(out)


def sec_dynamics():
    out = [r"\section{What the climber does, and run time}"]
    rows = []
    for m in METHODS:
        for t in TIES:
            r = dmt.loc[(m, t)]
            g = gh[(gh.method == m) & (gh.tie == t)]
            rows.append([m, TL[t], f"{100 * r.accept_rate_first:.1f}", f"{100 * r.accept_rate_last:.1f}", f"{100 * r.improved_rate:.0f}", f"{100 * r.insert_frac:.0f}", f"{r.n_climbed:.0f}", f"{r.max_b:.0f}", f"{g.gain_last.sum() / g.gain_first.sum():.2f}"])
    out.append(f"Table~\\ref{{tab:dyn}} and Figure~\\ref{{fig:dyn}} summarise the BHC traces (mean over all runs of the group). In method A, {100 * dmt.loc[('A', 'S'), 'accept_rate']:.0f}\\% of the BHC evaluations are accepted moves with strict improvement and {100 * dmt.loc[('A', 'P'), 'accept_rate']:.0f}\\% with plateau moves; "
               f"only {100 * dmt.loc[('A', 'S'), 'insert_frac']:.0f}\\% of the climbed offspring then enter the population through RTR, so most of the climbing is spent on solutions that are discarded. In method B, {100 * dmt.loc[('B', 'S'), 'insert_frac']:.0f}\\% of the sampled solutions enter the population before the climb, "
               f"so the BHC budget is concentrated on about {dmt.loc[('B', 'S'), 'n_climbed']:.0f} solutions per generation (up to {dmt.loc[('B', 'S'), 'max_b']:.0f} evaluations on one solution); {100 * dmt.loc[('B', 'S'), 'accept_rate']:.1f}\\% of its evaluations are accepted moves with strict improvement against {100 * dmt.loc[('B', 'P'), 'accept_rate']:.1f}\\% with plateau moves, "
               f"and the share of climbed solutions that end up strictly better is {100 * dmt.loc[('B', 'S'), 'improved_rate']:.0f}\\% and {100 * dmt.loc[('B', 'P'), 'improved_rate']:.0f}\\%. The fraction of accepted moves falls from the first to the second half of the run in all groups, and the fitness gain of the climber in the second half is smaller than in the first. "
               "These descriptive figures are consistent with method B using the budget better, and with plateau moves keeping the climber active when strict improvement is no longer possible; they do not show why the baseline is still better at $n\\ge64$.\n")
    out.append(table(["Method", "tie mode", "accepted moves, 1st half (\\%)", "2nd half (\\%)", "climbed solutions improved (\\%)", "offspring entering (\\%)", "solutions climbed / gen.", "max. budget", "fitness gain 2nd / 1st half"], rows,
                     "BHC dynamics by method and tie mode (mean over rules, functions, dimensions and populations). Accepted moves per BHC evaluation; ``offspring entering'': method A after BHC, method B before BHC.", "tab:dyn", colspec="llrrrrrrr", resize=True))
    out.append(figure("fig_dynamics.pdf", "Accepted BHC moves per BHC evaluation (left) and fraction of the sampled offspring that enter the population (right) by dimension, for the four method and tie-mode groups.", "fig:dyn"))
    out.append(f"The grid took {rt['seconds'].sum() / 3600:.0f} CPU-hours ({len(rt):,} runs with a recorded time); the mean run time per run is {rts.loc[16, 'seconds']:.1f}\\,s, {rts.loc[64, 'seconds']:.1f}\\,s and {rts.loc[100, 'seconds']:.1f}\\,s at $n=16,64,100$, with about {rts.loc[100, 'evals']:.0f} evaluations per run at $n=100$ on average over the two populations. "
               f"The variants differ little in run time (mean at $n=100$: {rtc['100'].min():.0f}--{rtc['100'].max():.0f}\\,s); runs shared cluster nodes, so differences of about 10\\% are not reliable.\n")
    return "\n".join(out)


def sec_ref():
    out = [r"\section{Comparison with the references}"]
    keep = [(BASE, "baseline (rtr+hyb50w)"), ("SG R+", "SG R$+$"), ("SG R-", "SG R$-$"), (BEST, cn(BEST)), (names["best_A-P"], cn(names["best_A-P"])), (names["best_B-S"], cn(names["best_B-S"])),
            (names["best_A-S"], cn(names["best_A-S"])), (WORST, cn(WORST)), ("P3", "P3"), ("LT-GOMEA", "LT-GOMEA"), ("prev JT best (active_probe_dyn, S1)", "earlier JT best")]
    keep = [(n, l) for n, l in keep if n in refreg.index]
    seen, rows = set(), []
    for n, lab in keep:
        if n in seen:
            continue
        seen.add(n)
        rows.append([lab] + [f2(refreg.loc[n].iloc[k]) for k in range(6)] + [f2(np.mean([refreg.loc[n].iloc[k] for k in range(6)]))])
    out.append(f"Table~\\ref{{tab:refregime}} gives the success by regime of the baseline, SG R$+$ (the best JT configuration so far), the best variants and the references. P3 is the strongest algorithm at $n=100$; the JT configurations, with and without BHC, are better at $n=64$ with population $50n$; "
               f"LT-GOMEA at the same evaluation cap is far below all JT configurations at $n\\ge64$. At $n=100$ with population $50n$ the best variant reaches {refreg.loc[BEST].iloc[5]:.3f} against {refreg.loc[BASE].iloc[5]:.3f} for the baseline and {refreg.loc['P3'].iloc[5]:.3f} for P3.\n")
    out.append(table(["Algorithm"] + [f"{d}/{p}$n$" for d, p in REGS] + ["mean"], rows, "Success by regime of selected BHC variants and the references (mean over 25 functions).", "tab:refregime", colspec="lrrrrrrr", resize=True))
    cfgs = list(dict.fromkeys(refc.config))
    refs_ = [BASE, "SG R+", "P3", "LT-GOMEA", "prev JT best (active_probe_dyn, S1)"]
    rows = []
    for c_ in cfgs:
        rows.append([cn(c_), f2(cfd.loc[c_, "succ"])] + [("--" if c_ == r_ else (f"{rf(c_, r_):+.3f}{'$^{*}$' if rf(c_, r_, 'p_holm') < 0.05 else ''}" if not refc[(refc.config == c_) & (refc.reference == r_)].empty else "--")) for r_ in refs_])
    out.append(f"Table~\\ref{{tab:refcontrast}} gives function-level differences (Holm over {len(refc)} contrasts; $^{{*}}$ marks Holm $p<0.05$). For {cn(BEST)}: {sg(rf(BEST, 'P3'))} against P3 (CI [{rf(BEST, 'P3', 'lo'):+.3f}, {rf(BEST, 'P3', 'hi'):+.3f}]), {sg(rf(BEST, 'prev JT best (active_probe_dyn, S1)'))} against the earlier JT scaffold (CI [{rf(BEST, 'prev JT best (active_probe_dyn, S1)', 'lo'):+.3f}, {rf(BEST, 'prev JT best (active_probe_dyn, S1)', 'hi'):+.3f}]), "
               f"{sg(rf(BEST, BASE))} against the baseline and {sg(rf(BEST, 'SG R+'))} against SG R$+$; after correction the contrasts with LT-GOMEA are significant for every configuration listed" + (", and so are " + ", ".join(f"{cn(r.config)} against {cn(r.reference)}" for r in refc[(refc.p_holm < 0.05) & (refc.reference != "LT-GOMEA")].itertuples()) if (refc[(refc.p_holm < 0.05) & (refc.reference != "LT-GOMEA")].shape[0]) else "") + ".\n")
    out.append(table(["Configuration", "succ.", "baseline", "SG R$+$", "P3", "LT-GOMEA", "earlier JT"], rows, "Success difference of selected variants to the references (function level).", "tab:refcontrast", colspec="lr" + "r" * 5, resize=True))
    keep = list(dict.fromkeys([BASE, "SG R+", BEST, names["best_B-S"], names["best_A-P"], "P3", "LT-GOMEA"]))
    rows = []
    for c_ in keep:
        row = [cn(c_)]
        for dim in (16, 64, 100):
            row += [f"{efc(c_, dim, 10) / 1000:.1f}" if not pd.isna(efc(c_, dim, 10)) else "--", f"{efc(c_, dim, 50) / 1000:.1f}" if not pd.isna(efc(c_, dim, 50)) else "--"]
        rows.append(row)
    out.append("\\subsection{Efficiency}\n" + "Table~\\ref{tab:ert} gives the expected running time (evaluations per success, failures charged in full, in thousands) and Figure~\\ref{fig:anytime} the success within a budget. "
               f"At $n=64$ with population $10n$ {cn(BEST)} needs {efc(BEST, 64, 10) / 1000:.0f}K evaluations per success against {efc(BASE, 64, 10) / 1000:.0f}K for the baseline and {efc('P3', 64, 10) / 1000:.0f}K for P3; at $n=100$ with $50n$ the figures are {efc(BEST, 100, 50) / 1000:.0f}K, {efc(BASE, 100, 50) / 1000:.0f}K and {efc('P3', 100, 50) / 1000:.0f}K. "
               f"Within 10\\,200 evaluations at $n=64$ and $n=100$ {cn(BEST)} solves {new10.loc[BEST, '64']:.2f} and {new10.loc[BEST, '100']:.2f} of the runs, against {new10.loc[BASE, '64']:.2f} and {new10.loc[BASE, '100']:.2f} for the baseline; using the extra evaluations for BHC does not make the runs faster to a given success.\n")
    out.append(table(["Algorithm", "16/$10n$", "16/$50n$", "64/$10n$", "64/$50n$", "100/$10n$", "100/$50n$"], rows, "Expected running time in thousands of evaluations (failures charged in full; -- = no success).", "tab:ert", colspec="lrrrrrr"))
    out.append(figure("fig_anytime.pdf", "Success within a budget of evaluations (mean over functions and the two populations) for $n=16,64,100$.", "fig:anytime"))
    return "\n".join(out)


def sec_drift():
    out = [r"\section{Second round against first round}"]
    cv = v_cfg.set_index("cfg")
    out.append(f"The first round of E16 ran the 16 variants with strict improvement (and the baseline of the S1 study) with an older version of the code. Between the rounds the code changed in several respects that affect the BHC variants: the full-model rows are placed in the worst slots (as in the baseline) instead of random slots, the parent marginal of the clique tables uses a scaled prior and is estimated from the selected population that trained the model, "
               f"and the model is published by the learner. The first-round runs were re-scored with the best-known fitness of this round. Seeds, caps, populations and functions are identical. Table~\\ref{{tab:drift}} and Figure~\\ref{{fig:v1v2}} compare the rounds. "
               f"The 16 strict variants improve by {sg(v_grp.loc['all strict variants', 'diff'])} on average (CI [{v_grp.loc['all strict variants', 'lo']:+.3f}, {v_grp.loc['all strict variants', 'hi']:+.3f}]; method A {sg(v_grp.loc['method A', 'diff'])}, method B {sg(v_grp.loc['method B', 'diff'])}), "
               f"every one of them significantly after Holm correction over the 17 contrasts (largest Holm $p={v_cfg[v_cfg.cfg != BASE].p_holm.max():.3f}$); the baseline is unchanged ({cv.loc[BASE, 'succ_v1']:.3f} against {cv.loc[BASE, 'succ_v2']:.3f}, $p={cv.loc[BASE, 'p']:.2f}$). "
               f"The gains are at $n\\ge64$: in the four regimes with $n\\ge64$ method B gains between {min(v_reg[(v_reg.method == 'B') & (v_reg.dimension > 16)].eval('v2 - v1')):+.3f} and {max(v_reg[(v_reg.method == 'B') & (v_reg.dimension > 16)].eval('v2 - v1')):+.3f}, method A between {min(v_reg[(v_reg.method == 'A') & (v_reg.dimension > 16)].eval('v2 - v1')):+.3f} and {max(v_reg[(v_reg.method == 'A') & (v_reg.dimension > 16)].eval('v2 - v1')):+.3f}. "
               f"The result of the first round (every BHC variant significantly worse than the baseline) therefore does not hold for method B with the current code, and this study cannot say which of the code changes is responsible.\n")
    rows = [[tex(r.cfg), f2(r.succ_v1), f2(r.succ_v2), sg(r.diff), f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)] for r in v_cfg.sort_values("succ_v2", ascending=False).itertuples()]
    rows += [[tex(r.Index), f2(r.succ_v1), f2(r.succ_v2), sg(r.diff), f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)] for r in v_grp.itertuples()]
    out.append(table(["Variant", "round 1", "round 2", "diff.", "95\\% CI", "$p$", "Holm"], rows, "Second round (strict improvement) minus first round, re-scored with the same best-known fitness; function-level paired tests, Holm within the 17 per-variant contrasts.", "tab:drift", colspec="lrrrcrr", resize=True, small=r"\scriptsize"))
    out.append(figure("fig_v1v2.pdf", "Success of the 16 strict variants in the second round against the first round (left; orange: method A, green: method B, grey: baseline) and success by regime of methods A and B and of the baseline in both rounds (right).", "fig:v1v2"))
    return "\n".join(out)


def sec_conclusions():
    return r"""
\section{Conclusions}
\begin{itemize}
\item With the current code the model-informed blocked hill climber \textbf{still does not improve the best JT configuration}: no variant is above the baseline rtr+hyb50w (the best, """ + cn(BEST) + r""", is """ + sg(best.diff_base) + r""" below it), but unlike in the first round the loss of the method-B variants is no longer statistically established, and they are level with the baseline at $n=16$ and, for the best variants, at $n=64$ and $n=100$ with population $10n$.
\item \textbf{Apply BHC after RTR (method B)}: it is better than method A by """ + sg(meff('S')['diff']) + r""" (strict) and """ + sg(meff('P')['diff']) + r""" (plateau) and for every budget-sharing rule. In method A about """ + f"{100 * (1 - dmt.loc[('A', 'S'), 'insert_frac']):.0f}" + r"""\% of the climbed offspring are discarded by RTR.
\item \textbf{Plateau moves help, modestly}: """ + sg(tie_eff.loc['all', 'diff']) + r""" overall (""" + sg(tie_eff.loc['method B', 'diff']) + r""" for method B), consistent in sign for all rules and both methods, but not established after correction. The best variants all use them.
\item \textbf{The budget-sharing rule is a second-order factor}: only the inverse-fitness rule is distinguishable from uniform sharing (worse), and sharing in proportion to fitness is better than inversely to it. Probability-, rank- and MPC-distance-based sharing cannot be distinguished from uniform sharing.
\item \textbf{The improvement over the first round} (""" + sg(v_grp.loc['all strict variants', 'diff']) + r""" for the strict variants) comes from changes in the code, not from a change in the algorithm's design; which change matters (worst-slot placement of the full rows, the prior, the training population of the clique tables) was not isolated. A control with the baseline sampler and 20\% sampled solutions per generation, and an uninformed climber with the same budget, would show how much of the remaining gap to the baseline is due to the reduction of the sampling and how much to the climber.
\item SG R$+$ (""" + f"{cfd.loc['SG R+', 'succ']:.3f}" + r""") remains the best JT configuration and P3 the reference at $n=100$.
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
               "The 32 BHC variants, SG R$+$ and the baseline sorted by function-level success; difference to the baseline and Holm-corrected $p$ (32 comparisons); rank = Friedman mean rank among the 32 variants and the baseline (SG R$+$ not ranked).", "tab:full", colspec="l" + "r" * 10, resize=True, small=r"\scriptsize")
    rows = []
    for i, r in pfn.iterrows():
        rows.append([f"f{i}", tex(FN_NAMES[i]), tex(FN_CLASS[i]), f2(r["baseline"], 2), f2(r["SG R+"], 2), f2(r["A-S"], 2), f2(r["A-P"], 2), f2(r["B-S"], 2), f2(r["B-P"], 2), f2(r["best"], 2), f2(refpf.loc[i, "P3"], 2), f2(refpf.loc[i, "LT-GOMEA"], 2)])
    s += r"\section{Per-function success}" + "\n" + table(["", "Function", "Class", "baseline", "SG R$+$", "A-S", "A-P", "B-S", "B-P", "best", "P3", "LT-GOM."], rows,
                                                         "Function-level success (mean over the six regimes; A-S, A-P, B-S, B-P are means of the eight rules).", "tab:perfn", colspec="lll" + "r" * 9, resize=True)
    s += r"\section{Success by function, approach, dimension and population size}" + "\n" + \
        "Figures~\\ref{fig:reg_16_10}--\\ref{fig:reg_100_50} give, for each of the six regimes, the success of every function for the baseline, SG R$+$, the four method and tie-mode groups (mean of the eight rules, 40 runs per cell), the best variant (5 runs per cell), P3 and LT-GOMEA (5 runs per cell).\n" + \
        "\n".join(figure(f"fig_regime_{d}_{p}.pdf", f"Success by function and approach at $n={d}$, population ${p}n$.", f"fig:reg_{d}_{p}", width="0.9\\columnwidth") for d, p in REGS)
    s += r"\section{Success by function and budget-sharing rule}" + "\n" + \
        "Figures~\\ref{fig:fn_A_S}--\\ref{fig:fn_B_P} give the function-level success (mean over the six regimes) of the eight budget-sharing rules for each method and tie mode; the last column is the baseline.\n" + \
        "\n".join(figure(f"fig_fn_{m}_{t}.pdf", f"Function-level success of the eight budget-sharing rules, method {m}, {TL[t]} improvement; last column: baseline.", f"fig:fn_{m}_{t}", width="0.8\\columnwidth") for m, t in (("A", "S"), ("B", "S"), ("A", "P"), ("B", "P")))
    s += r"""\section{Function classes}
onemax-like (f1, f4, f5, f6), linear (f3), leadingones-like (f2, f11, f12, f13, f25), epistatic (f7, f14), rugged (f8, f9, f10, f15, f16, f17), ising/graph (f19, f20, f21, f22), labs (f18), constraint (f23), deceptive trap (f24).
\section{Reproduction}
\begin{verbatim}
python3 slurm/launch_pbo_bhc_v2_experiments.py | bash
PBO_LAUNCHER=launch_pbo_bhc_v2_experiments.py \
  PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,\
results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,\
results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv,\
results/pbo_s2_v2_report/all_runs.csv \
  python3 scripts/analyze_pbo_jts.py results/pbo_jts_bhc_v2 results/pbo_bhc_v2_report
python3 scripts/analyze_pbo_bhc_v2.py
python3 scripts/plot_pbo_bhc_v2.py
python3 scripts/make_pbo_bhc_v2_report.py
\end{verbatim}
Data: \texttt{results/pbo\_jts\_bhc\_v2} (all 32 variants and the baseline); SG R$+$, SG R$-$ and DIR R$-$ from \texttt{results/pbo\_s2\_v2\_report}; first round: \texttt{results/pbo\_jts\_bhc} (via \texttt{results/pbo\_bhc\_report}) and the S1 baseline; references from \texttt{results/pbo\_scaffold\_cross\_strategy}; all tables in \texttt{results/pbo\_bhc\_v2\_report/tables}.
"""
    return s


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref,enumitem}
\usepackage[T1]{fontenc}
\setlist{itemsep=2pt,topsep=3pt}
\title{Model-Informed Blocked Hill Climbing with Evaluation-Budget Sharing and Plateau Moves\\
on Top of the Best S1 Sampler (RTR + Hybrid 50\% Worst-Slot Sampling) on the PBO Benchmark:\\
The BHC Study E16, Second Round}
\author{PATEDA Research Group}
\date{October 2026}
\begin{document}
\maketitle
\tableofcontents
"""


def main():
    parts = [PREAMBLE, sec_summary(), sec_design(), sec_ranking(), sec_method_tie(), sec_share(), sec_regimes(), sec_dynamics(), sec_ref(), sec_drift(), sec_conclusions(), appendix(), "\\end{document}\n"]
    txt = "\n".join(parts).replace("$$", "$")
    with open(OUT, "w") as fh:
        fh.write(txt)
    print("written", OUT)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "bhc_v2_report.tex"], cwd=REP, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3500:])
            raise SystemExit("pdflatex failed")
    print("compiled", os.path.join(REP, "bhc_v2_report.pdf"))


if __name__ == "__main__":
    main()
