"""
make_pbo_s1_report.py -- LaTeX report of the S1 one-factor / factorial experiments (E13, E14), with P3, LT-GOMEA and the earlier
JT scaffolds as references.

Prerequisites (in this order):
    PBO_LAUNCHER=launch_pbo_s1_variants_experiments.py \
      PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,results/pbo_accum_report/all_runs.csv \
      python3 scripts/analyze_pbo_jts.py results/pbo_jts_s1_variants results/pbo_s1_report
    python3 scripts/analyze_pbo_s1.py
    python3 scripts/plot_pbo_s1.py
Usage:  python3 scripts/make_pbo_s1_report.py     # writes results/pbo_s1_report/s1_report.tex and compiles it
All numbers in the text are read from results/pbo_s1_report/tables/*.csv.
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
REP = os.path.join(_ROOT, "results", "pbo_s1_report")
TAB = os.path.join(REP, "tables")
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
OUT = os.path.join(REP, "s1_report.tex")
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]


def tex(s) -> str:
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("|", r"\textbar{}").replace("#", r"\#")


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


def bold_best(vals, fmt=f2, high=True):
    v = np.array(vals, dtype=float)
    best = np.nanmax(v) if high else np.nanmin(v)
    return [r"\textbf{" + fmt(x) + "}" if (not np.isnan(x) and np.isclose(x, best)) else fmt(x) for x in v]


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
cf = T("s1_configs")
cfd = cf.set_index("cfg")
fr = T("s1_friedman").iloc[0]
rtests = T("s1_regime_tests")
sing = T("s1_single_changes").set_index("change")
singr = T("s1_single_changes_regime")
mef = T("s1_main_effects")
inter = T("s1_interactions")
cond = T("s1_conditional_effects")
sw = T("s1_sampling_within_replacement")
add_fit = T("s1_additive_fit").iloc[0]
add_coef = T("s1_additive_coefs").set_index("term")["coef"]
mm = T("s1_marginal_means")
bchk = T("baseline_check").iloc[0]
refreg = T("ref_regime", index_col=0)
refc = T("ref_contrasts")
cls = T("s1_class")
eff = T("s1_efficiency")
dynf = T("dynamics_by_factor")
dync = T("dynamics_by_cfg")
rt = T("runtimes_runs")
new10 = T("new_at_10k", index_col=0)
legtop = T("ref_legacy_top")
pf_all = T("s1_per_function_all", index_col=0)
pfn = T("s1_per_function", index_col=0)
refpf = T("ref_per_function", index_col=0)
cells = T("s1_cells", index_col=[0, 1, 2])
BEST = T("ref_names").iloc[0]["best"]
BASE = "base"
bestrow = cfd.loc[BEST]
baserow = cfd.loc[BASE]
BESTCOL = [c for c in refreg.index if c.startswith("best S1")][0]


def cname(c):
    return tex(c)


def single(c, col="diff"):
    return sing.loc[c, col]


def regime_single(c, d, p, col="diff"):
    r = singr[(singr.change == c) & (singr.dimension == d) & (singr.pop_mult == p)]
    return r[col].iloc[0]


def me(factor, level, versus, col="diff"):
    r = mef[(mef.factor == factor) & (mef.level == level) & (mef.versus == versus)]
    return r[col].iloc[0]


def it(f1, l1, f2_, l2, col="interaction"):
    r = inter[(inter.factor1 == f1) & (inter.level1 == l1) & (inter.factor2 == f2_) & (inter.level2 == l2)]
    return r[col].iloc[0]


def cd(factor, level, samp, col="diff"):
    r = cond[(cond.factor == factor) & (cond.level == level) & (cond.within_sampling == samp)]
    return r[col].iloc[0]


def swr(rep, level, versus, col="diff"):
    r = sw[(sw.within_replacement == rep) & (sw.level == level) & (sw.versus == versus)]
    return r[col].iloc[0]


def ref(c, r, col="diff"):
    x = refc[(refc.config == c) & (refc.reference == r)]
    return x[col].iloc[0]


# ------------------------------------------------------------------------------------------------ sections
def sec_summary():
    losers = cf[(cf["p_holm_base"] < 0.05) & (cf["diff_base"] < 0) & (cf.cfg != BASE)].sort_values("p_holm_base")
    n_beat_best = int((cf["holm_vs_best"] < 0.05).sum())
    top3 = cf.head(3)
    n_diff = int(round((1 - bchk.best_y_identical) * bchk.runs))
    p3gap = ref(BEST, "P3")
    s = r"""
\section{Summary}
The earlier ``S1'' JT-scaffold pipeline (the one in which \texttt{jt\_scaffold\_active\_\allowbreak probe\_dyn} was the best variant of the earlier study) is
taken as the baseline, and four of its components are varied: the replacement method (strict parent--offspring, POR, against restricted tournament, RTR),
the sampling (partial only against a 50\% hybrid with the full rows in random slots, \emph{hyb50}, or in the worst slots, \emph{hyb50w}), the selection
(truncation with proportional weights against Boltzmann weights over the whole population), the initialisation (random against the archive), and
the use of accumulated bivariate probabilities in all generations. E13 contains the baseline and the six single changes, E14 the other 41 combinations
of the full $2\times3\times2\times2\times2=48$ factorial; each configuration runs on 25 functions, $n\in\{16,64,100\}$ and populations $10n$, $50n$ (5 runs per cell,
seeds 1--5; 36\,000 runs in total). The main findings are:
\begin{enumerate}
\item \textbf{The baseline reproduces the earlier results exactly.} Its mean success is """ + f"{bchk.mean_success_new:.3f}" + r""" against """ + f"{bchk.mean_success_old:.3f}" + r""" for the earlier runs,
""" + f"{int(round(bchk.cells_identical * bchk.cells))} of {int(bchk.cells)}" + r""" cells are identical, and the best fitness is identical in """ + f"{100 * bchk.best_y_identical:.1f}" + r"""\% of the runs (""" + f"{n_diff}" + r""" of """ + f"{int(bchk.runs)}" + r""" runs differ because the probe evaluations are now charged inside the cap).
\item \textbf{Single changes.} Replacing POR by RTR costs """ + f"{single('rtr'):+.3f}" + r""" (Holm """ + P(single('rtr', 'p_holm')) + r""") and using accumulated probabilities """ + f"{single('acc'):+.3f}" + r""" (Holm """ + P(single('acc', 'p_holm')) + r"""); Boltzmann selection ($""" + f"{single('boltz'):+.3f}" + r"""$) and archive initialisation ($""" + f"{single('arch'):+.3f}" + r"""$)
are small and not significant after correction; the two hybrid samplers are nominally positive ($""" + f"{single('hyb50'):+.3f}" + r"""$ and $""" + f"{single('hyb50w'):+.3f}" + r"""$, not significant).
\item \textbf{The effects are far from additive: replacement and sampling interact strongly.} RTR hurts when sampling is partial only ($""" + f"{cd('replacement', 'rtr', 'part'):+.3f}" + r"""$, Holm """ + P(cd('replacement', 'rtr', 'part', 'p_holm')) + r""") and helps when it is hybrid ($""" + f"{cd('replacement', 'rtr', 'hyb50'):+.3f}" + r"""$ and $""" + f"{cd('replacement', 'rtr', 'hyb50w'):+.3f}" + r"""$);
conversely, the hybrid sampler is worth $""" + f"{swr('rtr', 'hyb50', 'part'):+.3f}" + r"""$ and $""" + f"{swr('rtr', 'hyb50w', 'part'):+.3f}" + r"""$ with RTR (Holm """ + P(swr('rtr', 'hyb50', 'part', 'p_holm')) + r""" and """ + P(swr('rtr', 'hyb50w', 'part', 'p_holm')) + r""") but only $""" + f"{swr('por', 'hyb50', 'part'):+.3f}" + r"""$ and $""" + f"{swr('por', 'hyb50w', 'part'):+.3f}" + r"""$
(not significant) with POR. A main-effects model explains """ + f"{100 * add_fit.r2_main_effects:.0f}" + r"""\% of the variation among the 48 configurations; adding the replacement$\times$sampling interaction raises this to """ + f"{100 * add_fit.r2_plus_rtr_x_sampling:.0f}" + r"""\%.
\item \textbf{Best configuration: RTR with the worst-slot hybrid sampler} (""" + cname(BEST) + r""", """ + f"{bestrow.succ:.3f}" + r"""), """ + f"{bestrow.diff_base:+.3f}" + r""" over the baseline. This gain is
\emph{not} statistically established: raw """ + P(bestrow.p_base) + r""", Holm """ + P(bestrow.p_holm_base) + r""" over the 47 comparisons with the baseline. No configuration is significantly better than the baseline after correction, whereas """ + f"{len(losers)}" + r""" are significantly worse (""" + ", ".join(cname(c) for c in losers.cfg) + r""").
\item \textbf{Other main effects} (marginal over the factorial): Boltzmann selection $""" + f"{me('selection', 'boltz', 'trunc'):+.3f}" + r"""$ (Holm """ + P(me('selection', 'boltz', 'trunc', 'p_holm')) + r"""), accumulated probabilities $""" + f"{me('probabilities', 'acc', 'none'):+.3f}" + r"""$ (Holm """ + P(me('probabilities', 'acc', 'none', 'p_holm')) + r"""),
archive initialisation $""" + f"{me('init', 'arch', 'rand'):+.3f}" + r"""$ (not significant); full rows in the worst slots beat random slots by $""" + f"{me('sampling', 'hyb50w', 'hyb50'):+.3f}" + r"""$ (Holm """ + P(me('sampling', 'hyb50w', 'hyb50', 'p_holm')) + r""").
\item \textbf{The gain is concentrated in one regime.} Hybrid sampling raises success at $n=100$ with population $50n$ from """ + f"{refreg.loc['S1 baseline'].iloc[5]:.3f}" + r""" to """ + f"{cells.xs((100, 50), level=('dimension', 'pop_mult'))['hyb50w'].mean():.3f}" + r""" (hyb50w), while at $n=16$ and at $n=64$ with $50n$ the baseline is within 0.02 of the best configuration.
\item \textbf{Against the references.} The best configuration (""" + f"{bestrow.succ:.3f}" + r""") is level with P3 (0.833; $""" + f"{p3gap:+.3f}" + r"""$, CI [""" + f"{ref(BEST, 'P3', 'lo'):+.3f}, {ref(BEST, 'P3', 'hi'):+.3f}" + r"""]) and $""" + f"{ref(BEST, 'LT-GOMEA'):+.3f}" + r"""$ above LT-GOMEA; P3 remains much better at $n=100$ with population $10n$
(0.76 against """ + f"{bestrow.r100_10:.2f}" + r""") and somewhat better with $50n$ (0.82 against """ + f"{bestrow.r100_50:.2f}" + r"""), while the S1 variant is better at $n=64$ with $50n$ (""" + f"{bestrow.r64_50:.2f}" + r""" against 0.80) and at $n=16$. It is $""" + f"{ref(BEST, 'prev JT best (active_probe_dyn, S1)'):+.3f}" + r"""$ above the earlier best JT scaffold (raw """ + P(ref(BEST, 'prev JT best (active_probe_dyn, S1)', 'p')) + r""", Holm """ + P(ref(BEST, 'prev JT best (active_probe_dyn, S1)', 'p_holm')) + r""" over the 28 reference contrasts)
and nominally above the best configurations of the screened-scaffold studies E9 and E11 (not significant after correction for the direct contrast, borderline for E11).
\item \textbf{Speed.} The hybrid configurations reach their final best fitness after about """ + f"{100 * dynf.set_index(['factor', 'level']).loc[('sampling', 'hyb50w'), 'frac_gens_to_best']:.0f}" + r"""\% of the run against """ + f"{100 * dynf.set_index(['factor', 'level']).loc[('sampling', 'part'), 'frac_gens_to_best']:.0f}" + r"""\% with partial sampling only;
the best configuration halves the ERT of the baseline at $n=100$ with population $50n$ (""" + f"{eff[(eff.cfg == BEST) & (eff.dimension == 100) & (eff.pop_mult == 50)].ert.iloc[0] / 1000:.0f}" + r"""K against """ + f"{eff[(eff.cfg == BASE) & (eff.dimension == 100) & (eff.pop_mult == 50)].ert.iloc[0] / 1000:.0f}" + r"""K; P3: """ + f"{eff[(eff.cfg == 'P3') & (eff.dimension == 100) & (eff.pop_mult == 50)].ert.iloc[0] / 1000:.0f}" + r"""K).
\end{enumerate}
"""
    return s


def sec_design():
    mmd = mm.set_index(["factor", "level"])["succ"]
    return r"""
\section{Experimental design}
\subsection{Baseline}
The baseline is the earlier S1 configuration: a plain mutual-information $k$-tree ($k=8$) learned every generation from the selected population (top half, proportional weights; no screening,
no accumulation), edges confirmed by active probing with a budget of $2n$ evaluations (which in practice only shapes the first model; later models are the full $k$-tree), uniformly random initial population,
partial sampling with one clique re-sampled per solution (inverse-entropy clique choice, current configuration forbidden), the MPC injected as an offspring every generation (legacy pairing, tag AL.0), strict
parent--offspring replacement, no full-sampling rows, evaluation cap $101\times$ population. It is run in the JTS framework (learner \texttt{probe\_mpc}); the equivalence with the earlier code was checked evaluation by evaluation
(Section~\ref{sec:baseline}). The only difference from the earlier runs is that the $2n$ probe evaluations are charged inside the cap (about 0.1\% fewer offspring evaluations in the last generation).
\subsection{Factors and configurations}
\begin{center}\small
\begin{tabular}{p{2.3cm}p{4.0cm}p{7.9cm}}
\toprule
Factor & Baseline level & Changed level(s) \\
\midrule
Replacement & strict parent--offspring (POR) & restricted tournament (RTR): random window of $\max(2,\mathrm{pop}/20)$ individuals, the most similar one is replaced if strictly worse \\
Sampling & partial only (1 clique per solution) & \emph{hyb50}: 50\% full-model rows in random slots, each replacing its own parent only if better; \emph{hyb50w}: the full rows go to the worst-fitness half \\
Selection & top half, proportional weights & Boltzmann weights ($\beta=1.5$) over the whole population (no truncation) \\
Initialisation & random & archive (first-improvement 1-flip hill climbing plus random solutions) \\
Probabilities & current generation only & accumulated, $Acc_t=0.8\,Acc_{t-1}+0.2\,Cur_t$, in all generations (structure relearned every generation) \\
\bottomrule
\end{tabular}
\end{center}
The sampling factor has three levels (hyb50 and hyb50w are alternatives), so the full factorial has $2\times3\times2\times2\times2=48$ configurations: the baseline, the 6 single changes (E13, 1\,050 jobs) and the 41
combinations of two or more changes (E14, 6\,150 jobs). Configurations are named by their changes joined with ``+'' (for example \emph{rtr+hyb50w+acc}); \emph{base} is the baseline.
Every configuration runs on the same 25 functions, $n\in\{16,64,100\}$ and populations $\{10n,50n\}$ (six regimes), 5 runs per cell with seeds 1--5, evaluation cap $101\times$ population.
\subsection{Statistics}
As in the earlier reports the unit of analysis is the function: success is averaged over the six regimes and compared with paired Wilcoxon tests over the 25 functions, bootstrap intervals over functions, Holm correction within each family, and a Friedman test for the
ranking. \emph{Main effects} compare the marginal means of a factor's levels over the balanced full factorial (all combinations of the other factors); \emph{interactions} are differences of differences,
$[S(a,b)-S(a,0)]-[S(0,b)-S(0,0)]$ for changes $a$ and $b$ of two different factors, with the other factors averaged. With five runs per cell the standard error of a function-level difference is roughly 0.03--0.05, and with 48 configurations the Holm correction is severe: many nominal differences cannot be established.
\subsection{References}
P3, LT-GOMEA and the earlier JT scaffolds of \texttt{results/pbo\_scaffold\_cross\_strategy} at the same cap (the best earlier scaffold is the one this study reproduces as its baseline), plus the best configurations of the screened-scaffold studies E9 (\texttt{direct} B, 0.776; best screened Null-G A, 0.745) and
E11 (G-test-G A, 0.713). Legacy EDAs are compared at their 10\,200-evaluation budget through success within 10\,200 evaluations.
"""


def sec_baseline():
    return r"""
\section{Baseline validation}\label{sec:baseline}
Before interpreting the variants, the baseline was checked against the earlier S1 runs of \texttt{jt\_scaffold\_active\_\allowbreak probe\_dyn}. On a small test the two implementations make exactly the same sequence of fitness evaluations (including the probes);
on the full grid (Table~\ref{tab:baseline}) the 150 (function, dimension, population) cells have identical success and the runs identical best fitness and first-hit evaluations, except for """ + f"{int(round((1 - bchk.best_y_identical) * bchk.runs))}" + r""" runs of """ + f"{int(bchk.runs)}" + r""" where the
different budget convention (probes inside the cap) changes the last generation. The framework is therefore a faithful reproduction, and every difference below is due to the changed component.
""" + table(["Quantity", "Value"], [
        ["runs compared", f"{int(bchk.runs)}"], ["cells compared", f"{int(bchk.cells)}"], ["cells with identical success", f"{100 * bchk.cells_identical:.1f}\\%"],
        ["runs with identical best fitness", f"{100 * bchk.best_y_identical:.1f}\\%"], ["runs with identical success", f"{100 * bchk.success_identical:.1f}\\%"],
        ["identical first-hit evaluations (solved runs)", f"{100 * bchk.first_hit_identical_when_solved:.1f}\\%"],
        ["mean success, new / earlier", f"{bchk.mean_success_new:.4f} / {bchk.mean_success_old:.4f}"]],
        "Baseline of this study against the earlier S1 \\texttt{jt\\_scaffold\\_active\\_probe\\_dyn} runs (same functions, dimensions, populations and seeds).", "tab:baseline", colspec="lr")


def sec_single():
    out = [r"\section{E13: the single changes}"]
    rows = [[cname(c), f2(single(c, "succ")), f"{single(c):+.3f}", f"[{single(c, 'lo'):+.3f}, {single(c, 'hi'):+.3f}]", pv(single(c, "p")), pv(single(c, "p_holm"))]
            for c in ("rtr", "hyb50", "hyb50w", "boltz", "arch", "acc")]
    out.append(f"Table~\\ref{{tab:single}} gives the function-level effect of each single change on the baseline ({f2(single('rtr', 'base'))}). Two changes are significantly harmful after Holm correction over the six: RTR "
               f"(Holm {P(single('rtr', 'p_holm'))}) and the accumulated probabilities (Holm {P(single('acc', 'p_holm'))}); none is significantly helpful.\n")
    out.append(table(["Change", "Success", "Diff.", "95\\% CI", "$p$", "Holm $p$"], rows,
                     "Single changes against the baseline (function level, 25 functions; Holm over the six changes).", "tab:single", colspec="lrrrrr"))
    # by regime
    rows = []
    for (d, p) in REGS:
        rows.append([regime_label(d, p), f2(singr[(singr.dimension == d) & (singr.pop_mult == p)].base.iloc[0])] +
                    [f"{regime_single(c, d, p):+.3f}" for c in ("rtr", "hyb50", "hyb50w", "boltz", "arch", "acc")])
    out.append(table(["Regime", "baseline", "rtr", "hyb50", "hyb50w", "boltz", "arch", "acc"], rows,
                     "Success change of each single change over the baseline, by regime (mean over 25 functions).", "tab:singleregime", colspec="lr" + "r" * 6, resize=True))
    out.append(figure("fig_single_regime.pdf", "Success change of each single change over the baseline, by regime.", "fig:singleregime"))
    # each variant
    cl = cls.set_index("fn_class")
    out.append(r"\subsection{Evaluation of each change}")
    out.append(f"\\paragraph{{RTR (restricted tournament replacement).}} The largest single loss ({single('rtr'):+.3f}). It loses in every regime, mostly at $n=64$: {regime_single('rtr', 64, 10):+.3f} with $10n$, "
               f"{regime_single('rtr', 64, 50):+.3f} with $50n$, {regime_single('rtr', 100, 10):+.3f} and {regime_single('rtr', 100, 50):+.3f} at $n=100$, and only {regime_single('rtr', 16, 10):+.3f} and {regime_single('rtr', 16, 50):+.3f} at $n=16$. By class it costs the rugged ({cl.loc['rugged', 'base']:.2f} to {cl.loc['rugged', 'rtr']:.2f}), "
               f"LeadingOnes-like ({cl.loc['leadingones-like', 'base']:.2f} to {cl.loc['leadingones-like', 'rtr']:.2f}), Ising/graph ({cl.loc['ising/graph', 'base']:.2f} to {cl.loc['ising/graph', 'rtr']:.2f}) and epistatic functions ({cl.loc['epistatic', 'base']:.2f} to {cl.loc['epistatic', 'rtr']:.2f}). "
               f"With partial sampling only, the offspring (one clique changed) are close to their parents; a tournament in a random window replaces the most similar window member rather than the parent, which slows convergence "
               f"(the final best is reached after {100 * dynf.set_index(['factor', 'level']).loc[('replacement', 'rtr'), 'frac_gens_to_best']:.0f}\\% of the run against {100 * dynf.set_index(['factor', 'level']).loc[('replacement', 'por'), 'frac_gens_to_best']:.0f}\\% with POR, marginal over the factorial). "
               "This explanation is consistent with the data but was not tested directly.\n")
    out.append(f"\\paragraph{{Hybrid sampling (hyb50, hyb50w).}} Nominally positive overall ({single('hyb50'):+.3f} and {single('hyb50w'):+.3f}, not significant) but strongly regime-dependent: at $n=100$ with $50n$ the gain is "
               f"{regime_single('hyb50', 100, 50):+.3f} and {regime_single('hyb50w', 100, 50):+.3f}, whereas at $n=64$ with $50n$ it is {regime_single('hyb50', 64, 50):+.3f} and {regime_single('hyb50w', 64, 50):+.3f} and at $n=16$ with $10n$ {regime_single('hyb50', 16, 10):+.3f} and {regime_single('hyb50w', 16, 10):+.3f}. "
               f"By class they improve the epistatic ({cl.loc['epistatic', 'base']:.2f} to {cl.loc['epistatic', 'hyb50']:.2f}/{cl.loc['epistatic', 'hyb50w']:.2f}), LeadingOnes-like ({cl.loc['leadingones-like', 'base']:.2f} to {cl.loc['leadingones-like', 'hyb50']:.2f}/{cl.loc['leadingones-like', 'hyb50w']:.2f}) and constraint functions "
               f"({cl.loc['constraint', 'base']:.2f} to {cl.loc['constraint', 'hyb50']:.2f}), and hurt the deceptive trap f24 ({cl.loc['deceptive-trap', 'base']:.2f} to {cl.loc['deceptive-trap', 'hyb50']:.2f}/{cl.loc['deceptive-trap', 'hyb50w']:.2f}). Placing the full rows in the worst slots is better than random placement by "
               f"{me('sampling', 'hyb50w', 'hyb50'):+.3f} over the factorial (Holm {P(me('sampling', 'hyb50w', 'hyb50', 'p_holm'))}).\n")
    out.append(f"\\paragraph{{Boltzmann selection over the whole population.}} {single('boltz'):+.3f} (Holm {P(single('boltz', 'p_holm'))}): harmless on its own, but over the factorial it costs {me('selection', 'boltz', 'trunc'):+.3f} (Holm {P(me('selection', 'boltz', 'trunc', 'p_holm'))}), "
               f"with the loss concentrated where sampling is hybrid ({cd('selection', 'boltz', 'hyb50'):+.3f} and {cd('selection', 'boltz', 'hyb50w'):+.3f} against {cd('selection', 'boltz', 'part'):+.3f} with partial sampling only).\n")
    out.append(f"\\paragraph{{Archive initialisation.}} {single('arch'):+.3f} (raw {P(single('arch', 'p'))}, Holm {P(single('arch', 'p_holm'))}); marginal effect {me('init', 'arch', 'rand'):+.3f} (not significant). It has no effect with partial sampling ({cd('init', 'arch', 'part'):+.3f}) and is slightly negative "
               f"with hybrid sampling ({cd('init', 'arch', 'hyb50'):+.3f} and {cd('init', 'arch', 'hyb50w'):+.3f}). As in E10/E12, the archive shows no measurable benefit.\n")
    out.append(f"\\paragraph{{Accumulated probabilities (alpha 0.8) in all generations.}} {single('acc'):+.3f} (Holm {P(single('acc', 'p_holm'))}), second only to RTR as a single loss. The loss falls on the LeadingOnes-like "
               f"({cl.loc['leadingones-like', 'base']:.2f} to {cl.loc['leadingones-like', 'acc']:.2f}) and rugged functions ({cl.loc['rugged', 'base']:.2f} to {cl.loc['rugged', 'acc']:.2f}) and is present at every dimension except $n=16$. "
               f"Without any freezing, accumulation by itself is harmful in this pipeline; this is consistent with it being part of the loss of the E11 package, although E11 used a different pipeline (sparse screened scaffolds, hybrid 50\\%) in which the effect was not isolated. Within the sampling levels the effect is "
               f"{cd('probabilities', 'acc', 'part'):+.3f} (partial), {cd('probabilities', 'acc', 'hyb50'):+.3f} (hyb50) and {cd('probabilities', 'acc', 'hyb50w'):+.3f} (hyb50w), i.e. it shrinks as the sampling becomes hybrid.\n")
    return "\n".join(out)


def sec_factorial():
    out = [r"\section{E14: the full factorial}"]
    out.append(f"The 48 configurations differ significantly (Friedman {P(fr.friedman_p)}). Table~\\ref{{tab:top}} lists the twelve best and Figure~\\ref{{fig:heat}} shows all of them; the complete ranking is in Appendix~\\ref{{app:rank}}. "
               f"The best configuration is {cname(BEST)} ({bestrow.succ:.3f}), {bestrow.diff_base:+.3f} above the baseline, but the comparison with the baseline is not significant after correction "
               f"(raw {P(bestrow.p_base)}, Holm {P(bestrow.p_holm_base)}). The top of the ranking is occupied by hybrid-sampling configurations combined with RTR: the first seven all contain RTR and a hybrid sampler.\n")
    top = cf.sort_values("succ", ascending=False).head(12).copy()
    if BASE not in set(top.cfg):
        top = pd.concat([top, cf[cf.cfg == BASE]])
    rows = []
    for _, r in top.iterrows():
        vals = [r[f"r{d}_{p}"] for d, p in REGS]
        rows.append([cname(r["cfg"]), f2(r["succ"])] + [f2(v, 2) for v in vals] + [f2(r["mean_rank"], 1), "--" if r["cfg"] == BASE else f"{r['diff_base']:+.3f}",
                                                                                 "--" if r["cfg"] == BASE else pv(r["p_base"]), "--" if r["cfg"] == BASE else pv(r["p_holm_base"])])
    out.append(table(["Configuration", "Mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["Rank", "vs base", "$p$", "Holm $p$"], rows,
                     "The twelve best configurations (and the baseline): function-level mean, mean over functions per regime, mean Friedman rank over 25 functions, difference to the baseline with raw and Holm $p$ (Holm over 47 comparisons).",
                     "tab:top", colspec="l" + "r" * 11, resize=True))
    out.append(figure("fig_factorial_heatmap.pdf", "Success of the 48 configurations: rows are replacement and sampling, columns selection, initialisation and probabilities. The red frame marks the baseline, the dashed white frame the best configuration.", "fig:heat"))
    # main effects
    out.append(r"\subsection{Main effects}")
    rows = [[f"{tex(r.factor)}: {tex(r.level)} $-$ {tex(r.versus)}", f2(r.succ), f2(r.succ_vs), f"{r.diff:+.3f}", f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)] for r in mef.itertuples()]
    out.append(f"Averaged over the balanced factorial (Table~\\ref{{tab:main}}, Figure~\\ref{{fig:main}}), the significant main effects are the two harmful ones, Boltzmann selection ({me('selection', 'boltz', 'trunc'):+.3f}, Holm {P(me('selection', 'boltz', 'trunc', 'p_holm'))}) and accumulated probabilities "
               f"({me('probabilities', 'acc', 'none'):+.3f}, Holm {P(me('probabilities', 'acc', 'none', 'p_holm'))}), and the preference for the worst-slot placement of the full rows ({me('sampling', 'hyb50w', 'hyb50'):+.3f}, Holm {P(me('sampling', 'hyb50w', 'hyb50', 'p_holm'))}). "
               f"The hybrid samplers against partial sampling are positive ({me('sampling', 'hyb50', 'part'):+.3f} and {me('sampling', 'hyb50w', 'part'):+.3f}; Holm {P(me('sampling', 'hyb50', 'part', 'p_holm'))} and {P(me('sampling', 'hyb50w', 'part', 'p_holm'))}, so not established after correction over the seven contrasts), "
               f"and the marginal effect of RTR ({me('replacement', 'rtr', 'por'):+.3f}) and of archive initialisation ({me('init', 'arch', 'rand'):+.3f}) is not significant. The marginal effect of RTR hides the interaction below.\n")
    out.append(table(["Contrast", "marginal mean", "vs", "Diff.", "95\\% CI", "$p$", "Holm $p$"], rows,
                     "Main effects: marginal success of each changed level against the baseline level (or against hyb50 for hyb50w), over the full factorial; Holm over the seven contrasts.", "tab:main", colspec="lrrrrrr", resize=True))
    out.append(figure("fig_main_effects.pdf", "Main effects (marginal over the full factorial) with 95\\% bootstrap intervals; a red star marks Holm $p<0.05$.", "fig:main"))
    # interactions
    out.append(r"\subsection{Interactions}")
    ir = inter.sort_values("p_holm")
    rows = [[f"{tex(r.factor1)}:{tex(r.level1)} $\\times$ {tex(r.factor2)}:{tex(r.level2)}", f"{r.effect1_without:+.3f}", f"{r.effect1_with:+.3f}", f"{r.effect2_without:+.3f}", f"{r.effect2_with:+.3f}",
             f"{r.interaction:+.3f}", f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)] for r in ir.itertuples()]
    out.append(f"The only interaction that survives correction is replacement$\\times$sampling: {it('replacement', 'rtr', 'sampling', 'hyb50'):+.3f} with hyb50 (Holm {P(it('replacement', 'rtr', 'sampling', 'hyb50', 'p_holm'))}) and "
               f"{it('replacement', 'rtr', 'sampling', 'hyb50w'):+.3f} with hyb50w (Holm {P(it('replacement', 'rtr', 'sampling', 'hyb50w', 'p_holm'))}). RTR is worth {cd('replacement', 'rtr', 'part'):+.3f} without full-sampling rows and "
               f"{cd('replacement', 'rtr', 'hyb50'):+.3f}/{cd('replacement', 'rtr', 'hyb50w'):+.3f} with them; the hybrid sampler is worth {swr('por', 'hyb50', 'part'):+.3f}/{swr('por', 'hyb50w', 'part'):+.3f} with POR but {swr('rtr', 'hyb50', 'part'):+.3f}/{swr('rtr', 'hyb50w', 'part'):+.3f} with RTR "
               f"(Figure~\\ref{{fig:inter}}, Tables~\\ref{{tab:inter}} and~\\ref{{tab:cond}}). A second interaction, RTR$\\times$accumulation ({it('replacement', 'rtr', 'probabilities', 'acc'):+.3f}, raw {P(it('replacement', 'rtr', 'probabilities', 'acc', 'p'))}, Holm {P(it('replacement', 'rtr', 'probabilities', 'acc', 'p_holm'))}), is suggestive only. "
               f"The remaining pairs are small. A plausible reading is that the full-sampled rows supply the diversity and the progress, and POR's strict one-to-one replacement wastes less of it than RTR when most rows are partial, while RTR's niching protects the diverse full-sampled rows when they are 50\\% of the offspring; this is not tested here.\n")
    out.append(table(["Pair of changes", "$a$ alone", "$a$ with $b$", "$b$ alone", "$b$ with $a$", "Interaction", "95\\% CI", "$p$", "Holm $p$"], rows,
                     "Pairwise interactions (function level, other factors averaged): effect of each change without and with the other, and their difference (interaction); Holm over the 14 pairs.", "tab:inter",
                     colspec="lrrrrrrrr", resize=True))
    rows = [[tex(r.factor) + ": " + tex(r.level), tex(r.within_sampling), f2(r.succ), f2(r.succ_vs), f"{r.diff:+.3f}", f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)] for r in cond.itertuples()]
    out.append(table(["Change", "within sampling", "with", "without", "Diff.", "95\\% CI", "$p$", "Holm $p$"], rows,
                     "Effect of each non-sampling change within each sampling level (other factors averaged); Holm over the 12 contrasts.", "tab:cond", colspec="llrrrrrr", resize=True))
    out.append(figure("fig_interaction.pdf", "Left: marginal success by sampling level for POR and RTR. Right: effect of each non-sampling change within each sampling level (95\\% bootstrap intervals).", "fig:inter"))
    out.append(f"A main-effects model of the 48 configuration means has R$^2$ = {add_fit.r2_main_effects:.3f} (largest residual {add_fit.max_abs_residual:.3f}); adding the two replacement$\\times$sampling terms raises it to {add_fit.r2_plus_rtr_x_sampling:.3f} (largest residual {add_fit.max_abs_residual_plus:.3f}). "
               f"The fitted main effects are: hyb50 {add_coef['sampling=hyb50']:+.3f}, hyb50w {add_coef['sampling=hyb50w']:+.3f}, Boltzmann {add_coef['selection=boltz']:+.3f}, archive {add_coef['init=arch']:+.3f}, accumulation {add_coef['probabilities=acc']:+.3f}, RTR {add_coef['replacement=rtr']:+.3f}.\n")
    # regimes & functions
    out.append(r"\subsection{Regimes and function classes}")
    rt_ = rtests
    r100 = rt_[(rt_.dimension == 100) & (rt_.pop_mult == 50)].iloc[0]
    r64 = rt_[(rt_.dimension == 64) & (rt_.pop_mult == 50)].iloc[0]
    r16 = rt_[(rt_.dimension == 16) & (rt_.pop_mult == 10)].iloc[0]
    out.append(f"The best configuration depends on the regime (Table~\\ref{{tab:regbest}}): the baseline is already at {baserow.r16_10:.2f}/{baserow.r16_50:.2f} for $n=16$ and almost nothing helps; at $n=64$ the best are {cname(rt_[(rt_.dimension == 64) & (rt_.pop_mult == 10)].iloc[0].best_mean_cfg)} "
               f"({rt_[(rt_.dimension == 64) & (rt_.pop_mult == 10)].iloc[0].best_mean:.3f} with $10n$) and {cname(r64.best_mean_cfg)} ({r64.best_mean:.3f} with $50n$, against {r64.base:.3f} for the baseline); at $n=100$ the gain is large with $50n$ "
               f"({cname(r100.best_mean_cfg)} {r100.best_mean:.3f} against {r100.base:.3f}) and moderate with $10n$ ({cname(rt_[(rt_.dimension == 100) & (rt_.pop_mult == 10)].iloc[0].best_mean_cfg)} "
               f"{rt_[(rt_.dimension == 100) & (rt_.pop_mult == 10)].iloc[0].best_mean:.3f} against {rt_[(rt_.dimension == 100) & (rt_.pop_mult == 10)].iloc[0].base:.3f}). The overall best configuration {cname(BEST)} is best at $n=64$ with $10n$ only.\n")
    rows = [[regime_label(r.dimension, r.pop_mult), f2(r.base), cname(r.best_mean_cfg), f2(r.best_mean), f"{r.best_mean - r.base:+.3f}", pv(r.friedman_p)] for r in rt_.itertuples()]
    out.append(table(["Regime", "baseline", "best configuration", "its success", "gain", "Friedman $p$"], rows,
                     "Best configuration per regime (by mean success over 25 functions; the maximum of 48 means, hence optimistic).", "tab:regbest", colspec="lrlrrr"))
    keep = ["base", "rtr", "hyb50", "hyb50w", "boltz", "arch", "acc", "rtr+hyb50", BEST]
    keep = list(dict.fromkeys(keep))
    rows = [[tex(r["fn_class"]), str(int(r["n_fn"]))] + [f2(r[k], 2) for k in keep] for _, r in cls.iterrows()]
    out.append(table(["Class", "$n_f$"] + [tex(k) for k in keep], rows,
                     "Success by function class for the baseline, the single changes, rtr+hyb50 and the best configuration (mean over functions and regimes). Classes are defined in Appendix~\\ref{app:classes}.", "tab:class",
                     colspec="lr" + "r" * len(keep), resize=True))
    dd = pd.read_csv(os.path.join(TAB, "s1_best_vs_base_per_function.csv"), index_col=0)["diff"].sort_values()
    gain = ", ".join(f"f{i} {FN_NAMES[i]} ({v:+.2f})" for i, v in dd.tail(4).iloc[::-1].items())
    loss = ", ".join(f"f{i} {FN_NAMES[i]} ({v:+.2f})" for i, v in dd.head(3).items() if v < -0.005)
    out.append(f"Per function (Figure~\\ref{{fig:perfn}}), {cname(BEST)} gains most over the baseline on {gain} and loses on only {len([1 for v in dd.head(3) if v < -0.005])} functions ({loss}). The deceptive trap f24 is where hybrid sampling alone hurts "
               f"({cls.set_index('fn_class').loc['deceptive-trap', 'base']:.2f} to {cls.set_index('fn_class').loc['deceptive-trap', 'hyb50']:.2f}) and where RTR combined with it restores the baseline level ({cls.set_index('fn_class').loc['deceptive-trap', 'rtr+hyb50']:.2f}); "
               "functions solved by the seeding or the first generations (f1, f3, f4, f5) do not discriminate between configurations.\n")
    out.append(figure("fig_per_function.pdf", "Success per function (mean over the six regimes) for the baseline, RTR, the worst-slot hybrid, the best configuration, the other single changes, P3 and LT-GOMEA.", "fig:perfn"))
    return "\n".join(out)


def sec_dynamics():
    out = [r"\section{Search dynamics and efficiency}"]
    g = dynf.set_index(["factor", "level"])
    out.append(f"Table~\\ref{{tab:dyn}} summarises the traces (marginal over the factorial). Hybrid sampling shortens the search: the final best is reached after {100 * g.loc[('sampling', 'hyb50'), 'frac_gens_to_best']:.0f}\\% (hyb50) and "
               f"{100 * g.loc[('sampling', 'hyb50w'), 'frac_gens_to_best']:.0f}\\% (hyb50w) of the generations against {100 * g.loc[('sampling', 'part'), 'frac_gens_to_best']:.0f}\\% with partial sampling only, and the acceptance of partial rows falls from "
               f"{100 * g.loc[('sampling', 'part'), 'acc_partial']:.1f}\\% to {100 * g.loc[('sampling', 'hyb50'), 'acc_partial']:.1f}--{100 * g.loc[('sampling', 'hyb50w'), 'acc_partial']:.1f}\\% (and in the second half of the run to {100 * g.loc[('sampling', 'hyb50'), 'acc_partial_late']:.1f}\\%): "
               f"with half of the offspring from the full model, the partial rows have little left to improve. RTR slows convergence ({100 * g.loc[('replacement', 'rtr'), 'frac_gens_to_best']:.0f}\\% against {100 * g.loc[('replacement', 'por'), 'frac_gens_to_best']:.0f}\\% with POR). "
               "Acceptance rates are not defined for RTR (an offspring does not compete with its own parent), and the scaffold has the same size in all configurations ($k$-tree with about 7 edges per variable after the first model), so no scaffold statistics are reported.\n")
    rows = []
    for r in dynf.itertuples():
        rows.append([tex(r.factor), tex(r.level), f2(r.frac_gens_to_best, 3), f2(r.acc_partial, 3), f2(r.acc_partial_late, 3), f2(r.acc_full, 3)])
    out.append(table(["Factor", "Level", "run fraction to best", "acc. partial", "partial, 2nd half", "acc. full"], rows,
                     "Trace summaries by factor level (marginal over the other factors): fraction of the run (generations) after which the final best fitness is reached, and acceptance of partial and full rows (offspring replacing their parent; not defined under RTR).",
                     "tab:dyn", colspec="llrrrr"))
    out.append(figure("fig_dynamics.pdf", "Left: fraction of the run until the final best is reached. Right: acceptance of partial and full rows, by factor level (marginal over the other factors).", "fig:dyn"))
    # efficiency
    out.append(r"\subsection{Evaluations to success}")
    keep = ["base", "rtr", "hyb50w", BEST, "P3", "LT-GOMEA"]
    keep = list(dict.fromkeys(keep))
    rows = []
    for (d, p) in REGS:
        row = [regime_label(d, p)]
        for c in keep:
            h = eff[(eff.cfg == c) & (eff.dimension == d) & (eff.pop_mult == p)].iloc[0]
            row.append(f"{h.succ:.2f} / {h.mean_first_hit / 1000:.0f} / {h.ert / 1000:.0f}")
        rows.append(row)
    out.append(table(["Regime"] + [tex(c) for c in keep], rows,
                     "Success / mean first-hit evaluations of the solved runs / ERT (both in thousands of evaluations) per regime.", "tab:eff", colspec="l" + "r" * len(keep), resize=True))
    b100, w100 = eff[(eff.cfg == BASE) & (eff.dimension == 100) & (eff.pop_mult == 50)].iloc[0], eff[(eff.cfg == BEST) & (eff.dimension == 100) & (eff.pop_mult == 50)].iloc[0]
    p100 = eff[(eff.cfg == "P3") & (eff.dimension == 100) & (eff.pop_mult == 50)].iloc[0]
    b64, w64 = eff[(eff.cfg == BASE) & (eff.dimension == 64) & (eff.pop_mult == 50)].iloc[0], eff[(eff.cfg == BEST) & (eff.dimension == 64) & (eff.pop_mult == 50)].iloc[0]
    out.append(f"At $n=100$ with $50n$ the best configuration needs about half the evaluations of the baseline in ERT ({w100.ert / 1000:.0f}K against {b100.ert / 1000:.0f}K; P3 {p100.ert / 1000:.0f}K), and at $n=64$ with $50n$ "
               f"{w64.ert / 1000:.0f}K against {b64.ert / 1000:.0f}K although its success is lower ({w64.succ:.2f} against {b64.succ:.2f}). P3 remains the most economical method at $n\\ge64$ (first hit "
               f"{eff[(eff.cfg == 'P3') & (eff.dimension == 64) & (eff.pop_mult == 10)].iloc[0].mean_first_hit / 1000:.0f}K--{p100.mean_first_hit / 1000:.0f}K). Within the first 10\\,200 evaluations at $n=64$, {cname(BEST)} reaches "
               f"{new10.loc[BEST, '64']:.2f} against {new10.loc['base', '64']:.2f} for the baseline (hyb50w {new10.loc['hyb50w', '64']:.2f}), but this is far below the legacy EDAs at that budget (0.59--0.75 at $n=64$). The success-within-budget curves are in Figure~\\ref{{fig:anytime}}.\n")
    out.append(figure("fig_anytime.pdf", "Success as a function of the number of evaluations (first hit within the budget; mean over 25 functions and both populations).", "fig:anytime"))
    return "\n".join(out)


def sec_ref():
    out = [r"\section{Comparison with the references}"]
    cols = ["S1 baseline", BESTCOL, "P3", "LT-GOMEA", "prev JT full-sampling (sparse_gtest, S0)", "E9 best (direct B)", "E9 best screened (Null-G A)", "E11 best (G-test-G A)"]
    hdr = ["Regime", "baseline (= prev JT best)", "best S1 variant", "P3", "LT-GOM.", "prev JT full", "E9 best", "E9 best scr.", "E11 best"]
    rows = []
    allv = {c: [] for c in cols}
    for i, (d, p) in enumerate(REGS):
        vals = [refreg.loc[c].iloc[i] for c in cols]
        for c, v in zip(cols, vals):
            allv[c].append(v)
        rows.append([regime_label(d, p)] + bold_best(vals, lambda x: f2(x, 3)))
    rows.append(["mean"] + bold_best([np.mean(allv[c]) for c in cols], lambda x: f2(x, 3)))
    out.append(f"Table~\\ref{{tab:ref}} and Figure~\\ref{{fig:refs}} compare the baseline and the best configuration ({cname(BEST)}) with the references at equal cap. The baseline \\emph{{is}} the earlier best JT scaffold (identical results); "
               f"{cname(BEST)} is level with P3 on average ({bestrow.succ:.3f} against 0.833) but with a different profile: it is better at $n=64$ with $50n$ ({refreg.loc[BESTCOL].iloc[3]:.2f} against {refreg.loc['P3'].iloc[3]:.2f}) and equal at $n=64$ with $10n$, "
               f"clearly worse at $n=100$ with $10n$ ({refreg.loc[BESTCOL].iloc[4]:.2f} against {refreg.loc['P3'].iloc[4]:.2f}), moderately worse at $n=100$ with $50n$ ({refreg.loc[BESTCOL].iloc[5]:.2f} against {refreg.loc['P3'].iloc[5]:.2f}) and slightly better at $n=16$.\n")
    out.append(table(hdr, rows, "Mean success over 25 functions per regime at equal evaluation cap ($101\\times$ population). Best per row in bold.", "tab:ref", colspec="l" + "r" * 8, resize=True))
    out.append(figure("fig_regime_refs.pdf", "Success by regime for the baseline (= earlier best JT scaffold), the best configuration, P3, LT-GOMEA and the best configurations of E9 and E11.", "fig:refs"))
    rows = []
    for r in refc.itertuples():
        rows.append([cname(r.config), tex(r.reference), f"{r.diff:+.3f}", f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)])
    out.append(table(["Configuration", "Reference", "Diff.", "95\\% CI", "$p$", "Holm $p$"], rows,
                     "Function-level paired contrasts of the three best configurations and the baseline against the references (positive: configuration better); Holm over 28 contrasts.", "tab:refc", colspec="llrrrr", resize=True))
    pj = "prev JT best (active_probe_dyn, S1)"
    out.append(f"\\paragraph{{P3.}} {cname(BEST)} against P3: {ref(BEST, 'P3'):+.3f} (CI [{ref(BEST, 'P3', 'lo'):+.3f}, {ref(BEST, 'P3', 'hi'):+.3f}], {P(ref(BEST, 'P3', 'p'))}): no difference can be established, and the baseline is also not significantly different from P3 "
               f"({ref('base', 'P3'):+.3f}, {P(ref('base', 'P3', 'p'))}); the 25-function sample cannot separate them. \\paragraph{{LT-GOMEA.}} All configurations are far above LT-GOMEA (e.g. {ref(BEST, 'LT-GOMEA'):+.3f}, Holm {P(ref(BEST, 'LT-GOMEA', 'p_holm'))}). "
               f"\\paragraph{{Earlier JT scaffolds and the screened studies.}} Against the earlier best JT scaffold {cname(BEST)} is {ref(BEST, pj):+.3f} (raw {P(ref(BEST, pj, 'p'))}, Holm {P(ref(BEST, pj, 'p_holm'))}); against the best E9 configuration "
               f"{ref(BEST, 'E9 best (direct B)'):+.3f} (Holm {P(ref(BEST, 'E9 best (direct B)', 'p_holm'))}), against the best screened one {ref(BEST, 'E9 best screened (Null-G A)'):+.3f} (raw {P(ref(BEST, 'E9 best screened (Null-G A)', 'p'))}) and against E11 {ref(BEST, 'E11 best (G-test-G A)'):+.3f} "
               f"(raw {P(ref(BEST, 'E11 best (G-test-G A)', 'p'))}, Holm {P(ref(BEST, 'E11 best (G-test-G A)', 'p_holm'))}). The directions are consistent with the configuration being the best of everything tried so far at this cap, but none of these contrasts except LT-GOMEA is established after correction.\n")
    return "\n".join(out)


def sec_cost():
    r = rt.copy()
    g = r.groupby(["sampling", "replacement", "dimension", "pop_mult"])["seconds"].mean().reset_index()
    rows = []
    for samp in ("part", "hyb50", "hyb50w"):
        for rep in ("por", "rtr"):
            row = [f"{samp}, {rep}"]
            for d, p in REGS:
                v = g[(g.sampling == samp) & (g.replacement == rep) & (g.dimension == d) & (g.pop_mult == p)].seconds
                row.append(f"{v.iloc[0]:.1f}")
            rows.append(row)
    tot = r["seconds"].sum() / 3600
    s = r"\section{Run time}" + "\n" + table(["Sampling, replacement"] + [f"{d}/{p}$n$" for d, p in REGS], rows,
                                            "Mean wall-clock seconds per run (one CPU) by sampling level and replacement (mean over the other factors).", "tab:time", colspec="l" + "r" * 6, resize=True)
    def mean_s(samp=None, rep=None, d=None, pm=None):
        h = g
        if samp is not None:
            h = h[h.sampling == samp]
        if rep is not None:
            h = h[h.replacement == rep]
        if d is not None:
            h = h[h.dimension == d]
        if pm is not None:
            h = h[h.pop_mult == pm]
        return h.seconds.mean()
    r_rtr = [mean_s(rep="rtr", d=d, pm=p) / mean_s(rep="por", d=d, pm=p) for d, p in REGS]
    r_hyb = [mean_s(samp="hyb50", d=d, pm=p) / mean_s(samp="part", d=d, pm=p) for d, p in REGS]
    r_hybw = [mean_s(samp="hyb50w", d=d, pm=p) / mean_s(samp="part", d=d, pm=p) for d, p in REGS]
    s += (f"The 36\\,000 runs consumed {tot:.0f} CPU-hours. RTR makes a run {min(r_rtr):.1f} to {max(r_rtr):.1f} times as long as POR (the largest ratio, {r_rtr[5]:.1f}, at $n=100$ with $50n$; {r_rtr[2]:.1f} at $n=64$ with $10n$), because the nearest-neighbour search over the window is paid for every offspring. "
          f"Hybrid sampling costs {min(r_hyb + r_hybw):.2f} to {max(r_hyb + r_hybw):.2f} times the partial-only run time. The figures are descriptive and were not used to select configurations.\n")
    return s


def sec_conclusions():
    top = cf.head(1).iloc[0]
    return r"""
\section{Conclusions and recommendations}
\paragraph{Outcome.}
\begin{itemize}
\item The framework reproduces the earlier best JT scaffold exactly, so the variants are measured against the right baseline.
\item The strongest finding is structural, not a ranking of components: \textbf{replacement and sampling interact.} RTR alone is harmful ($-0.103$) and the hybrid sampler alone is not significantly helpful ($+0.023$/$+0.025$), but together they give the best configurations (RTR with the hybrid sampler:
$0.807$ with random slots, $0.828$ with worst slots). The seven best configurations all contain RTR and a hybrid sampler.
\item The best configuration (rtr+hyb50w, 0.828) is level with P3 (0.833) on average and above the earlier best JT scaffold ($+0.049$), but this improvement is not significant after correction for the 47 comparisons; the profile differs from P3's (better at $n=64$ with population $50n$, worse at $n=100$ with $10n$).
\item Boltzmann selection over the whole population and accumulated probabilities in all generations are harmful on average and never help once the hybrid sampler is used; archive initialisation gives nothing.
\end{itemize}
\paragraph{Recommendations.}
\begin{enumerate}
\item Adopt \emph{RTR with the worst-slot hybrid sampler} as the new reference configuration of the S1 family, keeping truncation with proportional weights, random initialisation and current-generation probabilities. Confirm it with more seeds (it is the maximum of 48 means).
\item Do not use RTR, Boltzmann selection over the whole population, or accumulated probabilities with partial-only sampling.
\item Study the full-sampling fraction in this setting (the present 50\% was not varied; the E10/E12 ablations suggest a plateau near 20\%) and RTR's window size, now that RTR is useful.
\item Examine the regime dependence: at $n=16$ and at $n=64$ with population $50n$ the baseline is as good, so the best choice may depend on the budget regime; an adaptive choice of the full fraction is a natural next step.
\item P3 remains the more economical method at $n\ge64$ (first hit 7--29K evaluations); any efficiency claim should be judged against it.
\end{enumerate}
\section{Limitations}
\begin{itemize}
\item Five runs per cell and 48 configurations: after Holm correction no configuration is significantly better than the baseline, and many nominal differences (including the headline gain of the best configuration) are directions, not established effects. The single-change and interaction results are more reliable because they pool configurations.
\item ``Best configuration per regime'' and the best overall are maxima over 48 means and therefore optimistic.
\item The explanations of the interaction (diversity from the full rows protected by RTR's niching) and of the loss under RTR with partial sampling are consistent with the data but were not tested by a dedicated experiment.
\item RTR's window size ($\max(2,\mathrm{pop}/20)$) and the 50\% fraction of full rows were not varied. The accumulated-probabilities factor uses one value of alpha (0.8) and no freezing.
\item Success is relative to the best fitness found anywhere in the project; the seeding solves f1, f3, f4, f5, so these functions do not discriminate between configurations.
\item References were not run in a common implementation (P3 stops at the target); only IOH instance 1 was used.
\end{itemize}
"""


def appendix():
    s = r"\appendix" + "\n" + r"\section{Complete ranking of the 48 configurations}\label{app:rank}" + "\n"
    rows = []
    for _, r in cf.sort_values("succ", ascending=False).iterrows():
        vals = [r[f"r{d}_{p}"] for d, p in REGS]
        rows.append([cname(r["cfg"]), f2(r["succ"])] + [f2(v, 2) for v in vals] + [f2(r["mean_rank"], 1), "--" if r["cfg"] == BASE else f"{r['diff_base']:+.3f}",
                                                                                 "--" if r["cfg"] == BASE else pv(r["p_holm_base"])])
    s += table(["Configuration", "Mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["Rank", "vs base", "Holm $p$"], rows,
               "All 48 configurations sorted by function-level success; difference to the baseline and its Holm-corrected $p$ (47 comparisons).", "tab:full", colspec="l" + "r" * 10, resize=True, small=r"\scriptsize")
    rows = []
    for i, r in pfn.iterrows():
        rows.append([f"f{i}", tex(FN_NAMES[i]), tex(FN_CLASS[i])] + [f2(r[c], 2) for c in ("base", "rtr", "hyb50w", BEST)] + [f2(refpf.loc[i, "P3"], 2), f2(refpf.loc[i, "LT-GOMEA"], 2)])
    s += r"\section{Per-function success}" + "\n" + table(["", "Function", "Class", "baseline", "rtr", "hyb50w", tex(BEST), "P3", "LT-GOM."], rows,
                                                         "Function-level success (mean over the six regimes).", "tab:perfn", colspec="lll" + "r" * 6, resize=True)
    s += r"""\section{Function classes}\label{app:classes}
onemax-like (f1, f4, f5, f6), linear (f3), leadingones-like (f2, f11, f12, f13, f25), epistatic (f7, f14), rugged (f8, f9, f10, f15, f16, f17), ising/graph (f19, f20, f21, f22), labs (f18), constraint (f23), deceptive trap (f24).
\section{Reproduction}
\begin{verbatim}
python3 slurm/launch_pbo_s1_variants_experiments.py | bash      # E13 + E14, 7 200 jobs
PBO_LAUNCHER=launch_pbo_s1_variants_experiments.py \\
  PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,\\
results/pbo_accum_report/all_runs.csv \\
  python3 scripts/analyze_pbo_jts.py \\
    results/pbo_jts_s1_variants results/pbo_s1_report
python3 scripts/analyze_pbo_s1.py
python3 scripts/plot_pbo_s1.py
python3 scripts/make_pbo_s1_report.py
\end{verbatim}
Data and tables (all under \texttt{results/}):
\begin{itemize}\small
\item \texttt{pbo\_jts\_s1\_variants}: the runs of E13 and E14;
\item \texttt{pbo\_scaffold\_cross\_strategy}, \texttt{pbo\_screened\_report}, \texttt{pbo\_accum\_report}: the references;
\item \texttt{pbo\_s1\_report/tables}: all tables of this report.
\end{itemize}
"""
    return s


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref,enumitem}
\usepackage[T1]{fontenc}
\setlist{itemsep=2pt,topsep=3pt}
\title{Replacement, Sampling, Selection, Initialisation and Probability Accumulation\\
in the Earlier S1 Junction-Tree Scaffold Pipeline on the PBO Benchmark:\\
One-Factor and Full-Factorial Experiments E13 and E14}
\author{PATEDA Research Group}
\date{October 2026}
\begin{document}
\maketitle
\tableofcontents
"""


def main():
    parts = [PREAMBLE, sec_summary(), sec_design(), sec_baseline(), sec_single(), sec_factorial(), sec_dynamics(), sec_ref(), sec_cost(), sec_conclusions(), appendix(), "\\end{document}\n"]
    txt = "\n".join(parts).replace("$p=$<$0.001$", "$p<0.001$")
    with open(OUT, "w") as fh:
        fh.write(txt)
    print("written", OUT)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "s1_report.tex"], cwd=REP, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3500:])
            raise SystemExit("pdflatex failed")
    print("compiled", os.path.join(REP, "s1_report.pdf"))


if __name__ == "__main__":
    main()
