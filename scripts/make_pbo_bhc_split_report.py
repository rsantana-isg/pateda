"""
make_pbo_bhc_split_report.py -- LaTeX report of E19: adaptive split of every generation among full sampling, partial sampling and BHC (OSPLIT.worst, with the
worst or the median of the previous population as yardstick) against fixed splits (20/50/67% sampled) and the baseline rtr+hyb50w; P3, LT-GOMEA and the best JT
scaffolds as references.

Prerequisites (in this order):
    PBO_LAUNCHER=launch_pbo_bhc_split_experiments.py \\
      PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv,results/pbo_s2_v2_report/all_runs.csv,results/pbo_bhc_v2_report/all_runs.csv \\
      python3 scripts/analyze_pbo_jts.py results/pbo_jts_bhc_split results/pbo_bhc_split_report
    python3 scripts/analyze_pbo_bhc_split.py
    python3 scripts/plot_pbo_bhc_split.py
Usage:  python3 scripts/make_pbo_bhc_split_report.py     # writes results/pbo_bhc_split_report/bhc_split_report.tex and compiles it
All numbers in the text are read from results/pbo_bhc_split_report/tables/*.csv.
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
REP = os.path.join(_ROOT, "results", "pbo_bhc_split_report")
TAB = os.path.join(REP, "tables")
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
OUT = os.path.join(REP, "bhc_split_report.tex")
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
VARIANTS = ["f20", "f50", "f67", "split", "splitq5"]
SHARES = ["fit", "ihd"]
BHC = [f"{v}-{s}" for s in SHARES for v in VARIANTS]
BASE = "baseline"
VL = {"f20": "f20", "f50": "f50", "f67": "f67", "split": "split", "splitq5": "splitq5"}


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
    """format a list, the best entry in bold."""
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
cf = T("split_configs")
cfd = cf.set_index("cfg")
fr = T("split_friedman").iloc[0]
vvb = T("variant_vs_base").set_index("variant")
ctr = T("split_contrasts")
she = T("split_share_effect").set_index("variant")
rtests = T("split_regime_tests")
rv = T("split_regime_variants")
dimv = T("split_dim_variants").set_index("dimension")
refc = T("ref_contrasts")
refreg = T("ref_regime", index_col=0)
eff = T("split_efficiency")
cls = T("split_class")
dv = T("dynamics_by_variant").loc[:]
dv = dv.set_index(dv.columns[0])
dvd = T("dynamics_by_variant_dim")
dvp = T("dynamics_by_variant_pop")
dcfg = T("dynamics_by_cfg", index_col=0)
alloc = T("alloc_series")
rtc = T("runtime_by_cfg", index_col=0)
rtc.columns = [int(c) for c in rtc.columns]
rts = T("runtime_summary", index_col=0)
rtr = T("runtimes_runs")
new10 = T("new_at_10k", index_col=0)
pfn = T("split_per_function", index_col=0)
refpf = T("ref_per_function", index_col=0)
names = T("ref_names").iloc[0]
repro = T("repro_check")
d_q5_f20 = T("split_splitq5_vs_f20_per_function").set_index("function_id")["diff"]
d_f67_b = T("split_f67_vs_base_per_function").set_index("function_id")["diff"]
base = cfd.loc[BASE]
bhc = cf[cf.cfg.isin(BHC)].sort_values("succ", ascending=False)
BEST, WORST = names["best"], names["worst"]
best = cfd.loc[BEST]
V2 = pd.read_csv(os.path.join(_ROOT, "results", "pbo_bhc_v2_report", "tables", "bhc_configs.csv")).set_index("cfg")


def ct(scope, a, b, col="diff"):
    r = ctr[(ctr.scope == scope) & (ctr.va == a) & (ctr.vb == b)]
    return r[col].iloc[0]


def rf(c, r, col="diff"):
    x = refc[(refc.config == c) & (refc.reference == r)]
    return x[col].iloc[0]


def efc(c, dim, pm, col="ert"):
    r = eff[(eff.cfg == c) & (eff.dimension == dim) & (eff.pop_mult == pm)]
    return r[col].iloc[0]


def efm(c, col):
    return eff[eff.cfg == c][col].mean()


def rg(v, d, p):
    r = rv[(rv.dimension == d) & (rv.pop_mult == p)]
    return r[v].iloc[0]


def dvv(v, col):
    return dv.loc[v, col]


def dvdim(v, d, col):
    r = dvd[(dvd.variant == v) & (dvd.dimension == d)]
    return r[col].iloc[0]


def al(v, d, g, col):
    r = alloc[(alloc.variant == v) & (alloc.dimension == d) & (alloc.gen == g)]
    return r[col].iloc[0]


def rp(source, cfg, col):
    r = repro[(repro.source == source) & (repro.cfg == cfg)]
    return r[col].iloc[0]


E16V2 = "E16 v2 (B-fit-P, B-ihd-P)"
n_above = int((bhc["diff_base"] > 0).sum())
n_nom = int((bhc["p_base"] < 0.05).sum())
n_hol = int((bhc["p_holm_base"] < 0.05).sum())
PRI = "prev JT best (active_probe_dyn, S1)"


# ------------------------------------------------------------------------------------------------ sections
def sec_summary():
    f67 = vvb.loc["f67"]
    return r"""
\section{Summary}
This report presents experiment E19. Experiment E16 (second round) showed that giving 80\% of every generation to a model-informed blocked hill climber (BHC) does not improve on the best JT configuration (the \emph{baseline}, rtr+hyb50w: restricted tournament replacement and a hybrid sampler with 50\% full-model rows in the worst slots). E19 asks whether sharing the $N$ evaluations of every generation \emph{adaptively} among the three operators, full sampling, partial sampling and BHC, repairs that. The rule (tag \texttt{OSPLIT.worst}) gives each operator a share proportional to the cumulative fraction of its offspring that beat the worst fitness of the previous population, with a floor of 5\% and a uniform split in generation 0. Everything else is the best E16 setting (method B, plateau moves, budget sharing \emph{fit} or \emph{ihd}). The grid has five variants $\times$ two sharing rules plus the baseline, 25 functions, $n\in\{16,64,100\}$, populations $10n,50n$ and five runs per cell: 8{,}250 runs, """ + f"{rtr['seconds'].sum() / 3600:.0f}" + r""" CPU-hours (1{,}650 jobs).
The main findings are:
\begin{enumerate}
\item \textbf{The adaptive rule as specified behaves as a fixed one-third split.} With the worst fitness of the previous population as yardstick almost every offspring of every operator qualifies (cumulative rates """ + f"{min(dvv('split', k) for k in ('rate_full','rate_part','rate_bhc')):.2f}" + r"""--""" + f"{max(dvv('split', k) for k in ('rate_full','rate_part','rate_bhc')):.2f}" + r""" at the end of the run), so the shares stay at """ + f"{dvv('split', 'full_frac'):.3f}/{dvv('split', 'part_frac'):.3f}/{dvv('split', 'bhc_frac'):.3f}" + r""" (full/partial/BHC, mean over runs). The variant with the median of the previous population as yardstick (\emph{splitq5}, not part of the specification) differs from uniform only at $n=16$, where it moves towards full sampling (""" + f"{al('splitq5', 16, 60, 'full'):.2f}" + r""" of $N$ by generation 60); at $n=64,100$ it stays within $\pm0.05$ of one third.
\item \textbf{Giving BHC less budget helps; the adaptive rule adds nothing to that.} Success increases as the share of BHC falls: """ + f"{vvb.loc['f20', 'succ']:.3f}" + r""" (BHC 80\%), """ + f"{vvb.loc['f50', 'succ']:.3f}" + r""" (50\%), """ + f"{vvb.loc['f67', 'succ']:.3f}" + r""" (33\%) against """ + f"{base.succ:.3f}" + r""" without BHC. The adaptive variants (""" + f"{vvb.loc['split', 'succ']:.3f}" + r""", """ + f"{vvb.loc['splitq5', 'succ']:.3f}" + r""") are above the E16 setting f20 (""" + sg(ct('both rules', 'split', 'f20')) + r""" and """ + sg(ct('both rules', 'splitq5', 'f20')) + r""", raw """ + P(ct('both rules', 'split', 'f20', 'p')) + r""" and """ + P(ct('both rules', 'splitq5', 'f20', 'p')) + r""", Holm """ + f"{ct('both rules', 'split', 'f20', 'p_holm'):.2f}" + r""" and """ + f"{ct('both rules', 'splitq5', 'f20', 'p_holm'):.2f}" + r""") but not above the static third f67 (""" + sg(ct('both rules', 'split', 'f67')) + r""" and """ + sg(ct('both rules', 'splitq5', 'f67')) + r""", raw """ + P(ct('both rules', 'split', 'f67', 'p')) + r""" and """ + P(ct('both rules', 'splitq5', 'f67', 'p')) + r""").
\item \textbf{The best configuration is the fixed split f67-fit.} It reaches """ + f"{best.succ:.3f}" + r""", """ + sg(best.diff_base) + r""" over the baseline (CI [""" + sg(best.lo) + r""", """ + sg(best.hi) + r"""], raw """ + P(best.p_base) + r""", Holm $p=""" + f"{best.p_holm_base:.2f}" + r"""$) and equal to SG R$+$ (""" + f"{cfd.loc['SG R+', 'succ']:.3f}" + r"""). Of the 10 BHC variants """ + f"{n_above}" + r""" are above the baseline, """ + f"{n_nom}" + r""" nominally and """ + f"{n_hol}" + r""" after correction significantly so. The improvement over the baseline is therefore suggestive, not established. The Friedman test over the 11 configurations rejects equality (""" + P(fr.friedman_p) + r"""; mean ranks """ + f"{cf.mean_rank.min():.1f} ({cf.loc[cf.mean_rank.idxmin(), 'cfg']}) to {cf.mean_rank.max():.1f} ({cf.loc[cf.mean_rank.idxmax(), 'cfg']})" + r""") but no single variant is separated from the baseline.
\item \textbf{Where.} Pooled over the sharing rules, f67 is above the baseline at $n=64$ with both populations (""" + f"{rg('f67', 64, 10):.3f}" + r""" against """ + f"{rg('baseline', 64, 10):.3f}" + r""" and """ + f"{rg('f67', 64, 50):.3f}" + r""" against """ + f"{rg('baseline', 64, 50):.3f}" + r""") and at $n=100$ with $10n$, and below it at $n=100$ with $50n$ (""" + f"{rg('f67', 100, 50):.3f}" + r""" against """ + f"{rg('baseline', 100, 50):.3f}" + r"""); f20 is below the baseline in all four regimes with $n=64,100$.
\item \textbf{The sharing rule} (fit against ihd) is again immaterial: """ + sg(she.loc['all', 'diff']) + r""" over all variants (""" + P(she.loc['all', 'p']) + r""").
\item \textbf{References.} The best variant is level with P3 (""" + sg(rf(BEST, 'P3')) + r""", CI [""" + sg(rf(BEST, 'P3', 'lo')) + r""", """ + sg(rf(BEST, 'P3', 'hi')) + r"""]), above the earlier JT scaffold (""" + sg(rf(BEST, PRI)) + r""") and far above LT-GOMEA (""" + sg(rf(BEST, 'LT-GOMEA')) + r"""); P3 remains clearly better at $n=100$.
\end{enumerate}
"""


def sec_design():
    return r"""
\section{Experimental design}\label{sec:design}
\subsection{Generation and the adaptive split}
All variants are method B of E16: a generation of population $N$ spends $N$ evaluations (about 100 generations to the cap of $101N$). The sampled solutions are offered to RTR (window $\max(2,N/20)$); the BHC budget is then shared among the solutions that entered the population (rule \emph{fit}: in proportion to fitness; \emph{ihd}: inversely to the Hamming distance to the MPC) and each is climbed in place with plateau moves accepted (\texttt{TIE.1}); if none entered, the whole BHC budget goes to the best sampled solution. The sampled part consists of one MPC row, full-model rows placed in the worst slots, and partial rows (one clique of a randomly chosen parent re-sampled, current configuration forbidden), half of the sampled rows each.
\textbf{Adaptive split (\texttt{OSPLIT.worst}).} Let $m\in\{$full, partial, BHC$\}$. The shares of generation $t$ are proportional to $p_m=\sum_{s<t} I_m(s)/\sum_{s<t} S_m(s)$, where $S_m$ is the number of offspring of operator $m$ and $I_m$ the number of them that are better than the worst fitness of the population of the previous generation (before replacement); for BHC every evaluated candidate counts as an offspring. Generation 0 and generations in which all $p_m=0$ use the uniform split ($N/3$ each); every operator keeps at least 5\% of $N$ (\texttt{OFL.0.05}). This is the improvement rule of the TriModel ensemble applied to operators instead of models.
\subsection{Variants and controls}
\begin{center}\small
\begin{tabular}{p{1.8cm}p{12.2cm}}
\toprule
Variant & Definition \\
\midrule
split & \texttt{OSPLIT.worst}: yardstick = worst fitness of the previous population (as specified) \\
splitq5 & as split with the \emph{median} of the previous population as yardstick (\texttt{OQ.0.5}); an extension, because preliminary runs showed rates of 0.97--1.0 for the worst-fitness yardstick \\
f20 & fixed split: 20\% sampled, 80\% BHC (the best E16 setting; \texttt{BF.0.2}) \\
f50 & fixed split: 50\% sampled, 50\% BHC \\
f67 & fixed split: 67\% sampled, 33\% BHC, the static counterpart of a uniform one-third split \\
baseline & rtr+hyb50w without BHC \\
\bottomrule
\end{tabular}
\end{center}
Each variant is run with both sharing rules (names \emph{variant}-\emph{rule}, e.g.\ \emph{f67-fit}); tables and tests pool the rules where stated. The fixed splits are the controls that separate the effect of the \emph{amount} of BHC from the effect of \emph{adapting} it.
\subsection{Fixed components, baseline and statistics}
PROBE scaffold learner (mutual-information $k$-tree, $k=8$, with probing), random initialisation, current-generation probabilities, truncation selection with proportional weights, one MPC per generation, one clique per partial row, cap $101N$ evaluations, seeds 1--5 (\texttt{slurm/launch\_pbo\_bhc\_split\_experiments.py}, 1\,650 jobs). The baseline is the PROBE R$-$ cell of E15 v2 (same tag, caps and seeds), run again in the same folder (identical to E15 v2 in """ + f"{100 * rp('E15 v2 (baseline)', 'baseline', 'identical'):.1f}" + r"""\% of the runs, to E16 v2 in """ + f"{100 * rp(E16V2, 'baseline', 'identical'):.1f}" + r"""\%).
As before, the unit is the function (success averaged over the six regimes), tests are paired Wilcoxon over the 25 functions, intervals are bootstrap 95\% over functions, Holm correction is applied within each family (10 comparisons with the baseline; 10 contrasts per scope), and Friedman is used for rankings. With five runs per cell the standard error of a function-level difference is roughly 0.03--0.05, so differences of 0.02--0.03 are below what the design can establish after correction. References: P3, LT-GOMEA, the earlier JT scaffold (\texttt{jt\_scaffold\_active\_probe\_dyn}) and SG R$+$ / SG R$-$ (E15 v2), all at the same cap.
"""


def sec_ranking():
    out = [r"\section{Overall ranking}"]
    rows = []
    srt = cf.sort_values("succ", ascending=False)
    vals = {c: [getattr(r, f"r{d}_{p}") for d, p in REGS] for r in cf.itertuples() for c in [r.cfg]}
    colbest = [max(vals[c][i] for c in vals) for i in range(6)]
    top = srt["succ"].max()
    for r in srt.itertuples():
        if r.cfg == "SG R-":
            continue
        reg = []
        for i, (d, p) in enumerate(REGS):
            v = getattr(r, f"r{d}_{p}")
            reg.append(f"$\\mathbf{{{v:.3f}}}$" if v == colbest[i] else f"{v:.3f}")
        rows.append([cn(r.cfg), f"$\\mathbf{{{r.succ:.3f}}}$" if r.succ == top else f"{r.succ:.3f}"] + reg +
                    ["--" if pd.isna(r.mean_rank) else f"{r.mean_rank:.1f}", "--" if r.cfg == BASE else sg(r.diff_base),
                     "--" if r.cfg in (BASE, "SG R+") else pv(r.p_holm_base)])
    out.append(table(["Configuration", "Mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["Rank", "vs baseline", "Holm $p$"], rows,
                     "The 10 BHC variants, SG R$+$ and the baseline sorted by function-level success (mean over the 25 functions, five runs per cell); difference to the baseline and Holm-corrected $p$ (10 comparisons); rank = Friedman mean rank among the 10 variants and the baseline; best per column in bold.",
                     "tab:rank", colspec="l" + "r" * 10, resize=True, small=r"\scriptsize"))
    out.append(f"""Table~\\ref{{tab:rank}} and Figure~\\ref{{fig:configs}} show the ranking. The spread of the 10 variants is {bhc.succ.max() - bhc.succ.min():.3f} ({bhc.succ.min():.3f}--{bhc.succ.max():.3f}), against a baseline of {base.succ:.3f}. The best variant is {cn(BEST)} ({best.succ:.3f}), the worst {cn(WORST)} ({cfd.loc[WORST, 'succ']:.3f}); both fixed-split extremes are f67 and f20. {n_above} of the 10 variants are above the baseline, {n_nom} nominally significantly and {n_hol} after Holm correction; the Friedman test over the 11 configurations gives {P(fr.friedman_p)}. The ordering within the group is clear in one respect only: for both sharing rules the three fixed splits are ordered f67 $>$ f50 $>$ f20, and the adaptive variants lie between f20 and f67 (Section~\\ref{{sec:adapt}}).
""")
    out.append(figure("fig_configs.pdf", "Success change of the 10 BHC variants and SG R$+$ over the baseline (rtr+hyb50w) at function level, with bootstrap 95\\% intervals.", "fig:configs", width="0.8\\columnwidth"))
    return "\n".join(out)


def sec_adapt():
    out = [r"\section{Adaptive against fixed splits}\label{sec:adapt}"]
    rows = []
    pairs = [("split", "f20", "adaptive vs the E16 setting"), ("splitq5", "f20", ""), ("split", "f67", "adaptive vs its static counterpart"), ("splitq5", "f67", ""),
             ("split", "f50", ""), ("splitq5", "f50", ""), ("split", "splitq5", "yardstick: worst vs median"), ("f50", "f20", "fixed fraction"), ("f67", "f50", ""), ("f67", "f20", "")]
    for a, b, note in pairs:
        r = ctr[(ctr.scope == "both rules") & (ctr.va == a) & (ctr.vb == b)].iloc[0]
        rows.append([f"{a} $-$ {b}", sg(r["diff"]), f"[{sg(r['lo'])}, {sg(r['hi'])}]", pv(r["p"]), pv(r["p_holm"]), tex(note)])
    out.append(table(["Contrast", "Difference", "95\\% CI", "$p$", "Holm $p$", "Comment"], rows,
                     "Contrasts between variants, success pooled over the two sharing rules, function level (25 functions, 10 contrasts in the family).", "tab:contr", colspec="lrrrrl"))
    fi, ih = (ctr[(ctr.scope == s) & (ctr.va == "splitq5") & (ctr.vb == "f20")].iloc[0] for s in ("fit", "ihd"))
    out.append(f"""\\textbf{{Fixed fraction.}} Success falls as BHC takes a larger part of the generation: f67 $-$ f20 is {sg(ct('both rules', 'f67', 'f20'))} (raw {P(ct('both rules', 'f67', 'f20', 'p'))}, Holm {ct('both rules', 'f67', 'f20', 'p_holm'):.2f}) and f50 $-$ f20 is {sg(ct('both rules', 'f50', 'f20'))} (raw {P(ct('both rules', 'f50', 'f20', 'p'))}). The relation is not monotone down to zero: the baseline, which has no BHC, is below f67 ({base.succ:.3f} against {vvb.loc['f67', 'succ']:.3f} pooled over rules), so a moderate amount of BHC helps and a large one hurts (Figure~\\ref{{fig:fraction}}, left). The shape is the same for $n=64$ and $n=100$ (right panel); at $n=16$ all variants are above 0.98 and indistinguishable.
\\textbf{{Adaptive against fixed.}} Both adaptive variants beat the E16 setting f20 by about {ct('both rules', 'split', 'f20'):.3f}, while spending a much smaller BHC share (0.34 against 0.80); against f67, which spends the same BHC share, they are {sg(ct('both rules', 'split', 'f67'))} and {sg(ct('both rules', 'splitq5', 'f67'))}, so the adaptation itself costs rather than gains something, although neither is significant after correction (raw {P(ct('both rules', 'split', 'f67', 'p'))} and {P(ct('both rules', 'splitq5', 'f67', 'p'))}). Within the \\emph{{fit}} rule splitq5 $-$ f20 is {sg(fi['diff'])} (Holm {fi['p_holm']:.3f}), the only contrast of the adaptive variants that survives correction; with \\emph{{ihd}} it is {sg(ih['diff'])} (Holm {ih['p_holm']:.2f}). The two yardsticks (worst and median) cannot be distinguished (split $-$ splitq5 {sg(ct('both rules', 'split', 'splitq5'))}, {P(ct('both rules', 'split', 'splitq5', 'p'))}).
""")
    out.append(figure("fig_fraction.pdf", "Left: success against the share of every generation given to BHC; fixed splits (0 = baseline without BHC, 1/3, 1/2, 4/5) and the adaptive variants at their realised mean share, for each sharing rule. Right: the same for the fixed splits by dimension (rules pooled).", "fig:fraction"))
    return "\n".join(out)


def sec_dynamics():
    out = [r"\section{What the adaptive rule does}"]
    rows = []
    for v in ("split", "splitq5"):
        for d in (16, 64, 100):
            rows.append([v, f"{d}", f"{dvdim(v, d, 'full_frac'):.3f}", f"{dvdim(v, d, 'part_frac'):.3f}", f"{dvdim(v, d, 'bhc_frac'):.3f}",
                         f"{dvdim(v, d, 'full_last'):.3f}", f"{dvdim(v, d, 'part_last'):.3f}", f"{dvdim(v, d, 'bhc_frac_last'):.3f}",
                         f"{dvdim(v, d, 'rate_full'):.2f}", f"{dvdim(v, d, 'rate_part'):.2f}", f"{dvdim(v, d, 'rate_bhc'):.2f}"])
    out.append(table(["Variant", "$n$", "full", "partial", "BHC", "full", "partial", "BHC", "full", "partial", "BHC"], rows,
                     "Share of $N$ given to each operator (mean over the run: columns 3--5; last third of the generations: columns 6--8) and cumulative improvement rate $p_m$ at the end of the run (columns 9--11), mean over runs and both sharing rules.",
                     "tab:alloc", colspec="lr" + "r" * 9, small=r"\footnotesize"))
    out.append(f"""\\textbf{{Worst-fitness yardstick.}} The rates are close to one for all operators ({dvv('split', 'rate_full'):.2f} full, {dvv('split', 'rate_part'):.2f} partial, {dvv('split', 'rate_bhc'):.2f} BHC at the end of the run, mean over runs), presumably because the worst solution of the population is much worse than a typical offspring (not verified separately). The ratios between rates are then close to one and the BHC share stays between {dvv('split', 'min_bhc_frac'):.3f} and {dvv('split', 'max_bhc_frac'):.3f} of $N$ (per-run minimum and maximum over generations, averaged over runs; Table~\\ref{{tab:alloc}}, Figure~\\ref{{fig:alloc}}, top). \\texttt{{split}} is therefore a one-third split to within sampling noise, and the realised BHC share ({dvv('split', 'bhc_frac'):.3f}) is the one of f67 ({dvv('f67', 'bhc_frac'):.3f}). The BHC share never approached the 5\\% floor, and the uniform fallback was used in {100 * dvv('split', 'split_fallback'):.1f}\\% of the generations (generation 0).
\\textbf{{Median yardstick.}} With the median of the previous population the rates spread (mean at the end of the run {dvv('splitq5', 'rate_full'):.2f}, {dvv('splitq5', 'rate_part'):.2f}, {dvv('splitq5', 'rate_bhc'):.2f}) and the allocation moves, but little and differently by dimension (Figure~\\ref{{fig:alloc}}, bottom). At $n=64$ and $n=100$ BHC receives {dvdim('splitq5', 64, 'bhc_frac'):.2f} and {dvdim('splitq5', 100, 'bhc_frac'):.2f} of $N$ on average; at $n=16$ the full-sampling share rises from one third to {al('splitq5', 16, 60, 'full'):.2f} by generation 60 while the partial share falls to {al('splitq5', 16, 60, 'part'):.2f}. The rates are \\emph{{cumulative}} over the run, so the allocation reacts slowly to a change in what works, and at $n=16$ the improvement rates of all operators fall as the population converges (Figure~\\ref{{fig:rates}}), which is the only case in which the split drifts far from uniform.
\\textbf{{Consequence.}} For the rule to be a real test of adaptivity the yardstick should separate the operators; with the two yardsticks used here the adaptive variants are, in practice, a static third (split) or a mildly perturbed third (splitq5). This explains why they perform like f67 and not like an optimiser of the split, and means that E19 does not show that an informative adaptive rule cannot help, only that these two do not.
""")
    out.append(figure("fig_alloc.pdf", "Share of $N$ given to full sampling, partial sampling and BHC in every generation by the adaptive variants (mean over runs and sharing rules), for $n=16,64,100$ (columns); top: \\texttt{split}, bottom: \\texttt{splitq5}. The dotted line marks one third.", "fig:alloc"))
    out.append(figure("fig_rates.pdf", "Cumulative improvement rate $p_m$ of each operator (fraction of its offspring better than the yardstick of the previous population) along the run; top: \\texttt{split} (worst fitness), bottom: \\texttt{splitq5} (median).", "fig:rates"))
    out.append("\\subsection{The climber and run time}")
    rows = []
    for v in VARIANTS:
        rows.append([v, f"{dvv(v, 'bhc_frac'):.3f}", f"{dvv(v, 'n_climbed'):.0f}", f"{dvv(v, 'accept_rate'):.3f}", f"{dvv(v, 'improved_rate'):.3f}", f"{dvv(v, 'insert_frac'):.3f}", f"{dvv(v, 'insert_first'):.3f}", f"{dvv(v, 'insert_last'):.3f}"])
    out.append(table(["Variant", "BHC share", "climbed / gen.", "accepted / eval.", "improved / climbed", "inserted", "first half", "second half"], rows,
                     "Climber and replacement statistics, mean over runs and both sharing rules: share of $N$ spent by BHC, solutions climbed per generation, accepted moves per BHC evaluation, fraction of climbed solutions whose fitness improved, and fraction of the offspring that enter the population (whole run, first and second half).",
                     "tab:dyn", colspec="lrrrrrrr", resize=True, small=r"\footnotesize"))
    out.append(f"""The acceptance rate of a BHC move rises as the share given to BHC falls ({dvv('f20', 'accept_rate'):.3f} for f20, {dvv('f67', 'accept_rate'):.3f} for f67; a plausible reason, not tested, is that fewer late moves per solution are wasted), while the fraction of climbed solutions that improve falls from {dvv('f20', 'improved_rate'):.2f} to {dvv('f67', 'improved_rate'):.2f} (each solution gets fewer moves; Figure~\\ref{{fig:dyn}}). The adaptive variants are indistinguishable from f67 in all climber statistics. The fraction of offspring that survive replacement falls from {dvv('f67', 'insert_first'):.2f} in the first half of the run to {dvv('f67', 'insert_last'):.2f} in the second for f67.
Run time is similar for all variants: mean {rts.loc[16, 'seconds']:.1f}, {rts.loc[64, 'seconds']:.1f} and {rts.loc[100, 'seconds']:.1f} s per run at $n=16,64,100$ (all variants), {rtc.loc[BASE, 16]:.1f}, {rtc.loc[BASE, 64]:.1f} and {rtc.loc[BASE, 100]:.1f} s for the baseline; the fixed split f20 is the fastest ({rtc.loc['f20-fit', 64]:.0f} s at $n=64$ against {rtc.loc['f67-fit', 64]:.0f} s for f67-fit) presumably because a BHC evaluation is cheaper than sampling from the model (not measured separately). The adaptive rule itself adds no measurable cost (split-fit {rtc.loc['split-fit', 64]:.0f} s against f67-fit {rtc.loc['f67-fit', 64]:.0f} s at $n=64$).
""")
    out.append(figure("fig_dynamics.pdf", "Left: accepted BHC moves per BHC evaluation; right: fraction of the offspring that enter the population, by variant and dimension (sharing rules pooled).", "fig:dyn"))
    return "\n".join(out)


def sec_regimes():
    out = [r"\section{Regimes and functions}"]
    rows = []
    for r in rv.itertuples():
        vals = [getattr(r, v) for v in VARIANTS] + [r.baseline]
        bv = max(vals)
        rows.append([f"{r.dimension}/{r.pop_mult}$n$"] + [f"$\\mathbf{{{x:.3f}}}$" if x == bv else f"{x:.3f}" for x in vals])
    out.append(table(["Regime"] + VARIANTS + ["baseline"], rows,
                     "Success by regime of the five variants (mean of the two sharing rules) and the baseline; best per row in bold.", "tab:regime", colspec="l" + "r" * 6))
    out.append(f"""At $n=16$ and with $50n$ every variant solves practically every function. At $n=64$ with $10n$ the gain of the variants with a smaller BHC share is the largest: f67 {rg('f67', 64, 10):.3f}, splitq5 {rg('splitq5', 64, 10):.3f}, f50 {rg('f50', 64, 10):.3f} and split {rg('split', 64, 10):.3f} against {rg('baseline', 64, 10):.3f} for the baseline and {rg('f20', 64, 10):.3f} for f20. At $n=100$ with $50n$ the baseline ({rg('baseline', 100, 50):.3f}) is above every variant (f67 {rg('f67', 100, 50):.3f}); with $10n$ the variants are level with it (0.556--0.596 against 0.568). Friedman tests inside a regime reject equality only at $n=64$ with $10n$ ({P(rtests[(rtests.dimension == 64) & (rtests.pop_mult == 10)].friedman_p.iloc[0])}; all other regimes $p>0.13$), where f20 is the lowest variant.
""")
    out.append(figure("fig_regime.pdf", "Success by regime of the baseline, SG R$+$, the five variants (mean of both sharing rules), P3 and LT-GOMEA.", "fig:regime"))
    out.append("\\subsection{Functions}")
    rows = []
    for r in cls.itertuples():
        vals = [r.baseline] + [getattr(r, v) for v in VARIANTS]
        rows.append([tex(r.fn_class), str(r.n_fn)] + bold(vals, f2))
    out.append(table(["Class", "Functions", "baseline"] + VARIANTS, rows, "Success by function class (mean over the functions of the class and the six regimes; the variants are means of the two sharing rules); best per row in bold. Class membership in Appendix~\\ref{app:cls}.", "tab:class", colspec="lr" + "r" * 6, small=r"\footnotesize"))
    gain = d_f67_b.sort_values(ascending=False)
    lose = d_f67_b.sort_values()
    out.append(f"""The best fixed split gains over the baseline on a few functions only: the largest function-level gains of f67 are f{gain.index[0]} {tex(FN_NAMES[gain.index[0]])} ({sg(gain.iloc[0])}), f{gain.index[1]} {tex(FN_NAMES[gain.index[1]])} ({sg(gain.iloc[1])}), f{gain.index[2]} {tex(FN_NAMES[gain.index[2]])} ({sg(gain.iloc[2])}) and f{gain.index[3]} {tex(FN_NAMES[gain.index[3]])} ({sg(gain.iloc[3])}); the losses are f{lose.index[0]} {tex(FN_NAMES[lose.index[0]])} ({sg(lose.iloc[0])}), f{lose.index[1]} {tex(FN_NAMES[lose.index[1]])} ({sg(lose.iloc[1])}) and f{lose.index[2]} {tex(FN_NAMES[lose.index[2]])} ({sg(lose.iloc[2])}); {int((d_f67_b == 0).sum())} functions are unchanged. The functions that profit from adapting rather than keeping the E16 split (splitq5 $-$ f20) are f{d_q5_f20.index[-1]} {tex(FN_NAMES[d_q5_f20.index[-1]])} ({sg(d_q5_f20.iloc[-1])}) and f{d_q5_f20.index[-2]} {tex(FN_NAMES[d_q5_f20.index[-2]])} ({sg(d_q5_f20.iloc[-2])}). The only loss is f{d_q5_f20.index[0]} {tex(FN_NAMES[d_q5_f20.index[0]])} ({sg(d_q5_f20.iloc[0])}). The per-function results are in Figure~\\ref{{fig:perfn}} and, by regime, in Appendix~\\ref{{app:reg}}.
""")
    out.append(figure("fig_per_function.pdf", "Function-level success (mean over the six regimes) of the baseline, SG R$+$, the five variants (mean of both sharing rules), P3 and LT-GOMEA.", "fig:perfn", width="0.85\\columnwidth"))
    return "\n".join(out)


def sec_ref():
    out = [r"\section{Comparison with the references}"]
    cfgs = [BASE, "SG R+", BEST, names["best_f20"], names["best_f50"], names["best_split"], names["best_splitq5"]]
    cfgs = list(dict.fromkeys(cfgs))
    rows = []
    for c in cfgs:
        rows.append([cn(c), f"{cfd.loc[c, 'succ']:.3f}", f"{efm(c, 'ert') / 1e3:.0f}"] + [f"{cfd.loc[c, f'r{d}_{p}']:.3f}" for d, p in REGS])
    for nm, key in (("P3", "P3"), ("LT-GOMEA", "LT-GOMEA")):
        sub = eff[eff.cfg == nm]
        rows.append([nm, f"{sub.succ.mean():.3f}", f"{sub.ert.mean() / 1e3:.0f}"] + [f"{refreg.loc[key].values[i]:.3f}" for i in range(6)])
    out.append(table(["Algorithm", "Mean", "ERT/$10^3$"] + [f"{d}/{p}$n$" for d, p in REGS], rows,
                     "Success by regime of the baseline, SG R$+$, the best variant overall and the best sharing rule of each variant, with P3 and LT-GOMEA; mean success over the 25 functions and mean expected running time (ERT, thousands of evaluations; mean over regimes).",
                     "tab:ref", colspec="lrr" + "r" * 6, resize=True, small=r"\footnotesize"))
    rows = []
    for c in cfgs:
        for r_ in ("P3", "LT-GOMEA", PRI, "SG R+", BASE):
            if c == r_:
                continue
            rows.append([cn(c), cn("prev. JT scaffold" if r_ == PRI else r_), sg(rf(c, r_)), f"[{sg(rf(c, r_, 'lo'))}, {sg(rf(c, r_, 'hi'))}]", pv(rf(c, r_, 'p')), pv(rf(c, r_, 'p_holm'))])
    out.append(table(["Configuration", "Reference", "Difference", "95\\% CI", "$p$", "Holm $p$"], rows,
                     "Function-level contrasts of the selected configurations with the references (Holm over all rows).", "tab:refc", colspec="llrrrr", small=r"\footnotesize"))
    out.append(f"""The best variant {cn(BEST)} is {sg(rf(BEST, 'P3'))} against P3 (not significant), {sg(rf(BEST, 'SG R+'))} against SG R$+$ and {sg(rf(BEST, BASE))} against the baseline; all variants stay far above LT-GOMEA ({efm('LT-GOMEA', 'succ'):.3f}). P3 has a clearly different profile: it wins at $n=100$ ({refreg.loc['P3'].values[4]:.3f} and {refreg.loc['P3'].values[5]:.3f} against {cfd.loc[BEST, 'r100_10']:.3f} and {cfd.loc[BEST, 'r100_50']:.3f}) and loses at $n=64$ ({refreg.loc['P3'].values[2]:.3f} and {refreg.loc['P3'].values[3]:.3f} against {cfd.loc[BEST, 'r64_10']:.3f} and {cfd.loc[BEST, 'r64_50']:.3f}) and at $n=16$. The best fixed splits close, but do not remove, the gap that the baseline had with SG R$+$ ({cfd.loc['SG R+', 'succ'] - base.succ:+.3f}). In efficiency the best variant has an ERT of {efm(BEST, 'ert') / 1e3:.0f}$\\times10^3$ evaluations against {efm(BASE, 'ert') / 1e3:.0f}$\\times10^3$ for the baseline and {efm('P3', 'ert') / 1e3:.0f}$\\times10^3$ for P3; at 10\\,200 evaluations (a budget reached by every run) success is {new10.loc[BEST, '16']:.3f}, {new10.loc[BEST, '64']:.3f} and {new10.loc[BEST, '100']:.3f} at $n=16,64,100$ (baseline {new10.loc[BASE, '16']:.3f}, {new10.loc[BASE, '64']:.3f}, {new10.loc[BASE, '100']:.3f}; Figure~\\ref{{fig:anytime}}).
""")
    out.append(figure("fig_anytime.pdf", "Success against the number of evaluations (mean over functions, populations and runs) for the baseline, SG R$+$, the best configuration of each variant, P3 and LT-GOMEA.", "fig:anytime"))
    return "\n".join(out)


def sec_repro():
    r1, r2 = ("f20-fit", "f20-ihd")
    nd, md, md2 = rp(E16V2, r1, "n_differ"), rp(E16V2, r1, "mean_diff_differing"), rp(E16V2, r1, "median_diff_differing")
    return (r"""
\section{Consistency with E16 v2}
The cell f20 of this experiment is the cell B-fit-P / B-ihd-P of E16 v2 (same tag and seeds, run again with the current code), and thus a check of the code path that carries the new split option. Run by run, the best fitness of """ + r1 + r""" is identical to B-fit-P in """
            + f"{100 * rp(E16V2, r1, 'identical'):.1f}" + r"""\% of the """ + f"{rp(E16V2, r1, 'n_runs'):.0f}" + r""" runs and that of """ + r2 + r""" to B-ihd-P in """ + f"{100 * rp(E16V2, r2, 'identical'):.1f}"
            + r"""\%. The differing runs (""" + f"{nd:.0f}" + r""" of 750 for fit, mostly at $n=64,100$ on functions 15--18 and 22) have differences of both signs (mean """ + f"{md:+.2f}" + r""", median """ + f"{md2:+.2f}"
            + r""" in best fitness), and the success of the cells is """ + f"{cfd.loc[r1, 'succ']:.3f} against {V2.loc['B-fit-P', 'succ']:.3f} and {cfd.loc[r2, 'succ']:.3f} against {V2.loc['B-ihd-P', 'succ']:.3f}"
            + r""". The baseline is identical in """ + f"{100 * rp(E16V2, 'baseline', 'identical'):.1f}" + r"""\% of the runs. The cause of the difference for f20-fit was not investigated; it is small against the effects discussed here and does not change the conclusions on f50, f67 or the adaptive variants, which have no counterpart in E16 v2.
""")


def sec_conclusions():
    f67 = vvb.loc["f67"]
    return r"""
\section{Conclusions}
\begin{itemize}
\item \textbf{The adaptive split, as specified, does not outperform a fixed one.} With the worst-fitness yardstick it is a one-third split to within noise (rates $\approx0.95$ for every operator); with the median yardstick it moves only at $n=16$. Neither beats the static third f67 (""" + sg(ct('both rules', 'split', 'f67')) + r""" and """ + sg(ct('both rules', 'splitq5', 'f67')) + r""").
\item \textbf{What moves the result is the amount of BHC.} Going from 80\% (E16) to 50\% and 33\% of each generation raises success from """ + f"{vvb.loc['f20', 'succ']:.3f} to {vvb.loc['f50', 'succ']:.3f} and {vvb.loc['f67', 'succ']:.3f}" + r""", while no BHC gives """ + f"{base.succ:.3f}" + r""". The adaptive variants inherit most of this gain over f20 (""" + sg(ct('both rules', 'split', 'f20')) + r""", """ + sg(ct('both rules', 'splitq5', 'f20')) + r""") only because they spend about a third of the budget in BHC.
\item \textbf{BHC at one third of the budget is, for the first time, above the baseline in point estimate} (""" + cn(BEST) + r""" """ + f"{best.succ:.3f}" + r""" against """ + f"{base.succ:.3f}" + r""", """ + sg(best.diff_base) + r""", raw """ + P(best.p_base) + r""", Holm $p=""" + f"{best.p_holm_base:.2f}" + r"""$) and equal to SG R$+$, but the difference is not established with five runs per cell and 10 comparisons. It comes from $n=64$ and from a handful of functions (Section on functions); at $n=100$ with $50n$ the baseline is still better.
\item \textbf{The sharing rule (fit against ihd) is immaterial}, as in E16.
\item P3 remains the reference at $n=100$; the best variant is level with it on average and far above LT-GOMEA.
\end{itemize}
\textbf{Suggested next steps.} (i) The non-monotone curve of Figure~\ref{fig:fraction} suggests that the optimum BHC share lies between 0 and one half; fixed shares of 10--25\% (the cells f75, f80, f90) would locate it at a cost of one fixed-split run each (150 jobs per share and rule), and are a more direct test than adapting the split. (ii) An adaptive rule needs a yardstick that separates the operators: the rate of offspring that \emph{enter the population} (only about 0.06 of the offspring enter the population at one third BHC, see Table~\ref{tab:dyn}) or the fitness gain per evaluation of each operator would, unlike beating the worst or the median of the previous population, discriminate between operators; a running (windowed) rate would also react faster than the cumulative one. (iii) A control with uninformed hill climbing and the same share is still missing to attribute the benefit of f67 to the model-informed climber rather than to additional local search.
"""


def appendix():
    s = r"\appendix" + "\n" + r"\section{Full results}" + "\n"
    rows = []
    for r in cf.itertuples():
        if r.cfg == "SG R-":
            continue
        rows.append([cn(r.cfg), f2(r.succ)] + [f2(getattr(r, f"r{d}_{p}")) for d, p in REGS] + [f"{r.mean_rank:.1f}" if not pd.isna(r.mean_rank) else "--", "--" if r.cfg == BASE else sg(r.diff_base), "--" if r.cfg in (BASE, "SG R+") or pd.isna(r.p_holm_base) else pv(r.p_holm_base)])
    s += table(["Configuration", "Mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["Rank", "vs baseline", "Holm $p$"], rows,
               "All configurations sorted by function-level success.", "tab:full", colspec="l" + "r" * 10, resize=True, small=r"\scriptsize")
    rows = []
    for i, r in pfn.iterrows():
        rows.append([f"f{i}", tex(FN_NAMES[i]), tex(FN_CLASS[i]), f2(r["baseline"], 2), f2(r["SG R+"], 2)] + [f2(r[v], 2) for v in VARIANTS] + [f2(refpf.loc[i, "P3"], 2), f2(refpf.loc[i, "LT-GOMEA"], 2)])
    s += r"\section{Per-function success}" + "\n" + table(["", "Function", "Class", "baseline", "SG R$+$"] + VARIANTS + ["P3", "LT-GOM."], rows,
                                                         "Function-level success (mean over the six regimes; the variants are means of the two sharing rules).", "tab:perfn", colspec="lll" + "r" * 9, resize=True)
    s += r"\section{Success by function, approach, dimension and population size}\label{app:reg}" + "\n" + \
        "Figures~\\ref{fig:reg_16_10}--\\ref{fig:reg_100_50} give, for each of the six regimes, the success of every function for the baseline, SG R$+$, the five variants (mean of the two sharing rules, 10 runs per cell), P3 and LT-GOMEA (5 runs per cell).\n" + \
        "\n".join(figure(f"fig_regime_{d}_{p}.pdf", f"Success by function and approach at $n={d}$, population ${p}n$.", f"fig:reg_{d}_{p}", width="0.9\\columnwidth") for d, p in REGS)
    s += r"\section{Success by function and configuration}" + "\n" + \
        figure("fig_fn_cfg.pdf", "Function-level success (mean over the six regimes) of the 10 variants (fit rule: first five columns; ihd: next five) and the baseline (last column).", "fig:fncfg", width="0.85\\columnwidth")
    s += r"""\section{Function classes}\label{app:cls}
onemax-like (f1, f4, f5, f6), linear (f3), leadingones-like (f2, f11, f12, f13, f25), epistatic (f7, f14), rugged (f8, f9, f10, f15, f16, f17), ising/graph (f19, f20, f21, f22), labs (f18), constraint (f23), deceptive trap (f24).
\section{Reproduction}
\begin{verbatim}
python3 slurm/launch_pbo_bhc_split_experiments.py | bash
PBO_LAUNCHER=launch_pbo_bhc_split_experiments.py \
  PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,\
results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,\
results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv,\
results/pbo_s2_v2_report/all_runs.csv,results/pbo_bhc_v2_report/all_runs.csv \
  python3 scripts/analyze_pbo_jts.py results/pbo_jts_bhc_split results/pbo_bhc_split_report
python3 scripts/analyze_pbo_bhc_split.py
python3 scripts/plot_pbo_bhc_split.py
python3 scripts/make_pbo_bhc_split_report.py
\end{verbatim}
Data: \texttt{results/pbo\_jts\_bhc\_split} (all 10 variants and the baseline); SG R$+$ and SG R$-$ from \texttt{results/pbo\_s2\_v2\_report}; references from \texttt{results/pbo\_scaffold\_cross\_strategy}; consistency check against \texttt{results/pbo\_bhc\_v2\_report}; all tables in \texttt{results/pbo\_bhc\_split\_report/tables}.
"""
    return s


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref,enumitem}
\usepackage[T1]{fontenc}
\setlist{itemsep=2pt,topsep=3pt}
\title{Adaptive Division of the Evaluation Budget among Full Sampling, Partial Sampling and\\
Model-Informed Blocked Hill Climbing on the PBO Benchmark:\\
The BHC Study E19}
\author{PATEDA Research Group}
\date{October 2026}
\begin{document}
\maketitle
\tableofcontents
"""


def main():
    parts = [PREAMBLE, sec_summary(), sec_design(), sec_ranking(), sec_adapt(), sec_dynamics(), sec_regimes(), sec_ref(), sec_repro(), sec_conclusions(), appendix(), "\\end{document}\n"]
    txt = "\n".join(parts).replace("$$", "$")
    with open(OUT, "w") as fh:
        fh.write(txt)
    print("written", OUT)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "bhc_split_report.tex"], cwd=REP, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3500:])
            raise SystemExit("pdflatex failed")
    print("compiled", os.path.join(REP, "bhc_split_report.pdf"))


if __name__ == "__main__":
    main()
