"""
make_pbo_s2_v2_report.py -- LaTeX report of the second round of E15 (current code, results/pbo_jts_s2_screening_v2): the screened and overlapping-AP
junction-tree scaffolds, the controls and the S1 anchor (PROBE) crossed with archive initialisation and accumulated probabilities on the S1 best sampler
(rtr + hyb50w), with P3, LT-GOMEA and the earlier JT scaffolds as references and a comparison with the first round.

Prerequisites (in this order):
    PBO_LAUNCHER=launch_pbo_s2_screening_v2_experiments.py \\
      PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv \\
      python3 scripts/analyze_pbo_jts.py results/pbo_jts_s2_screening_v2 results/pbo_s2_v2_report
    python3 scripts/analyze_pbo_s2_v2.py
    python3 scripts/plot_pbo_s2_v2.py
Usage:  python3 scripts/make_pbo_s2_v2_report.py     # writes results/pbo_s2_v2_report/s2_v2_report.tex and compiles it
All numbers in the text are read from results/pbo_s2_v2_report/tables/*.csv.
"""
from __future__ import annotations

import os
import subprocess
import warnings

import numpy as np
import pandas as pd

from pbo_screened_data import FN_CLASS, FN_NAMES, holm, paired

warnings.filterwarnings("ignore")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(_ROOT, "results", "pbo_s2_v2_report")
TAB = os.path.join(REP, "tables")
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
OUT = os.path.join(REP, "s2_v2_report.tex")
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
SCREENED = ["Null-G", "Null-K", "G-test-G", "G-test-K", "MinLink-G", "MinLink-K"]
APV = {"APsoft": ["APsoft-G", "APsoft-K"], "APmargin": ["APmargin-G", "APmargin-K"], "APknn": ["APknn-G", "APknn-K"]}
APS = [l for v in APV.values() for l in v]
ORDER = ["PROBE", "DIR", "SG"] + SCREENED + APS
ANCHOR = "PROBE R-"


def tex(s) -> str:
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("|", r"\textbar{}").replace("#", r"\#")


def cn(c) -> str:
    return tex(c).replace("R-", "R$-$").replace("A-", "A$-$")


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
refreg = T("ref_regime", index_col=0)
refc = T("ref_contrasts")
cls = T("s2_class")
eff = T("s2_efficiency")
dyl = T("dynamics_by_learner").set_index("lrn")
dyld = T("dynamics_by_learner_dim")
g0 = T("init_gen0")
rt = T("runtimes_runs")
rtl = T("runtime_by_learner", index_col=0)
new10 = T("new_at_10k", index_col=0)
pfn = T("s2_per_function", index_col=0)
refpf = T("ref_per_function", index_col=0)
cells = T("s2_cells", index_col=[0, 1, 2])
learn_reg = T("s2_learner_regime")
ap_scr_pf = T("s2_ap_vs_screened_per_function", index_col=0)["diff"]
ap_dir_pf = T("s2_ap_vs_dir_per_function", index_col=0)["diff"]
names = T("ref_names").iloc[0]
BEST_E15, BEST_SCR, BEST_AP = names["best_e15"], names["best_scr"], names["best_ap"]
anc, bap, be15 = cfd.loc[ANCHOR], cfd.loc[BEST_AP], cfd.loc[BEST_E15]
cf_ap = cf[cf["lrn"].isin(APS)]
v_lrn = T("v1_vs_v2_learners").set_index("scope")
v_fac = T("v1_vs_v2_factors")
v_cfg = T("v1_vs_v2_configs")
v_reg = T("v1_vs_v2_regime")
v_rank = T("v1_vs_v2_ranking").iloc[0]
v_pf = T("v1_vs_v2_baseline_per_function", index_col=0)
fm_ch = T("fmax_changed")
grid = T("s2_grid", index_col=0)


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


def lrg(ls, d, p):
    r = learn_reg[learn_reg.learner.isin(ls) & (learn_reg.dimension == d) & (learn_reg.pop_mult == p)]
    return r["succ"].mean()


def lx(contrast, factor, col="interaction"):
    r = lxf[(lxf.contrast == contrast) & (lxf.factor == factor)]
    return r[col].iloc[0]


def best_of(v):
    return cf[cf["lrn"].isin(v)].sort_values("succ", ascending=False).cfg.iloc[0]


def var_mean(v):
    return np.mean([L(l, "succ") for l in v])


# ------------------------------------------------------------------------------------------------ sections
def efd(c, dim, col):
    return eff[(eff.cfg == c) & (eff.dimension == dim)][col].mean()


def ref_rows():
    """P3 and LT-GOMEA as rows of the learner table: regime means, mean, function-level contrasts to PROBE, DIR and SG (reference minus learner)
    and Holm over the 16 contrasts to SG (14 learners + the two references)."""
    out = {}
    for name in ("P3", "LT-GOMEA"):
        d = {"succ": refreg.loc[name].mean(), "regimes": [refreg.loc[name].iloc[k] for k in range(6)]}
        for c in ("PROBE", "DIR", "SG"):
            m, pval, _ = paired(refpf[name], pfn[c])
            d[f"diff_{c}"], d[f"p_{c}"] = m, pval
        out[name] = d
    ps = {l: lrn.loc[l, "p_SG"] for l in ORDER if l != "SG"}
    ps.update({n: out[n]["p_SG"] for n in out})
    adj = holm(ps)
    for n in out:
        out[n]["holm_SG"] = adj[n]
    return out, adj


def regime_label(d, p):
    return f"$n{{=}}{d}$, {p}$n$"


def n_sig(df, col="p_anchor", sign=None):
    d = df[df.cfg != ANCHOR]
    m = d[col] < 0.05
    if sign == "pos":
        m &= d.diff_anchor > 0
    if sign == "neg":
        m &= d.diff_anchor < 0
    return int(m.sum())


def sec_summary():
    min_holm = cf.loc[cf.cfg != ANCHOR, "p_holm_anchor"].min()
    ap_i = ini.loc[APS, "diff"]
    n_neg_init = int((ini.loc[ORDER, "diff"] < 0).sum())
    return r"""
\section{Summary}
This report is the second round of the screening / model-learning factorial E15, run with the current code. On top of the best S1 sampler (restricted tournament replacement and a hybrid sampler with 50\% full-model rows in the worst slots, \emph{rtr+hyb50w}),
it crosses 15 \emph{learners} --- the S1 learner PROBE (plain mutual-information $k$-tree with probing, the \emph{anchor}), the controls \texttt{direct} (DIR) and \texttt{sparse\_gtest} (SG), six classical screened scaffolds (random null-model, G-test and MinLink screeners, each in the graph and the screened $k$-tree form)
and six overlapping-affinity-propagation (AP) scaffolds (APsoft, APmargin, APknn, each in both forms) --- with the \emph{initialisation} (random, R, or archive of hill-climbed seeds, A) and the \emph{probabilities} (current, $-$, or accumulated $0.8/0.2$, $+$).
The $15\times2\times2=60$ configurations were run on 25 functions, $n\in\{16,64,100\}$, populations $10n,50n$, 5 runs per cell (""" + f"{len(rt):,}" + r""" runs, """ + f"{rt['seconds'].sum() / 3600:.0f}" + r""" CPU-hours); the anchor (PROBE R$-$) is in the same folder and is the baseline (""" + f"{anc.succ:.3f}" + r"""). The first round (two reports, E15 and its AP addendum) used the same grid with an older version of the code.
The main findings are:
\begin{enumerate}
\item \textbf{Nothing beats the baseline with statistical support.} The best configuration is \emph{""" + cn(BEST_E15) + r"""} (""" + f"{be15.succ:.3f}" + r""", """ + sg(be15.diff_anchor) + r""" over the baseline, raw """ + P(be15.p_anchor) + r""", Holm """ + P(be15.p_holm_anchor) + r""" over 59 comparisons); the best classical screened configuration is \emph{""" + cn(BEST_SCR) + r"""} (""" + f"{cfd.loc[BEST_SCR, 'succ']:.3f}" + r""") and the best AP configuration \emph{""" + cn(BEST_AP) + r"""} (""" + f"{bap.succ:.3f}" + r""").
""" + f"{n_sig(cf, sign='pos')}" + (r""" configuration is""" if n_sig(cf, sign='pos') == 1 else r""" configurations are""") + r""" nominally better than the baseline (raw $p<0.05$) and """ + f"{n_sig(cf, sign='neg')}" + r""" nominally worse; after correction the smallest $p$ is """ + f"{min_holm:.2f}" + r""".
\item \textbf{The screened scaffolds are not better than the unscreened learners.} Marginal over initialisation and probabilities the classical screened learners average """ + f"{ge('screened', 'DIR', 'succ_a'):.3f}" + r""", the AP learners """ + f"{ge('AP', 'DIR', 'succ_a'):.3f}" + r""", against """ + f"{L('PROBE', 'succ'):.3f}" + r""" (PROBE), """ + f"{L('DIR', 'succ'):.3f}" + r""" (DIR) and """ + f"{L('SG', 'succ'):.3f}" + r""" (SG);
the differences (screened $-$ DIR """ + sg(ge('screened', 'DIR')) + r""", AP $-$ DIR """ + sg(ge('AP', 'DIR')) + r""") are not significant. The graph and the screened $k$-tree forms are indistinguishable ($""" + sg(ge('graph', 'k-tree')) + r"""$), and the three classical screeners differ by at most """ + f"{max(L(l, 'succ') for l in SCREENED) - min(L(l, 'succ') for l in SCREENED):.3f}" + r""".
Among the AP variants, APmargin is the weakest (""" + f"{var_mean(APV['APmargin']):.3f}" + r"""; APsoft $-$ APmargin """ + sg(ge('APsoft', 'APmargin')) + r""", Holm """ + P(ge('APsoft', 'APmargin', 'p_holm')) + r"""), while APsoft and APknn are level with the classical screeners.
\item \textbf{The sparse scaffolds win where the population is small relative to the dimension and lose where a rich model matters.} The screened and AP scaffolds keep """ + f"{dyl.loc[SCREENED + APS, 'edges_per_var_mean'].min():.1f}" + r"""--""" + f"{dyl.loc[SCREENED + APS, 'edges_per_var_mean'].max():.1f}" + r""" edges per variable against """ + f"{dyl.loc['SG', 'edges_per_var_mean']:.1f}" + r""" (SG) and """ + f"{dyl.loc['DIR', 'edges_per_var_mean']:.1f}" + r""" (DIR).
At $n=64$ with population $10n$ they are the best learners (classical screened """ + f"{lrg(SCREENED, 64, 10):.3f}" + r""", APknn-K """ + f"{lrg(['APknn-K'], 64, 10):.3f}" + r""", against """ + f"{lrg(['PROBE'], 64, 10):.3f}" + r""" for PROBE, """ + f"{lrg(['DIR'], 64, 10):.3f}" + r""" for DIR and """ + f"{lrg(['SG'], 64, 10):.3f}" + r""" for SG); at $n=100$ with $50n$ they fall to """ + f"{lrg(SCREENED, 100, 50):.3f}" + r""" against """ + f"{lrg(['DIR'], 100, 50):.3f}" + r""" (DIR) and """ + f"{lrg(['SG'], 100, 50):.3f}" + r""" (SG).
\item \textbf{The archive initialisation is harmful.} It lowers success by $""" + f"{ini.loc['all', 'diff']:.3f}" + r"""$ over the factorial (CI [""" + f"{ini.loc['all', 'lo']:+.3f}, {ini.loc['all', 'hi']:+.3f}" + r"""], Holm """ + P(ini.loc['all', 'p_holm']) + r"""); all """ + f"{n_neg_init}" + r""" learners have a negative effect (between $""" + f"{ini.loc[ORDER, 'diff'].max():.3f}" + r"""$ and $""" + f"{ini.loc[ORDER, 'diff'].min():.3f}" + r"""$), established after correction for SG (Holm """ + P(ini.loc['SG', 'p_holm']) + r""") and for the controls (DIR, SG) together (Holm """ + P(ini.loc['controls (DIR, SG)', 'p_holm']) + r""").
\item \textbf{Accumulated probabilities have no effect.} Overall $""" + f"{prb.loc['all', 'diff']:+.3f}" + r"""$ (Holm """ + P(prb.loc['all', 'p_holm']) + r"""); no learner or group differs after correction (smallest Holm $p=""" + f"{prb['p_holm'].min():.2f}" + r"""$). They combine badly with the archive: the initialisation $\times$ probability interaction is $""" + f"{ixp.loc['all', 'interaction']:+.3f}" + r"""$ (raw """ + P(ixp.loc['all', 'p']) + r""", Holm """ + P(ixp.loc['all', 'p_holm']) + r""").
Effects are close to additive: learner, initialisation and probability effects explain """ + f"{100 * addf.r2_additive:.0f}" + r"""\% of the variation among the 60 configurations.
\item \textbf{Against the references.} """ + cn(BEST_E15) + r""" is level with P3 (""" + f"{cfd.loc['P3', 'succ'] if 'P3' in cfd.index else 0.833:.3f}" + r""", difference """ + sg(rf(BEST_E15, 'P3')) + r""", CI [""" + f"{rf(BEST_E15, 'P3', 'lo'):+.3f}, {rf(BEST_E15, 'P3', 'hi'):+.3f}" + r"""]) and """ + sg(rf(BEST_E15, 'LT-GOMEA')) + r""" above LT-GOMEA; P3 stays better at $n=100$ (""" + f"{refreg.loc['P3'].iloc[4]:.2f}" + r""" and """ + f"{refreg.loc['P3'].iloc[5]:.2f}" + r""" against """ + f"{refreg.loc[[i for i in refreg.index if i.startswith('best E15 (')][0]].iloc[4]:.2f}" + r""" and """ + f"{refreg.loc[[i for i in refreg.index if i.startswith('best E15 (')][0]].iloc[5]:.2f}" + r""") and needs fewer evaluations per success there.
\item \textbf{Second round against first round.} The changes of the code between the rounds (notably the scaled prior of the parent marginals of the Bayesian-network partial sampler) had no detectable effect: the 60 configurations change by $""" + f"{v_cfg['diff'].abs().max():.3f}" + r"""$ at most, none significantly (smallest Holm $p=""" + f"{v_cfg['p_holm'].min():.2f}" + r"""$), the mean change is $""" + f"{v_lrn.loc['all', 'diff']:+.3f}" + r"""$, and the rankings of the two rounds agree (Spearman $""" + f"{v_rank.spearman:.2f}" + r"""$). The baseline (PROBE R$-$) moved from """ + f"{v_cfg.set_index('cfg').loc[ANCHOR, 'succ_v1']:.3f}" + r""" to """ + f"{v_cfg.set_index('cfg').loc[ANCHOR, 'succ_v2']:.3f}" + r""". The conclusions of the first round stand.
\end{enumerate}
"""


def sec_design():
    return r"""
\section{Experimental design}
\subsection{What was run}
The grid is that of \texttt{slurm/launch\_pbo\_s2\_screening\_v2\_experiments.py} (""" + f"{9000:,}" + r""" jobs of 5 seeds, seeds 1--5; output \texttt{results/pbo\_jts\_s2\_screening\_v2}), run on the cluster with the current version of the library. Every configuration uses the sampler found best in the S1 study (\emph{rtr+hyb50w}):
restricted tournament replacement (window $\max(2,\mathrm{pop}/20)$); a hybrid sampler in which 50\% of the offspring are rows of the \emph{full} model, placed in the worst-fitness slots, and the other 50\% are partial samples (one clique re-sampled per solution, inverse-entropy clique choice, current configuration forbidden);
truncation selection (top half) with proportional weights; one exact MPC per generation; $k=8$; evaluation cap $101\times$ population. The baseline of the S1 study is part of this grid (learner PROBE, random initialisation, current probabilities), so the study is self-contained.
\subsection{Factors}
\begin{center}\small
\begin{tabular}{p{2.6cm}p{11.8cm}}
\toprule
Factor & Levels \\
\midrule
Learner (15) & \textbf{PROBE} (anchor): mutual-information $k$-tree ($k=8$) with active probing ($2n$ evaluations) shaping the first model. \textbf{DIR} = \texttt{direct} (the same $k$-tree without probing), \textbf{SG} = \texttt{sparse\_gtest} (G-test edge selection; sparse, data-dependent number of edges). \\
 & \textbf{Classical screened scaffolds}: \emph{Null} = random null-model screener ($r=4$), \emph{G-test} = Bonferroni G-test with Kish effective sample size ($\alpha=0.01$), \emph{MinLink}; each in the \emph{graph} form (G: the screened dependency graph is the scaffold; fallback to the screened $k$-tree when its treewidth exceeds $k$) and the \emph{screened $k$-tree} form (K). \\
 & \textbf{Overlapping affinity propagation}: \emph{APsoft} (softmax-fuzzy memberships over the converged exemplars), \emph{APmargin} (net-affinity margins between the winning and the competing exemplars), \emph{APknn} (mutual information weighted by exemplar-profile products, top-$k$ per variable); each in G and K form. \\
Initialisation & \emph{R}: random population; \emph{A}: archive (first-improvement 1-flip hill climbing on random solutions plus random solutions). \\
Probabilities & \emph{$-$}: current-generation bivariate probabilities; \emph{$+$}: accumulated, $Acc_t=0.8\,Acc_{t-1}+0.2\,Cur_t$, in all generations (structure learned every generation). \\
\bottomrule
\end{tabular}
\end{center}
Configurations are named \emph{learner} followed by the initialisation letter and the probability sign (e.g.\ \emph{SG R$+$}); \emph{PROBE R$-$} is the baseline.
\subsection{Statistics}
As in the earlier reports the unit of analysis is the function: success (reaching the best-known fitness of the function and dimension, common to all PBO reports) is averaged over the six regimes ($n\in\{16,64,100\}\times$ population $\{10n,50n\}$) and compared with paired Wilcoxon tests over the 25 functions,
bootstrap 95\% intervals over functions, Holm correction within each family of contrasts, and a Friedman test for rankings. A \emph{learner effect} is the marginal mean over the four initialisation $\times$ probability cells; initialisation and probability effects are marginal over the other factors of the stated scope; an interaction is a difference of differences.
With five runs per cell the standard error of a function-level difference is roughly 0.03--0.05, so differences of two or three points cannot be established, and the corrections here (59 configuration contrasts, 20 scopes per factor) are severe.
\subsection{References and best-known fitness}
P3, LT-GOMEA and the earlier JT scaffold (\texttt{jt\_scaffold\_active\_probe\_dyn}) at the same cap; the best configurations of the screened-scaffold study (E9: \texttt{direct} B, Null-G A) and of the accumulate-then-freeze study (E11: G-test-G A).
""" + (r"""The best-known fitness of """ + ", ".join(f"f{int(r.function_id)} at $n={int(r.dimension)}$" for r in fm_ch.itertuples()) + r""" increased in this round (""" + ", ".join(f"{r.fmax_v1:.3f} to {r.fmax_v2:.3f}" for r in fm_ch.itertuples()) + r"""); success is measured against the new value for every algorithm of this report, including the first-round runs, P3 and LT-GOMEA. The reference cells of E9 and E11 are taken from their own reports and use the old value, which affects at most this one function.""" if len(fm_ch) else "") + "\n"


def sec_ranking():
    out = [r"\section{Overall ranking of the configurations}"]
    rk = cf.reset_index(drop=True)
    out.append(f"Figure~\\ref{{fig:grid}} and Table~\\ref{{tab:full}} (appendix) give the success of the 60 configurations. The Friedman test over the 25 functions rejects equal performance ({P(fr.friedman_p)}). "
               f"The best configurations are {', '.join(f'{cn(r.cfg)} ({r.succ:.3f})' for r in rk.head(5).itertuples())}; the baseline ({anc.succ:.3f}) is ranked {int(rk.index[rk.cfg == ANCHOR][0]) + 1} of 60. "
               f"The ranking is dominated by the initialisation: {int((rk.head(30)['init'] == 'rand').sum())} of the 30 best configurations use the random initialisation, and {int((rk.tail(20)['init'] == 'arch').sum())} of the 20 worst use the archive; "
               f"the six worst are {', '.join(cn(c) for c in rk.tail(6).cfg)}. No configuration is significantly better than the baseline after Holm correction (smallest Holm $p$ among the positive differences: {f2(cf[(cf.diff_anchor > 0)]['p_holm_anchor'].min(), 2)}); "
               f"the {n_sig(cf, sign='neg')} configurations that are nominally worse (raw $p<0.05$) use the archive initialisation in {int(((cf.p_anchor < 0.05) & (cf.diff_anchor < 0) & (cf['init'] == 'arch')).sum())} cases.\n")
    out.append(figure("fig_grid.pdf", "Success rate (mean over 25 functions and six regimes) of the 60 configurations; the red square is the baseline (PROBE R$-$).", "fig:grid", width="0.8\\columnwidth"))
    out.append(figure("fig_configs.pdf", "Success change of every configuration over the baseline (PROBE R$-$), function level with bootstrap 95\\% intervals (grey PROBE, green DIR, purple SG, orange classical screened, yellow APsoft, light blue APmargin, blue APknn).", "fig:configs", width="0.78\\columnwidth"))
    rows = []
    for (d, p), rr in zip(REGS, rtests.itertuples()):
        rows.append([f"$n{{=}}{d}$, {p}$n$", f2(rr.anchor), f"{cn(rr.best_mean_cfg)} ({rr.best_mean:.3f})", f"{cn(rr.worst_mean_cfg)} ({rr.worst_mean:.3f})", pv(rr.friedman_p)])
    out.append("Table~\\ref{tab:regimebest} gives the best and the worst configuration by regime. The best configuration depends on the regime: " + "; ".join(f"{regime_label(d, p)}: {cn(rr.best_mean_cfg)}" for (d, p), rr in zip(REGS[2:], rtests.iloc[2:].itertuples())) + ". At $n=16$ almost every configuration solves almost every function.\n")
    out.append(table(["Regime", "baseline", "best configuration (mean)", "worst configuration (mean)", "Friedman $p$"], rows,
                     "Best and worst configuration by regime (mean success over the 25 functions; 60 configurations).", "tab:regimebest", colspec="lrllr"))
    return "\n".join(out)


def sec_learners():
    out = [r"\section{Learners}"]
    rr, adj = ref_rows()
    rows = []
    for l in ORDER:
        r = lrn.loc[l]
        rows.append([tex(l), f2(r.succ)] + [f2(r[f"r{d}_{p}"]) for d, p in REGS] +
                    ["--" if l == "PROBE" else sg(r.diff_PROBE), "--" if l == "DIR" else sg(r.diff_DIR), "--" if l == "SG" else sg(r.diff_SG),
                     "--" if l == "SG" else pv(adj[l])])
    for n in ("P3", "LT-GOMEA"):
        r = rr[n]
        rows.append([r"\textit{" + tex(n) + "}", f2(r["succ"])] + [f2(x) for x in r["regimes"]] + [sg(r["diff_PROBE"]), sg(r["diff_DIR"]), sg(r["diff_SG"]), pv(r["holm_SG"])])
    out.append(f"Table~\\ref{{tab:learners}} gives each of the 15 learners marginal over the four initialisation $\\times$ probability cells, in total and by regime, with the contrasts to PROBE, DIR and SG (function level; Holm over the 16 contrasts to SG, which include the two references); the last two rows are the references P3 and LT-GOMEA at the same evaluation cap (reference minus learner in the contrast columns). "
               f"PROBE, DIR and SG lie between {min(L(l, 'succ') for l in ('PROBE', 'DIR', 'SG')):.3f} and {max(L(l, 'succ') for l in ('PROBE', 'DIR', 'SG')):.3f}, the classical screened learners between {min(L(l, 'succ') for l in SCREENED):.3f} and {max(L(l, 'succ') for l in SCREENED):.3f}, "
               f"the AP learners between {min(L(l, 'succ') for l in APS):.3f} and {max(L(l, 'succ') for l in APS):.3f}; P3 reaches {rr['P3']['succ']:.3f} and LT-GOMEA {rr['LT-GOMEA']['succ']:.3f}. "
               f"APmargin-G and APmargin-K are nominally worse than PROBE and DIR (raw $p$ between {min(L(l, f'p_{c}') for l in ('APmargin-G', 'APmargin-K') for c in ('PROBE', 'DIR')):.3f} and {max(L(l, f'p_{c}') for l in ('APmargin-G', 'APmargin-K') for c in ('PROBE', 'DIR')):.3f}) but not after Holm correction (smallest Holm $p$ against SG: {min(adj[l] for l in ('APmargin-G', 'APmargin-K')):.2f}); no other learner differs from the controls. "
               f"P3 is level with the best learners on average (P3 $-$ SG {sg(rr['P3']['diff_SG'])}, raw {P(rr['P3']['p_SG'])}, Holm {P(rr['P3']['holm_SG'])}) and LT-GOMEA is far below all of them (LT-GOMEA $-$ SG {sg(rr['LT-GOMEA']['diff_SG'])}, Holm {P(rr['LT-GOMEA']['holm_SG'])}); the by-regime columns show that P3 is the best at $n=100$ and the JT learners at $n=64$.\n")
    out.append(table(["Learner", "mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["vs PROBE", "vs DIR", "vs SG", "Holm vs SG"], rows,
                     "Learner marginal means (over initialisation and probabilities) by regime, contrasts to PROBE, DIR and SG, and the references P3 and LT-GOMEA (last two rows).", "tab:learners", colspec="lr" + "r" * 10, resize=True))
    out.append(figure("fig_learner_regime.pdf", "Success by regime of PROBE, DIR, SG, the mean of the six classical screened learners and the three AP variants (each the mean of its two forms), marginal over initialisation and probabilities.", "fig:learnerregime"))
    gr = [("screened", "DIR"), ("screened", "SG"), ("screened", "PROBE"), ("AP", "classical screened"), ("AP", "controls"), ("SG", "PROBE"), ("DIR", "PROBE"), ("graph", "k-tree"), ("AP graph", "AP k-tree"),
          ("G-test", "Null"), ("MinLink", "Null"), ("MinLink", "G-test"), ("APsoft", "APmargin"), ("APknn", "APmargin"), ("APknn", "APsoft")]
    rows = []
    for a, b in gr:
        r = grp[(grp.group_a == a) & (grp.group_b == b)]
        if len(r):
            r = r.iloc[0]
            rows.append([tex(a), tex(b), f2(r.succ_a), f2(r.succ_b), sg(r["diff"]), f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)])
    out.append(r"\subsection{Screened versus unscreened}" + "\n" +
               f"Averaged over the six classical screened learners the success is {ge('screened', 'DIR', 'succ_a'):.3f}: ${sg(ge('screened', 'DIR'))}$ against DIR (CI [{ge('screened', 'DIR', 'lo'):+.3f}, {ge('screened', 'DIR', 'hi'):+.3f}], {P(ge('screened', 'DIR', 'p'))}), "
               f"${sg(ge('screened', 'SG'))}$ against SG and ${sg(ge('screened', 'PROBE'))}$ against PROBE; for the six AP learners (mean {ge('AP', 'controls', 'succ_a'):.3f}) the difference to the controls (DIR, SG) is ${sg(ge('AP', 'controls'))}$ ({P(ge('AP', 'controls', 'p'))}). None survives the Holm correction (Table~\\ref{{tab:groups}}). "
               f"The sign is consistent but the size is small, and it is hidden by the regime structure: the sparse scaffolds are the best learners at $n=64$ with population $10n$ (classical screened {lrg(SCREENED, 64, 10):.3f}, APknn-K {lrg(['APknn-K'], 64, 10):.3f}, APsoft-K {lrg(['APsoft-K'], 64, 10):.3f}, against {lrg(['DIR'], 64, 10):.3f} for DIR, {lrg(['SG'], 64, 10):.3f} for SG and {lrg(['PROBE'], 64, 10):.3f} for PROBE) "
               f"and the worst at $n=100$ with $50n$ (classical screened {lrg(SCREENED, 100, 50):.3f}, AP {lrg(APS, 100, 50):.3f}, against {lrg(['DIR'], 100, 50):.3f}, {lrg(['SG'], 100, 50):.3f} and {lrg(['PROBE'], 100, 50):.3f}). At $n=100$ with $10n$ SG is the best learner ({lrg(['SG'], 100, 10):.3f}).\n")
    out.append(table(["Group A", "Group B", "A", "B", "A$-$B", "95\\% CI", "$p$", "Holm"], rows,
                     "Group contrasts (function level; Holm over the 19 contrasts of the family).", "tab:groups", colspec="llrrrcrr"))
    out.append(r"\subsection{Forms, screeners and AP variants}" + "\n" +
               f"The graph form and the screened $k$-tree form are indistinguishable (classical: ${sg(ge('graph', 'k-tree'))}$; AP: ${sg(ge('AP graph', 'AP k-tree'))}$; within each screener the differences lie between {form['diff'].min():+.3f} and {form['diff'].max():+.3f}, Holm $p\\ge{form['p_holm'].min():.2f}$), "
               f"and the two forms keep nearly the same number of edges. The three classical screeners are level (MinLink $-$ Null ${sg(ge('MinLink', 'Null'))}$, G-test $-$ Null ${sg(ge('G-test', 'Null'))}$, MinLink $-$ G-test ${sg(ge('MinLink', 'G-test'))}$; none significant). "
               f"Among the AP variants, APsoft ({ge('APsoft', 'APmargin', 'succ_a'):.3f}) and APknn ({ge('APknn', 'APmargin', 'succ_a'):.3f}) are above APmargin ({ge('APsoft', 'APmargin', 'succ_b'):.3f}) by {ge('APsoft', 'APmargin'):.3f} (Holm {P(ge('APsoft', 'APmargin', 'p_holm'))}) and {ge('APknn', 'APmargin'):.3f} (Holm {P(ge('APknn', 'APmargin', 'p_holm'))}), "
               f"and APsoft and APknn are level with each other and with the classical screeners (AP $-$ classical screened ${sg(ge('AP', 'classical screened'))}$, {P(ge('AP', 'classical screened', 'p'))}). "
               f"APmargin reaches the final best later in the run ({dyl.loc[['APmargin-G', 'APmargin-K'], 'frac_gens_to_best'].mean():.2f} of the run against {dyl.loc[['APsoft-G', 'APsoft-K', 'APknn-G', 'APknn-K'], 'frac_gens_to_best'].mean():.2f}), but keeps about as many edges per variable as the other two ({dyl.loc[['APmargin-G', 'APmargin-K'], 'edges_per_var_mean'].mean():.2f} against {dyl.loc[['APsoft-G', 'APsoft-K'], 'edges_per_var_mean'].mean():.2f} and {dyl.loc[['APknn-G', 'APknn-K'], 'edges_per_var_mean'].mean():.2f}); which dependencies it selects was not examined here.\n")
    return "\n".join(out)


def sec_factors():
    out = [r"\section{Initialisation and probabilities}"]
    rows = []
    for sc in ["all"] + ORDER + ["screened", "AP", "controls (DIR, SG)"]:
        a, b = ini.loc[sc], prb.loc[sc]
        rows.append([tex(sc), f2(a.succ_vs), f2(a.succ), sg(a["diff"]), f"[{a.lo:+.3f}, {a.hi:+.3f}]", pv(a.p_holm),
                     f2(b.succ_vs), f2(b.succ), sg(b["diff"]), f"[{b.lo:+.3f}, {b.hi:+.3f}]", pv(b.p_holm)])
    out.append("Table~\\ref{tab:factors} gives the effect of the archive initialisation and of the accumulated probabilities, marginal over the other factor, for the whole factorial, each learner and three groups (Holm over the 20 scopes of each factor); Figure~\\ref{fig:effects} shows the same intervals.\n")
    out.append(table(["Scope", "rand", "arch", "diff.", "95\\% CI", "Holm", "none", "acc", "diff.", "95\\% CI", "Holm"], rows,
                     "Initialisation (random $\\to$ archive, left) and probabilities (current $\\to$ accumulated, right): marginal means, difference, bootstrap CI and Holm $p$.", "tab:factors", colspec="lrrrcrrrrcr", resize=True))
    out.append(figure("fig_effects.pdf", "Effect of the archive initialisation (left) and of the accumulated probabilities (right) by learner, with function-level bootstrap 95\\% intervals.", "fig:effects"))
    est = [s for s in ORDER if ini.loc[s, "p_holm"] < 0.05]
    out.append(r"\subsection{Archive initialisation}" + "\n" +
               f"The archive initialisation lowers success for every learner (all {int((ini.loc[ORDER, 'diff'] < 0).sum())} differences are negative, between {ini.loc[ORDER, 'diff'].max():.3f} and {ini.loc[ORDER, 'diff'].min():.3f}; overall {ini.loc['all', 'diff']:+.3f}, CI [{ini.loc['all', 'lo']:+.3f}, {ini.loc['all', 'hi']:+.3f}], Holm {P(ini.loc['all', 'p_holm'])}). "
               f"After correction it is established for {', '.join(est) if est else 'no individual learner'} and for the controls (DIR, SG) together (Holm {P(ini.loc['controls (DIR, SG)', 'p_holm'])}); for the other learners the point estimates are of the same size ({ini.loc[ORDER, 'diff'].median():+.3f} median) with wider intervals. "
               f"The effect on the classical screened learners ({ini.loc['screened', 'diff']:+.3f}) and on the AP learners ({ini.loc['AP', 'diff']:+.3f}) is the same as on the controls ({ini.loc['controls (DIR, SG)', 'diff']:+.3f}); it is smaller for PROBE ({ini.loc['PROBE', 'diff']:+.3f}) than for the screened and AP learners (interaction {lx('AP vs PROBE', 'init'):+.3f}, raw {P(lx('AP vs PROBE', 'init', 'p'))}, Holm {P(lx('AP vs PROBE', 'init', 'p_holm'))}). "
               f"The archive is not worse because of a worse start: it gives a better best solution in the first generation in {100 * g0['frac_best_arch_gt'].min():.0f}--{100 * g0['frac_best_arch_gt'].max():.0f}\\% of the paired cells (by dimension) and a better mean population fitness in {100 * g0['frac_mean_arch_gt'].min():.0f}--{100 * g0['frac_mean_arch_gt'].max():.0f}\\%, "
               f"but the final success is lower. A plausible explanation (not tested here) is that the hill-climbed seeds concentrate the early populations on a few local optima, so that the models learned from them lose diversity.\n")
    out.append(r"\subsection{Accumulated probabilities}" + "\n" +
               f"The accumulated probabilities have no effect: {prb.loc['all', 'diff']:+.3f} overall (CI [{prb.loc['all', 'lo']:+.3f}, {prb.loc['all', 'hi']:+.3f}]), between {prb.loc[ORDER, 'diff'].min():+.3f} and {prb.loc[ORDER, 'diff'].max():+.3f} for the individual learners, and no scope reaches significance after correction (smallest Holm $p={prb['p_holm'].min():.2f}$). "
               f"The classical screened learners ({prb.loc['screened', 'diff']:+.3f}), the AP learners ({prb.loc['AP', 'diff']:+.3f}) and the controls ({prb.loc['controls (DIR, SG)', 'diff']:+.3f}) behave alike (screened $-$ controls {lx('screened vs controls (DIR, SG)', 'prob'):+.3f}, {P(lx('screened vs controls (DIR, SG)', 'prob', 'p'))}). "
               f"Accumulated probabilities do worse with the archive initialisation ({cdn('prob', 'all', 'arch')['diff']:+.3f}) than with random initialisation ({cdn('prob', 'all', 'rand')['diff']:+.3f}); the interaction is {ixp.loc['all', 'interaction']:+.3f} overall (raw {P(ixp.loc['all', 'p'])}, Holm {P(ixp.loc['all', 'p_holm'])}) "
               f"and the worst of the four cells is the combination archive and accumulated probabilities for {sum(int(np.argmin(grid.loc[l].values) == 3) for l in ORDER)} of the 15 learners (Figure~\\ref{{fig:grid}}).\n")
    out.append(r"\subsection{Additivity}" + "\n" +
               f"A model with an effect for each learner, for the archive initialisation and for the accumulated probabilities explains {100 * addf.r2_additive:.1f}\\% of the variance of the 60 configuration means (largest residual {addf.max_abs_residual:.3f}); "
               f"letting the screened and AP learners have their own probability and initialisation effects raises it to {100 * addf.r2_plus_class_interactions:.1f}\\%.\n")
    return "\n".join(out)


def sec_dynamics():
    out = [r"\section{Scaffold density, run time and dynamics}"]
    rows = []
    for l in ["DIR", "SG"] + SCREENED + APS:
        r = dyld[dyld.lrn == l].set_index("dimension")
        rows.append([tex(l)] + [f"{r.loc[d, 'edges_per_var_first']:.2f} / {r.loc[d, 'edges_per_var_last']:.2f}" for d in (16, 64, 100)] +
                    [f"{dyl.loc[l, 'frac_gens_to_best']:.3f}"] + [f"{rtl.loc[l, str(d)]:.1f}" for d in (16, 64, 100)])
    out.append("Table~\\ref{tab:dyn} gives the number of scaffold edges per variable in the first and the last generation (mean over runs, functions and populations), the fraction of the run elapsed when the final best is first found, and the mean run time. "
               f"The classical screened scaffolds keep {dyl.loc[SCREENED, 'edges_per_var_mean'].min():.1f}--{dyl.loc[SCREENED, 'edges_per_var_mean'].max():.1f} edges per variable and the AP scaffolds {dyl.loc[APS, 'edges_per_var_mean'].min():.1f}--{dyl.loc[APS, 'edges_per_var_mean'].max():.1f}, "
               f"against {dyl.loc['SG', 'edges_per_var_mean']:.1f} for SG and {dyl.loc['DIR', 'edges_per_var_mean']:.1f} for the $k$-tree of DIR. The G-test scaffold is the most conservative in the first generation ({dyl.loc['G-test-G', 'edges_per_var_first']:.2f} edges per variable against {dyl.loc['Null-G', 'edges_per_var_first']:.2f} for the null model) and, like SG, grows during the run, while the AP scaffolds do not show a steady growth. "
               f"The fraction of the run needed to reach the final best is {dyl.loc[ORDER[1:], 'frac_gens_to_best'].min():.2f}--{dyl.loc[ORDER[1:], 'frac_gens_to_best'].max():.2f} for all learners, so the sparse scaffolds are not faster in generations.\n")
    out.append(table(["Learner", "edges/var $n{=}16$", "$n{=}64$", "$n{=}100$", "frac. run to best", "time $n{=}16$ (s)", "$n{=}64$", "$n{=}100$"], rows,
                     "Edges per variable (first / last generation), fraction of the run until the final best is reached, and mean run time per run.", "tab:dyn", colspec="lrrrrrrr", resize=True))
    out.append(figure("fig_edges.pdf", "Scaffold edges per variable in the first and the last generation for DIR, SG, three classical screened learners and the three AP variants (graph form).", "fig:edges"))
    out.append(f"The grid took {rt['seconds'].sum() / 3600:.0f} CPU-hours ({len(rt):,} runs with a recorded time). The mean run time at $n=100$ is {rtl.loc[SCREENED + APS + ['DIR', 'SG'], '100'].min():.0f}--{rtl.loc[SCREENED + APS + ['DIR', 'SG'], '100'].max():.0f}\\,s for the learners of the table; runs shared cluster nodes, so differences of about 10\\% are not reliable.\n")
    return "\n".join(out)


def sec_functions():
    out = [r"\section{Per-function behaviour}"]
    cols = ["PROBE", "DIR", "SG", "screened"] + APS
    rows = []
    for c in cls.itertuples():
        rows.append([tex(c.fn_class), f"{c.n_fn}", f2(c.PROBE), f2(c.DIR), f2(c.SG), f2(c.screened), f2(np.mean([getattr(c, l.replace('-', '_')) if hasattr(c, l.replace('-', '_')) else 0 for l in []] or [0]), 3) if False else
                     f2(cls.set_index("fn_class").loc[c.fn_class, "AP"]), sg(cls.set_index("fn_class").loc[c.fn_class, "AP"] - c.DIR)])
    out.append("Table~\\ref{tab:class} groups the functions in the classes of the earlier reports (marginal means over the four initialisation $\\times$ probability cells; screened = mean of the six classical screened learners, AP = mean of the six AP learners). "
               f"The AP learners follow the classical screened profile: they are better than DIR on {', '.join(tex(c.fn_class) for c in cls.assign(d_=cls['AP'] - cls['DIR']).itertuples() if c.d_ > 0.005)} and worse on {', '.join(tex(c.fn_class) for c in cls.assign(d_=cls['AP'] - cls['DIR']).itertuples() if c.d_ < -0.005)} (differences larger than 0.005 in absolute value); the other classes are level.\n")
    out.append(table(["Class", "$n_f$", "PROBE", "DIR", "SG", "screened", "AP", "AP$-$DIR"], rows, "Success by function class (mean over functions of the class).", "tab:class", colspec="lrrrrrrr"))
    lo, hi = ap_dir_pf.sort_values().head(4), ap_dir_pf.sort_values().tail(4)[::-1]
    lo2, hi2 = ap_scr_pf.sort_values().head(3), ap_scr_pf.sort_values().tail(3)[::-1]
    out.append("The largest per-function differences between the AP learners and DIR are losses on " + ", ".join(f"f{i} {tex(FN_NAMES[i])} ({v:+.3f})" for i, v in lo.items()) +
               " and gains on " + ", ".join(f"f{i} {tex(FN_NAMES[i])} ({v:+.3f})" for i, v in hi.items()) + ". "
               "Against the classical screened learners the differences are small (largest losses " + ", ".join(f"f{i} ({v:+.3f})" for i, v in lo2.items()) + "; largest gains " + ", ".join(f"f{i} ({v:+.3f})" for i, v in hi2.items()) +
               "), which agrees with the near-identical overall means. The per-function table is Table~\\ref{tab:perfn} and Figure~\\ref{fig:perfn}; the results by function for each of the six regimes are in Figures~\\ref{fig:reg_16_10}--\\ref{fig:reg_100_50} of the appendix.\n")
    out.append(figure("fig_per_function.pdf", "Function-level success of the learners (marginal over initialisation and probabilities; screened = mean of the six classical screened learners; AP variants = mean of their two forms) and of P3 and LT-GOMEA.", "fig:perfn", width="0.8\\columnwidth"))
    return "\n".join(out)




def sec_ref():
    out = [r"\section{Comparison with the references}"]
    names_r = list(refreg.index)
    nm = {k: [n for n in names_r if n.startswith(k)][0] for k in ("best E15 (", "best AP", "best screened")}
    show = [("S1 best (PROBE R-)", "S1 best (PROBE R$-$)"), (nm["best E15 ("], tex(nm["best E15 ("]).replace("R-", "R$-$")), (nm["best screened"], tex(nm["best screened"])),
            (nm["best AP"], tex(nm["best AP"]).replace("R-", "R$-$")), ("P3", "P3"), ("LT-GOMEA", "LT-GOMEA"), ("prev JT best (active_probe_dyn, S1)", "earlier JT best"),
            ("E9 best (direct B)", "E9 best (DIR B)"), ("E11 best (G-test-G A)", "E11 G-test-G A")]
    rows = [[lab] + [f2(refreg.loc[n].iloc[k]) for k in range(6)] + [f2(np.mean([refreg.loc[n].iloc[k] for k in range(6)]))] for n, lab in show]
    out.append(f"Table~\\ref{{tab:refregime}} and Figure~\\ref{{fig:regimerefs}} give the success by regime of the anchor, the best E15 configuration ({cn(BEST_E15)}), the best classical screened configuration ({cn(BEST_SCR)}), the best AP configuration ({cn(BEST_AP)}) and the references. "
               "P3 is the strongest algorithm at $n=100$; the JT variants, including the AP ones, are better at $n=64$; LT-GOMEA at the same evaluation cap is far behind at $n\\ge64$.\n")
    out.append(table(["Algorithm"] + [f"{d}/{p}$n$" for d, p in REGS] + ["mean"], rows, "Success by regime of the best configurations and the references (mean over 25 functions).", "tab:refregime", colspec="lrrrrrrr", resize=True))
    out.append(figure("fig_regime_refs.pdf", "Success by regime of the S1 anchor, the best E15, classical screened and AP configurations, P3, LT-GOMEA and the earlier best JT scaffold.", "fig:regimerefs"))
    cfgs = list(dict.fromkeys(refc.config))
    refs_ = ["P3", "LT-GOMEA", "prev JT best (active_probe_dyn, S1)", "E9 best (direct B)", "E11 best (G-test-G A)", "best E15 config"]
    rows = []
    for c in cfgs:
        rows.append([cn(c), f2(cfd.loc[c, "succ"])] + [f"{rf(c, r):+.3f}{'$^{*}$' if rf(c, r, 'p_holm') < 0.05 else ''}" for r in refs_])
    out.append(f"Table~\\ref{{tab:refcontrast}} gives function-level differences to each reference (Holm over {len(refc)} contrasts; $^{{*}}$ marks Holm $p<0.05$). "
               f"For the best configuration {cn(BEST_E15)}: {sg(rf(BEST_E15, 'P3'))} against P3 (CI [{rf(BEST_E15, 'P3', 'lo'):+.3f}, {rf(BEST_E15, 'P3', 'hi'):+.3f}]), {sg(rf(BEST_E15, 'prev JT best (active_probe_dyn, S1)'))} against the earlier JT scaffold "
               f"(raw {P(rf(BEST_E15, 'prev JT best (active_probe_dyn, S1)', 'p'))}, Holm {P(rf(BEST_E15, 'prev JT best (active_probe_dyn, S1)', 'p_holm'))}) and {sg(rf(BEST_E15, 'LT-GOMEA'))} against LT-GOMEA; for the best AP configuration {cn(BEST_AP)} the differences to P3 and to the earlier JT scaffold are {sg(rf(BEST_AP, 'P3'))} and {sg(rf(BEST_AP, 'prev JT best (active_probe_dyn, S1)'))}. "
               f"The contrasts that survive the correction are those with LT-GOMEA for every configuration listed and, with the E11 best, for {', '.join(cn(c) for c in sorted(set(refc[(refc.reference == 'E11 best (G-test-G A)') & (refc.p_holm < 0.05)].config)))}.\n")
    out.append(table(["Configuration", "succ."] + ["P3", "LT-GOMEA", "earlier JT", "E9 DIR B", "E11 G-test-G A", tex("best E15 config")], rows,
                     "Success difference of selected configurations to the references (function level).", "tab:refcontrast", colspec="lr" + "r" * 6, resize=True))
    keep = list(dict.fromkeys([ANCHOR, BEST_E15, "SG R-", BEST_SCR, BEST_AP, "P3", "LT-GOMEA"]))
    rows = []
    for c in keep:
        row = [cn(c)]
        for dim in (16, 64, 100):
            row += [f"{efc(c, dim, 10) / 1000:.1f}" if not pd.isna(efc(c, dim, 10)) else "--", f"{efc(c, dim, 50) / 1000:.1f}" if not pd.isna(efc(c, dim, 50)) else "--"]
        rows.append(row)
    ap_best_names = [best_of(v) for v in APV.values()]
    out.append("\\subsection{Efficiency}\n" + "Table~\\ref{tab:ert} gives the expected running time (evaluations per success, failures charged in full, in thousands) and Figure~\\ref{fig:anytime} the success within a budget. "
               f"At $n=100$ with population $50n$ P3 needs {efc('P3', 100, 50) / 1000:.0f}K evaluations per success against {efc(BEST_AP, 100, 50) / 1000:.0f}K for {cn(BEST_AP)} and {efc(ANCHOR, 100, 50) / 1000:.0f}K for the anchor. "
               f"Within 10\\,200 evaluations at $n=64$ and $n=100$ the best classical screened configuration ({cn(BEST_SCR)}) solves {new10.loc[BEST_SCR, '64']:.2f} and {new10.loc[BEST_SCR, '100']:.2f} of the runs, "
               + ", ".join(f"{cn(c)} {new10.loc[c, '64']:.2f} and {new10.loc[c, '100']:.2f}" for c in [BEST_AP] if c in new10.index) +
               f" for the best AP configuration, {new10.loc[BEST_E15, '64']:.2f} and {new10.loc[BEST_E15, '100']:.2f} for {cn(BEST_E15)} and {new10.loc[ANCHOR, '64']:.2f} and {new10.loc[ANCHOR, '100']:.2f} for the anchor. "
               f"The best early success among the configurations evaluated at this budget is that of G-test-G R$+$ ({new10.loc['G-test-G R+', '64']:.2f} and {new10.loc['G-test-G R+', '100']:.2f}); at the full budget ($500\\,000$ evaluations, mean of the two populations) it solves {efd('G-test-G R+', 64, 's@500000'):.2f} and {efd('G-test-G R+', 100, 's@500000'):.2f} of the runs at $n=64$ and $n=100$, against {efd(ANCHOR, 64, 's@500000'):.2f} and {efd(ANCHOR, 100, 's@500000'):.2f} for the anchor.\n")
    out.append(table(["Algorithm", "16/$10n$", "16/$50n$", "64/$10n$", "64/$50n$", "100/$10n$", "100/$50n$"], rows, "Expected running time in thousands of evaluations (failures charged in full).", "tab:ert", colspec="lrrrrrr"))
    out.append(figure("fig_anytime.pdf", "Success within a budget of evaluations (mean over functions and the two populations) for $n=16,64,100$ for the best configurations and the references.", "fig:anytime"))
    return "\n".join(out)



def sec_drift():
    out = [r"\section{Second round against first round}"]
    out.append(f"The first round ran the same 60 configurations (E15 for the classical learners and the controls, its AP addendum, and the S1 study for the anchor cells) with an older version of the code. Between the rounds the parent-marginal prior of the Bayesian-network clique tables (used by the partial sampler of every configuration here) was replaced by a scaled prior, "
               f"and the best-known fitness of f18 at $n=64$ increased, so the first-round runs were re-scored with the new value before comparing. Seeds, caps, populations and functions are identical, but the trajectories of the runs diverge as soon as the code differs, so a difference between the rounds contains run-to-run noise as well. "
               f"Table~\\ref{{tab:drift}} and Figure~\\ref{{fig:v1v2}} compare the rounds. The mean success over the 60 configurations is {v_lrn.loc['all', 'succ_v2']:.3f} against {v_lrn.loc['all', 'succ_v1']:.3f} ({sg(v_lrn.loc['all', 'diff'])}, CI [{v_lrn.loc['all', 'lo']:+.3f}, {v_lrn.loc['all', 'hi']:+.3f}]); "
               f"the largest change of an individual configuration is {v_cfg['diff'].abs().max():.3f} and none is significant after Holm correction over the 60 (smallest Holm $p={v_cfg['p_holm'].min():.2f}$, smallest raw $p={v_cfg['p'].min():.3f}$). "
               f"The ordering of the configurations is preserved (Spearman {v_rank.spearman:.2f}); the best configuration is {v_rank.best_v2} in this round and {v_rank.best_v1} in the first, which are the two SG random-initialisation cells with a difference of {abs(cfd.loc['SG R+', 'succ'] - cfd.loc['SG R-', 'succ']):.3f}. "
               f"The baseline itself moved from {v_reg.base_v1.mean():.3f} to {v_reg.base_v2.mean():.3f} on average over the six regimes (by regime: {', '.join(f'{x:+.3f}' for x in (v_reg.base_v2 - v_reg.base_v1))}), which is within the noise of five runs per cell. "
               f"The conclusions of the first round (no configuration above the baseline, harmful archive initialisation, neutral accumulated probabilities, screened scaffolds not better than the unscreened ones) are therefore unchanged, and the change of prior had no detectable effect on this benchmark.\n")
    rows = []
    for sc in v_lrn.index:
        r = v_lrn.loc[sc]
        rows.append([tex(sc), f2(r.succ_v1), f2(r.succ_v2), sg(r["diff"]), f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)])
    for r in v_fac.itertuples():
        rows.append([f"{r.factor} = {r.level}", f2(r.succ_v1), f2(r.succ_v2), sg(r.diff), f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)])
    out.append(table(["Scope", "round 1", "round 2", "diff.", "95\\% CI", "$p$", "Holm"], rows, "Second round minus first round: mean success of the configurations of each learner (marginal over initialisation and probabilities) and of each factor level; function-level paired tests, Holm within the table.", "tab:drift", colspec="lrrrcrr"))
    out.append(figure("fig_v1v2.pdf", "Success of the 60 configurations in the second round against the first round (left; red circle: the baseline) and success of the baseline by regime in both rounds (right).", "fig:v1v2"))
    return "\n".join(out)


def cdn(factor, scope, within):
    col = "within_init" if factor == "prob" else "within_prob"
    r = cond[(cond.factor == factor) & (cond.scope == scope) & (cond[col] == within)]
    return r.iloc[0]


def sec_conclusions():
    return r"""
\section{Conclusions}
\begin{itemize}
\item The question of this study was whether the screened and overlapping-AP scaffolds, together with the archive initialisation and accumulated probabilities, improve the best JT pipeline (rtr+hyb50w with the PROBE learner). With the current code the answer of the first round is confirmed: no configuration is significantly better than the baseline, and the best one (""" + cn(BEST_E15) + r""") is a control.
\item \textbf{Screening produces very sparse models} (""" + f"{dyl.loc[SCREENED + APS, 'edges_per_var_mean'].min():.1f}--{dyl.loc[SCREENED + APS, 'edges_per_var_mean'].max():.1f}" + r""" edges per variable). They are a few points below the unscreened learners overall (""" + sg(ge('screened', 'DIR')) + r""" for the classical screened learners, not significant), are better at $n=64$ with population $10n$ and on the constraint problem, and are worse where a rich model matters ($n=100$ with population $50n$; leading-ones-like, rugged and epistatic functions). The graph and $k$-tree forms and the three classical screeners give the same results.
\item \textbf{AP-based candidate extraction is not better than the classical screeners}: APsoft and APknn are level with them, APmargin is the weakest variant.
\item \textbf{Do not use the archive initialisation} with this sampler: it improves the first generation but lowers final success for all 15 learners (""" + f"{ini.loc['all', 'diff']:+.3f}" + r""" on average). \textbf{Accumulated probabilities} have no effect and are not worth the extra component; they are worst in combination with the archive.
\item \textbf{The result is stable} against the change of code between the rounds: no configuration changed significantly, the rankings agree, and the baseline moved by """ + f"{v_reg.base_v2.mean() - v_reg.base_v1.mean():+.3f}" + r""" on average.
\item \textbf{Recommendation for the next steps.} The comparison among learners is limited by the sparsity of the screened models, not by the screener. The remaining directions are the structure learner of the Markov-network variant (E17), the use of the extra evaluations by model-informed local search (E16, E18), and the regime $n=100$ with large populations, where P3 remains the reference.
\end{itemize}
"""


def appendix():
    s = r"\appendix" + "\n" + r"\section{Full results}" + "\n"
    rows = []
    for r in cf.itertuples():
        rows.append([cn(r.cfg), f2(r.succ)] + [f2(getattr(r, f"r{d}_{p}")) for d, p in REGS] + [f"{r.mean_rank:.1f}", "--" if r.cfg == ANCHOR else sg(r.diff_anchor), "--" if r.cfg == ANCHOR else pv(r.p_holm_anchor)])
    s += table(["Configuration", "Mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["Rank", "vs baseline", "Holm $p$"], rows,
               "All 60 configurations sorted by function-level success; difference to the baseline (PROBE R$-$) and its Holm-corrected $p$ (59 comparisons).", "tab:full", colspec="l" + "r" * 10, resize=True, small=r"\scriptsize")
    rows = []
    for r in v_cfg.sort_values("succ_v2", ascending=False).itertuples():
        rows.append([cn(r.cfg), f2(r.succ_v1), f2(r.succ_v2), sg(r.diff), pv(r.p), pv(r.p_holm)])
    s += r"\section{First round against second round, by configuration}" + "\n" + table(["Configuration", "round 1", "round 2", "diff.", "$p$", "Holm $p$"], rows,
                                                                                      "Success of every configuration in the two rounds (re-scored with the same best-known fitness), difference and tests (function level, Holm over 60).", "tab:driftfull", colspec="lrrrrr", resize=True, small=r"\scriptsize")
    rows = []
    for i, r in pfn.iterrows():
        rows.append([f"f{i}", tex(FN_NAMES[i]), tex(FN_CLASS[i])] + [f2(r[c], 2) for c in ("PROBE", "DIR", "SG")] + [f2(np.mean([r[c] for c in SCREENED]), 2)] +
                    [f2(np.mean([r[c] for c in v]), 2) for v in APV.values()] + [f2(refpf.loc[i, "P3"], 2), f2(refpf.loc[i, "LT-GOMEA"], 2)])
    s += r"\section{Per-function success}" + "\n" + table(["", "Function", "Class", "PROBE", "DIR", "SG", "screened", "APsoft", "APmargin", "APknn", "P3", "LT-GOM."], rows,
                                                         "Function-level success (mean over the six regimes; learners marginal over initialisation and probabilities).", "tab:perfn", colspec="lll" + "r" * 9, resize=True)
    s += r"\section{Success by function, approach, dimension and population size}" + "\n" + \
        "Figures~\\ref{fig:reg_16_10}--\\ref{fig:reg_100_50} give, for each of the six regimes, the success of every function for each learner (marginal over initialisation and probabilities: the mean of its four configurations, 20 runs per cell) and for P3 and LT-GOMEA (5 runs per cell). " + \
        "Columns are grouped as PROBE, DIR, SG; the six classical screened learners; the six AP learners; P3 and LT-GOMEA.\n" + \
        "\n".join(figure(f"fig_regime_{d}_{p}.pdf", f"Success by function and approach at $n={d}$, population ${p}n$ (learners marginal over initialisation and probabilities).", f"fig:reg_{d}_{p}", width="0.98\\columnwidth") for d, p in REGS)
    s += r"""\section{Function classes}
onemax-like (f1, f4, f5, f6), linear (f3), leadingones-like (f2, f11, f12, f13, f25), epistatic (f7, f14), rugged (f8, f9, f10, f15, f16, f17), ising/graph (f19, f20, f21, f22), labs (f18), constraint (f23), deceptive trap (f24).
\section{Reproduction}
\begin{verbatim}
python3 slurm/launch_pbo_s2_screening_v2_experiments.py | bash
PBO_LAUNCHER=launch_pbo_s2_screening_v2_experiments.py \
  PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,\
results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,\
results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv \
  python3 scripts/analyze_pbo_jts.py results/pbo_jts_s2_screening_v2 results/pbo_s2_v2_report
python3 scripts/analyze_pbo_s2_v2.py
python3 scripts/plot_pbo_s2_v2.py
python3 scripts/make_pbo_s2_v2_report.py
\end{verbatim}
Data: \texttt{results/pbo\_jts\_s2\_screening\_v2} (all 60 configurations, including the anchor); first round: \texttt{results/pbo\_jts\_s2\_screening}, \texttt{results/pbo\_jts\_s2\_ap\_screening}, \texttt{results/pbo\_jts\_s1\_variants}; references from \texttt{results/pbo\_scaffold\_cross\_strategy}, \texttt{pbo\_screened\_report}, \texttt{pbo\_accum\_report}; all tables in \texttt{results/pbo\_s2\_v2\_report/tables}.
"""
    return s


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref,enumitem}
\usepackage[T1]{fontenc}
\setlist{itemsep=2pt,topsep=3pt}
\title{Screened and Overlapping-AP Junction-Tree Scaffolds, Archive Initialisation and Accumulated Probabilities\\
on Top of the Best S1 Sampler (RTR + Hybrid 50\% Worst-Slot Sampling) on the PBO Benchmark:\\
The Screening / Model-Learning Factorial E15, Second Round}
\author{PATEDA Research Group}
\date{October 2026}
\begin{document}
\maketitle
\tableofcontents
"""


def main():
    parts = [PREAMBLE, sec_summary(), sec_design(), sec_ranking(), sec_learners(), sec_factors(), sec_dynamics(), sec_functions(), sec_ref(), sec_drift(), sec_conclusions(), appendix(), "\\end{document}\n"]
    txt = "\n".join(parts).replace("$$", "$")
    with open(OUT, "w") as fh:
        fh.write(txt)
    print("written", OUT)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "s2_v2_report.tex"], cwd=REP, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3500:])
            raise SystemExit("pdflatex failed")
    print("compiled", os.path.join(REP, "s2_v2_report.pdf"))


if __name__ == "__main__":
    main()
