"""
make_pbo_s2_ap_report.py -- LaTeX report of the E15-AP addendum: the six overlapping-affinity-propagation (AP) screened scaffolds
(apsoft / apmargin / apknn x graph / k-tree) in the E15 factorial (learner x initialisation x probabilities) on the S1 best sampler
(rtr + hyb50w), analysed together with the E15 learners, the S1 anchor cells and the references P3 / LT-GOMEA / earlier JT scaffolds.

Prerequisites (in this order):
    S2_LEARNERS=ap PBO_LAUNCHER=launch_pbo_s2_screening_experiments.py \
      PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,results/pbo_s2_report/all_runs.csv \
      python3 scripts/analyze_pbo_jts.py results/pbo_jts_s2_ap_screening results/pbo_s2_ap_report
    python3 scripts/analyze_pbo_s2_ap.py
    python3 scripts/plot_pbo_s2_ap.py
Usage:  python3 scripts/make_pbo_s2_ap_report.py     # writes results/pbo_s2_ap_report/s2_ap_report.tex and compiles it
All numbers in the text are read from results/pbo_s2_ap_report/tables/*.csv.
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
REP = os.path.join(_ROOT, "results", "pbo_s2_ap_report")
TAB = os.path.join(REP, "tables")
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
OUT = os.path.join(REP, "s2_ap_report.tex")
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
rt_ap = rt[rt["lrn"].isin(APS)]
cf_ap = cf[cf["lrn"].isin(APS)]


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
def sec_summary():
    n_pos = int(((cf.p_anchor < 0.05) & (cf.diff_anchor > 0)).sum())
    n_neg_ap = int(((cf_ap.p_anchor < 0.05) & (cf_ap.diff_anchor < 0)).sum())
    n_neg_all = int(((cf.p_anchor < 0.05) & (cf.diff_anchor < 0)).sum())
    n_neg_ap_arch = int(((cf_ap.p_anchor < 0.05) & (cf_ap.diff_anchor < 0) & (cf_ap["init"] == "arch")).sum())
    min_holm = cf.loc[cf.cfg != ANCHOR, "p_holm_anchor"].min()
    best_var = {k: best_of(v) for k, v in APV.items()}
    return r"""
\section{Summary}
The previous study (E15) crossed six \emph{classical} screened junction-tree scaffolds (random null-model, G-test and MinLink screeners, each in the graph and the screened $k$-tree form) and two controls (DIR, SG)
with the archive initialisation and the accumulated probabilities, on top of the best S1 sampler (RTR + hybrid 50\% worst-slot sampling), and found that nothing beat the S1 anchor (PROBE R$-$). This addendum reports the
affinity-propagation part of the same grid, which was run later: three \emph{overlapping affinity propagation} (AP) candidate extractors --- \emph{APsoft} (softmax-fuzzy memberships), \emph{APmargin} (net-affinity margins) and \emph{APknn}
(exemplar-profile--weighted mutual information, top-$k$ per variable) --- each in the graph (G) and the screened $k$-tree (K) form: $6\times2\times2=24$ configurations on the 25 functions, $n\in\{16,64,100\}$, populations $10n,50n$, 5 runs per cell
(""" + f"{len(rt_ap):,}" + r""" runs, """ + f"{rt_ap['seconds'].sum() / 3600:.0f}" + r""" CPU-hours). All other components, seeds, caps and the success criterion are those of E15; the best-known fitness values coincide with the E15 ones, so the two experiments are directly comparable.
The analysis is the E15 analysis on the balanced $15\times2\times2=60$ factorial (the 6 AP learners, the 6 classical screened learners, DIR, SG and the PROBE anchor cells). The main findings are:
\begin{enumerate}
\item \textbf{The AP scaffolds do not improve on the best configurations.} The best AP configuration is \emph{""" + cn(BEST_AP) + r"""} (""" + f"{bap.succ:.3f}" + r""", """ + sg(bap.diff_anchor) + r""" against the anchor, """ + P(bap.p_anchor) + r"""); the overall best of the 60 configurations remains the control \emph{""" + cn(BEST_E15) + r"""} (""" + f"{be15.succ:.3f}" + r""", """ + sg(be15.diff_anchor) + r""" over the anchor, raw """ + P(be15.p_anchor) + r""", Holm """ + P(be15.p_holm_anchor) + r"""),
and the best classical screened configuration is \emph{""" + cn(BEST_SCR) + r"""} (""" + f"{cfd.loc[BEST_SCR, 'succ']:.3f}" + r"""). """ + f"{n_pos}" + r""" of the 59 configurations are nominally better than the anchor (raw $p<0.05$); """ + f"{n_neg_all}" + r""" are nominally worse, """ + f"{n_neg_ap}" + r""" of them AP configurations; after Holm correction the smallest $p$ is """ + f"{min_holm:.2f}" + r""".
\item \textbf{AP learners are level with the classical screened ones, and APmargin is the weak variant.} Marginal over initialisation and probabilities the six AP learners reach """ + f"{ge('AP', 'classical screened', 'succ_a'):.3f}" + r""" against """ + f"{ge('AP', 'classical screened', 'succ_b'):.3f}" + r""" for the classical screened learners (""" + sg(ge('AP', 'classical screened')) + r""", """ + P(ge('AP', 'classical screened', 'p')) + r""") and """ + f"{ge('AP', 'controls', 'succ_b'):.3f}" + r""" for the controls (""" + sg(ge('AP', 'controls')) + r""", """ + P(ge('AP', 'controls', 'p')) + r""", Holm """ + P(ge('AP', 'controls', 'p_holm')) + r""").
Between the variants, APsoft (""" + f"{var_mean(APV['APsoft']):.3f}" + r""") and APknn (""" + f"{var_mean(APV['APknn']):.3f}" + r""") are indistinguishable (""" + sg(ge('APknn', 'APsoft')) + r"""), while APmargin (""" + f"{var_mean(APV['APmargin']):.3f}" + r""") is lower than both (APsoft $-$ APmargin """ + sg(ge('APsoft', 'APmargin')) + r""", Holm """ + P(ge('APsoft', 'APmargin', 'p_holm')) + r"""; APknn $-$ APmargin """ + sg(ge('APknn', 'APmargin')) + r""", Holm """ + P(ge('APknn', 'APmargin', 'p_holm')) + r""").
The graph and the $k$-tree forms are again indistinguishable (differences $\le""" + f"{form['diff'].abs().max():.3f}" + r"""$).
\item \textbf{AP scaffolds sit between the classical screened scaffolds and the dense ones in density, and do not show a steady growth.} They keep """ + f"{dyl.loc[APS, 'edges_per_var_mean'].min():.1f}" + r"""--""" + f"{dyl.loc[APS, 'edges_per_var_mean'].max():.1f}" + r""" edges per variable on average (G-test: """ + f"{dyl.loc['G-test-G', 'edges_per_var_mean']:.1f}" + r""", SG: """ + f"{dyl.loc['SG', 'edges_per_var_mean']:.1f}" + r""", DIR: """ + f"{dyl.loc['DIR', 'edges_per_var_mean']:.1f}" + r""") and the count changes little between the first and the last generation (Table~\ref{tab:dyn}).
Like the classical screened learners they are the best at $n=64$ with population $10n$ (APknn-K """ + f"{lrg(['APknn-K'], 64, 10):.3f}" + r""" against """ + f"{lrg(['DIR'], 64, 10):.3f}" + r""" for DIR and """ + f"{lrg(['PROBE'], 64, 10):.3f}" + r""" for PROBE) and the worst at $n=100$ with $50n$ (""" + f"{lrg(['APknn-K'], 100, 50):.3f}" + r""" against """ + f"{lrg(['DIR'], 100, 50):.3f}" + r""" for DIR), and better on the constraint problem f23.
\item \textbf{Initialisation and probabilities behave as in E15.} The archive initialisation lowers success for all AP learners (AP together: """ + f"{ini.loc['AP', 'diff']:+.3f}" + r""", Holm """ + P(ini.loc['AP', 'p_holm']) + r"""; over the 60 configurations """ + f"{ini.loc['all', 'diff']:+.3f}" + r""", Holm """ + P(ini.loc['all', 'p_holm']) + r"""); """ + f"{n_neg_ap_arch}" + r""" of the """ + f"{n_neg_ap}" + r""" AP configurations nominally worse than the anchor use it.
Accumulated probabilities are neutral for the AP learners (""" + f"{prb.loc['AP', 'diff']:+.3f}" + r"""). A main-effects model explains """ + f"{100 * addf.r2_additive:.0f}" + r"""\% of the variation among the 60 configurations.
\item \textbf{Against the references.} The best AP configuration is level with P3 (""" + sg(rf(BEST_AP, 'P3')) + r""", CI [""" + f"{rf(BEST_AP, 'P3', 'lo'):+.3f}, {rf(BEST_AP, 'P3', 'hi'):+.3f}" + r"""]) and far above LT-GOMEA (""" + sg(rf(BEST_AP, 'LT-GOMEA')) + r"""). P3 remains better at $n=100$ (""" + f"{refreg.loc['P3'].iloc[4]:.2f}" + r""" and """ + f"{refreg.loc['P3'].iloc[5]:.2f}" + r""" against """ + f"{refreg.loc[[i for i in refreg.index if i.startswith('best AP')][0]].iloc[4]:.2f}" + r""" and """ + f"{refreg.loc[[i for i in refreg.index if i.startswith('best AP')][0]].iloc[5]:.2f}" + r""" for the best AP configuration) and needs fewer evaluations per success there.
\end{enumerate}
"""


def sec_design():
    return r"""
\section{Experimental design}
\subsection{What was run}
The grid is that of \texttt{slurm/launch\_pbo\_s2\_screening\_experiments.py} with \texttt{S2\_LEARNERS=ap} (3\,600 jobs, 18\,000 runs, seeds 1--5; output \texttt{results/pbo\_jts\_s2\_ap\_screening}). The pipeline is the one of E15:
restricted tournament replacement; hybrid sampler with 50\% full-model rows in the worst slots and 50\% partial samples (one clique per solution); truncation selection with proportional weights; one MPC per generation; $k=8$; evaluation cap $101\times$ population.
Learners (all use the \texttt{direct} mutual-information pipeline followed by a post-selection screening of the candidate dependencies, as the classical screened scaffolds of E15):
\begin{center}\small
\begin{tabular}{p{2.6cm}p{11.8cm}}
\toprule
Learner & Candidate extraction \\
\midrule
APsoft & Softmax-fuzzy overlapping affinity propagation (Algorithm 1): soft memberships over the converged exemplars from the net affinities $u_{ik}=a(i,k)+r(i,k)$; a variable is admitted to every cluster above an adaptive threshold. \\
APmargin & Net-affinity margin extraction (Algorithm 2): the margin $\Delta(i,k)=\max_m u_{im}-u_{ik}$ between the winning exemplar and the alternatives; variables with a small relative margin are admitted to several clusters. \\
APknn & Exemplar-centric proximity ranking (Algorithm 3): AP only finds the exemplars; mutual information is modulated by the profile products, $S(i,j)=I(X_i;X_j)\,(\alpha+(1-\alpha)\langle w_i,w_j\rangle)$, and the top-$k$ candidates per variable are kept. \\
Form & G = the screened dependency graph is the scaffold (fallback to the screened $k$-tree when its treewidth exceeds $k$); K = screened $k$-tree. Names: APsoft-G, APsoft-K, APmargin-G, APmargin-K, APknn-G, APknn-K. \\
\bottomrule
\end{tabular}
\end{center}
Initialisation (R: random; A: archive) and probabilities ($-$: current; $+$: accumulated $0.8/0.2$) are as in E15. Configurations are named \emph{learner} followed by the initialisation letter and the probability sign.
\subsection{Combined analysis and statistics}
The AP runs are analysed together with the 24\,000 runs of E15 and the 3\,000 anchor runs of S1 (PROBE with the same sampler, four initialisation $\times$ probability cells), giving a balanced $15\times2\times2=60$ factorial.
Statistics are those of E15: the unit is the function (success averaged over the six regimes), paired Wilcoxon tests over the 25 functions, bootstrap 95\% intervals over functions, Holm correction within each family of contrasts, Friedman test for rankings.
A \emph{learner effect} is the marginal mean over the four initialisation $\times$ probability cells. With five runs per cell a function-level difference has a standard error of roughly 0.03--0.05, and the Holm corrections here (59 configuration contrasts, 20 scopes) are severe.
Because the contrasts were extended with respect to E15 (the anchor comparison has 59 instead of 35 tests), E15 numbers quoted below are recomputed in this combined analysis and may differ in the Holm column from the E15 report.
\subsection{References}
P3 and LT-GOMEA and the earlier JT scaffold (\texttt{jt\_scaffold\_active\_probe\_dyn}) at the same cap; the best configurations of E9 (\texttt{direct} B and Null-G A) and E11 (G-test-G A); and the best E15 configuration (""" + cn(BEST_E15) + r""").
"""


def sec_ranking():
    out = [r"\section{Overall ranking of the configurations}"]
    ap_rank = cf.reset_index(drop=True)
    ap_idx = ap_rank.index[ap_rank["lrn"].isin(APS)]
    out.append(f"Figure~\\ref{{fig:grid}} and Table~\\ref{{tab:full}} (appendix) give the success of the 60 configurations. The Friedman test over the 25 functions rejects equal performance ({P(fr.friedman_p)}). "
               f"The best AP configuration, {cn(BEST_AP)} ({bap.succ:.3f}), is ranked {int(ap_idx[0]) + 1} of 60, the anchor ({anc.succ:.3f}) is ranked {int(ap_rank.index[ap_rank.cfg == ANCHOR][0]) + 1}; "
               f"the best AP configuration of each variant is " + ", ".join(f"{cn(best_of(v))} ({cfd.loc[best_of(v), 'succ']:.3f})" for v in APV.values()) + ". "
               f"Among the 24 AP configurations {int((cf_ap['init'] == 'rand').sum() and (ap_rank.loc[ap_idx[:12], 'init'] == 'rand').sum())} of the 12 best use the random initialisation, and the six worst of all 60 configurations include "
               f"{int(ap_rank.tail(6)['lrn'].isin(APS).sum())} AP configurations (all APmargin). No configuration other than the nominally better SG R$-$ ({cfd.loc['SG R-', 'succ']:.3f}) is above the anchor by more than {cf[(cf.cfg != 'SG R-') & (cf.diff_anchor > 0)].diff_anchor.max():.3f}.\n")
    out.append(figure("fig_grid.pdf", "Success rate (mean over 25 functions and six regimes) of the 60 configurations; the red square is the anchor (PROBE R$-$).", "fig:grid", width="0.8\\columnwidth"))
    out.append(figure("fig_configs.pdf", "Success change over the anchor (PROBE R$-$) of the 24 AP configurations and, for orientation, of PROBE R$-$, DIR R$-$, SG R$-$ and G-test-G R$+$, with function-level bootstrap 95\\% intervals (colours: grey PROBE, green DIR, purple SG, orange classical screened, yellow APsoft, light blue APmargin, blue APknn).", "fig:configs", width="0.78\\columnwidth"))
    rows = []
    for (d, p), rr in zip(REGS, rtests.itertuples()):
        rows.append([f"$n{{=}}{d}$, {p}$n$", f2(rr.anchor), f"{cn(rr.best_mean_cfg)} ({rr.best_mean:.3f})", f"{cn(rr.worst_mean_cfg)} ({rr.worst_mean:.3f})", pv(rr.friedman_p)])
    out.append("Table~\\ref{tab:regimebest} gives the best and the worst configuration by regime. The worst configurations are mostly APmargin with the archive initialisation; the best differ among regimes, as in E15.\n")
    out.append(table(["Regime", "anchor", "best configuration (mean)", "worst configuration (mean)", "Friedman $p$"], rows,
                     "Best and worst configuration by regime (mean success over the 25 functions; 60 configurations).", "tab:regimebest", colspec="lrllr"))
    return "\n".join(out)


def sec_learners():
    out = [r"\section{AP learners}"]
    rows = []
    for l in ORDER:
        r = lrn.loc[l]
        rows.append([tex(l), f2(r.succ)] + [f2(r[f"r{d}_{p}"]) for d, p in REGS] +
                    ["--" if l == "PROBE" else sg(r.diff_PROBE), "--" if l == "DIR" else sg(r.diff_DIR), "--" if l == "SG" else sg(r.diff_SG),
                     "--" if l == "SG" else pv(r.holm_SG)])
    out.append(f"Table~\\ref{{tab:learners}} gives each of the 15 learners marginal over the four initialisation $\\times$ probability cells, in total and by regime, with the contrasts to PROBE, DIR and SG (function level; Holm over the 14 contrasts of each reference). "
               f"The AP learners lie between {min(L(l, 'succ') for l in APS):.3f} and {max(L(l, 'succ') for l in APS):.3f}; the classical screened learners between {min(L(l, 'succ') for l in SCREENED):.3f} and {max(L(l, 'succ') for l in SCREENED):.3f}; "
               f"PROBE, DIR and SG between {min(L(l, 'succ') for l in ('PROBE', 'DIR', 'SG')):.3f} and {max(L(l, 'succ') for l in ('PROBE', 'DIR', 'SG')):.3f}. "
               f"APmargin-G and APmargin-K are nominally worse than all three controls (raw $p$ between {min(L(l, f'p_{c}') for l in ('APmargin-G', 'APmargin-K') for c in ('PROBE', 'DIR', 'SG')):.3f} and {max(L(l, f'p_{c}') for l in ('APmargin-G', 'APmargin-K') for c in ('PROBE', 'DIR', 'SG')):.3f}) but not after Holm correction "
               f"(smallest Holm $p$ against SG: {min(L(l, 'holm_SG') for l in ('APmargin-G', 'APmargin-K')):.2f}); no other AP learner differs from the controls.\n")
    out.append(table(["Learner", "mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["vs PROBE", "vs DIR", "vs SG", "Holm vs SG"], rows,
                     "Learner marginal means (over initialisation and probabilities) by regime, and contrasts to PROBE, DIR and SG.", "tab:learners", colspec="lr" + "r" * 10, resize=True))
    out.append(figure("fig_learner_regime.pdf", "Success by regime of PROBE, DIR, SG, the mean of the six classical screened learners and the three AP variants (each the mean of its two forms), marginal over initialisation and probabilities.", "fig:learnerregime"))
    out.append(r"\subsection{Variants, forms and families}" + "\n" +
               f"The group contrasts of Table~\\ref{{tab:groups}} separate the three AP variants. APsoft ({ge('APsoft', 'APmargin', 'succ_a'):.3f}) and APknn ({ge('APknn', 'APmargin', 'succ_a'):.3f}) are above APmargin ({ge('APsoft', 'APmargin', 'succ_b'):.3f}) by {ge('APsoft', 'APmargin'):.3f} and {ge('APknn', 'APmargin'):.3f} "
               f"(Holm $p$ {ge('APsoft', 'APmargin', 'p_holm'):.3f} and {ge('APknn', 'APmargin', 'p_holm'):.3f}); these are the only group contrasts of Table~\\ref{{tab:groups}} that survive the correction, and they concern the difference among AP variants, not a gain over the references. "
               f"APmargin is also the variant with the longest run to the final best ({dyl.loc[['APmargin-G', 'APmargin-K'], 'frac_gens_to_best'].mean():.2f} of the run against {dyl.loc[['APsoft-G', 'APsoft-K', 'APknn-G', 'APknn-K'], 'frac_gens_to_best'].mean():.2f} for the other two AP variants). "
               f"The number of edges it keeps ({dyl.loc[['APmargin-G', 'APmargin-K'], 'edges_per_var_mean'].mean():.2f} per variable) is close to that of APsoft ({dyl.loc[['APsoft-G', 'APsoft-K'], 'edges_per_var_mean'].mean():.2f}) and APknn ({dyl.loc[['APknn-G', 'APknn-K'], 'edges_per_var_mean'].mean():.2f}), so the density alone does not explain the difference; which dependencies it selects was not examined here. "
               f"The graph and the $k$-tree forms do not differ in any variant (differences between {form['diff'].min():+.3f} and {form['diff'].max():+.3f}, Holm $p\\ge{form['p_holm'].min():.2f}$). "
               f"AP learners together are {sg(ge('AP', 'classical screened'))} against the classical screened learners ({P(ge('AP', 'classical screened', 'p'))}); excluding APmargin the AP learners average {np.mean([L(l, 'succ') for l in APV['APsoft'] + APV['APknn']]):.3f}, against {np.mean([L(l, 'succ') for l in SCREENED]):.3f} for the classical screened learners.\n")
    gr = [("AP", "classical screened"), ("AP", "controls"), ("AP", "DIR"), ("AP", "SG"), ("AP", "PROBE"), ("APsoft", "APmargin"), ("APknn", "APmargin"), ("APknn", "APsoft"), ("AP graph", "AP k-tree"),
          ("classical screened", "DIR") if False else ("screened", "DIR"), ("MinLink", "Null")]
    rows = []
    for a, b in gr:
        r = grp[(grp.group_a == a) & (grp.group_b == b)]
        if len(r):
            r = r.iloc[0]
            rows.append([tex(a), tex(b), f2(r.succ_a), f2(r.succ_b), sg(r["diff"]), f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)])
    out.append(table(["Group A", "Group B", "A", "B", "A$-$B", "95\\% CI", "$p$", "Holm"], rows,
                     "Group contrasts (function level; Holm over the 19 contrasts of the family).", "tab:groups", colspec="llrrrcrr"))
    out.append(r"\subsection{Regimes}" + "\n" +
               f"As for the classical screened learners the AP learners are best where the population is small relative to the dimension: at $n=64$ with $10n$ APknn-K reaches {lrg(['APknn-K'], 64, 10):.3f} and APsoft-K {lrg(['APsoft-K'], 64, 10):.3f}, against {lrg(['DIR'], 64, 10):.3f} (DIR), {lrg(['SG'], 64, 10):.3f} (SG) and {lrg(['PROBE'], 64, 10):.3f} (PROBE), "
               f"and the classical screened mean is {lrg(SCREENED, 64, 10):.3f}. At $n=100$ with $50n$ they fall to {min(lrg(v, 100, 50) for v in (APV['APsoft'], APV['APknn'])):.3f}--{max(lrg(v, 100, 50) for v in (APV['APsoft'], APV['APknn'])):.3f} (APsoft and APknn; APmargin {lrg(APV['APmargin'], 100, 50):.3f}), below DIR and SG ({lrg(['DIR'], 100, 50):.3f}, {lrg(['SG'], 100, 50):.3f}) and PROBE ({lrg(['PROBE'], 100, 50):.3f}).\n")
    return "\n".join(out)


def sec_factors():
    out = [r"\section{Initialisation and probabilities}"]
    rows = []
    for sc in ["all"] + APS + ["AP", "screened", "controls (DIR, SG)"]:
        a, b = ini.loc[sc], prb.loc[sc]
        rows.append([tex(sc), f2(a.succ_vs), f2(a.succ), sg(a["diff"]), f"[{a.lo:+.3f}, {a.hi:+.3f}]", pv(a.p_holm),
                     f2(b.succ_vs), f2(b.succ), sg(b["diff"]), f"[{b.lo:+.3f}, {b.hi:+.3f}]", pv(b.p_holm)])
    out.append(f"Table~\\ref{{tab:factors}} gives the effect of the archive initialisation and of the accumulated probabilities, marginal over the other factor (Holm over the 20 scopes of each factor); Figure~\\ref{{fig:effects}} shows all 15 learners.\n")
    out.append(table(["Scope", "rand", "arch", "diff.", "95\\% CI", "Holm", "none", "acc", "diff.", "95\\% CI", "Holm"], rows,
                     "Initialisation (random $\\to$ archive, left) and probabilities (current $\\to$ accumulated, right).", "tab:factors", colspec="lrrrcrrrrcr", resize=True))
    out.append(figure("fig_effects.pdf", "Effect of the archive initialisation (left) and of the accumulated probabilities (right) by learner, with function-level bootstrap 95\\% intervals.", "fig:effects"))
    ap_i = ini.loc[APS, "diff"]
    out.append(r"\subsection{Archive initialisation}" + "\n" +
               f"All six AP learners lose with the archive initialisation (between {ap_i.max():.3f} and {ap_i.min():.3f}; AP together {ini.loc['AP', 'diff']:+.3f}, CI [{ini.loc['AP', 'lo']:+.3f}, {ini.loc['AP', 'hi']:+.3f}], Holm {P(ini.loc['AP', 'p_holm'])}), as do the nine learners of E15; "
               f"over the 15 learners the effect is {ini.loc['all', 'diff']:+.3f} (CI [{ini.loc['all', 'lo']:+.3f}, {ini.loc['all', 'hi']:+.3f}], Holm {P(ini.loc['all', 'p_holm'])}). Individually only SG (Holm {P(ini.loc['SG', 'p_holm'])}) is established after correction; "
               f"the effect for AP learners is of the same size as for the classical screened learners ({ini.loc['screened', 'diff']:+.3f}; difference {lx('AP vs classical screened', 'init'):+.3f}, {P(lx('AP vs classical screened', 'init', 'p'))}). "
               f"Over the whole grid the archive gives a better first-generation best in {100 * g0['frac_best_arch_gt'].min():.0f}--{100 * g0['frac_best_arch_gt'].max():.0f}\\% of the paired cells (by dimension), and a faster start does not turn into a better final result, as in E15.\n")
    out.append(r"\subsection{Accumulated probabilities}" + "\n" +
               f"For the AP learners the accumulated probabilities change success by {prb.loc['AP', 'diff']:+.3f} (CI [{prb.loc['AP', 'lo']:+.3f}, {prb.loc['AP', 'hi']:+.3f}]); the individual learners range between {prb.loc[APS, 'diff'].min():+.3f} and {prb.loc[APS, 'diff'].max():+.3f}. "
               f"The controls lose {prb.loc['controls (DIR, SG)', 'diff']:+.3f} (raw {P(prb.loc['controls (DIR, SG)', 'p'])}, Holm {P(prb.loc['controls (DIR, SG)', 'p_holm'])}); the AP learners therefore gain {lx('AP vs controls (DIR, SG)', 'prob'):+.3f} relative to the controls "
               f"(raw {P(lx('AP vs controls (DIR, SG)', 'prob', 'p'))}, Holm {P(lx('AP vs controls (DIR, SG)', 'prob', 'p_holm'))}), the same pattern and about the same size as for the classical screened learners ({lx('screened vs controls (DIR, SG)', 'prob'):+.3f}), but not established. "
               f"The interaction between initialisation and probabilities is {ixp.loc['AP', 'interaction']:+.3f} for the AP learners (raw {P(ixp.loc['AP', 'p'])}) and {ixp.loc['all', 'interaction']:+.3f} overall.\n")
    out.append(r"\subsection{Additivity}" + "\n" +
               f"A model with an effect for each learner, for the archive initialisation and for the accumulated probabilities explains {100 * addf.r2_additive:.1f}\\% of the variance of the 60 configuration means (largest residual {addf.max_abs_residual:.3f}); "
               f"adding a probability effect and an initialisation effect specific to the screened and AP learners raises it to {100 * addf.r2_plus_class_interactions:.1f}\\%.\n")
    return "\n".join(out)


def sec_dynamics():
    out = [r"\section{Scaffold density, run time and dynamics}"]
    rows = []
    for l in ["DIR", "SG"] + SCREENED + APS:
        r = dyld[dyld.lrn == l].set_index("dimension")
        rows.append([tex(l)] + [f"{r.loc[d, 'edges_per_var_first']:.2f} / {r.loc[d, 'edges_per_var_last']:.2f}" for d in (16, 64, 100)] +
                    [f"{dyl.loc[l, 'frac_gens_to_best']:.3f}"] + [f"{rtl.loc[l, str(d)]:.1f}" for d in (16, 64, 100)])
    out.append("Table~\\ref{tab:dyn} gives the scaffold edges per variable in the first and the last generation (mean over runs, functions and populations), the fraction of the run elapsed when the final best is first found, and the mean run time. "
               f"The AP scaffolds keep {dyl.loc[APS, 'edges_per_var_mean'].min():.1f}--{dyl.loc[APS, 'edges_per_var_mean'].max():.1f} edges per variable: more than the G-test ({dyl.loc['G-test-G', 'edges_per_var_mean']:.1f}), MinLink ({dyl.loc['MinLink-G', 'edges_per_var_mean']:.1f}) and null-model ({dyl.loc['Null-G', 'edges_per_var_mean']:.1f}) screeners, fewer than SG ({dyl.loc['SG', 'edges_per_var_mean']:.1f}) and far fewer than the $k$-tree of DIR ({dyl.loc['DIR', 'edges_per_var_mean']:.1f}). "
               "The AP edge counts do not show the steady growth during the run of the SG and G-test scaffolds; the direction of their change depends on the variant and on the dimension. "
               "Rows for DIR, SG and the classical screened learners are the E15 runs, shown for comparison.\n")
    out.append(table(["Learner", "edges/var $n{=}16$", "$n{=}64$", "$n{=}100$", "frac. run to best", "time $n{=}16$ (s)", "$n{=}64$", "$n{=}100$"], rows,
                     "Edges per variable (first / last generation), fraction of the run until the final best is reached, and mean run time per run.", "tab:dyn", colspec="lrrrrrrr", resize=True))
    out.append(figure("fig_edges.pdf", "Scaffold edges per variable in the first and the last generation for DIR, SG, three classical screened learners and the three AP variants (graph form).", "fig:edges"))
    out.append(f"The AP grid took {rt_ap['seconds'].sum() / 3600:.0f} CPU-hours ({len(rt_ap):,} runs); the mean run time at $n=100$ is {rtl.loc[APS, '100'].min():.0f}--{rtl.loc[APS, '100'].max():.0f}\\,s for the AP learners and {rtl.loc[SCREENED + ['DIR', 'SG'], '100'].min():.0f}--{rtl.loc[SCREENED + ['DIR', 'SG'], '100'].max():.0f}\\,s for the E15 learners. "
               "Runs shared cluster nodes, so differences of about 10\\% are not reliable; the AP extraction does not make the runs noticeably more expensive.\n")
    return "\n".join(out)


def sec_functions():
    out = [r"\section{Per-function behaviour}"]
    cols = ["PROBE", "DIR", "SG", "screened"] + APS
    rows = []
    for c in cls.itertuples():
        rows.append([tex(c.fn_class), f"{c.n_fn}", f2(c.PROBE), f2(c.DIR), f2(c.SG), f2(c.screened), f2(np.mean([getattr(c, l.replace('-', '_')) if hasattr(c, l.replace('-', '_')) else 0 for l in []] or [0]), 3) if False else
                     f2(cls.set_index("fn_class").loc[c.fn_class, "AP"]), sg(cls.set_index("fn_class").loc[c.fn_class, "AP"] - c.DIR)])
    out.append("Table~\\ref{tab:class} groups the functions in the classes of the earlier reports (marginal means over the four initialisation $\\times$ probability cells; screened = mean of the six classical screened learners, AP = mean of the six AP learners). "
               "The AP learners follow the classical screened profile: better than DIR on the constraint problem (f23) and the Ising/graph functions, worse on the leading-ones-like, rugged, epistatic and linear functions; onemax-like functions are solved by all.\n")
    out.append(table(["Class", "$n_f$", "PROBE", "DIR", "SG", "screened", "AP", "AP$-$DIR"], rows, "Success by function class (mean over functions of the class).", "tab:class", colspec="lrrrrrrr"))
    lo, hi = ap_dir_pf.sort_values().head(4), ap_dir_pf.sort_values().tail(4)[::-1]
    lo2, hi2 = ap_scr_pf.sort_values().head(3), ap_scr_pf.sort_values().tail(3)[::-1]
    out.append("The largest per-function differences between the AP learners and DIR are losses on " + ", ".join(f"f{i} {tex(FN_NAMES[i])} ({v:+.3f})" for i, v in lo.items()) +
               " and gains on " + ", ".join(f"f{i} {tex(FN_NAMES[i])} ({v:+.3f})" for i, v in hi.items()) + ". "
               "Against the classical screened learners the differences are small (largest losses " + ", ".join(f"f{i} ({v:+.3f})" for i, v in lo2.items()) + "; largest gains " + ", ".join(f"f{i} ({v:+.3f})" for i, v in hi2.items()) +
               "), which agrees with the near-identical overall means. The per-function table is Table~\\ref{tab:perfn} and Figure~\\ref{fig:perfn}.\n")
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
               f"For the best AP configuration: {sg(rf(BEST_AP, 'P3'))} against P3 (CI [{rf(BEST_AP, 'P3', 'lo'):+.3f}, {rf(BEST_AP, 'P3', 'hi'):+.3f}]), {sg(rf(BEST_AP, 'prev JT best (active_probe_dyn, S1)'))} against the earlier JT scaffold "
               f"(raw {P(rf(BEST_AP, 'prev JT best (active_probe_dyn, S1)', 'p'))}, Holm {P(rf(BEST_AP, 'prev JT best (active_probe_dyn, S1)', 'p_holm'))}) and {sg(rf(BEST_AP, 'best E15 config'))} against {cn(BEST_E15)}. "
               f"The contrasts that survive the correction are those with LT-GOMEA for every configuration listed and, with the E11 best, for {', '.join(cn(c) for c in sorted(set(refc[(refc.reference == 'E11 best (G-test-G A)') & (refc.p_holm < 0.05)].config)))}.\n")
    out.append(table(["Configuration", "succ."] + ["P3", "LT-GOMEA", "earlier JT", "E9 DIR B", "E11 G-test-G A", tex("best E15 config")], rows,
                     "Success difference of selected configurations to the references (function level).", "tab:refcontrast", colspec="lr" + "r" * 6, resize=True))
    keep = list(dict.fromkeys([ANCHOR, "SG R-", BEST_SCR] + [best_of(v) for v in APV.values()] + ["P3", "LT-GOMEA"]))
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
               f" for the best AP configuration, and {new10.loc[ANCHOR, '64']:.2f} and {new10.loc[ANCHOR, '100']:.2f} for the anchor; the AP configurations do not share the early advantage of the G-test scaffold with accumulated probabilities.\n")
    out.append(table(["Algorithm", "16/$10n$", "16/$50n$", "64/$10n$", "64/$50n$", "100/$10n$", "100/$50n$"], rows, "Expected running time in thousands of evaluations (failures charged in full).", "tab:ert", colspec="lrrrrrr"))
    out.append(figure("fig_anytime.pdf", "Success within a budget of evaluations (mean over functions and the two populations) for $n=16,64,100$; the best configuration of each AP variant.", "fig:anytime"))
    return "\n".join(out)


def sec_conclusions():
    return r"""
\section{Conclusions}
\begin{itemize}
\item The question was whether candidate dependencies extracted by overlapping affinity propagation give better screened scaffolds than the classical screeners. In this benchmark they do not: the AP learners are level with the classical screened learners
(""" + sg(ge('AP', 'classical screened')) + r""", not significant) and """ + f"{abs(ge('AP', 'controls')):.3f}" + r""" below the unscreened controls on average (not significant after correction); no AP configuration is better than the S1 anchor or than the E15 best (""" + cn(BEST_E15) + r""").
\item \textbf{APsoft and APknn behave like the classical screened scaffolds} (about two edges per variable; better at $n=64$ with $10n$ and on the constraint problem, worse at $n=100$ with $50n$ and on leading-ones-like and rugged functions). \textbf{APmargin is the weakest} and the only variant statistically separated from the others (after correction).
\item \textbf{The form (graph or $k$-tree), the archive initialisation and the accumulated probabilities have the same effects as in E15}: no form effect, a loss of about """ + f"{abs(ini.loc['AP', 'diff']):.3f}" + r""" with the archive initialisation, and a neutral effect of the accumulated probabilities for the screened and AP learners.
\item The conclusion of E15 stands: the recommended JT configuration remains random initialisation and current probabilities with the unscreened learners; screened scaffolds, classical or AP-based, are an option for small populations relative to the dimension, and P3 is still the reference at $n=100$.
\item The AP extractors were run with the fixed settings of the implementation; their parameters (preference, damping, thresholds, $\alpha$ of APknn) were not varied in this study and could change this ranking.
\end{itemize}
"""


def appendix():
    s = r"\appendix" + "\n" + r"\section{Full results}" + "\n"
    rows = []
    for r in cf.itertuples():
        rows.append([cn(r.cfg), f2(r.succ)] + [f2(getattr(r, f"r{d}_{p}")) for d, p in REGS] + [f"{r.mean_rank:.1f}", "--" if r.cfg == ANCHOR else sg(r.diff_anchor), "--" if r.cfg == ANCHOR else pv(r.p_holm_anchor)])
    s += table(["Configuration", "Mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["Rank", "vs anchor", "Holm $p$"], rows,
               "All 60 configurations sorted by function-level success; difference to the anchor (PROBE R$-$) and its Holm-corrected $p$ (59 comparisons).", "tab:full", colspec="l" + "r" * 10, resize=True, small=r"\scriptsize")
    rows = []
    for i, r in pfn.iterrows():
        rows.append([f"f{i}", tex(FN_NAMES[i]), tex(FN_CLASS[i])] + [f2(r[c], 2) for c in ("PROBE", "DIR", "SG")] + [f2(np.mean([r[c] for c in SCREENED]), 2)] +
                    [f2(np.mean([r[c] for c in v]), 2) for v in APV.values()] + [f2(refpf.loc[i, "P3"], 2), f2(refpf.loc[i, "LT-GOMEA"], 2)])
    s += r"\section{Per-function success}" + "\n" + table(["", "Function", "Class", "PROBE", "DIR", "SG", "screened", "APsoft", "APmargin", "APknn", "P3", "LT-GOM."], rows,
                                                         "Function-level success (mean over the six regimes; learners marginal over initialisation and probabilities).", "tab:perfn", colspec="lll" + "r" * 9, resize=True)
    s += r"""\section{Function classes}
onemax-like (f1, f4, f5, f6), linear (f3), leadingones-like (f2, f11, f12, f13, f25), epistatic (f7, f14), rugged (f8, f9, f10, f15, f16, f17), ising/graph (f19, f20, f21, f22), labs (f18), constraint (f23), deceptive trap (f24).
\section{Reproduction}
\begin{verbatim}
S2_LEARNERS=ap python3 slurm/launch_pbo_s2_screening_experiments.py | bash
S2_LEARNERS=ap PBO_LAUNCHER=launch_pbo_s2_screening_experiments.py \
  PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,\
results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,\
results/pbo_s2_report/all_runs.csv \
  python3 scripts/analyze_pbo_jts.py results/pbo_jts_s2_ap_screening results/pbo_s2_ap_report
python3 scripts/analyze_pbo_s2_ap.py
python3 scripts/plot_pbo_s2_ap.py
python3 scripts/make_pbo_s2_ap_report.py
\end{verbatim}
Data: \texttt{results/pbo\_jts\_s2\_ap\_screening} (AP runs), \texttt{results/pbo\_jts\_s2\_screening} (E15 runs, via \texttt{results/pbo\_s2\_report/all\_runs.csv}), the anchor cells from \texttt{results/pbo\_s1\_report}; references from \texttt{results/pbo\_scaffold\_cross\_strategy}, \texttt{pbo\_screened\_report}, \texttt{pbo\_accum\_report}; all tables in \texttt{results/pbo\_s2\_ap\_report/tables}.
"""
    return s


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref,enumitem}
\usepackage[T1]{fontenc}
\setlist{itemsep=2pt,topsep=3pt}
\title{Overlapping Affinity-Propagation Screened Junction-Tree Scaffolds\\
on Top of the Best S1 Sampler (RTR + Hybrid 50\% Worst-Slot Sampling) on the PBO Benchmark:\\
Addendum to the Screening / Model-Learning Factorial E15}
\author{PATEDA Research Group}
\date{October 2026}
\begin{document}
\maketitle
\tableofcontents
"""


def main():
    parts = [PREAMBLE, sec_summary(), sec_design(), sec_ranking(), sec_learners(), sec_factors(), sec_dynamics(), sec_functions(), sec_ref(), sec_conclusions(), appendix(), "\\end{document}\n"]
    txt = "\n".join(parts).replace("$$", "$")
    with open(OUT, "w") as fh:
        fh.write(txt)
    print("written", OUT)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "s2_ap_report.tex"], cwd=REP, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3500:])
            raise SystemExit("pdflatex failed")
    print("compiled", os.path.join(REP, "s2_ap_report.pdf"))


if __name__ == "__main__":
    main()
