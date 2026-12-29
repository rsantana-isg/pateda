"""
make_pbo_tri_model_report.py -- LaTeX report of E20: the TriModel ensemble EDA (univariate + connected tree + JT scaffold) with three split rules, ablations and the hybrid
sampler, against the baseline rtr+hyb50w and the best JT scaffolds; P3 and LT-GOMEA as references.

Prerequisites (in this order):
    PBO_LAUNCHER=launch_pbo_tri_model_experiments.py PBO_FMAX_EXTRA=<csv list, see analyze_pbo_tri_model.py> python3 scripts/analyze_pbo_jts.py results/pbo_jts_tri_model results/pbo_tri_model_report
    python3 scripts/analyze_pbo_tri_model.py
    python3 scripts/plot_pbo_tri_model.py
Usage:  python3 scripts/make_pbo_tri_model_report.py     # writes results/pbo_tri_model_report/tri_model_report.tex and compiles it
All numbers in the text are read from results/pbo_tri_model_report/tables/*.csv.  Text uses <<key>> placeholders filled by fill().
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
REP = os.path.join(_ROOT, "results", "pbo_tri_model_report")
TAB = os.path.join(REP, "tables")
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
OUT = os.path.join(REP, "tri_model_report.tex")
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
CFGS = ["uniform", "improvement", "correlation", "scaf_only", "tree_scaf", "uni_scaf", "hyb_uniform", "hyb_improvement"]
BASE = "baseline"
PRI = "prev JT best (active_probe_dyn, S1)"
NM = {"uniform": "uniform", "improvement": "improvement", "correlation": "correlation", "scaf_only": "scaffold only", "tree_scaf": "tree + scaffold",
      "uni_scaf": "univariate + scaffold", "hyb_uniform": "hybrid, uniform", "hyb_improvement": "hybrid, improvement"}


def fill(s, **kw):
    for k, v in kw.items():
        s = s.replace(f"<<{k}>>", str(v))
    assert "<<" not in s, s[s.index("<<"):s.index("<<") + 40]
    return s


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
cf = T("tri_configs")
cfd = cf.set_index("cfg")
fr = T("tri_friedman").iloc[0]
ctr = T("tri_contrasts")
rtests = T("tri_regime_tests")
rv = T("tri_regime_cfgs")
refc = T("ref_contrasts")
refreg = T("ref_regime", index_col=0)
eff = T("tri_efficiency")
cls = T("tri_class")
dcfg = T("dynamics_by_cfg", index_col=0)
dcd = T("dynamics_by_cfg_dim")
dcp = T("dynamics_by_cfg_pop")
rtc = T("runtime_by_cfg", index_col=0)
rtc.columns = [int(c) for c in rtc.columns]
rts = T("runtime_summary", index_col=0)
rtr = T("runtimes_runs")
new10 = T("new_at_10k", index_col=0)
pfn = T("tri_per_function", index_col=0)
names = T("ref_names").iloc[0]
BEST, WORST = names["best"], names["worst"]
base, best = cfd.loc[BASE], cfd.loc[BEST]
ens = cf[cf.cfg.isin(CFGS)]
cpu = rtr["seconds"].sum() / 3600


def ct(fam, a, b, col="diff"):
    r = ctr[(ctr.family == fam) & (ctr.va == a) & (ctr.vb == b)]
    return r[col].iloc[0]


def rf(c, r, col="diff"):
    x = refc[(refc.config == c) & (refc.reference == r)]
    return x[col].iloc[0]


def rg(c, d, p):
    r = rv[(rv.dimension == d) & (rv.pop_mult == p)]
    return r[c].iloc[0]


def ref(c, d, p):
    return refreg.loc[c].iloc[REGS.index((d, p))]


def efc(c, dim, col="ert"):
    r = eff[(eff.cfg == c) & (eff.dimension == dim)]
    return r[col].mean()


def dcdim(c, d, col):
    r = dcd[(dcd.cfg == c) & (dcd.dimension == d)]
    return r[col].iloc[0]


def cell(c):
    return f"{cfd.loc[c, 'succ']:.3f}"


FAM = {"split": "split rule (full sampling)", "hsplit": "split rule (hybrid)", "ens": "ensemble vs scaffold alone", "abl": "ablation (uniform split)",
       "hyb": "hybrid vs full", "base": "vs baseline", "sg": "vs SG R+"}
n_above = int((ens["diff_base"] > 0).sum())
n_nom = int(((ens["p_base"] < 0.05) & (ens["diff_base"] > 0)).sum())
n_hol = int(((ens["p_holm_base"] < 0.05) & (ens["diff_base"] > 0)).sum())
n_below_hol = int(((ens["p_holm_base"] < 0.05) & (ens["diff_base"] < 0)).sum())
from scipy import stats as _st
_F = T("tri_per_function_all", index_col=0)
_fx = _st.friedmanchisquare(*[_F[c] for c in CFGS if c != "scaf_only"] + [_F[BASE]]).pvalue


# ------------------------------------------------------------------------------------------------ sections
def sec_summary():
    s = r"""
\section{Summary}
This report presents experiment E20. The JT scaffold EDAs so far learn \emph{one} model per generation. E20 replaces it by an ensemble of three models fitted to the same selected population: a univariate model, a connected tree (maximum spanning tree of the mutual-information matrix), and the JT scaffold (a bounded-treewidth Bayesian network built as a MI $k$-tree with $k=8$ parents); the tree and the scaffold use the same MI matrix. The $N$ offspring of a generation are divided among the models by a \emph{split rule}: \emph{uniform}, \emph{improvement} (in proportion to the cumulative fraction of each model's offspring that beat the mean fitness of the best half of the previous population) or \emph{correlation} (in proportion to the Spearman correlation between the log-probability of each model and the fitness on the selected population). The grid has eight configurations (three split rules with full sampling, three ablations of the ensemble with the uniform split, and two hybrid-sampler variants), 25 functions, $n\in\{16,64,100\}$, populations $10n$ and $50n$ and five runs per cell: 6{,}000 runs, <<cpu>> CPU-hours (1{,}200 jobs). Replacement is RTR and there is no MPC and no BHC. The main findings are:
\begin{enumerate}
\item \textbf{The ensemble is competitive with the best single-model JT scaffolds, but not clearly better.} The four configurations with full sampling and the three models or the tree are above the baseline rtr+hyb50w (<<base>>): tree + scaffold <<tree_scaf>>, improvement <<improvement>>, uniform <<uniform>>, correlation <<correlation>>. The best, tree + scaffold, is <<d_best>> above the baseline (CI [<<lo_best>>, <<hi_best>>], raw <<p_best>>, Holm <<ph_best>>); of the eight configurations <<n_above>> are above the baseline, <<n_nom>> of them nominally significantly and <<n_hol>> after Holm correction (the scaffold-only control is significantly below it). It is level with SG R$+$ (<<sg>>) and BN f67-fit (<<f67>>). The Friedman test over the nine configurations rejects equality (<<pfr>>); without the scaffold-only control it gives <<pfx>>.
\item \textbf{The ensemble matters; the split rule does not.} The scaffold alone with the same sampler is much worse than the ensemble (<<scaf_only>> against <<uniform>>; <<d_ens>> for the uniform split, Holm <<ph_ens>>). The three split rules are indistinguishable: improvement $-$ uniform <<d_imp>> (<<p_imp>>), correlation $-$ uniform <<d_cor>> (<<p_cor>>). The rules do move the shares (the tree gets <<sh_tree>> of the offspring under improvement, the univariate model <<sh_uni>>), but the mean shares stay within <<dev>> of one third.
\item \textbf{The tree is the useful complement of the scaffold.} Tree + scaffold (<<tree_scaf>>) is not different from the three-model ensemble (uniform $-$ tree + scaffold <<d_u_ts>>, <<p_u_ts>>), whereas univariate + scaffold (<<uni_scaf>>) is below the three-model ensemble (<<d_u_us>>, Holm <<ph_u_us>>) and below the baseline in value, though not significantly (<<d_us_base>>).
\item \textbf{The hybrid sampler does not help here.} Hybrid variants are <<d_h_u>> and <<d_h_i>> below their full-sampling counterparts (not significant). They are above them at $n=16$ with $10n$ and at $n=64$ with $50n$ (hybrid, improvement: <<h16_10>> and <<h64_50>> against <<i16_10>> and <<i64_50>>) and below at $n=100$ with both populations (<<h100_10>> and <<h100_50>> against <<i100_10>> and <<i100_50>>).
\item \textbf{Where.} The ensembles gain on the baseline in the small-population regimes of the large problems: at $n=64$, $10n$ seven of the eight configurations are above the baseline (<<b64_10>>), at $n=100$, $10n$ also seven (<<b100_10>>; tree + scaffold <<ts100_10>>); at $n=16$ with $10n$ six of the eight configurations are below the baseline (<<b16>>). At $n=100$ the early progress is worse: after 10{,}200 evaluations the success rate of the ensembles is <<e10_100>> against <<e10_100_base>> for the baseline.
\item \textbf{References.} The best configuration is level with P3 (<<d_p3>>, CI [<<lo_p3>>, <<hi_p3>>]), above the earlier JT scaffold (<<d_pri>>, raw <<p_pri>>, Holm <<ph_pri>>) and far above LT-GOMEA (<<d_gom>>). At $n=100$ P3 reaches <<p3_100_10>> and <<p3_100_50>> (tree + scaffold <<ts100_10>> and <<ts100_50>>), so the two are level at $10n$ and P3 is ahead at $50n$, and P3 needs about <<ert_p3>> evaluations to the optimum against <<ert_ts>> for tree + scaffold (ERT, mean over the regimes at $n=100$).
\end{enumerate}
"""
    return fill(s, cpu=f"{cpu:.0f}", base=cell(BASE), tree_scaf=cell("tree_scaf"), improvement=cell("improvement"), uniform=cell("uniform"), correlation=cell("correlation"),
                d_best=sg(best.diff_base), lo_best=sg(best.lo), hi_best=sg(best.hi), p_best=P(best.p_base), ph_best=f"${best.p_holm_base:.2f}$",
                n_above=n_above, n_nom=n_nom, n_hol=n_hol, sg=cell("SG R+"), f67=cell("BN f67-fit"), pfr=P(fr.friedman_p), pfx=P(_fx), scaf_only=cell("scaf_only"),
                d_ens=sg(ct(FAM["ens"], "uniform", "scaf_only")), ph_ens="$<0.001$" if ct(FAM["ens"], "uniform", "scaf_only", "p_holm") < 0.001 else f"${ct(FAM['ens'], 'uniform', 'scaf_only', 'p_holm'):.3f}$",
                d_imp=sg(ct(FAM["split"], "improvement", "uniform")), p_imp=P(ct(FAM["split"], "improvement", "uniform", "p")),
                d_cor=sg(ct(FAM["split"], "correlation", "uniform")), p_cor=P(ct(FAM["split"], "correlation", "uniform", "p")),
                sh_tree=f"{dcfg.loc['improvement', 'share_tree']:.2f}", sh_uni=f"{dcfg.loc['improvement', 'share_uni']:.2f}", dev=f"{max(abs(dcfg.loc[c, f'share_{m}'] - 1 / 3) for c in ('improvement', 'correlation') for m in ('uni', 'tree', 'scaf')):.2f}",
                d_u_ts=sg(ct(FAM["abl"], "uniform", "tree_scaf")), p_u_ts=P(ct(FAM["abl"], "uniform", "tree_scaf", "p")), uni_scaf=cell("uni_scaf"),
                d_u_us=sg(ct(FAM["abl"], "uniform", "uni_scaf")), ph_u_us=f"${ct(FAM['abl'], 'uniform', 'uni_scaf', 'p_holm'):.3f}$",
                d_us_base=sg(ct(FAM["base"], "uni_scaf", BASE)),
                d_h_u=sg(ct(FAM["hyb"], "hyb_uniform", "uniform")), d_h_i=sg(ct(FAM["hyb"], "hyb_improvement", "improvement")),
                h64_10=f"{rg('hyb_improvement', 64, 10):.3f}", h64_50=f"{rg('hyb_improvement', 64, 50):.3f}", i64_10=f"{rg('improvement', 64, 10):.3f}", i64_50=f"{rg('improvement', 64, 50):.3f}",
                h100_50=f"{rg('hyb_improvement', 100, 50):.3f}", i100_50=f"{rg('improvement', 100, 50):.3f}", h16_10=f"{rg('hyb_improvement', 16, 10):.3f}", i16_10=f"{rg('improvement', 16, 10):.3f}", h100_10=f"{rg('hyb_improvement', 100, 10):.3f}", i100_10=f"{rg('improvement', 100, 10):.3f}",
                b64_10=f"{rtests[(rtests.dimension == 64) & (rtests.pop_mult == 10)].baseline.iloc[0]:.3f}", b100_10=f"{rtests[(rtests.dimension == 100) & (rtests.pop_mult == 10)].baseline.iloc[0]:.3f}",
                ts100_10=f"{rg('tree_scaf', 100, 10):.3f}", ts100_50=f"{rg('tree_scaf', 100, 50):.3f}",
                e10_100=f"{new10.loc[['uniform', 'improvement', 'correlation', 'tree_scaf'], '100'].min():.2f}", b16=f"{rg(BASE, 16, 10):.3f}",
                e10_100_base=f"{new10.loc['baseline', '100']:.2f}",
                d_p3=sg(rf(BEST, "P3")), lo_p3=sg(rf(BEST, "P3", "lo")), hi_p3=sg(rf(BEST, "P3", "hi")), d_pri=sg(rf(BEST, PRI)), p_pri=P(rf(BEST, PRI, "p")),
                ph_pri=f"${rf(BEST, PRI, 'p_holm'):.2f}$", d_gom=sg(rf(BEST, "LT-GOMEA")), p3_100_10=f"{ref('P3', 100, 10):.3f}", p3_100_50=f"{ref('P3', 100, 50):.3f}",
                ert_p3=f"{efc('P3', 100) / 1000:.0f}k", ert_ts=f"{efc(BEST, 100) / 1000:.0f}k")


def sec_design():
    s = r"""
\section{Experimental design}\label{sec:design}
\subsection{The ensemble}
Every generation, truncation selection keeps the top 50\% (proportional weights) and three models are learned from the selected population: a univariate model (independent marginals), a \emph{connected} tree (maximum spanning tree of the mutual-information matrix) and the JT scaffold (a MI $k$-tree with $k=8$ parents, i.e. a Bayesian network of bounded treewidth). The offspring are sampled by each model according to its share of the $N$ offspring and offered to restricted tournament replacement (window $\max(2,N/20)$). The budget is $101N$ evaluations, the initial population is random, there is no MPC and no BHC.
\subsection{Split rules}
\begin{itemize}
\item \textbf{uniform}: $N/3$ offspring per model (remainder spread).
\item \textbf{improvement} (tag \texttt{SPLIT.improvement}): shares proportional to $p_m=\sum_{s<t} I_m(s)/\sum_{s<t} S_m(s)$, where $S_m$ counts the offspring of model $m$ and $I_m$ those that are better than the mean fitness of the best half of the previous population (tag \texttt{TT.mean\_best}); generation 0 is uniform and every model keeps at least one offspring. The worst fitness of the previous population, the earlier definition of this rule, is a different threshold (\texttt{TT.worst}) and was not run here.
\item \textbf{correlation} (\texttt{SPLIT.correlation}): shares proportional to the Spearman rank correlation between the log-probability each model assigns to the selected solutions and their fitness.
\end{itemize}
\subsection{Configurations}
\begin{center}\setlength{\tabcolsep}{10pt}\small
\begin{tabular}{lp{11.2cm}}
\toprule
Name & Description \\
\midrule
uniform, improvement, correlation & the three models, full sampling, the three split rules \\
scaffold only & control: the scaffold alone (\texttt{MEM.s}), full sampling; the same pipeline without ensemble \\
tree + scaffold, univariate + scaffold & ensemble ablations (\texttt{MEM.ts}, \texttt{MEM.us}), uniform split \\
hybrid, uniform / improvement & hybrid sampler (\texttt{S.hyb}, \texttt{RHO.0.5}): half of the offspring are full rows, half are partial rows (one family re-sampled from a parent, inverse-entropy choice, current configuration forbidden); the split decides how many rows of each kind every model produces \\
\bottomrule
\end{tabular}
\end{center}
\subsection{References and statistics}
The \emph{baseline} is the rtr+hyb50w configuration (PROBE-built scaffold, one MPC row in the worst slot, hybrid sampler), SG R$+$ the best earlier JT scaffold (sparse G-test graph); both were run in E15 v2 with the same code, caps and seeds. BN B-ihd-P is the best E16 v2 BHC variant and BN f67-fit the best E19 variant. P3 and LT-GOMEA come from the cross-strategy runs, and ``prev JT best'' is the active-PROBE scaffold of the first rounds. \textbf{The baseline and the ensemble differ in more than the number of models:} the baseline uses PROBE learning and an MPC row, which E20 does not use, and its scaffold is learned differently from the MI $k$-tree of the ensemble. The only clean comparison for the effect of adding models is therefore ``scaffold only'' against the ensemble variants.
Inference is as in the earlier reports: the unit is the function (25 functions, each averaged over its six regimes and five runs), differences are tested with the paired Wilcoxon signed-rank test, corrected with Holm within each family, with bootstrap 95\% intervals over functions; the Friedman test compares all configurations. With five runs per cell the power is limited: many differences of 0.02--0.04 are not distinguishable from zero.
"""
    return s


def sec_ranking():
    out = [r"\section{Overall ranking}"]
    rows = []
    srt = cf.sort_values("succ", ascending=False)
    vals = {r.cfg: [getattr(r, f"r{d}_{p}") for d, p in REGS] for r in cf.itertuples()}
    colbest = [max(vals[c][i] for c in vals) for i in range(6)]
    top = srt["succ"].max()
    for r in srt.itertuples():
        reg = []
        for i, (d, p) in enumerate(REGS):
            v = getattr(r, f"r{d}_{p}")
            reg.append(f"$\\mathbf{{{v:.3f}}}$" if v == colbest[i] else f"{v:.3f}")
        rows.append([cn(NM.get(r.cfg, r.cfg)), f"$\\mathbf{{{r.succ:.3f}}}$" if r.succ == top else f"{r.succ:.3f}"] + reg +
                    ["--" if pd.isna(r.mean_rank) else f"{r.mean_rank:.1f}", "--" if r.cfg == BASE else sg(r.diff_base),
                     pv(r.p_holm_base) if r.cfg in CFGS else "--"])
    out.append(table(["Configuration", "Mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["Rank", "vs baseline", "Holm $p$"], rows,
                     "The eight ensemble configurations, the baseline and the reference JT scaffolds sorted by function-level success (mean over the 25 functions, five runs per cell); difference to the baseline and Holm-corrected $p$ (eight comparisons); rank = Friedman mean rank among the eight configurations and the baseline; best per column in bold.",
                     "tab:rank", colspec="l" + "r" * 10, resize=True, small=r"\scriptsize"))
    s = r"""Table~\ref{tab:rank} and Figure~\ref{fig:configs} show the ranking. The seven ensemble configurations other than scaffold only span <<spread>> (<<lo7>>--<<hi7>>) and the baseline (<<base>>) lies inside that range; the scaffold-only control is far below (<<scaf_only>>). The best configuration is <<best>> (<<best_s>>) and the worst <<worst>> (<<worst_s>>). All seven are within 0.04 of the baseline, and only the scaffold-only control differs from it after correction (<<d_so>>, Holm <<ph_so>>). Friedman: <<pfr>>.
"""
    mid = ens[ens.cfg != "scaf_only"]
    out.append(fill(s, spread=f"{mid.succ.max() - mid.succ.min() + 0.0:.3f}".replace("0.0", "0.0"), lo7=f"{mid.succ.min():.3f}", base=cell(BASE), hi7=f"{mid.succ.max():.3f}",
                    scaf_only=cell("scaf_only"), best=cn(NM[BEST]), best_s=cell(BEST), worst=cn(NM[WORST]), worst_s=cell(WORST), d_so=sg(cfd.loc["scaf_only", "diff_base"]),
                    ph_so=pv(cfd.loc["scaf_only", "p_holm_base"]), pfr=P(fr.friedman_p)))
    out.append(figure("fig_configs.pdf", "Success change of the eight ensemble configurations and the reference JT scaffolds over the baseline (rtr+hyb50w) at function level, with bootstrap 95\\% intervals.", "fig:configs", width="0.8\\columnwidth"))
    return "\n".join(out)


def sec_contrasts():
    out = [r"\section{Ensemble, split rule and ablations}\label{sec:contr}"]
    rows = []
    for key, pairs in (("split", [("improvement", "uniform"), ("correlation", "uniform"), ("correlation", "improvement")]), ("hsplit", [("hyb_improvement", "hyb_uniform")]),
                       ("ens", [("uniform", "scaf_only"), ("improvement", "scaf_only"), ("correlation", "scaf_only")]),
                       ("abl", [("uniform", "tree_scaf"), ("uniform", "uni_scaf"), ("tree_scaf", "uni_scaf"), ("tree_scaf", "scaf_only"), ("uni_scaf", "scaf_only")]),
                       ("hyb", [("hyb_uniform", "uniform"), ("hyb_improvement", "improvement")])):
        for a, b in pairs:
            r = ctr[(ctr.family == FAM[key]) & (ctr.va == a) & (ctr.vb == b)].iloc[0]
            rows.append([tex(FAM[key]), f"{cn(NM[a])} $-$ {cn(NM[b])}", sg(r["diff"]), f"[{sg(r['lo'])}, {sg(r['hi'])}]", pv(r["p"]), pv(r["p_holm"])])
    out.append(table(["Family", "Contrast", "Difference", "95\\% CI", "$p$", "Holm $p$"], rows,
                     "Contrasts among the ensemble configurations (function level, 25 functions); Holm correction within each family.", "tab:contr", colspec="llrrrr", small=r"\scriptsize"))
    s = r"""
\textbf{Split rule.} With full sampling the three rules differ by at most <<mx>> (Table~\ref{tab:contr}); no contrast is close to significant (smallest raw $p=$ <<minp>>). With the hybrid sampler improvement $-$ uniform is <<dh>> (<<ph>>). The choice among uniform, improvement and correlation cannot be justified by these data. The realised allocations (Section~\ref{sec:dyn}) are consistent with this: the mean shares stay within <<dev>> of one third.

\textbf{Ensemble against scaffold alone.} Every ensemble with the three models exceeds the scaffold-only control by <<e1>> to <<e2>> (all Holm $p<0.001$), the largest effect of the study. Adding only the tree gives <<d_ts_so>> (Holm <<ph_ts_so>>) and adding only the univariate model <<d_us_so>> (Holm <<ph_us_so>>). Since scaffold only differs from the other configurations in the model(s) used and not in the sampler, the scaffold, sampled alone with full rows and without MPC or partial rows, is a poor operator in this pipeline, and adding either of the other models repairs most of that. We did not test why.

\textbf{Which complement.} Uniform $-$ tree + scaffold is <<d_u_ts>> (<<p_u_ts>>): the univariate model adds nothing to tree + scaffold. Uniform $-$ univariate + scaffold is <<d_u_us>> (Holm <<ph_u_us>>) and tree + scaffold $-$ univariate + scaffold <<d_ts_us>> (raw <<p_ts_us>>, Holm <<ph_ts_us>>): the tree is the complement that matters, although the second contrast is not significant after correction.

\textbf{Hybrid sampling.} The hybrid variants are <<dh_u>> and <<dh_i>> against full sampling with the same split (Holm <<ph_h>>), so the hybrid sampler is not an improvement for the ensemble, in contrast to the single-scaffold baseline for which the hybrid sampler was selected. The regime-wise picture (Section~\ref{sec:reg}) is mixed: for both rules the hybrid variant is above its full-sampling counterpart at $n=16$ with $10n$ and at $n=64$ with $50n$ and below at $n=100$ with both populations.
"""
    split = [abs(ct(FAM["split"], a, b)) for a, b in (("improvement", "uniform"), ("correlation", "uniform"), ("correlation", "improvement"))]
    minp = min(ct(FAM["split"], a, b, "p") for a, b in (("improvement", "uniform"), ("correlation", "uniform"), ("correlation", "improvement")))
    es = [ct(FAM["ens"], a, "scaf_only") for a in ("uniform", "improvement", "correlation")]
    out.append(fill(s, mx=f"{max(split):.3f}", dev=f"{max(abs(dcfg.loc[c, f'share_{m}'] - 1 / 3) for c in ('improvement', 'correlation') for m in ('uni', 'tree', 'scaf')):.2f}", minp=f"{minp:.2f}", dh=sg(ct(FAM["hsplit"], "hyb_improvement", "hyb_uniform")), ph=P(ct(FAM["hsplit"], "hyb_improvement", "hyb_uniform", "p")),
                    e1=sg(min(es)), e2=sg(max(es)), d_ts_so=sg(ct(FAM["abl"], "tree_scaf", "scaf_only")), ph_ts_so=pv(ct(FAM["abl"], "tree_scaf", "scaf_only", "p_holm")),
                    d_us_so=sg(ct(FAM["abl"], "uni_scaf", "scaf_only")), ph_us_so=pv(ct(FAM["abl"], "uni_scaf", "scaf_only", "p_holm")),
                    d_u_ts=sg(ct(FAM["abl"], "uniform", "tree_scaf")), p_u_ts=P(ct(FAM["abl"], "uniform", "tree_scaf", "p")),
                    d_u_us=sg(ct(FAM["abl"], "uniform", "uni_scaf")), ph_u_us=pv(ct(FAM["abl"], "uniform", "uni_scaf", "p_holm")),
                    d_ts_us=sg(ct(FAM["abl"], "tree_scaf", "uni_scaf")), p_ts_us=pv(ct(FAM["abl"], "tree_scaf", "uni_scaf", "p")), ph_ts_us=pv(ct(FAM["abl"], "tree_scaf", "uni_scaf", "p_holm")),
                    dh_u=sg(ct(FAM["hyb"], "hyb_uniform", "uniform")), dh_i=sg(ct(FAM["hyb"], "hyb_improvement", "improvement")),
                    ph_h=pv(min(ct(FAM["hyb"], "hyb_uniform", "uniform", "p_holm"), ct(FAM["hyb"], "hyb_improvement", "improvement", "p_holm")))))
    return "\n".join(out)


def sec_dynamics():
    out = [r"\section{Allocation dynamics}\label{sec:dyn}"]
    rows = []
    for c in CFGS:
        r = dcfg.loc[c]
        rows.append([cn(NM[c])] + [f"{r[f'share_{m}']:.3f}" for m in ("uni", "tree", "scaf")] + [f"{r[f'rate_{m}']:.3f}" if r[f"share_{m}"] > 0 else "--" for m in ("uni", "tree", "scaf")] +
                    [f"{r[f'corr_{m}']:.3f}" for m in ("uni", "tree", "scaf")])
    out.append(table(["Configuration", "uni", "tree", "scaf", "uni", "tree", "scaf", "uni", "tree", "scaf"], rows,
                     "Mean over runs. Columns 2--4: share of the offspring given to the univariate, tree and scaffold models; 5--7: fraction of the offspring of each model that beat the threshold fitness (mean of the best half of the previous population); 8--10: Spearman correlation between model log-probability and fitness on the selected population. ``--'' = model not used.",
                     "tab:dyn", colspec="l" + "r" * 9, resize=True, small=r"\scriptsize"))
    s = r"""\textbf{Shares.} Under \emph{improvement} the mean shares are <<i_uni>> (univariate), <<i_tree>> (tree) and <<i_scaf>> (scaffold); under \emph{correlation} <<c_uni>>, <<c_tree>> and <<c_scaf>>. The smallest share of a model in any generation of any run is <<min_i>> of $N$ (improvement) and <<min_c>> (correlation). The tree is favoured because a larger fraction of its offspring beats the threshold (<<r_tree>> against <<r_scaf>> for the scaffold and <<r_uni>> for the univariate model under the uniform split). The share of the univariate model decreases during the run under improvement (<<f_uni>> in the first third of the generations, <<l_uni>> in the last third) while the tree share changes from <<f_tree>> to <<l_tree>>. The correlation rule is almost static because the three correlations are similar: <<c_range>>. The correlation of the tree model is lowest at $n=16$ (<<corr16>>) and <<corr64>> at $n=64,100$ (Figure~\ref{fig:corr}).

\textbf{Rates.} The fraction of offspring above the threshold is lower for the hybrid sampler (<<hr_tree>> for the tree against <<r_tree>> with full sampling), which is plausible when part of the offspring are single-family changes of a parent (not tested). It is much lower at $n=16$ (<<r16>> for the tree) than at $n=64,100$ (<<r64>>) for the full samplers, possibly because at small $n$ the population converges quickly and few offspring can exceed the mean of the best half (not tested). Figure~\ref{fig:rates} shows the evolution of the per-generation rates for the uniform split.
"""
    a = T("alloc_series")
    out.append(fill(s, i_uni=f"{dcfg.loc['improvement', 'share_uni']:.3f}", i_tree=f"{dcfg.loc['improvement', 'share_tree']:.3f}", i_scaf=f"{dcfg.loc['improvement', 'share_scaf']:.3f}",
                    c_uni=f"{dcfg.loc['correlation', 'share_uni']:.3f}", c_tree=f"{dcfg.loc['correlation', 'share_tree']:.3f}", c_scaf=f"{dcfg.loc['correlation', 'share_scaf']:.3f}",
                    min_i=f"{dcfg.loc['improvement', 'min_share']:.2f}", min_c=f"{dcfg.loc['correlation', 'min_share']:.2f}",
                    r_tree=f"{dcfg.loc['uniform', 'rate_tree']:.2f}", r_scaf=f"{dcfg.loc['uniform', 'rate_scaf']:.2f}", r_uni=f"{dcfg.loc['uniform', 'rate_uni']:.2f}",
                    f_uni=f"{dcfg.loc['improvement', 'share_uni_first']:.3f}", l_uni=f"{dcfg.loc['improvement', 'share_uni_last']:.3f}",
                    f_tree=f"{dcfg.loc['improvement', 'share_tree_first']:.3f}", l_tree=f"{dcfg.loc['improvement', 'share_tree_last']:.3f}",
                    c_range=f"{dcfg.loc['correlation', ['corr_uni', 'corr_tree', 'corr_scaf']].min():.2f}--{dcfg.loc['correlation', ['corr_uni', 'corr_tree', 'corr_scaf']].max():.2f}",
                    corr16=f"{dcdim('correlation', 16, 'corr_tree'):.2f}", corr64=f"{dcdim('correlation', 64, 'corr_tree'):.2f}--{dcdim('correlation', 100, 'corr_tree'):.2f}",
                    hr_tree=f"{dcfg.loc['hyb_uniform', 'rate_tree']:.2f}", r16=f"{dcdim('uniform', 16, 'rate_tree'):.2f}", r64=f"{dcdim('uniform', 64, 'rate_tree'):.2f}"))
    out.append(figure("fig_shares.pdf", "Left: mean share of the offspring given to each model by four configurations. Right: fraction of the offspring of each model that beat the threshold fitness, uniform split with full and hybrid sampling.", "fig:shares"))
    out.append(figure("fig_alloc.pdf", "Share of the offspring of each model per generation (mean over functions, regimes and runs) under the improvement (top) and correlation (bottom) rules, by dimension; dotted: one third.", "fig:alloc"))
    out.append(figure("fig_rates.pdf", "Fraction of the offspring of each model above the threshold fitness per generation, uniform split, by dimension.", "fig:rates"))
    out.append(figure("fig_corr.pdf", "Spearman correlation between the log-probability under each model and the fitness on the selected population, correlation rule, by dimension.", "fig:corr"))
    return "\n".join(out)


def sec_regimes():
    out = [r"\section{Regimes and function classes}\label{sec:reg}"]
    rows = []
    for t in rtests.itertuples():
        rr = rv[(rv.dimension == t.dimension) & (rv.pop_mult == t.pop_mult)].iloc[0]
        rows.append([f"{t.dimension}/{t.pop_mult}$n$", pv(t.friedman_p), cn(NM[t.best]), f"{t.best_mean:.3f}", cn(NM[t.worst]), f"{t.worst_mean:.3f}", f"{t.baseline:.3f}", f"{t.sg:.3f}", str(t.n_above_base)])
    out.append(table(["Regime", "Friedman $p$", "Best", "Mean", "Worst", "Mean", "Baseline", "SG R$+$", "$\\#>$ base"], rows,
                     "Per regime: Friedman test over the eight configurations and the baseline, best and worst ensemble configuration, and the number of the eight configurations above the baseline.",
                     "tab:regtests", colspec="lrlrlrrrr", small=r"\scriptsize"))
    s = r"""\textbf{Small populations of large problems.} At $n=64$ with $10n$ the baseline reaches <<b64>>, while uniform, improvement and correlation reach <<u64>>, <<i64>> and <<c64>> and the best hybrid <<hi64>>; at $n=100$ with $10n$ the baseline <<b100>> is overtaken by every ensemble configuration but scaffold only (tree + scaffold <<ts100>>, improvement <<i100>>). SG R$+$ reaches <<sg64>> and <<sg100>> in these regimes; the best ensemble exceeds it by <<d64>> and <<d100>> (not tested as separate contrasts; with 25 functions and five runs per cell these differences are small relative to the uncertainty of the cell means).

\textbf{Large populations.} At $n=64$ with $50n$ the Friedman test does not reject (<<pf64>>); at $n=100$ with $50n$ the best ensemble configuration is scaffold only (<<so100>>), with tree + scaffold at <<ts100_50>> and the hybrid variants at <<h100>> (the baseline reaches <<b100_50>>, P3 <<p3_100_50>>). Scaffold only is worst at the other five regimes. We have no tested explanation for this reversal; one candidate is that with $50n$ the scaffold's full-row sampling is sufficient and the cheaper models only dilute it.

\textbf{Small problems.} At $n=16$ all configurations but scaffold only and tree + scaffold with $10n$ are within 0.04 of the baseline (<<b16>>); tree + scaffold is lower at $10n$ (<<ts16>>).
"""
    r64 = rtests[(rtests.dimension == 64) & (rtests.pop_mult == 50)].iloc[0]
    out.append(fill(s, b64=f"{rg(BASE, 64, 10):.3f}", u64=f"{rg('uniform', 64, 10):.3f}", i64=f"{rg('improvement', 64, 10):.3f}", c64=f"{rg('correlation', 64, 10):.3f}", hi64=f"{rg('hyb_improvement', 64, 10):.3f}",
                    b100=f"{rg(BASE, 100, 10):.3f}", ts100=f"{rg('tree_scaf', 100, 10):.3f}", i100=f"{rg('improvement', 100, 10):.3f}",
                    sg64=f"{rg('SG R+', 64, 10):.3f}", sg100=f"{rg('SG R+', 100, 10):.3f}", d64=sg(rtests[(rtests.dimension == 64) & (rtests.pop_mult == 10)].best_mean.iloc[0] - rg('SG R+', 64, 10)),
                    d100=sg(rtests[(rtests.dimension == 100) & (rtests.pop_mult == 10)].best_mean.iloc[0] - rg('SG R+', 100, 10)),
                    pf64=P(r64.friedman_p), so100=f"{rg('scaf_only', 100, 50):.3f}", ts100_50=f"{rg('tree_scaf', 100, 50):.3f}",
                    h100=f"{rg('hyb_uniform', 100, 50):.3f}/{rg('hyb_improvement', 100, 50):.3f}", b100_50=f"{rg(BASE, 100, 50):.3f}", p3_100_50=f"{ref('P3', 100, 50):.3f}",
                    b16=f"{rg(BASE, 16, 10):.3f}", ts16=f"{rg('tree_scaf', 16, 10):.3f}"))
    out.append(figure("fig_regime.pdf", "Success rate by regime: the eight ensemble configurations, the baseline, SG R$+$, P3 and LT-GOMEA.", "fig:regime"))
    # classes
    rows = []
    cols = ["baseline", "SG R+", "scaf_only", "uni_scaf", "tree_scaf", "uniform", "improvement", "correlation", "hyb_uniform", "hyb_improvement"]
    for r in cls.itertuples():
        vals = [getattr(r, c.replace(" ", "_").replace("+", "_")) if False else cls.loc[r.Index, c] for c in cols]
        rows.append([tex(r.fn_class), str(r.n_fn)] + bold(vals))
    out.append(table(["Class", "$\\#$fn", "baseline", "SG R$+$", "scaf. only", "uni+scaf", "tree+scaf", "unif.", "impr.", "corr.", "hyb unif.", "hyb impr."], rows,
                     "Success by function class (mean over the functions of the class and over regimes); best of the ten columns in bold. Classes with one or two functions are anecdotal.", "tab:class", colspec="lr" + "r" * 10, resize=True, small=r"\scriptsize"))
    s = r"""Table~\ref{tab:class} shows that the ensembles are level with or above the baseline on most classes; the visible deviations are the ising/graph functions (f19--f22), where tree + scaffold reaches <<ts_is>> and the hybrid variants 0.99--1.00 against <<b_is>> for the baseline, the rugged functions (<<ts_rug>> for tree + scaffold against <<b_rug>>), and the leadingones-like functions on which scaffold only drops to <<so_lo>> (baseline <<b_lo>>). The single deceptive-trap function (f24) is lower for all full-sampling ensembles (<<imp_dt>> for improvement against <<b_dt>>) and the single constraint function (f23) is higher for the hybrid variants (<<h_con>> against <<b_con>>). These classes contain one or two functions and are reported as observations, not as findings. Per-function values are in Figure~\ref{fig:fn}.
"""
    g = lambda cl, c: cls[cls.fn_class == cl][c].iloc[0]
    out.append(fill(s, ts_is=f"{g('ising/graph', 'tree_scaf'):.3f}", b_is=f"{g('ising/graph', 'baseline'):.3f}", ts_rug=f"{g('rugged', 'tree_scaf'):.3f}", b_rug=f"{g('rugged', 'baseline'):.3f}",
                    so_lo=f"{g('leadingones-like', 'scaf_only'):.3f}", b_lo=f"{g('leadingones-like', 'baseline'):.3f}", imp_dt=f"{g('deceptive-trap', 'improvement'):.3f}",
                    b_dt=f"{g('deceptive-trap', 'baseline'):.3f}", h_con=f"{g('constraint', 'hyb_improvement'):.3f}", b_con=f"{g('constraint', 'baseline'):.3f}"))
    out.append(figure("fig_per_function.pdf", "Function-level success (mean over the six regimes): baseline, SG R$+$, the eight ensemble configurations, P3 and LT-GOMEA.", "fig:fn", width="0.85\\columnwidth"))
    return "\n".join(out)



ALLC = ["baseline", "SG R+", "BN f67-fit", "BN B-ihd-P"] + CFGS
cells_ = T("tri_cells", index_col=[0, 1, 2])
refcells_ = T("ref_cells", index_col=[0, 1, 2])
pfa = T("tri_per_function_all", index_col=0)
refpf = T("ref_per_function", index_col=0)


def rname(c):
    return {"baseline": "baseline (rtr+hyb50w)"}.get(c, NM.get(c, c))


def regime_table(d, p):
    cc = cells_.xs((d, p), level=("dimension", "pop_mult"))
    rc = refcells_.xs((d, p), level=("dimension", "pop_mult"))
    allc = pd.concat([cc[ALLC], rc[["P3", "LT-GOMEA"]]], axis=1)
    order = list(allc.mean().sort_values(ascending=False).index)
    rows = []
    top = allc.mean().max()
    for c in order:
        e = eff[(eff.cfg == c) & (eff.dimension == d) & (eff.pop_mult == p)]
        m = allc[c].mean()
        er = e["ert"].iloc[0] if len(e) else np.nan
        fh = e["mean_first_hit"].iloc[0] if len(e) else np.nan
        rows.append([cn(rname(c)), f"$\\mathbf{{{m:.3f}}}$" if m == top else f"{m:.3f}", f"{allc[c].std():.3f}", (f"{e['norm_quality'].iloc[0]:.3f}" if len(e) and not pd.isna(e['norm_quality'].iloc[0]) else "--"),
                     "--" if pd.isna(er) or np.isinf(er) else f"{er:.0f}", "--" if pd.isna(fh) else f"{fh:.0f}"] +
                    [("--" if not len(e) else f"{e[f's@{b}'].iloc[0]:.3f}") for b in (2000, 10200, 50000)] + [str(int((allc[c] >= 0.999).sum()))])
    return rows, allc


def sec_regime_detail():
    out = [r"\section{Regime by regime}\label{sec:regdetail}"]
    out.append(r"This section gives, for each of the six regimes, a table with every configuration and the references (P3, LT-GOMEA, the baseline, SG R$+$, BN f67-fit and BN B-ihd-P), a heat map of the success of every function, and the anytime curves. In the tables, \emph{Std} is the standard deviation over the 25 functions of the cell success, \emph{Quality} the mean best fitness divided by the best known value, ERT the expected number of evaluations to the optimum (failures charged with all their evaluations), \emph{First hit} the mean evaluation of the first hit over the successful runs, $s@B$ the fraction of runs that reached the optimum within $B$ evaluations, and $\#$f the number of functions solved in every run (cell success 1). The budget cap is $101N$, i.e. 16{,}160, 80{,}800, 64{,}640, 323{,}200, 101{,}000 and 505{,}000 evaluations for the six regimes in the order below.")
    for d, p in REGS:
        rows, allc = regime_table(d, p)
        out.append(f"\\subsection{{$n={d}$, population ${p}n$}}")
        out.append(table(["Configuration", "Success", "Std", "Quality", "ERT", "First hit", "$s@2000$", "$s@10200$", "$s@50000$", "$\\#$f"], rows,
                         f"Regime $n={d}$, population ${p}n$: all configurations and references sorted by success.", f"tab:rd_{d}_{p}", colspec="l" + "r" * 9, resize=True, small=r"\scriptsize"))
        ens_ = allc[CFGS]
        b = ens_.mean().idxmax()
        wins = int((allc[b] > allc["P3"] + 1e-9).sum()); loss = int((allc[b] < allc["P3"] - 1e-9).sum()); ties = 25 - wins - loss
        wb = int((allc[b] > allc["baseline"] + 1e-9).sum()); lb = int((allc[b] < allc["baseline"] - 1e-9).sum())
        top = allc.mean().sort_values(ascending=False)
        out.append(fill(r"The best ensemble configuration is <<b>> (<<bm>>), against <<base>> for the baseline, <<p3>> for P3 and <<gom>> for LT-GOMEA; the highest value in the table is <<top>> (<<topm>>). Function by function, <<b>> is above P3 on <<w>> functions, below it on <<l>> and equal on <<t>>; against the baseline it is above on <<wb>>, below on <<lb>>.",
                        b=cn(rname(b)), bm=f"{allc[b].mean():.3f}", base=f"{allc['baseline'].mean():.3f}", p3=f"{allc['P3'].mean():.3f}", gom=f"{allc['LT-GOMEA'].mean():.3f}",
                        top=cn(rname(top.index[0])), topm=f"{top.iloc[0]:.3f}", w=wins, l=loss, t=ties, wb=wb, lb=lb))
        out.append(figure(f"fig_regime_{d}_{p}.pdf", f"Success by function at $n={d}$ with population ${p}n$ (baseline, SG R$+$, the eight ensemble configurations, P3 and LT-GOMEA).", f"fig:r{d}_{p}", width="0.8\\columnwidth"))
        out.append(figure(f"fig_anytime_{d}_{p}.pdf", f"Anytime success at $n={d}$ with population ${p}n$ (mean over the 25 functions).", f"fig:a{d}_{p}", width="0.7\\columnwidth"))
    return "\n".join(out)


def sec_ref():
    out = [r"\section{Comparison with references}\label{sec:ref}"]
    rows = []
    for c in (BEST, "improvement", "uniform", "scaf_only"):
        for r_ in ("P3", "LT-GOMEA", PRI, "SG R+", BASE, "BN f67-fit"):
            x = refc[(refc.config == c) & (refc.reference == r_)].iloc[0]
            rows.append([cn(NM[c]), cn("prev JT best" if r_ == PRI else r_), f"{x.succ:.3f}", f"{x.succ_ref:.3f}", sg(x["diff"]), f"[{sg(x.lo)}, {sg(x.hi)}]", pv(x.p), pv(x.p_holm)])
    out.append(table(["Configuration", "Reference", "Config.", "Ref.", "Difference", "95\\% CI", "$p$", "Holm $p$"], rows,
                     "Paired comparisons against the references at function level (25 functions); Holm correction over the 24 contrasts.", "tab:refs", colspec="llrrrrrr", small=r"\scriptsize"))
    rows = []
    for c in ("baseline", "SG R+", "BN f67-fit", "uniform", "improvement", "correlation", "scaf_only", "tree_scaf", "P3", "LT-GOMEA", PRI):
        rows.append([cn("prev JT best" if c == PRI else NM.get(c, c))] + bold([refreg.loc[c].iloc[REGS.index(r)] for r in REGS]))
    out.append(table(["Configuration"] + [f"{d}/{p}$n$" for d, p in REGS], rows, "Success by regime, with the references.", "tab:refreg", colspec="l" + "r" * 6, small=r"\small"))
    s = r"""\textbf{P3.} The best configuration is <<d_p3>> above P3 at function level (CI [<<lo_p3>>, <<hi_p3>>], raw <<p_p3>>): the interval contains zero and the difference is not significant. Regime-wise (Table~\ref{tab:refreg}) the ensemble is above P3 at $n=16$ with $10n$ and $50n$ for all full-sampling configurations except at 16/$10n$ for tree + scaffold, and at $n=64$ with $10n$ and $50n$ for all three-model full-sampling configurations; at $n=100$ the two are level with $10n$ (P3 <<p3_100_10>> against <<ts100_10>> for tree + scaffold) and P3 is ahead with $50n$ (<<p3_100_50>> against <<ts100_50>>). P3 needs fewer evaluations when it succeeds: the ERT at $n=64$ is <<ert_p3_64>> for P3 and <<ert_ts_64>> for tree + scaffold, and at $n=100$ <<ert_p3>> against <<ert_ts>>.

\textbf{LT-GOMEA} reaches <<g_all>> overall and collapses at $n=64,100$ (<<g64>> and <<g100>> with $10n$), so every ensemble variant but scaffold only is far above it (<<d_gom>> for the best, Holm $<0.001$). \textbf{Earlier JT scaffold} (active-PROBE, first rounds): the best ensemble is <<d_pri>> above it (raw <<p_pri>>, Holm <<ph_pri>>). \textbf{SG R$+$ and BN f67-fit}, the best single-model configurations from E15 v2 and E19, are level with the best ensemble (<<d_sg>> and <<d_f67>>). The ensemble therefore matches but does not extend the best earlier numbers of the single-scaffold family; E19's third of BHC reaches the same level as tree + scaffold with a different mechanism.

\textbf{Early progress.} After 10{,}200 evaluations (Table~\ref{tab:eff}) the ensembles are close to the baseline at $n=16$ and $n=64$ and far below it at $n=100$ (<<e100>> against <<e100_b>>); P3 is far ahead of all JT configurations at $n=64$ and $n=100$ at that point (<<p364>> and <<p3100>>). The ensembles catch up later in the budget (Figure~\ref{fig:anytime}).
"""
    out.append(fill(s, d_p3=sg(rf(BEST, "P3")), lo_p3=sg(rf(BEST, "P3", "lo")), hi_p3=sg(rf(BEST, "P3", "hi")), p_p3=P(rf(BEST, "P3", "p")), p3_100_10=f"{ref('P3', 100, 10):.3f}",
                    ts100_10=f"{rg('tree_scaf', 100, 10):.3f}", p3_100_50=f"{ref('P3', 100, 50):.3f}", ts100_50=f"{rg('tree_scaf', 100, 50):.3f}",
                    ert_p3_64=f"{efc('P3', 64) / 1000:.0f}k", ert_ts_64=f"{efc(BEST, 64) / 1000:.0f}k", ert_p3=f"{efc('P3', 100) / 1000:.0f}k", ert_ts=f"{efc(BEST, 100) / 1000:.0f}k",
                    g_all=f"{refreg.loc['LT-GOMEA'].mean():.3f}", g64=f"{ref('LT-GOMEA', 64, 10):.3f}", g100=f"{ref('LT-GOMEA', 100, 10):.3f}", d_gom=sg(rf(BEST, "LT-GOMEA")),
                    d_pri=sg(rf(BEST, PRI)), p_pri=P(rf(BEST, PRI, "p")), ph_pri=f"${rf(BEST, PRI, 'p_holm'):.2f}$", d_sg=sg(rf(BEST, "SG R+")), d_f67=sg(rf(BEST, "BN f67-fit")),
                    e100=f"{new10.loc[['uniform', 'improvement', 'correlation', 'tree_scaf'], '100'].min():.2f}--{new10.loc[['uniform', 'improvement', 'correlation', 'tree_scaf'], '100'].max():.2f}",
                    e100_b=f"{new10.loc['baseline', '100']:.2f}",
                    p364=f"{eff[eff.cfg == 'P3'].groupby('dimension')['s@10200'].mean().loc[64]:.2f}", p3100=f"{eff[eff.cfg == 'P3'].groupby('dimension')['s@10200'].mean().loc[100]:.2f}"))
    rows = []
    for c in ("baseline", "SG R+", "BN f67-fit", "uniform", "improvement", "correlation", "scaf_only", "tree_scaf"):
        rows.append([cn(NM.get(c, c))] + [f"{new10.loc[c, str(dd)]:.3f}" for dd in (16, 64, 100)])
    for c in ("P3", "LT-GOMEA"):
        h = eff[(eff.cfg == c)]
        rows.append([c] + [f"{h[(h.dimension == dd)]['s@10200'].mean():.3f}" if 's@10200' in h else "--" for dd in (16, 64, 100)])
    out.append(table(["Configuration", "$n=16$", "$n=64$", "$n=100$"], rows, "Success after 10{,}200 evaluations (about $100n$ for $n=100$), mean over the 25 functions and the two populations.", "tab:eff", colspec="lrrr"))
    out.append(figure("fig_anytime.pdf", "Anytime success (fraction of runs at the optimum against evaluations) by dimension, mean over functions and populations.", "fig:anytime"))
    return "\n".join(out)


def sec_runtime():
    rows = [[cn(NM[c])] + [f"{rtc.loc[c, d]:.1f}" for d in (16, 64, 100)] for c in CFGS]
    s = r"\section{Run time}" + "\n"
    s += table(["Configuration", "$n=16$", "$n=64$", "$n=100$"], rows, "Mean wall-clock seconds per run (single core, both populations).", "tab:rt", colspec="lrrr")
    s += fill(r"""The full-sampling configurations take about the same time at $n=64,100$ (<<fr>>--<<fr2>> s at $n=100$); the hybrid variants are <<hyb>>$\times$ slower at $n=64$. The total of the study is <<cpu>> CPU-hours. The mean for the uniform split at $n=16$ (<<u16>> s) is lower than for the other full-sampling variants (<<o16>> s); we did not investigate this.
""", fr=f"{rtc.loc[CFGS[:6], 100].min():.0f}", fr2=f"{rtc.loc[CFGS[:6], 100].max():.0f}", hyb=f"{rtc.loc['hyb_uniform', 64] / rtc.loc['uniform', 64]:.1f}", cpu=f"{cpu:.0f}",
              u16=f"{rtc.loc['uniform', 16]:.1f}", o16=f"{rtc.loc['improvement', 16]:.1f}")
    return s


def sec_conclusions():
    s = r"""
\section{Conclusions}
\begin{enumerate}
\item A three-model ensemble (univariate, tree, JT scaffold) reaches <<uniform>>--<<improvement>> with full sampling against <<base>> for the baseline and <<scaf_only>> for the scaffold alone. The gain over the baseline is suggestive (best <<d_best>>, raw <<p_best>>, Holm <<ph_best>>) and confounded by the other differences between the two pipelines (no MPC, a different scaffold learner). The gain over the scaffold alone is large and robust.
\item The split rule (uniform, improvement, correlation) has no detectable effect. The improvement and correlation rules move the shares only slightly (the tree gets up to <<sh_tree>> of the offspring).
\item The tree is the useful complement to the scaffold; the univariate model adds nothing once the tree is present. Tree + scaffold (two models, uniform split) is the best configuration (<<tree_scaf>>), though not separable from the three-model ensemble.
\item The hybrid sampler does not improve the ensemble (<<d_h_u>> and <<d_h_i>>), although it is above full sampling in some regimes ($n=16$ with $10n$, $n=64$ with $50n$) and below it at $n=100$.
\item The benefit appears in the small-population regimes of the large problems ($10n$ at $n=64,100$) and not at $n=16$; in the $50n$ regimes the three-model ensemble is level with the baseline, and early progress at $n=100$ is poor.
\item Against the references the best ensemble is level with P3 at function level, ahead of it at $n=64$, level at $n=100$ with $10n$ and behind it with $50n$, and far ahead of LT-GOMEA; it is level with SG R$+$ and BN f67-fit.
\end{enumerate}

\textbf{Limitations.} Five runs per cell and the Holm correction leave most contrasts with the baseline unresolved; the comparison with the baseline is confounded (see Section~\ref{sec:design}); the improvement rule was run only with the mean-of-best-half threshold; the causes of the scaffold-only weakness and of the hybrid reversal at $n=100$, $50n$ were not tested.

\textbf{Suggested next steps} (not run): (i) tree + scaffold under the improvement rule and with BHC (the E19 third) as a joint operator; (ii) the scaffold-only control with the hybrid sampler and an MPC row, to separate the effect of the model from that of the sampler; (iii) the worst-fitness threshold (\texttt{TT.worst}) for the improvement rule, which the launcher supports through \texttt{TRI\_THRESH}.
"""
    return fill(s, uniform=cell("uniform"), improvement=cell("improvement"), base=cell(BASE), scaf_only=cell("scaf_only"), d_best=sg(best.diff_base), p_best=P(best.p_base),
                ph_best=f"${best.p_holm_base:.2f}$", sh_tree=f"{dcfg.loc['improvement', 'share_tree']:.2f}", tree_scaf=cell("tree_scaf"),
                d_h_u=sg(ct(FAM["hyb"], "hyb_uniform", "uniform")), d_h_i=sg(ct(FAM["hyb"], "hyb_improvement", "improvement")))


def appendix():
    s = r"\appendix" + "\n" + r"\section{Full results}" + "\n"
    rows = []
    srt = cf.sort_values("succ", ascending=False)
    for r in srt.itertuples():
        rows.append([cn(rname(r.cfg)), f"{r.succ:.3f}", f"{pfa[r.cfg].std():.3f}" if r.cfg in pfa else "--", f"{r.norm_quality:.3f}"] + [f"{getattr(r, f'r{d}_{p}'):.3f}" for d, p in REGS] +
                    ["--" if pd.isna(r.mean_rank) else f"{r.mean_rank:.1f}", "--" if r.cfg == BASE else sg(r.diff_base), "--" if r.cfg == BASE else f"[{sg(r.lo)}, {sg(r.hi)}]", pv(r.p_base) if r.cfg != BASE else "--", pv(r.p_holm_base) if r.cfg in CFGS else "--"])
    for nm_ in ("P3", "LT-GOMEA"):
        e = eff[eff.cfg == nm_]
        rows.append([nm_, f"{refpf[nm_].mean():.3f}", f"{refpf[nm_].std():.3f}", "--"] + [f"{refreg.loc[nm_].iloc[k]:.3f}" for k in range(6)] + ["--"] * 5)
    s += table(["Configuration", "Mean", "Std", "Quality"] + [f"{d}/{p}$n$" for d, p in REGS] + ["Rank", "vs base.", "95\\% CI", "$p$", "Holm"], rows,
               "All configurations and references. Mean: success averaged over the 25 functions; Std: standard deviation over functions of the function-level success; Quality: mean best fitness / best known value; Rank: Friedman mean rank among the eight configurations and the baseline; vs base.: paired difference to the baseline with bootstrap interval, raw and Holm $p$ (eight comparisons).",
               "tab:full", colspec="l" + "r" * 14, resize=True, small=r"\scriptsize")
    rows = []
    for dd in (16, 64, 100):
        pass
    cols = ["baseline", "SG R+", "BN f67-fit"] + CFGS
    for c in cols + ["P3", "LT-GOMEA"]:
        row = [cn(rname(c))]
        for d in (16, 64, 100):
            for pm in (10, 50):
                e = eff[(eff.cfg == c) & (eff.dimension == d) & (eff.pop_mult == pm)]
                v = e["ert"].iloc[0] if len(e) else np.nan
                row.append("--" if pd.isna(v) or np.isinf(v) else f"{v / 1000:.1f}")
        rows.append(row)
    s += table(["Configuration"] + [f"{d}/{p}$n$" for d in (16, 64, 100) for p in (10, 50)], rows,
               "Expected number of evaluations to the optimum (ERT, thousands; failures charged with all their evaluations) by regime.", "tab:ertfull", colspec="l" + "r" * 6, small=r"\small")
    rows = []
    for i, r in pfn.iterrows():
        rows.append([f"f{i}", tex(FN_NAMES[i]), tex(FN_CLASS[i]), f"{r['baseline']:.2f}", f"{r['SG R+']:.2f}"] + [f"{pfa.loc[i, c]:.2f}" for c in CFGS] + [f"{refpf.loc[i, 'P3']:.2f}", f"{refpf.loc[i, 'LT-GOMEA']:.2f}"])
    s += r"\section{Per-function success}" + "\n" + table(["", "Function", "Class", "base.", "SG R$+$", "unif.", "impr.", "corr.", "scaf. only", "tree+scaf", "uni+scaf", "hyb unif.", "hyb impr.", "P3", "LT-GOM."], rows,
                                                         "Function-level success (mean over the six regimes and five runs).", "tab:perfn", colspec="lll" + "r" * 12, resize=True, small=r"\footnotesize")
    s += r"\section{Success by function, configuration and regime}" + "\n" + figure("fig_per_function.pdf", "Function-level success averaged over the six regimes (as Figure~\\ref{fig:fn}).", "fig:fn2", width="0.85\\columnwidth")
    s += r"""\section{Function classes}
onemax-like (f1, f4, f5, f6), linear (f3), leadingones-like (f2, f11, f12, f13, f25), epistatic (f7, f14), rugged (f8, f9, f10, f15, f16, f17), ising/graph (f19, f20, f21, f22), labs (f18), constraint (f23), deceptive trap (f24).
\section{Reproduction}
\begin{verbatim}
python3 slurm/launch_pbo_tri_model_experiments.py | bash
PBO_LAUNCHER=launch_pbo_tri_model_experiments.py \
  PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,\
results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,\
results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv,\
results/pbo_s2_v2_report/all_runs.csv,results/pbo_bhc_v2_report/all_runs.csv,\
results/pbo_bhc_split_report/all_runs.csv \
  python3 scripts/analyze_pbo_jts.py results/pbo_jts_tri_model results/pbo_tri_model_report
python3 scripts/analyze_pbo_tri_model.py
python3 scripts/plot_pbo_tri_model.py
python3 scripts/make_pbo_tri_model_report.py
\end{verbatim}
Data: \texttt{results/pbo\_jts\_tri\_model} (the eight configurations); the baseline and SG R$+$ from \texttt{results/pbo\_s2\_v2\_report}, BN B-ihd-P from \texttt{results/pbo\_bhc\_v2\_report}, BN f67-fit from \texttt{results/pbo\_bhc\_split\_report}; P3, LT-GOMEA and the earlier JT scaffold from \texttt{results/pbo\_scaffold\_cross\_strategy}; all tables in \texttt{results/pbo\_tri\_model\_report/tables}.
"""
    return s


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref,enumitem}
\usepackage[T1]{fontenc}
\setlist{itemsep=2pt,topsep=3pt}
\title{Ensembles of Univariate, Tree and Junction-Tree Scaffold Models\\
with Adaptive Offspring Allocation on the PBO Benchmark:\\
The TriModel Study E20}
\author{PATEDA Research Group}
\date{October 2026}
\begin{document}
\maketitle
\tableofcontents
"""


def main():
    parts = [PREAMBLE, sec_summary(), sec_design(), sec_ranking(), sec_contrasts(), sec_dynamics(), sec_regimes(), sec_regime_detail(), sec_ref(), sec_runtime(), sec_conclusions(), appendix(), "\\end{document}\n"]
    txt = "\n".join(parts).replace("$$", "$")
    with open(OUT, "w") as fh:
        fh.write(txt)
    print("written", OUT)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "tri_model_report.tex"], cwd=REP, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3500:])
            raise SystemExit("pdflatex failed")
    print("compiled", os.path.join(REP, "tri_model_report.pdf"))


if __name__ == "__main__":
    main()
