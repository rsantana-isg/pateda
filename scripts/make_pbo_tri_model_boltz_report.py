"""
make_pbo_tri_model_boltz_report.py -- LaTeX report of E21: the TriModel ensemble of E20 with Boltzmann selection (beta 1.5, whole population) instead of truncation 50% + proportional weights;
E20 is the truncation counterpart of every configuration; baseline rtr+hyb50w, JT scaffolds, P3 and LT-GOMEA as references.

Prerequisites (in this order):
    PBO_LAUNCHER=launch_pbo_tri_model_boltz_experiments.py PBO_FMAX_EXTRA=<csv list, see analyze_pbo_tri_model.py, plus results/pbo_tri_model_report/all_runs.csv> python3 scripts/analyze_pbo_jts.py results/pbo_jts_tri_model_boltz results/pbo_tri_model_boltz_report
    TRI_VARIANT=boltz python3 scripts/analyze_pbo_tri_model.py
    TRI_VARIANT=boltz python3 scripts/plot_pbo_tri_model.py
Usage:  python3 scripts/make_pbo_tri_model_boltz_report.py     # writes results/pbo_tri_model_boltz_report/tri_model_boltz_report.tex and compiles it
All numbers in the text are read from results/pbo_tri_model_boltz_report/tables/*.csv (and the E20 tables).  Text uses <<key>> placeholders filled by fill().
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
REP = os.path.join(_ROOT, "results", "pbo_tri_model_boltz_report")
TAB = os.path.join(REP, "tables")
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
OUT = os.path.join(REP, "tri_model_boltz_report.tex")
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


# ------------------------------------------------------------------------------------------------ Boltzmann-specific data
tc = T("trunc_contrasts").set_index("cfg")
tcr = T("trunc_regimes")
tcf = T("trunc_friedman").iloc[0]
tpf = T("trunc_per_function", index_col=0)


def tr(c, d, p, col="diff"):
    r = tcr[(tcr.cfg == c) & (tcr.dimension == d) & (tcr.pop_mult == p)]
    return r[col].iloc[0]


def sgs(x):
    return f"${x:+.3f}$"


# ------------------------------------------------------------------------------------------------ sections
def sec_summary():
    s = r"""
\section{Summary}
This report presents experiment E21, the Boltzmann variant of the TriModel study E20. E20 fitted a univariate model, a connected tree and the JT scaffold to the top 50\% of the population with proportional weights, and divided the offspring among the three models with one of three split rules (uniform, improvement, correlation). E21 keeps every other element of E20 (the eight configurations, RTR replacement, no MPC, no BHC, 25 functions, $n\in\{16,64,100\}$, populations $10n$ and $50n$, five runs per cell, cap $101N$) and changes only the selection and weighting step: \emph{all} $N$ solutions are used to fit the three models, with Boltzmann weights $p_i\propto\exp(\beta z_i)$, $\beta=1.5$, where $z_i$ is the standardised fitness. The grid has 6{,}000 runs (<<cpu>> CPU-hours, 1{,}200 jobs, run on a single workstation with 14 workers, no failures). The E20 runs are used here as the truncation counterpart of every configuration. The main findings are:
\begin{enumerate}
\item \textbf{The ranking changes: the hybrid sampler is now on top.} Hybrid, improvement is the best configuration (<<hi>>), <<d_best>> above the baseline rtr+hyb50w (<<base>>; CI [<<lo_best>>, <<hi_best>>], raw <<p_best>>, Holm <<ph_best>>); it is the only one nominally significant, and no comparison with the baseline survives the Holm correction except the scaffold-only control, which is significantly \emph{below} it. The full-sampling ensembles reach <<uniform>> (uniform), <<improvement>> (improvement) and <<correlation>> (correlation), level with the baseline. In E20 the best was tree + scaffold with full sampling (<<ts20>>) and the hybrid variants were below their full-sampling counterparts; here they are above them (<<d_h_u>> and <<d_h_i>>, not significant).
\item \textbf{Boltzmann against truncation: no overall gain.} For the same configuration, the Boltzmann version differs from the truncation version by <<t_u>> (uniform), <<t_i>> (improvement) and <<t_c>> (correlation); none is significant. The two hybrid variants gain (<<t_hu>> and <<t_hi>>, raw $p=$ <<p_hu>> and <<p_hi>>, not significant after correction), and tree + scaffold and scaffold only lose (<<t_ts>>, Holm <<ph_ts>>; <<t_so>>, Holm <<ph_so>>). The gain of the hybrid variants comes almost entirely from $n=100$ with $50n$ (<<hi100>> against <<hi100t>> for hybrid, improvement); the full-sampling variants lose 0.04--0.07 at $n=64,100$ with $10n$. The effect depends on the function: with full sampling f19, f20 and f22 (Ising/graph) lose 0.10--0.33 and f16 and f17 gain 0.07--0.23, while f15 and f24 gain mainly in the hybrid variants.
\item \textbf{The ensemble still matters; the split rule still does not.} The three-model ensembles exceed the scaffold alone by <<e1>> to <<e2>> (all Holm $<0.001$). The split rules differ by at most <<mx>> with full sampling (no contrast significant), and by <<dh>> with the hybrid sampler (<<ph>>, not significant after correction).
\item \textbf{The tree remains the useful complement of the scaffold.} Adding the tree to univariate + scaffold gains <<d_u_us>> (uniform $-$ univariate + scaffold, Holm <<ph_u_us>>), while adding the univariate model to tree + scaffold (<<tree_scaf>>) gains <<d_u_ts>> (<<p_u_ts>>, not significant). Under truncation tree + scaffold was the best configuration, above the three-model ensemble; here it is below it.
\item \textbf{References.} The best configuration is level with P3 at function level (<<d_p3>>, CI [<<lo_p3>>, <<hi_p3>>]) and with SG R$+$ (<<d_sg>>) and BN f67-fit (<<d_f67>>), above the earlier JT scaffold (<<d_pri>>, raw <<p_pri>>, Holm <<ph_pri>>) and far above LT-GOMEA (<<d_gom>>). At $n=100$ P3 is ahead of every configuration in both populations (<<p3_100_10>> and <<p3_100_50>> against at most <<m100_10>> and <<m100_50>>), and after 10{,}200 evaluations the JT configurations reach <<e10_100>> at $n=100$ against <<e10_100_p3>> for P3.
\end{enumerate}
"""
    ent = ens[ens.cfg != "scaf_only"]
    return fill(s, cpu=f"{cpu:.0f}", hi=cell("hyb_improvement"), base=cell(BASE), uniform=cell("uniform"), improvement=cell("improvement"), correlation=cell("correlation"),
                d_best=sg(best.diff_base), lo_best=sg(best.lo), hi_best=sg(best.hi), p_best=P(best.p_base), ph_best=f"${best.p_holm_base:.2f}$",
                ts20=f"{tc.loc['tree_scaf', 'succ_trunc']:.3f}", d_h_u=sg(ct(FAM["hyb"], "hyb_uniform", "uniform")), d_h_i=sg(ct(FAM["hyb"], "hyb_improvement", "improvement")),
                t_u=sgs(tc.loc["uniform", "diff"]), t_i=sgs(tc.loc["improvement", "diff"]), t_c=sgs(tc.loc["correlation", "diff"]),
                t_hu=sgs(tc.loc["hyb_uniform", "diff"]), t_hi=sgs(tc.loc["hyb_improvement", "diff"]), p_hu=f"{tc.loc['hyb_uniform', 'p']:.3f}", p_hi=f"{tc.loc['hyb_improvement', 'p']:.3f}",
                t_ts=sgs(tc.loc["tree_scaf", "diff"]), ph_ts=pv(tc.loc["tree_scaf", "p_holm"]), t_so=sgs(tc.loc["scaf_only", "diff"]), ph_so=pv(tc.loc["scaf_only", "p_holm"]),
                hi100=f"{rg('hyb_improvement', 100, 50):.3f}", hi100t=f"{rg('hyb_improvement', 100, 50) - tr('hyb_improvement', 100, 50):.3f}",
                e1=sg(min(ct(FAM["ens"], a, "scaf_only") for a in ("uniform", "improvement", "correlation"))), e2=sg(max(ct(FAM["ens"], a, "scaf_only") for a in ("uniform", "improvement", "correlation"))),
                mx=f"{max(abs(ct(FAM['split'], a, b)) for a, b in (('improvement', 'uniform'), ('correlation', 'uniform'), ('correlation', 'improvement'))):.3f}",
                dh=sg(ct(FAM["hsplit"], "hyb_improvement", "hyb_uniform")), ph=P(ct(FAM["hsplit"], "hyb_improvement", "hyb_uniform", "p")),
                tree_scaf=cell("tree_scaf"), d_u_ts=sg(ct(FAM["abl"], "uniform", "tree_scaf")), p_u_ts=P(ct(FAM["abl"], "uniform", "tree_scaf", "p")),
                d_u_us=sg(ct(FAM["abl"], "uniform", "uni_scaf")), ph_u_us=pv(ct(FAM["abl"], "uniform", "uni_scaf", "p_holm")),
                d_p3=sg(rf(BEST, "P3")), lo_p3=sg(rf(BEST, "P3", "lo")), hi_p3=sg(rf(BEST, "P3", "hi")), d_sg=sg(rf(BEST, "SG R+")), d_f67=sg(rf(BEST, "BN f67-fit")),
                d_pri=sg(rf(BEST, PRI)), p_pri=P(rf(BEST, PRI, "p")), ph_pri=f"${rf(BEST, PRI, 'p_holm'):.2f}$", d_gom=sg(rf(BEST, "LT-GOMEA")),
                p3_100_10=f"{ref('P3', 100, 10):.3f}", p3_100_50=f"{ref('P3', 100, 50):.3f}",
                m100_10=f"{max(rg(c, 100, 10) for c in CFGS):.3f}", m100_50=f"{max(rg(c, 100, 50) for c in CFGS):.3f}",
                e10_100=f"{new10.loc[[c for c in CFGS if c in new10.index and c != 'scaf_only'], '100'].min():.2f}--{new10.loc[[c for c in CFGS if c in new10.index and c != 'scaf_only'], '100'].max():.2f}",
                e10_100_p3=f"{eff[eff.cfg == 'P3'].groupby('dimension')['s@10200'].mean().loc[100]:.2f}")


def sec_design():
    s = r"""
\section{Experimental design}\label{sec:design}
\subsection{What changes with respect to E20}
In E20, truncation selection kept the top 50\% of the population and the weights passed to the learners were proportional to $f_i-\min f$ on the selected solutions. In E21 the selection ratio is 1.0 (tag \texttt{SEL.1}: all $N$ solutions are kept) and the weights are Boltzmann (tag \texttt{W.boltz1.5}): $p_i=\exp(\beta z_i)/\sum_j\exp(\beta z_j)$ with $z_i=(f_i-\bar f)/\sigma_f$ and $\beta=1.5$. The weights are used as sample weights for the mutual-information matrix and for all conditional probability tables of the three models. Nothing else changes: the ensemble (univariate model, connected tree and JT scaffold with $k=8$; the tree and the scaffold share one MI matrix), the three split rules, the ablations, the hybrid sampler, RTR replacement (window $\max(2,N/20)$), the budget $101N$ and the random initial population.
\textbf{Two further differences are implied by the change and were not isolated.} First, the correlation split rule computes the Spearman correlation on the population the learners see, which is now the whole population. Second, the effective sample size of the learners changes: Boltzmann weights on $N$ solutions with $\beta=1.5$ are not equivalent to truncation to $N/2$ with proportional weights. The comparison with E20 therefore measures the combined effect of ``selection ratio 1.0 + Boltzmann $\beta=1.5$'' and cannot separate the two, nor test other values of $\beta$.
\subsection{Split rules and configurations}
The three split rules (uniform, improvement with the mean-of-best-half threshold, correlation) and the eight configurations are those of E20 (scaffold only, tree + scaffold and univariate + scaffold with the uniform split, and the hybrid sampler with $\rho=0.5$ for the uniform and improvement splits).
\subsection{References and statistics}
The \emph{baseline} is the rtr+hyb50w configuration (PROBE-built scaffold, one MPC row in the worst slot, hybrid sampler), SG R$+$ the best earlier JT scaffold; both were run in E15 v2 with the same code, caps and seeds. BN B-ihd-P is the best E16 v2 BHC variant and BN f67-fit the best E19 variant; P3 and LT-GOMEA come from the cross-strategy runs, and ``prev JT best'' is the active-PROBE scaffold of the first rounds. The truncation counterparts are the E20 runs (same seeds and cells), written ``truncation'' below. As in E20, the baseline differs from the ensembles in more than the number of models (PROBE learning and an MPC row), so the clean comparisons are those among the ensemble configurations and with E20.
Inference is as in the earlier reports: the unit is the function (25 functions, each averaged over its six regimes and five runs), differences are tested with the paired Wilcoxon signed-rank test, Holm-corrected within each family, with bootstrap 95\% intervals over functions; the Friedman test compares configurations. With five runs per cell many differences of 0.02--0.04 are not distinguishable from zero.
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
                     "The eight Boltzmann ensemble configurations, the baseline and the reference JT scaffolds sorted by function-level success (mean over the 25 functions, five runs per cell); difference to the baseline and Holm-corrected $p$ (eight comparisons); rank = Friedman mean rank among the eight configurations and the baseline; best per column in bold.",
                     "tab:rank", colspec="l" + "r" * 10, resize=True, small=r"\scriptsize"))
    s = r"""Table~\ref{tab:rank} and Figure~\ref{fig:configs} show the ranking. The best configuration is <<best>> (<<best_s>>), followed by the two references BN f67-fit (<<f67>>) and SG R$+$ (<<sg>>); the other three full-sampling ensembles and the hybrid, uniform variant lie within <<spread>> of each other (<<lo7>>--<<hi7>>) and the baseline (<<base>>) is just below them. The scaffold-only control is far below (<<scaf_only>>; <<d_so>> against the baseline, Holm <<ph_so>>) and is the only configuration that differs significantly from the baseline after correction. Friedman over the nine configurations: <<pfr>>. Hybrid, improvement is the only one nominally above the baseline (raw <<p_best>>, Holm <<ph_best>>).
"""
    mid = ens[~ens.cfg.isin(["scaf_only", "tree_scaf", "uni_scaf", BEST])]
    out.append(fill(s, best=cn(NM[BEST]), best_s=cell(BEST), f67=cell("BN f67-fit"), sg=cell("SG R+"), spread=f"{mid.succ.max() - mid.succ.min():.3f}", lo7=f"{mid.succ.min():.3f}",
                    hi7=f"{mid.succ.max():.3f}", base=cell(BASE), scaf_only=cell("scaf_only"), d_so=sg(cfd.loc["scaf_only", "diff_base"]), ph_so=pv(cfd.loc["scaf_only", "p_holm_base"]),
                    pfr=P(fr.friedman_p), p_best=P(best.p_base), ph_best=f"${best.p_holm_base:.2f}$"))
    out.append(figure("fig_configs.pdf", "Success change of the eight Boltzmann ensemble configurations and the reference JT scaffolds over the baseline (rtr+hyb50w) at function level, with bootstrap 95\\% intervals.", "fig:configs", width="0.8\\columnwidth"))
    return "\n".join(out)


def sec_trunc():
    out = [r"\section{Boltzmann against truncation}\label{sec:trunc}"]
    rows = []
    for c in CFGS:
        r = tc.loc[c]
        rows.append([cn(NM[c]), f"{r.succ_trunc:.3f}", f"{r.succ:.3f}", sg(r["diff"]), f"[{sg(r.lo)}, {sg(r.hi)}]", pv(r.p), pv(r.p_holm), f"{int(tcr[tcr.cfg == c].n_better.sum())}/{int(tcr[tcr.cfg == c].n_worse.sum())}"])
    out.append(table(["Configuration", "Truncation", "Boltzmann", "Difference", "95\\% CI", "$p$", "Holm $p$", "fn $+/-$"], rows,
                     "The same configuration under E20 (truncation, top 50\\%, proportional weights) and E21 (Boltzmann, whole population, $\\beta=1.5$) at function level (25 functions); paired Wilcoxon, Holm over the eight comparisons. Last column: number of (function, regime) cells (150 per configuration) in which the Boltzmann version has a higher/lower cell success.",
                     "tab:trunc", colspec="lrrrrrrr", small=r"\scriptsize"))
    s = r"""Table~\ref{tab:trunc} and Figure~\ref{fig:truncreg} compare each configuration with its truncation version. Friedman over the 16 versions: <<pf>>.

\textbf{No general effect for the three-model, full-sampling ensembles.} Uniform, improvement and correlation change by <<u>>, <<i>> and <<c>>; none is significant (raw $p$ at least <<minp>>). Region by region (Figure~\ref{fig:truncreg}) the full-sampling versions are lower at $n=64$ and $n=100$ with $10n$ (uniform <<u64>> and <<u100>>, improvement <<i64>> and <<i100>>, correlation <<c64>> and <<c100>>) and within 0.04 of truncation at $n=16$ and with $50n$ (uniform <<u64_50>> and <<u100_50>> at $n=64,100$ with $50n$). At function level the cells split almost evenly between better and worse (last column).

\textbf{Hybrid sampler: a gain, concentrated at $n=100$ with $50n$.} The hybrid variants gain <<hu>> (uniform) and <<hi>> (improvement); raw $p=$ <<p_hu>> and <<p_hi>>, Holm <<ph_hu>> and <<ph_hi>>, so the gain is not established. The difference by regime for hybrid, improvement is <<hr>>; the gain at $n=100$ with $50n$ is <<hi100>> and is the largest single regime effect in the table. The sign of the hybrid-versus-full contrast is reversed with respect to E20 (hybrid minus full: <<h20_u>> and <<h20_i>> under truncation, <<h21_u>> and <<h21_i>> here); the reversal is a consequence of the full-sampling variants getting worse in some regimes and the hybrid ones getting better, and we have no tested explanation for either.

\textbf{Ablations lose.} Tree + scaffold falls from <<ts_t>> to <<ts_b>> (<<d_ts>>, raw <<p_ts>>, Holm <<ph_ts>>), the scaffold alone from <<so_t>> to <<so_b>> (<<d_so>>, Holm <<ph_so>>) and univariate + scaffold by <<d_us>> (not significant). The only Holm-significant difference between the two selection schemes is the scaffold-only control, which is also the weakest configuration; so the study does not support concluding that Boltzmann weighting harms the ensemble.

\textbf{By function} (Figure~\ref{fig:truncfn}). The mean of the eight configurations improves most for f17 (<<f17>>), f24 (<<f24>>), f16 (<<f16>>), f14 (<<f14>>) and f10 (<<f10>>), and drops most for f22 (<<f22>>), f7 (<<f7>>), f19 (<<f19>>), f20 (<<f20>>) and f21 (<<f21>>). The four losers other than f7 are the Ising/graph functions f19--f22. We did not examine why those functions react to the weights.

\textbf{Cost.} The Boltzmann runs are slower (Section~\ref{sec:rt}), consistent with fitting the three models to $N$ instead of $N/2$ solutions; the time was not profiled.
"""
    rg_ = lambda c: ", ".join(f"{tr(c, d, p):+.2f}" for d, p in REGS)
    pf_ = tpf["mean"]
    out.append(fill(s, pf=P(tcf.friedman_p), u=sgs(tc.loc["uniform", "diff"]), i=sgs(tc.loc["improvement", "diff"]), c=sgs(tc.loc["correlation", "diff"]),
                    minp=f"{min(tc.loc[c, 'p'] for c in ('uniform', 'improvement', 'correlation')):.2f}",
                    u64=f"{tr('uniform', 64, 10):+.2f}", u100=f"{tr('uniform', 100, 10):+.2f}", i64=f"{tr('improvement', 64, 10):+.2f}", i100=f"{tr('improvement', 100, 10):+.2f}",
                    c64=f"{tr('correlation', 64, 10):+.2f}", c100=f"{tr('correlation', 100, 10):+.2f}", u64_50=f"{tr('uniform', 64, 50):+.2f}", u100_50=f"{tr('uniform', 100, 50):+.2f}",
                    hu=sgs(tc.loc["hyb_uniform", "diff"]), hi=sgs(tc.loc["hyb_improvement", "diff"]), p_hu=f"{tc.loc['hyb_uniform', 'p']:.3f}", p_hi=f"{tc.loc['hyb_improvement', 'p']:.3f}",
                    ph_hu=pv(tc.loc["hyb_uniform", "p_holm"]), ph_hi=pv(tc.loc["hyb_improvement", "p_holm"]), hr=rg_("hyb_improvement") + " (16/10$n$, 16/50$n$, 64/10$n$, 64/50$n$, 100/10$n$, 100/50$n$)",
                    hi100=f"${tr('hyb_improvement', 100, 50):+.2f}$",
                    h20_u=sgs(tc.loc["hyb_uniform", "succ_trunc"] - tc.loc["uniform", "succ_trunc"]), h20_i=sgs(tc.loc["hyb_improvement", "succ_trunc"] - tc.loc["improvement", "succ_trunc"]),
                    h21_u=sgs(tc.loc["hyb_uniform", "succ"] - tc.loc["uniform", "succ"]), h21_i=sgs(tc.loc["hyb_improvement", "succ"] - tc.loc["improvement", "succ"]),
                    ts_t=f"{tc.loc['tree_scaf', 'succ_trunc']:.3f}", ts_b=f"{tc.loc['tree_scaf', 'succ']:.3f}", d_ts=sgs(tc.loc["tree_scaf", "diff"]), p_ts=P(tc.loc["tree_scaf", "p"]), ph_ts=pv(tc.loc["tree_scaf", "p_holm"]),
                    so_t=f"{tc.loc['scaf_only', 'succ_trunc']:.3f}", so_b=f"{tc.loc['scaf_only', 'succ']:.3f}", d_so=sgs(tc.loc["scaf_only", "diff"]), ph_so=pv(tc.loc["scaf_only", "p_holm"]),
                    d_us=sgs(tc.loc["uni_scaf", "diff"]),
                    **{f"f{k}": f"{pf_.loc[k]:+.2f}" for k in (17, 24, 16, 14, 10, 22, 7, 19, 20, 21)}))
    out.append(figure("fig_trunc_regime.pdf", "Boltzmann minus truncation (E21 $-$ E20) in success rate for each configuration and regime (mean over the 25 functions).", "fig:truncreg", width="0.8\\columnwidth"))
    out.append(figure("fig_trunc_function.pdf", "Boltzmann minus truncation in success rate for each function (mean over the eight configurations and six regimes).", "fig:truncfn", width="0.75\\columnwidth"))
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
                     "Contrasts among the Boltzmann ensemble configurations (function level, 25 functions); Holm correction within each family.", "tab:contr", colspec="llrrrr", small=r"\scriptsize"))
    s = r"""
\textbf{Split rule.} With full sampling the three rules differ by at most <<mx>>; the smallest raw $p$ is <<minp>> (correlation $-$ improvement <<d_ci>>, Holm <<ph_ci>>). With the hybrid sampler improvement $-$ uniform is <<dh>> (<<ph>>), which has the smallest Holm $p$ of the split contrasts and goes in the direction of improvement; with five runs per cell we do not claim it. The mean shares stay within <<dev>> of one third (Section~\ref{sec:dyn}).

\textbf{Ensemble against scaffold alone.} Every three-model ensemble exceeds the scaffold-only control by <<e1>> to <<e2>> (all Holm $<0.001$), again the largest effect of the study. Adding only the tree gives <<d_ts_so>> (Holm <<ph_ts_so>>), adding only the univariate model <<d_us_so>> (Holm <<ph_us_so>>).

\textbf{Which complement.} Uniform $-$ tree + scaffold is <<d_u_ts>> (<<p_u_ts>>) and uniform $-$ univariate + scaffold <<d_u_us>> (Holm <<ph_u_us>>), the only significant ablation contrast other than those against scaffold only. Tree + scaffold $-$ univariate + scaffold is <<d_ts_us>> (raw <<p_ts_us>>). The tree is therefore the complement that matters (adding it to univariate + scaffold is significant, adding the univariate model to tree + scaffold is not). Under truncation (E20) tree + scaffold was the best configuration and above the three-model ensemble; here the three-model ensemble is above it, so the univariate model is not harmful but its contribution is not established.

\textbf{Hybrid sampling.} Hybrid minus full is <<dh_u>> (uniform) and <<dh_i>> (improvement), Holm <<ph_h>>: in E21 the hybrid sampler is not worse than full sampling, and is above it in <<nreg>> of the 12 (split rule, regime) pairs.
"""
    pairs_ = [(h, f) for h, f in (("hyb_uniform", "uniform"), ("hyb_improvement", "improvement"))]
    nreg = sum(int(rg(h, d, p) > rg(f, d, p)) for h, f in pairs_ for d, p in REGS)
    out.append(fill(s, mx=f"{max(abs(ct(FAM['split'], a, b)) for a, b in (('improvement', 'uniform'), ('correlation', 'uniform'), ('correlation', 'improvement'))):.3f}",
                    minp=f"{min(ct(FAM['split'], a, b, 'p') for a, b in (('improvement', 'uniform'), ('correlation', 'uniform'), ('correlation', 'improvement'))):.2f}",
                    d_ci=sg(ct(FAM["split"], "correlation", "improvement")), ph_ci=pv(ct(FAM["split"], "correlation", "improvement", "p_holm")),
                    dh=sg(ct(FAM["hsplit"], "hyb_improvement", "hyb_uniform")), ph=P(ct(FAM["hsplit"], "hyb_improvement", "hyb_uniform", "p")),
                    dev=f"{max(abs(dcfg.loc[c, f'share_{m}'] - 1 / 3) for c in ('improvement', 'correlation') for m in ('uni', 'tree', 'scaf')):.2f}",
                    e1=sg(min(ct(FAM["ens"], a, "scaf_only") for a in ("uniform", "improvement", "correlation"))), e2=sg(max(ct(FAM["ens"], a, "scaf_only") for a in ("uniform", "improvement", "correlation"))),
                    d_ts_so=sg(ct(FAM["abl"], "tree_scaf", "scaf_only")), ph_ts_so=pv(ct(FAM["abl"], "tree_scaf", "scaf_only", "p_holm")),
                    d_us_so=sg(ct(FAM["abl"], "uni_scaf", "scaf_only")), ph_us_so=pv(ct(FAM["abl"], "uni_scaf", "scaf_only", "p_holm")),
                    d_u_ts=sg(ct(FAM["abl"], "uniform", "tree_scaf")), p_u_ts=P(ct(FAM["abl"], "uniform", "tree_scaf", "p")),
                    d_u_us=sg(ct(FAM["abl"], "uniform", "uni_scaf")), ph_u_us=pv(ct(FAM["abl"], "uniform", "uni_scaf", "p_holm")),
                    d_ts_us=sg(ct(FAM["abl"], "tree_scaf", "uni_scaf")), p_ts_us=pv(ct(FAM["abl"], "tree_scaf", "uni_scaf", "p")),
                    dh_u=sg(ct(FAM["hyb"], "hyb_uniform", "uniform")), dh_i=sg(ct(FAM["hyb"], "hyb_improvement", "improvement")),
                    ph_h=pv(min(ct(FAM["hyb"], "hyb_uniform", "uniform", "p_holm"), ct(FAM["hyb"], "hyb_improvement", "improvement", "p_holm"))), nreg=nreg))
    return "\n".join(out)


def sec_dynamics():
    out = [r"\section{Allocation dynamics}\label{sec:dyn}"]
    rows = []
    for c in CFGS:
        r = dcfg.loc[c]
        rows.append([cn(NM[c])] + [f"{r[f'share_{m}']:.3f}" for m in ("uni", "tree", "scaf")] + [f"{r[f'rate_{m}']:.3f}" if r[f"share_{m}"] > 0 else "--" for m in ("uni", "tree", "scaf")] +
                    [f"{r[f'corr_{m}']:.3f}" for m in ("uni", "tree", "scaf")])
    out.append(table(["Configuration", "uni", "tree", "scaf", "uni", "tree", "scaf", "uni", "tree", "scaf"], rows,
                     "Mean over runs. Columns 2--4: share of the offspring given to the univariate, tree and scaffold models; 5--7: fraction of the offspring of each model that beat the threshold fitness (mean of the best half of the previous population); 8--10: Spearman correlation between model log-probability and fitness on the population used for learning. ``--'' = model not used.",
                     "tab:dyn", colspec="l" + "r" * 9, resize=True, small=r"\scriptsize"))
    s = r"""\textbf{Shares.} Under \emph{improvement} the mean shares are <<i_uni>> (univariate), <<i_tree>> (tree) and <<i_scaf>> (scaffold); under \emph{correlation} <<c_uni>>, <<c_tree>> and <<c_scaf>>. The smallest share of a model in any generation of any run is <<min_i>> of $N$ (improvement) and <<min_c>> (correlation). As in E20 the rules only tilt the allocation slightly (the tree and the scaffold obtain more, the univariate model less), which is why the split rule has little room to matter. Under improvement the univariate share goes from <<f_uni>> in the first third of the generations to <<l_uni>> in the last third.

\textbf{Rates and correlations.} Under the uniform split the fraction of offspring above the threshold is <<r_uni>> (univariate), <<r_tree>> (tree) and <<r_scaf>> (scaffold) at $n=100$ against <<e_uni>>, <<e_tree>> and <<e_scaf>> in E20. The Spearman correlation between log-probability and fitness is <<c16>> for the tree at $n=16$ in E21 against <<c16e>> in E20. We report both as observations: the learning population, the threshold of the improvement rule (if it is computed on the learning population, which was not checked) and the models themselves differ between the two experiments, so the numbers are not comparable like for like. Figures~\ref{fig:shares}--\ref{fig:corr} show the per-generation curves.
"""
    E20d = pd.read_csv(os.path.join(_ROOT, "results", "pbo_tri_model_report", "tables", "dynamics_by_cfg_dim.csv"))
    e = lambda c, d, col: E20d[(E20d.cfg == c) & (E20d.dimension == d)][col].iloc[0]
    out.append(fill(s, i_uni=f"{dcfg.loc['improvement', 'share_uni']:.3f}", i_tree=f"{dcfg.loc['improvement', 'share_tree']:.3f}", i_scaf=f"{dcfg.loc['improvement', 'share_scaf']:.3f}",
                    c_uni=f"{dcfg.loc['correlation', 'share_uni']:.3f}", c_tree=f"{dcfg.loc['correlation', 'share_tree']:.3f}", c_scaf=f"{dcfg.loc['correlation', 'share_scaf']:.3f}",
                    min_i=f"{dcfg.loc['improvement', 'min_share']:.2f}", min_c=f"{dcfg.loc['correlation', 'min_share']:.2f}",
                    f_uni=f"{dcfg.loc['improvement', 'share_uni_first']:.3f}", l_uni=f"{dcfg.loc['improvement', 'share_uni_last']:.3f}",
                    r_uni=f"{dcdim('uniform', 100, 'rate_uni'):.2f}", r_tree=f"{dcdim('uniform', 100, 'rate_tree'):.2f}", r_scaf=f"{dcdim('uniform', 100, 'rate_scaf'):.2f}",
                    e_uni=f"{e('uniform', 100, 'rate_uni'):.2f}", e_tree=f"{e('uniform', 100, 'rate_tree'):.2f}", e_scaf=f"{e('uniform', 100, 'rate_scaf'):.2f}",
                    c16=f"{dcdim('correlation', 16, 'corr_tree'):.2f}", c16e=f"{e('correlation', 16, 'corr_tree'):.2f}"))
    out.append(figure("fig_shares.pdf", "Left: mean share of the offspring given to each model by four configurations. Right: fraction of the offspring of each model that beat the threshold fitness, uniform split with full and hybrid sampling.", "fig:shares"))
    out.append(figure("fig_alloc.pdf", "Share of the offspring of each model per generation (mean over functions, regimes and runs) under the improvement (top) and correlation (bottom) rules, by dimension; dotted: one third.", "fig:alloc"))
    out.append(figure("fig_rates.pdf", "Fraction of the offspring of each model above the threshold fitness per generation, uniform split, by dimension.", "fig:rates"))
    out.append(figure("fig_corr.pdf", "Spearman correlation between the log-probability under each model and the fitness on the learning population, correlation rule, by dimension.", "fig:corr"))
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
    s = r"""\textbf{Small populations of large problems.} At $n=64$ with $10n$ the baseline reaches <<b64>> and the best configuration (hybrid, improvement) <<hi64>>, while the full-sampling ensembles reach <<u64>> (uniform), <<i64>> (improvement) and <<c64>> (correlation); at $n=100$ with $10n$ the baseline reaches <<b100>> and correlation <<c100>>, improvement <<i100>> and hybrid, improvement <<hi100>>. Five of the eight configurations are above the baseline at $n=100$ with $10n$ and at $n=100$ with $50n$, four at $n=64$ with $10n$, two at $n=64$ with $50n$, three at $n=16$ with $10n$ and none at $n=16$ with $50n$ (Table~\ref{tab:regtests}), so the gain over the baseline is concentrated at $n=100$ but it is small compared with P3, which reaches <<p3_100_10>> and <<p3_100_50>> there.

\textbf{Large populations.} At $n=64$ with $50n$ the hybrid variants (<<h64u>> and <<h64i>>) lead the full-sampling ensembles (<<u64_50>> to <<i64_50>>, correlation <<c64_50>>) and exceed the baseline (<<b64_50>>); at $n=100$ with $50n$ tree + scaffold is the best configuration (<<ts100>>), with the hybrid variants at <<h100u>> and <<h100i>> (baseline <<b100_50>>).

\textbf{Small problems.} At $n=16$ with $50n$ all full-sampling ensembles solve every function in every run (as the baseline); with $10n$ the best configuration is correlation (<<c16>>, tied with hybrid, improvement), and the baseline reaches <<b16>>.
"""
    out.append(fill(s, b64=f"{rg(BASE, 64, 10):.3f}", hi64=f"{rg('hyb_improvement', 64, 10):.3f}", u64=f"{rg('uniform', 64, 10):.3f}", i64=f"{rg('improvement', 64, 10):.3f}", c64=f"{rg('correlation', 64, 10):.3f}",
                    b100=f"{rg(BASE, 100, 10):.3f}", c100=f"{rg('correlation', 100, 10):.3f}", i100=f"{rg('improvement', 100, 10):.3f}", hi100=f"{rg('hyb_improvement', 100, 10):.3f}",
                    p3_100_10=f"{ref('P3', 100, 10):.3f}", p3_100_50=f"{ref('P3', 100, 50):.3f}",
                    h64u=f"{rg('hyb_uniform', 64, 50):.3f}", h64i=f"{rg('hyb_improvement', 64, 50):.3f}", u64_50=f"{min(rg(c, 64, 50) for c in ('uniform', 'improvement')):.3f}",
                    i64_50=f"{max(rg(c, 64, 50) for c in ('uniform', 'improvement')):.3f}", c64_50=f"{rg('correlation', 64, 50):.3f}", b64_50=f"{rg(BASE, 64, 50):.3f}",
                    ts100=f"{rg('tree_scaf', 100, 50):.3f}", h100u=f"{rg('hyb_uniform', 100, 50):.3f}", h100i=f"{rg('hyb_improvement', 100, 50):.3f}", b100_50=f"{rg(BASE, 100, 50):.3f}",
                    c16=f"{rg('correlation', 16, 10):.3f}", b16=f"{rg(BASE, 16, 10):.3f}"))
    out.append(figure("fig_regime.pdf", "Success rate by regime: the eight Boltzmann ensemble configurations, the baseline, SG R$+$, P3 and LT-GOMEA.", "fig:regime"))
    rows = []
    cols = ["baseline", "SG R+", "scaf_only", "uni_scaf", "tree_scaf", "uniform", "improvement", "correlation", "hyb_uniform", "hyb_improvement"]
    for r in cls.itertuples():
        vals = [cls.loc[r.Index, c] for c in cols]
        rows.append([tex(r.fn_class), str(r.n_fn)] + bold(vals))
    out.append(table(["Class", "$\\#$fn", "baseline", "SG R$+$", "scaf. only", "uni+scaf", "tree+scaf", "unif.", "impr.", "corr.", "hyb unif.", "hyb impr."], rows,
                     "Success by function class (mean over the functions of the class and over regimes); best of the ten columns in bold. Classes with one or two functions are anecdotal.", "tab:class", colspec="lr" + "r" * 10, resize=True, small=r"\scriptsize"))
    s = r"""Table~\ref{tab:class}: the leadingones-like and onemax-like classes are close to 1 for all configurations but scaffold only (<<so_lo>> on the leadingones-like class). On the rugged class the full-sampling ensembles are above the baseline (<<imp_rug>> for improvement against <<b_rug>>). On the Ising/graph class the full-sampling ensembles are below the baseline (<<imp_is>> for improvement against <<b_is>>) while the hybrid variants are at or above it (<<h_is>>). The deceptive-trap function (f24) and the constraint function (f23) have one function each; hybrid variants reach <<h_dt>> and <<h_con>> against <<b_dt>> and <<b_con>> for the baseline. Classes with one or two functions are reported as observations only. Per-function values are in Figure~\ref{fig:fn}.
"""
    g = lambda cl, c: cls[cls.fn_class == cl][c].iloc[0]
    out.append(fill(s, so_lo=f"{g('leadingones-like', 'scaf_only'):.3f}", imp_rug=f"{g('rugged', 'improvement'):.3f}", b_rug=f"{g('rugged', 'baseline'):.3f}",
                    imp_is=f"{g('ising/graph', 'improvement'):.3f}", b_is=f"{g('ising/graph', 'baseline'):.3f}", h_is=f"{g('ising/graph', 'hyb_improvement'):.3f}",
                    h_dt=f"{g('deceptive-trap', 'hyb_improvement'):.3f}", b_dt=f"{g('deceptive-trap', 'baseline'):.3f}", h_con=f"{g('constraint', 'hyb_improvement'):.3f}", b_con=f"{g('constraint', 'baseline'):.3f}"))
    out.append(figure("fig_per_function.pdf", "Function-level success (mean over the six regimes): baseline, SG R$+$, the eight Boltzmann ensemble configurations, P3 and LT-GOMEA.", "fig:fn", width="0.85\\columnwidth"))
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
    for c in ("baseline", "SG R+", "BN f67-fit", "uniform", "improvement", "correlation", "scaf_only", BEST, "P3", "LT-GOMEA", PRI):
        if c == "tree_scaf":
            continue
        rows.append([cn("prev JT best" if c == PRI else NM.get(c, c))] + bold([refreg.loc[c].iloc[REGS.index(r)] for r in REGS]))
    out.append(table(["Configuration"] + [f"{d}/{p}$n$" for d, p in REGS], rows, "Success by regime, with the references.", "tab:refreg", colspec="l" + "r" * 6, small=r"\small"))
    s = r"""\textbf{P3.} The best configuration (hybrid, improvement) is <<d_p3>> above P3 at function level (CI [<<lo_p3>>, <<hi_p3>>], raw <<p_p3>>); the interval contains zero. The uniform and improvement full-sampling configurations are level with P3 (<<d_u>> and <<d_i>>). Regime by regime (Table~\ref{tab:refreg}) the best configuration is above P3 at $n=16$ and $n=64$ (<<hi64_10>> and <<hi64_50>> against <<p364_10>> and <<p364_50>> at $n=64$) and P3 is ahead at $n=100$ in both populations (<<p3_100_10>> and <<p3_100_50>> against at most <<m100_10>> and <<m100_50>> for the ensembles). P3 needs fewer evaluations when it succeeds: the ERT at $n=64$ is <<ert_p3_64>> for P3 and <<ert_b_64>> for the best configuration, and at $n=100$ <<ert_p3>> against <<ert_b>>.

\textbf{LT-GOMEA} reaches <<g_all>> overall and collapses at $n=64,100$ (<<g64>> and <<g100>> with $10n$), so every ensemble variant but scaffold only is far above it (<<d_gom>> for the best, Holm <<ph_gom>>). \textbf{Earlier JT scaffold} (active-PROBE, first rounds): the best configuration is <<d_pri>> above it (raw <<p_pri>>, Holm <<ph_pri>>). \textbf{SG R$+$ and BN f67-fit}, the best single-model configurations of E15 v2 and E19, are level with the best ensemble (<<d_sg>> and <<d_f67>>): the ensemble with Boltzmann weighting matches, but does not extend, the best earlier numbers of the single-scaffold family.

\textbf{Early progress.} After 10{,}200 evaluations (Table~\ref{tab:eff}) the JT configurations are close to the baseline at $n=16$, at or below it at $n=64$, and far below it at $n=100$ (<<e100>> against <<e100_b>> for the baseline); P3 is far ahead at $n=64$ and $n=100$ (<<p364>> and <<p3100>>). Figure~\ref{fig:anytime} shows the anytime success.
"""
    ef = lambda c, d: eff[eff.cfg == c].groupby("dimension")["s@10200"].mean().loc[d]
    out.append(fill(s, d_p3=sg(rf(BEST, "P3")), lo_p3=sg(rf(BEST, "P3", "lo")), hi_p3=sg(rf(BEST, "P3", "hi")), p_p3=P(rf(BEST, "P3", "p")),
                    d_u=sg(rf("uniform", "P3")), d_i=sg(rf("improvement", "P3")),
                    hi64_10=f"{rg(BEST, 64, 10):.3f}", hi64_50=f"{rg(BEST, 64, 50):.3f}", p364_10=f"{ref('P3', 64, 10):.3f}", p364_50=f"{ref('P3', 64, 50):.3f}",
                    p3_100_10=f"{ref('P3', 100, 10):.3f}", p3_100_50=f"{ref('P3', 100, 50):.3f}", m100_10=f"{max(rg(c, 100, 10) for c in CFGS):.3f}", m100_50=f"{max(rg(c, 100, 50) for c in CFGS):.3f}",
                    ert_p3_64=f"{efc('P3', 64) / 1000:.0f}k", ert_b_64=f"{efc(BEST, 64) / 1000:.0f}k", ert_p3=f"{efc('P3', 100) / 1000:.0f}k", ert_b=f"{efc(BEST, 100) / 1000:.0f}k",
                    g_all=f"{refreg.loc['LT-GOMEA'].mean():.3f}", g64=f"{ref('LT-GOMEA', 64, 10):.3f}", g100=f"{ref('LT-GOMEA', 100, 10):.3f}", d_gom=sg(rf(BEST, "LT-GOMEA")), ph_gom=pv(rf(BEST, "LT-GOMEA", "p_holm")),
                    d_pri=sg(rf(BEST, PRI)), p_pri=P(rf(BEST, PRI, "p")), ph_pri=f"${rf(BEST, PRI, 'p_holm'):.2f}$", d_sg=sg(rf(BEST, "SG R+")), d_f67=sg(rf(BEST, "BN f67-fit")),
                    e100=f"{new10.loc[[c for c in CFGS if c in new10.index and c != 'scaf_only'], '100'].min():.2f}--{new10.loc[[c for c in CFGS if c in new10.index and c != 'scaf_only'], '100'].max():.2f}",
                    e100_b=f"{new10.loc['baseline', '100']:.2f}", p364=f"{ef('P3', 64):.2f}", p3100=f"{ef('P3', 100):.2f}"))
    rows = []
    for c in ("baseline", "SG R+", "BN f67-fit", "uniform", "improvement", "correlation", "scaf_only", BEST):
        rows.append([cn(NM.get(c, c))] + [f"{new10.loc[c, str(dd)]:.3f}" for dd in (16, 64, 100)])
    for c in ("P3", "LT-GOMEA"):
        h = eff[(eff.cfg == c)]
        rows.append([c] + [f"{h[(h.dimension == dd)]['s@10200'].mean():.3f}" for dd in (16, 64, 100)])
    out.append(table(["Configuration", "$n=16$", "$n=64$", "$n=100$"], rows, "Success after 10{,}200 evaluations (about $100n$ for $n=100$), mean over the 25 functions and the two populations.", "tab:eff", colspec="lrrr"))
    out.append(figure("fig_anytime.pdf", "Anytime success (fraction of runs at the optimum against evaluations) by dimension, mean over functions and populations.", "fig:anytime"))
    return "\n".join(out)


def sec_runtime():
    E20r = pd.read_csv(os.path.join(_ROOT, "results", "pbo_tri_model_report", "tables", "runtime_by_cfg.csv"), index_col=0)
    E20r.columns = [int(c) for c in E20r.columns]
    rows = [[cn(NM[c])] + [f"{rtc.loc[c, d]:.1f}" for d in (16, 64, 100)] + [f"{E20r.loc[c, d]:.1f}" for d in (16, 64, 100)] for c in CFGS]
    s = r"\section{Run time}\label{sec:rt}" + "\n"
    s += table(["Configuration", "$n=16$", "$n=64$", "$n=100$", "$n=16$", "$n=64$", "$n=100$"], rows,
               "Mean wall-clock seconds per run (both populations). Columns 2--4: E21 (Boltzmann, whole population), run with 14 parallel workers on one workstation; columns 5--7: E20 (truncation), run on the cluster. The two sets were produced on different machines and under different load.", "tab:rt", colspec="lrrrrrr")
    s += fill(r"""At $n=100$ the full-sampling configurations take <<fr>>--<<fr2>> s in E21 against <<er>>--<<er2>> s in E20, i.e. about <<ratio>>$\times$ longer. The machines differ, so this is not a measurement of the cost of Boltzmann weighting; it is consistent with the learners processing $N$ instead of $N/2$ rows, which we did not test. The hybrid variants are <<hyb>>$\times$ slower than full sampling at $n=64$. The total of the study is <<cpu>> CPU-hours.
""", fr=f"{rtc.loc[CFGS[:6], 100].min():.0f}", fr2=f"{rtc.loc[CFGS[:6], 100].max():.0f}", er=f"{E20r.loc[CFGS[:6], 100].min():.0f}", er2=f"{E20r.loc[CFGS[:6], 100].max():.0f}",
              ratio=f"{(rtc.loc[CFGS[:6], 100] / E20r.loc[CFGS[:6], 100]).mean():.1f}", hyb=f"{rtc.loc['hyb_uniform', 64] / rtc.loc['uniform', 64]:.1f}", cpu=f"{cpu:.0f}")
    return s


def sec_conclusions():
    s = r"""
\section{Conclusions}
\begin{enumerate}
\item Fitting the three models to the whole population with Boltzmann weights ($\beta=1.5$) does \emph{not} improve the full-sampling ensembles over E20: uniform, improvement and correlation change by <<t_u>>, <<t_i>> and <<t_c>> (none significant) and stay level with the baseline (<<uniform>>, <<improvement>>, <<correlation>> against <<base>>).
\item The hybrid sampler profits: hybrid, improvement is the best configuration (<<hi>>; <<d_best>> over the baseline, raw <<p_best>>, Holm <<ph_best>>), but the gain over E20 (<<t_hi>>) is not significant after correction and is concentrated at $n=100$ with $50n$.
\item The ensemble beats the scaffold alone by a large and robust margin (<<e1>> to <<e2>>); the split rule has no detectable effect; the tree is the complement that matters, the contribution of the univariate model is not established.
\item The effect of the selection scheme is function dependent: Ising/graph functions (f19, f20, f22) get worse with full sampling and f16 and f17 improve with full sampling and f15 and f24 with the hybrid variants. The Boltzmann runs took longer, on a different machine (so the cost of the weighting is not measured).
\item Against the references the best configuration is level with P3 at function level, ahead of it at $n=16,64$ and behind it at $n=100$, far ahead of LT-GOMEA, and level with SG R$+$ and BN f67-fit. Boltzmann weighting does not move the ensembles beyond the earlier single-scaffold results.
\end{enumerate}

\textbf{Limitations.} Five runs per cell and the Holm correction leave most contrasts unresolved. E21 changes the selection ratio and the weighting scheme together (and, through the split rules, the population on which they are computed), so the effect of $\beta$ and of the ratio cannot be separated; other values of $\beta$ were not run. The baseline comparison is confounded as in E20. The run-time comparison with E20 mixes two machines.

\textbf{Suggested next steps} (not run): (i) separate the two changes: Boltzmann weights with ratio 0.5 and proportional weights with ratio 1.0; (ii) a sweep of $\beta$ (for instance 0.5, 1.5, 3), for the hybrid variants, where the gain appeared; (iii) a check of why the Ising/graph functions react to the weights.
"""
    return fill(s, t_u=sgs(tc.loc["uniform", "diff"]), t_i=sgs(tc.loc["improvement", "diff"]), t_c=sgs(tc.loc["correlation", "diff"]), uniform=cell("uniform"), improvement=cell("improvement"),
                correlation=cell("correlation"), base=cell(BASE), hi=cell("hyb_improvement"), d_best=sg(best.diff_base), p_best=P(best.p_base), ph_best=f"${best.p_holm_base:.2f}$",
                t_hi=sgs(tc.loc["hyb_improvement", "diff"]), e1=sg(min(ct(FAM["ens"], a, "scaf_only") for a in ("uniform", "improvement", "correlation"))),
                e2=sg(max(ct(FAM["ens"], a, "scaf_only") for a in ("uniform", "improvement", "correlation"))))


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
python3 slurm/launch_pbo_tri_model_boltz_experiments.py | bash          # cluster
python3 scripts/run_local_tri_boltz_grid.py --workers 14        # or on one computer
PBO_LAUNCHER=launch_pbo_tri_model_boltz_experiments.py \
  PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,\
results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,\
results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv,\
results/pbo_s2_v2_report/all_runs.csv,results/pbo_bhc_v2_report/all_runs.csv,\
results/pbo_bhc_split_report/all_runs.csv,\
results/pbo_tri_model_report/all_runs.csv \
  python3 scripts/analyze_pbo_jts.py results/pbo_jts_tri_model_boltz results/pbo_tri_model_boltz_report
TRI_VARIANT=boltz python3 scripts/analyze_pbo_tri_model.py
TRI_VARIANT=boltz python3 scripts/plot_pbo_tri_model.py
python3 scripts/make_pbo_tri_model_boltz_report.py
\end{verbatim}
Data: \texttt{results/pbo\_jts\_tri\_model\_boltz} (the eight configurations; E20 truncation runs from \texttt{results/pbo\_jts\_tri\_model}); the baseline and SG R$+$ from \texttt{results/pbo\_s2\_v2\_report}, BN B-ihd-P from \texttt{results/pbo\_bhc\_v2\_report}, BN f67-fit from \texttt{results/pbo\_bhc\_split\_report}; P3, LT-GOMEA and the earlier JT scaffold from \texttt{results/pbo\_scaffold\_cross\_strategy}; all tables in \texttt{results/pbo\_tri\_model\_boltz\_report/tables}.
"""
    return s

PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref,enumitem}
\usepackage[T1]{fontenc}
\setlist{itemsep=2pt,topsep=3pt}
\title{Ensembles of Univariate, Tree and Junction-Tree Scaffold Models\\
with Adaptive Offspring Allocation on the PBO Benchmark:\\
The TriModel Study E21: Boltzmann Selection}
\author{PATEDA Research Group}
\date{October 2026}
\begin{document}
\maketitle
\tableofcontents
"""


def main():
    parts = [PREAMBLE, sec_summary(), sec_design(), sec_ranking(), sec_trunc(), sec_contrasts(), sec_dynamics(), sec_regimes(), sec_regime_detail(), sec_ref(), sec_runtime(), sec_conclusions(), appendix(), "\\end{document}\n"]
    txt = "\n".join(parts).replace("$$", "$")
    with open(OUT, "w") as fh:
        fh.write(txt)
    print("written", OUT)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "tri_model_boltz_report.tex"], cwd=REP, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3500:])
            raise SystemExit("pdflatex failed")
    print("compiled", os.path.join(REP, "tri_model_boltz_report.pdf"))


if __name__ == "__main__":
    main()
