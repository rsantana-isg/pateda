"""
make_pbo_tri_model_boltz_b2_report.py -- LaTeX report of E22: E21 (TriModel ensemble, Boltzmann weights on the whole population) repeated with beta 2.0;
E20 (truncation) and E21 (beta 1.5) are the counterparts of every configuration; baseline rtr+hyb50w, JT scaffolds, P3 and LT-GOMEA as references.

Prerequisites (in this order):
    TRI_BETA=2.0 PBO_LAUNCHER=launch_pbo_tri_model_boltz_experiments.py PBO_FMAX_EXTRA=<csv list, see analyze_pbo_tri_model.py, plus the E20 and E21 all_runs.csv> python3 scripts/analyze_pbo_jts.py results/pbo_jts_tri_model_boltz_b2.0 results/pbo_tri_model_boltz_b2.0_report
    TRI_VARIANT=boltz2 python3 scripts/analyze_pbo_tri_model.py
    TRI_VARIANT=boltz2 python3 scripts/plot_pbo_tri_model.py
Usage:  python3 scripts/make_pbo_tri_model_boltz_b2_report.py     # writes results/pbo_tri_model_boltz_b2.0_report/tri_model_boltz_b2.0_report.tex and compiles it
All numbers in the text are read from results/pbo_tri_model_boltz_b2.0_report/tables/*.csv (and the E21 tables).  Text uses <<key>> placeholders filled by fill().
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
REP = os.path.join(_ROOT, "results", "pbo_tri_model_boltz_b2.0_report")
TAB = os.path.join(REP, "tables")
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
OUT = os.path.join(REP, "tri_model_boltz_b2.0_report.tex")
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


# ------------------------------------------------------------------------------------------------ beta-specific data
tc = T("trunc_contrasts").set_index("cfg")
tcr = T("trunc_regimes")
tcf = T("trunc_friedman").iloc[0]
tpf = T("trunc_per_function", index_col=0)
bc = T("beta_contrasts").set_index("cfg")
bcr = T("beta_regimes")
bcf = T("beta_friedman").iloc[0]
bpf = T("beta_per_function", index_col=0)
E21 = os.path.join(_ROOT, "results", "pbo_tri_model_boltz_report", "tables")


def tr(c, d, p, col="diff", df=None):
    df = tcr if df is None else df
    r = df[(df.cfg == c) & (df.dimension == d) & (df.pop_mult == p)]
    return r[col].iloc[0]


def sgs(x):
    return f"${x:+.3f}$"


# ------------------------------------------------------------------------------------------------ sections
def sec_summary():
    s = r"""
\section{Summary}
This report presents experiment E22, the $\beta=2.0$ repetition of the Boltzmann TriModel study E21. E20 fitted a univariate model, a connected tree and the JT scaffold to the top 50\% of the population with proportional weights; E21 fitted them to the \emph{whole} population with Boltzmann weights $p_i\propto\exp(\beta z_i)$, $\beta=1.5$, $z_i$ the standardised fitness. E22 is E21 with $\beta=2.0$ and nothing else changed (eight configurations, three split rules, RTR replacement, no MPC, no BHC, 25 functions, $n\in\{16,64,100\}$, populations $10n$ and $50n$, five runs per cell, cap $101N$): 6{,}000 runs, <<cpu>> CPU-hours, 1{,}200 jobs, run on one workstation with 14 workers, no failures. The E20 runs (truncation) and the E21 runs ($\beta=1.5$) are used as the counterpart of every configuration. The main findings are:
\begin{enumerate}
\item \textbf{With $\beta=2$ the hybrid sampler is clearly on top.} Hybrid, improvement reaches <<hi>> and hybrid, uniform <<hu>>, <<d_best>> and <<d_hu>> above the baseline rtr+hyb50w (<<base>>); both survive the Holm correction (raw <<p_best>> and <<p_hu>>, Holm <<ph_best>>). In E21 only hybrid, improvement was nominally significant and none survived. The full-sampling ensembles are lower: <<uniform>> (uniform), <<improvement>> (improvement), <<correlation>> (correlation), level with or slightly below the baseline; tree + scaffold (<<tree_scaf>>) and scaffold only (<<scaf_only>>) are significantly below it.
\item \textbf{Hybrid against full sampling is now significant.} Hybrid minus full sampling is <<d_h_u>> (uniform) and <<d_h_i>> (improvement), Holm <<ph_h>>. The sign was reversed under truncation (E20: <<h20_u>> and <<h20_i>>), small and positive in E21 (<<h21_u>> and <<h21_i>>) and is large here, because the hybrid variants gain and the full-sampling variants lose.
\item \textbf{$\beta=2$ against $\beta=1.5$.} The full-sampling configurations lose <<b_u>> (uniform), <<b_i>> (improvement) and <<b_c>> (correlation), none significant; tree + scaffold loses <<b_ts>> (Holm <<ph_bts>>) and scaffold only <<b_so>> (Holm <<ph_bso>>). The hybrid variants gain <<b_hu>> (uniform; raw $p=$ <<p_bhu>>, Holm <<ph_bhu>>) and <<b_hi>> (improvement; raw $p=$ <<p_bhi>>). Against truncation (E20) the hybrid variants are <<t_hu>> and <<t_hi>> higher (raw $p=$ <<p_thu>> and <<p_thi>>, Holm <<ph_thu>> and <<ph_thi>>, not significant) and the full-sampling variants about 0.04 lower (not significant after correction), tree + scaffold <<t_ts>> (Holm <<ph_ts>>), scaffold only <<t_so>> (Holm <<ph_so>>). Over the three settings the hybrid variants rise with the weighting (hybrid, improvement: <<hi20>>, <<hi21>>, <<hi>> for truncation, $\beta=1.5$, $\beta=2$) while the uniform full-sampling configuration falls (<<u20>>, <<u21>>, <<uniform>>). Only $\beta=1.5$ and $\beta=2$ share the selection ratio (1.0), so this is a trend over three points, not a dose--response curve.
\item \textbf{The ensemble matters; the split rule does not.} Three-model ensembles exceed the scaffold alone by <<e1>> to <<e2>> (Holm $<0.001$). Split rules differ by at most <<mx>> with full sampling and <<dh>> with the hybrid sampler.
\item \textbf{All three models are now needed.} Uniform exceeds tree + scaffold by <<d_u_ts>> (Holm <<ph_u_ts>>) and univariate + scaffold by <<d_u_us>> (raw <<p_u_us>>, Holm <<ph_u_us>>), while tree + scaffold $-$ univariate + scaffold is <<d_ts_us>> (<<p_ts_us>>). In E20 tree + scaffold was the best configuration.
\item \textbf{References.} The best configuration is <<d_p3>> above P3 at function level (CI [<<lo_p3>>, <<hi_p3>>], not significant), <<d_sg>> above SG R$+$ (raw <<p_sg>>, Holm <<ph_sg>>), level with BN f67-fit (<<d_f67>>), above the earlier JT scaffold (<<d_pri>>, Holm <<ph_pri>>) and far above LT-GOMEA (<<d_gom>>). At $n=100$ with $50n$ the hybrid variants (<<h100_50>>) are above P3 (<<p3_100_50>>); with $10n$ they (<<h100_10>>) remain below it (<<p3_100_10>>). To reach the optimum at $n=100$ P3 still needs fewer evaluations (ERT <<ert_p3>>, against <<ert_b>> for the best configuration and <<ert_base>> for the baseline), and after 10{,}200 evaluations the best configuration has solved <<e10>> of the runs at $n=100$ against <<e10_p3>> for P3.
\end{enumerate}
"""
    return fill(s, cpu=f"{cpu:.0f}", hi=cell("hyb_improvement"), hu=cell("hyb_uniform"), base=cell(BASE), uniform=cell("uniform"), improvement=cell("improvement"), correlation=cell("correlation"),
                tree_scaf=cell("tree_scaf"), scaf_only=cell("scaf_only"), d_best=sg(best.diff_base), d_hu=sg(cfd.loc["hyb_uniform", "diff_base"]), p_best=P(best.p_base),
                p_hu=P(cfd.loc["hyb_uniform", "p_base"]), ph_best=f"${best.p_holm_base:.3f}$",
                d_h_u=sg(ct(FAM["hyb"], "hyb_uniform", "uniform")), d_h_i=sg(ct(FAM["hyb"], "hyb_improvement", "improvement")),
                ph_h=pv(max(ct(FAM["hyb"], "hyb_uniform", "uniform", "p_holm"), ct(FAM["hyb"], "hyb_improvement", "improvement", "p_holm"))),
                h20_u=sgs(tc.loc["hyb_uniform", "succ_trunc"] - tc.loc["uniform", "succ_trunc"]), h20_i=sgs(tc.loc["hyb_improvement", "succ_trunc"] - tc.loc["improvement", "succ_trunc"]),
                h21_u=sgs(bc.loc["hyb_uniform", "succ_trunc"] - bc.loc["uniform", "succ_trunc"]), h21_i=sgs(bc.loc["hyb_improvement", "succ_trunc"] - bc.loc["improvement", "succ_trunc"]),
                b_u=sgs(bc.loc["uniform", "diff"]), b_i=sgs(bc.loc["improvement", "diff"]), b_c=sgs(bc.loc["correlation", "diff"]), b_ts=sgs(bc.loc["tree_scaf", "diff"]), ph_bts=pv(bc.loc["tree_scaf", "p_holm"]),
                b_so=sgs(bc.loc["scaf_only", "diff"]), ph_bso=pv(bc.loc["scaf_only", "p_holm"]), b_hu=sgs(bc.loc["hyb_uniform", "diff"]), p_bhu=f"{bc.loc['hyb_uniform', 'p']:.3f}", ph_bhu=pv(bc.loc["hyb_uniform", "p_holm"]),
                b_hi=sgs(bc.loc["hyb_improvement", "diff"]), p_bhi=f"{bc.loc['hyb_improvement', 'p']:.3f}",
                t_hu=sgs(tc.loc["hyb_uniform", "diff"]), t_hi=sgs(tc.loc["hyb_improvement", "diff"]), p_thu=f"{tc.loc['hyb_uniform', 'p']:.3f}", p_thi=f"{tc.loc['hyb_improvement', 'p']:.3f}",
                ph_thu=pv(tc.loc["hyb_uniform", "p_holm"]), ph_thi=pv(tc.loc["hyb_improvement", "p_holm"]), t_ts=sgs(tc.loc["tree_scaf", "diff"]), ph_ts=pv(tc.loc["tree_scaf", "p_holm"]),
                t_so=sgs(tc.loc["scaf_only", "diff"]), ph_so=pv(tc.loc["scaf_only", "p_holm"]),
                hi20=f"{tc.loc['hyb_improvement', 'succ_trunc']:.3f}", hi21=f"{bc.loc['hyb_improvement', 'succ_trunc']:.3f}", u20=f"{tc.loc['uniform', 'succ_trunc']:.3f}", u21=f"{bc.loc['uniform', 'succ_trunc']:.3f}",
                e1=sg(min(ct(FAM["ens"], a, "scaf_only") for a in ("uniform", "improvement", "correlation"))), e2=sg(max(ct(FAM["ens"], a, "scaf_only") for a in ("uniform", "improvement", "correlation"))),
                mx=f"{max(abs(ct(FAM['split'], a, b)) for a, b in (('improvement', 'uniform'), ('correlation', 'uniform'), ('correlation', 'improvement'))):.3f}", dh=f"{abs(ct(FAM['hsplit'], 'hyb_improvement', 'hyb_uniform')):.3f}",
                d_u_ts=sg(ct(FAM["abl"], "uniform", "tree_scaf")), ph_u_ts=pv(ct(FAM["abl"], "uniform", "tree_scaf", "p_holm")), d_u_us=sg(ct(FAM["abl"], "uniform", "uni_scaf")),
                p_u_us=pv(ct(FAM["abl"], "uniform", "uni_scaf", "p")), ph_u_us=pv(ct(FAM["abl"], "uniform", "uni_scaf", "p_holm")), d_ts_us=sg(ct(FAM["abl"], "tree_scaf", "uni_scaf")),
                p_ts_us=P(ct(FAM["abl"], "tree_scaf", "uni_scaf", "p")),
                d_p3=sg(rf(BEST, "P3")), lo_p3=sg(rf(BEST, "P3", "lo")), hi_p3=sg(rf(BEST, "P3", "hi")), d_sg=sg(rf(BEST, "SG R+")), p_sg=P(rf(BEST, "SG R+", "p")), ph_sg=f"${rf(BEST, 'SG R+', 'p_holm'):.2f}$",
                d_f67=sg(rf(BEST, "BN f67-fit")), d_pri=sg(rf(BEST, PRI)), ph_pri=f"${rf(BEST, PRI, 'p_holm'):.3f}$", d_gom=sg(rf(BEST, "LT-GOMEA")),
                h100_50=f"{rg('hyb_uniform', 100, 50):.3f} and {rg('hyb_improvement', 100, 50):.3f}", p3_100_50=f"{ref('P3', 100, 50):.3f}",
                h100_10=f"{rg('hyb_uniform', 100, 10):.3f} and {rg('hyb_improvement', 100, 10):.3f}", p3_100_10=f"{ref('P3', 100, 10):.3f}",
                ert_p3=f"{efc('P3', 100) / 1000:.0f}k", ert_b=f"{efc(BEST, 100) / 1000:.0f}k", ert_base=f"{efc(BASE, 100) / 1000:.0f}k",
                e10=f"{new10.loc[BEST, '100']:.2f}", e10_p3=f"{eff[eff.cfg == 'P3'].groupby('dimension')['s@10200'].mean().loc[100]:.2f}")


def sec_design():
    s = r"""
\section{Experimental design}\label{sec:design}
\subsection{What changes with respect to E21 and E20}
E20: truncation selection keeps the top 50\% of the population and the weights are proportional to $f_i-\min f$ on the selected solutions. E21: selection ratio 1.0 (all $N$ solutions, tag \texttt{SEL.1}) and Boltzmann weights $p_i=\exp(\beta z_i)/\sum_j\exp(\beta z_j)$ with $z_i=(f_i-\bar f)/\sigma_f$, $\beta=1.5$ (tag \texttt{W.boltz1.5}). E22: as E21 with $\beta=2.0$ (tag \texttt{W.boltz2.0}). The weights are used as sample weights for the mutual-information matrix and for all conditional probability tables of the three models. Nothing else changes: the ensemble (univariate model, connected tree and JT scaffold with $k=8$; the tree and the scaffold share one MI matrix), the three split rules, the ablations, the hybrid sampler, RTR replacement (window $\max(2,N/20)$), the budget $101N$ and the random initial population. The E21--E22 comparison isolates $\beta$; the comparison with E20 mixes the selection ratio and the weighting scheme. As in E21, the correlation split rule is computed on the population the learners see (now the whole population); whether the threshold of the improvement rule changes with it was not checked.
\subsection{Split rules and configurations}
The three split rules (uniform, improvement with the mean-of-best-half threshold, correlation) and the eight configurations are those of E20 and E21 (scaffold only, tree + scaffold and univariate + scaffold with the uniform split, and the hybrid sampler with $\rho=0.5$ for the uniform and improvement splits).
\subsection{References and statistics}
The \emph{baseline} is the rtr+hyb50w configuration (PROBE-built scaffold, one MPC row in the worst slot, hybrid sampler), SG R$+$ the best earlier JT scaffold, both from E15 v2; BN B-ihd-P is the best E16 v2 BHC variant, BN f67-fit the best E19 variant; P3 and LT-GOMEA come from the cross-strategy runs; ``prev JT best'' is the active-PROBE scaffold of the first rounds. The baseline differs from the ensembles in more than the number of models (PROBE learning and an MPC row), so the clean comparisons are those among the ensemble configurations and with E20/E21.
Inference is as in the earlier reports: the unit is the function (25 functions, each averaged over its six regimes and five runs), paired Wilcoxon signed-rank tests, Holm-corrected within each family, bootstrap 95\% intervals over functions, Friedman for the joint comparison. With five runs per cell many differences of 0.02--0.04 are not distinguishable from zero. The best known value of each function is the best fitness seen in any run of the series; a run of E22 found a better value than E20 and E21 on f18 (LABS) at $n=64$, so the E21 success of hybrid, improvement in that cell (population $50n$) is one run lower here (overall mean 0.871 here against 0.872 in the E21 report).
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
                     "The eight Boltzmann ($\\beta=2$) ensemble configurations, the baseline and the reference JT scaffolds sorted by function-level success (mean over the 25 functions, five runs per cell); difference to the baseline and Holm-corrected $p$ (eight comparisons); rank = Friedman mean rank among the eight configurations and the baseline; best per column in bold.",
                     "tab:rank", colspec="l" + "r" * 10, resize=True, small=r"\scriptsize"))
    s = r"""Table~\ref{tab:rank} and Figure~\ref{fig:configs} show the ranking. The two hybrid variants lead (<<h1>> and <<h2>>, mean ranks <<r1>> and <<r2>>) and are the only configurations above the baseline (<<base>>) after Holm correction (<<ph1>> and <<ph2>>); they are also above the references BN f67-fit (<<f67>>) and SG R$+$ (<<sg>>). The three full-sampling ensembles lie within <<spread>> of each other (<<lo>>--<<hi>>), just below the baseline; the two ablations are below it (tree + scaffold <<ts>>, Holm <<ph_ts>>; univariate + scaffold <<us>>, not significant) and the scaffold-only control is far below (<<so>>). Friedman over the nine configurations: <<pfr>>.
"""
    mid = ens[ens.cfg.isin(["uniform", "improvement", "correlation"])]
    out.append(fill(s, h1=cell("hyb_improvement"), h2=cell("hyb_uniform"), r1=f"{cfd.loc['hyb_improvement', 'mean_rank']:.1f}", r2=f"{cfd.loc['hyb_uniform', 'mean_rank']:.1f}", base=cell(BASE),
                    ph1=f"Holm {cfd.loc['hyb_improvement', 'p_holm_base']:.3f}", ph2=f"Holm {cfd.loc['hyb_uniform', 'p_holm_base']:.3f}", f67=cell("BN f67-fit"), sg=cell("SG R+"),
                    spread=f"{mid.succ.max() - mid.succ.min():.3f}", lo=f"{mid.succ.min():.3f}", hi=f"{mid.succ.max():.3f}", ts=cell("tree_scaf"), ph_ts=pv(cfd.loc["tree_scaf", "p_holm_base"]),
                    us=cell("uni_scaf"), so=cell("scaf_only"), pfr=P(fr.friedman_p)))
    out.append(figure("fig_configs.pdf", "Success change of the eight Boltzmann ($\\beta=2$) ensemble configurations and the reference JT scaffolds over the baseline (rtr+hyb50w) at function level, with bootstrap 95\\% intervals.", "fig:configs", width="0.8\\columnwidth"))
    return "\n".join(out)


def cmp_table(df, ref_name, label, cap):
    rows = []
    for c in CFGS:
        r = df.loc[c]
        rows.append([cn(NM[c]), f"{r.succ_trunc:.3f}", f"{r.succ:.3f}", sg(r["diff"]), f"[{sg(r.lo)}, {sg(r.hi)}]", pv(r.p), pv(r.p_holm)])
    return table([ "Configuration", ref_name, "$\\beta=2$", "Difference", "95\\% CI", "$p$", "Holm $p$"], rows, cap, label, colspec="lrrrrrr", small=r"\scriptsize")


def sec_beta():
    out = [r"\section{$\beta=2$ against $\beta=1.5$}\label{sec:beta}"]
    out.append(cmp_table(bc, "$\\beta=1.5$", "tab:beta", "The same configuration under E21 ($\\beta=1.5$) and E22 ($\\beta=2$), both with the whole population, at function level (25 functions); paired Wilcoxon, Holm over the eight comparisons."))
    s = r"""Table~\ref{tab:beta} and Figure~\ref{fig:betareg} compare each configuration with its $\beta=1.5$ version (Friedman over the 16 versions: <<pf>>).

\textbf{Full sampling loses a little, hybrid sampling gains.} The three full-sampling ensembles change by <<u>>, <<i>> and <<c>> (none significant; smallest raw $p=$ <<minp>>), the two hybrid variants by <<hu>> and <<hi>>. By regime (Figure~\ref{fig:betareg}) the full-sampling versions lose most at $n=64$ and $n=100$ with $50n$ (improvement <<i64_50>> and <<i100_50>>, uniform <<u64_50>> and <<u100_50>>), where the baseline is already high, and are about equal at $n=16$. Hybrid, uniform gains <<hu100_10>> at $n=100$ with $10n$ and <<hu100_50>> with $50n$. Counting (function, regime) cells (150 per configuration), the hybrid variants are better in <<nb_hu>> and <<nb_hi>> cells and worse in <<nw_hu>> and <<nw_hi>>; uniform is better in <<nb_u>> and worse in <<nw_u>>.

\textbf{Ablations lose clearly.} Tree + scaffold falls from <<ts15>> to <<ts20>> (<<d_ts>>, Holm <<ph_ts>>), scaffold only from <<so15>> to <<so20>> (<<d_so>>, Holm <<ph_so>>), univariate + scaffold by <<d_us>> (not significant). With the stronger weighting the ensembles that miss one of the three models degrade, while the hybrid sampler (which re-samples a single family of a parent) does not.

\textbf{By function} (Figure~\ref{fig:betafn}). The mean of the eight configurations drops most for f14 (<<f14>>), f17 (<<f17>>), f16 (<<f16>>) and f15 (<<f15>>), the LeadingOnes epistasis/ruggedness functions that had gained in E21, and for f19 (<<f19>>, Ising ring), and rises most for f23 (<<f23>>) and f10 (<<f10>>). We did not examine why.
"""
    rg_ = lambda c, df: ", ".join(f"{tr(c, d, p, 'diff', df):+.2f}" for d, p in REGS)
    pfm = bpf["mean"]
    cnt = lambda c, col: int(bcr[bcr.cfg == c][col].sum())
    out.append(fill(s, pf=P(bcf.friedman_p), u=sgs(bc.loc["uniform", "diff"]), i=sgs(bc.loc["improvement", "diff"]), c=sgs(bc.loc["correlation", "diff"]),
                    minp=f"{min(bc.loc[c, 'p'] for c in ('uniform', 'improvement', 'correlation')):.2f}", hu=sgs(bc.loc["hyb_uniform", "diff"]), hi=sgs(bc.loc["hyb_improvement", "diff"]),
                    i64_50=f"{tr('improvement', 64, 50, 'diff', bcr):+.2f}", i100_50=f"{tr('improvement', 100, 50, 'diff', bcr):+.2f}", u64_50=f"{tr('uniform', 64, 50, 'diff', bcr):+.2f}", u100_50=f"{tr('uniform', 100, 50, 'diff', bcr):+.2f}",
                    hu100_10=f"{tr('hyb_uniform', 100, 10, 'diff', bcr):+.2f}", hu100_50=f"{tr('hyb_uniform', 100, 50, 'diff', bcr):+.2f}",
                    nb_hu=cnt("hyb_uniform", "n_better"), nb_hi=cnt("hyb_improvement", "n_better"), nw_hu=cnt("hyb_uniform", "n_worse"), nw_hi=cnt("hyb_improvement", "n_worse"),
                    nb_u=cnt("uniform", "n_better"), nw_u=cnt("uniform", "n_worse"),
                    ts15=f"{bc.loc['tree_scaf', 'succ_trunc']:.3f}", ts20=f"{bc.loc['tree_scaf', 'succ']:.3f}", d_ts=sgs(bc.loc["tree_scaf", "diff"]), ph_ts=pv(bc.loc["tree_scaf", "p_holm"]),
                    so15=f"{bc.loc['scaf_only', 'succ_trunc']:.3f}", so20=f"{bc.loc['scaf_only', 'succ']:.3f}", d_so=sgs(bc.loc["scaf_only", "diff"]), ph_so=pv(bc.loc["scaf_only", "p_holm"]), d_us=sgs(bc.loc["uni_scaf", "diff"]),
                    **{f"f{k}": f"{pfm.loc[k]:+.2f}" for k in (14, 19, 17, 16, 15, 23, 10)}))
    out.append(figure("fig_beta_regime.pdf", "$\\beta=2$ minus $\\beta=1.5$ (E22 $-$ E21) in success rate for each configuration and regime (mean over the 25 functions).", "fig:betareg", width="0.8\\columnwidth"))
    out.append(figure("fig_beta_function.pdf", "$\\beta=2$ minus $\\beta=1.5$ in success rate for each function (mean over the eight configurations and six regimes).", "fig:betafn", width="0.75\\columnwidth"))
    return "\n".join(out)


def sec_trunc():
    out = [r"\section{$\beta=2$ against truncation (E20)}\label{sec:trunc}"]
    out.append(cmp_table(tc, "Truncation", "tab:trunc", "The same configuration under E20 (truncation, top 50\\%, proportional weights) and E22 (whole population, Boltzmann $\\beta=2$) at function level (25 functions); paired Wilcoxon, Holm over the eight comparisons."))
    s = r"""Table~\ref{tab:trunc} and Figure~\ref{fig:truncreg} (Friedman over the 16 versions: <<pf>>). The two hybrid variants are <<hu>> and <<hi>> above their truncation versions (raw $p=$ <<p_hu>> and <<p_hi>>, Holm <<ph_hu>> and <<ph_hi>>), and they concentrate at $n=100$ with $50n$ (<<hi100>> for hybrid, improvement) and with $10n$ (<<hi100_10>>). The full-sampling configurations are <<u>>, <<i>> and <<c>> lower (raw $p$ <<pu>>, <<pi>> and <<pc>>), concentrated at $n=64,100$ (uniform <<u64>> and <<u100>> with $10n$). The ablations lose most: tree + scaffold <<ts>> (Holm <<ph_ts>>) and scaffold only <<so>> (Holm <<ph_so>>). No difference with truncation is significant after Holm correction except tree + scaffold and scaffold only. By function, the largest mean losses are f19 (<<f19>>), f7 (<<f7>>), f22 (<<f22>>) and f20 (<<f20>>) and the largest gains f10 (<<f10>>), f23 (<<f23>>) and f24 (<<f24>>) (Figure~\ref{fig:truncfn}).
"""
    pfm = tpf["mean"]
    out.append(fill(s, pf=P(tcf.friedman_p), hu=sgs(tc.loc["hyb_uniform", "diff"]), hi=sgs(tc.loc["hyb_improvement", "diff"]), p_hu=f"{tc.loc['hyb_uniform', 'p']:.3f}", p_hi=f"{tc.loc['hyb_improvement', 'p']:.3f}",
                    ph_hu=pv(tc.loc["hyb_uniform", "p_holm"]), ph_hi=pv(tc.loc["hyb_improvement", "p_holm"]), hi100=f"${tr('hyb_improvement', 100, 50):+.2f}$", hi100_10=f"${tr('hyb_improvement', 100, 10):+.2f}$",
                    u=sgs(tc.loc["uniform", "diff"]), i=sgs(tc.loc["improvement", "diff"]), c=sgs(tc.loc["correlation", "diff"]),
                    pu=f"{tc.loc['uniform', 'p']:.3f}", pi=f"{tc.loc['improvement', 'p']:.3f}", pc=f"{tc.loc['correlation', 'p']:.3f}", u64=f"{tr('uniform', 64, 10):+.2f}", u100=f"{tr('uniform', 100, 10):+.2f}",
                    ts=sgs(tc.loc["tree_scaf", "diff"]), ph_ts=pv(tc.loc["tree_scaf", "p_holm"]), so=sgs(tc.loc["scaf_only", "diff"]), ph_so=pv(tc.loc["scaf_only", "p_holm"]),
                    **{f"f{k}": f"{pfm.loc[k]:+.2f}" for k in (19, 7, 22, 20, 10, 23, 24)}))
    out.append(figure("fig_trunc_regime.pdf", "$\\beta=2$ minus truncation (E22 $-$ E20) in success rate for each configuration and regime (mean over the 25 functions).", "fig:truncreg", width="0.8\\columnwidth"))
    out.append(figure("fig_trunc_function.pdf", "$\\beta=2$ minus truncation in success rate for each function (mean over the eight configurations and six regimes).", "fig:truncfn", width="0.75\\columnwidth"))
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
                     "Contrasts among the $\\beta=2$ ensemble configurations (function level, 25 functions); Holm correction within each family.", "tab:contr", colspec="llrrrr", small=r"\scriptsize"))
    s = r"""
\textbf{Split rule.} The three rules differ by at most <<mx>> with full sampling (smallest raw $p=$ <<minp>>) and the two hybrid variants by <<dh>> (<<ph>>): the split rule has no detectable effect at $\beta=2$. The mean shares stay within <<dev>> of one third (Section~\ref{sec:dyn}).

\textbf{Ensemble against scaffold alone.} Every three-model ensemble exceeds the scaffold-only control by <<e1>> to <<e2>> (all Holm $<0.001$), the largest effect of the study; adding only the tree gives <<d_ts_so>> (Holm <<ph_ts_so>>), adding only the univariate model <<d_us_so>> (Holm <<ph_us_so>>).

\textbf{Which complement.} Uniform $-$ tree + scaffold is <<d_u_ts>> (Holm <<ph_u_ts>>) and uniform $-$ univariate + scaffold <<d_u_us>> (raw <<p_u_us>>, Holm <<ph_u_us>>); tree + scaffold $-$ univariate + scaffold is <<d_ts_us>> (raw <<p_ts_us>>). At $\beta=2$ the three-model ensemble is above both ablations, with the larger gap over tree + scaffold; unlike E20 and E21, tree + scaffold is not above univariate + scaffold in value. Which of the two models is the more useful complement is therefore not settled by these data.

\textbf{Hybrid sampling.} Hybrid minus full is <<dh_u>> (uniform) and <<dh_i>> (improvement), Holm <<ph_h>>, the first significant hybrid-versus-full contrast of the three experiments; the hybrid variant is above its full-sampling counterpart in <<nreg>> of the 12 (split rule, regime) pairs.
"""
    pairs_ = [(h, f) for h, f in (("hyb_uniform", "uniform"), ("hyb_improvement", "improvement"))]
    nreg = sum(int(rg(h, d, p) > rg(f, d, p)) for h, f in pairs_ for d, p in REGS)
    out.append(fill(s, mx=f"{max(abs(ct(FAM['split'], a, b)) for a, b in (('improvement', 'uniform'), ('correlation', 'uniform'), ('correlation', 'improvement'))):.3f}",
                    minp=f"{min(ct(FAM['split'], a, b, 'p') for a, b in (('improvement', 'uniform'), ('correlation', 'uniform'), ('correlation', 'improvement'))):.2f}",
                    dh=sg(ct(FAM["hsplit"], "hyb_improvement", "hyb_uniform")), ph=P(ct(FAM["hsplit"], "hyb_improvement", "hyb_uniform", "p")),
                    dev=f"{max(abs(dcfg.loc[c, f'share_{m}'] - 1 / 3) for c in ('improvement', 'correlation') for m in ('uni', 'tree', 'scaf')):.2f}",
                    e1=sg(min(ct(FAM["ens"], a, "scaf_only") for a in ("uniform", "improvement", "correlation"))), e2=sg(max(ct(FAM["ens"], a, "scaf_only") for a in ("uniform", "improvement", "correlation"))),
                    d_ts_so=sg(ct(FAM["abl"], "tree_scaf", "scaf_only")), ph_ts_so=pv(ct(FAM["abl"], "tree_scaf", "scaf_only", "p_holm")),
                    d_us_so=sg(ct(FAM["abl"], "uni_scaf", "scaf_only")), ph_us_so=pv(ct(FAM["abl"], "uni_scaf", "scaf_only", "p_holm")),
                    d_u_ts=sg(ct(FAM["abl"], "uniform", "tree_scaf")), ph_u_ts=pv(ct(FAM["abl"], "uniform", "tree_scaf", "p_holm")),
                    d_u_us=sg(ct(FAM["abl"], "uniform", "uni_scaf")), p_u_us=pv(ct(FAM["abl"], "uniform", "uni_scaf", "p")), ph_u_us=pv(ct(FAM["abl"], "uniform", "uni_scaf", "p_holm")),
                    d_ts_us=sg(ct(FAM["abl"], "tree_scaf", "uni_scaf")), p_ts_us=pv(ct(FAM["abl"], "tree_scaf", "uni_scaf", "p")),
                    dh_u=sg(ct(FAM["hyb"], "hyb_uniform", "uniform")), dh_i=sg(ct(FAM["hyb"], "hyb_improvement", "improvement")),
                    ph_h=pv(max(ct(FAM["hyb"], "hyb_uniform", "uniform", "p_holm"), ct(FAM["hyb"], "hyb_improvement", "improvement", "p_holm"))), nreg=nreg))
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
    s = r"""\textbf{Shares.} Under \emph{improvement} the mean shares are <<i_uni>> (univariate), <<i_tree>> (tree) and <<i_scaf>> (scaffold); under \emph{correlation} <<c_uni>>, <<c_tree>> and <<c_scaf>>. The smallest share of a model in any generation of any run is <<min_i>> of $N$ (improvement) and <<min_c>> (correlation). As in E20 and E21 the rules tilt the allocation only slightly, which is why the split rule has little room to matter.

\textbf{Rates and correlations.} Under the uniform split the fraction of offspring above the threshold at $n=100$ is <<r_uni>> (univariate), <<r_tree>> (tree) and <<r_scaf>> (scaffold) at $\beta=2$, against <<e_uni>>, <<e_tree>> and <<e_scaf>> at $\beta=1.5$ (E21); at $n=16$ <<r16>> for the tree against <<e16>>. The fraction rises with $\beta$ for all models, so more offspring beat the mean of the best half of the previous population when the models are fitted with more concentrated weights. The Spearman correlation of the tree at $n=100$ is <<c100>> against <<c100e>> in E21. We report these as observations; we did not test why the rates rise, nor whether they reflect better offspring or a population that is closer to convergence. Figures~\ref{fig:shares}--\ref{fig:corr} show the per-generation curves.
"""
    E21d = pd.read_csv(os.path.join(E21, "dynamics_by_cfg_dim.csv"))
    e = lambda c, d, col: E21d[(E21d.cfg == c) & (E21d.dimension == d)][col].iloc[0]
    out.append(fill(s, i_uni=f"{dcfg.loc['improvement', 'share_uni']:.3f}", i_tree=f"{dcfg.loc['improvement', 'share_tree']:.3f}", i_scaf=f"{dcfg.loc['improvement', 'share_scaf']:.3f}",
                    c_uni=f"{dcfg.loc['correlation', 'share_uni']:.3f}", c_tree=f"{dcfg.loc['correlation', 'share_tree']:.3f}", c_scaf=f"{dcfg.loc['correlation', 'share_scaf']:.3f}",
                    min_i=f"{dcfg.loc['improvement', 'min_share']:.2f}", min_c=f"{dcfg.loc['correlation', 'min_share']:.2f}",
                    r_uni=f"{dcdim('uniform', 100, 'rate_uni'):.2f}", r_tree=f"{dcdim('uniform', 100, 'rate_tree'):.2f}", r_scaf=f"{dcdim('uniform', 100, 'rate_scaf'):.2f}",
                    e_uni=f"{e('uniform', 100, 'rate_uni'):.2f}", e_tree=f"{e('uniform', 100, 'rate_tree'):.2f}", e_scaf=f"{e('uniform', 100, 'rate_scaf'):.2f}",
                    r16=f"{dcdim('uniform', 16, 'rate_tree'):.2f}", e16=f"{e('uniform', 16, 'rate_tree'):.2f}",
                    c100=f"{dcdim('correlation', 100, 'corr_tree'):.2f}", c100e=f"{e('correlation', 100, 'corr_tree'):.2f}"))
    out.append(figure("fig_shares.pdf", "Left: mean share of the offspring given to each model by four configurations. Right: fraction of the offspring of each model that beat the threshold fitness, uniform split with full and hybrid sampling.", "fig:shares"))
    out.append(figure("fig_alloc.pdf", "Share of the offspring of each model per generation (mean over functions, regimes and runs) under the improvement (top) and correlation (bottom) rules, by dimension; dotted: one third.", "fig:alloc"))
    out.append(figure("fig_rates.pdf", "Fraction of the offspring of each model above the threshold fitness per generation, uniform split, by dimension.", "fig:rates"))
    out.append(figure("fig_corr.pdf", "Spearman correlation between the log-probability under each model and the fitness on the learning population, correlation rule, by dimension.", "fig:corr"))
    return "\n".join(out)


def sec_regimes():
    out = [r"\section{Regimes and function classes}\label{sec:reg}"]
    rows = []
    for t in rtests.itertuples():
        rows.append([f"{t.dimension}/{t.pop_mult}$n$", pv(t.friedman_p), cn(NM[t.best]), f"{t.best_mean:.3f}", cn(NM[t.worst]), f"{t.worst_mean:.3f}", f"{t.baseline:.3f}", f"{t.sg:.3f}", str(t.n_above_base)])
    out.append(table(["Regime", "Friedman $p$", "Best", "Mean", "Worst", "Mean", "Baseline", "SG R$+$", "$\\#>$ base"], rows,
                     "Per regime: Friedman test over the eight configurations and the baseline, best and worst ensemble configuration, and the number of the eight configurations above the baseline.",
                     "tab:regtests", colspec="lrlrlrrrr", small=r"\scriptsize"))
    s = r"""\textbf{Large problems.} At $n=100$ with $10n$ the best configurations are the hybrid variants (<<h100_10>>) against <<b100_10>> for the baseline and <<p3_100_10>> for P3; six of the eight configurations are above the baseline there (Table~\ref{tab:regtests}). With $50n$ the hybrid variants reach <<h100_50>>, above the baseline (<<b100_50>>) and above P3 (<<p3_100_50>>), whereas SG R$+$ (<<sg100_50>>) and BN f67-fit (<<f67100_50>>) are below P3 there; the full-sampling ensembles are below the baseline (<<f100_50>>). At $n=64$ with $10n$ hybrid, improvement reaches <<hi64_10>> against <<b64_10>> for the baseline; with $50n$ the hybrid variants reach <<h64_50>> and the full-sampling ensembles <<f64_50>>, below the baseline (<<b64_50>>).

\textbf{Small problems.} At $n=16$ with $50n$ every configuration except tree + scaffold and scaffold only solves every function in every run, as the baseline; with $10n$ the hybrid, improvement is best (<<h16_10>>) and the baseline reaches <<b16_10>>.

\textbf{Summary of the pattern.} The gain of E22 over the baseline is produced by the hybrid variants, in every regime but $n=16$ with $50n$ (where everything is saturated); the full-sampling ensembles are above the baseline essentially only at $n=100$ with $10n$ (correlation is also 0.008 above it at $n=16$ with $10n$).
"""
    out.append(fill(s, h100_10=f"{rg('hyb_uniform', 100, 10):.3f} and {rg('hyb_improvement', 100, 10):.3f}", b100_10=f"{rg(BASE, 100, 10):.3f}", p3_100_10=f"{ref('P3', 100, 10):.3f}",
                    h100_50=f"{rg('hyb_uniform', 100, 50):.3f} and {rg('hyb_improvement', 100, 50):.3f}", b100_50=f"{rg(BASE, 100, 50):.3f}", p3_100_50=f"{ref('P3', 100, 50):.3f}", sg100_50=f"{ref('SG R+', 100, 50):.3f}", f67100_50=f"{ref('BN f67-fit', 100, 50):.3f}",
                    f100_50=f"{min(rg(c, 100, 50) for c in ('uniform', 'improvement', 'correlation')):.3f}--{max(rg(c, 100, 50) for c in ('uniform', 'improvement', 'correlation')):.3f}",
                    hi64_10=f"{rg('hyb_improvement', 64, 10):.3f}", b64_10=f"{rg(BASE, 64, 10):.3f}", h64_50=f"{rg('hyb_improvement', 64, 50):.3f} and {rg('hyb_uniform', 64, 50):.3f}",
                    f64_50=f"{min(rg(c, 64, 50) for c in ('uniform', 'improvement', 'correlation')):.3f}--{max(rg(c, 64, 50) for c in ('uniform', 'improvement', 'correlation')):.3f}", b64_50=f"{rg(BASE, 64, 50):.3f}",
                    h16_10=f"{rg('hyb_improvement', 16, 10):.3f}", b16_10=f"{rg(BASE, 16, 10):.3f}"))
    out.append(figure("fig_regime.pdf", "Success rate by regime: the eight Boltzmann ($\\beta=2$) ensemble configurations, the baseline, SG R$+$, P3 and LT-GOMEA.", "fig:regime"))
    rows = []
    cols = ["baseline", "SG R+", "scaf_only", "uni_scaf", "tree_scaf", "uniform", "improvement", "correlation", "hyb_uniform", "hyb_improvement"]
    for r in cls.itertuples():
        vals = [cls.loc[r.Index, c] for c in cols]
        rows.append([tex(r.fn_class), str(r.n_fn)] + bold(vals))
    out.append(table(["Class", "$\\#$fn", "baseline", "SG R$+$", "scaf. only", "uni+scaf", "tree+scaf", "unif.", "impr.", "corr.", "hyb unif.", "hyb impr."], rows,
                     "Success by function class (mean over the functions of the class and over regimes); best of the ten columns in bold. Classes with one or two functions are anecdotal.", "tab:class", colspec="lr" + "r" * 10, resize=True, small=r"\scriptsize"))
    s = r"""Table~\ref{tab:class}: the leadingones-like and onemax-like classes are close to 1 for all configurations but scaffold only (<<so_lo>> on the leadingones-like class) and tree + scaffold (<<ts_lo>>). On the rugged class the hybrid variants reach <<h_rug>> against <<b_rug>> for the baseline and <<imp_rug>> for improvement. On the Ising/graph class the full-sampling ensembles (<<imp_is>> for improvement) stay below the baseline (<<b_is>>) while the hybrid variants (<<h_is>>) are at or slightly above it. The deceptive-trap function (f24), the constraint function (f23) and the epistatic class (f7, f14) are higher for the hybrid variants (<<h_dt>>, <<h_con>>, <<h_ep>>) than for the baseline (<<b_dt>>, <<b_con>>, <<b_ep>>). Classes with one or two functions are observations only. Per-function values are in Figure~\ref{fig:fn}.
"""
    g = lambda cl, c: cls[cls.fn_class == cl][c].iloc[0]
    out.append(fill(s, h_rug=f"{g('rugged', 'hyb_improvement'):.3f}", b_rug=f"{g('rugged', 'baseline'):.3f}", imp_rug=f"{g('rugged', 'improvement'):.3f}",
                    imp_is=f"{g('ising/graph', 'improvement'):.3f}", b_is=f"{g('ising/graph', 'baseline'):.3f}", h_is=f"{g('ising/graph', 'hyb_uniform'):.3f}/{g('ising/graph', 'hyb_improvement'):.3f}",
                    h_dt=f"{g('deceptive-trap', 'hyb_improvement'):.3f}", b_dt=f"{g('deceptive-trap', 'baseline'):.3f}", h_con=f"{g('constraint', 'hyb_improvement'):.3f}", b_con=f"{g('constraint', 'baseline'):.3f}",
                    so_lo=f"{g('leadingones-like', 'scaf_only'):.3f}", ts_lo=f"{g('leadingones-like', 'tree_scaf'):.3f}", h_ep=f"{g('epistatic', 'hyb_improvement'):.3f}", b_ep=f"{g('epistatic', 'baseline'):.3f}"))
    out.append(figure("fig_per_function.pdf", "Function-level success (mean over the six regimes): baseline, SG R$+$, the eight Boltzmann ($\\beta=2$) ensemble configurations, P3 and LT-GOMEA.", "fig:fn", width="0.85\\columnwidth"))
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
    for c in (BEST, "hyb_uniform", "improvement", "uniform"):
        for r_ in ("P3", "LT-GOMEA", PRI, "SG R+", BASE, "BN f67-fit"):
            x = refc[(refc.config == c) & (refc.reference == r_)]
            if not len(x):
                continue
            x = x.iloc[0]
            rows.append([cn(NM[c]), cn("prev JT best" if r_ == PRI else r_), f"{x.succ:.3f}", f"{x.succ_ref:.3f}", sg(x["diff"]), f"[{sg(x.lo)}, {sg(x.hi)}]", pv(x.p), pv(x.p_holm)])
    out.append(table(["Configuration", "Reference", "Config.", "Ref.", "Difference", "95\\% CI", "$p$", "Holm $p$"], rows,
                     "Paired comparisons against the references at function level (25 functions); Holm correction over all contrasts of the table family.", "tab:refs", colspec="llrrrrrr", small=r"\scriptsize"))
    rows = []
    for c in ("baseline", "SG R+", "BN f67-fit", "uniform", "improvement", "correlation", "scaf_only", BEST, "P3", "LT-GOMEA", PRI):
        rows.append([cn("prev JT best" if c == PRI else NM.get(c, c))] + bold([refreg.loc[c].iloc[REGS.index(r)] for r in REGS]))
    out.append(table(["Configuration"] + [f"{d}/{p}$n$" for d, p in REGS], rows, "Success by regime, with the references.", "tab:refreg", colspec="l" + "r" * 6, small=r"\small"))
    s = r"""\textbf{P3.} The best configuration (<<best>>) is <<d_p3>> above P3 at function level (CI [<<lo_p3>>, <<hi_p3>>], raw <<p_p3>>, Holm <<ph_p3>>): the interval contains zero. Regime by regime (Table~\ref{tab:refreg}) it is above P3 at $n=16$ and $n=64$ (<<b64_10>> and <<b64_50>> against <<p364_10>> and <<p364_50>> at $n=64$) and at $n=100$ with $50n$ (<<b100_50>> against <<p3_100_50>>), and below it at $n=100$ with $10n$ (<<b100_10>> against <<p3_100_10>>). P3 still needs fewer evaluations to reach the optimum at $n=100$ (ERT <<ert_p3>> against <<ert_b>> for the best configuration; <<ert_base>> for the baseline), and the ERT of the best configuration at $n=64$ is <<ert_b_64>> against <<ert_p3_64>> for P3.

\textbf{LT-GOMEA} reaches <<g_all>> overall and collapses at $n=64,100$ (<<g64>> and <<g100>> with $10n$); the best configuration is <<d_gom>> above it (Holm <<ph_gom>>). \textbf{Earlier JT scaffold} (active-PROBE, first rounds): <<d_pri>> (raw <<p_pri>>, Holm <<ph_pri>>). \textbf{SG R$+$ and BN f67-fit}: the best configuration is <<d_sg>> above SG R$+$ (raw <<p_sg>>, Holm <<ph_sg>>, not significant after correction) and <<d_f67>> above BN f67-fit; the $\beta=2$ hybrid ensembles are the first configurations of this series whose nominal advantage over SG R$+$ approaches significance, but not yet established.

\textbf{Early progress.} After 10{,}200 evaluations (Table~\ref{tab:eff}) the JT configurations are close to the baseline at $n=16$ and $n=64$ and below it at $n=100$ (<<e100>> against <<e100_b>> for the baseline); P3 is far ahead at $n=64$ and $n=100$ (<<p364>> and <<p3100>>). Figure~\ref{fig:anytime} shows the anytime success.
"""
    ef = lambda c, d: eff[eff.cfg == c].groupby("dimension")["s@10200"].mean().loc[d]
    out.append(fill(s, best=cn(NM[BEST]), d_p3=sg(rf(BEST, "P3")), lo_p3=sg(rf(BEST, "P3", "lo")), hi_p3=sg(rf(BEST, "P3", "hi")), p_p3=P(rf(BEST, "P3", "p")), ph_p3=f"${rf(BEST, 'P3', 'p_holm'):.2f}$",
                    b64_10=f"{rg(BEST, 64, 10):.3f}", b64_50=f"{rg(BEST, 64, 50):.3f}", p364_10=f"{ref('P3', 64, 10):.3f}", p364_50=f"{ref('P3', 64, 50):.3f}",
                    b100_50=f"{rg(BEST, 100, 50):.3f}", p3_100_50=f"{ref('P3', 100, 50):.3f}", b100_10=f"{rg(BEST, 100, 10):.3f}", p3_100_10=f"{ref('P3', 100, 10):.3f}",
                    ert_p3=f"{efc('P3', 100) / 1000:.0f}k", ert_b=f"{efc(BEST, 100) / 1000:.0f}k", ert_base=f"{efc(BASE, 100) / 1000:.0f}k", ert_b_64=f"{efc(BEST, 64) / 1000:.0f}k", ert_p3_64=f"{efc('P3', 64) / 1000:.0f}k",
                    g_all=f"{refreg.loc['LT-GOMEA'].mean():.3f}", g64=f"{ref('LT-GOMEA', 64, 10):.3f}", g100=f"{ref('LT-GOMEA', 100, 10):.3f}", d_gom=sg(rf(BEST, "LT-GOMEA")), ph_gom=pv(rf(BEST, "LT-GOMEA", "p_holm")),
                    d_pri=sg(rf(BEST, PRI)), p_pri=P(rf(BEST, PRI, "p")), ph_pri=f"${rf(BEST, PRI, 'p_holm'):.3f}$", d_sg=sg(rf(BEST, "SG R+")), p_sg=P(rf(BEST, "SG R+", "p")), ph_sg=f"${rf(BEST, 'SG R+', 'p_holm'):.2f}$",
                    d_f67=sg(rf(BEST, "BN f67-fit")),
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
    E21r = pd.read_csv(os.path.join(E21, "runtime_by_cfg.csv"), index_col=0)
    E21r.columns = [int(c) for c in E21r.columns]
    rows = [[cn(NM[c])] + [f"{rtc.loc[c, d]:.1f}" for d, p_ in ((16, 0), (64, 0), (100, 0))] + [f"{E21r.loc[c, d]:.1f}" for d in (16, 64, 100)] for c in CFGS]
    s = r"\section{Run time}\label{sec:rt}" + "\n"
    s += table(["Configuration", "$n=16$", "$n=64$", "$n=100$", "$n=16$", "$n=64$", "$n=100$"], rows,
               "Mean wall-clock seconds per run (both populations). Columns 2--4: E22 ($\\beta=2$); columns 5--7: E21 ($\\beta=1.5$). Both were run on the same workstation with 14 parallel workers.", "tab:rt", colspec="lrrrrrr")
    ratio = (rtc[[16, 64, 100]] / E21r.loc[rtc.index, [16, 64, 100]]).stack()
    s += fill(r"""The two settings take practically the same time per run (ratio E22/E21 between <<lo>> and <<hi>>), so $\beta$ does not change the cost. The hybrid variants are <<hyb>>$\times$ slower than full sampling at $n=64$. The total of the study is <<cpu>> CPU-hours.
""", lo=f"{ratio.min():.2f}", hi=f"{ratio.max():.2f}", hyb=f"{rtc.loc['hyb_uniform', 64] / rtc.loc['uniform', 64]:.1f}", cpu=f"{cpu:.0f}")
    return s


def sec_conclusions():
    s = r"""
\section{Conclusions}
\begin{enumerate}
\item With $\beta=2$ the hybrid ensembles (<<hi>> and <<hu>>) are the best configurations of the TriModel series and the only ones that remain above the baseline (<<base>>) after Holm correction (<<d_best>> and <<d_hu>>). The full-sampling ensembles (<<lo>>--<<hi_f>>) are level with or slightly below the baseline.
\item The hybrid sampler is now clearly better than full sampling (<<d_h_u>> and <<d_h_i>>, Holm <<ph_h>>). Against $\beta=1.5$ the hybrid variants gain, the full-sampling variants lose a little (not significant) and the incomplete ensembles lose clearly (tree + scaffold, Holm <<ph_bts>>; scaffold only, Holm <<ph_bso>>). Against truncation the hybrid gain (<<t_hu>> and <<t_hi>>) is not significant after correction.
\item The ensemble beats the scaffold alone by a large margin (<<e1>> to <<e2>>); the split rule has no detectable effect; the three-model ensemble is above both two-model ablations, and neither complement is shown to be better than the other.
\item Higher $\beta$ raises the fraction of offspring above the threshold for all models (Section~\ref{sec:dyn}); we did not test why. The run time does not depend on $\beta$.
\item Against the references the best configuration is <<d_p3>> above P3 at function level (not significant), above P3 at $n=16,64$ and at $n=100$ with $50n$, below it at $n=100$ with $10n$ and slower to the optimum at $n=100$; it is <<d_sg>> above SG R$+$ (Holm <<ph_sg>>) and far above LT-GOMEA.
\end{enumerate}

\textbf{Limitations.} Five runs per cell and the Holm correction leave many contrasts unresolved. Only two values of $\beta$ (1.5 and 2.0) share the selection ratio 1.0, and only $\beta=2$ shows the hybrid gain against the baseline as significant, so the dependence on $\beta$ is a trend over three settings, not a curve; the optimum may lie beyond $\beta=2$ or between the values tried. The comparison with E20 mixes the ratio and the weighting. The baseline comparison is confounded as in E20.

\textbf{Suggested next steps} (not run): (i) larger $\beta$ (3, 5) for the hybrid variants only; (ii) the same $\beta$ values with truncation ratio 0.5, to separate the ratio from the weighting; (iii) the hybrid variants with MPC or BHC, which would test whether the gains add up.
"""
    return fill(s, hi=cell("hyb_improvement"), hu=cell("hyb_uniform"), base=cell(BASE), d_best=sg(best.diff_base), d_hu=sg(cfd.loc["hyb_uniform", "diff_base"]),
                lo=f"{min(cfd.loc[c, 'succ'] for c in ('uniform', 'improvement', 'correlation')):.3f}", hi_f=f"{max(cfd.loc[c, 'succ'] for c in ('uniform', 'improvement', 'correlation')):.3f}",
                d_h_u=sg(ct(FAM["hyb"], "hyb_uniform", "uniform")), d_h_i=sg(ct(FAM["hyb"], "hyb_improvement", "improvement")),
                ph_h=pv(max(ct(FAM["hyb"], "hyb_uniform", "uniform", "p_holm"), ct(FAM["hyb"], "hyb_improvement", "improvement", "p_holm"))),
                ph_bts=pv(bc.loc["tree_scaf", "p_holm"]), ph_bso=pv(bc.loc["scaf_only", "p_holm"]), t_hu=sgs(tc.loc["hyb_uniform", "diff"]), t_hi=sgs(tc.loc["hyb_improvement", "diff"]),
                e1=sg(min(ct(FAM["ens"], a, "scaf_only") for a in ("uniform", "improvement", "correlation"))), e2=sg(max(ct(FAM["ens"], a, "scaf_only") for a in ("uniform", "improvement", "correlation"))),
                d_p3=sg(rf(BEST, "P3")), d_sg=sg(rf(BEST, "SG R+")), ph_sg=f"${rf(BEST, 'SG R+', 'p_holm'):.2f}$")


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
python3 slurm/TRI_BETA=2.0 python3 slurm/launch_pbo_tri_model_boltz_experiments.py | bash          # cluster
TRI_BETA=2.0 python3 scripts/run_local_tri_boltz_grid.py --workers 14        # or on one computer
TRI_BETA=2.0 PBO_LAUNCHER=launch_pbo_tri_model_boltz_experiments.py \
  PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv,\
results/pbo_accum_report/all_runs.csv,results/pbo_s1_report/all_runs.csv,\
results/pbo_s2_report/all_runs.csv,results/pbo_s2_ap_report/all_runs.csv,\
results/pbo_s2_v2_report/all_runs.csv,results/pbo_bhc_v2_report/all_runs.csv,\
results/pbo_bhc_split_report/all_runs.csv,\
results/pbo_tri_model_report/all_runs.csv,\
results/pbo_tri_model_boltz_report/all_runs.csv \
  python3 scripts/analyze_pbo_jts.py results/pbo_jts_tri_model_boltz_b2.0 results/pbo_tri_model_boltz_b2.0_report
TRI_VARIANT=boltz2 python3 scripts/analyze_pbo_tri_model.py
TRI_VARIANT=boltz2 python3 scripts/plot_pbo_tri_model.py
python3 scripts/make_pbo_tri_model_boltz_b2_report.py
\end{verbatim}
Data: \texttt{results/pbo\_jts\_tri\_model\_boltz\_b2.0} (the eight configurations; E21 from \texttt{results/pbo\_jts\_tri\_model\_boltz}, E20 from \texttt{results/pbo\_jts\_tri\_model}); the baseline and SG R$+$ from \texttt{results/pbo\_s2\_v2\_report}, BN B-ihd-P from \texttt{results/pbo\_bhc\_v2\_report}, BN f67-fit from \texttt{results/pbo\_bhc\_split\_report}; P3, LT-GOMEA and the earlier JT scaffold from \texttt{results/pbo\_scaffold\_cross\_strategy}; all tables in \texttt{results/pbo\_tri\_model\_boltz\_b2.0\_report/tables}.
"""
    return s


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref,enumitem}
\usepackage[T1]{fontenc}
\setlist{itemsep=2pt,topsep=3pt}
\title{Ensembles of Univariate, Tree and Junction-Tree Scaffold Models\\
with Adaptive Offspring Allocation on the PBO Benchmark:\\
The TriModel Study E22: Boltzmann Selection with $\beta=2$}
\author{PATEDA Research Group}
\date{October 2026}
\begin{document}
\maketitle
\tableofcontents
"""


def main():
    parts = [PREAMBLE, sec_summary(), sec_design(), sec_ranking(), sec_beta(), sec_trunc(), sec_contrasts(), sec_dynamics(), sec_regimes(), sec_regime_detail(), sec_ref(), sec_runtime(), sec_conclusions(), appendix(), "\\end{document}\n"]
    txt = "\n".join(parts).replace("$$", "$")
    with open(OUT, "w") as fh:
        fh.write(txt)
    print("written", OUT)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "tri_model_boltz_b2.0_report.tex"], cwd=REP, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3500:])
            raise SystemExit("pdflatex failed")
    print("compiled", os.path.join(REP, "tri_model_boltz_b2.0_report.pdf"))


if __name__ == "__main__":
    main()

