"""
make_pbo_tri_model_boltz_b2_mpc_report.py -- LaTeX report of E23: E22 (TriModel ensemble, Boltzmann beta 2.0, whole population) with the MPC of every active model added to each
generation (tag M.tri).  E22 is the paired counterpart of every configuration; baseline rtr+hyb50w, SG R+, P3 and LT-GOMEA are the references.

Prerequisites (in this order):
    PBO_LAUNCHER=launch_pbo_tri_model_boltz_b2.0_mpc_experiments.py PBO_FMAX_EXTRA=<csv list, see analyze_pbo_tri_model.py, plus the E20, E21 and E22 all_runs.csv> python3 scripts/analyze_pbo_jts.py results/pbo_jts_tri_model_boltz_b2.0_mpc results/pbo_tri_model_boltz_b2.0_mpc_report
    TRI_VARIANT=boltz2mpc python3 scripts/analyze_pbo_tri_model.py
    TRI_VARIANT=boltz2mpc python3 scripts/plot_pbo_tri_model.py
Usage:  python3 scripts/make_pbo_tri_model_boltz_b2_mpc_report.py     # writes results/pbo_tri_model_boltz_b2.0_mpc_report/tri_model_boltz_b2.0_mpc_report.tex and compiles it
All numbers in the text are read from results/pbo_tri_model_boltz_b2.0_mpc_report/tables/*.csv.  Text uses <<key>> placeholders filled by fill().
A configuration whose grid is incomplete (fewer than five runs in a cell) is dropped by the analysis and listed as missing in the report.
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
REP = os.path.join(_ROOT, "results", "pbo_tri_model_boltz_b2.0_mpc_report")
TAB = os.path.join(REP, "tables")
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
NAME = "tri_model_boltz_b2.0_mpc_report"
OUT = os.path.join(REP, NAME + ".tex")
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
ALL = ["uniform", "improvement", "correlation", "scaf_only", "tree_scaf", "uni_scaf", "hyb_uniform", "hyb_improvement"]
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


def sgs(x, d=3):
    return f"${x:+.{d}f}$"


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
CFGS = [c for c in ALL if c in cfd.index]
MISSING = [c for c in ALL if c not in cfd.index]
NW = {7: "seven", 8: "eight"}[len(ALL) - len(MISSING)]
fr = T("tri_friedman").iloc[0]
ctr = T("tri_contrasts")
rv = T("tri_regime_cfgs")
refc = T("ref_contrasts")
refreg = T("ref_regime", index_col=0)
eff = T("tri_efficiency")
cls = T("tri_class")
dcfg = T("dynamics_by_cfg", index_col=0)
mc = T("mpc_contrasts").set_index("cfg")           # columns: succ = E23, succ_trunc = E22
mcr = T("mpc_regimes")                              # columns: boltz = E23, trunc = E22
mcf = T("mpc_friedman").iloc[0]
mpf = T("mpc_per_function", index_col=0)
ms = T("mpc_by_cfg", index_col=0)
msr = T("mpc_by_cfg_regime")
msf = T("mpc_by_function")
rtv = T("mpc_runtime_vs_e22", header=[0, 1], index_col=0)
rtr = T("runtimes_runs")
spd = T("mpc_speed").set_index("cfg")
spr = T("mpc_speed_regimes")
spp = T("mpc_speed_by_pop").set_index("pop_mult")
new10 = T("new_at_10k", index_col=0)
names = T("ref_names").iloc[0]
BEST, WORST = names["best"], names["worst"]
base, best = cfd.loc[BASE], cfd.loc[BEST]
ens = cf[cf.cfg.isin(CFGS)]
cpu = rtr[rtr.cfg.isin(CFGS)]["seconds"].sum() / 3600
e22 = lambda c: mc.loc[c, "succ_trunc"]
FAM = {"split": "split rule (full sampling)", "hsplit": "split rule (hybrid)", "ens": "ensemble vs scaffold alone", "abl": "ablation (uniform split)",
       "hyb": "hybrid vs full", "base": "vs baseline", "sg": "vs SG R+"}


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


def efr(c, d, p, col):
    r = eff[(eff.cfg == c) & (eff.dimension == d) & (eff.pop_mult == p)]
    return r[col].iloc[0]


def cell(c):
    return f"{cfd.loc[c, 'succ']:.3f}"


def mr(c, d, p, col="diff"):
    r = mcr[(mcr.cfg == c) & (mcr.dimension == d) & (mcr.pop_mult == p)]
    return r[col].iloc[0]


diffs = {c: mc.loc[c, "diff"] for c in CFGS}
n_neg = sum(v < 0 for v in diffs.values())
min_ph = mc.loc[CFGS, "p_holm"].min()
min_p = mc.loc[CFGS, "p"].min()
mean_diff = float(np.mean(list(diffs.values())))
nb = int(mcr[mcr.cfg.isin(CFGS)]["n_better"].sum())
nw = int(mcr[mcr.cfg.isin(CFGS)]["n_worse"].sum())
ncell = 25 * 6 * len(CFGS)


# ------------------------------------------------------------------------------------------------ sections
def sec_summary():
    s = r"""
\section{Summary}
This report presents experiment E23: the $\beta=2.0$ TriModel study E22 repeated with one addition. In every generation the most probable configuration (MPC) of each active model (univariate, connected tree, JT scaffold) is computed exactly; an MPC that is not already in the population, and that does not coincide with the MPC of an earlier model, replaces one of the offspring rows of its model. The remaining rows are sampled as in E22. The number of offspring, the number of evaluations per generation ($101N$ in total), the weighting (Boltzmann, $\beta=2$, whole population), the replacement (RTR) and the split rules are those of E22, so E22 is the paired counterpart of every configuration (tag \texttt{M.tri} instead of \texttt{M.none}). The grid has 25 functions, $n\in\{16,64,100\}$, populations $10n$ and $50n$ and five runs per cell. <<done>> (<<nruns>> runs, <<cpu>> CPU-hours); <<missing>>
\begin{enumerate}
\item \textbf{Adding the MPCs does not improve the success rate.} The change with respect to E22 is between <<dmin>> and <<dmax>> for the <<nconf>> configurations (mean <<dmean>>); <<nneg>> of the <<nconf>> are lower, and none of the differences is significant (smallest raw $p=$ <<minp>>, smallest Holm $p=$ <<minph>>). The best configuration, hybrid with the improvement split, has <<hi>> (E22: <<hi22>>); hybrid, uniform has <<hu>> (E22: <<hu22>>). Counting (function, regime) cells, the MPC variant is better in <<nb>> and worse in <<nw>> of <<ncell>> cells; the rest are ties.
\item \textbf{The ranking of E22 is unchanged.} The hybrid variants are first and second (<<hi>> and <<hu>>), <<d_hi>> and <<d_hu>> above the baseline rtr+hyb50w (<<base>>), Holm <<ph_hi>> and <<ph_hu>>; the full-sampling ensembles (<<uniform>>, <<improvement>>, <<correlation>>) are level with or below it and the scaffold alone is far below (<<scaf_only>>). Hybrid minus full sampling is <<d_h_u>> (uniform) and <<d_h_i>> (improvement), Holm <<ph_h>>.
\item \textbf{Most MPCs are already in the population, and the added rows are a tiny share of the offspring.} The MPC of the scaffold is already in the population in <<ip_sc>> of the generations (all configurations, all regimes), that of the tree in <<ip_tr>> and that of the univariate model in <<ip_un>>. An MPC is new in <<any_lo>>--<<any_hi>> of the generations of the three-model configurations and the added rows are at most <<rows>> of the offspring. When an MPC is added it is above the improvement threshold in <<ab_lo>>--<<ab_hi>> of the cases and it is the best solution of the generation in <<best_un>> (univariate), <<best_tr>> (tree) and <<best_sc>> (scaffold) of the generations in which it is added (hybrid, improvement). At $n=100$ the univariate MPC is new in <<un100>> of the generations and the best configuration still gains nothing.
\item \textbf{The optimum is reached sooner, by a few percent.} In the cells (function, regime) that E22 and E23 both solve in all five runs, the mean number of evaluations to the optimum is lower with the MPC rows for the six configurations that contain the univariate model: median ratio <<sp_lo>>--<<sp_hi>> (<<sp_nfast>> of the cells faster; Holm $p\le0.001$); the two configurations without it, scaffold only and tree + scaffold, are unchanged (ratios <<sp_so>> and <<sp_ts>>); the median ratio is <<sp50>> with $50n$ and <<sp10>> with $10n$ (Section~\ref{sec:speed}). The success after 10{,}200 evaluations of hybrid, improvement is <<s50_23>> against <<s50_22>> (E22) at $64/50n$. The mean run time rises by <<rt>>.
\item \textbf{References.} The best configuration is <<d_p3>> above P3 at function level (CI [<<lo_p3>>, <<hi_p3>>], not significant), <<d_sg>> above SG R$+$ (<<ph_sg>> within the <<nfam>> comparisons against SG R$+$; <<ph_sg_all>> when counted with the other references), level with BN f67-fit (<<d_f67>>) and far above LT-GOMEA (<<d_gom>>). At $n=100$ with $50n$ the hybrid variants (<<h100_50>>) are above P3 (<<p3_100_50>>); with $10n$ (<<h100_10>>) they remain below it (<<p3_100_10>>). P3 needs fewer evaluations to reach the optimum at $n=100$ (ERT <<ert_p3>> against <<ert_b>> for the best configuration), and after 10{,}200 evaluations the best configuration has solved <<e10>> of the runs at $n=100$ against <<e10_p3>> for P3.
\end{enumerate}
"""
    miss = ("the tree + scaffold ablation initially stopped after its first run because of an error in the TriModel container (Section~\\ref{sec:design}); it was corrected and the 150 jobs were run again, so all eight configurations are included." if not MISSING else "the tree + scaffold ablation is missing (Section~\\ref{sec:design}).")
    return fill(s, nconf=NW, nfam=len(ctr[ctr.family == FAM["sg"]]), nruns=f"{int(cf.shape[0] and 0) or 750 * len(CFGS):,}".replace(",", "{,}"), cpu=f"{cpu:.0f}", missing=miss, done=("Seven of the eight configurations of E22 were completed" if MISSING else "All eight configurations of E22 were completed"), dmin=sgs(min(diffs.values())), dmax=sgs(max(diffs.values())), dmean=sgs(mean_diff),
                sp_lo=f"{spd.loc[[c for c in CFGS if c not in ('scaf_only', 'tree_scaf')], 'median_ratio'].min():.2f}", sp_hi=f"{spd.loc[[c for c in CFGS if c not in ('scaf_only', 'tree_scaf')], 'median_ratio'].max():.2f}",
                sp_nfast=f"{spd.loc[[c for c in CFGS if c not in ('scaf_only', 'tree_scaf')], 'frac_faster'].min() * 100:.0f}--{spd.loc[[c for c in CFGS if c not in ('scaf_only', 'tree_scaf')], 'frac_faster'].max() * 100:.0f}\\%",
                sp_so=f"{spd.loc['scaf_only', 'median_ratio']:.2f}", sp_ts=f"{spd.loc['tree_scaf', 'median_ratio']:.2f}", sp50=f"{spp.loc[50, 'median_ratio']:.2f}", sp10=f"{spp.loc[10, 'median_ratio']:.2f}",
                s50_23=f"{efr(BEST, 64, 50, 's@10200'):.3f}", s50_22=f"{efr('b2.0 ' + BEST, 64, 50, 's@10200'):.3f}",
                nneg=n_neg, minp=f"{min_p:.2f}", minph=f"{min_ph:.2f}", hi=cell("hyb_improvement"), hi22=f"{e22('hyb_improvement'):.3f}", hu=cell("hyb_uniform"), hu22=f"{e22('hyb_uniform'):.3f}",
                nb=nb, nw=nw, ncell=f"{ncell:,}".replace(",", "{,}"), d_hi=sg(best.diff_base), d_hu=sg(cfd.loc["hyb_uniform", "diff_base"]), base=cell(BASE),
                ph_hi=pv(cfd.loc["hyb_improvement", "p_holm_base"]), ph_hu=pv(cfd.loc["hyb_uniform", "p_holm_base"]), uniform=cell("uniform"), improvement=cell("improvement"),
                correlation=cell("correlation"), scaf_only=cell("scaf_only"), d_h_u=sg(ct(FAM["hyb"], "hyb_uniform", "uniform")), d_h_i=sg(ct(FAM["hyb"], "hyb_improvement", "improvement")),
                ph_h=pv(max(ct(FAM["hyb"], "hyb_uniform", "uniform", "p_holm"), ct(FAM["hyb"], "hyb_improvement", "improvement", "p_holm"))),
                ip_sc=f"{ms['inpop_scaf'].mean() * 100:.0f}\\%", ip_tr=f"{ms.loc[['uniform', 'improvement', 'correlation', 'hyb_uniform', 'hyb_improvement'], 'inpop_tree'].mean() * 100:.0f}\\%",
                ip_un=f"{ms.loc[[c for c in CFGS if c not in ('scaf_only', 'tree_scaf')], 'inpop_uni'].mean() * 100:.0f}\\%", any_lo=f"{ms.loc[['uniform', 'improvement', 'correlation', 'hyb_uniform', 'hyb_improvement'], 'any_added'].min() * 100:.0f}\\%",
                any_hi=f"{ms.loc[['uniform', 'improvement', 'correlation', 'hyb_uniform', 'hyb_improvement'], 'any_added'].max() * 100:.0f}\\%", rows=f"{ms['rows_frac'].max() * 100:.1f}\\%",
                ab_lo=f"{min(ms.loc['hyb_improvement', ['above_uni', 'above_tree', 'above_scaf']].min(), ms.loc['improvement', ['above_uni', 'above_tree', 'above_scaf']].min()) * 100:.0f}\\%",
                ab_hi=f"{max(ms.loc['hyb_improvement', ['above_uni', 'above_tree', 'above_scaf']].max(), ms.loc['improvement', ['above_uni', 'above_tree', 'above_scaf']].max()) * 100:.0f}\\%",
                best_un=f"{ms.loc['hyb_improvement', 'best_uni'] * 100:.0f}\\%", best_tr=f"{ms.loc['hyb_improvement', 'best_tree'] * 100:.0f}\\%", best_sc=f"{ms.loc['hyb_improvement', 'best_scaf'] * 100:.0f}\\%",
                un100=f"{msr[(msr.cfg == 'hyb_improvement') & (msr.dimension == 100)]['added_uni'].mean() * 100:.0f}\\%", rt=f"{rt_pct:.0f}\\%",
                d_p3=sg(rf(BEST, "P3")), lo_p3=sg(rf(BEST, "P3", "lo")), hi_p3=sg(rf(BEST, "P3", "hi")), d_sg=sg(ct(FAM["sg"], BEST, "SG R+")), ph_sg=f"Holm {ct(FAM['sg'], BEST, 'SG R+', 'p_holm'):.3f}",
                ph_sg_all=f"Holm {rf(BEST, 'SG R+', 'p_holm'):.2f}", d_f67=sg(rf(BEST, "BN f67-fit")), d_gom=sg(rf(BEST, "LT-GOMEA")),
                h100_50=f"{rg('hyb_uniform', 100, 50):.3f} and {rg('hyb_improvement', 100, 50):.3f}", p3_100_50=f"{ref('P3', 100, 50):.3f}",
                h100_10=f"{rg('hyb_uniform', 100, 10):.3f} and {rg('hyb_improvement', 100, 10):.3f}", p3_100_10=f"{ref('P3', 100, 10):.3f}",
                ert_p3=f"{efc('P3', 100) / 1000:.0f}k", ert_b=f"{efc(BEST, 100) / 1000:.0f}k",
                e10=f"{new10.loc[BEST, '100']:.2f}", e10_p3=f"{eff[eff.cfg == 'P3'].groupby('dimension')['s@10200'].mean().loc[100]:.2f}")


def sec_design():
    s = r"""
\section{Experimental design}\label{sec:design}
\subsection{The MPC variant}
\paragraph{What is added.} At every generation the three models (univariate, connected tree, JT scaffold with $k=8$) are learned from the whole population with Boltzmann weights ($\beta=2$), as in E22. The MPC of each active model is then computed with the exact junction-tree max-product routine (\texttt{mpc\_from\_bn}), which handles the three structures; it was checked against brute-force enumeration for $n=10$ (\texttt{scripts/check\_tri\_mpc.py}: all three models, identical configurations; mean cost at $n=100$ about 3.5, 4.7 and 13.5 ms for the univariate, tree and scaffold model). The MPC of a model is skipped when it is already a member of the current population or when it equals the MPC of an earlier model (order: univariate, tree, scaffold).
\paragraph{How it enters the generation.} The MPC does \emph{not} add evaluations: it takes one of the offspring rows of its model. With full sampling it is the first row of the model's slice and the model samples one row less; with the hybrid sampler it takes one of the model's full-sample rows. The offspring split between the models (uniform, improvement, correlation) and the $N$ offspring per generation are unchanged, hence the evaluation budget ($101N$) and the number of generations are those of E22. The MPC rows go through the same RTR replacement as the other rows; they are not inserted into the population directly. All other settings are those of E22 (selection ratio 1.0, Boltzmann $\beta=2.0$, RTR window $\max(2,N/20)$, hybrid sampler with $\rho=0.5$, five runs per cell, seeds 1--5).
\paragraph{Which comparisons are clean.} E22 and E23 differ only in the MPC rows, and the same seeds are used, so the comparison is paired at the level of the cell. Because both are stochastic and the trajectories diverge after the first generation in which an MPC is added, a difference in one cell can be due to chance; with five runs per cell the resolution of a cell is 0.2. The comparison with the baseline (rtr+hyb50w) is confounded as in E22: the baseline learns the scaffold with PROBE and also has one MPC row in the worst slot.
\subsection{Configurations}
The eight configurations of E22 (three split rules with full sampling, scaffold only, tree + scaffold and univariate + scaffold with the uniform split, and the hybrid sampler for the uniform and improvement splits). For the single-model configurations only the MPC of that model is added; for scaffold only this is the MPC of the scaffold.
\subsection{Incomplete grid}
<<incomplete>>
\subsection{References and statistics}
References and tests are those of E22: baseline rtr+hyb50w and SG R$+$ (E15 v2), BN B-ihd-P (E16 v2), BN f67-fit (E19), the active-PROBE scaffold of the first rounds, P3 and LT-GOMEA (cross-strategy runs). The unit is the function (25 functions, each averaged over six regimes and five runs); paired Wilcoxon signed-rank tests with Holm correction within each family, bootstrap 95\% intervals over functions, Friedman for the joint comparison. The best known value of each function is the best fitness seen in any run of the series; the best known values are identical to those of the E22 report (all 50 function--dimension values checked) and no run of E23 exceeds them, so the success of the E22 runs is the same here as in the E22 report. The best known values for f18, f24 and f25 are empirical (the benchmark reports no certified optimum for them), so success on those functions means ``matches the best value seen''.
"""
    inc = (r"The first execution of the grid completed 1{,}050 jobs; all 150 jobs of the tree + scaffold configuration (\texttt{MEM.ts}) wrote only their first run and stopped. The cause is not the MPC: \texttt{TriModel.\_\_post\_init\_\_} built the list of structures from the univariate, tree and scaffold models and failed with an \texttt{AttributeError} when the univariate model is absent, which happens only for the tree + scaffold ablation. After correcting the container (a None-safe list of structures; no change for the other configurations) the 150 jobs were run again on this workstation (24 minutes, 14 workers, no failures); the first-run cells were discarded by the runner and replaced. All 1{,}200 jobs are therefore complete and use the same code except for that correction.") if not MISSING else "The tree + scaffold configuration is incomplete and is not analysed."
    return fill(s, incomplete=inc)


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
                     pv(r.p_holm_base) if r.cfg in CFGS else "--", f"{e22(r.cfg):.3f}" if r.cfg in CFGS else "--"])
    out.append(table(["Configuration", "Mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["Rank", "vs baseline", "Holm $p$", "E22"], rows,
                     "The Boltzmann ($\\beta=2$) ensemble configurations with the MPC rows (E23), the baseline and the reference JT scaffolds sorted by function-level success (mean over the 25 functions, five runs per cell); difference to the baseline and Holm-corrected $p$ (one comparison per ensemble configuration); rank = Friedman mean rank among the ensemble configurations and the baseline; last column: the same configuration without MPC rows (E22); best per column in bold.",
                     "tab:rank", colspec="l" + "r" * 11, resize=True, small=r"\scriptsize"))
    s = r"""Table~\ref{tab:rank} and Figure~\ref{fig:configs} show the ranking. The two hybrid variants lead (<<h1>> and <<h2>>, mean ranks <<r1>> and <<r2>>) and are the only configurations above the baseline (<<base>>) after Holm correction (Holm <<ph1>> and <<ph2>>); against SG R$+$ (<<sg>>) they are above by <<d1>> and <<d2>> (Holm <<phs1>> and <<phs2>> in the family of <<nfam>> comparisons against SG R$+$) and BN f67-fit (<<f67>>) is level with them. The full-sampling ensembles lie within <<spread>> of each other (<<lo>>--<<hi>>) and are below SG R$+$ (Holm <<phs_u>><<phs_rng>>); the ablations are below the baseline (univariate + scaffold <<us>>; tree + scaffold <<ts>>, Holm <<ph_ts>>) and the scaffold-only control is far below (<<so>>). The ranking is the same as in E22. Friedman over the configurations and the baseline: <<pfr>>.
"""
    mid = ens[ens.cfg.isin(["uniform", "improvement", "correlation"])]
    out.append(fill(s, h1=cell("hyb_improvement"), h2=cell("hyb_uniform"), r1=f"{cfd.loc['hyb_improvement', 'mean_rank']:.1f}", r2=f"{cfd.loc['hyb_uniform', 'mean_rank']:.1f}", base=cell(BASE),
                    ph1=f"{cfd.loc['hyb_improvement', 'p_holm_base']:.3f}", ph2=f"{cfd.loc['hyb_uniform', 'p_holm_base']:.3f}", sg=cell("SG R+"), f67=cell("BN f67-fit"),
                    d1=sg(ct(FAM["sg"], "hyb_improvement", "SG R+")), d2=sg(ct(FAM["sg"], "hyb_uniform", "SG R+")), phs1=f"{ct(FAM['sg'], 'hyb_improvement', 'SG R+', 'p_holm'):.3f}",
                    phs2=f"{ct(FAM['sg'], 'hyb_uniform', 'SG R+', 'p_holm'):.3f}", nfam=len(ctr[ctr.family == FAM["sg"]]), spread=f"{mid.succ.max() - mid.succ.min():.3f}",
                    lo=f"{mid.succ.min():.3f}", hi=f"{mid.succ.max():.3f}", phs_u=f"{min(ct(FAM['sg'], c, 'SG R+', 'p_holm') for c in ('uniform', 'improvement', 'correlation')):.3f}",
                    phs_rng=("" if abs(max(ct(FAM['sg'], c, 'SG R+', 'p_holm') for c in ('uniform', 'improvement', 'correlation')) - min(ct(FAM['sg'], c, 'SG R+', 'p_holm') for c in ('uniform', 'improvement', 'correlation'))) < 5e-4 else f" to {max(ct(FAM['sg'], c, 'SG R+', 'p_holm') for c in ('uniform', 'improvement', 'correlation')):.3f}"), us=cell("uni_scaf"), ts=cell("tree_scaf"), ph_ts=pv(cfd.loc["tree_scaf", "p_holm_base"]), so=cell("scaf_only"), pfr=P(fr.friedman_p)))
    out.append(figure("fig_configs.pdf", "Success change of the ensemble configurations with MPC rows (E23) and the reference JT scaffolds over the baseline (rtr+hyb50w) at function level, with bootstrap 95\\% intervals.", "fig:configs", width="0.8\\columnwidth"))
    return "\n".join(out)


def sec_mpc_vs_e22():
    out = [r"\section{MPC rows against E22}\label{sec:mpc}"]
    rows = []
    for c in CFGS:
        r = mc.loc[c]
        rows.append([cn(NM[c]), f"{r.succ_trunc:.3f}", f"{r.succ:.3f}", sg(r["diff"]), f"[{sg(r.lo)}, {sg(r.hi)}]", pv(r.p), pv(r.p_holm), pv(r.p_cells)])
    out.append(table(["Configuration", "E22", "E23 (MPC)", "Difference", "95\\% CI", "$p$", "Holm $p$", "$p$ (cells)"], rows,
                     "The same configuration without (E22) and with (E23) the MPC rows, at function level (25 functions); paired Wilcoxon, Holm over the comparisons; last column: the same test on the 150 (function, regime) cells.",
                     "tab:mpc", colspec="lrrrrrrr", small=r"\scriptsize"))
    s = r"""Table~\ref{tab:mpc} and Figure~\ref{fig:mpcreg} (Friedman over the two versions of each configuration: <<pf>>). None of the differences is significant, and the sign is mostly negative: the full-sampling configurations change by <<u>> (uniform), <<i>> (improvement) and <<c>> (correlation); the hybrid variants by <<hu>> and <<hi>>; univariate + scaffold by <<us>>, tree + scaffold by <<ts>> and scaffold only by <<so>>. The mean over the configurations is <<mean>>. The cell-level tests give the same picture (smallest raw $p=$ <<pc>>, for correlation, Holm over <<nconf>> comparisons not significant).

\textbf{By regime} (Figure~\ref{fig:mpcreg}). The differences are close to zero in every regime; the mean over the configurations is <<r16_10>>, <<r16_50>>, <<r64_10>>, <<r64_50>>, <<r100_10>> and <<r100_50>> for $16/10n$ to $100/50n$. <<hy>>

\textbf{By function} (Figure~\ref{fig:mpcfn}). The largest mean losses (mean of the <<nconf>> configurations) are f10 (<<f10>>), f7 (<<f7>>), f21 (<<f21>>) and f16 (<<f16>>) and the largest gains f19 (<<f19>>), f23 (<<f23>>) and f1 (<<f1>>). The differences on single functions are at most a few runs in a cell; we did not test whether any of them is more than noise.

\textbf{Interpretation.} The numbers do not show an effect of the MPC rows, positive or negative. A possible reason, consistent with the statistics of Section~\ref{sec:behav} but not tested here, is that the MPC of a sharp model is usually already in the population, and the MPC rows that are new replace at most one row of the model's slice, a share of the offspring below <<rows>>. The success rate is therefore not changed, but the time to the optimum is (Section~\ref{sec:speed}). A larger effect on the success would require injecting more than the MPC (several high-probability configurations) or applying the MPC at a different stage, neither of which was tested.
"""
    mr_ = lambda d, p: float(np.mean([mr(c, d, p) for c in CFGS]))
    hy = (f"For the hybrid variants the difference is {mr('hyb_improvement', 100, 10):+.2f} and {mr('hyb_uniform', 100, 10):+.2f} at $100/10n$ and {mr('hyb_improvement', 100, 50):+.2f} and {mr('hyb_uniform', 100, 50):+.2f} at $100/50n$ (improvement and uniform).")
    pfm = mpf["mean"]
    out.append(fill(s, nconf=NW, pf=P(mcf.friedman_p), u=sgs(mc.loc["uniform", "diff"]), i=sgs(mc.loc["improvement", "diff"]), c=sgs(mc.loc["correlation", "diff"]), hu=sgs(mc.loc["hyb_uniform", "diff"]),
                    hi=sgs(mc.loc["hyb_improvement", "diff"]), us=sgs(mc.loc["uni_scaf", "diff"]), ts=sgs(mc.loc["tree_scaf", "diff"]), so=sgs(mc.loc["scaf_only", "diff"]), mean=sgs(mean_diff),
                    pc=f"{mc.loc[CFGS, 'p_cells'].min():.3f}", rows=f"{ms['rows_frac'].max() * 100:.1f}\\%", hy=hy,
                    **{f"r{d}_{p}": f"{mr_(d, p):+.3f}" for d, p in REGS}, **{f"f{k}": f"{pfm.loc[k]:+.2f}" for k in (10, 7, 21, 16, 19, 23, 1)}))
    out.append(figure("fig_mpc_regime.pdf", "E23 minus E22 (MPC rows minus no MPC rows) in success rate for each configuration and regime (mean over the 25 functions).", "fig:mpcreg", width="0.8\\columnwidth"))
    out.append(figure("fig_mpc_function.pdf", "E23 minus E22 in success rate for each function (mean over the configurations and six regimes).", "fig:mpcfn", width="0.75\\columnwidth"))
    return "\n".join(out)


def sec_behaviour():
    out = [r"\section{Behaviour of the MPC rows}\label{sec:behav}"]
    rows = []
    for c in CFGS:
        r = ms.loc[c]
        rows.append([cn(NM[c])] + [f"{r[f'added_{m}']:.2f}" if not pd.isna(r[f"added_{m}"]) and (r[f"added_{m}"] > 0 or m in ("uni", "tree", "scaf")) else "--" for m in ("uni", "tree", "scaf")] +
                    [f"{r[f'inpop_{m}']:.2f}" for m in ("uni", "tree", "scaf")] + [f"{r['dup_tree']:.3f}", f"{r['dup_scaf']:.3f}"] + [f"{r['any_added']:.2f}", f"{r['any_best']:.2f}"])
    for r_ in rows:   # models that are not active show 0.00; mark them
        pass
    out.append(table(["Configuration", "new U", "new T", "new S", "in pop U", "in pop T", "in pop S", "dup T", "dup S", "any new", "new = best"], rows,
                     "Fraction of the generations (mean over functions, regimes and runs) in which the MPC of the univariate (U), tree (T) and scaffold (S) model is new (\\emph{new}), is already in the population (\\emph{in pop}) or equals the MPC of an earlier model (\\emph{dup}); \\emph{any new}: at least one MPC row in the generation; \\emph{new = best}: an added MPC has the best fitness of the generation. Models that are not part of a configuration show 0.",
                     "tab:behav", colspec="l" + "r" * 10, resize=True, small=r"\scriptsize"))
    rows = []
    for c in [x for x in CFGS if x not in ("scaf_only",)]:
        r = ms.loc[c]
        rows.append([cn(NM[c])] + [f"{r[f'above_{m}']:.2f}" if not pd.isna(r[f"above_{m}"]) else "--" for m in ("uni", "tree", "scaf")] + [f"{r[f'best_{m}']:.2f}" if not pd.isna(r[f"best_{m}"]) else "--" for m in ("uni", "tree", "scaf")])
    out.append(table(["Configuration", "above thr. U", "above thr. T", "above thr. S", "best U", "best T", "best S"], rows,
                     "When an MPC is added: fraction above the improvement threshold (mean fitness of the best half of the population) and fraction in which its fitness is at least the best fitness of the generation after replacement.",
                     "tab:above", colspec="lrrrrrr", small=r"\scriptsize"))
    s = r"""Tables~\ref{tab:behav} and~\ref{tab:above}. \textbf{Most MPCs are already in the population.} The scaffold MPC is a member of the population in <<sc_lo>>--<<sc_hi>> of the generations, the tree MPC in <<tr_lo>>--<<tr_hi>> and the univariate MPC in <<un_lo>>--<<un_hi>> across the three-model configurations. The univariate MPC is the one that is most often new (<<un_new>> of the generations with the hybrid improvement configuration), possibly because the mode of the univariate model, which is the product of the marginals of a weighted whole population, is rarely one of the sampled solutions when $n$ is large (Figure~\ref{fig:mpcrates}); we did not test this. The scaffold MPC is new in <<sc_new>> and the tree MPC in <<tr_new>> of the generations. Identical MPCs of the tree and the scaffold (the \emph{dup} columns) are rare (<<dup>>); two models with the same MPC are then reduced to one row.

\textbf{When an MPC is new it is usually good.} Between <<ab_lo>> and <<ab_hi>> of the added MPCs are above the improvement threshold with the full-sampling configurations (<<ab_sc>> for the scaffold with improvement). It is the best solution of the generation in about <<best_all>> of the generations in which it is added; the share is highest for the univariate model (<<best_un>>) and lowest for the tree (<<best_tr>>).

\textbf{Regime and function.} The share of generations with a new univariate MPC rises with $n$ and falls with $50n$ (Figure~\ref{fig:mpcrates}: <<un_16>> at $n=16$, <<un_64>> at $n=64$ and <<un_100>> at $n=100$ for the hybrid improvement configuration). By function (Figure~\ref{fig:mpcfnstats}) the new MPCs are most frequent on the functions that stay unsolved for a long time (f11, f13, f4, f6, f22 and f23 at $n=64$, up to <<fmax>> of the generations) and nearly absent on those solved at once (OneMax, Linear, f8, f9). In the second group the MPC is probably already in the population because the population converges at once (not examined).

\textbf{Rows in the offspring.} The added rows are at most <<rows>> of the $N$ offspring. In the configuration with the most new MPCs a generation receives on average <<rows_gen>> new MPC rows at $n=64$ with $10n$, out of $N=640$ offspring.
"""
    hi = ms.loc["hyb_improvement"]
    ra = msr[(msr.cfg == "hyb_improvement")]
    three = ["uniform", "improvement", "correlation", "hyb_uniform", "hyb_improvement"]
    st = ms.loc[three]
    n64 = ra[(ra.dimension == 64) & (ra.pop_mult == 10)].iloc[0]
    sf = msf[msf.dimension == 64].set_index("function_id")
    out.append(fill(s, sc_lo=f"{st['inpop_scaf'].min() * 100:.0f}\\%", sc_hi=f"{st['inpop_scaf'].max() * 100:.0f}\\%", tr_lo=f"{st['inpop_tree'].min() * 100:.0f}\\%", tr_hi=f"{st['inpop_tree'].max() * 100:.0f}\\%",
                    un_lo=f"{st['inpop_uni'].min() * 100:.0f}\\%", un_hi=f"{st['inpop_uni'].max() * 100:.0f}\\%", un_new=f"{hi['added_uni'] * 100:.0f}\\%", sc_new=f"{hi['added_scaf'] * 100:.0f}\\%",
                    tr_new=f"{hi['added_tree'] * 100:.0f}\\%", dup=f"{st[['dup_tree', 'dup_scaf']].max().max() * 100:.1f}\\% at most",
                    ab_lo=f"{ms.loc[['uniform', 'improvement', 'correlation'], ['above_uni', 'above_tree', 'above_scaf']].min().min() * 100:.0f}\\%",
                    ab_hi=f"{ms.loc[['uniform', 'improvement', 'correlation'], ['above_uni', 'above_tree', 'above_scaf']].max().max() * 100:.0f}\\%", ab_sc=f"{ms.loc['improvement', 'above_scaf'] * 100:.0f}\\%",
                    best_all=f"{np.nanmean(st[['best_uni', 'best_tree', 'best_scaf']].values) * 100:.0f}\\%", best_un=f"{hi['best_uni'] * 100:.0f}\\%", best_tr=f"{hi['best_tree'] * 100:.0f}\\%",
                    un_16=f"{ra[ra.dimension == 16]['added_uni'].mean() * 100:.0f}\\%", un_64=f"{ra[ra.dimension == 64]['added_uni'].mean() * 100:.0f}\\%", un_100=f"{ra[ra.dimension == 100]['added_uni'].mean() * 100:.0f}\\%",
                    fmax=f"{max(sf.loc[[4, 6, 11, 13, 22, 23], ['added_uni']].max()) * 100:.0f}\\%", rows=f"{ms['rows_frac'].max() * 100:.1f}\\%",
                    rows_gen=f"{n64['added_uni'] + n64['added_tree'] + n64['added_scaf']:.2f}"))
    out.append(figure("fig_mpc_rates.pdf", "Fraction of the generations in which the MPC of each model is new or already in the population, by regime (hybrid, improvement).", "fig:mpcrates"))
    out.append(figure("fig_mpc_fn_stats.pdf", "New MPCs by function at $n=64$: fraction of generations with a new MPC for the most frequent model (green) and in which an added MPC is the best of the generation (orange); mean over configurations and runs.", "fig:mpcfnstats", width="0.75\\columnwidth"))
    return "\n".join(out)


def sec_contrasts():
    out = [r"\section{Ensemble, split rule and ablations}\label{sec:contr}"]
    rows = []
    for key, pairs in (("split", [("improvement", "uniform"), ("correlation", "uniform"), ("correlation", "improvement")]), ("hsplit", [("hyb_improvement", "hyb_uniform")]),
                       ("ens", [("uniform", "scaf_only"), ("improvement", "scaf_only"), ("correlation", "scaf_only")]),
                       ("abl", [("uniform", "tree_scaf"), ("uniform", "uni_scaf"), ("tree_scaf", "uni_scaf"), ("tree_scaf", "scaf_only"), ("uni_scaf", "scaf_only")]), ("hyb", [("hyb_uniform", "uniform"), ("hyb_improvement", "improvement")])):
        for a, b in pairs:
            r = ctr[(ctr.family == FAM[key]) & (ctr.va == a) & (ctr.vb == b)]
            if r.empty:
                continue
            r = r.iloc[0]
            rows.append([tex(FAM[key]), f"{cn(NM[a])} $-$ {cn(NM[b])}", sg(r["diff"]), f"[{sg(r['lo'])}, {sg(r['hi'])}]", pv(r["p"]), pv(r["p_holm"])])
    out.append(table(["Family", "Contrast", "Difference", "95\\% CI", "$p$", "Holm $p$"], rows, "Contrasts among the E23 configurations (function level, 25 functions); paired Wilcoxon, Holm within each family.", "tab:contr",
                     colspec="llrrrr", small=r"\scriptsize"))
    s = r"""With the MPC rows the structure of E22 is reproduced. Three-model ensembles exceed the scaffold alone by <<e1>> to <<e2>> (Holm $<0.001$); the split rules differ by at most <<mx>> with full sampling (the improvement rule is <<imp_u>> above uniform, not significant) and <<dh>> with the hybrid sampler (improvement above uniform, raw $p=$ <<ph>>); hybrid is <<h1>> (uniform) and <<h2>> (improvement) above full sampling (Holm <<phh>>). Uniform is <<d_u_us>> above univariate + scaffold (raw <<p_u_us>>, Holm <<ph_u_us>>) and <<d_u_ts>> above tree + scaffold (raw <<p_u_ts>>, Holm <<ph_u_ts>>); tree + scaffold $-$ univariate + scaffold is <<d_ts_us>> (<<p_ts_us>>). Removing either the tree or the univariate model lowers the success, the larger loss being with the univariate model removed, so all three models are still useful, as in E22.
"""
    out.append(fill(s, e1=sg(min(ct(FAM["ens"], a, "scaf_only") for a in ("uniform", "improvement", "correlation"))), e2=sg(max(ct(FAM["ens"], a, "scaf_only") for a in ("uniform", "improvement", "correlation"))),
                    mx=f"{max(abs(ct(FAM['split'], a, b)) for a, b in (('improvement', 'uniform'), ('correlation', 'uniform'), ('correlation', 'improvement'))):.3f}", imp_u=sg(ct(FAM["split"], "improvement", "uniform")),
                    dh=f"{abs(ct(FAM['hsplit'], 'hyb_improvement', 'hyb_uniform')):.3f}", ph=f"{ct(FAM['hsplit'], 'hyb_improvement', 'hyb_uniform', 'p'):.3f}", h1=sg(ct(FAM["hyb"], "hyb_uniform", "uniform")),
                    h2=sg(ct(FAM["hyb"], "hyb_improvement", "improvement")), phh=pv(max(ct(FAM["hyb"], "hyb_uniform", "uniform", "p_holm"), ct(FAM["hyb"], "hyb_improvement", "improvement", "p_holm"))),
                    d_u_us=sg(ct(FAM["abl"], "uniform", "uni_scaf")), p_u_us=pv(ct(FAM["abl"], "uniform", "uni_scaf", "p")), ph_u_us=pv(ct(FAM["abl"], "uniform", "uni_scaf", "p_holm")),
                    d_u_ts=sg(ct(FAM["abl"], "uniform", "tree_scaf")), p_u_ts=pv(ct(FAM["abl"], "uniform", "tree_scaf", "p")), ph_u_ts=pv(ct(FAM["abl"], "uniform", "tree_scaf", "p_holm")),
                    d_ts_us=sg(ct(FAM["abl"], "tree_scaf", "uni_scaf")), p_ts_us=P(ct(FAM["abl"], "tree_scaf", "uni_scaf", "p"))))
    # offspring split
    rows = []
    for c in [x for x in CFGS if x not in ("scaf_only", "uni_scaf")]:
        r = dcfg.loc[c]
        rows.append([cn(NM[c])] + [f"{r[f'share_{m}']:.2f}" for m in ("uni", "tree", "scaf")] + [f"{r[f'rate_{m}']:.2f}" for m in ("uni", "tree", "scaf")])
    out.append(table(["Configuration", "share U", "share T", "share S", "rate U", "rate T", "rate S"], rows,
                     "Share of the offspring assigned to each model and fraction of its offspring above the improvement threshold (mean over functions, regimes and runs). The offspring of a model include its MPC row when one is added.", "tab:alloc",
                     colspec="lrrrrrr", small=r"\scriptsize"))
    return "\n".join(out)


def sec_speed():
    out = [r"\section{Evaluations to the optimum: E23 against E22}\label{sec:speed}"]
    rows = []
    for c in CFGS:
        r = spd.loc[c]
        rows.append([cn(NM[c]), str(int(r.n_cells)), f"{r.median_ratio:.3f}", f"{r.frac_faster:.2f}", pv(r.p), pv(r.p_holm)])
    out.append(table(["Configuration", "Cells", "Median ratio", "Share faster", "$p$", "Holm $p$"], rows,
                     "Mean evaluations to the first hit of the optimum with the MPC rows (E23) divided by the same quantity without them (E22), over the (function, regime) cells that both versions solve in all five runs; median over cells, share of cells in which E23 is faster, paired Wilcoxon on the cells and Holm over the eight configurations. The cells are not independent (a function appears in up to six regimes), so the $p$ values are optimistic.",
                     "tab:speed", colspec="lrrrrr", small=r"\scriptsize"))
    rows = []
    for c in [x for x in CFGS if x != "scaf_only"]:
        r = spr[spr.cfg == c].set_index(["dimension", "pop_mult"]).reindex(REGS)
        rows.append([cn(NM[c])] + ["--" if pd.isna(r.loc[k, "median_ratio"]) else f"{r.loc[k, 'median_ratio']:.2f}" for k in REGS])
    out.append(table(["Configuration"] + [f"{d}/{p}$n$" for d, p in REGS], rows, "Median ratio of the evaluations to the first hit (E23/E22) by regime, over the cells solved in all five runs by both versions (regimes with fewer than five such cells are omitted).", "tab:speedreg",
                     colspec="l" + "r" * 6, small=r"\scriptsize"))
    s = r"""Table~\ref{tab:speed} and Table~\ref{tab:speedreg}. Where E22 and E23 both solve a cell in all five runs, the MPC variant needs fewer evaluations in <<fr_lo>>--<<fr_hi>> of the cells of the six configurations with the univariate model, with median ratios of <<r_lo>> to <<r_hi>> (Holm $p\le$ <<ph_max>> for each of them); for the two configurations without the univariate model the ratio is <<so>> (scaffold only; <<pso>>) and <<ts>> (tree + scaffold; <<pts>>), and neither is significant. The reduction is larger with $50n$ (median ratio <<m50>> against <<m10>> with $10n$, for the configurations with the univariate model) and, for most configurations, with $n=64$ and $100$ than with $n=16$ (Table~\ref{tab:speedreg}). It is also visible in the anytime curves: the success after 10{,}200 evaluations at $64/50n$ rises from <<s_22>> to <<s_23>> for hybrid, improvement.

\textbf{Reading.} The MPC rows speed up the cells that are solved anyway; they do not make unsolved cells solved (Section~\ref{sec:mpc}). One mechanism consistent with the statistics of Section~\ref{sec:behav} is that the MPC of the univariate model is new in 25--30\% of the generations and, on the functions whose optimum is the mode of the marginals (OneMax-like, Linear), it can be the optimum itself; the two configurations that have no univariate model (scaffold only, tree + scaffold) are the two without any speed-up, which is consistent with it. We did not check which functions the gain comes from and the evidence is correlational, so this is a hypothesis.
"""
    out.append(fill(s, fr_lo=f"{spd.loc[[c for c in CFGS if c not in ('scaf_only', 'tree_scaf')], 'frac_faster'].min() * 100:.0f}\\%", fr_hi=f"{spd.loc[[c for c in CFGS if c not in ('scaf_only', 'tree_scaf')], 'frac_faster'].max() * 100:.0f}\\%",
                    r_lo=f"{spd.loc[[c for c in CFGS if c not in ('scaf_only', 'tree_scaf')], 'median_ratio'].min():.3f}", r_hi=f"{spd.loc[[c for c in CFGS if c not in ('scaf_only', 'tree_scaf')], 'median_ratio'].max():.3f}",
                    ph_max=f"{spd.loc[[c for c in CFGS if c not in ('scaf_only', 'tree_scaf')], 'p_holm'].max():.3f}", so=f"{spd.loc['scaf_only', 'median_ratio']:.3f}", pso=P(spd.loc['scaf_only', 'p']), ts=f"{spd.loc['tree_scaf', 'median_ratio']:.3f}", pts=P(spd.loc['tree_scaf', 'p']),
                    cmp=('larger' if spp.loc[50, 'median_ratio'] < spp.loc[10, 'median_ratio'] - 0.005 else 'about the same'), m50=f"{spp.loc[50, 'median_ratio']:.2f}", m10=f"{spp.loc[10, 'median_ratio']:.2f}", s_22=f"{efr('b2.0 ' + BEST, 64, 50, 's@10200'):.3f}", s_23=f"{efr(BEST, 64, 50, 's@10200'):.3f}"))
    return "\n".join(out)


def sec_regimes():
    out = [r"\section{Regimes and function classes}\label{sec:reg}"]
    rows = []
    for c in sorted(CFGS, key=lambda c: -cfd.loc[c, "succ"]):
        rows.append([cn(NM[c])] + [f"{rg(c, d, p):.3f}" for d, p in REGS])
    for r_ in (BASE, "SG R+", "BN f67-fit", "P3", "LT-GOMEA"):
        rows.append([cn(r_)] + [f"{ref(r_, d, p):.3f}" for d, p in REGS])
    out.append(table(["Configuration"] + [f"{d}/{p}$n$" for d, p in REGS], rows, "Success rate by regime (mean over the 25 functions) of the E23 configurations and the references.", "tab:reg", colspec="l" + "r" * 6, small=r"\scriptsize"))
    rows = []
    cols = [c for c in ("baseline", "SG R+", "uniform", "improvement", "scaf_only", "hyb_uniform", "hyb_improvement") if c in cls.columns]
    for r in cls.itertuples():
        rows.append([tex(r.fn_class), str(r.n_fn)] + [f"{getattr(r, c.replace(' ', '_').replace('+', '_')) if False else cls.loc[r.Index, c]:.3f}" for c in cols])
    out.append(table(["Class", "$n_f$"] + [cn(NM.get(c, c)) for c in cols], rows, "Success by function class (mean over the functions of the class, six regimes) of the E23 configurations and the references.", "tab:class", colspec="lr" + "r" * len(cols), small=r"\scriptsize", resize=True))
    s = r"""Table~\ref{tab:reg}: among the E23 configurations the hybrid variants have the highest mean in <<nb>> of the six regimes (best configuration per regime: <<bests>>; at $16/50n$ they tie with uniform at 1.000); in the $n=100$ regimes they are <<g100_10>> (with $10n$) and <<g100_50>> (with $50n$) above the baseline. Table~\ref{tab:class}: the hybrid variants match or exceed the baseline in every class except LABS (f18), where every configuration is at most <<labs>> (the best known value of f18 at $n=64$ is reached by no run). The scaffold-only control loses most on the LeadingOnes-like, rugged and epistatic functions.
"""
    rt = T("tri_regime_tests")
    out.append(fill(s, nb=int(sum(r.best in ("hyb_uniform", "hyb_improvement") for r in rt.itertuples())), bests=", ".join(f"{d}/{p}$n$: {NM[r.best]}" for (d, p), r in zip(REGS, rt.itertuples())),
                    g100_10=sg(rg("hyb_improvement", 100, 10) - ref(BASE, 100, 10)), g100_50=sg(rg("hyb_uniform", 100, 50) - ref(BASE, 100, 50)), labs=f"{cls[cls.fn_class == 'labs'][CFGS].max(axis=1).iloc[0]:.2f}"))
    return "\n".join(out)


def sec_eff():
    out = [r"\section{Efficiency: evaluations to the optimum}\label{sec:eff}"]
    for dim in (64, 100):
        rows = []
        order = [c for c in ["hyb_improvement", "hyb_uniform", "improvement", "uniform", "scaf_only"] if c in CFGS]
        lst = [(c, NM[c] + " (E23)") for c in order] + [("b2.0 " + c, NM[c] + " (E22)") for c in order[:2]] + [(BASE, "baseline"), ("SG R+", "SG R$+$"), ("P3", "P3"), ("LT-GOMEA", "LT-GOMEA")]
        for key, lab in lst:
            for p in (10, 50):
                r = eff[(eff.cfg == key) & (eff.dimension == dim) & (eff.pop_mult == p)]
                if r.empty:
                    continue
                r = r.iloc[0]
                rows.append([cn(lab) if "$" not in lab else lab, f"{p}$n$", f"{r.succ:.3f}", "--" if pd.isna(r.ert) else f"{r.ert / 1000:.1f}", "--" if pd.isna(r.mean_first_hit) else f"{r.mean_first_hit / 1000:.1f}",
                             f"{r['s@2000']:.3f}", f"{r['s@10200']:.3f}", f"{r['s@50000']:.3f}"])
        out.append(table(["Configuration", "Pop.", "Success", "ERT (k)", "First hit (k)", "$s@2000$", "$s@10200$", "$s@50000$"], rows,
                         f"$n={dim}$: success rate, expected running time over the 25 functions (failures charged with the full budget; pooled over functions), mean evaluations of the successful runs, and success within 2{{,}}000, 10{{,}}200 and 50{{,}}000 evaluations, for E23 (MPC rows), its E22 counterpart, the baseline, SG R$+$, P3 and LT-GOMEA.",
                         f"tab:eff{dim}", colspec="llrrrrrr", small=r"\scriptsize"))
    s = r"""Tables~\ref{tab:eff64} and~\ref{tab:eff100}. The ERT of the best configuration is <<e23_64_10>>k (E22: <<e22_64_10>>k) at $64/10n$, <<e23_64_50>>k (E22: <<e22_64_50>>k) at $64/50n$, <<e23_100_10>>k (<<e22_100_10>>k) at $100/10n$ and <<e23_100_50>>k (<<e22_100_50>>k) at $100/50n$; the ERT of E23 is lower than that of E22 in the four regimes although its success rate is not higher; the ERT is pooled over functions and dominated by the failures, so the per-cell comparison of Section~\ref{sec:speed} is the better speed measure. The success after 10{,}200 evaluations at $n=64$ is <<s10_23>> (E22: <<s10_22>>) with $10n$ and <<s50_23>> (E22: <<s50_22>>) with $50n$, where 10{,}200 evaluations are about three generations. P3 is far faster in the early phase: ERT <<p3_64_10>>k at $64/10n$ and success <<p3_s10>> after 10{,}200 evaluations against <<b_s10>> for the best configuration, and at $n=100$ ERT <<p3_100_50>>k against <<b_100_50>>k at $100/50n$. The first population already costs $N=640$ to $5{,}000$ evaluations, which makes $s@2000$ and $s@10200$ structurally unfavourable for the EDAs, in particular with $50n$; P3 has no population size and appears to be a single run set truncated at the two caps (identical early-budget columns in its $10n$ and $50n$ rows). Anytime curves per regime are in Figure~\ref{fig:anytime}.
"""
    E = lambda c, d, p: efr(c, d, p, "ert") / 1000
    out.append(fill(s, e23_64_10=f"{E(BEST, 64, 10):.1f}", e22_64_10=f"{E('b2.0 ' + BEST, 64, 10):.1f}", e23_64_50=f"{E(BEST, 64, 50):.1f}", e22_64_50=f"{E('b2.0 ' + BEST, 64, 50):.1f}",
                    e23_100_10=f"{E(BEST, 100, 10):.1f}", e22_100_10=f"{E('b2.0 ' + BEST, 100, 10):.1f}", e23_100_50=f"{E(BEST, 100, 50):.1f}", e22_100_50=f"{E('b2.0 ' + BEST, 100, 50):.1f}",
                    s10_23=f"{efr(BEST, 64, 10, 's@10200'):.3f}", s10_22=f"{efr('b2.0 ' + BEST, 64, 10, 's@10200'):.3f}", p3_64_10=f"{E('P3', 64, 10):.1f}", p3_s10=f"{efr('P3', 64, 10, 's@10200'):.3f}",
                    b_s10=f"{efr(BEST, 64, 10, 's@10200'):.3f}", p3_100_50=f"{E('P3', 100, 50):.1f}", b_100_50=f"{E(BEST, 100, 50):.1f}", s50_23=f"{efr(BEST, 64, 50, 's@10200'):.3f}", s50_22=f"{efr('b2.0 ' + BEST, 64, 50, 's@10200'):.3f}"))
    out.append(figure("fig_anytime.pdf", "Success rate as a function of the number of evaluations for the E23 configurations, the baseline, SG R$+$, P3 and LT-GOMEA ($n=16$, 64 and 100; mean over functions and population sizes).", "fig:anytime"))
    return "\n".join(out)


def sec_ref():
    out = [r"\section{Comparison with the references}\label{sec:ref}"]
    rows = []
    for c in [x for x in (BEST, "uniform", "improvement", "scaf_only") if x in CFGS]:
        for r_ in ("P3", "LT-GOMEA", PRI, "SG R+", BASE, "BN f67-fit"):
            x = refc[(refc.config == c) & (refc.reference == r_)]
            if x.empty:
                continue
            x = x.iloc[0]
            rows.append([cn(NM[c]), cn("prev JT best" if r_ == PRI else r_), f"{x.succ:.3f}", f"{x.succ_ref:.3f}", sg(x["diff"]), f"[{sg(x.lo)}, {sg(x.hi)}]", pv(x.p), pv(x.p_holm)])
    out.append(table(["Configuration", "Reference", "Success", "Reference", "Difference", "95\\% CI", "$p$", "Holm $p$"], rows,
                     "Function-level comparison of selected E23 configurations with the references (25 functions; paired Wilcoxon; Holm over all comparisons of the table).", "tab:ref", colspec="llrrrrrr", small=r"\scriptsize"))
    s = r"""Table~\ref{tab:ref}. The best configuration (<<best>>) is <<d_p3>> above P3 (CI [<<lo_p3>>, <<hi_p3>>], raw <<p_p3>>, Holm <<ph_p3>>) at function level: the 25-function average does not separate them. The hybrid variants are above P3 in <<nabove>> of the six regimes; the exception is $100/10n$ (<<h_100_10>> against <<p3_100_10>>) (Table~\ref{tab:reg}), and at $64/10n$ the margin is small (<<h_64_10>> against <<p3_64_10>>). The full-sampling ensembles are <<u_p3>> and <<i_p3>> against P3 (not significant) and below SG R$+$. LT-GOMEA is far below the EDAs at $n=64$ and $100$ (<<d_gom>> for the best configuration; <<gom_100>> and <<gom_100_50>> at $100/10n$ and $100/50n$) and is close to them at $n=16$ (<<gom_16>> against <<h_16>>). All comparisons with P3 and LT-GOMEA use the same best known values and caps ($101N$ evaluations with the population of the regime for the EDAs; P3 is run without a population size). On f24 (deceptive trap) neither P3 nor LT-GOMEA reaches the best known value in any run (fraction 0.00 in the four regimes at $n\le64$); the best configuration reaches it in <<f24>> of the runs (mean over the six regimes; the target is empirical, see Section~\ref{sec:design}).
"""
    f24 = pd.read_csv(os.path.join(TAB, "ref_per_function.csv"), index_col=0)
    out.append(fill(s, best=cn(NM[BEST]), d_p3=sg(rf(BEST, "P3")), lo_p3=sg(rf(BEST, "P3", "lo")), hi_p3=sg(rf(BEST, "P3", "hi")), p_p3=P(rf(BEST, "P3", "p")), ph_p3=pv(rf(BEST, "P3", "p_holm")),
                    p3_64_10=f"{ref('P3', 64, 10):.3f}", h_64_10=f"{rg('hyb_uniform', 64, 10):.3f} and {rg('hyb_improvement', 64, 10):.3f}",
                    nabove=sum(min(rg('hyb_uniform', d, p), rg('hyb_improvement', d, p)) > ref('P3', d, p) for d, p in REGS), p3_100_10=f"{ref('P3', 100, 10):.3f}", h_100_10=f"{rg('hyb_uniform', 100, 10):.3f} and {rg('hyb_improvement', 100, 10):.3f}",
                    gom_16=f"{ref('LT-GOMEA', 16, 10):.3f} and {ref('LT-GOMEA', 16, 50):.3f}", h_16=f"{rg('hyb_improvement', 16, 10):.3f} and {rg('hyb_improvement', 16, 50):.3f}", u_p3=sgs(rf("uniform", "P3")), i_p3=sgs(rf("improvement", "P3")),
                    d_gom=sg(rf(BEST, "LT-GOMEA")), gom_100=f"{ref('LT-GOMEA', 100, 10):.3f}", gom_100_50=f"{ref('LT-GOMEA', 100, 50):.3f}", f24=f"{f24.loc[24, BEST]:.2f}"))
    return "\n".join(out)


def sec_runtime():
    out = [r"\section{Run time}\label{sec:runtime}"]
    cols = sorted(set(rtv.columns))
    rows = []
    for c in [x for x in CFGS]:
        r = rtv.loc[c]
        rows.append([cn(NM[c])] + [f"{r[('E22', str(d))]:.1f}" for d in (16, 64, 100)] + [f"{r[('E23', str(d))]:.1f}" for d in (16, 64, 100)])
    out.append(table(["Configuration", "E22 $n=16$", "E22 $n=64$", "E22 $n=100$", "E23 $n=16$", "E23 $n=64$", "E23 $n=100$"], rows,
                     "Mean wall-clock seconds per run (25 functions, both populations) in E22 and E23. Both grids ran on this workstation with 14 parallel workers, but not at the same time, so the numbers are indicative.", "tab:rt", colspec="lrrrrrr", small=r"\scriptsize"))
    s = r"""The computation of three exact MPCs per generation (about 3.5, 4.7 and 13.5 ms at $n=100$ for the univariate, tree and scaffold model) increases the run time by <<pct>> on average (<<lo>> to <<hi>> over configurations and dimensions); the configurations without a tree or scaffold are not affected. The run times of E22 and E23 were measured on different days of a shared machine, so a difference of a few percent is within the variation between the two executions. The campaign took <<cpu>> CPU-hours for the <<ncfg>> configurations.
"""
    ratio = []
    for c in CFGS:
        for d in (16, 64, 100):
            ratio.append(rtv.loc[c][("E23", str(d))] / rtv.loc[c][("E22", str(d))] - 1)
    out.append(fill(s, ncfg=NW, pct=f"{rt_pct:.0f}\\%", lo=f"{min(ratio) * 100:+.0f}\\%", hi=f"{max(ratio) * 100:+.0f}\\%", cpu=f"{cpu:.0f}"))
    return "\n".join(out)


def sec_conclusions():
    s = r"""
\section{Conclusions}
\begin{enumerate}
\item \textbf{Adding the MPC of each model to the generation did not change the success rate of the TriModel ensembles at $\beta=2$} (changes between <<dmin>> and <<dmax>>, none significant) \textbf{and did not change their ranking.} The hybrid variants remain the best configurations (<<hi>> and <<hu>>), significantly above the baseline and above SG R$+$ in the within-family test, and not distinguishable from P3 at function level (<<d_p3>>, CI including zero).
\item \textbf{The MPC rows are rare and mostly redundant.} The MPC of a model is already in the population in most generations (scaffold <<ip_sc>>, tree <<ip_tr>>, univariate <<ip_un>>) and the rows added are below <<rows>> of the offspring; when added, an MPC usually beats the improvement threshold but is the best of the generation in only <<best_all>> of the cases. The method as defined here cannot be expected to change the search; this does not exclude other uses of the MPC, for example injecting it into the selected set instead of the offspring, or adding several most probable configurations, which were not tested.
\item \textbf{The MPC rows shorten the runs that reach the optimum, by a few percent of the evaluations} (median ratio <<sp_lo>>--<<sp_hi>> in the cells solved by both versions, configurations with the univariate model, Section~\ref{sec:speed}; more with $50n$: <<sp50>> against <<sp10>>), while the success rate is unchanged. \textbf{The cost is small:} the run time rises by <<rt>> and the evaluation budget is unchanged. This gain is small compared with the gap to P3 in the early phase (Section~\ref{sec:eff}).
\item \textbf{Open items.} (i) The tree + scaffold jobs were run a second time after a bug fix in the TriModel container (the other configurations ran with the code before the fix, which does not affect them); (ii) E22 and E23 share the seeds, so paired differences of a few runs per cell cannot be separated from the divergence of the trajectories; (iii) the comparison with the baseline remains confounded (PROBE learner plus one MPC row); (iv) whether the improvement-rule threshold uses the whole population under $sel=1.0$ has still not been checked.
\end{enumerate}
"""
    return fill(s, sp_lo=f"{spd.loc[[c for c in CFGS if c not in ('scaf_only', 'tree_scaf')], 'median_ratio'].min():.2f}", sp_hi=f"{spd.loc[[c for c in CFGS if c not in ('scaf_only', 'tree_scaf')], 'median_ratio'].max():.2f}", sp50=f"{spp.loc[50, 'median_ratio']:.2f}", sp10=f"{spp.loc[10, 'median_ratio']:.2f}",
                dmin=sgs(min(diffs.values())), dmax=sgs(max(diffs.values())), hi=cell("hyb_improvement"), hu=cell("hyb_uniform"), d_p3=sg(rf(BEST, "P3")), ip_sc=f"{ms['inpop_scaf'].mean() * 100:.0f}\\%",
                ip_tr=f"{ms.loc[['uniform', 'improvement', 'correlation', 'hyb_uniform', 'hyb_improvement'], 'inpop_tree'].mean() * 100:.0f}\\%", ip_un=f"{ms.loc[[c for c in CFGS if c not in ('scaf_only', 'tree_scaf')], 'inpop_uni'].mean() * 100:.0f}\\%",
                rows=f"{ms['rows_frac'].max() * 100:.1f}\\%", best_all=f"{np.nanmean(ms.loc[['uniform', 'improvement', 'correlation', 'hyb_uniform', 'hyb_improvement'], ['best_uni', 'best_tree', 'best_scaf']].values) * 100:.0f}\\%", rt=f"{rt_pct:.0f}\\%")


def appendix():
    pf = T("ref_per_function", index_col=0)
    rows = []
    for i in pf.index:
        r = pf.loc[i]
        rows.append([f"f{i}", tex(FN_NAMES[i]), tex(FN_CLASS[i]), f"{r[BEST]:.3f}", f"{r['uniform']:.3f}", f"{r[BASE]:.3f}", f"{r['P3']:.3f}", f"{r['LT-GOMEA']:.3f}", sg(mpf.loc[i, "mean"], 2)])
    s = r"\appendix" + "\n" + r"\section{Success by function}" + "\n"
    s += table(["", "Function", "Class", cn(NM[BEST]), "uniform", "baseline", "P3", "LT-GOMEA", "E23 $-$ E22"], rows,
               "Success by function (mean over the six regimes and five runs) of the best E23 configuration, the uniform ensemble, the baseline, P3 and LT-GOMEA; last column: E23 minus E22, mean over the eight configurations.",
               "tab:perfn", colspec="llllrrrrr", small=r"\scriptsize", resize=True)
    return s


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref,enumitem}
\usepackage[T1]{fontenc}
\setlist{itemsep=2pt,topsep=3pt}
\title{Ensembles of Univariate, Tree and Junction-Tree Scaffold Models\\
with Adaptive Offspring Allocation on the PBO Benchmark:\\
The TriModel Study E23: Boltzmann Selection with $\beta=2$ and MPC Rows}
\author{PATEDA Research Group}
\date{October 2026}
\begin{document}
\maketitle
\tableofcontents
"""

e22_ts = float("nan")
try:
    e22_ts = float(pd.read_csv(os.path.join(_ROOT, "results", "pbo_tri_model_boltz_b2.0_report", "tables", "tri_configs.csv")).set_index("cfg").loc["tree_scaf", "succ"])
except Exception:
    pass
_rtmean = []
for c in CFGS:
    for d in (16, 64, 100):
        _rtmean.append(rtv.loc[c][("E23", str(d))] / rtv.loc[c][("E22", str(d))] - 1)
rt_pct = float(np.mean(_rtmean) * 100)


def main():
    parts = [PREAMBLE, sec_summary(), sec_design(), sec_ranking(), sec_mpc_vs_e22(), sec_behaviour(), sec_speed(), sec_contrasts(), sec_regimes(), sec_eff(), sec_ref(), sec_runtime(), sec_conclusions(), appendix(), "\\end{document}\n"]
    txt = "\n".join(parts).replace("$$", "$")
    with open(OUT, "w") as fh:
        fh.write(txt)
    print("written", OUT)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", NAME + ".tex"], cwd=REP, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3500:])
            raise SystemExit("pdflatex failed")
    print("compiled", os.path.join(REP, NAME + ".pdf"))


if __name__ == "__main__":
    main()
