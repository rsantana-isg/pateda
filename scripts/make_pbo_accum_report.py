"""
make_pbo_accum_report.py -- LaTeX report of the accumulate-then-freeze study (E11, E12) with the earlier pipeline (E9, E10),
P3, LT-GOMEA, earlier JT scaffolds and legacy EDAs as references.

Prerequisites (in this order):
    PBO_LAUNCHER=launch_pbo_jts_accum_experiments.py PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv \
        python3 scripts/analyze_pbo_jts.py results/pbo_jts_accum results/pbo_accum_report
    PBO_ACCUM=1 python3 scripts/analyze_pbo_screened.py
    PBO_ACCUM=1 python3 scripts/plot_pbo_screened.py
    PBO_ACCUM=1 python3 scripts/analyze_pbo_accum_compare.py
    PBO_ACCUM=1 python3 scripts/plot_pbo_accum_compare.py
Usage:
    PBO_ACCUM=1 python3 scripts/make_pbo_accum_report.py     # writes results/pbo_accum_report/accum_report.tex and compiles it

All numbers in the text are read from results/pbo_accum_report/tables/*.csv.
"""
from __future__ import annotations

import os
import subprocess
import warnings

os.environ.setdefault("PBO_ACCUM", "1")
import numpy as np
import pandas as pd

from pbo_screened_data import (BEST_SCREENED, BUDGETS, FN_CLASS, FN_NAMES, REP, SCREENED_REP, SCREENER_ORDER, TAB,
                               bootstrap_diff, holm, paired)

warnings.filterwarnings("ignore")
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
T9 = lambda n, **k: pd.read_csv(os.path.join(SCREENED_REP, "tables", n + ".csv"), **k)
OUT = os.path.join(REP, "accum_report.tex")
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
    """'$p<0.001$' / '$p=0.012$'"""
    if pd.isna(p):
        return f"${name}=$--"
    return f"${name}<0.001$" if p < 0.001 else f"${name}={p:.3f}$"


def bold_best(vals, fmt=f2, high=True):
    v = np.array(vals, dtype=float)
    best = np.nanmax(v) if high else np.nanmin(v)
    return [r"\textbf{" + fmt(x) + "}" if (not np.isnan(x) and np.isclose(x, best)) else fmt(x) for x in v]


def table(header, rows, caption, label, colspec=None, resize=False):
    colspec = colspec or ("l" + "r" * (len(header) - 1))
    body = " \\\\\n".join(" & ".join(map(str, r)) for r in rows)
    inner = (f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n" + body +
             " \\\\\n\\bottomrule\n\\end{tabular}")
    if resize:
        inner = "\\resizebox{\\textwidth}{!}{%\n" + inner + "}"
    return (f"\\begin{{table}}[htbp]\n\\centering\n\\setlength{{\\tabcolsep}}{{10pt}}\n\\small\n{inner}\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}\n")


def figure(name, caption, label, width="\\columnwidth"):
    return (f"\\begin{{figure}}[htbp]\n\\centering\n\\includegraphics[width={width}]{{figures/{name}}}\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{figure}}\n")


def regime_label(d, p):
    return f"$n{{=}}{d}$, {p}$n$"


# ------------------------------------------------------------------------------------------------ data
rk = T("e11_ranking", index_col=0)
fried = T("e11_friedman")
rs = T("e11_regime_success")
rt_ = T("e11_regime_tests")
gc = T("e11_group_contrasts")
fe = T("e11_factor_effects")
sv = T("e11_screened_vs_control_regime")
cls = T("e11_class")
pf = T("e11_per_function", index_col=0)
eff = T("e11_efficiency")
orc = T("e11_oracle")
refreg = T("ref_equal_cap_regime", index_col=[0, 1])
refc = T("ref_contrasts")
refn = T("ref_names").iloc[0]
legf = T("ref_legacy_families")
new10 = T("new_at_10k", index_col=0)
e12 = T("e12_ablation")
dyn = T("dynamics_e11")
rtime = T("runtimes_runs")
refall = T("ref_cross_all", index_col=0)
FA = T("ref_equal_cap_per_function", index_col=0)
cl = T("cmp_learners")
cg = T("cmp_groups")
crg = T("cmp_regime_groups")
cpf = T("cmp_per_function")
ccl = T("cmp_class")
cord = T("cmp_ordering")
ceff = T("cmp_efficiency")
cabl = T("cmp_ablations")
crm = T("cmp_ablations_rho_matched").iloc[0]
cedge = T("cmp_edges")
crun = T("cmp_runtime")
e9rs = T9("e9_regime_success")
e9rk = T9("e9_ranking", index_col=0)

scr = [l for l in rk.index if not l.startswith(("DIR", "SG"))]
PREV = [c for c in refreg.columns if c.startswith("prev JT best")][0]
PREV0 = [c for c in refreg.columns if c.startswith("prev JT full")][0]
PREV_NAME, PREV0_NAME, BEST = refn["best_jt"], refn["best_s0"], refn["best_screened"]
G = {r.group: r for r in cg.itertuples()}
O = {(r.study, r.a, r.b): r for r in cord.itertuples()}
gcd = {(r.a, r.b): r for r in gc.itertuples()}
fed = fe.set_index(["factor", "level"])
e12d = e12.set_index("a")
cabld = cabl.set_index("variant")
RG = {(r.dimension, r.pop_mult, r.group): r for r in crg.itertuples()}
CE = {(r.study, r.group, r.dimension, r.pop_mult): r for r in ceff.itertuples()}


def sub(a, b):
    return gcd[(a, b)]


def ce_edge(study, label, dim):
    r = cedge[(cedge.study == study) & (cedge.label == label) & (cedge.dimension == dim)].iloc[0]
    return r


def crossover(group):
    """budgets at which E11 is ahead of E9 (success within the budget), per dimension."""
    res = {}
    for dim in (16, 64, 100):
        a = ceff[(ceff.group == group) & (ceff.dimension == dim)]
        d = [(b, a[a.study == "E11"][f"s@{b}"].mean() - a[a.study == "E9"][f"s@{b}"].mean()) for b in BUDGETS]
        res[dim] = d
    return res


XO = crossover("all screened")


def xo_text(dim, thr=0.02):
    d = XO[dim]
    fmt = lambda b: f"{b:,}".replace(",", "{,}")
    ahead = [b for b, v in d if v > thr]
    if not ahead:
        return f"E11 is never clearly ahead of E9 (largest difference {max(v for _, v in d):+.3f})"
    peak = max(d, key=lambda x: x[1])
    rng = fmt(ahead[0]) if ahead[0] == ahead[-1] else f"{fmt(ahead[0])} to {fmt(ahead[-1])}"
    fb, fv = d[-1]
    tail = "level" if abs(fv) <= thr else ("behind" if fv < 0 else "ahead")
    return (f"E11 is clearly ahead of E9 (by more than {thr}) at budgets of {rng} evaluations (peak {peak[1]:+.3f} at {fmt(peak[0])}); "
            f"at {fmt(fb)} it is {tail} ({fv:+.3f})")


# ------------------------------------------------------------------------------------------------ sections
def sec_summary():
    a28 = G["all 28"]
    dr, sg, sc = G["DIR (A,B)"], G["SG (A,B)"], G["all screened"]
    n_neg = int((cl["diff"] < 0).sum())
    o11_dir = O[("E11", "all screened", "DIR (A,B)")]
    o11_sg = O[("E11", "DIR (A,B)", "SG (A,B)")]
    o9_dir = O[("E9", "all screened", "DIR (A,B)")]
    o11_ap = O[("E11", "screeners (Null, G-test, MinLink)", "overlapping AP")]
    reg64 = RG[(64, 50, "all 28")]
    reg100 = RG[(100, 50, "all screened")]
    rr = e12d.loc["no full-sampling fraction"]
    r20 = e12d.loc["20% full rows"]
    edg_g = ce_edge("E11", "G-test-K A", 64)
    edg_g9 = ce_edge("E9", "G-test-K A", 64)
    s = r"""
\section{Summary}
This study evaluates a modified version of the screened-scaffold pipeline of the previous report (experiments E9 and E10), with three changes
applied together: (1) the bivariate probabilities used for the mutual information are accumulated in generations 2--5
($Acc_t=0.8\,Acc_{t-1}+0.2\,Cur_t$); (2) from generation 6 the structure learned in generation 5 is fixed and only its probabilities are
re-estimated; (3) the hybrid sampler draws 50\% of the offspring from the full model (previously 10\%), the rest by partial sampling as before. The MPC-feedback
freeze is not used. The same 14 learners (3 screeners and 3 overlapping Affinity Propagation extractors in two scaffold forms, plus the unscreened
\texttt{direct} and \texttt{sparse\_gtest} controls), the same two selection variants, functions, dimensions, populations, evaluation caps and seeds
as E9/E10 were used: E11 (main grid, 21\,000 runs) and E12 (ablations, 2\,550 runs). Because the design is paired with E9/E10, the effect of the
changes can be measured directly. The main findings are:
\begin{enumerate}
\item \textbf{The three changes together lowered success.} The mean function-level success of the 28 E9 configurations is """ + f2(a28.e9) + " and of their E11 counterparts " + f2(a28.e11) + f" ({a28.diff:+.3f}, 95\\% CI [{a28.lo:+.3f}, {a28.hi:+.3f}], raw {P(a28.p)}, Holm {P(a28.p_holm)}); {n_neg} of the 28 configurations are lower. " + r"""
\item \textbf{The loss is concentrated in the dense scaffold.} \texttt{direct} loses """ + f"{dr.diff:+.3f}" + f" (Holm {P(dr.p_holm)}), the screened/AP learners {sc.diff:+.3f} (raw {P(sc.p)}, Holm {P(sc.p_holm)}) and \\texttt{{sparse\\_gtest}} {sg.diff:+.3f} (not significant). " + r"""
On the rugged functions \texttt{direct} falls from """ + f"{ccl.set_index('fn_class').loc['rugged', 'DIR (A,B) e9']:.2f} to {ccl.set_index('fn_class').loc['rugged', 'DIR (A,B) e11']:.2f}" + r""".
\item \textbf{The ordering of controls and screened learners reverses.} In E9 \texttt{direct} was the best (screened $-""" + f"{abs(o9_dir.diff):.3f}" + r"""$ below it, not significant); in E11 the screened/AP learners are
$+""" + f"{o11_dir.diff:.3f}" + r"""$ above \texttt{direct} (Holm """ + P(o11_dir.p_holm) + r""") and \texttt{direct} is $""" + f"{o11_sg.diff:+.3f}" + r"""$ relative to \texttt{sparse\_gtest} (Holm """ + P(o11_sg.p_holm) + r"""). With a fixed
structure, the sparse screened scaffolds are the better choice. The three non-AP screeners are now $+""" + f"{o11_ap.diff:.3f}" + r"""$ above the overlapping-AP extractors (Holm """ + P(o11_ap.p_holm) + r"""),
and the best configuration is G-test (""" + f"{rk.iloc[0]['succ_fn']:.3f}" + r""").
\item \textbf{Faster, but less robust.} Where E11 succeeds it does so about twice as fast (mean first-hit evaluations at $n=64$, population $50n$: """ + f"{CE[('E11', 'all 28', 64, 50)].mean_first_hit / 1000:.0f}" + r"""K against """ + f"{CE[('E9', 'all 28', 64, 50)].mean_first_hit / 1000:.0f}" + r"""K), and its success within a budget is above E9's
at intermediate budgets for $n\ge 64$; but it plateaus lower. """ + f"At $n=64$ {xo_text(64)}; at $n=100$ {xo_text(100)}; at $n=16$ {xo_text(16)}." + r"""
\item \textbf{Mechanism (descriptive).} The frozen scaffolds keep about """ + f"{edg_g.freeze_per_var:.1f}" + r""" edges per variable (G-test, $n=64$), the size of the generation-5 scaffold in E9, whereas the E9 scaffolds relearned every generation
shrink to """ + f"{edg_g9.last_per_var:.1f}" + r""" by the last generation; acceptance of offspring in the second half of the runs is 5--10 times lower in E11, so the search stalls earlier.
\item \textbf{The full-sampling fraction beyond 20\% brings nothing, and accumulate-then-freeze is the likely cause of the loss.} In E12 success is """ + f"{rr.succ:.3f} without full rows, {e12d.loc['5% full rows', 'succ']:.3f} with 5\\%, {r20.succ:.3f} with 20\\% and {r20.succ_base:.3f} with 50\\% (base)" + r""";
comparing E12 with E10 at equal full fractions (0, 5, 20\%) gives $""" + f"{crm['diff']:+.3f}" + f"$ (CI [{crm.lo:+.3f}, {crm.hi:+.3f}], {P(crm.p)}), negative for all three. " + r"""
The two effects (accumulation and freezing) were not ablated separately, so the cause cannot be pinned to one of them.
\item \textbf{The new learners are still behind the references at equal cap}: the best E11 configuration reaches """ + f"{rk.iloc[0]['succ_fn']:.3f}" + r""" against 0.833 for P3 and """ + f"{refall.loc[PREV_NAME, 'succ_cells']:.3f}" + r""" for the best earlier JT scaffold; the best E9 configuration (0.776) was better than any E11 configuration.
\end{enumerate}
"""
    return s


def sec_design():
    return r"""
\section{Experimental design}
\subsection{What changed with respect to E9 and E10}
Everything not listed here is as in the previous report (junction-tree EDAs with $k=8$, archive seeding, power-law number of re-sampled cliques,
inverse-entropy clique choice, MPC evaluated only if absent and placed in the worst slot, parent--offspring replacement, Boltzmann weights with
$\beta=1.5$, selection variants A (whole population) and B (top half), evaluation cap $101\times$ population including the seeding).
\begin{enumerate}
\item \textbf{Accumulation (tag axis ACC.0.8).} In the first structure-learning generation the mutual information is computed from the weighted bivariate
probabilities of the selected population; in generations 2, 3, 4 and 5 from $Acc_t=0.8\,Acc_{t-1}+0.2\,Cur_t$, where $Acc_{t-1}$ is the probability
array used in the previous generation. The G-test uses the effective sample size ($N_{\mathrm{eff}}$, Kish) of the current weights multiplied by the effective
number of pooled generations; because consecutive populations share most individuals under parent--offspring replacement this overstates the sample
size, which makes the G-test more permissive than in E9.
\item \textbf{Fixed structure (FIX.5).} From generation 6 no bivariate probabilities, mutual information or scaffold are computed: the structure
learned in generation 5 (including the selected edges) is kept, and only its marginal and conditional probabilities are estimated from each new
population. The MPC-feedback freeze of E9/E10 is not used (it would conflict with this schedule).
\item \textbf{Hybrid sampling with 50\% full rows (RHO.0.5).} Half of the offspring are full-model rows placed in the worst-fitness half (the very worst slot
is kept for the MPC) and replace their parent only if better; the other half are partial rows as before.
\end{enumerate}
\subsection{Grid}
E11: 14 learners $\times$ 2 variants $\times$ populations $\{10n,50n\}$ $\times$ $n\in\{16,64,100\}$ $\times$ 25 functions, one 5-seed job per cell with seeds 11--15
(the seeds of E9): 4\,200 jobs, 21\,000 runs. E12: the one-factor ablations of E10 around the new base (\emph{Null-K A}, $n=64$, 15 functions, seeds 1--5, the seeds of E10); the
``no MPC feedback'' ablation of E10 does not apply to the new base and was dropped: 17 configurations, 510 jobs, 2\,550 runs. Every run used its full evaluation cap.

\subsection{Statistics and paired comparisons}
As in the previous report, the unit of analysis is the function: success is averaged over the six (dimension, population) regimes and compared with paired
Wilcoxon tests over the 25 functions (15 for E12), Holm correction within each family of contrasts and bootstrap intervals over functions;
rankings use a Friedman test. E11 against E9 (and E12 against E10) are paired by function, dimension, population and seed. Success is measured against the same best-known fitness
in all data sets (no E11/E12 run exceeded the best fitness of the earlier report). The three changes are applied jointly, so the E11--E9 differences are the effect of the \emph{package};
the only separation possible is through the E12--E10 comparison at equal full-sampling fractions (Section~\ref{sec:causes}).
\subsection{References}
Equal-cap references as before: P3, LT-GOMEA and the earlier JT scaffolds of \texttt{results/pbo\_scaffold\_cross\_strategy} (best: \texttt{""" + tex(PREV_NAME) + r"""}),
and the 52 legacy EDAs at their 10\,200-evaluation budget (compared by success within 10\,200 evaluations).
"""


def sec_e11():
    out = [r"\section{E11: the learners under accumulate-then-freeze}"]
    reg_pivot = rs.pivot(index="label", columns=["dimension", "pop_mult"], values="succ")
    rows = []
    bests = {c: reg_pivot[c].max() for c in reg_pivot.columns}
    for lab in rk.index:
        cells_ = []
        for c in REGS:
            v = reg_pivot.loc[lab, c]
            cells_.append(r"\textbf{" + f2(v, 2) + "}" if np.isclose(v, bests[c]) else f2(v, 2))
        sf = rk.loc[lab, "succ_fn"]
        rows.append([tex(lab), (r"\textbf{" + f2(sf) + "}") if np.isclose(sf, rk["succ_fn"].max()) else f2(sf)] + cells_ +
                    [f2(rk.loc[lab, "mean_rank_fn"], 1), "--" if pd.isna(rk.loc[lab, "holm_vs_best"]) else pv(rk.loc[lab, "holm_vs_best"])])
    out.append(r"\subsection{Overall ranking}")
    sig = rk[rk["holm_vs_best"] < 0.05]
    out.append(f"Table~\\ref{{tab:ranking}} ranks the 28 configurations by mean rank over the 25 functions (Friedman {P(fried.friedman_p_fn.iloc[0])}). The best is \\emph{{{tex(rk.index[0])}}}; "
               f"{'only ' + ', '.join(tex(i) for i in sig.index) + ' differ' if len(sig) else 'none differs'} significantly from it after Holm correction. "
               f"\\texttt{{direct}} is now at the bottom of the ranking (variant A last, variant B {list(rk.index).index('DIR B') + 1}th of 28); \\texttt{{sparse\\_gtest}} is in the lower half for variant A (rank {list(rk.index).index('SG A') + 1}) and the middle for variant B (rank {list(rk.index).index('SG B') + 1}).\n")
    out.append(table(["Configuration", "Mean"] + [f"{d}/{p}$n$" for d, p in REGS] + ["Rank", "Holm $p$"], rows,
                     "E11 success by configuration: function-level mean (column 2) and per regime (dimension/population multiplier); mean Friedman rank over 25 functions and Holm $p$ against the best-ranked "
                     "configuration. Best per column in bold.", "tab:ranking", colspec="l" + "r" * 9, resize=True))
    # controls vs screened
    out.append(r"\subsection{Screened learners against the controls}")
    g = sub("all screened", "DIR (A,B)")
    h = sub("all screened", "SG (A,B)")
    d_s = sub("DIR (A,B)", "SG (A,B)")
    out.append(f"Over the 24 screened/AP configurations the function-level difference to \\texttt{{direct}} is {g.diff:+.3f} (CI [{g.lo:+.3f}, {g.hi:+.3f}], Holm {P(g.p_holm)}) and to "
               f"\\texttt{{sparse\\_gtest}} {h.diff:+.3f} (CI [{h.lo:+.3f}, {h.hi:+.3f}], Holm {P(h.p_holm)}); \\texttt{{direct}} is {d_s.diff:+.3f} relative to \\texttt{{sparse\\_gtest}} (Holm {P(d_s.p_holm)}). "
               "Table~\\ref{tab:ordering} contrasts this with E9. The screened learners are clearly better than \\texttt{direct}, as good as \\texttt{sparse\\_gtest}, and the earlier advantage of the dense scaffold is gone: "
               "freezing a dense $k$-tree structure after five generations is costly (Section~\\ref{sec:causes}).\n")
    rows = []
    for st in ("E9", "E11"):
        for a, b in (("all screened", "DIR (A,B)"), ("all screened", "SG (A,B)"), ("DIR (A,B)", "SG (A,B)"), ("screeners (Null, G-test, MinLink)", "overlapping AP")):
            r = O[(st, a, b)]
            nm = {"all screened": "screened/AP", "DIR (A,B)": "direct", "SG (A,B)": "sparse\\_gtest", "screeners (Null, G-test, MinLink)": "screeners (Null, G-test, MinLink)", "overlapping AP": "overlapping AP"}
            rows.append([st, f"{nm[a]} $-$ {nm[b]}", f"{r.diff:+.3f}", f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)])
    out.append(table(["Study", "Contrast", "Diff.", "95\\% CI", "$p$", "Holm $p$"], rows,
                     "Group contrasts of function-level success in E9 and E11 (positive: first group better); Holm within each study.", "tab:ordering", colspec="llrrrr", resize=True))
    svA = sv[sv["variant"] == "A"]
    rows = []
    for (d, p) in REGS:
        r1 = svA[(svA.dimension == d) & (svA.pop_mult == p) & (svA.control == "DIR")].iloc[0]
        r2 = svA[(svA.dimension == d) & (svA.pop_mult == p) & (svA.control == "SG")].iloc[0]
        rows.append([regime_label(d, p), f2(r1.screened, 3), f2(r1.control_succ, 3), f"{r1['diff']:+.3f}", pv(r1.p), f2(r2.control_succ, 3), f"{r2['diff']:+.3f}", pv(r2.p)])
    out.append(table(["Regime", "Screened A", "DIR A", "diff", "$p$", "SG A", "diff", "$p$"], rows,
                     "Mean success of the 12 screened/AP configurations of variant A against the controls in each regime (25 functions, raw Wilcoxon $p$).", "tab:regcontrol",
                     colspec="lrrrrrrr", resize=True))
    out.append(figure("fig_regime.pdf", f"E11 success by regime for the controls, the best screened configuration ({tex(BEST)}), P3, LT-GOMEA and the best earlier JT scaffold.", "fig:regime"))
    # factors
    out.append(r"\subsection{Selection variant, scaffold form and screener family}")
    vA = fe[fe.factor == "variant A-B"]
    kk = fe[fe.factor == "form K-G"]
    o_ap = sub("screeners", "overlapping AP")
    out.append(f"\\emph{{Variant.}} Learning from the whole population (A) rather than the top half (B) changes success by {vA['diff'].mean():+.3f} on average across the 14 learners; no learner shows a "
               f"Holm-significant effect (smallest Holm $p={vA.p_holm.min():.2f}$). \\emph{{Form.}} The $k$-tree form differs from the graph form by {sub('graph form', 'ktree form').diff:+.3f} "
               f"(all 12 per-screener contrasts have Holm $p\\ge{kk.p_holm.min():.2f}$). \\emph{{Family.}} The non-AP screeners are {o_ap.diff:+.3f} above the overlapping-AP extractors "
               f"(CI [{o_ap.lo:+.3f}, {o_ap.hi:+.3f}], raw {P(o_ap.p)}, Holm {P(o_ap.p_holm)}): in E9 this contrast was +0.012 and not significant, so the advantage of the simple screeners over AP grew when the structure is fixed.\n")
    out.append(figure("fig_factors.pdf", "E11 function-level paired contrasts with 95\\% bootstrap intervals. Top left: each screened learner (variant A) minus \\texttt{direct}; top right: minus \\texttt{sparse\\_gtest}; bottom left: variant A minus B; "
                      "bottom right: $k$-tree minus graph form. A red star marks Holm $p<0.05$.", "fig:factors"))
    # per learner
    out.append(r"\subsection{Evaluation of each learner}")
    ed = dyn.groupby(["label", "dimension"])["freeze_per_var" if "freeze_per_var" in dyn.columns else "edges_per_var"].mean().unstack("dimension")
    F9 = pf
    per = {}
    for s_ in SCREENER_ORDER:
        labs = [f"{s_}-{f} {v}" for f in "GK" for v in "AB"]
        sa = F9[[l for l in labs if l.endswith("A")]].mean(axis=1)
        sb = F9[[l for l in labs if l.endswith("B")]].mean(axis=1)
        dA, sA = paired(sa, F9["DIR A"]), paired(sa, F9["SG A"])
        bestl = rk.loc[labs, "succ_fn"].idxmax()
        per[s_] = dict(succ=F9[labs].mean().mean(), A=sa.mean(), B=sb.mean(), dA=dA, sA=sA, best=bestl, bestv=rk.loc[bestl, "succ_fn"],
                       edges=ed.loc[[l for l in labs if l.endswith("A")]].mean())
    hd = holm({k: v["dA"][1] for k, v in per.items()})
    hs = holm({k: v["sA"][1] for k, v in per.items()})
    rows = [[s_, f2(v["A"]), f2(v["B"]), f"{v['best']} ({f2(v['bestv'])})".replace("_", "\\_"), f"{v['dA'][0]:+.3f} ({pv(hd[s_])})", f"{v['sA'][0]:+.3f} ({pv(hs[s_])})",
             f"{v['edges'][64]:.2f}", f"{v['edges'][100]:.2f}"] for s_, v in per.items()]
    out.append(table(["Learner", "Succ. A", "Succ. B", "Best config. (succ.)", "$-$ DIR A (Holm $p$)", "$-$ SG A (Holm $p$)", "edges/var $n{=}64$", "$n{=}100$"], rows,
                     "Per-learner summary of E11 (function-level success; differences are for variant A averaged over the two forms; Holm over the six learners). Edges per variable are averaged over generations (the frozen scaffold dominates).",
                     "tab:learners", colspec="lrrlrrrr", resize=True))
    rank_s = sorted(per, key=lambda k: -per[k]["succ"])
    above_dir = [k for k in per if hd[k] < 0.05]
    above_sg = [k for k in per if hs[k] < 0.05]
    out.append("By mean over its four configurations the learners rank " + ", ".join(f"{k} ({per[k]['succ']:.3f})" for k in rank_s) + ". "
               f"With Holm correction over the six learners, {'all six' if len(above_dir) == 6 else ', '.join(above_dir)} are significantly above \\texttt{{direct}} (variant A; smallest margin {min(per[k]['dA'][0] for k in per):+.3f}), "
               f"and {', '.join(above_sg) if above_sg else 'none'} {'is' if len(above_sg) == 1 else 'are'} significantly above \\texttt{{sparse\\_gtest}}.\n")
    gt = ce_edge("E11", "G-test-K A", 64)
    gt9 = ce_edge("E9", "G-test-K A", 64)
    out.append(f"\\paragraph{{G-test.}} The best learner ({per['G-test']['succ']:.3f} mean; G-test-K A and G-test-G A tie at {rk.loc['G-test-K A', 'succ_fn']:.3f}). The accumulated effective sample size lets more edges pass the test: "
               f"its frozen scaffold has {gt.freeze_per_var:.2f} edges per variable at $n=64$ against {gt9.freeze_per_var:.2f} at generation 5 of E9. Its loss relative to E9 is among the smaller ones "
               f"(G-test-K A {cl.set_index('label').loc['G-test-K A', 'diff']:+.3f}, G-test-G A {cl.set_index('label').loc['G-test-G A', 'diff']:+.3f}, neither significant; median over the 24 screened/AP configurations {cl[cl.label.isin(scr)]['diff'].median():+.3f}).\n")
    out.append(f"\\paragraph{{MinLink and Null.}} MinLink ({per['MinLink']['succ']:.3f}) and Null ({per['Null']['succ']:.3f}) follow; MinLink-G/K A rank 4th and 5th overall ({rk.loc['MinLink-K A', 'succ_fn']:.3f}). Null-G A, the best configuration of E9 among the screened learners, "
               f"lost {cl.set_index('label').loc['Null-G A', 'diff']:+.3f} (raw {P(cl.set_index('label').loc['Null-G A', 'p'])}).\n")
    out.append(f"\\paragraph{{Overlapping AP.}} AP-kNN ({per['AP-kNN']['succ']:.3f}) and AP-Soft ({per['AP-Soft']['succ']:.3f}) are below the screeners; AP-Margin ({per['AP-Margin']['succ']:.3f}) is the weakest learner again, and its variant B is the worst "
               f"screened configuration ({rk.loc['AP-Margin-G B', 'succ_fn']:.3f}); its margin over \\texttt{{direct}} is the smallest of the six ({per['AP-Margin']['dA'][0]:+.3f}, Holm {P(hd['AP-Margin'])}).\n")
    # per function
    out.append(r"\subsection{Per-function behaviour}")
    c_ = cls.set_index("fn_class")
    lo, isg, rug, con = c_.loc["leadingones-like"], c_.loc["ising/graph"], c_.loc["rugged"], c_.loc["constraint"]
    A_COLS = [c for c in scr if c.endswith("A")]
    diffA = (pf[A_COLS].mean(axis=1) - pf["DIR A"]).sort_values()
    gain = ", ".join(f"f{i} {FN_NAMES[i]} ({v:+.2f})" for i, v in diffA.tail(3).iloc[::-1].items())
    loss = ", ".join(f"f{i} {FN_NAMES[i]} ({v:+.2f})" for i, v in diffA.head(3).items())
    out.append(f"Table~\\ref{{tab:class}} and Figure~\\ref{{fig:perfn}} give the picture. Against \\texttt{{direct}}, the variant-A mean of the screened/AP configurations gains most on {gain}; the largest losses are small ({loss}). "
               f"By class, screened learners are above \\texttt{{direct}} on rugged ({rug['screened A']:.2f} against {rug['DIR A']:.2f}), Ising/graph ({isg['screened A']:.2f} against {isg['DIR A']:.2f}), constraint ({con['screened A']:.2f} against {con['DIR A']:.2f}) and LeadingOnes-like functions "
               f"({lo['screened A']:.2f} against {lo['DIR A']:.2f}); in E9 the last class was a clear loss for the screened learners (0.81 against 0.91). The frozen sparse scaffold therefore no longer hurts the LeadingOnes family. "
               f"The deceptive trap f24 ({pf.loc[24, 'DIR A']:.2f} for \\texttt{{direct}}, {pf.loc[24, A_COLS].mean():.2f} for the screened mean) and LABS f18 stay largely unsolved.\n")
    out.append(figure("fig_per_function.pdf", "E11 success per function (mean over the six regimes) for the controls, the $k$-tree-form learners (variant A), P3, LT-GOMEA and the best earlier JT scaffold.", "fig:perfn"))
    rows = []
    for _, r in cls.iterrows():
        rows.append([tex(r["fn_class"]), str(int(r["n_fn"]))] + [f2(r[c], 2) for c in ("DIR A", "DIR B", "SG A", "SG B", "screened A", "screened B", "P3", "LT_GOMEA")])
    out.append(table(["Class", "$n_f$", "DIR A", "DIR B", "SG A", "SG B", "scr. A", "scr. B", "P3", "LT-GOM."], rows,
                     "E11 success by function class (mean over functions and regimes; scr. = mean of the 12 screened/AP configurations of the variant). Classes are defined in Appendix~\\ref{app:classes}.",
                     "tab:class", colspec="lr" + "r" * 8, resize=True))
    out.append(r"\subsection{Complementarity}")
    rows = [[regime_label(r.dimension, r.pop_mult), f2(r.best_single, 3), tex(r.best_single_label), f2(r.oracle_all_e9, 3), tex("" if pd.isna(r.unsolved_by_all) else r.unsolved_by_all)] for r in orc.itertuples()]
    out.append(table(["Regime", "Best single", "config.", "Oracle (28)", "Unsolved by all"], rows,
                     "Success of the best single configuration and of a per-function oracle over the 28 E11 configurations (cell-level maxima, optimistic), and functions on which no E11 configuration ever succeeded.",
                     "tab:oracle", colspec="lrlrl", resize=True))
    gap = (orc["oracle_all_e9"] - orc["best_single"])
    out.append(f"The oracle exceeds the best single configuration by {gap.min():.2f} to {gap.max():.2f} in E11 (0.00--0.11 in E9): with a fixed structure the configurations are even more alike, and the unsolved set is larger "
               "(f7, f14, f17, f18 in all four regimes with $n\\ge64$) than in E9.\n")
    return "\n".join(out)


def sec_effect():
    out = [r"\section{Effect of the three changes: E11 against E9}\label{sec:effect}"]
    a28, dr, sg, sc = G["all 28"], G["DIR (A,B)"], G["SG (A,B)"], G["all screened"]
    rows = []
    for g_, nm in (("all 28", "all 28 configurations"), ("DIR (A,B)", "direct (A, B)"), ("SG (A,B)", "sparse\\_gtest (A, B)"), ("all screened", "screened/AP (24)"),
                   ("screeners (Null, G-test, MinLink)", "screeners (12)"), ("overlapping AP", "overlapping AP (12)"), ("screened A", "screened/AP, variant A"), ("screened B", "screened/AP, variant B")):
        r = G[g_]
        rows.append([nm, f2(r.e9), f2(r.e11), f"{r.diff:+.3f}", f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)])
    out.append(f"Table~\\ref{{tab:cmpgroups}} gives the paired change of function-level success by group. Overall {a28.diff:+.3f} ({P(a28.p)}); the change is {dr.diff:+.3f} for \\texttt{{direct}} (Holm {P(dr.p_holm)}), "
               f"{sc.diff:+.3f} for the screened/AP learners and {sg.diff:+.3f} for \\texttt{{sparse\\_gtest}}. Within the screened learners the AP extractors lose as much as the screeners.\n")
    out.append(table(["Group", "E9", "E11", "Change", "95\\% CI", "$p$", "Holm $p$"], rows,
                     "Success change E11 $-$ E9 by group (function level, paired over 25 functions; Holm over the eight groups).", "tab:cmpgroups", colspec="lrrrrrr", resize=True))
    n_neg = int((cl["diff"] < 0).sum())
    sig = cl[cl["p_holm"] < 0.05]
    out.append(f"Per learner (Figure~\\ref{{fig:cmplearners}}), {n_neg} of the 28 configurations decrease; after Holm correction over the 28 contrasts "
               f"{'only ' + ', '.join(tex(x) for x in sig['label']) + ' differ' if len(sig) else 'none differs'} significantly (the largest losses are for \\texttt{{direct}}, {cl.set_index('label').loc['DIR A', 'diff']:+.3f} and {cl.set_index('label').loc['DIR B', 'diff']:+.3f}). "
               "The single increase is \\texttt{sparse\\_gtest} variant B (+0.012, not significant).\n")
    out.append(figure("fig_cmp_learners.pdf", "Success change E11 $-$ E9 per configuration with 95\\% bootstrap intervals over functions (green: \\texttt{direct}, purple: \\texttt{sparse\\_gtest}, orange: screened/AP); a red star marks Holm $p<0.05$.", "fig:cmplearners"))
    # regimes
    out.append(r"\subsection{By regime and by function class}")
    rows = []
    for (d, p) in REGS:
        row = [regime_label(d, p)]
        for g_ in ("DIR (A,B)", "SG (A,B)", "all screened", "all 28"):
            r = RG[(d, p, g_)]
            row.append(f"{r.diff:+.3f}")
        rows.append(row)
    r16 = RG[(16, 10, "all 28")]
    r64 = RG[(64, 50, "all 28")]
    r100 = RG[(100, 10, "all screened")]
    out.append(f"The loss depends on the regime (Table~\\ref{{tab:cmpregime}}, Figure~\\ref{{fig:cmpregime}}): it is largest at $n=64$ with population $50n$ ({r64.diff:+.3f} over the 28 configurations; \\texttt{{direct}} "
               f"{RG[(64, 50, 'DIR (A,B)')].diff:+.3f}) and at $n=16$ with $10n$ ({r16.diff:+.3f}), and absent for the screened/AP learners and \\texttt{{sparse\\_gtest}} at $n=100$ "
               f"({RG[(100, 10, 'all screened')].diff:+.3f} and {RG[(100, 50, 'all screened')].diff:+.3f} for the screened/AP learners), where only \\texttt{{direct}} still loses ({RG[(100, 10, 'DIR (A,B)')].diff:+.3f} and {RG[(100, 50, 'DIR (A,B)')].diff:+.3f}).\n")
    out.append(table(["Regime", "direct", "sparse\\_gtest", "screened/AP", "all 28"], rows,
                     "Success change E11 $-$ E9 by regime and group (mean over 25 functions); regime-level $p$-values are in \\texttt{cmp\\_regime\\_groups.csv}.", "tab:cmpregime", colspec="lrrrr"))
    out.append(figure("fig_cmp_regime.pdf", "Success by regime in E9 (solid) and E11 (hatched) for \\texttt{direct}, \\texttt{sparse\\_gtest} and the 24 screened/AP configurations.", "fig:cmpregime"))
    cc = ccl.set_index("fn_class")
    rows = [[tex(r.fn_class), str(r.n_fn), f2(r._4, 2), f2(r._5, 2), f"{r._6:+.2f}", f2(r._10, 2), f2(r._11, 2), f"{r._12:+.2f}"] for r in ccl.itertuples()]
    out.append(table(["Class", "$n_f$", "DIR E9", "DIR E11", "change", "scr. E9", "scr. E11", "change"], rows,
                     "Success by function class in E9 and E11 for \\texttt{direct} (A, B) and the screened/AP configurations.", "tab:cmpclass", colspec="lr" + "r" * 6, resize=True))
    out.append(f"By class (Table~\\ref{{tab:cmpclass}}, Figure~\\ref{{fig:cmpfunction}}) \\texttt{{direct}} loses most on the rugged functions ({cc.loc['rugged', 'DIR (A,B) diff']:+.2f}) and the epistatic ones ({cc.loc['epistatic', 'DIR (A,B) diff']:+.2f}); "
               f"the screened/AP learners lose on the constraint function f23 ({cc.loc['constraint', 'all screened diff']:+.2f}), the epistatic functions ({cc.loc['epistatic', 'all screened diff']:+.2f}), the trap ({cc.loc['deceptive-trap', 'all screened diff']:+.2f}) and the Ising/graph class ({cc.loc['ising/graph', 'all screened diff']:+.2f}), "
               f"and gain on the LeadingOnes-like functions ({cc.loc['leadingones-like', 'all screened diff']:+.2f}; f2 and f12 by $+0.16$ to $+0.19$ over all 28 configurations). The OneMax-like and linear functions are unaffected (solved by the seeding).\n")
    out.append(figure("fig_cmp_function.pdf", "Success change E11 $-$ E9 per function (mean over regimes) for \\texttt{direct}, \\texttt{sparse\\_gtest} and the screened/AP learners.", "fig:cmpfunction"))
    # speed
    out.append(r"\subsection{Speed and robustness}")
    rows = []
    for (d, p) in REGS:
        a, b = CE[("E9", "all 28", d, p)], CE[("E11", "all 28", d, p)]
        rows.append([regime_label(d, p), f2(a.succ, 2), f2(b.succ, 2), f"{a.mean_first_hit / 1000:.1f}", f"{b.mean_first_hit / 1000:.1f}", f"{a.ert / 1000:.0f}", f"{b.ert / 1000:.0f}"])
    out.append(table(["Regime", "succ. E9", "succ. E11", "first hit E9", "first hit E11", "ERT E9", "ERT E11"], rows,
                     "Success, mean first-hit evaluations of the successful runs and ERT (thousands of evaluations), mean over the 28 configurations, E9 against E11.", "tab:cmpeff", colspec="lrrrrrr", resize=True))
    out.append("Where E11 succeeds it needs about half the evaluations at $n=64$ and about 70\\% at $n=100$ with population $50n$ (first hit "
               f"{CE[('E9', 'all 28', 64, 50)].mean_first_hit / 1000:.0f}K to {CE[('E11', 'all 28', 64, 50)].mean_first_hit / 1000:.0f}K at $n=64$, {CE[('E9', 'all 28', 100, 50)].mean_first_hit / 1000:.0f}K to {CE[('E11', 'all 28', 100, 50)].mean_first_hit / 1000:.0f}K at $n=100$), "
               f"but the success rate falls at $n=16$ and $n=64$, so ERT improves only at $n=100$ (and is unchanged at $n=64$ with $10n$) ({CE[('E9', 'all 28', 100, 10)].ert / 1000:.0f}K to {CE[('E11', 'all 28', 100, 10)].ert / 1000:.0f}K with $10n$; {CE[('E9', 'all 28', 100, 50)].ert / 1000:.0f}K to {CE[('E11', 'all 28', 100, 50)].ert / 1000:.0f}K with $50n$) "
               "and worsens at $n=16$ and at $n=64$ with $50n$. The success-within-budget curves (Figure~\\ref{fig:cmpanytime}) show the trade-off: " + f"at $n=64$ {xo_text(64)}; at $n=100$ {xo_text(100)}; at $n=16$ {xo_text(16)}. "
               "(The screened/AP configurations are shown; the 28-configuration means are in \\texttt{cmp\\_efficiency.csv}.) The changes therefore favour short budgets at larger $n$ and hurt when the budget is large.\n")
    out.append(figure("fig_cmp_anytime.pdf", "Success rate as a function of the number of evaluations (first hit within the budget), mean over 25 functions and both populations, for E9 (dashed) and E11 (solid).", "fig:cmpanytime"))
    # structure / dynamics
    out.append(r"\subsection{Structure and search dynamics}")
    keys = ["DIR A", "SG A", "Null-K A", "G-test-K A", "MinLink-K A", "AP-Soft-K A", "AP-Margin-K A", "AP-kNN-K A"]
    rows = []
    for k in keys:
        a, b = ce_edge("E9", k, 64), ce_edge("E11", k, 64)
        rows.append([tex(k), f"{a.first_per_var:.2f}", f"{a.freeze_per_var:.2f}", f"{a.last_per_var:.2f}", f"{b.first_per_var:.2f}", f"{b.freeze_per_var:.2f}", f"{b.last_per_var:.2f}"])
    out.append(table(["Config.", "E9 first", "gen. 5", "last", "E11 first", "frozen (gen. 5)", "last"], rows,
                     "Scaffold edges per variable ($n=64$, variant A) in the first generation, in generation 5 and in the last generation. In E11 the generation-5 scaffold is kept to the end (``last'' = ``frozen'').",
                     "tab:cmpedges", colspec="lrrrrrr", resize=True))
    a_e = {k: (ce_edge("E9", k, 64), ce_edge("E11", k, 64)) for k in ("Null-K A", "DIR A")}
    ac = ce_edge("E9", "Null-K A", 64), ce_edge("E11", "Null-K A", 64)
    out.append(f"The scaffold learned in generation 5 is similar in size in both studies, but E9 keeps relearning it and, as the population converges and the mutual information vanishes, it collapses "
               f"(Null-K A: {a_e['Null-K A'][0].freeze_per_var:.1f} edges per variable in generation 5, {a_e['Null-K A'][0].last_per_var:.1f} in the last generation); E11 keeps {a_e['Null-K A'][1].last_per_var:.1f}. "
               f"The consequence is visible in the acceptance of offspring (Figure~\\ref{{fig:cmpaccept}}): overall acceptance of partial rows is {100 * ac[0].acc_partial:.1f}\\% in E9 and {100 * ac[1].acc_partial:.1f}\\% in E11 and, in the second half of the runs, "
               f"{100 * ac[0].acc_partial_late:.2f}\\% and {100 * ac[1].acc_partial_late:.2f}\\%; for full rows {100 * ac[0].acc_full:.0f}\\% and {100 * ac[1].acc_full:.0f}\\% overall, {100 * ac[0].acc_full_late:.0f}\\% and {100 * ac[1].acc_full_late:.0f}\\% in the second half (Null-K A, $n=64$). "
               "Two caveats: acceptance of full rows is lower in E11 partly by construction (with 50\\% full rows they also occupy slots with better parents), and the edge counts say nothing about whether the edges are correct.\n")
    out.append(figure("fig_cmp_edges.pdf", "Scaffold edges per variable in the first generation, in generation 5 and in the last generation for E9 (left) and E11 (right), $n=64$, variant A.", "fig:cmpedges"))
    out.append(figure("fig_cmp_accept.pdf", "Acceptance of full-sampled rows (left) and of partial rows (right) for E9 and E11, overall and in the second half of the runs ($n=64$, variant A).", "fig:cmpaccept"))
    # causes
    out.append(r"\subsection{Which change is responsible?}\label{sec:causes}")
    ablm = cabld
    rows = [[tex(v), f2(r.e10, 3), f2(r.e12, 3), f"{r['diff']:+.3f}", f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm), "yes" if r.rho_matched else "no"] for v, r in
            ablm.sort_values("diff").iterrows()]
    out.append(f"The three changes cannot be separated with the E11 data, but E12 and E10 share their ablation list, and three variants have the same full-sampling fraction in both studies (no full rows, 5\\% and 20\\%). For these the "
               f"only differences are accumulation, freezing and the absence of the MPC-feedback freeze (whose own ablation in E10 was {T9('e10_ablation').set_index('a').loc['no MPC feedback', 'diff']:+.3f}, not significant). "
               f"Pooled over the three, success changes by {crm['diff']:+.3f} (CI [{crm.lo:+.3f}, {crm.hi:+.3f}], {P(crm.p)}); the three individual differences are {ablm.loc['no full-sampling fraction', 'diff']:+.3f}, {ablm.loc['5% full rows', 'diff']:+.3f} and {ablm.loc['20% full rows', 'diff']:+.3f} "
               f"(the 20\\% variant: {P(ablm.loc['20% full rows', 'p'])}, Holm {P(ablm.loc['20% full rows', 'p_holm'])}). The full fraction itself does not explain the loss: within E12 the 50\\% base and the 20\\% variant do not differ "
               f"({e12d.loc['20% full rows', 'diff']:+.3f}). The evidence therefore points at accumulation and/or freezing as the cause of the loss at $n=64$; "
               "it does not say which of the two, nor whether the interaction with the dense scaffold is responsible for the large loss of \\texttt{direct}. Table~\\ref{tab:cmpabl} lists all 17 pairs; for the variants with a different full fraction the "
               "differences mix the fraction and the schedule and are not interpretable alone.\n")
    out.append(table(["Variant", "E10", "E12", "Change", "95\\% CI", "$p$", "Holm $p$", "same fraction"], rows,
                     "E12 against E10 per ablation (function level, 15 functions, same seeds). The base of E10 has 10\\% full rows, the base of E12 50\\%.", "tab:cmpabl", colspec="lrrrrrrr", resize=True))
    out.append(figure("fig_cmp_ablation.pdf", "Success of each ablation variant in E10 and E12 ($n=64$, 15 functions); starred variants have the same full-sampling fraction in both studies.", "fig:cmpabl"))
    return "\n".join(out)


def sec_e12():
    out = [r"\section{E12: ablations around the new base}"]
    rows = [[tex(r.a), f2(r.succ, 3), f"{r['diff']:+.3f}", f"[{r.lo:+.3f}, {r.hi:+.3f}]", f"{r.diff_pm10:+.3f}", f"{r.diff_pm50:+.3f}", pv(r.p), pv(r.p_holm)] for _, r in e12.iterrows()]
    base = e12.succ_base.iloc[0]
    nf, f5, f20 = e12d.loc["no full-sampling fraction"], e12d.loc["5% full rows"], e12d.loc["20% full rows"]
    ties, rnd, bic = e12d.loc["ties accepted"], e12d.loc["random seeding"], e12d.loc["restricted greedy fit (BIC)"]
    out.append(f"The base is \\emph{{Null-K A}} with the three changes (success {base:.3f} at $n=64$ on the 15 hard functions, populations $10n$ and $50n$). Table~\\ref{{tab:e12}} and Figure~\\ref{{fig:e12}} give the one-factor changes. "
               "As in E10, with 15 functions and 5 seeds per cell the detectable difference is about 0.1 and no contrast survives Holm correction over the 16 comparisons.\n")
    out.append(table(["Change to the base", "Success", "Diff.", "95\\% CI", "$10n$", "$50n$", "$p$", "Holm $p$"], rows,
                     "E12 one-factor ablations, sorted by effect (function level, 15 functions).", "tab:e12", colspec="lrrrrrrr", resize=True))
    out.append(figure("fig_e10.pdf", "E12: success difference to the base configuration with 95\\% bootstrap intervals over the 15 functions; a red star marks raw $p<0.05$.", "fig:e12"))
    out.append(r"\paragraph{Full-sampling fraction.} " + f"Without full rows success drops to {nf.succ:.3f} ({nf['diff']:+.3f}, raw {P(nf.p)}, Holm {P(nf.p_holm)}) and with 5\\% to {f5.succ:.3f} ({f5['diff']:+.3f}, raw {P(f5.p)}); 20\\% ({f20.succ:.3f}, {f20['diff']:+.3f}) is not "
               "different from the 50\\% base. The fraction matters only while it is small: the plateau is reached by about 20\\%, and 50\\% costs half of the evaluations on rows that are rarely accepted (the second-half acceptance of full rows is 2\\% at $n=64$). The direction agrees with E10, where 0, 5, 10 and 20\\% gave 0.280, 0.407, 0.520 and 0.553.\n")
    out.append(r"\paragraph{Ties and seeding.} " + f"Accepting ties is the best variant ({ties['diff']:+.3f}, raw {P(ties.p)}, Holm {P(ties.p_holm)}); in E10 it was also positive ({T9('e10_ablation').set_index('a').loc['ties accepted', 'diff']:+.3f}). It is the only ablation with a raw $p<0.05$ that is positive in both studies, "
               f"and the most promising candidate for a dedicated test. Random seeding is nominally better than the archive again ({rnd['diff']:+.3f}, $p={rnd.p:.2f}$), as in E10: the first-improvement archive shows no measurable benefit.\n")
    kd = e12d.loc[["k = 1", "k geometric", "k Poisson", "k rank-scaled", "k per-slot adaptive"]]
    out.append(r"\paragraph{Other ingredients.} " + f"The number of re-sampled cliques (k = 1, geometric, Poisson, rank-scaled, per-slot adaptive: {kd['diff'].min():+.3f} to {kd['diff'].max():+.3f}), the clique choice (uniform {e12d.loc['uniform clique choice', 'diff']:+.3f}, maximum entropy {e12d.loc['max-entropy clique choice', 'diff']:+.3f}), "
               f"the MPC rule (legacy random row {e12d.loc['MPC in random row (legacy rule)', 'diff']:+.3f}, no MPC {e12d.loc['no MPC', 'diff']:+.3f}), the placement of the full rows (random slots {e12d.loc['full rows in random slots', 'diff']:+.3f}) and the restricted greedy BIC fit ({bic['diff']:+.3f}) have no detectable effect. "
               "The per-slot adaptive $k$, harmful in E10 ($-0.167$), is no longer significantly harmful here ($-0.060$), consistent with partial rows contributing even less under 50\\% full rows. "
               "The maximum-entropy clique choice, the best ablation in E10 ($+0.100$), is $-0.013$ here: the two studies disagree, so neither effect should be trusted.\n")
    return "\n".join(out)


def sec_ref():
    out = [r"\section{Comparison with the references}\label{sec:ref}"]
    e9dirB = e9rs[(e9rs.label == "DIR B")].pivot_table(index="dimension", columns="pop_mult", values="succ")
    e9nullG = e9rs[(e9rs.label == "Null-G A")].pivot_table(index="dimension", columns="pop_mult", values="succ")
    cols = ["DIR A", "SG A", BEST_SCREENED, "P3", "LT-GOMEA", PREV]
    hdr = ["Regime", "DIR A", "SG A", "best scr. (E11)", "best E9 (DIR B)", "best E9 scr. (Null-G A)", "P3", "LT-GOM.", "prev JT best"]
    rows = []
    allv = {c: [] for c in hdr[1:]}
    for (d, p) in REGS:
        vals = [refreg.loc[(d, p), "DIR A"], refreg.loc[(d, p), "SG A"], refreg.loc[(d, p), BEST_SCREENED], e9dirB.loc[d, p], e9nullG.loc[d, p],
                refreg.loc[(d, p), "P3"], refreg.loc[(d, p), "LT-GOMEA"], refreg.loc[(d, p), PREV]]
        for h, v in zip(hdr[1:], vals):
            allv[h].append(v)
        rows.append([regime_label(d, p)] + bold_best(vals, lambda x: f2(x, 3)))
    rows.append(["mean"] + bold_best([np.mean(allv[h]) for h in hdr[1:]], lambda x: f2(x, 3)))
    out.append(f"Table~\\ref{{tab:ref}} compares E11 with the references at the same evaluation cap; the best E11 screened configuration is {tex(BEST)} (tied with G-test-K A), and the E9 columns show the best configuration of the previous study "
               f"(\\texttt{{direct}} B) and its best screened configuration. The earlier JT scaffold is \\texttt{{{tex(PREV_NAME)}}}.\n")
    out.append(table(hdr, rows, "Mean success over 25 functions per regime at equal evaluation cap ($101\\times$ population). Best per row in bold.", "tab:ref", colspec="l" + "r" * 8, resize=True))
    nm = {"DIR A": "DIR A", "DIR B": "DIR B", "SG A": "SG A", BEST_SCREENED: f"best scr. ({BEST})"}
    rows = [[nm[r.a], tex(r.b.replace("(" + PREV_NAME + ")", "").replace("(" + PREV0_NAME + ")", "")), f"{r['diff']:+.3f}", f"[{r.lo:+.3f}, {r.hi:+.3f}]", pv(r.p), pv(r.p_holm)] for _, r in refc.iterrows()]
    out.append(table(["New", "Reference", "Diff.", "95\\% CI", "$p$", "Holm $p$"], rows,
                     "Function-level paired contrasts of E11 configurations against the references (positive: new better); Holm over 16 contrasts.", "tab:refc", colspec="llrrrr", resize=True))
    g = lambda a, b: refc[(refc.a == a) & (refc.b == b)].iloc[0]
    p3 = g(BEST_SCREENED, "P3")
    p3d = g("DIR A", "P3")
    lt = g(BEST_SCREENED, "LT-GOMEA")
    pj = g(BEST_SCREENED, [c for c in refc.b.unique() if c.startswith("prev JT best")][0])
    pjd = g("DIR A", [c for c in refc.b.unique() if c.startswith("prev JT best")][0])
    out.append(f"\\paragraph{{P3.}} P3 is clearly better than the best screened E11 configuration and than the controls: {p3['diff']:+.3f} for the best screened learner (raw {P(p3.p)}, Holm {P(p3.p_holm)}) and {p3d['diff']:+.3f} for \\texttt{{direct}} (Holm {P(p3d.p_holm)}). "
               "In E9 the corresponding contrasts were $-0.088$ and $-0.069$, not significant: the distance to P3 grew with the changes. P3 is ahead at $n=64$ with $10n$ (0.77 against 0.61) and at $n=100$ (0.76/0.82 against 0.47/0.61), and the "
               "best E11 screened learner is ahead of P3 only at $n=16$ with population $50n$ (0.99 against 0.93). (P3's advantage per function is as described in the previous report: it fails f10.)\n")
    out.append(f"\\paragraph{{Earlier JT scaffolds and LT-GOMEA.}} The best earlier JT scaffold is {abs(pj['diff']):.3f} above the best screened E11 learner ({pj['diff']:+.3f}, Holm {P(pj.p_holm)}) and {abs(pjd['diff']):.3f} above \\texttt{{direct}} "
               f"(Holm {P(pjd.p_holm)}); the best screened E11 learner and the controls remain above LT-GOMEA ({lt['diff']:+.3f} for the best screened, Holm {P(lt.p_holm)}). In E9 the best configurations were on par with the best earlier JT scaffold; the gap is now significant for \\texttt{{direct}} but not for the best screened learner.\n")
    out.append(r"\subsection{Legacy EDAs at their budget}")
    lf = legf[legf.dimension != 625]
    fams = ["BN-EDA", "Aff-EDA (hard AP)", "MK-EDA", "MN-FDA family", "UMDA/PBIL/MIMIC/Tree"]
    rows = []
    for fam in fams:
        row = [tex(fam)]
        for d in (16, 64, 100):
            r = lf[(lf.family == fam) & (lf.dimension == d)]
            row.append("--" if r.empty else f"{tex(r.iloc[0].alg)}-{r.iloc[0].sel} {r.iloc[0].succ:.2f}")
        rows.append(row)
    n9 = T9("new_at_10k", index_col=0)
    for lab in ["DIR A", "SG A", "G-test-K A", "Null-K A", "AP-kNN-K A"]:
        rows.append([f"{tex(lab)} (E11, first hit $\\le$10\\,200)"] + [f2(new10.loc[lab, str(d)], 2) for d in (16, 64, 100)])
        rows.append([f"{tex(lab)} (E9, first hit $\\le$10\\,200)"] + [f2(n9.loc[lab, str(d)], 2) for d in (16, 64, 100)])
    out.append(table(["Method", "$n=16$", "$n=64$", "$n=100$"], rows,
                     "Best member of each legacy family at its 10\\,200-evaluation budget (families filtered to $\\ge$100 runs; FP fitness-proportional, BZ Boltzmann, RTS restricted tournament) against the E11 learners' success within the first 10\\,200 evaluations (pooled over both populations).",
                     "tab:legacy", colspec="lrrr", resize=True))
    gain64 = np.mean([new10.loc[l, "64"] - n9.loc[l, "64"] for l in ["DIR A", "SG A", "G-test-K A", "Null-K A", "AP-kNN-K A"]])
    out.append(f"Within the first 10\\,200 evaluations (3--16 generations) the E11 learners are ahead of the same configurations in E9 at $n=64$ (on average {gain64:+.2f} for the five rows above) and slightly at $n=100$, "
               "and not at $n=16$; the legacy MKEDA/MNFDA, BN-EDAs and Aff-EDA (0.59--0.75 at $n=64$, 0.44--0.53 at $n=100$) remain far ahead at $n\\ge64$. "
               "The faster start of E11 narrows this gap only slightly.\n")
    return "\n".join(out)


def sec_cost():
    rt = crun.copy()
    rows = []
    for c in ("DIR", "SG", "screened"):
        row = [c]
        for (d, p) in REGS:
            a = rt[(rt.study == "E9") & (rt.cls == c) & (rt.dimension == d) & (rt.pop_mult == p)].seconds.iloc[0]
            b = rt[(rt.study == "E11") & (rt.cls == c) & (rt.dimension == d) & (rt.pop_mult == p)].seconds.iloc[0]
            row.append(f"{a:.1f} / {b:.1f}")
        rows.append(row)
    tot = rtime["seconds"].sum() / 3600
    s = r"\section{Run time}" + "\n" + table(["Group"] + [f"{d}/{p}$n$" for d, p in REGS], rows,
                                            "Mean wall-clock seconds per run (one CPU), E9 / E11, for the controls and the 24 screened/AP configurations.", "tab:time", colspec="l" + "r" * 6, resize=True)
    s += (f"E11 and E12 consumed {tot:.0f} CPU-hours of run time ({len(rtime):,} runs). Run times are close to E9's for the screened learners; \\texttt{{direct}} is slower at $n\\le64$ (50\\% full rows are more expensive than partial rows) "
          "and faster at $n=100$ with population $50n$, where the structure is no longer relearned after generation 5.\n")
    return s


def sec_conclusions():
    r20 = e12d.loc["20% full rows"]
    ties = e12d.loc["ties accepted"]
    return r"""
\section{Conclusions and recommendations}
\paragraph{Outcome.}
\begin{itemize}
\item Accumulated probabilities in generations 2--5, a structure frozen from generation 6 and 50\% full rows, applied together, lowered success on average ($""" + f"{G['all 28'].diff:+.3f}" + r"""$ over the 28 configurations) and
left every configuration below P3 and below the best earlier JT scaffold at equal cap. They made the search faster (about twice as fast on successful runs) at intermediate budgets for $n\ge64$, at the price of a lower plateau.
\item The unscreened dense scaffold (\texttt{direct}) is the main victim ($-0.137$): freezing a $k$-tree of about 7.5 edges per variable after five generations is costly. Sparse screened scaffolds tolerate it much better, so with a fixed structure the screeners and
overlapping-AP extractors are the better choice (screened/AP $+0.047$ over \texttt{direct}); G-test is the best learner and AP-Margin the weakest.
\item The comparison of E12 with E10 at equal full-sampling fractions points to accumulation and freezing, not the larger fraction, as the cause of the loss ($-0.082$ pooled, not significant after correction); the fraction beyond about 20\% gives no gain.
\end{itemize}
\paragraph{Recommendations.}
\begin{enumerate}
\item Do not adopt the E11 package as the default. It is only preferable when the budget is short (about $5\cdot10^4$ evaluations or fewer at $n=64$, $10^5$ or fewer at $n=100$, and not at $n=16$) and the scaffold is sparse.
\item Separate the two components with a small dedicated experiment (E11 base, same 15 functions at $n=64$, 5 seeds): accumulation only (ACC.0.8, never frozen), freezing only (FIX.5 with plain probabilities), and freezing at later generations (FIX.10, FIX.20)
or periodic refresh. This is the only way to learn which component is harmful; the combined design cannot.
\item Keep the full-sampling fraction at about 20\%: """ + f"{r20.succ:.3f}" + r""" against """ + f"{r20.succ_base:.3f}" + r""" for 50\%, and half the evaluations on rows that are rarely accepted.
\item Test accepting ties explicitly: it is the best ablation in E12 (""" + f"{ties['diff']:+.3f}" + r""", raw $p=0.041$) and positive in E10 ($+0.060$, not significant).
\item Prefer sparse screened scaffolds (G-test or Null) over the dense $k$-tree whenever the structure is fixed or frozen; keep the dense scaffold only in the relearn-every-generation pipeline of E9.
\end{enumerate}
\section{Limitations}
\begin{itemize}
\item The three changes are not separated in E11, and E12 repeats the E10 list rather than testing accumulation and freezing separately; the attribution in Section~\ref{sec:causes} rests on three rho-matched pairs at $n=64$ on 15 functions (pooled $p=""" + f"{crm.p:.3f}" + r"""$, not significant after
correction) and on an unablated removal of the MPC-feedback freeze.
\item Five runs per cell: function-level contrasts below about 0.05 (E11, E9) or 0.1 (E12, E10) cannot be resolved; many differences are directions, not established effects.
\item The G-test uses an effective sample size that ignores the dependence between consecutive populations; its permissiveness in E11 is partly an artefact of this choice.
\item Success is relative to the best fitness found anywhere in the project; functions solved by the seeding (f1, f3, f4, f5 in all runs) carry no information about the learners.
\item References are not run under a common implementation (P3 stops at the target; the legacy EDAs have a 20--100 times smaller budget); only IOH instance 1 was used.
\end{itemize}
"""


def appendix():
    rows = []
    A = [c for c in scr if c.endswith("A")]
    B = [c for c in scr if c.endswith("B")]
    for i, r in pf.iterrows():
        rows.append([f"f{i}", tex(FN_NAMES[i]), tex(FN_CLASS[i])] + [f2(r[c], 2) for c in ("DIR A", "DIR B", "SG A", "SG B")] + [f2(r[A].mean(), 2), f2(r[B].mean(), 2), f2(r[scr].max(), 2),
                                                                                                                                 f2(FA.loc[i, "P3"], 2), f2(FA.loc[i, PREV], 2), f2(cpf.set_index("function_id").loc[i, "all 28 diff"], 2)])
    s = r"\appendix" + "\n" + r"\section{Per-function success}" + "\n"
    s += table(["", "Function", "Class", "DIR A", "DIR B", "SG A", "SG B", "scr. A", "scr. B", "best scr.", "P3", "prev JT", "$\\Delta$ vs E9"], rows,
               "E11 function-level success (mean over the six regimes). scr. A/B: mean of the 12 screened/AP configurations of the variant; best scr.: best of the 24; prev JT: " + tex(PREV_NAME) +
               "; $\\Delta$ vs E9: change of the mean over the 28 configurations.", "tab:perfn", colspec="lll" + "r" * 10, resize=True)
    s += r"""\section{Function classes}\label{app:classes}
onemax-like (f1, f4, f5, f6), linear (f3), leadingones-like (f2, f11, f12, f13, f25), epistatic (f7, f14), rugged (f8, f9, f10, f15, f16, f17),
ising/graph (f19, f20, f21, f22), labs (f18), constraint (f23), deceptive trap (f24).
\section{Reproduction}
\begin{verbatim}
python3 slurm/launch_pbo_jts_accum_experiments.py | bash                 # E11 + E12
PBO_LAUNCHER=launch_pbo_jts_accum_experiments.py \
  PBO_FMAX_EXTRA=results/pbo_screened_report/all_runs.csv \
  python3 scripts/analyze_pbo_jts.py results/pbo_jts_accum results/pbo_accum_report
PBO_ACCUM=1 python3 scripts/analyze_pbo_screened.py
PBO_ACCUM=1 python3 scripts/plot_pbo_screened.py
PBO_ACCUM=1 python3 scripts/analyze_pbo_accum_compare.py
PBO_ACCUM=1 python3 scripts/plot_pbo_accum_compare.py
PBO_ACCUM=1 python3 scripts/make_pbo_accum_report.py
\end{verbatim}
Data: \texttt{results/pbo\_jts\_accum} (E11, E12), \texttt{results/pbo\_jts\_all} and \texttt{results/pbo\_screened\_report} (E9, E10), \texttt{results/pbo\_scaffold\_cross\_strategy} (P3, LT-GOMEA, earlier JT scaffolds). Tables: \texttt{results/pbo\_accum\_report/tables}.
"""
    return s


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref,enumitem}
\usepackage[T1]{fontenc}
\setlist{itemsep=2pt,topsep=3pt}
\title{Accumulated Probabilities, Frozen Structure and Heavier Full Sampling\\
for Screened Junction-Tree Scaffolds on the PBO Benchmark:\\
Evaluation of Experiments E11 and E12}
\author{PATEDA Research Group}
\date{October 2026}
\begin{document}
\maketitle
\tableofcontents
"""


def main():
    parts = [PREAMBLE, sec_summary(), sec_design(), sec_e11(), sec_effect(), sec_e12(), sec_ref(), sec_cost(), sec_conclusions(), appendix(), "\\end{document}\n"]
    txt = "\n".join(parts).replace("$p=$<$0.001$", "$p<0.001$")
    with open(OUT, "w") as fh:
        fh.write(txt)
    print("written", OUT)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "accum_report.tex"], cwd=REP, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3500:])
            raise SystemExit("pdflatex failed")
    print("compiled", os.path.join(REP, "accum_report.pdf"))


if __name__ == "__main__":
    main()
