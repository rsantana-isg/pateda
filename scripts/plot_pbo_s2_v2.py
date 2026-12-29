"""
plot_pbo_s2_v2.py -- figures of the E15 second-round report (reads results/pbo_s2_v2_report/tables).  PDF, no titles, large fonts.
Usage: python3 scripts/plot_pbo_s2_v2.py     (after scripts/analyze_pbo_s2_v2.py)
"""
from __future__ import annotations

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pbo_screened_data import BUDGETS, FN_NAMES

warnings.filterwarnings("ignore")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(_ROOT, "results", "pbo_s2_v2_report")
TAB, FIG = os.path.join(REP, "tables"), os.path.join(REP, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "legend.fontsize": 11, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
SCREENED = ["Null-G", "Null-K", "G-test-G", "G-test-K", "MinLink-G", "MinLink-K"]
APV = {"APsoft": ["APsoft-G", "APsoft-K"], "APmargin": ["APmargin-G", "APmargin-K"], "APknn": ["APknn-G", "APknn-K"]}
APS = [l for v in APV.values() for l in v]
ORDER = ["PROBE", "DIR", "SG"] + SCREENED + APS
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
COL = {"PROBE": "#555555", "DIR": "#1b9e77", "SG": "#7570b3", "screened": "#d95f02", "APsoft": "#e6ab02", "APmargin": "#a6cee3",
       "APknn": "#1f78b4", "P3": "#e7298a", "LT-GOMEA": "#a6761d", "AP": "#1f78b4"}


def lcolor(l):
    for k in ("PROBE", "DIR", "SG", "APsoft", "APmargin", "APknn"):
        if l.startswith(k) and (k not in ("DIR", "SG", "PROBE") or l == k):
            return COL[k]
    return COL["screened"]


def fig_grid():
    g = T("s2_grid", index_col=0).loc[ORDER]
    fig, ax = plt.subplots(figsize=(8.5, 8))
    im = ax.imshow(g.values, aspect="auto", cmap="viridis", vmin=0.74, vmax=0.87)
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            ax.text(j, i, f"{g.values[i, j]:.3f}", ha="center", va="center", fontsize=10, color="white" if g.values[i, j] < 0.80 else "black")
    ax.add_patch(plt.Rectangle((-0.5, -0.5), 1, 1, fill=False, ec="red", lw=2.5))
    ax.set_yticks(range(len(g)))
    ax.set_yticklabels(g.index)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["random\ncurrent", "random\naccumulated", "archive\ncurrent", "archive\naccumulated"])
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="success rate")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_grid.pdf"))
    plt.close(fig)


def fig_configs():
    t = T("s2_configs")
    keep = t[t.cfg != "PROBE R-"].sort_values("diff_anchor")
    y = np.arange(len(keep))
    fig, ax = plt.subplots(figsize=(8.5, 15))
    ax.errorbar(keep["diff_anchor"], y, xerr=[keep["diff_anchor"] - keep["lo"], keep["hi"] - keep["diff_anchor"]], fmt="none", ecolor="#999", capsize=2)
    ax.scatter(keep["diff_anchor"], y, c=[lcolor(l) for l in keep["lrn"]], s=40, zorder=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(keep["cfg"], fontsize=9)
    ax.set_xlabel("success change over the baseline (PROBE R$-$), function level")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_configs.pdf"))
    plt.close(fig)


def fig_effects():
    fig, axs = plt.subplots(1, 2, figsize=(13, 7), sharey=True)
    scopes = ["screened", "AP", "controls (DIR, SG)"] + ORDER
    for ax, name, xl in ((axs[0], "s2_init_effects", "archive $-$ random initialisation"),
                         (axs[1], "s2_prob_effects", "accumulated $-$ current probabilities")):
        t = T(name).set_index("scope").loc[scopes].reset_index()
        y = np.arange(len(t))[::-1]
        ax.errorbar(t["diff"], y, xerr=[t["diff"] - t["lo"], t["hi"] - t["diff"]], fmt="none", ecolor="#999", capsize=3)
        ax.scatter(t["diff"], y, c=[lcolor(s) if s in ORDER else "#000000" for s in t["scope"]], s=50, zorder=3)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(t["scope"].str.replace("controls (DIR, SG)", "controls", regex=False))
        ax.set_xlabel(xl)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_effects.pdf"))
    plt.close(fig)


def fig_learner_regime():
    r = T("s2_learner_regime")
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    series = [("PROBE", ["PROBE"]), ("DIR", ["DIR"]), ("SG", ["SG"]), ("screened", SCREENED), ("APsoft", APV["APsoft"]), ("APmargin", APV["APmargin"]), ("APknn", APV["APknn"])]
    w = 0.12
    for k, (lab, ls) in enumerate(series):
        v = [r[r.learner.isin(ls) & (r.dimension == d) & (r.pop_mult == p)]["succ"].mean() for d, p in REGS]
        ax.bar(np.arange(6) + (k - 3) * w, v, w, color=COL[lab], label="classical screened (6)" if lab == "screened" else lab)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"n={d}, pop {p}n" for d, p in REGS], rotation=12)
    ax.set_ylabel("success (marginal over init and probabilities)")
    ax.set_ylim(0.4, 1.02)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_learner_regime.pdf"))
    plt.close(fig)


def fig_regime_refs():
    r = T("ref_regime", index_col=0)
    nm = {k: [n for n in r.index if n.startswith(k)][0] for k in ("best E15 (", "best AP", "best screened")}
    cols = [("S1 best (PROBE R-)", "S1 best (PROBE R$-$)", COL["PROBE"]), (nm["best E15 ("], nm["best E15 ("].replace("-", "$-$"), COL["SG"]),
            (nm["best screened"], nm["best screened"], COL["screened"]), (nm["best AP"], nm["best AP"].replace("-K", "-K").replace(" R-", " R$-$"), COL["APknn"]),
            ("P3", "P3", COL["P3"]), ("LT-GOMEA", "LT-GOMEA", COL["LT-GOMEA"]), ("prev JT best (active_probe_dyn, S1)", "earlier JT best", "#8da0cb")]
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    w = 0.12
    for k, (n, lab, color) in enumerate(cols):
        ax.bar(np.arange(6) + (k - 3) * w, r.loc[n].values.astype(float), w, color=color, label=lab)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"n={d}, pop {p}n" for d, p in REGS], rotation=12)
    ax.set_ylabel("success rate (mean over 25 functions)")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.27), fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_regime_refs.pdf"))
    plt.close(fig)


def fig_per_function():
    pf = T("s2_per_function", index_col=0)
    ref = T("ref_per_function", index_col=0)
    M = pd.DataFrame({l: pf[l] for l in ["PROBE", "DIR", "SG"]})
    M["screened"] = pf[SCREENED].mean(axis=1)
    for k, v in APV.items():
        M[k] = pf[v].mean(axis=1)
    M["P3"] = ref["P3"]
    M["LT-GOMEA"] = ref["LT-GOMEA"]
    fig, ax = plt.subplots(figsize=(9, 9))
    im = ax.imshow(M.values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels(M.columns, rotation=40, ha="right")
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels([f"f{i} {FN_NAMES[i]}" for i in M.index], fontsize=11)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v < 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="success rate")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_per_function.pdf"))
    plt.close(fig)


def best_of(v):
    t = T("s2_configs")
    return t[t.lrn.isin(v)].sort_values("succ", ascending=False).cfg.iloc[0]


def fig_anytime():
    e = T("s2_efficiency")
    sty = {"PROBE R-": ("S1 best (PROBE R$-$)", COL["PROBE"], "-"), "SG R-": ("SG R$-$", COL["SG"], "-"),
           "P3": ("P3", COL["P3"], "--"), "LT-GOMEA": ("LT-GOMEA", COL["LT-GOMEA"], "--")}
    for k, v in APV.items():
        c = best_of(v)
        sty[c] = (c.replace(" R-", " R$-$").replace(" A-", " A$-$"), COL[k], "-")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, dim in zip(axs, (16, 64, 100)):
        for c, (lab, color, ls) in sty.items():
            h = e[(e.cfg == c) & (e.dimension == dim)]
            ax.plot(BUDGETS, [h[f"s@{b}"].mean() for b in BUDGETS], ls, color=color, lw=2.2, label=lab)
        ax.set_xscale("log")
        ax.set_xlabel(f"evaluations (n={dim})")
    axs[0].set_ylabel("success rate")
    h, l = axs[2].get_legend_handles_labels()
    fig.legend(h, l, ncol=7, loc="upper center", bbox_to_anchor=(0.5, 1.1), frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_anytime.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_edges():
    g = T("dynamics_by_learner_dim")
    ls = ["DIR", "SG", "G-test-G", "Null-G", "MinLink-G"] + ["APsoft-G", "APmargin-G", "APknn-G"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, dim in zip(axs, (16, 64, 100)):
        h = g[g.dimension == dim].set_index("lrn").loc[ls]
        x = np.arange(len(ls))
        ax.bar(x - 0.2, h["edges_per_var_first"], 0.4, color="#66c2a5", label="first generation")
        ax.bar(x + 0.2, h["edges_per_var_last"], 0.4, color="#8da0cb", label="last generation")
        ax.set_xticks(x)
        ax.set_xticklabels(ls, rotation=55, ha="right", fontsize=11)
        ax.set_xlabel(f"n={dim}")
    axs[0].set_ylabel("scaffold edges per variable")
    axs[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_edges.pdf"))
    plt.close(fig)


def fig_v1v2():
    d = T("v1_vs_v2_configs")
    r = T("v1_vs_v2_regime")
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axs[0]
    lo, hi = min(d.succ_v1.min(), d.succ_v2.min()) - 0.01, max(d.succ_v1.max(), d.succ_v2.max()) + 0.01
    ax.plot([lo, hi], [lo, hi], color="k", lw=0.8)
    ax.scatter(d.succ_v1, d.succ_v2, c=[lcolor(l) for l in d.lrn], s=36)
    b = d[d.cfg == "PROBE R-"].iloc[0]
    ax.scatter([b.succ_v1], [b.succ_v2], facecolors="none", edgecolors="red", s=140, lw=2)
    ax.set_xlabel("first round (v1)")
    ax.set_ylabel("second round (v2)")
    ax = axs[1]
    labs = [f"n={dm}, {pm}n" for dm, pm in zip(r.dimension, r.pop_mult)]
    x = np.arange(len(r))
    ax.bar(x - 0.2, r.base_v1, 0.4, color="#999999", label="baseline v1")
    ax.bar(x + 0.2, r.base_v2, 0.4, color="#555555", label="baseline v2")
    ax.set_xticks(x)
    ax.set_xticklabels(labs, rotation=20)
    ax.set_ylabel("success rate")
    ax.set_ylim(0.4, 1.02)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_v1v2.pdf"))
    plt.close(fig)


def fig_regime_functions():
    """one heatmap per regime (n, population): function x approach; learners marginal over initialisation and probabilities
    (mean of their four configurations, 20 runs per cell), P3 and LT-GOMEA (5 runs per cell)."""
    cells = T("s2_cells", index_col=[0, 1, 2])
    ref = T("ref_cells", index_col=[0, 1, 2])
    cols = ORDER + ["P3", "LT-GOMEA"]
    for d, p in REGS:
        c = cells.xs((d, p), level=("dimension", "pop_mult"))
        r = ref.xs((d, p), level=("dimension", "pop_mult"))
        M = pd.DataFrame({l: c[[k for k in c.columns if k.rsplit(" ", 1)[0] == l]].mean(axis=1) for l in ORDER})
        M["P3"], M["LT-GOMEA"] = r["P3"], r["LT-GOMEA"]
        M = M[cols]
        fig, ax = plt.subplots(figsize=(11.5, 9))
        im = ax.imshow(M.values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(M.shape[1]))
        ax.set_xticklabels(M.columns, rotation=45, ha="right")
        for x in (2.5, 8.5, 14.5):
            ax.axvline(x, color="white", lw=2.5)
        ax.set_yticks(range(M.shape[0]))
        ax.set_yticklabels([f"f{i} {FN_NAMES[i]}" for i in M.index], fontsize=10)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v < 0.6 else "black")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="success rate")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"fig_regime_{d}_{p}.pdf"))
        plt.close(fig)


def main():
    for f in (fig_regime_functions, fig_v1v2, fig_grid, fig_configs, fig_effects, fig_learner_regime, fig_regime_refs, fig_per_function, fig_anytime, fig_edges):
        f()
        print("done", f.__name__)


if __name__ == "__main__":
    main()
