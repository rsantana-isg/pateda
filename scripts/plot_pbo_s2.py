"""
plot_pbo_s2.py -- figures of the E15 (screening / model-learning factorial) report (reads results/pbo_s2_report/tables).
PDF, no titles, large fonts.   Usage: python3 scripts/plot_pbo_s2.py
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
REP = os.path.join(_ROOT, "results", "pbo_s2_report")
TAB, FIG = os.path.join(REP, "tables"), os.path.join(REP, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "legend.fontsize": 11, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
ORDER = ["PROBE", "DIR", "SG", "Null-G", "Null-K", "G-test-G", "G-test-K", "MinLink-G", "MinLink-K"]
SCREENED = ["Null-G", "Null-K", "G-test-G", "G-test-K", "MinLink-G", "MinLink-K"]
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
LCOL = {"PROBE": "#555555", "DIR": "#1b9e77", "SG": "#7570b3", "screened": "#d95f02", "P3": "#e7298a", "LT-GOMEA": "#a6761d"}


def lcolor(l):
    return LCOL["PROBE"] if l == "PROBE" else LCOL["DIR"] if l == "DIR" else LCOL["SG"] if l == "SG" else LCOL["screened"]


def fig_grid():
    g = T("s2_grid", index_col=0).loc[ORDER]
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    im = ax.imshow(g.values, aspect="auto", cmap="viridis", vmin=0.74, vmax=0.87)
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            ax.text(j, i, f"{g.values[i, j]:.3f}", ha="center", va="center", fontsize=11, color="white" if g.values[i, j] < 0.80 else "black")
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
    t = t[t.cfg != "PROBE R-"].sort_values("diff_anchor")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8.5, 10.5))
    ax.errorbar(t["diff_anchor"], y, xerr=[t["diff_anchor"] - t["lo"], t["hi"] - t["diff_anchor"]], fmt="none", ecolor="#999", capsize=2)
    ax.scatter(t["diff_anchor"], y, c=[lcolor(l) for l in t["lrn"]], s=40, zorder=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(t["cfg"], fontsize=10)
    ax.set_xlabel("success change over the S1 best (PROBE R$-$), function level")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_configs.pdf"))
    plt.close(fig)


def fig_effects():
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, name, xl in ((axs[0], "s2_init_effects", "archive $-$ random initialisation"),
                         (axs[1], "s2_prob_effects", "accumulated $-$ current probabilities")):
        t = T(name)
        t = t[t.scope.isin(ORDER + ["screened", "controls (DIR, SG)"])]
        scopes = ["screened", "controls (DIR, SG)"] + ORDER
        t = t.set_index("scope").loc[scopes].reset_index()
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


def fig_regime_learners():
    r = T("s2_learner_regime")
    sel = ["PROBE", "DIR", "SG"]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    w = 0.2
    series = [(l, LCOL[l], r[r.learner == l]) for l in sel]
    scr = r[r.learner.isin(SCREENED)].groupby(["dimension", "pop_mult"])["succ"].mean().reset_index()
    for k, (lab, col, h) in enumerate(series):
        v = [h[(h.dimension == d) & (h.pop_mult == p)]["succ"].iloc[0] for d, p in REGS]
        ax.bar(np.arange(6) + (k - 1.5) * w, v, w, color=col, label=lab)
    v = [scr[(scr.dimension == d) & (scr.pop_mult == p)]["succ"].iloc[0] for d, p in REGS]
    ax.bar(np.arange(6) + 1.5 * w, v, w, color=LCOL["screened"], label="screened (6 learners)")
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"n={d}, pop {p}n" for d, p in REGS], rotation=12)
    ax.set_ylabel("success (marginal over init and probabilities)")
    ax.set_ylim(0.4, 1.02)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_learner_regime.pdf"))
    plt.close(fig)


def fig_regime_refs():
    r = T("ref_regime", index_col=0)
    names = list(r.index)
    best = [n for n in names if n.startswith("best E15")][0]
    bscr = [n for n in names if n.startswith("best screened")][0]
    cols = [("S1 best (PROBE R-)", "S1 best (PROBE R$-$)", LCOL["PROBE"]), (best, best.replace("best E15", "best E15").replace("-", "$-$"), LCOL["SG"]),
            (bscr, bscr.replace("-", "$-$"), LCOL["screened"]), ("P3", "P3", LCOL["P3"]), ("LT-GOMEA", "LT-GOMEA", LCOL["LT-GOMEA"]),
            ("prev JT best (active_probe_dyn, S1)", "earlier JT best", "#8da0cb")]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    w = 0.13
    for k, (n, lab, color) in enumerate(cols):
        ax.bar(np.arange(6) + (k - 2.5) * w, r.loc[n].values.astype(float), w, color=color, label=lab)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"n={d}, pop {p}n" for d, p in REGS], rotation=12)
    ax.set_ylabel("success rate (mean over 25 functions)")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_regime_refs.pdf"))
    plt.close(fig)


def fig_per_function():
    pf = T("s2_per_function", index_col=0)
    ref = T("ref_per_function", index_col=0)
    M = pd.DataFrame({l: pf[l] for l in ["PROBE", "DIR", "SG"]})
    M["screened"] = pf[SCREENED].mean(axis=1)
    M["P3"] = ref["P3"]
    M["LT-GOMEA"] = ref["LT-GOMEA"]
    fig, ax = plt.subplots(figsize=(8, 9))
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


def fig_anytime():
    e = T("s2_efficiency")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    sty = {"PROBE R-": ("S1 best (PROBE R$-$)", LCOL["PROBE"], "-"), "SG R-": ("SG R$-$", LCOL["SG"], "-"), "DIR R-": ("DIR R$-$", LCOL["DIR"], "-"),
           "G-test-G R+": ("G-test-G R+", LCOL["screened"], "-"), "SG A-": ("SG A$-$", LCOL["SG"], ":"),
           "P3": ("P3", LCOL["P3"], "--"), "LT-GOMEA": ("LT-GOMEA", LCOL["LT-GOMEA"], "--")}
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
    ls = [l for l in ORDER if l != "PROBE"]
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


def main():
    for f in (fig_grid, fig_configs, fig_effects, fig_regime_learners, fig_regime_refs, fig_per_function, fig_anytime, fig_edges):
        f()
        print("done", f.__name__)


if __name__ == "__main__":
    main()
