"""
plot_pbo_s1.py -- figures of the S1 factorial report (reads results/pbo_s1_report/tables).
PDF, no titles, large fonts.   Usage: python3 scripts/plot_pbo_s1.py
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
REP = os.path.join(_ROOT, "results", "pbo_s1_report")
TAB, FIG = os.path.join(REP, "tables"), os.path.join(REP, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "legend.fontsize": 11, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
COL = {"base": "#555555", "rtr": "#e7298a", "hyb50": "#66a61e", "hyb50w": "#1b9e77", "best": "#d95f02", "P3": "#7570b3", "LT": "#a6761d",
       "boltz": "#e6ab02", "arch": "#1f78b4", "acc": "#b2182b"}
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]


def fig_heatmap():
    t = T("s1_configs").set_index("cfg")
    rows = [(r, s) for r in ("por", "rtr") for s in ("part", "hyb50", "hyb50w")]
    cols = [(se, i, a) for se in ("trunc", "boltz") for i in ("rand", "arch") for a in ("none", "acc")]
    M = np.full((len(rows), len(cols)), np.nan)
    for i, (r, s) in enumerate(rows):
        for j, (se, ini, a) in enumerate(cols):
            m = t[(t.replacement == r) & (t.sampling == s) & (t.selection == se) & (t.init == ini) & (t.probabilities == a)]
            M[i, j] = m["succ"].iloc[0]
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=0.62, vmax=0.84)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=10, color="white" if M[i, j] < 0.74 else "black")
    ax.add_patch(plt.Rectangle((-0.5, -0.5), 1, 1, fill=False, ec="red", lw=2.5))               # baseline
    bi, bj = np.unravel_index(np.nanargmax(M), M.shape)
    ax.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, ec="white", lw=2.5, ls="--"))   # best
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{'RTR' if r == 'rtr' else 'POR'} + {s}" for r, s in rows])
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{'Boltz' if se == 'boltz' else 'trunc'}\n{'arch' if i == 'arch' else 'rand'}\n{'acc' if a == 'acc' else '-'}" for se, i, a in cols], fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="success rate")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_factorial_heatmap.pdf"))
    plt.close(fig)


def forest(ax, df, labels, colors=None):
    y = np.arange(len(df))[::-1]
    ax.errorbar(df["diff"], y, xerr=[df["diff"] - df["lo"], df["hi"] - df["diff"]], fmt="none", ecolor="#999", capsize=3)
    ax.scatter(df["diff"], y, c=colors or "k", s=50, zorder=3)
    for yi, ph in zip(y, df["p_holm"]):
        if ph < 0.05:
            ax.plot(max(df["hi"].max(), 0) + 0.012, yi, "*", color="red", ms=9)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)


def fig_main_effects():
    m = T("s1_main_effects")
    lab = [f"{r.factor}: {r.level} $-$ {r.versus}" for r in m.itertuples()]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    forest(ax, m, lab)
    ax.set_xlabel("marginal success difference over the full factorial")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_main_effects.pdf"))
    plt.close(fig)


def fig_interaction():
    c = T("s1_conditional_effects")
    sw = T("s1_sampling_within_replacement")
    t = T("s1_configs")
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    # (a) interaction plot: success by sampling for POR and RTR (marginal over selection, init, probabilities)
    for rep, color, mk in (("por", "#555555", "o"), ("rtr", "#e7298a", "s")):
        y = [t[(t.replacement == rep) & (t.sampling == s)]["succ"].mean() for s in ("part", "hyb50", "hyb50w")]
        axs[0].plot(range(3), y, "-" + mk, color=color, lw=2.5, ms=9, label="parent-offspring" if rep == "por" else "restricted tournament")
    axs[0].set_xticks(range(3))
    axs[0].set_xticklabels(["partial only", "hybrid 50%\n(random slots)", "hybrid 50%\n(worst slots)"])
    axs[0].set_ylabel("success (mean of 8 configs)")
    axs[0].legend(frameon=False)
    # (b) effect of every factor within each sampling level
    sub = c.copy()
    sub["lab"] = sub["factor"] + ": " + sub["level"]
    facs = list(dict.fromkeys(sub["lab"]))
    x = np.arange(len(facs))
    w = 0.26
    for k, (s, color) in enumerate((("part", "#999999"), ("hyb50", "#66a61e"), ("hyb50w", "#1b9e77"))):
        h = sub[sub["within_sampling"] == s].set_index("lab").loc[facs]
        axs[1].bar(x + (k - 1) * w, h["diff"], w, yerr=[h["diff"] - h["lo"], h["hi"] - h["diff"]], color=color, ecolor="#555", capsize=2,
                   label={"part": "partial only", "hyb50": "hybrid (random)", "hyb50w": "hybrid (worst)"}[s])
    axs[1].axhline(0, color="k", lw=0.8)
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(facs, rotation=20, ha="right")
    axs[1].set_ylabel("effect of the change within the sampling level")
    axs[1].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_interaction.pdf"))
    plt.close(fig)


def fig_single_regime():
    r = T("s1_single_changes_regime")
    ch = ["rtr", "hyb50", "hyb50w", "boltz", "arch", "acc"]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    w = 0.13
    for k, c in enumerate(ch):
        v = [r[(r.change == c) & (r.dimension == d) & (r.pop_mult == p)]["diff"].iloc[0] for d, p in REGS]
        ax.bar(np.arange(6) + (k - 2.5) * w, v, w, color=COL[c], label=c)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"n={d}, pop {p}n" for d, p in REGS], rotation=12)
    ax.set_ylabel("success change over the baseline")
    ax.legend(ncol=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_single_regime.pdf"))
    plt.close(fig)


def fig_regime_refs():
    r = T("ref_regime", index_col=0)
    names = list(r.index)
    best = [n for n in names if n.startswith("best S1")][0]
    cols = [("S1 baseline", "S1 baseline (= prev JT best)", COL["base"]), (best, best.replace("best S1 variant ", "best S1 variant "), COL["best"]),
            ("P3", "P3", COL["P3"]), ("LT-GOMEA", "LT-GOMEA", COL["LT"]), ("E9 best (direct B)", "E9 best", "#8da0cb"), ("E11 best (G-test-G A)", "E11 best", "#fc8d62")]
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
    pf = T("s1_per_function", index_col=0)
    ref = T("ref_per_function", index_col=0)
    M = pd.DataFrame({"baseline": pf["base"], "rtr": pf["rtr"], "hyb50w": pf["hyb50w"], "rtr+hyb50w": pf["rtr+hyb50w"], "boltz": pf["boltz"],
                      "arch": pf["arch"], "acc": pf["acc"], "P3": ref["P3"], "LT-GOMEA": ref["LT-GOMEA"]})
    fig, ax = plt.subplots(figsize=(10.5, 9))
    im = ax.imshow(M.values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels(M.columns, rotation=40, ha="right")
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels([f"f{i} {FN_NAMES[i]}" for i in M.index], fontsize=11)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v < 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="success rate")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_per_function.pdf"))
    plt.close(fig)


def fig_anytime():
    e = T("s1_efficiency")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    sty = {"base": ("baseline", COL["base"], "-"), "rtr": ("rtr", COL["rtr"], "-"), "hyb50w": ("hyb50w", COL["hyb50w"], "-"),
           "rtr+hyb50w": ("rtr+hyb50w", COL["best"], "-"), "P3": ("P3", COL["P3"], "--"), "LT-GOMEA": ("LT-GOMEA", COL["LT"], "--")}
    for ax, dim in zip(axs, (16, 64, 100)):
        for c, (lab, color, ls) in sty.items():
            h = e[(e.cfg == c) & (e.dimension == dim)]
            ax.plot(BUDGETS, [h[f"s@{b}"].mean() for b in BUDGETS], ls, color=color, lw=2.2, label=lab)
        ax.set_xscale("log")
        ax.set_xlabel(f"evaluations (n={dim})")
    axs[0].set_ylabel("success rate")
    h, l = axs[2].get_legend_handles_labels()
    fig.legend(h, l, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.1), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_anytime.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_dynamics():
    g = T("dynamics_by_factor")
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6))
    lab = [f"{r.factor[:4]}: {r.level}" for r in g.itertuples()]
    x = np.arange(len(g))
    axs[0].bar(x, g["frac_gens_to_best"], color="#8da0cb")
    axs[0].set_ylabel("fraction of the run until the final best is reached")
    axs[1].bar(x - 0.2, g["acc_partial"], 0.4, color="#fc8d62", label="partial rows")
    axs[1].bar(x + 0.2, g["acc_full"].fillna(0), 0.4, color="#66c2a5", label="full rows")
    axs[1].set_ylabel("acceptance of offspring (replace their parent)")
    axs[1].legend(frameon=False)
    for ax in axs:
        ax.set_xticks(x)
        ax.set_xticklabels(lab, rotation=55, ha="right", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_dynamics.pdf"))
    plt.close(fig)


def main():
    for f in (fig_heatmap, fig_main_effects, fig_interaction, fig_single_regime, fig_regime_refs, fig_per_function, fig_anytime, fig_dynamics):
        f()
        print("done", f.__name__)


if __name__ == "__main__":
    main()
