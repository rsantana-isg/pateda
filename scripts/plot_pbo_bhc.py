"""
plot_pbo_bhc.py -- figures of the E16 (BHC) report (reads results/pbo_bhc_report/tables).  PDF, no titles, large fonts.
Usage: python3 scripts/plot_pbo_bhc.py     (after scripts/analyze_pbo_bhc.py)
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
REP = os.environ.get("PBO_BHC_REP", os.path.join(_ROOT, "results", "pbo_bhc_report"))
REP = REP if os.path.isabs(REP) else os.path.join(_ROOT, REP)   # second round: PBO_BHC_REP=results/pbo_bhc_v2_report_t0
TAB, FIG = os.path.join(REP, "tables"), os.path.join(REP, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "legend.fontsize": 11, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
SHARES = ["uni", "fit", "ifit", "prob", "iprob", "rd", "hd", "ihd"]
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
COL = {"baseline": "#555555", "SG R-": "#7570b3", "A": "#d95f02", "B": "#1b9e77", "best": "#1f78b4", "P3": "#e7298a", "LT-GOMEA": "#a6761d", "prev": "#8da0cb"}


def fig_grid():
    g = T("bhc_grid", index_col=0).loc[SHARES].T
    base = T("bhc_configs").set_index("cfg").loc["baseline", "succ"]
    fig, ax = plt.subplots(figsize=(9.5, 3.2))
    im = ax.imshow(g.values, aspect="auto", cmap="viridis", vmin=0.6, vmax=base)
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            ax.text(j, i, f"{g.values[i, j]:.3f}", ha="center", va="center", fontsize=11, color="white" if g.values[i, j] < 0.68 else "black")
    ax.set_yticks(range(2))
    ax.set_yticklabels(["A (BHC, then RTR)", "B (RTR, then BHC)"])
    ax.set_xticks(range(len(SHARES)))
    ax.set_xticklabels(SHARES)
    ax.set_xlabel("budget-sharing rule")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label=f"success (baseline {base:.3f})")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_grid.pdf"))
    plt.close(fig)


def fig_configs():
    t = T("bhc_configs").sort_values("diff_base")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8.5, 8))
    ax.errorbar(t["diff_base"], y, xerr=[t["diff_base"] - t["lo"], t["hi"] - t["diff_base"]], fmt="none", ecolor="#999", capsize=2)
    ax.scatter(t["diff_base"], y, c=[COL.get(m, COL.get(c, "#555")) if m in ("A", "B") else COL.get(c, "#555") for m, c in zip(t["method"], t["cfg"])], s=40, zorder=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(t["cfg"], fontsize=11)
    ax.set_xlabel("success change over the baseline (rtr+hyb50w), function level")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_configs.pdf"))
    plt.close(fig)


def fig_share():
    t = T("bhc_share_vs_uni")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, m in zip(axs, ("A", "B")):
        h = t[t.scope == m].set_index("share").loc[SHARES[1:]]
        x = np.arange(len(h))
        ax.errorbar(x, h["diff"], yerr=[h["diff"] - h["lo"], h["hi"] - h["diff"]], fmt="none", ecolor="#999", capsize=3)
        ax.scatter(x, h["diff"], color=COL[m], s=55, zorder=3)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(h.index)
        ax.set_xlabel(f"budget-sharing rule (method {m})")
    axs[0].set_ylabel("success change over uniform sharing")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_share.pdf"))
    plt.close(fig)


def fig_regime():
    r = T("ref_regime", index_col=0)
    nm = T("ref_names").iloc[0]
    A = T("bhc_method_regime")
    rows = [("baseline", r.loc["baseline"].values.astype(float), COL["baseline"], "baseline (rtr+hyb50w)"),
            ("SG R-", r.loc["SG R-"].values.astype(float), COL["SG R-"], "SG R$-$")]
    for m in ("A", "B"):
        h = A[A.method == m]
        rows.append((m, np.array([h[(h.dimension == d) & (h.pop_mult == p)]["succ"].iloc[0] for d, p in REGS]), COL[m], f"method {m} (mean of 8 rules)"))
    rows.append(("best", r.loc[nm["best"]].values.astype(float), COL["best"], f"best BHC ({nm['best']})"))
    rows += [("P3", r.loc["P3"].values.astype(float), COL["P3"], "P3"), ("LT-GOMEA", r.loc["LT-GOMEA"].values.astype(float), COL["LT-GOMEA"], "LT-GOMEA")]
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    w = 0.115
    for k, (_, v, c, lab) in enumerate(rows):
        ax.bar(np.arange(6) + (k - 3) * w, v, w, color=c, label=lab)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"n={d}, pop {p}n" for d, p in REGS], rotation=12)
    ax.set_ylabel("success rate (mean over 25 functions)")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.28), fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_regime.pdf"))
    plt.close(fig)


def fig_per_function():
    pf = T("bhc_per_function", index_col=0)
    ref = T("ref_per_function", index_col=0)
    M = pd.DataFrame({"baseline": pf["baseline"], "SG R-": pf["SG R-"], "A": pf["A (mean of 8)"], "B": pf["B (mean of 8)"], "best overall": pf["best"], "P3": ref["P3"], "LT-GOMEA": ref["LT-GOMEA"]})
    fig, ax = plt.subplots(figsize=(8.5, 9))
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


def fig_per_function_method():
    """one heatmap per method: functions x 8 budget-sharing rules (function-level success, mean over the six regimes)."""
    F = T("bhc_per_function_all", index_col=0)
    ref = T("ref_per_function", index_col=0)
    for m in ("A", "B"):
        M = pd.DataFrame({s_: F[f"{m}-{s_}"] for s_ in SHARES})
        M["baseline"] = ref["baseline"]
        fig, ax = plt.subplots(figsize=(8.5, 9))
        im = ax.imshow(M.values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(M.shape[1]))
        ax.set_xticklabels(M.columns, rotation=40, ha="right")
        ax.axvline(len(SHARES) - 0.5, color="white", lw=3)
        ax.set_yticks(range(M.shape[0]))
        ax.set_yticklabels([f"f{i} {FN_NAMES[i]}" for i in M.index], fontsize=11)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v < 0.6 else "black")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="success rate")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"fig_per_function_{m}.pdf"))
        plt.close(fig)


def fig_anytime():
    e = T("bhc_efficiency")
    nm = T("ref_names").iloc[0]
    sty = {"baseline": ("baseline", COL["baseline"], "-"), nm["best"]: (nm["best"], COL["best"], "-"), "B-uni": ("B-uni", COL["B"], ":"), "A-uni": ("A-uni", COL["A"], "-"),
           nm["worst"]: (nm["worst"], COL["A"], ":"), "P3": ("P3", COL["P3"], "--"), "LT-GOMEA": ("LT-GOMEA", COL["LT-GOMEA"], "--")}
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


def fig_dynamics():
    g = T("dynamics_by_method_dim")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    x = np.arange(3)
    for k, m in enumerate(("A", "B")):
        h = g[g.method == m].set_index("dimension").loc[[16, 64, 100]]
        axs[0].bar(x + (k - 0.5) * 0.35, h["accept_rate"], 0.3, color=COL[m], label=f"method {m}")
        axs[1].bar(x + (k - 0.5) * 0.35, h["insert_frac"], 0.3, color=COL[m], label=f"method {m}")
    for ax, yl in zip(axs, ("accepted BHC moves per BHC evaluation", "fraction of offspring that enter the population")):
        ax.set_xticks(x)
        ax.set_xticklabels(["n=16", "n=64", "n=100"])
        ax.set_ylabel(yl)
    axs[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_dynamics.pdf"))
    plt.close(fig)


def main():
    for f in (fig_grid, fig_configs, fig_share, fig_regime, fig_per_function, fig_per_function_method, fig_anytime, fig_dynamics):
        f()
        print("done", f.__name__)


if __name__ == "__main__":
    main()
