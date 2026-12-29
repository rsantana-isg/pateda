"""
plot_pbo_accum_compare.py -- figures comparing the accumulate-then-freeze study (E11/E12) with E9/E10.
Reads results/pbo_accum_report/tables/cmp_*.csv; writes figures/fig_cmp_*.pdf (no titles, large fonts).

Usage: PBO_ACCUM=1 python3 scripts/plot_pbo_accum_compare.py
"""
from __future__ import annotations

import os
import warnings

os.environ.setdefault("PBO_ACCUM", "1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pbo_screened_data import BUDGETS, FIG, FN_CLASS, FN_NAMES, TAB

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "legend.fontsize": 11, "xtick.labelsize": 12,
                     "ytick.labelsize": 12, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
C9, C11 = "#8da0cb", "#d95f02"
GROUPS = [("DIR (A,B)", "direct"), ("SG (A,B)", "sparse_gtest"), ("all screened", "screened / AP (24)")]


def fig_regime():
    r = T("cmp_regime_groups")
    regs = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    w = 0.13
    for gi, (g, lab) in enumerate(GROUPS):
        for si, (col, color, hatch) in enumerate((("e9", C9, ""), ("e11", C11, "//"))):
            v = [r[(r.group == g) & (r.dimension == d) & (r.pop_mult == p)][col].iloc[0] for d, p in regs]
            ax.bar(np.arange(6) + (gi * 2 + si) * w, v, w, color=color, alpha=1 - 0.25 * gi, hatch=hatch, edgecolor="white",
                   label=f"{lab}, {'E9' if col == 'e9' else 'E11'}")
    ax.set_xticks(np.arange(6) + 2.5 * w)
    ax.set_xticklabels([f"n={d}, pop {p}n" for d, p in regs], rotation=15)
    ax.set_ylabel("success rate (mean over 25 functions)")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.30), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_cmp_regime.pdf"))
    plt.close(fig)


def fig_learners():
    t = T("cmp_learners").sort_values("diff")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8.5, 9))
    col = ["#1b9e77" if l.startswith("DIR") else "#7570b3" if l.startswith("SG") else "#d95f02" for l in t["label"]]
    ax.errorbar(t["diff"], y, xerr=[t["diff"] - t["lo"], t["hi"] - t["diff"]], fmt="none", ecolor="#999", capsize=2)
    ax.scatter(t["diff"], y, c=col, s=40, zorder=3)
    for yi, (ph, hi) in enumerate(zip(t["p_holm"], t["hi"])):
        if ph < 0.05:
            ax.plot(max(t["hi"].max(), 0) + 0.015, yi, "*", color="red", ms=8)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(t["label"], fontsize=10)
    ax.set_xlabel("success change E11 $-$ E9 (function level)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_cmp_learners.pdf"))
    plt.close(fig)


def fig_function():
    t = T("cmp_per_function")
    fig, ax = plt.subplots(figsize=(13, 4.8))
    x = np.arange(len(t))
    w = 0.27
    ax.bar(x - w, t["DIR (A,B) diff"], w, color="#1b9e77", label="direct")
    ax.bar(x, t["SG (A,B) diff"], w, color="#7570b3", label="sparse_gtest")
    ax.bar(x + w, t["all screened diff"], w, color="#d95f02", label="screened / AP")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"f{i}" for i in t["function_id"]], rotation=0, fontsize=10)
    ax.set_ylabel("success change E11 $-$ E9")
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_cmp_function.pdf"))
    plt.close(fig)


def fig_ablation():
    t = T("cmp_ablations").sort_values("e10")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(9.5, 7))
    for yi, (a, b) in enumerate(zip(t["e10"], t["e12"])):
        ax.plot([a, b], [yi, yi], color="#bbb", lw=2, zorder=1)
    ax.scatter(t["e10"], y, color=C9, s=60, label="E10 (10% full rows)", zorder=3)
    ax.scatter(t["e12"], y, color=C11, s=60, label="E12 (50% full rows, accumulate + freeze)", zorder=3)
    ax.set_yticks(y)
    lbl = [v + (" *" if m else "") for v, m in zip(t["variant"], t["rho_matched"])]
    ax.set_yticklabels(lbl, fontsize=11)
    ax.set_xlabel("success, $n=64$, 15 functions")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_cmp_ablation.pdf"))
    plt.close(fig)


def fig_edges():
    g = T("cmp_edges")
    keys = ["DIR A", "SG A", "Null-K A", "G-test-K A", "MinLink-K A", "AP-Soft-K A", "AP-Margin-K A", "AP-kNN-K A"]
    s = g[(g["dimension"] == 64) & g["label"].isin(keys)]
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    for ax, study, title in ((axs[0], "E9", "E9"), (axs[1], "E11", "E11")):
        h = s[s["study"] == study].set_index("label").loc[keys]
        w = 0.27
        ax.bar(np.arange(len(keys)) - w, h["first_per_var"], w, color="#66c2a5", label="first generation")
        ax.bar(np.arange(len(keys)), h["freeze_per_var"], w, color="#fc8d62", label="generation 5 (frozen in E11)")
        ax.bar(np.arange(len(keys)) + w, h["last_per_var"], w, color="#8da0cb", label="last generation")
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([k[:-2] for k in keys], rotation=45, ha="right")
        ax.set_xlabel(f"{title} ($n=64$)")
    axs[0].set_ylabel("scaffold edges per variable")
    axs[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_cmp_edges.pdf"))
    plt.close(fig)


def fig_anytime():
    e = T("cmp_efficiency")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, dim in zip(axs, (16, 64, 100)):
        for g, lab in GROUPS:
            for study, ls, alpha in (("E9", "--", 0.9), ("E11", "-", 1.0)):
                h = e[(e["group"] == g) & (e["study"] == study) & (e["dimension"] == dim)]
                y = [h[f"s@{b}"].mean() for b in BUDGETS]
                col = {"DIR (A,B)": "#1b9e77", "SG (A,B)": "#7570b3", "all screened": "#d95f02"}[g]
                ax.plot(BUDGETS, y, ls, color=col, lw=2, alpha=alpha, label=f"{lab} {study}")
        ax.set_xscale("log")
        ax.set_xlabel(f"evaluations (n={dim})")
    axs[0].set_ylabel("success rate")
    h, l = axs[2].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.14), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_cmp_anytime.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_accept():
    g = T("cmp_edges")
    s = g[g["dimension"].isin([64]) & g["label"].isin(["DIR A", "SG A", "Null-K A", "G-test-K A", "AP-Soft-K A"])]
    labs = ["DIR A", "SG A", "Null-K A", "G-test-K A", "AP-Soft-K A"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, col, yl in ((axs[0], "acc_full", "acceptance of full-sampled rows"), (axs[1], "acc_partial", "acceptance of partial rows")):
        w = 0.2
        for k, (study, late, color) in enumerate((("E9", False, "#8da0cb"), ("E11", False, "#d95f02"), ("E9", True, "#bcc7e4"), ("E11", True, "#f4b183"))):
            h = s[s["study"] == study].set_index("label").loc[labs]
            ax.bar(np.arange(len(labs)) + (k - 1.5) * w, h[col + ("_late" if late else "")], w, color=color,
                   label=f"{study}{', second half' if late else ''}")
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels([l[:-2] for l in labs], rotation=30, ha="right")
        ax.set_ylabel(yl)
    axs[0].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_cmp_accept.pdf"))
    plt.close(fig)


def main():
    for f in (fig_regime, fig_learners, fig_function, fig_ablation, fig_edges, fig_anytime, fig_accept):
        f()
        print("done", f.__name__)


if __name__ == "__main__":
    main()
