"""
plot_pbo_screened.py -- figures of the screened-scaffold PBO report (reads results/pbo_screened_report/tables).
Figures are PDF, without titles (captions go in the LaTeX document), large fonts.

Usage: python3 scripts/plot_pbo_screened.py
"""
from __future__ import annotations

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pbo_screened_data import BEST_SCREENED, FIG, FN_CLASS, FN_NAMES, TAB, boot_mean, tname

warnings.filterwarnings("ignore")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "legend.fontsize": 11, "xtick.labelsize": 12,
                     "ytick.labelsize": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
T = lambda n, **k: pd.read_csv(os.path.join(TAB, tname(n) + ".csv"), **k)
COL = {"DIR": "#1b9e77", "SG": "#7570b3", "scr": "#d95f02", "P3": "#e7298a", "GOMEA": "#66a61e", "prev": "#666666",
       "prev2": "#a6761d", "legacy": "#000000"}


def fig_regime():
    reg = T("ref_equal_cap_regime", index_col=[0, 1])
    cols = [("DIR A", "DIR A", COL["DIR"]), ("DIR B", "DIR B", "#66c2a5"), ("SG A", "SG A", COL["SG"]),
            (BEST_SCREENED, None, COL["scr"]), ("P3", "P3", COL["P3"]), ("LT-GOMEA", "LT-GOMEA", COL["GOMEA"])]
    prev = [c for c in reg.columns if c.startswith("prev JT best")][0]
    cols.append((prev, "prev JT best", COL["prev"]))
    best = T("ref_names").iloc[0]["best_screened"]
    FA = T("ref_equal_cap_per_function", index_col=0)
    cell = T("e9_cells", index_col=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(11, 4.6))
    w = 0.8 / len(cols)
    for j, (c, lab, color) in enumerate(cols):
        lab = lab or f"best screened ({best})"
        v = reg[c].values
        ax.bar(np.arange(len(v)) + j * w, v, w, label=lab, color=color)
    ax.set_xticks(np.arange(6) + 0.4 - w / 2)
    ax.set_xticklabels([f"n={d}, pop {p}n" for d, p in reg.index], rotation=15)
    ax.set_ylabel("success rate (mean over 25 functions)")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_regime.pdf"))
    plt.close(fig)


def fig_per_function():
    FA = T("ref_equal_cap_per_function", index_col=0)
    F9 = T("e9_per_function", index_col=0)
    names = T("ref_names").iloc[0]
    M = pd.DataFrame({"DIR A": F9["DIR A"], "SG A": F9["SG A"], "Null-G A": F9["Null-G A"],
                      "G-test-K A": F9["G-test-K A"], "MinLink-K A": F9["MinLink-K A"],
                      "AP-Soft-K A": F9["AP-Soft-K A"], "AP-Margin-K A": F9["AP-Margin-K A"],
                      "AP-kNN-K A": F9["AP-kNN-K A"], "P3": FA["P3"], "LT-GOMEA": FA["LT-GOMEA"],
                      "prev JT best": FA[[c for c in FA.columns if c.startswith("prev JT best")][0]]})
    fig, ax = plt.subplots(figsize=(11.5, 9))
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


def forest(ax, df, label_col, diff="diff", lo="lo", hi="hi", color="k", sig=None):
    y = np.arange(len(df))[::-1]
    ax.errorbar(df[diff], y, xerr=[df[diff] - df[lo], df[hi] - df[diff]], fmt="o", color=color, ecolor="#888", capsize=2, ms=5)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(df[label_col], fontsize=11)
    if sig is not None:
        for yi, s in zip(y, sig):
            if s:
                ax.plot(df[hi].max() * 1.05, yi, "*", color="red", ms=8)


def fig_factors():
    e = T("e9_factor_effects")
    fig, axs = plt.subplots(2, 2, figsize=(13, 10.5))
    sub = e[e["factor"] == "screened - DIR"].copy()
    sub = sub[sub["level"].str.endswith("A")].sort_values("diff")
    forest(axs[0, 0], sub.assign(level=sub["level"].str[:-2]), "level", sig=(sub["p_holm"] < 0.05).values)
    axs[0, 0].set_xlabel("screened - DIR (variant A)")
    sub = e[e["factor"] == "screened - SG"].copy()
    sub = sub[sub["level"].str.endswith("A")].sort_values("diff")
    forest(axs[0, 1], sub.assign(level=sub["level"].str[:-2]), "level", sig=(sub["p_holm"] < 0.05).values)
    axs[0, 1].set_xlabel("screened - SG (variant A)")
    sub = e[e["factor"] == "variant A-B"].sort_values("diff")
    forest(axs[1, 0], sub, "level", sig=(sub["p_holm"] < 0.05).values)
    axs[1, 0].set_xlabel("variant A (whole pop.) - B (top half)")
    sub = e[e["factor"] == "form K-G"].copy()
    forest(axs[1, 1], sub, "level", sig=(sub["p_holm"] < 0.05).values)
    axs[1, 1].set_xlabel("k-tree form - graph form")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_factors.pdf"))
    plt.close(fig)


def fig_anytime():
    a = T("anytime")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    style = {"DIR A": (COL["DIR"], "-"), "SG A": (COL["SG"], "-"), "Null-G A": (COL["scr"], "-"), "P3": (COL["P3"], "-"),
             "LT-GOMEA": (COL["GOMEA"], "-"), "prev JT best": (COL["prev"], "--"), "prev JT full-sampling": (COL["prev2"], "--")}
    for ax, dim in zip(axs, (16, 64, 100)):
        g = a[a["dimension"] == dim]
        for nm, (c, ls) in style.items():
            h = g[g["name"] == nm].sort_values("budget")
            ax.plot(h["budget"], h["succ"], ls, color=c, label=nm, lw=2)
        lg = g[g["name"].str.startswith("legacy")]
        for _, r in lg.iterrows():
            ax.plot(r["budget"], r["succ"], "k*", ms=13, label=r["name"])
        ax.set_xscale("log")
        ax.set_xlabel(f"evaluations (n={dim})")
    axs[0].set_ylabel("success rate")
    h, l = axs[2].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.12), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_anytime.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_e10():
    e = T("e10_ablation").sort_values("diff")
    fig, ax = plt.subplots(figsize=(10, 6.5))
    forest(ax, e, "a", sig=(e["p"] < 0.05).values)
    ax.set_xlabel("success difference to the base configuration")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_e10.pdf"))
    plt.close(fig)


def fig_dynamics():
    g = T("dynamics_e9")
    keys = ["DIR A", "SG A", "Null-K A", "G-test-K A", "MinLink-K A", "AP-Soft-K A", "AP-Margin-K A", "AP-kNN-K A"]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    w = 0.25
    for j, dim in enumerate((16, 64, 100)):
        s = g[(g["dimension"] == dim) & g["label"].isin(keys)].set_index("label").loc[keys]
        axs[0].bar(np.arange(len(keys)) + (j - 1) * w, s["acc_full"], w, label=f"n={dim}")
        axs[1].bar(np.arange(len(keys)) + (j - 1) * w, s["acc_partial"], w)
        axs[2].bar(np.arange(len(keys)) + (j - 1) * w, s["edges_per_var"], w)
    for ax, yl in zip(axs, ["acceptance of full-sampled rows", "acceptance of partial-sampling rows", "scaffold edges per variable"]):
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([k[:-2] for k in keys], rotation=45, ha="right")
        ax.set_ylabel(yl)
    axs[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_dynamics.pdf"))
    plt.close(fig)


def fig_sparsity():
    g = T("dynamics_e9")
    F9 = T("e9_per_function", index_col=0)
    cls = pd.Series(FN_CLASS)
    groups = {"LeadingOnes-like": cls[cls == "leadingones-like"].index, "Ising / graph": cls[cls == "ising/graph"].index,
              "rugged": cls[cls == "rugged"].index}
    ed = g[g["dimension"].isin([64, 100])].groupby("label")["edges_per_var"].mean()
    labs = [l for l in F9.columns if l.endswith("A") and l in ed.index]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True)
    for ax, (name, ids) in zip(axs, groups.items()):
        for l in labs:
            kind = "DIR" if l.startswith("DIR") else ("SG" if l.startswith("SG") else "scr")
            ax.scatter(ed[l], F9.loc[ids, l].mean(), color=COL[kind], s=60)
            if kind != "scr":
                ax.annotate(l[:-2], (ed[l], F9.loc[ids, l].mean()), textcoords="offset points", xytext=(6, 4), fontsize=11)
        ax.set_xlabel("scaffold edges per variable (n=64,100)")
        ax.set_ylabel(f"success, {name}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_sparsity.pdf"))
    plt.close(fig)


def main():
    for f in (fig_regime, fig_per_function, fig_factors, fig_anytime, fig_e10, fig_dynamics, fig_sparsity):
        f()
        print("done", f.__name__)


if __name__ == "__main__":
    main()
