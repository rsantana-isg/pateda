"""
plot_pbo_kikuchi_bhc.py -- figures of the E18 report (reads results/pbo_kikuchi_bhc_report/tables).  PDF, no titles, large fonts.
Usage: python3 scripts/plot_pbo_kikuchi_bhc.py     (after scripts/analyze_pbo_kikuchi_bhc.py)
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
REP = os.path.join(_ROOT, "results", "pbo_kikuchi_bhc_report")
TAB, FIG = os.path.join(REP, "tables"), os.path.join(REP, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "legend.fontsize": 11, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
GRAPHS = ["chi75", "gtest", "ktree8sc"]
METHODS = ["A", "B"]
SHARES = ["uni", "fit", "ifit", "prob", "iprob", "rd"]
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
JT = "JT baseline"
GCOL = {"chi75": "#1b9e77", "gtest": "#d95f02", "ktree8sc": "#7570b3"}
COL = {JT: "#555555", "SG R+": "#a6761d", "BN f67-fit": "#e7298a", "P3": "#e6ab02", "LT-GOMEA": "#66a61e"}


def cfg_color(c):
    return GCOL.get(c.split("-")[0], COL.get(c, "#555555"))


def fig_configs():
    t = T("kbhc_configs")
    t = t[t.cfg.str.contains("-")].copy()
    t = t[~t.cfg.isin(["SG R+", "SG R-", "BN B-ihd-P", "BN f67-fit"])]
    t["d"] = t["diff_jt"].fillna(0.0)
    t = t.sort_values("d")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8.5, 12.5))
    ax.errorbar(t["d"], y, xerr=[t["d"] - t["lo_jt"].fillna(0), t["hi_jt"].fillna(0) - t["d"]], fmt="none", ecolor="#bbb", capsize=2)
    ax.scatter(t["d"], y, c=[cfg_color(c) for c in t["cfg"]], s=[70 if c.endswith("none") else 38 for c in t["cfg"]], marker="o", zorder=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(t["cfg"], fontsize=8.5)
    ax.set_xlabel("success change over the BN baseline rtr+hyb50w, function level")
    for g in GRAPHS:
        ax.scatter([], [], color=GCOL[g], label=g)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_configs.pdf"))
    plt.close(fig)


def fig_grid():
    g = T("kbhc_grid", index_col=0)
    nb = T("kbhc_configs").set_index("cfg")
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
    for ax, gr in zip(axs, GRAPHS):
        M = g.loc[[f"{gr}-A", f"{gr}-B"], SHARES]
        im = ax.imshow(M.values, aspect="auto", cmap="viridis", vmin=0.48, vmax=0.78)
        for i in range(2):
            for j in range(len(SHARES)):
                ax.text(j, i, f"{M.values[i, j]:.3f}", ha="center", va="center", fontsize=10, color="white" if M.values[i, j] < 0.62 else "black")
        ax.set_xticks(range(len(SHARES)))
        ax.set_xticklabels(SHARES)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["A", "B"])
        ax.set_xlabel(f"{gr} (no BHC: {nb.loc[f'{gr}-none', 'succ']:.3f})")
    fig.colorbar(im, ax=axs, fraction=0.02, pad=0.01, label="success")
    fig.savefig(os.path.join(FIG, "fig_grid.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_vs_nobhc():
    t = T("kbhc_vs_nobhc")
    t = t.assign(lab=t.graph + " " + t.scope)
    t = t.iloc[::-1]
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8, 5.4))
    ax.errorbar(t["diff"], y, xerr=[t["diff"] - t["lo"], t["hi"] - t["diff"]], fmt="none", ecolor="#999", capsize=3)
    ax.scatter(t["diff"], y, c=[GCOL.get(g, "#555") for g in t.graph], s=50, zorder=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(t["lab"])
    ax.set_xlabel("BHC variants $-$ the same Kikuchi model without BHC (success)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_vs_nobhc.pdf"))
    plt.close(fig)


def fig_share():
    t = T("kbhc_share_vs_uni")
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.4), sharey=True)
    for ax, (g, m) in zip(axs, (("all", "A"), ("all", "B"), ("chi75", "B"), ("ktree8sc", "B"))):
        h = t[(t.graph == g) & (t.scope == f"method {m}")].set_index("share").loc[SHARES[1:]]
        x = np.arange(len(h))
        ax.errorbar(x, h["diff"], yerr=[h["diff"] - h["lo"], h["hi"] - h["diff"]], fmt="none", ecolor="#999", capsize=3)
        ax.scatter(x, h["diff"], color=GCOL.get(g, "#555"), s=50, zorder=3)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(h.index, rotation=45, ha="right")
        ax.set_xlabel(f"{g}, method {m}")
    axs[0].set_ylabel("success change over uniform sharing")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_share.pdf"))
    plt.close(fig)


def fig_regime():
    r = T("ref_regime", index_col=0)
    A = T("kbhc_method_regime")
    rows = [(JT, r.loc[JT].values.astype(float), COL[JT], "BN baseline (rtr+hyb50w)"), ("SG R+", r.loc["SG R+"].values.astype(float), COL["SG R+"], "SG R$+$")]
    for g in GRAPHS:
        rows.append((g, r.loc[f"{g}-none"].values.astype(float), GCOL[g], f"{g}, no BHC"))
    for g in GRAPHS:
        h = A[(A.graph == g) & (A.method == "B")]
        rows.append((g, np.array([h[(h.dimension == d) & (h.pop_mult == p)]["succ"].iloc[0] for d, p in REGS]), GCOL[g], f"{g}, BHC method B"))
    rows += [("P3", r.loc["P3"].values.astype(float), COL["P3"], "P3"), ("LT-GOMEA", r.loc["LT-GOMEA"].values.astype(float), COL["LT-GOMEA"], "LT-GOMEA")]
    fig, ax = plt.subplots(figsize=(14, 5))
    w = 0.075
    for k, (_, v, c, lab) in enumerate(rows):
        hatch = "//" if "BHC method B" in lab else None
        ax.bar(np.arange(6) + (k - 4.5) * w, v, w, color=c, label=lab, hatch=hatch, edgecolor="white" if hatch else None)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"n={d}, pop {p}n" for d, p in REGS], rotation=12)
    ax.set_ylabel("success rate (mean over 25 functions)")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.36), fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_regime.pdf"))
    plt.close(fig)


def _heat(M, path, figsize=(9.5, 9), fs=8, seps=()):
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(M.values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels(M.columns, rotation=40, ha="right")
    for x in seps:
        ax.axvline(x, color="white", lw=2.5)
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels([f"f{i} {FN_NAMES[i]}" for i in M.index], fontsize=10)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=fs, color="white" if v < 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="success rate")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _matrix(pf, ref):
    M = pd.DataFrame({JT: pf[JT], "SG R+": pf["SG R+"]})
    for g in GRAPHS:
        M[f"{g} no BHC"] = pf[f"{g} no BHC"]
    for g in GRAPHS:
        M[f"{g} BHC (B)"] = pf[f"{g} BHC"]
    M["P3"] = ref["P3"]
    M["LT-GOMEA"] = ref["LT-GOMEA"]
    return M


SEPS = (1.5, 4.5, 7.5)


def fig_per_function():
    _heat(_matrix(T("kbhc_per_function", index_col=0), T("ref_per_function", index_col=0)), os.path.join(FIG, "fig_per_function.pdf"), seps=SEPS)


def fig_regime_functions():
    cells = T("kbhc_cells", index_col=[0, 1, 2])
    ref = T("ref_cells", index_col=[0, 1, 2])
    for d, p in REGS:
        c = cells.xs((d, p), level=("dimension", "pop_mult"))
        r = ref.xs((d, p), level=("dimension", "pop_mult"))
        pf = pd.DataFrame({JT: c[JT], "SG R+": c["SG R+"]})
        for g in GRAPHS:
            pf[f"{g} no BHC"] = c[f"{g}-none"]
            pf[f"{g} BHC"] = c[[f"{g}-B-{s}" for s in SHARES]].mean(axis=1)
        _heat(_matrix(pf, r), os.path.join(FIG, f"fig_regime_{d}_{p}.pdf"), seps=SEPS)


def fig_graph_functions():
    F = T("kbhc_per_function_all", index_col=0)
    for g in GRAPHS:
        M = pd.DataFrame({f"A-{s}": F[f"{g}-A-{s}"] for s in SHARES})
        for s in SHARES:
            M[f"B-{s}"] = F[f"{g}-B-{s}"]
        M["no BHC"] = F[f"{g}-none"]
        M["BN baseline"] = F[JT]
        _heat(M, os.path.join(FIG, f"fig_fn_{g}.pdf"), figsize=(9.5, 9), seps=(5.5, 11.5))


def fig_anytime():
    e = T("kbhc_efficiency")
    nm = T("ref_names").iloc[0]
    sty = {JT: ("BN baseline", COL[JT], "-"), "SG R+": ("SG R$+$", COL["SG R+"], "-"), nm["best"]: (nm["best"], "#1f78b4", "-"),
           "chi75-none": ("chi75, no BHC", GCOL["chi75"], ":"), "gtest-none": ("gtest, no BHC", GCOL["gtest"], ":"), "ktree8sc-none": ("ktree8sc, no BHC", GCOL["ktree8sc"], ":"),
           nm["best_ktree8sc"]: (nm["best_ktree8sc"], GCOL["ktree8sc"], "-"), "P3": ("P3", COL["P3"], "--"), "LT-GOMEA": ("LT-GOMEA", COL["LT-GOMEA"], "--")}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, dim in zip(axs, (16, 64, 100)):
        for c, (lab, color, ls) in sty.items():
            h = e[(e.cfg == c) & (e.dimension == dim)]
            ax.plot(BUDGETS, [h[f"s@{b}"].mean() for b in BUDGETS], ls, color=color, lw=2.2, label=lab)
        ax.set_xscale("log")
        ax.set_xlabel(f"evaluations (n={dim})")
    axs[0].set_ylabel("success rate")
    h, l = axs[2].get_legend_handles_labels()
    fig.legend(h, l, ncol=9, loc="upper center", bbox_to_anchor=(0.5, 1.1), frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_anytime.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_dynamics():
    g = T("dynamics_by_graph_method_dim")
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    x = np.arange(3)
    k = 0
    for gr in GRAPHS:
        for m in METHODS:
            h = g[(g.graph == gr) & (g.method == m)].set_index("dimension").loc[[16, 64, 100]]
            kw = dict(color=GCOL[gr], hatch="//" if m == "B" else None, edgecolor="white" if m == "B" else None)
            axs[0].bar(x + (k - 2.5) * 0.14, h["accept_rate"], 0.13, label=f"{gr}, {m}", **kw)
            axs[1].bar(x + (k - 2.5) * 0.14, h["insert_frac"], 0.13, **kw)
            k += 1
    for ax, yl in zip(axs, ("accepted BHC moves per BHC evaluation", "fraction of offspring that enter the population")):
        ax.set_xticks(x)
        ax.set_xticklabels(["n=16", "n=64", "n=100"])
        ax.set_ylabel(yl)
    axs[0].legend(frameon=False, fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_dynamics.pdf"))
    plt.close(fig)


def main():
    for f in (fig_configs, fig_grid, fig_vs_nobhc, fig_share, fig_regime, fig_per_function, fig_regime_functions, fig_graph_functions, fig_anytime, fig_dynamics):
        f()
        print("done", f.__name__)


if __name__ == "__main__":
    main()
