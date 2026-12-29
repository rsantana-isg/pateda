"""
plot_pbo_kikuchi.py -- figures of the E17 (MN-EDA / Kikuchi) report (reads results/pbo_kikuchi_report/tables).  PDF, no titles, large fonts.
Usage: python3 scripts/plot_pbo_kikuchi.py     (after scripts/analyze_pbo_kikuchi.py)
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
REP = os.path.join(_ROOT, "results", "pbo_kikuchi_report")
TAB, FIG = os.path.join(REP, "tables"), os.path.join(REP, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "legend.fontsize": 11, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
GRAPH16 = ["chi75", "chi05", "chi01", "chi001", "fdr05", "mi3", "mi6", "gtest", "rand", "minlink", "apsoft", "apknn", "ktree8", "ktree4", "sk_gtest", "sk_rand"]
ANCHORS = ["chi75", "gtest", "ktree8"]
VARIANTS = ["gs3", "gs30", "max", "sc"]
FAMS = ["chi-square", "MI k-NN", "screener", "k-tree", "screened k-tree"]
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
FCOL = {"chi-square": "#d95f02", "MI k-NN": "#7570b3", "screener": "#1b9e77", "k-tree": "#e7298a", "screened k-tree": "#66a61e", "-": "#555555"}
COL = {"baseline": "#555555", "SG R+": "#7570b3", "best": "#1f78b4", "P3": "#e7298a", "LT-GOMEA": "#a6761d", "chi75": "#d95f02", "chi75+sc": "#fdae6b"}
FAMILY = {**{c: "chi-square" for c in ("chi75", "chi05", "chi01", "chi001", "fdr05")}, **{c: "MI k-NN" for c in ("mi3", "mi6")},
          **{c: "screener" for c in ("gtest", "rand", "minlink", "apsoft", "apknn")}, **{c: "k-tree" for c in ("ktree8", "ktree4")},
          **{c: "screened k-tree" for c in ("sk_gtest", "sk_rand")}}


def fam(c):
    return FAMILY.get(c.split("+")[0], "-")


def fig_configs():
    t = T("kik_configs").sort_values("diff_base")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8.5, 11))
    ax.errorbar(t["diff_base"], y, xerr=[t["diff_base"] - t["lo"], t["hi"] - t["diff_base"]], fmt="none", ecolor="#999", capsize=2)
    ax.scatter(t["diff_base"], y, c=[FCOL[fam(c)] for c in t["cfg"]], marker="o", s=40, zorder=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(t["cfg"], fontsize=9)
    ax.set_xlabel("success change over the baseline (rtr+hyb50w, PROBE scaffold), function level")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_configs.pdf"))
    plt.close(fig)


def fig_graph():
    t = T("kik_configs").set_index("cfg")
    base = t.loc["baseline", "succ"]
    sg = t.loc["SG R+", "succ"]
    order = t.loc[GRAPH16].sort_values("succ", ascending=False).index
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.bar(range(len(order)), t.loc[order, "succ"], color=[FCOL[FAMILY[c]] for c in order])
    ax.axhline(base, color="k", lw=1.4, ls="--", label=f"baseline {base:.3f}")
    ax.axhline(sg, color="#7570b3", lw=1.4, ls=":", label=f"SG R$+$ {sg:.3f}")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=45, ha="right")
    ax.set_ylim(0.55, 0.88)
    ax.set_ylabel("success rate")
    handles = [plt.Rectangle((0, 0), 1, 1, color=FCOL[f]) for f in FAMS]
    h2, l2 = ax.get_legend_handles_labels()
    ax.legend(handles + h2, FAMS + l2, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22), fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_graph.pdf"))
    plt.close(fig)


def fig_variants():
    t = T("kik_variants")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    groups = ANCHORS + ["all three"]
    w = 0.2
    cols = {"gs3": "#9ecae1", "gs30": "#3182bd", "max": "#bdbdbd", "sc": "#e6550d"}
    for k, v in enumerate(VARIANTS):
        h = t[t.variant == v].set_index("anchor").loc[groups]
        x = np.arange(len(groups)) + (k - 1.5) * w
        ax.bar(x, h["diff"], w, color=cols[v], label={"gs3": "3 Gibbs sweeps", "gs30": "30 Gibbs sweeps", "max": "maximal cliques only", "sc": "scaled prior"}[v])
        ax.errorbar(x, h["diff"], yerr=[h["diff"] - h["lo"], h["hi"] - h["diff"]], fmt="none", ecolor="k", capsize=2, lw=1)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(["chi75", "gtest", "ktree8", "mean of the three"])
    ax.set_ylabel("success change over the anchor graph")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_variants.pdf"))
    plt.close(fig)


def fig_regime():
    r = T("ref_regime", index_col=0)
    nm = T("ref_names").iloc[0]
    rows = [("baseline", "baseline (BN, PROBE)", COL["baseline"]), ("SG R+", "SG R$+$", COL["SG R+"]), ("chi75", "chi75 (paper)", COL["chi75"]), (nm["best"], f"best Kikuchi ({nm['best']})", COL["best"]),
            (nm["best_screener"], f"best screener ({nm['best_screener']})", FCOL["screener"]), (nm["best_k-tree"], f"best k-tree ({nm['best_k-tree']})", FCOL["k-tree"]),
            ("P3", "P3", COL["P3"]), ("LT-GOMEA", "LT-GOMEA", COL["LT-GOMEA"])]
    rows = [x for x in rows if x[0] in r.index]
    seen, rr = set(), []
    for x in rows:
        if x[0] not in seen:
            seen.add(x[0])
            rr.append(x)
    fig, ax = plt.subplots(figsize=(13, 4.8))
    w = 0.1
    for k, (n, lab, color) in enumerate(rr):
        ax.bar(np.arange(6) + (k - len(rr) / 2 + 0.5) * w, r.loc[n].values.astype(float), w, color=color, label=lab)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"n={d}, pop {p}n" for d, p in REGS], rotation=12)
    ax.set_ylabel("success rate (mean over 25 functions)")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.3), fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_regime.pdf"))
    plt.close(fig)


def _heat(M, path, figsize, fs=7, seps=()):
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(M.values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels(M.columns, rotation=45, ha="right")
    for x in seps:
        ax.axvline(x, color="white", lw=2.5)
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels([f"f{i} {FN_NAMES[i]}" for i in M.index], fontsize=10)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=fs, color="white" if v < 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="success rate")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_per_function():
    pf = T("kik_per_function", index_col=0)
    ref = T("ref_per_function", index_col=0)
    M = pd.DataFrame({"baseline": pf["baseline"], "SG R+": pf["SG R+"], "chi75": pf["chi75"], "chi75+sc": pf["chi75+sc"]})
    for f in FAMS:
        M[f] = pf[f]
    M["best"] = pf["best"]
    M["P3"] = ref["P3"]
    M["LT-GOMEA"] = ref["LT-GOMEA"]
    _heat(M, os.path.join(FIG, "fig_per_function.pdf"), (10, 9), fs=8, seps=(1.5, 3.5, 8.5, 9.5))


def fig_regime_functions():
    cells = T("kik_cells", index_col=[0, 1, 2])
    ref = T("ref_cells", index_col=[0, 1, 2])
    for d, p in REGS:
        c = cells.xs((d, p), level=("dimension", "pop_mult"))
        r = ref.xs((d, p), level=("dimension", "pop_mult"))
        M = pd.DataFrame({"baseline": c["baseline"], "SG R+": c["SG R+"]})
        for g in GRAPH16:
            M[g] = c[g]
        M["P3"], M["LT-GOMEA"] = r["P3"], r["LT-GOMEA"]
        _heat(M, os.path.join(FIG, f"fig_regime_{d}_{p}.pdf"), (13, 9), seps=(1.5, 17.5, 5.5 + 0))


def fig_anchor_functions():
    F = T("kik_per_function_all", index_col=0)
    for a in ANCHORS:
        M = pd.DataFrame({a: F[a]})
        for v in VARIANTS:
            M[f"{a}+{v}"] = F[f"{a}+{v}"]
        M["baseline"] = F["baseline"]
        _heat(M, os.path.join(FIG, f"fig_anchor_{a}.pdf"), (7.5, 9), fs=8, seps=(4.5,))


def fig_anytime():
    e = T("kik_efficiency")
    nm = T("ref_names").iloc[0]
    sty = {"baseline": ("baseline (BN, PROBE)", COL["baseline"], "-"), "SG R+": ("SG R$+$", COL["SG R+"], "-"), "chi75": ("chi75", COL["chi75"], ":"), nm["best"]: (nm["best"], COL["best"], "-"),
           "ktree8": ("ktree8", FCOL["k-tree"], ":"), "ktree8+sc": ("ktree8+sc", FCOL["k-tree"], "-"), "P3": ("P3", COL["P3"], "--"), "LT-GOMEA": ("LT-GOMEA", COL["LT-GOMEA"], "--")}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, dim in zip(axs, (16, 64, 100)):
        for c, (lab, color, ls) in sty.items():
            h = e[(e.cfg == c) & (e.dimension == dim)]
            ax.plot(BUDGETS, [h[f"s@{b}"].mean() for b in BUDGETS], ls, color=color, lw=2.2, label=lab)
        ax.set_xscale("log")
        ax.set_xlabel(f"evaluations (n={dim})")
    axs[0].set_ylabel("success rate")
    h, l = axs[2].get_legend_handles_labels()
    fig.legend(h, l, ncol=8, loc="upper center", bbox_to_anchor=(0.5, 1.1), frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_anytime.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_density():
    c = T("kik_configs").set_index("cfg")
    dyn = T("dynamics_by_cfg", index_col=0)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for ax, col, xl in ((axs[0], "edges_mean_pv", "scaffold edges per variable (mean over the run)"), (axs[1], "max_region_mean", "largest region size (mean over the run)")):
        for g in GRAPH16:
            ax.scatter(dyn.loc[g, col], c.loc[g, "succ"], color=FCOL[FAMILY[g]], s=60, zorder=3)
            ax.annotate(g, (dyn.loc[g, col], c.loc[g, "succ"]), fontsize=9, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel(xl)
    axs[0].set_ylabel("success rate")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_density.pdf"))
    plt.close(fig)


def main():
    for f in (fig_configs, fig_graph, fig_variants, fig_regime, fig_per_function, fig_regime_functions, fig_anchor_functions, fig_anytime, fig_density):
        f()
        print("done", f.__name__)


if __name__ == "__main__":
    main()
