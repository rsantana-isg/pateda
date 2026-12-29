"""
plot_pbo_bhc_v2.py -- figures of the E16 second-round report (reads results/pbo_bhc_v2_report/tables).  PDF, no titles, large fonts.
Usage: python3 scripts/plot_pbo_bhc_v2.py     (after scripts/analyze_pbo_bhc_v2.py)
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
REP = os.path.join(_ROOT, "results", "pbo_bhc_v2_report")
TAB, FIG = os.path.join(REP, "tables"), os.path.join(REP, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "legend.fontsize": 11, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
SHARES = ["uni", "fit", "ifit", "prob", "iprob", "rd", "hd", "ihd"]
GROUPS = [("A", "S"), ("B", "S"), ("A", "P"), ("B", "P")]
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
COL = {"baseline": "#555555", "SG R+": "#7570b3", "A-S": "#fdae6b", "A-P": "#d95f02", "B-S": "#a1d99b", "B-P": "#1b7837", "best": "#1f78b4",
       "P3": "#e7298a", "LT-GOMEA": "#a6761d", "prev": "#8da0cb"}


def gname(m, t):
    return f"{m}-{t}"


def cfg_color(cfg):
    p = cfg.split("-")
    return COL.get(f"{p[0]}-{p[-1]}", "#555555") if len(p) == 3 else COL.get(cfg, "#555555")


def fig_grid():
    g = T("bhc_grid", index_col=0).loc[[gname(*x) for x in GROUPS], SHARES]
    base = T("bhc_configs").set_index("cfg").loc["baseline", "succ"]
    fig, ax = plt.subplots(figsize=(9.5, 4))
    im = ax.imshow(g.values, aspect="auto", cmap="viridis", vmin=0.66, vmax=base)
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            ax.text(j, i, f"{g.values[i, j]:.3f}", ha="center", va="center", fontsize=11, color="white" if g.values[i, j] < 0.74 else "black")
    ax.set_yticks(range(4))
    ax.set_yticklabels(["A, strict", "B, strict", "A, plateau", "B, plateau"])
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
    fig, ax = plt.subplots(figsize=(8.5, 11.5))
    ax.errorbar(t["diff_base"], y, xerr=[t["diff_base"] - t["lo"], t["hi"] - t["diff_base"]], fmt="none", ecolor="#999", capsize=2)
    ax.scatter(t["diff_base"], y, c=[cfg_color(c) for c in t["cfg"]], s=40, zorder=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(t["cfg"], fontsize=9)
    ax.set_xlabel("success change over the baseline (rtr+hyb50w), function level")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_configs.pdf"))
    plt.close(fig)


def fig_tie():
    t = T("bhc_tie_effect")
    keep = ["all", "method A", "method B"] + [f"rule {s}" for s in SHARES]
    t = t.set_index("scope").loc[keep].reset_index()
    y = np.arange(len(t))[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.errorbar(t["diff"], y, xerr=[t["diff"] - t["lo"], t["hi"] - t["diff"]], fmt="none", ecolor="#999", capsize=3)
    ax.scatter(t["diff"], y, color="#1b7837", s=50, zorder=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(t["scope"])
    ax.set_xlabel("plateau moves $-$ strict improvement (success)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_tie.pdf"))
    plt.close(fig)


def fig_share():
    t = T("bhc_share_vs_uni")
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.4), sharey=True)
    for ax, (m, tt) in zip(axs, GROUPS):
        h = t[t.scope == f"ties {tt}, method {m}"].set_index("share").loc[SHARES[1:]]
        x = np.arange(len(h))
        ax.errorbar(x, h["diff"], yerr=[h["diff"] - h["lo"], h["hi"] - h["diff"]], fmt="none", ecolor="#999", capsize=3)
        ax.scatter(x, h["diff"], color=COL[gname(m, tt)], s=50, zorder=3)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(h.index, rotation=45, ha="right")
        ax.set_xlabel(f"method {m}, {'strict' if tt == 'S' else 'plateau'}")
    axs[0].set_ylabel("success change over uniform sharing")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_share.pdf"))
    plt.close(fig)


def fig_regime():
    r = T("ref_regime", index_col=0)
    nm = T("ref_names").iloc[0]
    A = T("bhc_method_regime")
    rows = [("baseline", r.loc["baseline"].values.astype(float), COL["baseline"], "baseline (rtr+hyb50w)"),
            ("SG R+", r.loc["SG R+"].values.astype(float), COL["SG R+"], "SG R$+$")]
    for m, tt in GROUPS:
        h = A[(A.method == m) & (A.tie == tt)]
        rows.append((gname(m, tt), np.array([h[(h.dimension == d) & (h.pop_mult == p)]["succ"].iloc[0] for d, p in REGS]), COL[gname(m, tt)],
                     f"{m}, {'strict' if tt == 'S' else 'plateau'} (mean of 8)"))
    rows.append(("best", r.loc[nm["best"]].values.astype(float), COL["best"], f"best BHC ({nm['best']})"))
    rows += [("P3", r.loc["P3"].values.astype(float), COL["P3"], "P3"), ("LT-GOMEA", r.loc["LT-GOMEA"].values.astype(float), COL["LT-GOMEA"], "LT-GOMEA")]
    fig, ax = plt.subplots(figsize=(13.5, 4.9))
    w = 0.09
    for k, (_, v, c, lab) in enumerate(rows):
        ax.bar(np.arange(6) + (k - 4) * w, v, w, color=c, label=lab)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"n={d}, pop {p}n" for d, p in REGS], rotation=12)
    ax.set_ylabel("success rate (mean over 25 functions)")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.3), fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_regime.pdf"))
    plt.close(fig)


def _fn_matrix(pf, ref):
    M = pd.DataFrame({"baseline": pf["baseline"], "SG R+": pf["SG R+"]})
    for m, tt in GROUPS:
        M[gname(m, tt)] = pf[gname(m, tt)]
    M["best BHC"] = pf["best"]
    M["P3"] = ref["P3"]
    M["LT-GOMEA"] = ref["LT-GOMEA"]
    return M


def _heat(M, path, figsize=(9.5, 9), fs=8, seps=(1.5, 5.5, 6.5)):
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


def fig_per_function():
    pf = T("bhc_per_function", index_col=0)
    ref = T("ref_per_function", index_col=0)
    _heat(_fn_matrix(pf, ref), os.path.join(FIG, "fig_per_function.pdf"))


def fig_regime_functions():
    cells = T("bhc_cells", index_col=[0, 1, 2])
    ref = T("ref_cells", index_col=[0, 1, 2])
    nm = T("ref_names").iloc[0]
    for d, p in REGS:
        c = cells.xs((d, p), level=("dimension", "pop_mult"))
        r = ref.xs((d, p), level=("dimension", "pop_mult"))
        pf = pd.DataFrame({"baseline": c["baseline"], "SG R+": c["SG R+"], "best": c[nm["best"]]})
        for m, tt in GROUPS:
            pf[gname(m, tt)] = c[[f"{m}-{s}-{tt}" for s in SHARES]].mean(axis=1)
        _heat(_fn_matrix(pf, r), os.path.join(FIG, f"fig_regime_{d}_{p}.pdf"), figsize=(9.5, 9))


def fig_group_functions():
    F = T("bhc_per_function_all", index_col=0)
    for m, tt in GROUPS:
        M = pd.DataFrame({s: F[f"{m}-{s}-{tt}"] for s in SHARES})
        M["baseline"] = F["baseline"]
        _heat(M, os.path.join(FIG, f"fig_fn_{m}_{tt}.pdf"), figsize=(8.5, 9), seps=(7.5,))


def fig_anytime():
    e = T("bhc_efficiency")
    nm = T("ref_names").iloc[0]
    sty = {"baseline": ("baseline", COL["baseline"], "-"), "SG R+": ("SG R$+$", COL["SG R+"], "-"), nm["best"]: (nm["best"], COL["best"], "-"),
           nm["best_B-S"]: (nm["best_B-S"], COL["B-S"], "-"), nm["best_A-P"]: (nm["best_A-P"], COL["A-P"], "-"), nm["worst"]: (nm["worst"], COL["A-S"], ":"),
           "P3": ("P3", COL["P3"], "--"), "LT-GOMEA": ("LT-GOMEA", COL["LT-GOMEA"], "--")}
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


def fig_dynamics():
    g = T("dynamics_by_method_tie_dim")
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    x = np.arange(3)
    for k, (m, tt) in enumerate(GROUPS):
        h = g[(g.method == m) & (g.tie == tt)].set_index("dimension").loc[[16, 64, 100]]
        axs[0].bar(x + (k - 1.5) * 0.2, h["accept_rate"], 0.18, color=COL[gname(m, tt)], label=f"{m}, {'strict' if tt == 'S' else 'plateau'}")
        axs[1].bar(x + (k - 1.5) * 0.2, h["insert_frac"], 0.18, color=COL[gname(m, tt)])
    for ax, yl in zip(axs, ("accepted BHC moves per BHC evaluation", "fraction of offspring that enter the population")):
        ax.set_xticks(x)
        ax.set_xticklabels(["n=16", "n=64", "n=100"])
        ax.set_ylabel(yl)
    axs[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_dynamics.pdf"))
    plt.close(fig)


def fig_v1v2():
    d = T("v1_vs_v2_configs")
    r = T("v1_vs_v2_regime")
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axs[0]
    lo, hi = d[["succ_v1", "succ_v2"]].min().min() - 0.01, d[["succ_v1", "succ_v2"]].max().max() + 0.01
    ax.plot([lo, hi], [lo, hi], color="k", lw=0.8)
    cols = [COL["B-S"] if c.startswith("B") else (COL["baseline"] if c == "baseline" else COL["A-S"]) for c in d.cfg]
    ax.scatter(d.succ_v1, d.succ_v2, c=cols, s=40)
    ax.set_xlabel("first round (v1)")
    ax.set_ylabel("second round (v2), strict")
    ax = axs[1]
    x = np.arange(6)
    for k, (m, c1, c2) in enumerate((("A", "#fdd0a2", COL["A-S"]), ("B", "#c7e9c0", COL["B-S"]), ("baseline", "#bbbbbb", COL["baseline"]))):
        h = r[r.method == m]
        v1 = [h[(h.dimension == dd) & (h.pop_mult == pp)]["v1"].iloc[0] for dd, pp in REGS]
        v2 = [h[(h.dimension == dd) & (h.pop_mult == pp)]["v2"].iloc[0] for dd, pp in REGS]
        ax.bar(x + (k - 1) * 0.28 - 0.07, v1, 0.13, color=c1, label=f"{m} v1")
        ax.bar(x + (k - 1) * 0.28 + 0.07, v2, 0.13, color=c2, label=f"{m} v2")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{dd}/{pp}n" for dd, pp in REGS])
    ax.set_ylabel("success rate")
    ax.legend(ncol=3, frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_v1v2.pdf"))
    plt.close(fig)


def main():
    for f in (fig_grid, fig_configs, fig_tie, fig_share, fig_regime, fig_per_function, fig_regime_functions, fig_group_functions, fig_anytime, fig_dynamics, fig_v1v2):
        f()
        print("done", f.__name__)


if __name__ == "__main__":
    main()
