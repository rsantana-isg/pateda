"""
plot_pbo_tri_model.py -- figures of the E20 report (reads results/pbo_tri_model_report/tables).  PDF, no titles, large fonts.
Usage: python3 scripts/plot_pbo_tri_model.py     (after scripts/analyze_pbo_tri_model.py)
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
REP = os.path.join(_ROOT, "results", "pbo_tri_model_boltz_report" if os.environ.get("TRI_VARIANT") == "boltz" else "pbo_tri_model_report")
if os.environ.get("TRI_VARIANT") == "boltz2":
    REP = os.path.join(_ROOT, "results", "pbo_tri_model_boltz_b2.0_report")
if os.environ.get("TRI_VARIANT") == "boltz2mpc":
    REP = os.path.join(_ROOT, "results", "pbo_tri_model_boltz_b2.0_mpc_report")
TAB, FIG = os.path.join(REP, "tables"), os.path.join(REP, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "legend.fontsize": 11, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
CFGS = ["uniform", "improvement", "correlation", "scaf_only", "tree_scaf", "uni_scaf", "hyb_uniform", "hyb_improvement"]
CFGS = [c for c in CFGS if c in set(T("tri_configs")["cfg"])]       # an incomplete configuration is dropped by the analysis
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
COL = {"baseline": "#555555", "SG R+": "#7570b3", "BN f67-fit": "#8c6d31", "BN B-ihd-P": "#bcbd22", "uniform": "#fdae6b", "improvement": "#d95f02", "correlation": "#a63603",
       "scaf_only": "#9ecae1", "tree_scaf": "#1f78b4", "uni_scaf": "#6baed6", "hyb_uniform": "#74c476", "hyb_improvement": "#1b7837", "P3": "#e7298a", "LT-GOMEA": "#a6761d",
       "uni": "#e6ab02", "tree": "#1b9e77", "scaf": "#7570b3"}
LAB = {"uniform": "uniform", "improvement": "improvement", "correlation": "correlation", "scaf_only": "scaffold only", "tree_scaf": "tree + scaffold",
       "uni_scaf": "univariate + scaffold", "hyb_uniform": "hybrid, uniform", "hyb_improvement": "hybrid, improvement", "baseline": "baseline (rtr+hyb50w)", "SG R+": "SG R$+$",
       "BN f67-fit": "BN f67-fit", "BN B-ihd-P": "BN B-ihd-P"}


def fig_configs():
    t = T("tri_configs").sort_values("diff_base")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    ax.errorbar(t["diff_base"], y, xerr=[t["diff_base"] - t["lo"], t["hi"] - t["diff_base"]], fmt="none", ecolor="#999", capsize=2)
    ax.scatter(t["diff_base"], y, c=[COL.get(c, "#555") for c in t["cfg"]], s=50, zorder=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([LAB.get(c, c) for c in t["cfg"]])
    ax.set_xlabel("success change over the baseline (rtr+hyb50w), function level")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_configs.pdf"))
    plt.close(fig)


def fig_regime():
    ref = T("ref_regime", index_col=0)
    r = T("tri_regime_cfgs")
    rows = [("baseline", ref.loc["baseline"].values.astype(float))]
    for c in [x for x in ("scaf_only", "uni_scaf", "tree_scaf", "uniform", "improvement", "correlation", "hyb_uniform", "hyb_improvement") if x in CFGS]:
        rows.append((c, np.array([r[(r.dimension == d) & (r.pop_mult == p)][c].iloc[0] for d, p in REGS])))
    rows += [("SG R+", ref.loc["SG R+"].values.astype(float)), ("P3", ref.loc["P3"].values.astype(float)), ("LT-GOMEA", ref.loc["LT-GOMEA"].values.astype(float))]
    fig, ax = plt.subplots(figsize=(13.5, 4.9))
    w = 0.075
    for k, (key, v) in enumerate(rows):
        ax.bar(np.arange(6) + (k - 5) * w, v, w, color=COL[key], label=LAB.get(key, key))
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
    ax.set_xticklabels([LAB.get(c, c) for c in M.columns], rotation=40, ha="right")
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


ORDER = [c for c in ["baseline", "SG R+", "scaf_only", "uni_scaf", "tree_scaf", "uniform", "improvement", "correlation", "hyb_uniform", "hyb_improvement"] if c in CFGS + ["baseline", "SG R+"]]


def fig_per_function():
    pf, ref = T("tri_per_function_all", index_col=0), T("ref_per_function", index_col=0)
    M = pf[ORDER].copy()
    M["P3"], M["LT-GOMEA"] = ref["P3"], ref["LT-GOMEA"]
    _heat(M, os.path.join(FIG, "fig_per_function.pdf"), seps=(1.5, 9.5))


def fig_regime_functions():
    cells, ref = T("tri_cells", index_col=[0, 1, 2]), T("ref_cells", index_col=[0, 1, 2])
    for d, p in REGS:
        c, r = cells.xs((d, p), level=("dimension", "pop_mult")), ref.xs((d, p), level=("dimension", "pop_mult"))
        M = c[ORDER].copy()
        M["P3"], M["LT-GOMEA"] = r["P3"], r["LT-GOMEA"]
        _heat(M, os.path.join(FIG, f"fig_regime_{d}_{p}.pdf"), seps=(1.5, 9.5))


def fig_shares():
    g = T("dynamics_by_cfg", index_col=0)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    cf = ["uniform", "improvement", "correlation", "hyb_improvement"]
    x = np.arange(len(cf))
    bot = np.zeros(len(cf))
    for m in ("uni", "tree", "scaf"):
        v = g.loc[cf, f"share_{m}"].values
        axs[0].bar(x, v, 0.6, bottom=bot, color=COL[m], label={"uni": "univariate", "tree": "tree", "scaf": "scaffold"}[m])
        bot += v
    axs[0].set_xticks(x)
    axs[0].set_xticklabels([LAB[c].replace(', ', ',\n') for c in cf])
    axs[0].set_ylabel("mean share of the offspring")
    axs[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3, fontsize=10)
    cf2 = ["uniform", "hyb_uniform"]
    for k, m in enumerate(("uni", "tree", "scaf")):
        axs[1].bar(np.arange(2) + (k - 1) * 0.25, [g.loc[c, f"rate_{m}"] for c in cf2], 0.24, color=COL[m], label={"uni": "univariate", "tree": "tree", "scaf": "scaffold"}[m])
    axs[1].set_xticks(range(2))
    axs[1].set_xticklabels(["full sampling", "hybrid sampling"])
    axs[1].set_ylabel("fraction above threshold")
    axs[1].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_shares.pdf"))
    plt.close(fig)


def fig_alloc():
    a = T("alloc_series")
    fig, axs = plt.subplots(2, 3, figsize=(15, 7), sharey="row")
    for i, c in enumerate(("improvement", "correlation")):
        for j, dim in enumerate((16, 64, 100)):
            h = a[(a.cfg == c) & (a.dimension == dim)]
            ax = axs[i, j]
            for k, lab in (("uni", "univariate"), ("tree", "tree"), ("scaf", "scaffold")):
                ax.plot(h["gen"], h[f"a_{k}"], color=COL[k], lw=2, label=lab)
            ax.axhline(1 / 3, color="k", lw=0.6, ls=":")
            ax.set_xlabel(f"generation (n={dim})")
        axs[i, 0].set_ylabel(f"share of N, {LAB[c]}")
    axs[0, 0].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_alloc.pdf"))
    plt.close(fig)


def fig_rates():
    a = T("alloc_series")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    for j, dim in enumerate((16, 64, 100)):
        h = a[(a.cfg == "uniform") & (a.dimension == dim) & (a.gen >= 1)]
        for k, lab in (("uni", "univariate"), ("tree", "tree"), ("scaf", "scaffold")):
            axs[j].plot(h["gen"], h[f"r_{k}"], color=COL[k], lw=2, label=lab)
        axs[j].set_xlabel(f"generation (n={dim})")
    axs[0].set_ylabel("fraction above threshold (uniform split)")
    axs[0].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_rates.pdf"))
    plt.close(fig)


def fig_corr():
    a = T("alloc_series")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    for j, dim in enumerate((16, 64, 100)):
        h = a[(a.cfg == "correlation") & (a.dimension == dim)]
        for k, lab in (("uni", "univariate"), ("tree", "tree"), ("scaf", "scaffold")):
            axs[j].plot(h["gen"], h[f"c_{k}"], color=COL[k], lw=2, label=lab)
        axs[j].set_xlabel(f"generation (n={dim})")
    axs[0].set_ylabel("Spearman correlation, log-prob vs fitness")
    axs[0].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_corr.pdf"))
    plt.close(fig)


def fig_anytime():
    e = T("tri_efficiency")
    nm = T("ref_names").iloc[0]
    sty = {"baseline": ("baseline", COL["baseline"], "-"), "SG R+": ("SG R$+$", COL["SG R+"], "-"), nm["best"]: (LAB.get(nm["best"], nm["best"]), COL[nm["best"]], "-"),
           "uniform": ("uniform", COL["uniform"], "-"), "improvement": ("improvement", COL["improvement"], "-"), "scaf_only": ("scaffold only", COL["scaf_only"], "-"),
           "hyb_improvement": ("hybrid, improvement", COL["hyb_improvement"], "-"), "P3": ("P3", COL["P3"], "--"), "LT-GOMEA": ("LT-GOMEA", COL["LT-GOMEA"], "--")}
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


def fig_anytime_regimes():
    e = T("tri_efficiency")
    sty = {"baseline": COL["baseline"], "SG R+": COL["SG R+"], "tree_scaf": COL["tree_scaf"], "uniform": COL["uniform"], "improvement": COL["improvement"],
           "scaf_only": COL["scaf_only"], "hyb_improvement": COL["hyb_improvement"], "P3": COL["P3"], "LT-GOMEA": COL["LT-GOMEA"]}
    for d, p in REGS:
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        for c, color in sty.items():
            h = e[(e.cfg == c) & (e.dimension == d) & (e.pop_mult == p)]
            if h.empty:
                continue
            ax.plot(BUDGETS, [h[f"s@{b}"].iloc[0] for b in BUDGETS], "--" if c in ("P3", "LT-GOMEA") else "-", color=color, lw=2.2, label=LAB.get(c, c))
        ax.set_xscale("log")
        ax.set_xlabel("evaluations")
        ax.set_ylabel("success rate")
        ax.set_ylim(-0.02, 1.02)
        if (d, p) == REGS[0]:
            ax.legend(frameon=False, fontsize=9, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"fig_anytime_{d}_{p}.pdf"))
        plt.close(fig)


def fig_trunc(pre="trunc", ylab="Boltzmann $-$ truncation"):
    """Boltzmann minus truncation (same configuration): by regime (heat map) and per function (mean over the eight configurations)."""
    r = T(pre + "_regimes")
    M = r.pivot(index="cfg", columns=["dimension", "pop_mult"], values="diff").reindex(CFGS)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    im = ax.imshow(M.values, aspect="auto", cmap="RdBu", vmin=-0.2, vmax=0.2)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"{d}/{p}$n$" for d, p in M.columns])
    ax.set_yticks(range(len(CFGS)))
    ax.set_yticklabels([LAB[c] for c in CFGS])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M.values[i, j]:+.2f}", ha="center", va="center", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="success: " + ylab)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"fig_{pre}_regime.pdf"))
    plt.close(fig)
    pf = T(pre + "_per_function", index_col=0)["mean"].sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.barh([f"f{i} {FN_NAMES[i]}" for i in pf.index], pf.values, color=["#b2182b" if v < 0 else "#2166ac" for v in pf.values])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("success: " + ylab + " (mean of the eight configurations)")
    ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"fig_{pre}_function.pdf"))
    plt.close(fig)


def fig_mpc():
    """How often the MPC of each model is added / already in the population, by regime (hybrid, improvement) and by function (all configurations)."""
    r = T("mpc_by_cfg_regime")
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
    x = np.arange(6)
    for ax, (nm, lab) in zip(axs, (("uni", "univariate"), ("tree", "tree"), ("scaf", "scaffold"))):
        h = r[r.cfg == "hyb_improvement"].set_index(["dimension", "pop_mult"]).reindex(REGS)
        ax.bar(x - 0.2, h[f"added_{nm}"], 0.4, color="#1b7837", label="MPC added (new)")
        ax.bar(x + 0.2, h[f"inpop_{nm}"], 0.4, color="#bbbbbb", label="already in population")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{d}/{p}$n$" for d, p in REGS], rotation=45)
        ax.set_xlabel(lab + " model")
    axs[0].set_ylabel("fraction of generations")
    axs[0].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_mpc_rates.pdf"))
    plt.close(fig)
    f = T("mpc_by_function")
    f = f[f.dimension == 64].set_index("function_id")
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ids = list(f.index)
    ax.barh([f"f{i} {FN_NAMES[i]}" for i in ids], [max(f.loc[i, "added_uni"], f.loc[i, "added_tree"], f.loc[i, "added_scaf"]) for i in ids], color="#1b7837", label="most frequent model")
    ax.barh([f"f{i} {FN_NAMES[i]}" for i in ids], [f.loc[i, "any_best"] for i in ids], height=0.4, color="#d95f02", label="an added MPC is the generation best")
    ax.set_xlabel("fraction of generations ($n=64$, mean over configurations and runs)")
    ax.tick_params(axis="y", labelsize=9)
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_mpc_fn_stats.pdf"))
    plt.close(fig)


def fig_beta():
    fig_trunc("beta", "$\\beta=2$ $-$ $\\beta=1.5$")


def main():
    for f in ((fig_mpc, lambda: fig_trunc("mpc", "E23 $-$ E22")) if os.path.exists(os.path.join(TAB, "mpc_regimes.csv")) else ()) + ((fig_trunc,) if os.path.exists(os.path.join(TAB, "trunc_regimes.csv")) else ()) + ((fig_beta,) if os.path.exists(os.path.join(TAB, "beta_regimes.csv")) else ()) + (fig_anytime_regimes, fig_configs, fig_regime, fig_per_function, fig_regime_functions, fig_shares, fig_alloc, fig_rates, fig_corr, fig_anytime):
        f()
        print("done", getattr(f, "__name__", "fig"))


if __name__ == "__main__":
    main()
