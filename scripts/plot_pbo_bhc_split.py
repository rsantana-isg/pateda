"""
plot_pbo_bhc_split.py -- figures of the E19 report (reads results/pbo_bhc_split_report/tables).  PDF, no titles, large fonts.
Usage: python3 scripts/plot_pbo_bhc_split.py     (after scripts/analyze_pbo_bhc_split.py)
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
REP = os.path.join(_ROOT, "results", "pbo_bhc_split_report")
TAB, FIG = os.path.join(REP, "tables"), os.path.join(REP, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "legend.fontsize": 11, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
T = lambda n, **k: pd.read_csv(os.path.join(TAB, n + ".csv"), **k)
VARIANTS = ["f20", "f50", "f67", "split", "splitq5"]
SHARES = ["fit", "ihd"]
REGS = [(16, 10), (16, 50), (64, 10), (64, 50), (100, 10), (100, 50)]
VL = {"f20": "fixed 20% sampled", "f50": "fixed 50% sampled", "f67": "fixed 67% sampled", "split": "adaptive (worst)", "splitq5": "adaptive (median)"}
COL = {"baseline": "#555555", "SG R+": "#7570b3", "f20": "#fdae6b", "f50": "#fd8d3c", "f67": "#d95f02", "split": "#1b7837", "splitq5": "#74c476",
       "best": "#1f78b4", "P3": "#e7298a", "LT-GOMEA": "#a6761d", "full": "#1f78b4", "part": "#e6ab02", "bhc": "#d95f02"}


def cfg_color(cfg):
    return COL.get(cfg.split("-")[0], "#555555")


def fig_configs():
    t = T("split_configs").sort_values("diff_base")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    ax.errorbar(t["diff_base"], y, xerr=[t["diff_base"] - t["lo"], t["hi"] - t["diff_base"]], fmt="none", ecolor="#999", capsize=2)
    ax.scatter(t["diff_base"], y, c=[cfg_color(c) for c in t["cfg"]], s=45, zorder=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(t["cfg"], fontsize=11)
    ax.set_xlabel("success change over the baseline (rtr+hyb50w), function level")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_configs.pdf"))
    plt.close(fig)


def fig_fraction():
    """success against the share of the generation given to BHC (fixed splits: 0 = baseline, 1/3, 1/2, 4/5; adaptive: realised mean share)."""
    c = T("split_configs").set_index("cfg")
    d = T("dynamics_by_cfg", index_col=0)
    dd = T("split_dim_variants").set_index("dimension")
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axs[0]
    for s, ls in zip(SHARES, ("-", "--")):
        xs = [0.0] + [d.loc[f"{v}-{s}", "bhc_frac"] for v in ("f67", "f50", "f20")]
        ys = [c.loc["baseline", "succ"]] + [c.loc[f"{v}-{s}", "succ"] for v in ("f67", "f50", "f20")]
        ax.plot(xs, ys, ls, color=COL["f67"], marker="o", lw=2, label=f"fixed splits, {s}")
        for v, mk in (("split", "s"), ("splitq5", "^")):
            ax.scatter(d.loc[f"{v}-{s}", "bhc_frac"], c.loc[f"{v}-{s}", "succ"], color=COL[v], marker=mk, s=80, zorder=3, label=f"{VL[v]}, {s}")
    ax.axhline(c.loc["SG R+", "succ"], color=COL["SG R+"], lw=1, ls=":")
    ax.text(0.005, c.loc["SG R+", "succ"] + 0.003, "SG R$+$", color=COL["SG R+"], fontsize=11)
    ax.set_xlabel("share of the generation given to BHC")
    ax.set_ylabel("success rate (mean over 25 functions)")
    ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    ax = axs[1]
    xs = [0.0, 1 / 3, 0.5, 0.8]
    for dim, mk in ((16, "o"), (64, "s"), (100, "^")):
        r = dd.loc[dim]
        ax.plot(xs, [r["baseline"], r["f67"], r["f50"], r["f20"]], marker=mk, lw=2, label=f"n={dim}")
    ax.set_xlabel("share of the generation given to BHC (fixed splits, both rules)")
    ax.set_ylabel("success rate")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_fraction.pdf"))
    plt.close(fig)


def _rows(r):
    out = [("baseline", r.loc["baseline"].values.astype(float), "baseline (rtr+hyb50w)"), ("SG R+", r.loc["SG R+"].values.astype(float), "SG R$+$")]
    return out


def fig_regime():
    r = T("split_regime_variants")
    ref = T("ref_regime", index_col=0)
    rows = [("baseline", ref.loc["baseline"].values.astype(float), "baseline (rtr+hyb50w)"), ("SG R+", ref.loc["SG R+"].values.astype(float), "SG R$+$")]
    for v in VARIANTS:
        rows.append((v, np.array([r[(r.dimension == d) & (r.pop_mult == p)][v].iloc[0] for d, p in REGS]), VL[v] + " (mean of fit, ihd)"))
    rows += [("P3", ref.loc["P3"].values.astype(float), "P3"), ("LT-GOMEA", ref.loc["LT-GOMEA"].values.astype(float), "LT-GOMEA")]
    fig, ax = plt.subplots(figsize=(13.5, 4.9))
    w = 0.085
    for k, (key, v, lab) in enumerate(rows):
        ax.bar(np.arange(6) + (k - 4.5) * w, v, w, color=COL[key], label=lab)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"n={d}, pop {p}n" for d, p in REGS], rotation=12)
    ax.set_ylabel("success rate (mean over 25 functions)")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.33), fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_regime.pdf"))
    plt.close(fig)


def _heat(M, path, figsize=(9.5, 9), fs=8, seps=(1.5, 6.5)):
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
    M = pd.DataFrame({"baseline": pf["baseline"], "SG R+": pf["SG R+"]})
    for v in VARIANTS:
        M[v] = pf[v]
    M["P3"] = ref["P3"]
    M["LT-GOMEA"] = ref["LT-GOMEA"]
    return M


def fig_per_function():
    _heat(_matrix(T("split_per_function", index_col=0), T("ref_per_function", index_col=0)), os.path.join(FIG, "fig_per_function.pdf"))


def fig_regime_functions():
    cells = T("split_cells", index_col=[0, 1, 2])
    ref = T("ref_cells", index_col=[0, 1, 2])
    for d, p in REGS:
        c = cells.xs((d, p), level=("dimension", "pop_mult"))
        r = ref.xs((d, p), level=("dimension", "pop_mult"))
        pf = pd.DataFrame({"baseline": c["baseline"], "SG R+": c["SG R+"]})
        for v in VARIANTS:
            pf[v] = c[[f"{v}-{s}" for s in SHARES]].mean(axis=1)
        _heat(_matrix(pf, r), os.path.join(FIG, f"fig_regime_{d}_{p}.pdf"))


def fig_rules():
    F = T("split_per_function_all", index_col=0)
    M = pd.DataFrame({f"{v}-{s}": F[f"{v}-{s}"] for s in SHARES for v in VARIANTS})
    M["baseline"] = F["baseline"]
    _heat(M, os.path.join(FIG, "fig_fn_cfg.pdf"), figsize=(9.5, 9), seps=(4.5, 9.5))


def fig_alloc():
    a = T("alloc_series")
    fig, axs = plt.subplots(2, 3, figsize=(15, 7), sharey="row")
    for i, v in enumerate(("split", "splitq5")):
        for j, dim in enumerate((16, 64, 100)):
            h = a[(a.variant == v) & (a.dimension == dim)]
            ax = axs[i, j]
            for k, lab in (("full", "full sampling"), ("part", "partial sampling"), ("bhc", "BHC")):
                ax.plot(h["gen"], h[k], color=COL[k], lw=2, label=lab)
            ax.axhline(1 / 3, color="k", lw=0.6, ls=":")
            ax.set_ylim(0.15, 0.55)
            ax.set_xlabel(f"generation (n={dim})")
        axs[i, 0].set_ylabel(f"share of N, {VL[v]}")
    axs[0, 0].legend(frameon=False, fontsize=10, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_alloc.pdf"))
    plt.close(fig)


def fig_rates():
    a = T("alloc_series")
    fig, axs = plt.subplots(2, 3, figsize=(15, 7), sharey="row")
    for i, v in enumerate(("split", "splitq5")):
        for j, dim in enumerate((16, 64, 100)):
            h = a[(a.variant == v) & (a.dimension == dim) & (a.gen >= 1)]
            ax = axs[i, j]
            for k, lab in (("full", "full sampling"), ("part", "partial sampling"), ("bhc", "BHC")):
                ax.plot(h["gen"], h[f"rate_{k}"], color=COL[k], lw=2, label=lab)
            ax.set_ylim(0, 1.02)
            ax.set_xlabel(f"generation (n={dim})")
        axs[i, 0].set_ylabel(f"cumulative improvement rate, {VL[v]}")
    axs[0, 0].legend(frameon=False, fontsize=10, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_rates.pdf"))
    plt.close(fig)


def fig_anytime():
    e = T("split_efficiency")
    nm = T("ref_names").iloc[0]
    sty = {"baseline": ("baseline", COL["baseline"], "-"), "SG R+": ("SG R$+$", COL["SG R+"], "-"), nm["best_f20"]: (nm["best_f20"], COL["f20"], "-"),
           nm["best_f67"]: (nm["best_f67"], COL["f67"], "-"), nm["best_split"]: (nm["best_split"], COL["split"], "-"),
           nm["best_splitq5"]: (nm["best_splitq5"], COL["splitq5"], "-"), "P3": ("P3", COL["P3"], "--"), "LT-GOMEA": ("LT-GOMEA", COL["LT-GOMEA"], "--")}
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
    g = T("dynamics_by_variant_dim")
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    x = np.arange(3)
    for k, v in enumerate(VARIANTS):
        h = g[g.variant == v].set_index("dimension").loc[[16, 64, 100]]
        axs[0].bar(x + (k - 2) * 0.16, h["accept_rate"], 0.15, color=COL[v], label=VL[v])
        axs[1].bar(x + (k - 2) * 0.16, h["insert_frac"], 0.15, color=COL[v])
    for ax, yl in zip(axs, ("accepted BHC moves per BHC evaluation", "fraction of offspring that enter the population")):
        ax.set_xticks(x)
        ax.set_xticklabels(["n=16", "n=64", "n=100"])
        ax.set_ylabel(yl)
    axs[0].legend(frameon=False, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_dynamics.pdf"))
    plt.close(fig)


def main():
    for f in (fig_configs, fig_fraction, fig_regime, fig_per_function, fig_regime_functions, fig_rules, fig_alloc, fig_rates, fig_anytime, fig_dynamics):
        f()
        print("done", f.__name__)


if __name__ == "__main__":
    main()
