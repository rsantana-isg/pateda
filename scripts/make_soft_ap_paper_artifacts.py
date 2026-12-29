#!/usr/bin/env python3
"""
Figures, tables and statistics of the experimental section of the soft-AP paper
(conf_papers/Soft_AffEDAs/Soft_AffEDA_2026_v2.tex).

Positional arguments (all optional):

    python3 scripts/make_soft_ap_paper_artifacts.py [overlap_dir] [cardinality_dir] [paper_dir]

    overlap_dir      folder with the sap_*.dat files of the binary study   (default results/soft_ap_overlap)
    cardinality_dir  folder with the sap_*.dat files of the cardinality study
                                                                            (default results/soft_ap_cardinality)
    paper_dir        folder of the paper                          (default ../../conf_papers/Soft_AffEDAs)

Writes, inside paper_dir:
    figs/fig_ovtrap5_evals.pdf          evaluations to the optimum against n (overlapping Trap-5, 400n)
    figs/fig_cardinality_success.pdf    success rate against population for three (n, c) cells
    tables/tab_ovtrap5_success.tex      success rate, overlapping Trap-5, populations 200n and 400n
    tables/tab_control_ising.tex        non-overlapping Trap-5 and Ising
    tables/tab_cardinality_minpop.tex   smallest population with >= 90% success against cardinality
    tables/tab_time.tex                 computational cost
    tables/stats_summary.txt            Kruskal-Wallis / Dunn-Holm results quoted in the text,
                                        scaling exponents and the other numbers used in the text

Every number in the experimental section comes from these files.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_soft_ap_overlap as A                     # noqa: E402

ORDER = ["apsoft_graph", "apmargin_graph", "apknn_graph", "affeda", "umda", "tree", "ebna_bic"]
TEX = {"apsoft_graph": r"FAP\_Softmax", "apmargin_graph": r"OAP\_Margin",
       "apknn_graph": r"AP\_Exemplar\_KNN", "affeda": r"Aff-EDA", "umda": "UMDA",
       "tree": "Tree-EDA", "ebna_bic": "EBNA"}
PLAIN = {k: v.replace("\\_", "_") for k, v in TEX.items()}
STYLE = {  # colour, marker, linestyle
    "apknn_graph": ("#0b3d91", "o", "-"), "apsoft_graph": ("#3b82f6", "s", "-"),
    "apmargin_graph": ("#93c5fd", "^", "-"), "affeda": ("#6b7280", "D", "--"),
    "umda": ("#9ca3af", "x", ":"), "tree": ("#16a34a", "v", "--"), "ebna_bic": ("#dc2626", "P", "-."),
}
THRESH = 0.9


def load(d):
    r = A.parse_results(d)
    r["n"] = r["n"].astype(int)
    if "card" in r:
        r["c"] = r["card"].astype(int)
    return r


def bold_best(vals, fmt, best):
    out = []
    for v in vals:
        s = fmt(v)
        out.append(r"\textbf{" + s + "}" if best is not None and v == best else s)
    return out


# ---------------------------------------------------------------- tables
def table_ovtrap5(o, path):
    o = o.copy()
    o["f"] = o["pop"] // o["n"]
    ns = sorted(o["n"].unique())
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Success rate (\%) on overlapping Trap-5 with population $N=200n$ and $N=400n$ "
         r"(20 runs per cell). The best value of each column is in bold.}",
         r"\label{tab:ovtrap5}", r"\setlength{\tabcolsep}{4pt}", r"\footnotesize",
         r"\begin{tabular}{l" + "c" * len(ns) + "}", r"\toprule",
         " & " + " & ".join(f"$n={n}$" for n in ns) + r" \\"]
    for f in (200, 400):
        L += [r"\midrule", r"\multicolumn{%d}{l}{\emph{$N=%dn$}} \\" % (len(ns) + 1, f)]
        s = o[o["f"] == f].groupby(["alg", "n"])["success"].mean().mul(100).round().astype(int).unstack("n")
        best = {n: s[n].max() for n in ns}
        for a in ORDER:
            cells = bold_best(list(s.loc[a, ns]), lambda v: f"{v:d}", None)
            cells = [(r"\textbf{%d}" % s.loc[a, n]) if s.loc[a, n] == best[n] and best[n] > 0 else f"{s.loc[a, n]:d}"
                     for n in ns]
            L.append(TEX[a] + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(path, "w").write("\n".join(L) + "\n")


def table_control_ising(r, path):
    cols = [("trap5-60", 12000, "T60"), ("trap5-100", 20000, "T100"),
            ("ising-SG_100_1", 5000, "S1"), ("ising-SG_100_2", 5000, "S2")]
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Non-overlapping Trap-5 with $n=60$ (T60, $N=12000$) and $n=100$ (T100, $N=20000$): "
         r"success rate (\%). Ising instances SG\_100\_1 (S1) and SG\_100\_2 (S2), $N=5000$: success rate "
         r"(\%) of reaching the best-known value (136 and 142) and mean best fitness. 20 runs per cell.}",
         r"\label{tab:control}", r"\setlength{\tabcolsep}{3pt}", r"\footnotesize",
         r"\begin{tabular}{lcccc}", r"\toprule",
         r" & T60 & T100 & S1 & S2 \\", r"\midrule"]
    data = {}
    for pr, pop, key in cols:
        d = r[(r["problem"] == pr) & (r["pop"] == pop)]
        data[key] = d.groupby("alg").agg(s=("success", "mean"), b=("best", "mean"))
    for a in ORDER:
        cells = []
        for pr, pop, key in cols:
            s = data[key].loc[a, "s"] * 100
            best_s = data[key]["s"].max() * 100
            txt = f"{s:.0f}"
            if key.startswith("S"):
                txt += f" ({data[key].loc[a, 'b']:.1f})"
            cells.append(r"\textbf{" + txt + "}" if abs(s - best_s) < 1e-9 and best_s > 0 else txt)
        L.append(TEX[a] + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(path, "w").write("\n".join(L) + "\n")


def minpop_table(c, path):
    rows = {}
    for (n, a, cc), d in c.groupby(["n", "alg", "c"]):
        s = d.groupby("pop")["success"].mean()
        ok = s[s >= THRESH]
        rows[(n, a, cc)] = int(ok.index.min()) if len(ok) else -int(d["pop"].max())
    ns = sorted(c["n"].unique())
    cs = sorted(c["c"].unique())

    def fmt(v):
        if v < 0:
            return r"$>$" + (f"{-v // 1000}k")
        return f"{v // 1000}k" if v >= 1000 else str(v)

    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Smallest population (in thousands) with success rate $\geq 90\%$ on the overlapping "
         r"generalized 3-deceptive function, for cardinality $c$ and $n=21$ or $n=41$ (20 runs per cell). "
         r"$>$ means that no population of the grid reached it (the number is the largest population tried).}",
         r"\label{tab:cardinality}", r"\setlength{\tabcolsep}{2.5pt}", r"\scriptsize",
         r"\begin{tabular}{l" + "c" * (len(ns) * len(cs)) + "}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{%d}{c}{$n=%d$}" % (len(cs), n) for n in ns) + r" \\",
         " & " + " & ".join(f"$c{{=}}{cc}$" for n in ns for cc in cs) + r" \\", r"\midrule"]
    for a in ORDER:
        cells = []
        for n in ns:
            for cc in cs:
                v = rows[(n, a, cc)]
                best = min([abs(rows[(n, b, cc)]) if rows[(n, b, cc)] > 0 else 10**9 for b in ORDER])
                cell = fmt(v)
                if v > 0 and v == best and cc > 2:
                    cell = r"\textbf{" + cell + "}"
                cells.append(cell)
        L.append(TEX[a] + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(path, "w").write("\n".join(L) + "\n")
    return rows


def table_time(r, c, path):
    """r: all runs of the binary study; c: all runs of the cardinality study."""
    allr = pd.concat([r, c])
    big = r[(r["problem"] == "ovtrap5-101") & (r["pop"] == 40400)]
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Computational cost. Mean wall-clock time per run over all runs of the study (8260 runs), "
         r"and mean time of the runs on overlapping Trap-5 with $n=101$, $N=40400$.}",
         r"\label{tab:time}", r"\setlength{\tabcolsep}{4pt}", r"\footnotesize",
         r"\begin{tabular}{lrrr}", r"\toprule",
         r" & all runs (s) & $n{=}101$ (s) & total CPU (h) \\", r"\midrule"]
    g = allr.groupby("alg")["time"].agg(["mean", "sum"])
    b = big.groupby("alg")["time"].mean()
    for a in ORDER:
        L.append(f"{TEX[a]} & {g.loc[a, 'mean']:.0f} & {b.loc[a]:.0f} & {g.loc[a, 'sum'] / 3600:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(path, "w").write("\n".join(L) + "\n")
    return g, b


# --------------------------------------------------------------- figures
def figure_evals(o, path, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10})
    d = o[(o["pop"] == 400 * o["n"]) & (o["success"] == 1)]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for a in ["apknn_graph", "apsoft_graph", "ebna_bic"]:
        g = d[d["alg"] == a].groupby("n")["evals_first_hit"].agg(["mean", "std", "count"])
        succ = o[(o["alg"] == a) & (o["pop"] == 400 * o["n"])].groupby("n")["success"].mean()
        g = g[succ.loc[g.index] >= 0.5]
        col, mk, ls = STYLE[a]
        ax.errorbar(g.index, g["mean"], yerr=g["std"], color=col, marker=mk, ls=ls, capsize=2,
                    label=PLAIN[a])
        sl = np.polyfit(np.log(g.index.values), np.log(g["mean"].values), 1)[0]
        out.append(f"scaling exponent of evaluations to the optimum at N=400n, {PLAIN[a]}: n^{sl:.2f} "
                   f"(points: {', '.join(f'n={n}: {m/1000:.0f}k' for n, m in g['mean'].items())})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([21, 41, 61, 81, 101])
    ax.set_xticklabels([21, 41, 61, 81, 101])
    ax.minorticks_off()
    yt = [2e4, 5e4, 1e5, 2e5, 4e5]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{int(v / 1000)}k" for v in yt])
    ax.set_ylim(1.6e4, 6.5e5)
    ax.set_xlabel("Problem size $n$")
    ax.set_ylabel("Evaluations to the optimum")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_cardinality(c, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10})
    cells = [(21, 4), (21, 5), (41, 4)]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), sharey=True)
    for ax, (n, cc) in zip(axes, cells):
        for a in ORDER:
            d = c[(c["n"] == n) & (c["c"] == cc) & (c["alg"] == a)]
            s = d.groupby("pop")["success"].mean().mul(100)
            col, mk, ls = STYLE[a]
            ax.plot(s.index, s.values, color=col, marker=mk, ls=ls, ms=4, lw=1.3, label=PLAIN[a])
        ax.set_xscale("log")
        ax.set_xlabel("Population size")
        ax.text(0.04, 0.9, f"$n={n}$, $c={cc}$", transform=ax.transAxes, fontsize=10)
        ax.set_ylim(-4, 104)
    axes[0].set_ylabel("Success rate (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.19, 1, 1))
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------ statistics
def kw_dunn(d, label, out, pairs):
    import scikit_posthocs as sp
    groups = [d[d["alg"] == a]["cost"].values for a in ORDER]
    H, p = stats.kruskal(*groups)
    P = sp.posthoc_dunn(groups, p_adjust="holm")
    P.index = P.columns = ORDER
    txt = f"{label}: KW H={H:.1f}, p={p:.1e}; Dunn-Holm: " + ", ".join(
        f"{PLAIN[a]} vs {PLAIN[b]} p={P.loc[a, b]:.2g}" for a, b in pairs)
    out.append(txt)


def main():
    od = sys.argv[1] if len(sys.argv) > 1 else "results/soft_ap_overlap"
    cd = sys.argv[2] if len(sys.argv) > 2 else "results/soft_ap_cardinality"
    pd_ = sys.argv[3] if len(sys.argv) > 3 else "../../conf_papers/Soft_AffEDAs"
    os.makedirs(os.path.join(pd_, "figs"), exist_ok=True)
    os.makedirs(os.path.join(pd_, "tables"), exist_ok=True)
    out = []

    r = load(od)
    c = load(cd)
    o = r[r["problem"].str.startswith("ovtrap5")].copy()
    out.append(f"runs: binary study {len(r)}, cardinality study {len(c)}; "
               f"cells with 20 runs: {int((r.groupby(['problem', 'pop', 'alg']).size() == 20).all())}, "
               f"{int((c.groupby(['problem', 'pop', 'alg']).size() == 20).all())}")

    table_ovtrap5(o, os.path.join(pd_, "tables", "tab_ovtrap5_success.tex"))
    table_control_ising(r, os.path.join(pd_, "tables", "tab_control_ising.tex"))
    rows = minpop_table(c, os.path.join(pd_, "tables", "tab_cardinality_minpop.tex"))
    g, b = table_time(r, c, os.path.join(pd_, "tables", "tab_time.tex"))
    out.append("time per run, all runs (s): " + ", ".join(f"{PLAIN[a]} {g.loc[a, 'mean']:.0f}" for a in ORDER))
    out.append(f"total CPU hours: {pd.concat([r, c])['time'].sum() / 3600:.0f}; longest run: "
               f"{pd.concat([r, c])['time'].max():.0f} s")
    figure_evals(o, os.path.join(pd_, "figs", "fig_ovtrap5_evals.pdf"), out)
    figure_cardinality(c, os.path.join(pd_, "figs", "fig_cardinality_success.pdf"))

    # statistics quoted in the text
    pairs = [("apknn_graph", "ebna_bic"), ("apknn_graph", "affeda"), ("apknn_graph", "apsoft_graph"),
             ("apknn_graph", "apmargin_graph"), ("apsoft_graph", "ebna_bic")]
    o["f"] = o["pop"] // o["n"]
    for f in (200, 400):
        for n in (21, 41, 61, 81, 101):
            kw_dunn(o[(o["n"] == n) & (o["f"] == f)], f"ovtrap5 n={n} N={f}n", out, pairs)
    for pr, pop in (("trap5-60", 12000), ("trap5-100", 20000), ("ising-SG_100_1", 5000), ("ising-SG_100_2", 5000)):
        kw_dunn(r[(r["problem"] == pr) & (r["pop"] == pop)], f"{pr} N={pop}", out,
                pairs + [("ebna_bic", "tree"), ("ebna_bic", "affeda")])
    for (n, cc, pop) in ((21, 3, 5000), (21, 4, 20000), (21, 4, 50000), (21, 5, 50000), (21, 5, 100000),
                         (41, 3, 50000), (41, 4, 100000), (41, 5, 100000)):
        kw_dunn(c[(c["n"] == n) & (c["c"] == cc) & (c["pop"] == pop)], f"gdecep n={n} c={cc} N={pop}", out, pairs)
    out.append("smallest population with success >= 90% (negative = none up to |value|): " +
               "; ".join(f"n={n} {PLAIN[a]} c={cc}: {v}" for (n, a, cc), v in sorted(rows.items())))
    open(os.path.join(pd_, "tables", "stats_summary.txt"), "w").write("\n".join(out) + "\n")
    print("\n".join(out[:6]))
    print(f"written to {pd_}/figs and {pd_}/tables")


if __name__ == "__main__":
    main()
