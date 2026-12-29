#!/usr/bin/env python3
"""
Analyze the outputs of the soft-AP optimization experiments
(scripts/run_soft_ap_overlap.py, launched by slurm/launch_soft_ap_overlap.py).

Positional arguments (all optional):

    python3 scripts/analyze_soft_ap_overlap.py [results_dir] [out_dir]

    results_dir  folder with the sap_*.dat files            (default results/soft_ap_overlap)
    out_dir      where CSV / LaTeX / figures are written     (default results/soft_ap_overlap_analysis)

Produces
    runs.csv                 one row per run (parsed from the RESULT lines)
    summary.csv              per (problem, pop, algorithm): runs, success rate, evaluations to the
                             target (mean/std over successful runs), best fitness, time
    stats.csv                Kruskal-Wallis p-value per (problem, pop) on the "cost" measure
                             (evaluations to the target; failed runs are charged the full budget
                             pop*(n_gen+1)), plus Dunn post hoc p-values (Bonferroni) when
                             scikit-posthocs is installed
    table_<problem>.tex      LaTeX table per problem: rows = algorithms, columns = population size,
                             cells = success rate (evaluations to the target, mean +- std, in
                             thousands); the best success rate per column is in bold
    fig_<problem>.pdf        success rate against population size, one line per algorithm
                             (no title; the caption goes in the paper)
    scaling_cardinality.csv, table_scaling_n<n>.tex, fig_scaling_n<n>.pdf
                             only for the cardinality study (problem gdecep3ov-<n>-c<c>): the
                             smallest population with success >= 90% per algorithm and cardinality
"""
import glob
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

LABELS = {
    "apsoft_graph": "FAP\\_Softmax", "apmargin_graph": "OAP\\_Margin",
    "apknn_graph": "AP\\_Exemplar\\_KNN", "apsoft_ktree": "FAP\\_Softmax (k-tree)",
    "apmargin_ktree": "OAP\\_Margin (k-tree)", "apknn_ktree": "AP\\_Exemplar\\_KNN (k-tree)",
    "affeda": "Aff-EDA (hard AP)", "jt_random_graph": "JT\\_Screen\\_Random",
    "jt_scaffold": "JT\\_Scaffold", "umda": "UMDA", "tree": "Tree-EDA",
    "ebna_bic": "EBNA", "mnfdag": "MN-FDA-G",
}
ORDER = list(LABELS)
STR_FIELDS = ("alg", "weighting", "problem")


def parse_results(results_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "sap_*.dat"))):
        with open(path) as fh:
            line = [l for l in fh if l.startswith("RESULT,")]
        if not line:
            continue
        d = dict(kv.split("=", 1) for kv in line[-1].strip().split(",")[1:])
        rows.append({k: (v if k in STR_FIELDS else float(v)) for k, v in d.items()})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in ("seed", "n", "pop", "n_gen", "k", "success", "gen_found"):
        df[c] = df[c].astype(int)
    df["budget"] = df["pop"] * (df["n_gen"] + 1)
    # cost = evaluations to the target; failed runs are charged the full budget
    df["cost"] = np.where(df["success"] == 1, df["evals_first_hit"], df["budget"])
    return df


def summarize(df):
    keys = ["problem", "pop", "alg"]
    out = df.groupby(keys).agg(runs=("seed", "count"), success=("success", "mean"),
                               best_mean=("best", "mean"), best_std=("best", "std"),
                               time_mean=("time", "mean")).reset_index()
    ev = df[df["success"] == 1].groupby(keys)["evals_first_hit"].agg(
        evals_mean="mean", evals_std="std").reset_index()
    out = out.merge(ev, on=keys, how="left")
    out["alg_order"] = out["alg"].map({a: i for i, a in enumerate(ORDER)})
    return out.sort_values(["problem", "pop", "alg_order"]).drop(columns="alg_order")


def statistics(df):
    from scipy import stats as st
    try:
        import scikit_posthocs as sp
    except ImportError:
        sp = None
        print("scikit-posthocs not installed: Dunn post hoc test skipped", file=sys.stderr)
    rows = []
    for (problem, pop), sub in df.groupby(["problem", "pop"]):
        groups = {a: s["cost"].values for a, s in sub.groupby("alg") if len(s) > 1}
        if len(groups) < 2:
            continue
        try:
            h, p = st.kruskal(*groups.values())
        except ValueError:                      # all values identical
            h, p = np.nan, 1.0
        rows.append({"problem": problem, "pop": pop, "test": "kruskal", "algs": len(groups),
                     "H": h, "p": p})
        if sp is not None and p < 0.05:
            d = sp.posthoc_dunn(list(groups.values()), p_adjust="bonferroni")
            names = list(groups)
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    rows.append({"problem": problem, "pop": pop,
                                 "test": f"dunn:{names[i]}|{names[j]}", "algs": len(groups),
                                 "H": np.nan, "p": float(d.iloc[i, j])})
    return pd.DataFrame(rows)


SCALING_THRESHOLD = 0.9          # success rate defining "solved" in the scaling summary


def scaling_summary(summary):
    """For the cardinality study (problem gdecep3ov-<n>-c<c>): per (n, algorithm, c), the smallest
    population of the grid with success rate >= SCALING_THRESHOLD (NaN if none up to the largest)."""
    s = summary[summary["problem"].str.startswith("gdecep3ov-")].copy()
    if s.empty:
        return s
    s["n"] = s["problem"].str.extract(r"-(\d+)-c")[0].astype(int)
    s["c"] = s["problem"].str.extract(r"-c(\d+)$")[0].astype(int)
    rows = []
    for (n, alg, c), d in s.groupby(["n", "alg", "c"]):
        ok = d[d["success"] >= SCALING_THRESHOLD]
        rows.append({"n": n, "alg": alg, "c": c,
                     "min_pop": ok["pop"].min() if len(ok) else np.nan,
                     "max_pop_tested": d["pop"].max(), "best_success": d["success"].max()})
    return pd.DataFrame(rows)


def scaling_latex(sc, n, path):
    sub = sc[sc["n"] == n]
    cs = sorted(sub["c"].unique())
    lines = [r"\begin{table}[t]", r"\centering", r"\setlength{\tabcolsep}{10pt}", r"\small",
             r"\begin{tabular}{l" + "c" * len(cs) + "}", r"\toprule",
             "Algorithm & " + " & ".join(f"$c={c}$" for c in cs) + r" \\", r"\midrule"]
    for a in [a for a in ORDER if a in set(sub["alg"])]:
        cells = []
        for c in cs:
            r = sub[(sub["alg"] == a) & (sub["c"] == c)]
            if r.empty:
                cells.append("--")
            elif np.isnan(r.iloc[0]["min_pop"]):
                cells.append(f"$>{int(r.iloc[0]['max_pop_tested'])}$")
            else:
                cells.append(f"{int(r.iloc[0]['min_pop'])}")
            
        lines.append(LABELS.get(a, a) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def scaling_figure(sc, n, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sub = sc[sc["n"] == n]
    plt.rcParams.update({"font.size": 14})
    fig, ax = plt.subplots(figsize=(6, 4))
    for a in [a for a in ORDER if a in set(sub["alg"])]:
        d = sub[sub["alg"] == a].sort_values("c")
        top = d["max_pop_tested"].max()
        y = d["min_pop"].fillna(top * 2)        # unsolved: plotted above the largest tested population
        ax.plot(d["c"], y, marker="o", label=LABELS.get(a, a).replace("\\_", "_"))
    ax.set_yscale("log")
    ax.set_xlabel("Cardinality")
    ax.set_ylabel("Smallest population with success >= %d%%" % round(100 * SCALING_THRESHOLD))
    ax.set_xticks(sorted(sub["c"].unique()))
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def latex_table(sub, problem, path):
    pops = sorted(sub["pop"].unique())
    algs = [a for a in ORDER if a in set(sub["alg"])]
    lines = [r"\begin{table}[t]", r"\centering", r"\setlength{\tabcolsep}{10pt}", r"\small",
             r"\begin{tabular}{l" + "c" * len(pops) + "}", r"\toprule",
             "Algorithm & " + " & ".join(f"$N={p}$" for p in pops) + r" \\", r"\midrule"]
    best = {p: sub[sub["pop"] == p]["success"].max() for p in pops}
    for a in algs:
        cells = []
        for p in pops:
            r = sub[(sub["pop"] == p) & (sub["alg"] == a)]
            if r.empty:
                cells.append("--")
                continue
            r = r.iloc[0]
            txt = f"{100 * r['success']:.0f}\\%"
            if r["success"] > 0 and not np.isnan(r["evals_mean"]):
                sd = 0.0 if np.isnan(r["evals_std"]) else r["evals_std"]
                txt += f" ({r['evals_mean'] / 1000:.1f}k $\\pm$ {sd / 1000:.1f}k)"
            if best[p] > 0 and abs(r["success"] - best[p]) < 1e-12:
                txt = f"\\textbf{{{txt}}}"
            cells.append(txt)
        lines.append(LABELS.get(a, a) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def figure(sub, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 14})
    fig, ax = plt.subplots(figsize=(6, 4))
    for a in [a for a in ORDER if a in set(sub["alg"])]:
        s = sub[sub["alg"] == a].sort_values("pop")
        ax.plot(s["pop"], 100 * s["success"], marker="o", label=LABELS.get(a, a).replace("\\_", "_"))
    ax.set_xscale("log")
    ax.set_xlabel("Population size")
    ax.set_ylabel("Success rate (%)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "results/soft_ap_overlap"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "results/soft_ap_overlap_analysis"
    os.makedirs(out_dir, exist_ok=True)

    df = parse_results(results_dir)
    if df.empty:
        raise SystemExit(f"no complete runs found in {results_dir}")
    print(f"{len(df)} runs, {df['alg'].nunique()} algorithms, problems={sorted(df['problem'].unique())}")

    df.to_csv(os.path.join(out_dir, "runs.csv"), index=False)
    summary = summarize(df)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    statistics(df).to_csv(os.path.join(out_dir, "stats.csv"), index=False)
    for problem, sub in summary.groupby("problem"):
        latex_table(sub, problem, os.path.join(out_dir, f"table_{safe(problem)}.tex"))
        figure(sub, os.path.join(out_dir, f"fig_{safe(problem)}.pdf"))
    sc = scaling_summary(summary)
    if not sc.empty:
        sc.to_csv(os.path.join(out_dir, "scaling_cardinality.csv"), index=False)
        for n in sorted(sc["n"].unique()):
            scaling_latex(sc, n, os.path.join(out_dir, f"table_scaling_n{n}.tex"))
            scaling_figure(sc, n, os.path.join(out_dir, f"fig_scaling_n{n}.pdf"))
        print("\nsmallest population with success >= %d%% (NaN = none in the grid):" % round(100 * SCALING_THRESHOLD))
        print(sc.pivot_table(index=["n", "alg"], columns="c", values="min_pop").to_string())
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"written to {out_dir}")


if __name__ == "__main__":
    main()
