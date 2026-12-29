"""
analyze_pbo_scaffold_timing.py -- extract and analyse wall-clock timing from
the PBO scaffold experiment .dat log files.

Each .dat file has lines like:
    seed= 1  best=   61.0000  evals=  64640  time=  1.33s

We extract per-run timing, then produce:
  - CSV with all per-run times
  - Summary table: mean time per (algorithm, pop_mult, dimension)
  - Figures: bar charts of mean time per algorithm at each (dim, pop_mult)
  - LaTeX tables for the report

Usage:
    python3 scripts/analyze_pbo_scaffold_timing.py [data_root] [out_dir]
"""
from __future__ import annotations
import os
import re
import sys
import glob

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = os.path.join(_ROOT, "results", "pbo_scaffold_cluster")
DEFAULT_OUT = os.path.join(_ROOT, "results", "pbo_scaffold_top4", "timing")

POP_MULTS = [10, 50]
POP_LABELS = {10: "10n", 50: "50n"}

SHORT_NAMES = {
    "jt_scaffold_direct": "JTS-Direct",
    "jt_scaffold_sparse_gtest": "JTS-Sparse",
    "jt_scaffold_accumbp": "JTS-AccBP",
    "jt_scaffold_accumbp_gtest": "JTS-AccBP-G",
    "jt_scaffold_nmi": "JTS-NMI",
    "jt_scaffold_nmi_gtest": "JTS-NMI-G",
    "jt_scaffold_lt": "JTS-LT",
    "jt_scaffold_flt": "JTS-FLT",
    "jt_scaffold_active_probe": "JTS-ActProbe",
    "jt_scaffold_active_probe_dyn": "JTS-ActProbeDyn",
    "jt_scaffold_accumbp_probe": "JTS-AccBP-Probe",
    "jt_scaffold_diag_clean": "JTS-DiagClean",
    "jt_scaffold_epoch": "JTS-Epoch",
    "jt_scaffold_mpc_feedback": "JTS-MPC-FB",
    "jt_scaffold_mpc_probe": "JTS-MPC-Probe",
    "jt_scaffold_accumnmi_gtest": "JTS-AccNMI-G",
    "jt_scaffold_mpc_clique_gom": "JTS-MPC-GOM",
    "jt_scaffold_mpc_diagnosed_accumbp": "JTS-MPC-DiagBP",
    "jt_scaffold_omnibus": "JTS-Omnibus",
    "P3": "P3",
    "LT_GOMEA": "LT-GOMEA",
}

# Group colours
GROUP_MAP = {
    "jt_scaffold_direct": "basic", "jt_scaffold_sparse_gtest": "basic",
    "jt_scaffold_lt": "basic", "jt_scaffold_flt": "basic",
    "jt_scaffold_accumbp": "accum", "jt_scaffold_accumbp_gtest": "accum",
    "jt_scaffold_accumnmi_gtest": "accum",
    "jt_scaffold_nmi": "accum", "jt_scaffold_nmi_gtest": "accum",
    "jt_scaffold_active_probe": "active", "jt_scaffold_active_probe_dyn": "active",
    "jt_scaffold_accumbp_probe": "active", "jt_scaffold_mpc_probe": "active",
    "jt_scaffold_mpc_feedback": "mpc", "jt_scaffold_mpc_clique_gom": "mpc",
    "jt_scaffold_mpc_diagnosed_accumbp": "mpc",
    "jt_scaffold_diag_clean": "meta", "jt_scaffold_epoch": "meta",
    "jt_scaffold_omnibus": "meta",
    "P3": "baseline", "LT_GOMEA": "baseline",
}
GROUP_COLORS = {
    "basic": "#4C72B0", "accum": "#DD8452", "active": "#55A868",
    "mpc": "#C44E52", "meta": "#8172B2", "baseline": "#333333",
}

# Regex for .dat file names and timing lines
DAT_RE = re.compile(
    r"^results_pbo_scaffold_"
    r"(?P<alg>(?:jt_scaffold_\w+|p3|gomea))"
    r"_f(?P<fid>\d+)_dim(?P<dim>\d+)_p(?P<pop>\d+)_g\d+_s(?P<seed>\d+)\.dat$"
)
TIME_RE = re.compile(
    r"seed=\s*(\d+)\s+best=\s*([\d.]+)\s+evals=\s*(\d+)\s+time=\s*([\d.]+)s"
)

ALG_RENAME = {"p3": "P3", "gomea": "LT_GOMEA"}


def _tex(s):
    return str(s).replace("_", r"\_")


def pop_mult_of(dim, pop):
    if dim == 0:
        return 0
    m = pop // dim
    return m if m in POP_MULTS else 0


def parse_dat_files(root):
    rows = []
    for fname in sorted(os.listdir(root)):
        if not fname.endswith(".dat"):
            continue
        m = DAT_RE.match(fname)
        if not m:
            continue
        alg = m["alg"]
        alg = ALG_RENAME.get(alg, alg)
        fid = int(m["fid"])
        dim = int(m["dim"])
        pop = int(m["pop"])
        seed_job = int(m["seed"])
        pmult = pop_mult_of(dim, pop)

        fpath = os.path.join(root, fname)
        try:
            text = open(fpath).read()
        except Exception:
            continue
        for tm in TIME_RE.finditer(text):
            rows.append(dict(
                algorithm=alg, function_id=fid, dimension=dim,
                pop_size=pop, pop_mult=pmult, seed_job=seed_job,
                run_seed=int(tm.group(1)),
                best_y=float(tm.group(2)),
                evals=int(tm.group(3)),
                time_s=float(tm.group(4)),
            ))
    return pd.DataFrame(rows)


def write_summary(df, out):
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "timing_all_runs.csv"), index=False)
    print(f"  {len(df)} timing records from {df['algorithm'].nunique()} algorithms")

    # Summary: mean time per (algorithm, pop_mult, dimension), averaged over
    # functions and seeds
    summ = (df.groupby(["algorithm", "pop_mult", "dimension"])["time_s"]
            .agg(["mean", "std", "median", "count"])
            .reset_index())
    summ.columns = ["algorithm", "pop_mult", "dimension",
                     "mean_time", "std_time", "median_time", "n_runs"]
    summ = summ.sort_values(["pop_mult", "dimension", "mean_time"])
    summ.to_csv(os.path.join(out, "timing_summary.csv"), index=False)

    # Per-function summary
    per_fn = (df.groupby(["algorithm", "pop_mult", "dimension", "function_id"])
              ["time_s"].mean().reset_index())
    per_fn.columns = ["algorithm", "pop_mult", "dimension", "function_id",
                      "mean_time"]
    per_fn.to_csv(os.path.join(out, "timing_per_function.csv"), index=False)

    return summ, per_fn


def write_figures(summ, out):
    dims = sorted(summ["dimension"].unique())
    for pmult in POP_MULTS:
        plabel = POP_LABELS[pmult]
        for dim in dims:
            sub = summ[(summ["pop_mult"] == pmult) & (summ["dimension"] == dim)]
            if sub.empty:
                continue
            sub = sub.sort_values("mean_time")
            fig, ax = plt.subplots(figsize=(9, 6))
            labels = [SHORT_NAMES.get(a, a) for a in sub["algorithm"]]
            colors = [GROUP_COLORS.get(GROUP_MAP.get(a, "baseline"), "#888")
                      for a in sub["algorithm"]]
            bars = ax.barh(range(len(sub)), sub["mean_time"].values, color=colors)
            ax.set_yticks(range(len(sub)))
            ax.set_yticklabels(labels, fontsize=9)
            ax.invert_yaxis()
            ax.set_xlabel("Mean wall-clock time per run (seconds)")
            # Add value labels
            for bar, val in zip(bars, sub["mean_time"].values):
                ax.text(bar.get_width() + 0.02 * sub["mean_time"].max(),
                        bar.get_y() + bar.get_height() / 2,
                        f"{val:.2f}s", va="center", fontsize=7)
            fig.tight_layout()
            fig.savefig(os.path.join(out, f"time_bar_{plabel}_dim{dim}.pdf"))
            plt.close(fig)

    # Scaling figure: time vs dimension for each algorithm (pop=50n)
    for pmult in POP_MULTS:
        plabel = POP_LABELS[pmult]
        sub = summ[summ["pop_mult"] == pmult].copy()
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 6))
        for alg in sorted(sub["algorithm"].unique()):
            d = sub[sub["algorithm"] == alg].sort_values("dimension")
            color = GROUP_COLORS.get(GROUP_MAP.get(alg, "baseline"), "#888")
            ax.plot(d["dimension"], d["mean_time"], "o-", label=SHORT_NAMES.get(alg, alg),
                    color=color, markersize=5, linewidth=1.5)
        ax.set_xlabel("Dimension $n$")
        ax.set_ylabel("Mean wall-clock time per run (s)")
        ax.set_yscale("log")
        ax.legend(ncol=3, frameon=False, fontsize=6, loc="upper left")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"time_scaling_{plabel}.pdf"))
        plt.close(fig)
    print("  figures written")


def write_latex_tables(summ, out):
    dims = sorted(summ["dimension"].unique())
    for pmult in POP_MULTS:
        plabel = POP_LABELS[pmult]
        sub = summ[summ["pop_mult"] == pmult].copy()
        if sub.empty:
            continue

        # Pivot: algorithm x dimension -> mean_time
        piv = sub.pivot_table(index="algorithm", columns="dimension",
                               values="mean_time")
        piv_std = sub.pivot_table(index="algorithm", columns="dimension",
                                   values="std_time")
        # Sort by mean across dims
        piv["_avg"] = piv.mean(axis=1)
        piv = piv.sort_values("_avg")
        piv = piv.drop(columns="_avg")

        lines = [
            f"% Mean wall-clock time (seconds) per run, pop={plabel}.",
            "\\small",
            "\\setlength{\\tabcolsep}{6pt}",
            "\\begin{tabular}{l" + "r" * len(dims) + "}",
            "\\hline",
            "Algorithm & " + " & ".join(f"$n={d}$" for d in dims) + " \\\\",
            "\\hline",
        ]
        for alg in piv.index:
            short = SHORT_NAMES.get(alg, alg)
            cells = []
            for d in dims:
                m = piv.loc[alg, d] if d in piv.columns else np.nan
                s = piv_std.loc[alg, d] if d in piv_std.columns else np.nan
                if np.isnan(m):
                    cells.append("--")
                else:
                    s = 0.0 if np.isnan(s) else s
                    cells.append(f"${m:.2f} \\pm {s:.2f}$")
            lines.append(f"{_tex(short)} & " + " & ".join(cells) + " \\\\")
        lines += ["\\hline", "\\end{tabular}"]
        with open(os.path.join(out, f"table_time_{plabel}.tex"), "w") as fh:
            fh.write("\n".join(lines) + "\n")

    # Ratio table: time relative to fastest algorithm per (dim, pop_mult)
    for pmult in POP_MULTS:
        plabel = POP_LABELS[pmult]
        sub = summ[summ["pop_mult"] == pmult].copy()
        if sub.empty:
            continue
        piv = sub.pivot_table(index="algorithm", columns="dimension",
                               values="mean_time")
        fastest = piv.min(axis=0)
        ratio = piv.div(fastest, axis=1)
        ratio["_avg"] = ratio.mean(axis=1)
        ratio = ratio.sort_values("_avg")
        ratio = ratio.drop(columns="_avg")

        lines = [
            f"% Time ratio vs fastest algorithm, pop={plabel}.",
            "\\small",
            "\\setlength{\\tabcolsep}{6pt}",
            "\\begin{tabular}{l" + "r" * len(dims) + "}",
            "\\hline",
            "Algorithm & " + " & ".join(f"$n={d}$" for d in dims) + " \\\\",
            "\\hline",
        ]
        for alg in ratio.index:
            short = SHORT_NAMES.get(alg, alg)
            cells = []
            for d in dims:
                r = ratio.loc[alg, d] if d in ratio.columns else np.nan
                if np.isnan(r):
                    cells.append("--")
                elif np.isclose(r, 1.0):
                    cells.append(f"$\\mathbf{{{r:.1f}\\times}}$")
                else:
                    cells.append(f"${r:.1f}\\times$")
            lines.append(f"{_tex(short)} & " + " & ".join(cells) + " \\\\")
        lines += ["\\hline", "\\end{tabular}"]
        with open(os.path.join(out, f"table_time_ratio_{plabel}.tex"), "w") as fh:
            fh.write("\n".join(lines) + "\n")

    print("  LaTeX tables written")


def write_per_function_heatmap(per_fn, out):
    """Heatmap: algorithm x function_id, colour = mean time. One per (dim, pop)."""
    dims = sorted(per_fn["dimension"].unique())
    for pmult in POP_MULTS:
        plabel = POP_LABELS[pmult]
        for dim in dims:
            sub = per_fn[(per_fn["pop_mult"] == pmult) &
                         (per_fn["dimension"] == dim)]
            if sub.empty:
                continue
            piv = sub.pivot_table(index="algorithm", columns="function_id",
                                   values="mean_time")
            # Sort algorithms by total time
            piv = piv.loc[piv.mean(axis=1).sort_values().index]
            labels = [SHORT_NAMES.get(a, a) for a in piv.index]

            fig, ax = plt.subplots(figsize=(12, 6))
            im = ax.imshow(piv.values, aspect="auto", cmap="YlOrRd")
            ax.set_xticks(range(piv.shape[1]))
            ax.set_xticklabels([f"f{int(c)}" for c in piv.columns], fontsize=7,
                               rotation=45)
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels, fontsize=8)
            fig.colorbar(im, ax=ax, label="Mean time (s)")
            fig.tight_layout()
            fig.savefig(os.path.join(out, f"time_heatmap_{plabel}_dim{dim}.pdf"))
            plt.close(fig)
    print("  heatmaps written")


def main():
    data_root = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA
    out = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT
    os.makedirs(out, exist_ok=True)
    print(f"Data root: {data_root}\nOutput:    {out}\n")

    print("Parsing .dat files ...")
    df = parse_dat_files(data_root)
    if df.empty:
        raise SystemExit("No timing data found in .dat files")

    summ, per_fn = write_summary(df, out)
    write_figures(summ, out)
    write_latex_tables(summ, out)
    write_per_function_heatmap(per_fn, out)

    # Print a quick summary table
    print("\n  === Mean time per run (seconds), pop=50n ===")
    s50 = summ[summ["pop_mult"] == 50].copy()
    piv = s50.pivot_table(index="algorithm", columns="dimension",
                           values="mean_time")
    piv = piv.sort_values(piv.columns[-1])
    for alg in piv.index:
        short = SHORT_NAMES.get(alg, alg)
        vals = " | ".join(f"n={d}: {piv.loc[alg,d]:7.2f}s" for d in piv.columns)
        print(f"    {short:20s}  {vals}")

    print(f"\nDone. Output in {out}")


if __name__ == "__main__":
    main()
