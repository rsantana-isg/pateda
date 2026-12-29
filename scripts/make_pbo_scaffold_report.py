"""
Assemble a single LaTeX report combining the TABLES and FIGURES produced by
``scripts/analyze_pbo_scaffold_results.py`` for the 19 JT Scaffold variants +
P3 + GOMEA on the PBO suite.

The report has five parts:
  1. Experimental grid + completion
  2. Overall ranking over all (algorithm, pop) combinations -- ranking tables,
     average-rank and success-rate figures, Friedman test
  3. Per-function tables (final best fitness and AOCC) for each algorithm group
     and population multiplier, plus ECDF figures
  4. Champion convergence: fixed-budget curves for representative functions
  5. Appendix: pointers to CSV summaries

Usage:
    python3 scripts/make_pbo_scaffold_report.py [analysis_dir] [output_tex]
    cd <analysis_dir> && latexmk -pdf pbo_scaffold_report.tex
"""
import os
import re
import sys
import glob

import numpy as np
import pandas as pd

POP_LABELS = ["10n", "50n"]
GROUP_ORDER = [
    "scaffold_basic", "scaffold_accum", "scaffold_active",
    "scaffold_mpc", "scaffold_meta", "baselines",
]
GROUP_TITLE = {
    "scaffold_basic":  "Basic structure learning (Direct, Sparse, LT, FLT)",
    "scaffold_accum":  "Accumulated statistics (AccumBP, NMI variants)",
    "scaffold_active": "Active probing (Active Probe, AccumBP-Probe, MPC-Probe)",
    "scaffold_mpc":    "MPC-based variants (MPC-Feedback, MPC-GOM, MPC-DiagBP)",
    "scaffold_meta":   "Meta / hybrid (DiagClean, Epoch, Omnibus)",
    "baselines":       "Baselines (P3, LT-GOMEA)",
}
REP_FIDS = [1, 2, 18, 21, 22, 24]
REP_NAME = {1: "OneMax", 2: "LeadingOnes", 18: "LABS", 21: "IsingTriangular",
            22: "MIS", 24: "ConcatenatedTrap"}


def _tex(s):
    return str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_")


def _dims(analysis_dir):
    dims = set()
    for f in glob.glob(os.path.join(analysis_dir, "overall", "ranking_dim*.csv")):
        m = re.search(r"dim(\d+)\.csv$", f)
        if m:
            dims.add(int(m.group(1)))
    return sorted(dims)


def _friedman(analysis_dir, dim):
    p = os.path.join(analysis_dir, "overall", f"friedman_dim{dim}.txt")
    if not os.path.exists(p):
        return None
    txt = open(p).read()
    m = re.search(r"chi2=([\d.eE+-]+(?:nan)?), p=([\d.eE+-]+(?:nan)?)", txt)
    n = re.search(r"across (\d+)", txt)
    if not m:
        return None
    try:
        return dict(chi2=float(m.group(1)), p=float(m.group(2)),
                    n=int(n.group(1)) if n else None)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
def completion_section(analysis_dir):
    jobs = pd.read_csv(os.path.join(analysis_dir, "completion", "job_status.csv"))
    n = len(jobs)
    n_ok = int((jobs["status"] == "ok").sum())
    n_no = int((jobs["status"] == "no_json").sum())
    n_par = int((jobs["status"] == "partial").sum())
    n_bad = int(jobs["status"].str.startswith("bad").sum())

    out = [r"\section{Experimental grid and completion}",
           r"The experiment compares \textbf{19 Junction Tree (JT) Scaffold "
           r"variants} against \textbf{P3} (Parameter-less Population Pyramid) "
           r"and \textbf{LT-GOMEA} (Linkage Tree Gene-pool Optimal Mixing "
           r"Evolutionary Algorithm) on the 25-function PBO suite.  "
           r"Each of the \textbf{21 algorithms} is run at \textbf{2 population "
           r"sizes} ($10n$ and $50n$) on \textbf{25 functions} at "
           r"\textbf{$n\in\{16,64,100\}$} with \textbf{100 generations} and "
           r"\textbf{5 runs per configuration}.  "
           rf"In total \textbf{{{n} jobs}} "
           rf"($21\times 2\times 25\times 3 = {21*2*25*3}$).",
           "",
           rf"\textbf{{Completion.}} {n_ok} jobs finished with all 5 runs "
           rf"({100.0*n_ok/max(n,1):.1f}\%)",]
    if n_no:
        out[-1] += rf"; {n_no} produced no output"
    if n_par:
        out[-1] += rf"; {n_par} partial"
    if n_bad:
        out[-1] += rf"; {n_bad} bad JSON"
    out[-1] += "."
    out += ["",
            r"\begin{figure}[htbp]\centering",
            r"\includegraphics[width=0.7\linewidth]{completion/completion_heatmap.pdf}",
            r"\caption{Fraction of runs completed per algorithm (rows) and "
            r"(population multiplier, dimension) (columns).}",
            r"\end{figure}", r"\clearpage", ""]
    return "\n".join(out)


def overall_section(analysis_dir, dims):
    out = [r"\section{Overall ranking over all (algorithm, population) combinations}",
           r"For the overall analysis an \emph{algorithm} is an "
           r"\textbf{(algorithm, population)} combination: the two population "
           r"sizes are distinct configurations, so all $21\times2=42$ combinations "
           r"compete independently.  For each dimension the combinations are "
           r"ranked by \emph{average rank} of the mean final fitness across the "
           r"25 functions (lower is better); \emph{norm.\ quality} is the "
           r"per-function min--max normalised final fitness (in $[0,1]$) and "
           r"\emph{success} is the fraction of runs reaching the best value found "
           r"by any run of that (function, dimension, population).", ""]
    for dim in dims:
        fr = _friedman(analysis_dir, dim)
        frline = ""
        if fr and not np.isnan(fr.get("chi2", np.nan)):
            frline = (rf"  Friedman test across the {fr['n']} combinations with "
                      rf"complete coverage over 25 functions: "
                      rf"$\chi^2={fr['chi2']:.1f}$, $p={fr['p']:.1e}$.")
        tab = pd.read_csv(os.path.join(analysis_dir, "overall",
                                       f"ranking_dim{dim}.csv"), index_col=0)
        n_combos = len(tab)
        out += [rf"\subsection*{{Dimension $n={dim}$}}",
                rf"All {n_combos} combinations.{frline}", "",
                r"\begin{table}[htbp]\centering",
                rf"\caption{{Overall ranking, $n={dim}$ "
                rf"({n_combos} algorithm$\times$population combinations).}}",
                rf"\resizebox{{\linewidth}}{{!}}{{\input{{overall/table_ranking_dim{dim}.tex}}}}",
                r"\end{table}",
                r"\begin{figure}[htbp]\centering",
                rf"\begin{{minipage}}{{0.49\linewidth}}\centering"
                rf"\includegraphics[width=\linewidth]{{overall/avg_rank_dim{dim}.pdf}}"
                rf"\end{{minipage}}\hfill",
                rf"\begin{{minipage}}{{0.49\linewidth}}\centering"
                rf"\includegraphics[width=\linewidth]{{overall/success_rate_dim{dim}.pdf}}"
                rf"\end{{minipage}}",
                rf"\caption{{All {n_combos} combinations at $n={dim}$: average rank "
                rf"(left, lower better) and success rate (right).  Colour: blue "
                rf"$=$ basic, orange $=$ accum, green $=$ active, red $=$ MPC, "
                rf"purple $=$ meta, black $=$ baselines.}}",
                r"\end{figure}", r"\clearpage"]
    return "\n".join(out)


def landscape_table(frag_relpath, caption):
    return "\n".join([
        r"\begin{landscape}", r"\begin{table}[p]\centering",
        rf"\caption{{{caption}}}",
        rf"\resizebox{{\linewidth}}{{!}}{{\input{{{frag_relpath}}}}}",
        r"\end{table}", r"\end{landscape}", ""])


def groups_section(analysis_dir, dims):
    out = [r"\section{Per-function comparison by algorithm group}",
           r"To keep each table and figure legible the 21 algorithms are split "
           r"into six groups.  For each group and population multiplier the "
           r"tables report, per PBO function, the final best fitness "
           r"(mean $\pm$ std) and the AOCC (area over the convergence curve, "
           r"higher is better), with the best per function in bold; the ECDF "
           r"figure aggregates target achievement over all functions."]
    for g in GROUP_ORDER:
        gdir = os.path.join(analysis_dir, "groups", g)
        if not os.path.isdir(gdir):
            continue
        out.append(rf"\subsection{{{GROUP_TITLE[g]}}}")
        for plabel in POP_LABELS:
            pdir = os.path.join(gdir, plabel)
            if not os.path.isdir(pdir):
                continue
            out.append(rf"\subsubsection*{{Population $= {plabel}$}}")
            imgs = []
            for dim in dims:
                p = os.path.join("groups", g, plabel, f"ecdf_dim{dim}.pdf")
                if os.path.exists(os.path.join(analysis_dir, p)):
                    imgs.append((dim, p))
            if imgs:
                out.append(r"\begin{figure}[htbp]\centering")
                w = 0.98 / max(1, len(imgs)) - 0.01
                for dim, p in imgs:
                    out.append(rf"\begin{{minipage}}{{{w:.2f}\linewidth}}\centering"
                               rf"\includegraphics[width=\linewidth]{{{p}}}\\"
                               rf"{{\footnotesize $n={dim}$}}\end{{minipage}}\hfill")
                out.append(rf"\caption{{ECDF of target achievement, "
                           rf"{GROUP_TITLE[g]}, pop$={plabel}$.}}")
                out.append(r"\end{figure}")
            for dim in dims:
                ff = os.path.join("groups", g, plabel, f"table_final_dim{dim}.tex")
                ao = os.path.join("groups", g, plabel, f"table_aocc_dim{dim}.tex")
                if os.path.exists(os.path.join(analysis_dir, ff)):
                    out.append(landscape_table(
                        ff, rf"Final best fitness (mean $\pm$ std), "
                            rf"{GROUP_TITLE[g]}, pop$={plabel}$, $n={dim}$."))
                if os.path.exists(os.path.join(analysis_dir, ao)):
                    out.append(landscape_table(
                        ao, rf"AOCC (higher better), {GROUP_TITLE[g]}, "
                            rf"pop$={plabel}$, $n={dim}$."))
        out.append(r"\clearpage")
    return "\n".join(out)


def champions_section(analysis_dir, dims):
    out = [r"\section{Champion convergence on representative functions}",
           r"Fixed-budget mean best-fitness curves for a curated champion set "
           r"(the best algorithm of each group plus P3 and LT-GOMEA), on a "
           r"representative subset of functions spanning easy (OneMax, "
           r"LeadingOnes), long-range (LABS), NP-hard (IsingTriangular, MIS) "
           r"and deceptive (ConcatenatedTrap) landscapes."]
    for plabel in POP_LABELS:
        cdir = os.path.join(analysis_dir, "champions", plabel)
        if not os.path.isdir(cdir):
            continue
        out.append(rf"\subsection*{{Population $= {plabel}$}}")
        for dim in dims:
            imgs = []
            for fid in REP_FIDS:
                p = os.path.join("champions", plabel,
                                 f"fixed_budget_f{fid}_dim{dim}.pdf")
                if os.path.exists(os.path.join(analysis_dir, p)):
                    imgs.append((fid, p))
            if not imgs:
                continue
            out.append(r"\begin{figure}[htbp]\centering")
            for i, (fid, p) in enumerate(imgs):
                out.append(rf"\begin{{minipage}}{{0.32\linewidth}}\centering"
                           rf"\includegraphics[width=\linewidth]{{{p}}}\\"
                           rf"{{\footnotesize f{fid} {_tex(REP_NAME.get(fid, ''))}}}"
                           rf"\end{{minipage}}"
                           + (r"\hfill" if (i + 1) % 3 else r"\\[4pt]"))
            out.append(rf"\caption{{Champion convergence, pop$={plabel}$, "
                       rf"$n={dim}$.}}")
            out.append(r"\end{figure}")
        out.append(r"\clearpage")
    return "\n".join(out)


PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=1.8cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{pdflscape}
\usepackage{float}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\title{JT Scaffold Variants vs P3 vs LT-GOMEA on the PBO Suite:\\
comparison tables and figures}
\author{Generated by scripts/make\_pbo\_scaffold\_report.py}
\date{\today}
\begin{document}
\maketitle
\begin{abstract}
This report collects the tables and figures produced by
\texttt{scripts/analyze\_pbo\_scaffold\_results.py} on the results of
\texttt{slurm/launch\_pbo\_scaffold\_experiments.py}: job completion, an overall
ranking of all algorithm$\times$population combinations, per-function comparison
tables by algorithm group, and champion convergence curves.  The experiment
covers 19 JT Scaffold variants plus P3 and LT-GOMEA on the 25-function PBO
suite at dimensions $n\in\{16,64,100\}$ with population sizes $10n$ and $50n$.
\end{abstract}
\tableofcontents
\clearpage
"""


def main():
    analysis_dir = (sys.argv[1] if len(sys.argv) > 1
                    else "results/pbo_scaffold_analysis")
    out_tex = (sys.argv[2] if len(sys.argv) > 2
               else os.path.join(analysis_dir, "pbo_scaffold_report.tex"))
    dims = _dims(analysis_dir)
    if not dims:
        raise SystemExit(f"No overall/ranking_dim*.csv found in {analysis_dir}")
    print(f"Analysis dir: {analysis_dir}\nDimensions:   {dims}")

    parts = [PREAMBLE,
             completion_section(analysis_dir),
             overall_section(analysis_dir, dims),
             groups_section(analysis_dir, dims),
             champions_section(analysis_dir, dims),
             r"\section{Data files}"
             "\nAll underlying numbers are in the CSVs under "
             r"\texttt{overall/} (per-run \texttt{final\_fitness.csv}, "
             r"\texttt{summary\_by\_alg.csv}, \texttt{success\_rate.csv}, "
             r"\texttt{ranking\_dim*.csv}, \texttt{aocc\_*.csv}, "
             r"\texttt{kruskal\_wallis.csv}, \texttt{nemenyi\_dim*.csv}) and "
             r"\texttt{completion/} (\texttt{job\_status.csv}, "
             r"\texttt{incomplete\_cells.csv}).",
             r"\end{document}"]

    with open(out_tex, "w") as fh:
        fh.write("\n".join(parts) + "\n")
    print(f"Wrote {out_tex}")
    print(f"Compile with:\n  cd {analysis_dir} && "
          f"latexmk -pdf {os.path.basename(out_tex)}")


if __name__ == "__main__":
    main()
