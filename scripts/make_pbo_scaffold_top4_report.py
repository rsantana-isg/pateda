"""
Assemble the LaTeX report for the focused 4-algorithm PBO scaffold comparison:
P3, MPC-DiagBP, AccNMI-G, NMI-G.

Tables are in portrait orientation with readable fonts (4 algorithm columns).
Convergence figures are shown per function.

Usage:
    python3 scripts/make_pbo_scaffold_top4_report.py [analysis_dir]
    cd <analysis_dir> && latexmk -pdf top4_report.tex
"""
import os
import re
import sys
import glob

import pandas as pd

POP_LABELS = ["10n", "50n"]
ALGS_TEX = ["P3", "MPC-DiagBP", "AccNMI-G", "NMI-G"]

# PBO function names for section headers
FN_NAMES = {
    1: "OneMax", 2: "LeadingOnes", 3: "Linear",
    4: "OneMaxDummy1", 5: "OneMaxDummy2", 6: "OneMaxNeutrality",
    7: "OneMaxEpistasis", 8: "OneMaxRuggedness1", 9: "OneMaxRuggedness2",
    10: "OneMaxRuggedness3", 11: "LeadingOnesDummy1", 12: "LeadingOnesDummy2",
    13: "LeadingOnesNeutrality", 14: "LeadingOnesEpistasis",
    15: "LeadingOnesRuggedness1", 16: "LeadingOnesRuggedness2",
    17: "LeadingOnesRuggedness3", 18: "LABS", 19: "IsingRing",
    20: "IsingTorus", 21: "IsingTriangular", 22: "MIS", 23: "NQueens",
    24: "ConcatenatedTrap", 25: "LeadingOnesTrailingZeros",
}


def _tex(s):
    return str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_")


def _dims(analysis_dir):
    dims = set()
    for f in glob.glob(os.path.join(analysis_dir, "tables", "ranking_dim*.tex")):
        m = re.search(r"dim(\d+)\.tex$", f)
        if m:
            dims.add(int(m.group(1)))
    return sorted(dims)


def _friedman(analysis_dir, dim):
    p = os.path.join(analysis_dir, "tables", f"friedman_dim{dim}.txt")
    if not os.path.exists(p):
        return None
    txt = open(p).read()
    m = re.search(r"chi2=([\d.eE+-]+(?:nan)?), p=([\d.eE+-]+(?:nan)?)", txt)
    if not m:
        return None
    try:
        return dict(chi2=float(m.group(1)), p=float(m.group(2)))
    except ValueError:
        return None


def summary_section(analysis_dir, dims):
    out = [
        r"\section{Overall ranking}",
        r"Each of the 4 algorithms is run at 2 population sizes ($10n$ and "
        r"$50n$), yielding $4\times 2 = 8$ configurations.  Ranking is by "
        r"average rank of the mean final fitness across the 25 PBO functions "
        r"(lower is better).", "",
    ]
    for dim in dims:
        fr = _friedman(analysis_dir, dim)
        frline = ""
        if fr:
            try:
                frline = (rf"  Friedman test: $\chi^2={fr['chi2']:.1f}$, "
                          rf"$p={fr['p']:.1e}$.")
            except Exception:
                pass
        out += [
            rf"\subsection*{{$n={dim}$}}",
            frline, "",
            r"\begin{table}[htbp]\centering",
            rf"\caption{{Ranking of algorithm$\times$population combinations, $n={dim}$.}}",
            rf"\input{{tables/ranking_dim{dim}.tex}}",
            r"\end{table}",
            r"\begin{figure}[htbp]\centering",
            rf"\begin{{minipage}}{{0.48\linewidth}}\centering"
            rf"\includegraphics[width=\linewidth]{{figures/avg_rank_dim{dim}.pdf}}"
            rf"\end{{minipage}}\hfill",
            rf"\begin{{minipage}}{{0.48\linewidth}}\centering"
            rf"\includegraphics[width=\linewidth]{{figures/success_rate_dim{dim}.pdf}}"
            rf"\end{{minipage}}",
            rf"\caption{{Average rank (left) and success rate (right), $n={dim}$.}}",
            r"\end{figure}", "",
        ]
    # success rate table (all dims)
    sr_path = os.path.join(analysis_dir, "tables", "success_rate.tex")
    if os.path.exists(sr_path):
        out += [
            r"\begin{table}[htbp]\centering",
            r"\caption{Success rate per algorithm and dimension.}",
            r"\input{tables/success_rate.tex}",
            r"\end{table}", "",
        ]
    out.append(r"\clearpage")
    return "\n".join(out)


def final_fitness_section(analysis_dir, dims):
    out = [
        r"\section{Final best fitness per function}",
        r"Mean $\pm$ std of the best fitness found across 5 runs.  "
        r"Best per function in bold.", "",
    ]
    for pmult in POP_LABELS:
        out.append(rf"\subsection{{Population $= {pmult}$}}")
        for dim in dims:
            p = os.path.join("tables", f"final_{pmult}_dim{dim}.tex")
            if os.path.exists(os.path.join(analysis_dir, p)):
                out += [
                    r"\begin{table}[htbp]\centering",
                    rf"\caption{{Final fitness, pop$={pmult}$, $n={dim}$.}}",
                    rf"\input{{{p}}}",
                    r"\end{table}", "",
                ]
        out.append(r"\clearpage")
    return "\n".join(out)


def aocc_section(analysis_dir, dims):
    out = [
        r"\section{AOCC per function}",
        r"Area Over the Convergence Curve (higher is better), normalised "
        r"within each function.  Best per function in bold.", "",
    ]
    for pmult in POP_LABELS:
        out.append(rf"\subsection{{Population $= {pmult}$}}")
        for dim in dims:
            p = os.path.join("tables", f"aocc_{pmult}_dim{dim}.tex")
            if os.path.exists(os.path.join(analysis_dir, p)):
                out += [
                    r"\begin{table}[htbp]\centering",
                    rf"\caption{{AOCC, pop$={pmult}$, $n={dim}$.}}",
                    rf"\input{{{p}}}",
                    r"\end{table}", "",
                ]
        out.append(r"\clearpage")
    return "\n".join(out)


def ecdf_section(analysis_dir, dims):
    out = [
        r"\section{ECDF curves}",
        r"Empirical Cumulative Distribution Function of target achievement "
        r"aggregated over all 25 functions.", "",
    ]
    for pmult in POP_LABELS:
        out.append(rf"\subsection{{Population $= {pmult}$}}")
        imgs = []
        for dim in dims:
            p = os.path.join("figures", f"ecdf_{pmult}_dim{dim}.pdf")
            if os.path.exists(os.path.join(analysis_dir, p)):
                imgs.append((dim, p))
        if imgs:
            out.append(r"\begin{figure}[htbp]\centering")
            w = 0.98 / max(1, len(imgs)) - 0.01
            for dim, p in imgs:
                out.append(rf"\begin{{minipage}}{{{w:.2f}\linewidth}}\centering"
                           rf"\includegraphics[width=\linewidth]{{{p}}}\\"
                           rf"{{\footnotesize $n={dim}$}}\end{{minipage}}\hfill")
            out.append(rf"\caption{{ECDF, pop$={pmult}$.}}")
            out.append(r"\end{figure}")
        out.append("")
    out.append(r"\clearpage")
    return "\n".join(out)


def timing_section(analysis_dir, dims):
    tdir = os.path.join(analysis_dir, "timing")
    if not os.path.isdir(tdir):
        return ""
    out = [
        r"\section{Computational time analysis}",
        r"Wall-clock time per run (seconds), averaged over all 25 PBO functions "
        r"and 5 seeds.  All experiments ran on the same cluster nodes.", "",
    ]
    # Absolute time tables
    for plabel in POP_LABELS:
        p = os.path.join("timing", f"table_time_{plabel}.tex")
        if os.path.exists(os.path.join(analysis_dir, p)):
            out += [
                r"\begin{table}[htbp]\centering",
                rf"\caption{{Mean wall-clock time per run (seconds), pop$={plabel}$.}}",
                rf"\input{{{p}}}",
                r"\end{table}", "",
            ]
    # Ratio tables
    for plabel in POP_LABELS:
        p = os.path.join("timing", f"table_time_ratio_{plabel}.tex")
        if os.path.exists(os.path.join(analysis_dir, p)):
            out += [
                r"\begin{table}[htbp]\centering",
                rf"\caption{{Time ratio vs fastest algorithm, pop$={plabel}$.}}",
                rf"\input{{{p}}}",
                r"\end{table}", "",
            ]
    out.append(r"\clearpage")
    # Bar charts
    for plabel in POP_LABELS:
        imgs = []
        for dim in dims:
            p = os.path.join("timing", f"time_bar_{plabel}_dim{dim}.pdf")
            if os.path.exists(os.path.join(analysis_dir, p)):
                imgs.append((dim, p))
        if imgs:
            out.append(r"\begin{figure}[htbp]\centering")
            w = 0.98 / max(1, len(imgs)) - 0.01
            for dim, p in imgs:
                out.append(rf"\begin{{minipage}}{{{w:.2f}\linewidth}}\centering"
                           rf"\includegraphics[width=\linewidth]{{{p}}}\\"
                           rf"{{\footnotesize $n={dim}$}}\end{{minipage}}\hfill")
            out.append(rf"\caption{{Mean time per run, pop$={plabel}$.}}")
            out.append(r"\end{figure}")
    # Scaling figures
    for plabel in POP_LABELS:
        p = os.path.join("timing", f"time_scaling_{plabel}.pdf")
        if os.path.exists(os.path.join(analysis_dir, p)):
            out += [
                r"\begin{figure}[htbp]\centering",
                rf"\includegraphics[width=0.75\linewidth]{{{p}}}",
                rf"\caption{{Time scaling with dimension, pop$={plabel}$ (log scale).}}",
                r"\end{figure}", "",
            ]
    # Heatmaps
    out.append(r"\clearpage")
    for plabel in POP_LABELS:
        for dim in dims:
            p = os.path.join("timing", f"time_heatmap_{plabel}_dim{dim}.pdf")
            if os.path.exists(os.path.join(analysis_dir, p)):
                out += [
                    r"\begin{figure}[htbp]\centering",
                    rf"\includegraphics[width=\linewidth]{{{p}}}",
                    rf"\caption{{Per-function time heatmap, pop$={plabel}$, $n={dim}$.}}",
                    r"\end{figure}", "",
                ]
    out.append(r"\clearpage")
    return "\n".join(out)


def convergence_section(analysis_dir, dims):
    out = [
        r"\section{Per-function convergence curves}",
        r"Fixed-budget mean best-fitness curves for each PBO function.  "
        r"Each sub-figure shows one function at one dimension and population "
        r"size.", "",
    ]
    conv_dir = os.path.join(analysis_dir, "convergence")
    if not os.path.isdir(conv_dir):
        return "\n".join(out)

    for fid in range(1, 26):
        fname = FN_NAMES.get(fid, f"f{fid}")
        out.append(rf"\subsection{{f{fid} -- {_tex(fname)}}}")
        for pmult in POP_LABELS:
            imgs = []
            for dim in dims:
                candidates = glob.glob(os.path.join(
                    conv_dir, f"conv_{pmult}_f{fid}_*_dim{dim}.pdf"))
                if candidates:
                    rel = os.path.relpath(candidates[0], analysis_dir)
                    imgs.append((dim, rel))
            if not imgs:
                continue
            out.append(r"\begin{figure}[htbp]\centering")
            w = 0.98 / max(1, len(imgs)) - 0.01
            for dim, p in imgs:
                out.append(rf"\begin{{minipage}}{{{w:.2f}\linewidth}}\centering"
                           rf"\includegraphics[width=\linewidth]{{{p}}}\\"
                           rf"{{\footnotesize $n={dim}$}}\end{{minipage}}\hfill")
            out.append(rf"\caption{{f{fid} {_tex(fname)}, pop$={pmult}$.}}")
            out.append(r"\end{figure}")
        out.append("")
    out.append(r"\clearpage")
    return "\n".join(out)


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[a4paper,margin=2cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{float}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\title{PBO Suite: Focused Comparison of Four Algorithms\\
P3 vs MPC-DiagBP vs AccNMI-G vs NMI-G}
\author{Generated by scripts/make\_pbo\_scaffold\_top4\_report.py}
\date{\today}
\begin{document}
\maketitle
\begin{abstract}
This report compares four selected algorithms from the JT Scaffold experiment
on the 25-function PBO suite at dimensions $n\in\{16,64,100\}$ with population
sizes $10n$ and $50n$:
\begin{itemize}
  \item \textbf{P3}: Parameter-less Population Pyramid
  \item \textbf{MPC-DiagBP}: JT Scaffold with MPC Discrepancy Attribution
  \item \textbf{AccNMI-G}: JT Scaffold with Accumulated NMI + G-test pruning
  \item \textbf{NMI-G}: JT Scaffold with NMI + G-test pruning
\end{itemize}
Each configuration uses 100 generations and 5 independent runs.
\end{abstract}
\tableofcontents
\clearpage
"""


def main():
    analysis_dir = (sys.argv[1] if len(sys.argv) > 1
                    else "results/pbo_scaffold_top4")
    out_tex = (sys.argv[2] if len(sys.argv) > 2
               else os.path.join(analysis_dir, "top4_report.tex"))
    dims = _dims(analysis_dir)
    if not dims:
        raise SystemExit(f"No tables/ranking_dim*.tex found in {analysis_dir}")
    print(f"Analysis dir: {analysis_dir}\nDimensions:   {dims}")

    parts = [
        PREAMBLE,
        summary_section(analysis_dir, dims),
        final_fitness_section(analysis_dir, dims),
        aocc_section(analysis_dir, dims),
        ecdf_section(analysis_dir, dims),
        convergence_section(analysis_dir, dims),
        timing_section(analysis_dir, dims),
        r"\end{document}",
    ]
    with open(out_tex, "w") as fh:
        fh.write("\n".join(parts) + "\n")
    print(f"Wrote {out_tex}")
    print(f"Compile with:\n  cd {analysis_dir} && "
          f"latexmk -pdf {os.path.basename(out_tex)}")


if __name__ == "__main__":
    main()
