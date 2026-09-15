"""
Assemble a single LaTeX report combining the TABLES and FIGURES produced by
``scripts/analyze_bn_mnfda_results.py`` for the bounded-BN-EDAs vs MN-FDA study
on the PBO suite.

The report has five parts:
  1. Experimental grid + completion (heatmap figure + counts, which
     (algorithm, dimension, function) cells did not finish).
  2. Overall ranking over ALL (model, selection) combinations -- ranking tables
     (top 30 of 144), average-rank and success-rate figures, Friedman test.
  3. Per-function tables (final best fitness and AOCC) for each of the four
     algorithm groups (bnd_k4, bnd_k8, mpc_k4, mpc_k8) and each selection method,
     as rotated width-fitted tables, plus the group ECDF figures.
  4. Champion convergence: fixed-budget curves for a set of representative
     functions.
  5. Appendix: pointers to the CSV summaries.

It reuses the existing ``.tex`` table fragments (``\\input``) and ``.pdf``
figures by relative path, so the report is written into the analysis directory
and compiled from there.

Usage:
    python3 scripts/make_bn_mnfda_report.py [analysis_dir] [output_tex]
    (defaults: results/pbo_bn_mnfda_analysis , <analysis_dir>/bn_mnfda_report.tex)

Then:
    cd <analysis_dir> && latexmk -pdf bn_mnfda_report.tex
"""
import os
import re
import sys
import glob

import numpy as np
import pandas as pd

SEL_ORDER = ["FP", "BZ", "RTS"]
SEL_DESC = {
    "FP":  "truncation ($\\tau=0.5$) + fitness-proportional selection weighting",
    "BZ":  "truncation ($\\tau=0.5$) + Boltzmann selection weighting ($\\beta=1$)",
    "RTS": "truncation ($\\tau=0.5$) + restricted-tournament replacement",
}
GROUP_ORDER = ["bnd_k4", "bnd_k8", "mpc_k4", "mpc_k8"]
GROUP_TITLE = {
    "bnd_k4": "Bounded BN variants, treewidth $k=4$",
    "bnd_k8": "Bounded BN variants, treewidth $k=8$",
    "mpc_k4": "Bounded BN + MPC, treewidth $k=4$",
    "mpc_k8": "Bounded BN + MPC, treewidth $k=8$",
}
# representative functions for the champion convergence grids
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
    m = re.search(r"chi2=([\d.eE+-]+), p=([\d.eE+-]+)", txt)
    n = re.search(r"across (\d+)", txt)
    if not m:
        return None
    return dict(chi2=float(m.group(1)), p=float(m.group(2)),
                n=int(n.group(1)) if n else None)


# ---------------------------------------------------------------------------
def completion_section(analysis_dir):
    jobs = pd.read_csv(os.path.join(analysis_dir, "completion", "job_status.csv"))
    n = len(jobs)
    n_ok = int((jobs["status"] == "ok").sum())
    n_no = int((jobs["status"] == "no_json").sum())
    n_par = int((jobs["status"] == "partial").sum())
    n_bad = int(jobs["status"].str.startswith("bad").sum())
    cells = pd.read_csv(os.path.join(analysis_dir, "completion",
                                     "completion_cells.csv"))
    inc = cells[cells["fraction"] < 1.0]
    inc_by_dim = inc.groupby("dimension").size().to_dict()
    # models with the most incomplete n=625 cells
    inc625 = (inc[inc["dimension"] == 625].groupby("algorithm").size()
              .sort_values(ascending=False).head(8))

    out = [r"\section{Experimental grid and completion}",
           r"The experiment compares bounded-treewidth Bayesian-network EDAs "
           r"against MN-FDA on the 25-function PBO suite.  The algorithm set is "
           r"derived from disk: 11 base BN learners $\times\ k\in\{4,8\}\times$ "
           r"\{bounded, bounded+MPC\} $=44$ models, plus "
           r"\texttt{MNFDA}/\texttt{MNFDAP} at $k\in\{4,8\}$, i.e.\ \textbf{48 "
           r"models}.  Each model is run with \textbf{3 selection schemes} "
           r"(FP, BZ, RTS) on \textbf{25 functions} at "
           r"\textbf{$n\in\{16,64,625\}$}.  Dimensions $16$ and $64$ use $5$ "
           r"runs per job; $n=625$ uses $1$ run per job over $5$ seed-jobs, so "
           r"every (model, selection, function, dimension) cell has $15$ runs.  "
           rf"In total \textbf{{{n} jobs}}.",
           "",
           rf"\textbf{{Completion.}} {n_ok} jobs finished with all expected runs "
           rf"({100.0*n_ok/n:.1f}\%); {n_no} produced no output (killed mid-run), "
           rf"{n_par} were partial, {n_bad} had a malformed file.  Every "
           rf"no-output job is at $n=625$, on the hardest functions (LABS, "
           rf"Ising, MIS); the MN-FDA variants finished every job.  Incomplete "
           rf"(model, dimension, function) cells by dimension: "
           rf"{', '.join(f'$n={k}$: {v}' for k,v in sorted(inc_by_dim.items()))}.",
           "",
           r"\begin{figure}[htbp]\centering",
           r"\includegraphics[width=0.62\linewidth]{completion/completion_heatmap.pdf}",
           r"\caption{Fraction of runs completed per model (rows) and dimension "
           r"(columns).  Green $=$ complete; the only substantial gaps are at "
           r"$n=625$ for the expensive BN learners.}",
           r"\end{figure}",
           ""]
    if len(inc625):
        out += [r"\begin{table}[htbp]\centering",
                r"\caption{Models with the most incomplete cells at $n=625$ "
                r"(out of 25 functions).}",
                r"\setlength{\tabcolsep}{10pt}\begin{tabular}{lr}", r"\hline",
                r"Model & \# incomplete $n=625$ cells \\", r"\hline"]
        out += [f"{_tex(a)} & {int(c)} \\\\" for a, c in inc625.items()]
        out += [r"\hline\end{tabular}\end{table}", ""]
    out.append(r"\clearpage")
    return "\n".join(out)


def overall_section(analysis_dir, dims):
    out = [r"\section{Overall ranking over all (model, selection) combinations}",
           r"For the overall analysis an \emph{algorithm} is a "
           r"\textbf{(model, selection) combination}: the three selection schemes "
           r"are distinct configurations, so all $48\times3=144$ combinations "
           r"compete independently.  For each dimension the combinations are "
           r"ranked by \emph{average rank} of the mean final fitness across the "
           r"25 functions (lower is better); \emph{norm.\ quality} is the "
           r"per-function min--max normalised final fitness (in $[0,1]$) and "
           r"\emph{success} is the fraction of runs reaching the best value found "
           r"by any run of that (function, dimension).", ""]
    for dim in dims:
        fr = _friedman(analysis_dir, dim)
        frline = ""
        if fr:
            frline = (rf"  Friedman test across the {fr['n']} combinations with "
                      rf"complete coverage over 25 functions: "
                      rf"$\chi^2={fr['chi2']:.1f}$, $p={fr['p']:.1e}$.")
        out += [rf"\subsection*{{Dimension $n={dim}$}}",
                rf"Top 30 of 144 combinations (full ranking in "
                rf"\texttt{{overall/ranking\_dim{dim}.csv}}).{frline}", "",
                r"\begin{table}[htbp]\centering",
                rf"\caption{{Overall ranking, $n={dim}$ (top 30 of 144 "
                rf"model$\times$selection combinations).}}",
                rf"\input{{overall/table_ranking_dim{dim}.tex}}",
                r"\end{table}",
                r"\begin{figure}[htbp]\centering",
                rf"\begin{{minipage}}{{0.49\linewidth}}\centering"
                rf"\includegraphics[width=\linewidth]{{overall/avg_rank_dim{dim}.pdf}}"
                rf"\end{{minipage}}\hfill",
                rf"\begin{{minipage}}{{0.49\linewidth}}\centering"
                rf"\includegraphics[width=\linewidth]{{overall/success_rate_dim{dim}.pdf}}"
                rf"\end{{minipage}}",
                rf"\caption{{All 144 combinations at $n={dim}$: average rank "
                rf"(left, lower better) and success rate (right).  Colour: blue "
                rf"$=$ MN-FDA, orange $=$ bounded+MPC, grey $=$ bounded BN.}}",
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
           r"To keep each table and figure legible the 48 models are split into "
           r"four groups; every group also includes the matching-$k$ MN-FDA "
           r"variants as a reference.  For each group and selection scheme the "
           r"tables report, per PBO function, the final best fitness "
           r"(mean $\pm$ std) and the AOCC (area over the convergence curve, "
           r"higher is better), with the best per function in bold; the ECDF "
           r"figure aggregates target achievement over all functions."]
    for g in GROUP_ORDER:
        gdir = os.path.join(analysis_dir, "groups", g)
        if not os.path.isdir(gdir):
            continue
        out.append(rf"\subsection{{{GROUP_TITLE[g]}}}")
        for sel in SEL_ORDER:
            sdir = os.path.join(gdir, sel)
            if not os.path.isdir(sdir):
                continue
            out.append(rf"\subsubsection*{{Selection {sel}: {SEL_DESC[sel]}}}")
            # ECDF figures (one row, all dims)
            imgs = []
            for dim in dims:
                p = os.path.join("groups", g, sel, f"ecdf_dim{dim}.pdf")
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
                           rf"{GROUP_TITLE[g]}, selection {sel}.}}")
                out.append(r"\end{figure}")
            # final + AOCC tables per dim (landscape)
            for dim in dims:
                ff = os.path.join("groups", g, sel, f"table_final_dim{dim}.tex")
                ao = os.path.join("groups", g, sel, f"table_aocc_dim{dim}.tex")
                if os.path.exists(os.path.join(analysis_dir, ff)):
                    out.append(landscape_table(
                        ff, rf"Final best fitness (mean $\pm$ std), "
                            rf"{GROUP_TITLE[g]}, selection {sel}, $n={dim}$."))
                if os.path.exists(os.path.join(analysis_dir, ao)):
                    out.append(landscape_table(
                        ao, rf"AOCC (higher better), {GROUP_TITLE[g]}, "
                            rf"selection {sel}, $n={dim}$."))
        out.append(r"\clearpage")
    return "\n".join(out)


def champions_section(analysis_dir, dims):
    out = [r"\section{Champion convergence on representative functions}",
           r"Fixed-budget mean best-fitness curves for a curated champion set "
           r"(the best model of each family plus all MN-FDA variants), on a "
           r"representative subset of functions spanning easy (OneMax, "
           r"LeadingOnes), long-range (LABS), NP-hard (IsingTriangular, MIS) and "
           r"deceptive (ConcatenatedTrap) landscapes."]
    for sel in SEL_ORDER:
        cdir = os.path.join(analysis_dir, "champions", sel)
        if not os.path.isdir(cdir):
            continue
        out.append(rf"\subsection*{{Selection {sel}}}")
        for dim in dims:
            imgs = []
            for fid in REP_FIDS:
                p = os.path.join("champions", sel, f"fixed_budget_f{fid}_dim{dim}.pdf")
                if os.path.exists(os.path.join(analysis_dir, p)):
                    imgs.append((fid, p))
            if not imgs:
                continue
            out.append(r"\begin{figure}[htbp]\centering")
            for i, (fid, p) in enumerate(imgs):
                out.append(rf"\begin{{minipage}}{{0.32\linewidth}}\centering"
                           rf"\includegraphics[width=\linewidth]{{{p}}}\\"
                           rf"{{\footnotesize f{fid} {_tex(REP_NAME.get(fid,''))}}}"
                           rf"\end{{minipage}}"
                           + (r"\hfill" if (i + 1) % 3 else r"\\[4pt]"))
            out.append(rf"\caption{{Champion convergence, selection {sel}, "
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
\title{Bounded-treewidth BN-EDAs vs MN-FDA on the PBO suite:\\
comparison tables and figures}
\author{Generated by scripts/make\_bn\_mnfda\_report.py}
\date{\today}
\begin{document}
\maketitle
\begin{abstract}
This report collects the tables and figures produced by
\texttt{scripts/analyze\_bn\_mnfda\_results.py} on the results of
\texttt{slurm/launch\_bn\_mnfda\_pbo.py}: job completion, an overall ranking of
all model$\times$selection combinations, per-function comparison tables by
algorithm group, and champion convergence curves.
\end{abstract}
\tableofcontents
\clearpage
"""


def main():
    analysis_dir = (sys.argv[1] if len(sys.argv) > 1
                    else "results/pbo_bn_mnfda_analysis")
    out_tex = (sys.argv[2] if len(sys.argv) > 2
               else os.path.join(analysis_dir, "bn_mnfda_report.tex"))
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
             r"\texttt{ranking\_dim*.csv}, \texttt{aocc\_dim*.csv}, "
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
