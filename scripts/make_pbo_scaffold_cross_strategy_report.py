"""
make_pbo_scaffold_cross_strategy_report.py -- assemble LaTeX report from
cross-strategy analysis outputs.

Usage:
    python3 scripts/make_pbo_scaffold_cross_strategy_report.py
"""
import os
import sys
import subprocess
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(_ROOT, "results", "pbo_scaffold_cross_strategy")

STRATEGY_LABELS = {
    "S0_Baseline": r"S0 \textsc{Baseline}: standard BN sampling, elitist replacement, uniform weighting",
    "S1_Partial":  r"S1 \textsc{Partial}: partial sampling $k{=}1$, MPC, parent--offspring replacement, proportional weighting, inverse-entropy clique selection",
    "S2_OnlineUV": r"S2 \textsc{OnlineUV}: S1 + OnlineUnivariateInit($\alpha{=}0.8$) + dynamic coupling cliques (G-test, $\alpha{=}0.01$)",
    "S3_DynCliq":  r"S3 \textsc{DynCliq}: S1 + dynamic coupling cliques (G-test, $\alpha{=}0.01$, average linkage)",
}

DIMS = [16, 64, 100]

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
    return str(s).replace("_", r"\_").replace("|", "$|$").replace("%", r"\%")


def read_csv(subdir, fname):
    path = os.path.join(OUT, subdir, fname)
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


def read_text(subdir, fname):
    path = os.path.join(OUT, subdir, fname)
    if os.path.exists(path):
        return open(path).read().strip()
    return ""


def fig(path, caption, width=r"\linewidth", placement="H"):
    if not os.path.exists(os.path.join(OUT, path)):
        return ""
    return (
        f"\\begin{{figure}}[{placement}]\n\\centering\n"
        f"\\includegraphics[width={width}]{{{path}}}\n"
        f"\\caption{{{caption}}}\n"
        "\\end{figure}\n\n"
    )


def build_report():
    parts = []

    # Preamble
    parts.append(r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2cm]{geometry}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{xcolor}
\usepackage{hyperref}
\usepackage{longtable}
\usepackage{float}
\usepackage{caption}
\captionsetup{font=small}

\title{Cross-Strategy Comparison of JT Scaffold EDAs on the PBO Suite}
\author{Roberto Santana}
\date{\today}

\begin{document}
\maketitle
\tableofcontents
\newpage
""")

    # ---- Section 1: Introduction ----
    parts.append(r"""
\section{Introduction}

This report compares four strategy classes applied to the 19 JT Scaffold EDA
variants on the PBO benchmark suite (f1--f25), across three problem dimensions
$n \in \{16, 64, 100\}$ and two population sizes ($10n$ and $50n$).

\subsection{Strategy Classes}

\begin{description}
""")
    for sid, desc in STRATEGY_LABELS.items():
        parts.append(f"  \\item[{_tex(sid)}] {desc}\n")
    parts.append(r"""\end{description}

The Baseline group additionally includes P3 and LT-GOMEA as external baselines,
bringing its total to 21 algorithms (42 combinations with two population sizes).
The three new strategy groups (S1--S3) each contain the same 19 JT Scaffold
variants, giving 38 combinations per strategy. The total number of distinct
(algorithm, strategy, population) combinations is 156.

""")

    # ---- Section 2: Strategy Comparison ----
    parts.append(r"""
\section{Strategy-Level Comparison}

""")

    # Strategy comparison table
    strat = read_csv("strategy_summary", "strategy_comparison.csv")
    if not strat.empty:
        parts.append(r"""
\begin{table}[H]
\centering
\caption{Mean success rate, normalized quality, and average rank per strategy class and dimension.
Lower average rank is better. Higher success rate and normalized quality are better.}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{l rrr rrr rrr}
\toprule
""")
        parts.append(" & " + " & ".join(
            f"\\multicolumn{{3}}{{c}}{{$n={d}$}}" for d in DIMS) + r" \\" + "\n")
        parts.append("Strategy & " + " & ".join(
            "Succ & NQ & Rank" for _ in DIMS) + r" \\" + "\n")
        parts.append("\\midrule\n")
        for sid in ["S0_Baseline", "S1_Partial", "S2_OnlineUV", "S3_DynCliq"]:
            cells = []
            for d in DIMS:
                row = strat[(strat["strategy"] == sid) & (strat["dimension"] == d)]
                if row.empty:
                    cells.extend(["--", "--", "--"])
                else:
                    r = row.iloc[0]
                    cells.append(f"{r['mean_success_rate']:.3f}")
                    cells.append(f"{r['mean_norm_quality']:.3f}")
                    cells.append(f"{r['mean_avg_rank']:.1f}")
            parts.append(f"{_tex(sid)} & " + " & ".join(cells) + r" \\" + "\n")
        parts.append(r"""\bottomrule
\end{tabular}
\end{table}

""")

    # Strategy success rate bar chart
    parts.append(fig("strategy_summary/strategy_success_rate.pdf",
                      "Mean success rate per strategy class across dimensions."))

    # Strategy x function heatmaps
    for d in DIMS:
        parts.append(fig(
            f"strategy_summary/strategy_function_heatmap_dim{d}.pdf",
            f"Success rate per strategy and function, $n={d}$.",
            width=r"\linewidth"))

    # ---- Section 3: Overall Top 20 Rankings ----
    parts.append(r"""
\section{Overall Top-20 Rankings}

To provide a comprehensive and transparent evaluation across all 156 (algorithm, strategy, population) combinations,
we examine performance from two complementary ranking perspectives:

\begin{enumerate}
  \item \textbf{Global Success-Rate Ranking (Macro Success Rate $\to$ Evals):}
  Algorithms are ranked directly by their macro-average \textbf{Success rate} across all 25 PBO benchmark functions (higher is better). Ties in success rate are broken by the \textbf{mean number of evaluations} required to reach the best solution (lower is better), followed by mean normalized quality. This ranking highlights which algorithms reliably solve the largest fraction of problems in the suite.

  \item \textbf{Friedman Average Rank (Instance-Level Efficiency):}
  For each problem function $f_i \in \{1, \dots, 25\}$, algorithms are ranked from $1$ to $156$ according to:
  \begin{itemize}
    \item Primary: \textbf{Success rate} on function $f_i$ (higher is better).
    \item Secondary (if $\text{Success rate} > 0$): \textbf{Average number of evaluations} on $f_i$ (lower is better).
    \item Secondary (if $\text{Success rate} = 0$): \textbf{Average fitness} on $f_i$ (higher is better), followed by evaluations.
  \end{itemize}
  These per-function ranks are then averaged across all 25 functions to compute the non-parametric Friedman $\text{Avg Rank}$. This metric rewards algorithms that solve individual problems with minimal evaluation expenditure.
\end{enumerate}

These two views reveal complementary algorithmic strengths: large populations ($50n$) excel under Global Success Rate because their sample diversity enables them to solve difficult epistatic and deceptive functions that smaller populations fail on. Conversely, compact populations ($10n$) and fast constructive solvers (like P3) excel under Friedman Average Rank because their evaluation footprints on separable and unimodal functions are exceptionally small.

""")

    for d in DIMS:
        succ_df = read_csv("overall", f"ranking_by_success_dim{d}.csv")
        rank_df = read_csv("overall", f"ranking_by_rank_dim{d}.csv")
        friedman = read_text("overall", f"friedman_dim{d}.txt")
        if succ_df.empty or rank_df.empty:
            continue

        parts.append(f"\\subsection{{$n={d}$}}\n\n")

        # Table 1: Top 20 by Overall Success Rate
        top20_sc = succ_df.head(20)
        parts.append(f"""\\begin{{table}}[H]
\\centering
\\caption{{Top-20 algorithm--strategy--population combinations ranked by \\textbf{{Overall Success Rate}} (primary) and Mean Evaluations (secondary tie-breaker), $n={d}$.}}
\\small
\\setlength{{\\tabcolsep}}{{4pt}}
\\begin{{tabular}}{{rlllrrrr}}
\\toprule
\\# & Algorithm & Strategy & Succ & Evals & Avg Rank & NQ \\\\
\\midrule
""")
        for i, (_, r) in enumerate(top20_sc.iterrows()):
            combo = r.get("combo", r.name) if "combo" in r.index else r.name
            parts.append(
                f"{i+1} & {_tex(combo)} & {_tex(r['strategy'])} & "
                f"{r['success_rate']:.3f} & {r['mean_evals']:.0f} & "
                f"{r['avg_rank']:.2f} & {r['mean_norm_quality']:.3f} \\\\\n"
            )
        parts.append(r"""\bottomrule
\end{tabular}
\end{table}

""")
        parts.append(fig(f"overall/top20_success_dim{d}.pdf",
                          f"Top-20 combinations by overall success rate, $n={d}$. Colors indicate strategy class.",
                          width=r"0.85\linewidth"))

        # Friedman test
        if friedman:
            import re
            m = re.search(r"chi2=([\d.]+),\s*p=([\d.e+\-]+)", friedman)
            if m:
                chi2_v = float(m.group(1))
                p_v = float(m.group(2))
                parts.append(
                    f"\\noindent Friedman test across all combinations "
                    f"(25 functions, $n={d}$): "
                    f"$\\chi^2={chi2_v:.1f}$, $p<10^{{{int(f'{p_v:.0e}'.split('e')[1])}}}$.\n\n"
                )

        # Table 2: Top 20 by Friedman Average Rank
        top20_rk = rank_df.head(20)
        parts.append(f"""\\begin{{table}}[H]
\\centering
\\caption{{Top-20 algorithm--strategy--population combinations ranked by \\textbf{{Friedman Average Rank}} across 25 PBO functions, $n={d}$.
Per-function ranking: 1st Success rate; 2nd Evals (if $\\text{{Succ}}>0$) or Mean fitness (if $\\text{{Succ}}=0$).}}
\\small
\\setlength{{\\tabcolsep}}{{4pt}}
\\begin{{tabular}}{{rlllrrrr}}
\\toprule
\\# & Algorithm & Strategy & Avg Rank & NQ & Succ & Evals \\\\
\\midrule
""")
        for i, (_, r) in enumerate(top20_rk.iterrows()):
            combo = r.get("combo", r.name) if "combo" in r.index else r.name
            parts.append(
                f"{i+1} & {_tex(combo)} & {_tex(r['strategy'])} & "
                f"{r['avg_rank']:.2f} & {r['mean_norm_quality']:.3f} & "
                f"{r['success_rate']:.3f} & {r['mean_evals']:.0f} \\\\\n"
            )
        parts.append(r"""\bottomrule
\end{tabular}
\end{table}

""")
        parts.append(fig(f"overall/top20_rank_dim{d}.pdf",
                          f"Top-20 combinations by Friedman average rank, $n={d}$. Colors indicate strategy class.",
                          width=r"0.85\linewidth"))

    # ---- Section 4: Best Algorithm per Function ----
    parts.append(r"""
\section{Best Algorithm per Function}

For each function and dimension, we identify the single best-performing
(algorithm, strategy, population) combination. The winner is selected using the exact
same hierarchical ranking criteria:
\begin{itemize}
  \item Primary criterion: highest \textbf{Success rate}.
  \item If $\text{Success rate} > 0$ and tied: lowest \textbf{average number of evaluations}.
  \item If $\text{Success rate} = 0$: highest \textbf{average fitness}, followed by lowest average evaluations.
\end{itemize}

""")

    winners = read_csv("winners", "best_per_function.csv")
    win_counts = read_csv("winners", "win_counts.csv")

    if not win_counts.empty:
        parts.append(r"""
\begin{table}[H]
\centering
\caption{Number of functions (out of 25) won by each strategy class per dimension.}
\setlength{\tabcolsep}{10pt}
\begin{tabular}{l rrr}
\toprule
Strategy & $n=16$ & $n=64$ & $n=100$ \\
\midrule
""")
        for sid in ["S0_Baseline", "S1_Partial", "S2_OnlineUV", "S3_DynCliq"]:
            cells = []
            for d in DIMS:
                row = win_counts[win_counts["dimension"] == d]
                if not row.empty and sid in win_counts.columns:
                    cells.append(str(int(row[sid].iloc[0])))
                else:
                    cells.append("0")
            parts.append(f"{_tex(sid)} & " + " & ".join(cells) + r" \\" + "\n")
        parts.append(r"""\bottomrule
\end{tabular}
\end{table}

""")

    for d in DIMS:
        dsub = winners[winners["dimension"] == d] if not winners.empty else pd.DataFrame()
        if dsub.empty:
            continue
        parts.append(f"\\subsection{{$n={d}$}}\n\n")
        parts.append(f"""\\begin{{table}}[H]
\\centering
\\caption{{Best algorithm per function, $n={d}$.}}
\\small
\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{lllrrr}}
\\toprule
Function & Winner & Strategy & Succ & Fitness & Evals \\\\
\\midrule
""")
        for _, r in dsub.iterrows():
            fname = FN_NAMES.get(int(r["function_id"]), f"f{int(r['function_id'])}")
            strat_short = r["strategy"].replace("S0_", "").replace("S1_", "").replace("S2_", "").replace("S3_", "")
            parts.append(
                f"f{int(r['function_id'])} {_tex(fname)} & {_tex(r['winner'])} & "
                f"{_tex(strat_short)} & {r['success_rate']:.2f} & "
                f"{r['mean_fitness']:.2f} & {r['mean_evals']:.0f} \\\\\n"
            )
        parts.append(r"""\bottomrule
\end{tabular}
\end{table}

""")

    # ---- Section 5: Per-Function Top 20 (selected functions) ----
    parts.append(r"""
\section{Per-Function Top-20 Analysis (Selected Functions)}

We show the top-20 results for selected interesting functions where the
new strategies particularly help or hurt performance. The full per-function
data is available in the CSV files.

""")

    pfunc = read_csv("per_function", "top20_per_function.csv")
    if not pfunc.empty:
        interesting = [7, 14, 18, 22, 24]
        for fid in interesting:
            fname = FN_NAMES.get(fid, f"f{fid}")
            for d in [64, 100]:
                sub = pfunc[(pfunc["function_id"] == fid) & (pfunc["dimension"] == d)]
                if sub.empty:
                    continue
                top10 = sub.head(10)
                parts.append(f"\\subsection{{f{fid} {_tex(fname)}, $n={d}$}}\n\n")
                parts.append(f"""\\begin{{table}}[H]
\\centering
\\caption{{Top-10 algorithms for f{fid} {_tex(fname)}, $n={d}$.}}
\\small
\\setlength{{\\tabcolsep}}{{4pt}}
\\begin{{tabular}}{{rlrrrr}}
\\toprule
\\# & Algorithm & Succ & Mean fit & Std & Evals \\\\
\\midrule
""")
                for i, (_, r) in enumerate(top10.iterrows()):
                    parts.append(
                        f"{i+1} & {_tex(r['combo'])} & "
                        f"{r['success_rate']:.2f} & {r['mean_fitness']:.2f} & "
                        f"{r['std_fitness']:.2f} & {r['mean_evals']:.0f} \\\\\n"
                    )
                parts.append(r"""\bottomrule
\end{tabular}
\end{table}

""")

    # ---- Section 6: Discussion ----
    parts.append(r"""
\section{Discussion}

\subsection{Key Findings}

\begin{enumerate}

\item \textbf{Dual ranking perspectives reveal distinct algorithmic trade-offs.}
Evaluating algorithms by both \textbf{Overall Success Rate} (macro-average percentage of problems solved) and \textbf{Friedman Average Rank} (per-function ordinal ranking) clarifies the trade-off between search reliability and evaluation speed:
\begin{itemize}
  \item Large populations ($50n$) dominate the \textbf{Overall Success Rate} rankings because their structural diversity allows them to solve hard, deceptive, and rugged functions that compact populations cannot escape.
  \item Compact populations ($10n$) and fast constructive solvers (like P3) dominate the \textbf{Friedman Average Rank} because they reach empirical optima on easy, separable, and unimodal landscapes in dozens to hundreds of evaluations, securing top ranks ($1$--$5$) on those instances.
\end{itemize}

\item \textbf{At $n=16$, Partial Sampling achieves 100\% success across the entire benchmark suite.}
Under the Overall Success Rate ranking, 12 distinct \texttt{S1\_Partial} ($50n$) configurations achieve a flawless \textbf{100\% success rate} (1.000) across all 25 PBO problems. The most evaluation-efficient among them is \texttt{DiagClean$|$Part$|$50n}, which solves every problem in an average of ${\sim}2{,}356$ evaluations.
Under the Friedman Average Rank, \texttt{DiagClean$|$Part$|$10n} is the top individual configuration overall (rank 29.10, 96.8\% success in only ${\sim}1{,}015$ evaluations), outperforming both \texttt{P3$|$Base$|$50n} (29.32) and \texttt{P3$|$Base$|$10n} (30.32).

\item \textbf{At $n=64$, Partial Sampling dominates problem coverage while P3 leads in speed.}
Under Overall Success Rate, \texttt{S1\_Partial} ($50n$) variants capture the top seven positions across the entire benchmark suite, led by \texttt{ActProbe$|$Part$|$50n}, \texttt{ActProbeDyn$|$Part$|$50n}, and \texttt{MPC-Probe$|$Part$|$50n} with a \textbf{92.8\% success rate} in ${\sim}145{,}000$ evaluations. External baseline P3 achieves an 80.8\% success rate (\#12).
Under Friedman Average Rank, P3 leads (rank 21.34 at $50n$ and 27.86 at $10n$) due to near-instant convergence on separable landscapes. Among pure EDA configurations, \texttt{DiagClean$|$Part$|$10n} is the top EDA (rank 42.88, ${\sim}26{,}527$ evaluations), followed by \texttt{DiagClean$|$Part$|$50n} (rank 44.08, 83.2\% success).
At the aggregate strategy level, \texttt{S1\_Partial} achieves the best overall average rank (72.2 vs.\ 84.8 for Baseline) and highest normalized quality (0.866 vs.\ 0.777).

\item \textbf{At $n=100$, P3 leads in evaluation efficiency, with EDAs close in success rate.}
Under Overall Success Rate, \texttt{P3$|$Base$|$50n} (82.4\% success, ${\sim}84{,}319$ evaluations) and \texttt{P3$|$Base$|$10n} (76.0\% success, ${\sim}23{,}932$ evaluations) lead, followed closely by \texttt{MPC-GOM$|$Base$|$50n} (76.0\%), \texttt{Sparse$|$Base$|$50n} (76.0\%), and \texttt{MPC-DiagBP$|$Base$|$50n} (75.2\%).
Under Friedman Average Rank, P3 achieves rank 15.32 ($50n$) and 21.24 ($10n$), while \texttt{AccNMI-G$|$Base$|$10n} (rank 46.72) and \texttt{DiagClean$|$Part$|$50n} (rank 47.42) are the top pure EDAs.
At the aggregate strategy level, \texttt{S1\_Partial} again achieves the top strategy rank across all 19 variants (72.8 vs.\ 76.4 for Baseline).

\item \textbf{Function-level wins highlight complementary algorithmic niches.}
Looking at the individual per-function winners:
\begin{itemize}
  \item At $n=16$, Baseline wins 18 functions (primarily P3 on unimodal landscapes, plus AccBP on neutrality functions in 22 evals). Partial wins 3 functions (LABS f18, ConcatenatedTrap f24, LeadingOnesRuggedness3 f17). OnlineUV wins 3 functions (OneMaxEpistasis f7, OneMaxRuggedness2 f9, NQueens f23). DynCliq wins 1 function (OneMaxRuggedness3 f10).
  \item At $n=64$, Baseline wins 16 functions. OnlineUV captures 5 wins (including LeadingOnes f2 in only 704 evaluations, and OneMaxRuggedness1--3). Partial wins 3 functions (LeadingOnesEpistasis f14, LeadingOnesRuggedness3 f17, ConcatenatedTrap f24). DynCliq wins 1 function (OneMaxNeutrality f6 in 641 evals).
  \item At $n=100$, Baseline wins 20 functions. OnlineUV wins 3 functions (OneMaxRuggedness1--3 with Direct and NMI-G). DynCliq wins 2 functions (OneMaxNeutrality f6 with Direct, and LeadingOnesDummy2 f12 with DiagClean).
\end{itemize}

\item \textbf{Dynamic cliques and online UV seeding provide targeted benefits.}
Dynamic coupling cliques (G-test, $\alpha=0.01$) and online univariate seeding provide decisive advantages on ruggedness and neutrality benchmarks by decoupling non-interacting variables and filtering out spurious correlation noise. On deceptive and epistatic functions like ConcatenatedTrap and LeadingOnesEpistasis, partial sampling preserves the necessary building block structures to achieve 100\% success where baseline configurations fail.

\end{enumerate}
""")

    parts.append(r"""
\end{document}
""")

    return "".join(parts)


def main():
    os.makedirs(OUT, exist_ok=True)
    tex_path = os.path.join(OUT, "cross_strategy_report.tex")
    pdf_path = os.path.join(OUT, "cross_strategy_report.pdf")

    tex = build_report()
    with open(tex_path, "w") as fh:
        fh.write(tex)
    print(f"LaTeX: {tex_path}")

    for _ in range(2):
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-output-directory", OUT,
             tex_path],
            cwd=OUT, capture_output=True, timeout=60
        )
    if os.path.exists(pdf_path):
        print(f"PDF:   {pdf_path}")
    else:
        print("PDF compilation failed. Check .log file.")


if __name__ == "__main__":
    main()
