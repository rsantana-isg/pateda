"""
analyze_pbo_scaffold_cross_strategy.py -- compare four JT Scaffold strategy
classes on the PBO suite and identify the best-performing variants.

Strategy classes:
  S0 "Baseline":  standard BN sampling, elitist replacement, uniform weighting
                  (19 JT scaffold + P3 + LT-GOMEA)
  S1 "Partial":   partial sampling k=1, MPC, parent-offspring, proportional
  S2 "OnlineUV":  S1 + OnlineUnivariateInit(α=0.8) + dynamic cliques
  S3 "DynCliq":   S1 + dynamic coupling cliques (gtest, α=0.01, avg linkage)

Outputs (in results/pbo_scaffold_cross_strategy/):
  per_function/   Best 20 variants per (function, dim): success rate + mean evals
  overall/        Best 20 overall per dim: avg rank, success rate, norm quality
  tables/         LaTeX tables
  figures/        Bar charts, heatmaps

Usage:
    python3 scripts/analyze_pbo_scaffold_cross_strategy.py [out_dir]
"""
from __future__ import annotations
import os
import re
import sys
import glob
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as scipy_stats

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STRATEGY_DIRS = {
    "S0_Baseline": os.path.join(_ROOT, "results", "pbo_scaffold_cluster"),
    "S1_Partial":  os.path.join(_ROOT, "results", "pbo_scaffold_partial_cluster"),
    "S2_OnlineUV": os.path.join(_ROOT, "results", "pbo_scaffold_partial_online_uv_cluster"),
    "S3_DynCliq":  os.path.join(_ROOT, "results", "pbo_scaffold_partial_dynamic_cliques_cluster"),
}

DEFAULT_OUT = os.path.join(_ROOT, "results", "pbo_scaffold_cross_strategy")

POP_MULTS = [10, 50]
EXP_RUNS = 5
DIR_RE = re.compile(
    r"^(?P<alg>(?:jt_scaffold_\w+|P3|LT_GOMEA))"
    r"_f(?P<fid>\d+)_dim(?P<dim>\d+)_p(?P<pop>\d+)_s(?P<seed>\d+)$"
)

SHORT_NAMES = {
    "jt_scaffold_direct": "Direct",
    "jt_scaffold_sparse_gtest": "Sparse",
    "jt_scaffold_accumbp": "AccBP",
    "jt_scaffold_accumbp_gtest": "AccBP-G",
    "jt_scaffold_nmi": "NMI",
    "jt_scaffold_nmi_gtest": "NMI-G",
    "jt_scaffold_lt": "LT",
    "jt_scaffold_flt": "FLT",
    "jt_scaffold_active_probe": "ActProbe",
    "jt_scaffold_active_probe_dyn": "ActProbeDyn",
    "jt_scaffold_accumbp_probe": "AccBP-Probe",
    "jt_scaffold_diag_clean": "DiagClean",
    "jt_scaffold_epoch": "Epoch",
    "jt_scaffold_mpc_feedback": "MPC-FB",
    "jt_scaffold_mpc_probe": "MPC-Probe",
    "jt_scaffold_accumnmi_gtest": "AccNMI-G",
    "jt_scaffold_mpc_clique_gom": "MPC-GOM",
    "jt_scaffold_mpc_diagnosed_accumbp": "MPC-DiagBP",
    "jt_scaffold_omnibus": "Omnibus",
    "P3": "P3",
    "LT_GOMEA": "LT-GOMEA",
}

STRATEGY_COLORS = {
    "S0_Baseline": "#4C72B0",
    "S1_Partial":  "#DD8452",
    "S2_OnlineUV": "#55A868",
    "S3_DynCliq":  "#C44E52",
}

STRATEGY_SHORT = {
    "S0_Baseline": "Base",
    "S1_Partial":  "Part",
    "S2_OnlineUV": "OUV",
    "S3_DynCliq":  "DynC",
}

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

plt.rcParams.update({
    "font.size": 12, "axes.labelsize": 13,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9,
})


def pop_mult_of(dim, pop):
    if dim == 0:
        return 0
    m = pop // dim
    return m if m in POP_MULTS else 0


# ---------------------------------------------------------------------------
# Scan all strategy directories
# ---------------------------------------------------------------------------
def scan_all():
    all_rows = []
    for strategy, data_root in STRATEGY_DIRS.items():
        if not os.path.isdir(data_root):
            print(f"  WARNING: {data_root} not found, skipping {strategy}")
            continue
        n_found = 0
        for d in os.listdir(data_root):
            p = os.path.join(data_root, d)
            if not os.path.isdir(p):
                continue
            m = DIR_RE.match(d)
            if not m:
                continue
            alg = m["alg"]
            fid, dim, pop, seed = int(m["fid"]), int(m["dim"]), int(m["pop"]), int(m["seed"])
            pmult = pop_mult_of(dim, pop)
            js = glob.glob(os.path.join(p, "*.json"))
            if not js:
                continue
            try:
                J = json.load(open(js[0]))
                fname = J.get("function_name")
                for ri, r in enumerate(J["scenarios"][0]["runs"]):
                    all_rows.append(dict(
                        strategy=strategy, algorithm=alg,
                        function_id=fid, function_name=fname,
                        dimension=dim, pop_size=pop, pop_mult=pmult,
                        seed=seed, run_idx=ri,
                        best_y=float(r["best"]["y"]),
                        evals=int(r["best"]["evals"]),
                        total_evals=int(r.get("evals", 0)),
                    ))
                n_found += 1
            except Exception:
                pass
        print(f"  {strategy}: {n_found} folders scanned")
    return pd.DataFrame(all_rows)


def add_quality_success(runs):
    runs = runs.copy()
    g = runs.groupby(["function_id", "dimension"])["best_y"]
    fmin = g.transform("min")
    fmax = g.transform("max")
    span = (fmax - fmin).replace(0, np.nan)
    runs["norm_quality"] = ((runs["best_y"] - fmin) / span).fillna(1.0)
    runs["reached_best"] = np.isclose(runs["best_y"], fmax)
    return runs


def make_combo(row):
    short = SHORT_NAMES.get(row["algorithm"], row["algorithm"])
    strat = STRATEGY_SHORT.get(row["strategy"], row["strategy"])
    pop = f"{row['pop_mult']}n"
    return f"{short}|{strat}|{pop}"


def _tex(s):
    return str(s).replace("_", r"\_").replace("|", "$|$")


def make_sort_key(sr: float, me: float, mf: float):
    """Ranking criteria per function:
    1. Primary: Success rate (higher is better).
    2. If success_rate > 0: secondary is Mean evals (lower is better),
                            tertiary is Mean fitness (higher is better).
    3. If success_rate == 0: secondary is Mean fitness (higher is better),
                             tertiary is Mean evals (lower is better).
    """
    if sr > 0:
        return (1, float(sr), -float(me), float(mf))
    else:
        return (0, 0.0, float(mf), -float(me))


def compute_per_function_ranks(dim_df, combos):
    """Rank algorithms per function: 1st Success rate (desc).
    If sr > 0: 2nd Evals (asc).
    If sr == 0: 2nd Mean fitness (desc).
    """
    fids = sorted(dim_df["function_id"].unique())
    ranks = pd.DataFrame(index=fids, columns=combos, dtype=float)
    for fid in fids:
        sub = dim_df[dim_df["function_id"] == fid]
        grp = sub.groupby("combo").agg(
            success_rate=("reached_best", "mean"),
            mean_evals=("evals", "mean"),
            mean_fitness=("best_y", "mean"),
        ).reset_index()
        grp["sort_key"] = [make_sort_key(sr, me, mf) for sr, me, mf in zip(grp["success_rate"], grp["mean_evals"], grp["mean_fitness"])]
        grp = grp.sort_values(by="sort_key", ascending=False)
        keys = list(grp["sort_key"])
        rank_list = []
        i = 0
        while i < len(keys):
            j = i
            while j < len(keys) and keys[j] == keys[i]:
                j += 1
            avg_r = (i + 1 + j) / 2.0
            for _ in range(i, j):
                rank_list.append(avg_r)
            i = j
        grp["rank"] = rank_list
        for _, r in grp.iterrows():
            ranks.loc[fid, r["combo"]] = r["rank"]
    return ranks


# ---------------------------------------------------------------------------
# Per-function top 20
# ---------------------------------------------------------------------------
def write_per_function(runs, out):
    fdir = os.path.join(out, "per_function")
    os.makedirs(fdir, exist_ok=True)

    dims = sorted(runs["dimension"].unique())
    fids = sorted(runs["function_id"].unique())

    all_tables = []
    for dim in dims:
        for fid in fids:
            sub = runs[(runs["dimension"] == dim) & (runs["function_id"] == fid)]
            if sub.empty:
                continue
            fname = FN_NAMES.get(fid, f"f{fid}")
            # per combo: success rate, mean best_y, mean evals
            grp = sub.groupby("combo").agg(
                strategy=("strategy", "first"),
                success_rate=("reached_best", "mean"),
                mean_fitness=("best_y", "mean"),
                std_fitness=("best_y", "std"),
                mean_evals=("evals", "mean"),
                n_runs=("best_y", "count"),
            ).reset_index()
            grp["sort_key"] = [make_sort_key(sr, me, mf) for sr, me, mf in zip(grp["success_rate"], grp["mean_evals"], grp["mean_fitness"])]
            grp = grp.sort_values(by="sort_key", ascending=False).head(20)
            grp.insert(0, "function_id", fid)
            grp.insert(1, "function_name", fname)
            grp.insert(2, "dimension", dim)
            all_tables.append(grp.drop(columns=["sort_key"]))

    if all_tables:
        big = pd.concat(all_tables, ignore_index=True)
        big.to_csv(os.path.join(fdir, "top20_per_function.csv"), index=False)

        # LaTeX tables per dimension
        for dim in dims:
            dsub = big[big["dimension"] == dim]
            lines = [
                f"% Top-20 per function, n={dim}. Sorted by mean fitness.",
                "\\tiny",
                "\\setlength{\\tabcolsep}{3pt}",
                "\\begin{tabular}{llrrrrr}", "\\hline",
                "Function & Algorithm & Succ & Mean fit & Std & Evals & Runs \\\\",
                "\\hline",
            ]
            for fid in fids:
                fsub = dsub[dsub["function_id"] == fid]
                if fsub.empty:
                    continue
                fname = FN_NAMES.get(fid, f"f{fid}")
                for i, (_, r) in enumerate(fsub.iterrows()):
                    fn_col = f"f{fid} {fname}" if i == 0 else ""
                    lines.append(
                        f"{_tex(fn_col)} & {_tex(r['combo'])} & "
                        f"{r['success_rate']:.2f} & {r['mean_fitness']:.2f} & "
                        f"{r['std_fitness']:.2f} & {r['mean_evals']:.0f} & "
                        f"{int(r['n_runs'])} \\\\"
                    )
                lines.append("\\hline")
            lines += ["\\end{tabular}"]
            with open(os.path.join(fdir, f"table_top20_dim{dim}.tex"), "w") as fh:
                fh.write("\n".join(lines) + "\n")
    print(f"  per_function/ top20 tables written")
    return big if all_tables else pd.DataFrame()


# ---------------------------------------------------------------------------
# Overall top 20 ranking per dimension
# ---------------------------------------------------------------------------
def write_overall(runs, out):
    odir = os.path.join(out, "overall")
    os.makedirs(odir, exist_ok=True)

    dims = sorted(runs["dimension"].unique())
    combos = sorted(runs["combo"].unique())
    print(f"  {len(combos)} total (algorithm, strategy, pop) combinations")

    for dim in dims:
        d = runs[runs["dimension"] == dim]
        ranks = compute_per_function_ranks(d, combos)
        avg_rank = ranks.mean(axis=0)
        mean_q = d.groupby("combo")["norm_quality"].mean()
        succ = d.groupby("combo")["reached_best"].mean()
        mean_evals = d.groupby("combo")["evals"].mean()
        strat = d.groupby("combo")["strategy"].first()
        tab = pd.DataFrame({
            "strategy": strat,
            "avg_rank": avg_rank,
            "mean_norm_quality": mean_q,
            "success_rate": succ,
            "mean_evals": mean_evals,
            "n_functions": ranks.notna().sum(axis=0),
        })
        tab_rank = tab.sort_values(by=["avg_rank", "mean_evals"], ascending=[True, True])
        tab_rank.index.name = "combo"
        tab_rank.to_csv(os.path.join(odir, f"ranking_dim{dim}.csv"))
        tab_rank.to_csv(os.path.join(odir, f"ranking_by_rank_dim{dim}.csv"))

        tab_succ = tab.sort_values(by=["success_rate", "mean_evals", "mean_norm_quality"], ascending=[False, True, False])
        tab_succ.index.name = "combo"
        tab_succ.to_csv(os.path.join(odir, f"ranking_by_success_dim{dim}.csv"))

        # Friedman test
        complete = ranks.dropna(axis=1, how="any")
        if complete.shape[1] >= 3 and complete.shape[0] >= 3:
            try:
                fr_stat, fr_p = scipy_stats.friedmanchisquare(
                    *[complete[c].values for c in complete.columns])
            except Exception:
                fr_stat, fr_p = np.nan, np.nan
        else:
            fr_stat, fr_p = np.nan, np.nan
        with open(os.path.join(odir, f"friedman_dim{dim}.txt"), "w") as fh:
            fh.write(f"Friedman across {complete.shape[1]} combinations "
                     f"({complete.shape[0]} functions, n={dim}):\n"
                     f"  chi2={fr_stat}, p={fr_p}\n")

        # Top 20 table (by Friedman Rank)
        top20_rk = tab_rank.head(20)
        lines = [
            f"% Overall top-20 ranking by Friedman rank, n={dim}.",
            "\\small",
            "\\setlength{\\tabcolsep}{5pt}",
            "\\begin{tabular}{llrrrr}", "\\hline",
            "Algorithm & Strategy & Avg rank & Norm Q & Success & Evals \\\\",
            "\\hline",
        ]
        for combo, r in top20_rk.iterrows():
            lines.append(
                f"{_tex(combo)} & {_tex(r['strategy'])} & "
                f"{r['avg_rank']:.2f} & {r['mean_norm_quality']:.3f} & "
                f"{r['success_rate']:.3f} & {r['mean_evals']:.0f} \\\\"
            )
        lines += ["\\hline", "\\end{tabular}"]
        with open(os.path.join(odir, f"table_top20_dim{dim}.tex"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
        with open(os.path.join(odir, f"table_top20_rank_dim{dim}.tex"), "w") as fh:
            fh.write("\n".join(lines) + "\n")

        # Top 20 table (by Overall Success Rate)
        top20_sc = tab_succ.head(20)
        lines_sc = [
            f"% Overall top-20 ranking by success rate, n={dim}.",
            "\\small",
            "\\setlength{\\tabcolsep}{5pt}",
            "\\begin{tabular}{llrrrr}", "\\hline",
            "Algorithm & Strategy & Success & Evals & Avg rank & Norm Q \\\\",
            "\\hline",
        ]
        for combo, r in top20_sc.iterrows():
            lines_sc.append(
                f"{_tex(combo)} & {_tex(r['strategy'])} & "
                f"{r['success_rate']:.3f} & {r['mean_evals']:.0f} & "
                f"{r['avg_rank']:.2f} & {r['mean_norm_quality']:.3f} \\\\"
            )
        lines_sc += ["\\hline", "\\end{tabular}"]
        with open(os.path.join(odir, f"table_top20_success_dim{dim}.tex"), "w") as fh:
            fh.write("\n".join(lines_sc) + "\n")

        # Figure: top 20 avg rank
        fig, ax = plt.subplots(figsize=(9, 6))
        colors = [STRATEGY_COLORS.get(s, "#888") for s in top20_rk["strategy"]]
        ax.barh(range(len(top20_rk)), top20_rk["avg_rank"].values, color=colors)
        ax.set_yticks(range(len(top20_rk)))
        ax.set_yticklabels(top20_rk.index, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel(f"Average rank (lower better), n={dim}")
        # Legend
        from matplotlib.patches import Patch
        handles = [Patch(color=STRATEGY_COLORS[s], label=s)
                   for s in STRATEGY_DIRS if s in top20_rk["strategy"].values]
        ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(odir, f"top20_rank_dim{dim}.pdf"))
        plt.close(fig)

        # Figure: top 20 success rate
        top20_sr = tab.sort_values(by=["success_rate", "mean_evals"], ascending=[False, True]).head(20)
        fig, ax = plt.subplots(figsize=(9, 6))
        colors_sr = [STRATEGY_COLORS.get(s, "#888") for s in top20_sr["strategy"]]
        ax.barh(range(len(top20_sr)), top20_sr["success_rate"].values, color=colors_sr)
        ax.set_yticks(range(len(top20_sr)))
        ax.set_yticklabels(top20_sr.index, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel(f"Success rate (higher better), n={dim}")
        ax.set_xlim(0, 1.02)
        handles = [Patch(color=STRATEGY_COLORS[s], label=s)
                   for s in STRATEGY_DIRS if s in top20_sr["strategy"].values]
        ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(odir, f"top20_success_dim{dim}.pdf"))
        plt.close(fig)

    print("  overall/ rankings and figures written")


# ---------------------------------------------------------------------------
# Strategy comparison summary
# ---------------------------------------------------------------------------
def write_strategy_summary(runs, out):
    sdir = os.path.join(out, "strategy_summary")
    os.makedirs(sdir, exist_ok=True)

    dims = sorted(runs["dimension"].unique())
    combos = sorted(runs["combo"].unique())

    # Per strategy: mean success rate, mean norm quality, mean avg rank
    rows = []
    for dim in dims:
        d = runs[runs["dimension"] == dim]
        ranks = compute_per_function_ranks(d, combos)
        avg_rank = ranks.mean(axis=0)
        for strat in STRATEGY_DIRS:
            strat_combos = [c for c in d["combo"].unique()
                            if d[d["combo"] == c]["strategy"].iloc[0] == strat]
            if not strat_combos:
                continue
            sr = d[d["strategy"] == strat]["reached_best"].mean()
            nq = d[d["strategy"] == strat]["norm_quality"].mean()
            ar = avg_rank.reindex(strat_combos).mean()
            me = d[d["strategy"] == strat]["evals"].mean()
            n_algs = len(strat_combos)
            rows.append(dict(
                strategy=strat, dimension=dim,
                n_combos=n_algs,
                mean_success_rate=sr,
                mean_norm_quality=nq,
                mean_avg_rank=ar,
                mean_evals=me,
            ))
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(sdir, "strategy_comparison.csv"), index=False)

    # LaTeX table
    piv_sr = summary.pivot_table(index="strategy", columns="dimension",
                                  values="mean_success_rate")
    piv_nq = summary.pivot_table(index="strategy", columns="dimension",
                                  values="mean_norm_quality")
    piv_ar = summary.pivot_table(index="strategy", columns="dimension",
                                  values="mean_avg_rank")

    lines = [
        "% Strategy comparison: mean success rate / norm quality / avg rank.",
        "\\small",
        "\\setlength{\\tabcolsep}{5pt}",
        "\\begin{tabular}{l" + "rrr" * len(dims) + "}", "\\hline",
        "& " + " & ".join(
            f"\\multicolumn{{3}}{{c}}{{$n={d}$}}" for d in dims) + " \\\\",
        "Strategy & " + " & ".join(
            "Succ & NQ & Rank" for _ in dims) + " \\\\",
        "\\hline",
    ]
    for strat in STRATEGY_DIRS:
        if strat not in piv_sr.index:
            continue
        cells = []
        for d in dims:
            sr = piv_sr.loc[strat, d] if d in piv_sr.columns else np.nan
            nq = piv_nq.loc[strat, d] if d in piv_nq.columns else np.nan
            ar = piv_ar.loc[strat, d] if d in piv_ar.columns else np.nan
            cells.append(f"{sr:.3f}" if not np.isnan(sr) else "--")
            cells.append(f"{nq:.3f}" if not np.isnan(nq) else "--")
            cells.append(f"{ar:.1f}" if not np.isnan(ar) else "--")
        lines.append(f"{_tex(strat)} & " + " & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    with open(os.path.join(sdir, "table_strategy_comparison.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # Bar chart: strategy x dim success rate
    fig, axes = plt.subplots(1, len(dims), figsize=(5 * len(dims), 5), sharey=True)
    if len(dims) == 1:
        axes = [axes]
    strats = [s for s in STRATEGY_DIRS if s in piv_sr.index]
    for ax, dim in zip(axes, dims):
        vals = [piv_sr.loc[s, dim] if dim in piv_sr.columns else 0
                for s in strats]
        colors = [STRATEGY_COLORS[s] for s in strats]
        ax.bar(range(len(strats)), vals, color=colors)
        ax.set_xticks(range(len(strats)))
        ax.set_xticklabels([STRATEGY_SHORT[s] for s in strats], fontsize=10)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(f"n={dim}")
        if ax == axes[0]:
            ax.set_ylabel("Mean success rate")
    fig.tight_layout()
    fig.savefig(os.path.join(sdir, "strategy_success_rate.pdf"))
    plt.close(fig)

    # Strategy x function heatmap (success rate, dim=100)
    for dim in dims:
        d = runs[runs["dimension"] == dim]
        fids = sorted(d["function_id"].unique())
        mat = np.zeros((len(strats), len(fids)))
        for si, strat in enumerate(strats):
            for fi, fid in enumerate(fids):
                sub = d[(d["strategy"] == strat) & (d["function_id"] == fid)]
                mat[si, fi] = sub["reached_best"].mean() if len(sub) else np.nan
        fig, ax = plt.subplots(figsize=(14, 4))
        im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
        ax.set_xticks(range(len(fids)))
        ax.set_xticklabels([f"f{f}" for f in fids], fontsize=7, rotation=45)
        ax.set_yticks(range(len(strats)))
        ax.set_yticklabels([STRATEGY_SHORT[s] for s in strats], fontsize=10)
        fig.colorbar(im, ax=ax, label="Success rate")
        fig.tight_layout()
        fig.savefig(os.path.join(sdir, f"strategy_function_heatmap_dim{dim}.pdf"))
        plt.close(fig)

    print("  strategy_summary/ written")


# ---------------------------------------------------------------------------
# Per-function best algorithm (winner) table
# ---------------------------------------------------------------------------
def write_winners(runs, out):
    wdir = os.path.join(out, "winners")
    os.makedirs(wdir, exist_ok=True)

    dims = sorted(runs["dimension"].unique())
    fids = sorted(runs["function_id"].unique())

    rows = []
    for dim in dims:
        for fid in fids:
            sub = runs[(runs["dimension"] == dim) & (runs["function_id"] == fid)]
            if sub.empty:
                continue
            grp = sub.groupby("combo").agg(
                strategy=("strategy", "first"),
                success_rate=("reached_best", "mean"),
                mean_fitness=("best_y", "mean"),
                mean_evals=("evals", "mean"),
            ).reset_index()
            # Rank by user-specified criteria:
            # 1st: success rate
            # If sr > 0: 2nd evals (lower better)
            # If sr == 0: 2nd mean fitness (higher better), then evals
            grp["sort_key"] = [
                make_sort_key(sr, me, mf)
                for sr, me, mf in zip(grp["success_rate"], grp["mean_evals"], grp["mean_fitness"])
            ]
            best = grp.sort_values(by="sort_key", ascending=False).iloc[0]
            rows.append(dict(
                dimension=dim, function_id=fid,
                function_name=FN_NAMES.get(fid, ""),
                winner=best["combo"],
                strategy=best["strategy"],
                success_rate=best["success_rate"],
                mean_fitness=best["mean_fitness"],
                mean_evals=best["mean_evals"],
            ))
    winners = pd.DataFrame(rows)
    winners.to_csv(os.path.join(wdir, "best_per_function.csv"), index=False)

    # Count wins per strategy
    win_counts = winners.groupby(["dimension", "strategy"]).size().unstack(fill_value=0)
    win_counts.to_csv(os.path.join(wdir, "win_counts.csv"))

    # LaTeX winner tables per dim
    for dim in dims:
        dsub = winners[winners["dimension"] == dim]
        lines = [
            f"% Best algorithm per function, n={dim}.",
            "\\small",
            "\\setlength{\\tabcolsep}{4pt}",
            "\\begin{tabular}{llllrr}", "\\hline",
            "Function & Winner & Strategy & Succ & Fitness & Evals \\\\",
            "\\hline",
        ]
        for _, r in dsub.iterrows():
            lines.append(
                f"f{int(r['function_id'])} {_tex(r['function_name'])} & "
                f"{_tex(r['winner'])} & {_tex(STRATEGY_SHORT.get(r['strategy'], r['strategy']))} & "
                f"{r['success_rate']:.2f} & {r['mean_fitness']:.2f} & "
                f"{r['mean_evals']:.0f} \\\\"
            )
        lines += ["\\hline", "\\end{tabular}"]
        with open(os.path.join(wdir, f"table_winners_dim{dim}.tex"), "w") as fh:
            fh.write("\n".join(lines) + "\n")

    # Win count summary
    lines = [
        "% Number of functions won per strategy x dimension.",
        "\\setlength{\\tabcolsep}{10pt}",
        "\\begin{tabular}{l" + "r" * len(dims) + "}", "\\hline",
        "Strategy & " + " & ".join(f"$n={d}$" for d in dims) + " \\\\",
        "\\hline",
    ]
    for strat in STRATEGY_DIRS:
        cells = []
        for d in dims:
            v = win_counts.loc[d, strat] if d in win_counts.index and strat in win_counts.columns else 0
            cells.append(str(int(v)))
        lines.append(f"{_tex(strat)} & " + " & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    with open(os.path.join(wdir, "table_win_counts.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    print("  winners/ written")


# ---------------------------------------------------------------------------
def main():
    out = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT
    os.makedirs(out, exist_ok=True)
    print(f"Output: {out}\n")

    print("Scanning all strategy directories ...")
    runs = scan_all()
    if runs.empty:
        raise SystemExit("No data found")

    dims = sorted(runs["dimension"].unique())
    print(f"\n  Total: {len(runs)} runs, {runs['algorithm'].nunique()} algorithms, "
          f"{runs['strategy'].nunique()} strategies, dims={dims}\n")

    runs = add_quality_success(runs)
    runs["combo"] = runs.apply(make_combo, axis=1)

    print("Per-function top 20 ...")
    write_per_function(runs, out)

    print("Overall top 20 ...")
    write_overall(runs, out)

    print("Strategy summary ...")
    write_strategy_summary(runs, out)

    print("Winners ...")
    write_winners(runs, out)

    # Save full data
    runs.to_csv(os.path.join(out, "all_runs.csv"), index=False)
    print(f"\nDone. Output in {out}")


if __name__ == "__main__":
    main()
