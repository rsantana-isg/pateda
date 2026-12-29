#!/usr/bin/env python3
"""
Benchmark testing the five adaptive beta strategies with ONLY the single JT Scaffold model:
- Models: Single JT Scaffold model (MEM.s, k=8 parents bounded-treewidth BN)
- Dimension: n=64
- Population scales: N=10n (pop=640, cap=64,640) and N=50n (pop=3200, cap=323,200)
- Functions: f2 (LeadingOnes) and f24 (ConcatenatedTrap)
- 7 Configurations: Static b=1.5, Static b=2.0, S1 (FPS), S2 (VFS), S3 (ESS), S4 (Dual), S5 (RTR)
- 5 repetitions per cell across 14 local parallel CPU cores (28 cells = 140 runs).
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import json
import os
import subprocess
import sys
import time
import matplotlib.pyplot as plt
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from pateda.algorithms.jts import parse_tag, format_tag

ARTIFACT_DIR = "/home/roberto/.gemini/antigravity-cli/brain/2e7509cf-352b-45db-a24b-6b3432c81eeb"
OUT_ROOT = os.path.join(_ROOT, "results", "adaptive_beta_scaffold_study")
os.makedirs(OUT_ROOT, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)

CONFIGS = [
    ("boltz1.5", "Static b=1.5"),
    ("boltz2.0", "Static b=2.0"),
    ("boltz_fps", "S1: FPS (Progress)"),
    ("boltz_vfs", "S2: VFS (Variance)"),
    ("boltz_ess", "S3: ESS-Targeter"),
    ("boltz_dual", "S4: Dual (b-rho)"),
    ("boltz_rtr", "S5: RTR-Feedback"),
]

DIM = 64
FUNCS = [
    (2, "LeadingOnes (f2)", 64.0),
    (24, "ConcatenatedTrap (f24)", 12.60),
]

SCALES = [
    (10, "N=10n", 10 * DIM, 101 * 10 * DIM),
    (50, "N=50n", 50 * DIM, 101 * 50 * DIM),
]


def generate_jobs():
    jobs = []
    for factor, scale_lbl, pop_size, cap_evals in SCALES:
        for fid, fname, true_opt in FUNCS:
            for w_mode, w_label in CONFIGS:
                tag = (f"jts-L.tri_model-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-"
                       f"W.{w_mode}-SEL.1-SPLIT.uniform-TT.mean_best-MEM.s")
                fmt_tag = format_tag(parse_tag(tag))
                jobs.append({
                    "w_mode": w_mode,
                    "w_label": w_label,
                    "fid": fid,
                    "fname": fname,
                    "true_opt": true_opt,
                    "dim": DIM,
                    "scale": scale_lbl,
                    "factor": factor,
                    "pop": pop_size,
                    "cap": cap_evals,
                    "tag": tag,
                    "fmt_tag": fmt_tag,
                    "seed": 1,
                    "n_runs": 5,
                    "instance": 1,
                    "out_root": OUT_ROOT,
                })
    return jobs


def execute_job(job):
    t0 = time.time()
    cmd = [
        sys.executable,
        os.path.join(_ROOT, "scripts", "run_pbo_jts.py"),
        str(job["seed"]),
        str(job["n_runs"]),
        job["tag"],
        str(job["fid"]),
        str(job["dim"]),
        str(job["pop"]),
        str(job["cap"]),
        str(job["instance"]),
        job["out_root"],
    ]
    res = subprocess.run(cmd, cwd=_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    elapsed = time.time() - t0
    return job, res.returncode, elapsed, res.stderr, res.stdout


def parse_results(jobs):
    results = []
    for job in jobs:
        folder_name = (f"{job['fmt_tag']}_f{job['fid']}_dim{job['dim']}_p{job['pop']}_"
                       f"c{job['cap']}_i{job['instance']}_s{job['seed']}")
        folder_path = os.path.join(job["out_root"], folder_name)

        trace_path = os.path.join(folder_path, "jts_trace.json")
        ioh_matches = glob.glob(os.path.join(folder_path, "IOHprofiler_*.json"))

        if not os.path.isfile(trace_path) or not ioh_matches:
            print(f"[WARN] Missing data for {folder_name}")
            continue

        with open(trace_path, "r") as f:
            t_data = json.load(f)

        with open(ioh_matches[0], "r") as f:
            ioh_data = json.load(f)

        runs_t = t_data.get("runs", {})
        runs_ioh = ioh_data.get("scenarios", [{}])[0].get("runs", [])
        n_runs = len(runs_ioh)
        if n_runs == 0:
            continue

        true_opt = job["true_opt"]
        best_ys = [r["best"]["y"] for r in runs_ioh]
        evals_to_best = [r["best"]["evals"] for r in runs_ioh]

        hits = [1 if y >= true_opt - 1e-4 else 0 for y in best_ys]
        success_rate = float(np.mean(hits))
        succ_evals = [e for e, h in zip(evals_to_best, hits) if h == 1]
        mean_evals_succ = float(np.mean(succ_evals)) if succ_evals else float("nan")
        std_evals_succ = float(np.std(succ_evals)) if succ_evals else float("nan")

        beta_trajs = []
        for r in runs_t.values():
            bh = r.get("beta_history", [])
            if bh:
                beta_trajs.append(bh)

        results.append({
            "w_mode": job["w_mode"],
            "w_label": job["w_label"],
            "fid": job["fid"],
            "fname": job["fname"],
            "dim": job["dim"],
            "scale": job["scale"],
            "pop": job["pop"],
            "cap": job["cap"],
            "true_opt": true_opt,
            "n_runs": n_runs,
            "success_rate": success_rate,
            "n_hits": sum(hits),
            "mean_best": float(np.mean(best_ys)),
            "std_best": float(np.std(best_ys)),
            "best_ys": best_ys,
            "mean_evals_succ": mean_evals_succ,
            "std_evals_succ": std_evals_succ,
            "succ_evals": succ_evals,
            "beta_trajs": beta_trajs,
        })
    return results


def plot_and_summarize(results):
    summary_path = os.path.join(OUT_ROOT, "adaptive_beta_scaffold_summary.json")
    clean_res = [{k: v for k, v in r.items() if k != "beta_trajs"} for r in results]
    with open(summary_path, "w") as f:
        json.dump(clean_res, f, indent=2)
    print(f"Saved summary JSON: {summary_path}")

    colors = ["#7f7f7f", "#333333", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    # 1. Success Rate Bar Chart
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    scales = ["N=10n", "N=50n"]
    for row_idx, fid in enumerate([2, 24]):
        fname = "LeadingOnes (f2)" if fid == 2 else "ConcatenatedTrap (f24)"
        for col_idx, scale in enumerate(scales):
            ax = axes[row_idx, col_idx]
            sub = [r for r in results if r["fid"] == fid and r["scale"] == scale]
            if not sub:
                continue

            cfg_order = {c[0]: i for i, c in enumerate(CONFIGS)}
            sub = sorted(sub, key=lambda r: cfg_order.get(r["w_mode"], 99))

            labels = [r["w_label"] for r in sub]
            succs = [r["success_rate"] * 100 for r in sub]
            hits = [r["n_hits"] for r in sub]
            mbs = [r["mean_best"] for r in sub]
            true_opt = sub[0]["true_opt"]

            x = np.arange(len(labels))
            bars = ax.bar(x, succs, color=colors[:len(labels)], alpha=0.88, edgecolor="black", width=0.6)
            ax.set_title(f"JT Scaffold: {fname} ({scale}) - True Opt = {true_opt:.2f}", fontsize=12, fontweight="bold")
            ax.set_ylabel("Success Rate (%)", fontsize=11)
            ax.set_ylim(0, 118)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.5, axis="y")

            for bar, succ, h, mb in zip(bars, succs, hits, mbs):
                y = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2.0, y + 2.0,
                        f"{h}/5 ({succ:.0f}%)\nfit={mb:.2f}",
                        ha="center", va="bottom", fontsize=8, fontweight="bold")

    plot1_path = os.path.join(ARTIFACT_DIR, "adaptive_beta_scaffold_success.png")
    plt.savefig(plot1_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {plot1_path}")

    # 2. Search Efficiency (Evaluations to Optimum)
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    for row_idx, fid in enumerate([2, 24]):
        fname = "LeadingOnes (f2)" if fid == 2 else "ConcatenatedTrap (f24)"
        for col_idx, scale in enumerate(scales):
            ax = axes[row_idx, col_idx]
            sub = [r for r in results if r["fid"] == fid and r["scale"] == scale]
            if not sub:
                continue

            cfg_order = {c[0]: i for i, c in enumerate(CONFIGS)}
            sub = sorted(sub, key=lambda r: cfg_order.get(r["w_mode"], 99))

            labels = [r["w_label"] for r in sub]
            evals = [r["mean_evals_succ"] if not np.isnan(r["mean_evals_succ"]) else 0 for r in sub]
            errs = [r["std_evals_succ"] if not np.isnan(r["std_evals_succ"]) else 0 for r in sub]

            x = np.arange(len(labels))
            bars = ax.bar(x, evals, yerr=errs, capsize=4, color=colors[:len(labels)], alpha=0.88, edgecolor="black", width=0.6)
            ax.set_title(f"JT Scaffold: {fname} ({scale}) - Evals to Optimum", fontsize=12, fontweight="bold")
            ax.set_ylabel("Evaluations to Optimum", fontsize=11)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.5, axis="y")

            for bar, ev in zip(bars, evals):
                h = bar.get_height()
                if h > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2.0, h * 1.02,
                            f"{ev:,.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
                else:
                    ax.text(bar.get_x() + bar.get_width() / 2.0, 500,
                            "Failed", ha="center", va="bottom", fontsize=8, color="red")

    plot2_path = os.path.join(ARTIFACT_DIR, "adaptive_beta_scaffold_evals.png")
    plt.savefig(plot2_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {plot2_path}")

    # 3. Trajectories Plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    traj_colors = {"boltz_fps": "#1f77b4", "boltz_vfs": "#ff7f0e", "boltz_ess": "#2ca02c",
                   "boltz_dual": "#d62728", "boltz_rtr": "#9467bd"}

    for row_idx, fid in enumerate([2, 24]):
        fname = "LeadingOnes (f2)" if fid == 2 else "ConcatenatedTrap (f24)"
        for col_idx, scale in enumerate(scales):
            ax = axes[row_idx, col_idx]
            sub = [r for r in results if r["fid"] == fid and r["scale"] == scale]

            for r in sub:
                w_mode = r["w_mode"]
                if w_mode not in traj_colors:
                    continue
                trajs = r["beta_trajs"]
                if not trajs:
                    continue
                max_len = max(len(t) for t in trajs)
                padded = np.full((len(trajs), max_len), np.nan)
                for i, t in enumerate(trajs):
                    padded[i, :len(t)] = t
                mean_t = np.nanmean(padded, axis=0)
                gens = np.arange(len(mean_t))
                ax.plot(gens, mean_t, label=r["w_label"], color=traj_colors[w_mode], lw=2.2)

            ax.axhline(1.5, ls="--", color="#7f7f7f", alpha=0.6, label="Static b=1.5")
            ax.axhline(2.0, ls="--", color="#333333", alpha=0.6, label="Static b=2.0")
            ax.set_title(f"JT Scaffold: {fname} ({scale}) - Mean Beta Trajectory", fontsize=12, fontweight="bold")
            ax.set_xlabel("Generation", fontsize=10)
            ax.set_ylabel("Adapted Beta", fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(fontsize=8, loc="best")

    plot3_path = os.path.join(ARTIFACT_DIR, "adaptive_beta_scaffold_trajectories.png")
    plt.savefig(plot3_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {plot3_path}")

    # Generate Markdown Report
    report_path = os.path.join(ARTIFACT_DIR, "adaptive_beta_scaffold_study_report.md")
    with open(report_path, "w") as f:
        f.write("# Adaptive Beta Control Study on Single JT Scaffold Model ($n=64$, $N=10n$ vs $N=50n$)\n\n")
        f.write("## Executive Summary\n\n")
        f.write("This benchmark evaluates the performance of the five adaptive $\\beta$ control strategies when operating on the **single JT Scaffold model alone (`MEM.s`)** rather than the TriModel ensemble.\n")
        f.write("Everything else in the experimental setup is preserved: $k=8$ parents bounded-treewidth Bayesian network over mutual information, hybrid partial sampling ($\\rho=0.5$), Restricted Tournament Replacement (RTR, $w=\\max(2, \\lfloor N/20 \\rfloor)$), selection ratio 1.0 (`SEL.1`), and evaluation budget $101N$.\n\n")

        f.write("### Benchmark Matrix\n")
        f.write("- **Model**: Single JT Scaffold model alone (`MEM.s`)\n")
        f.write("- **Dimension**: $n=64$\n")
        f.write("- **Populations**: $N=10n$ ($N=640$, cap $64,640$) and $N=50n$ ($N=3,200$, cap $323,200$)\n")
        f.write("- **Test Problems**: $f_2$ (*LeadingOnes*, true opt $64.0$) and $f_{24}$ (*ConcatenatedTrap*, true opt $12.60$)\n")
        f.write("- **Repetitions**: 5 runs per cell across 14 local parallel CPU cores ($28$ cells = $140$ runs total).\n\n")

        for fid, fname in [(2, "LeadingOnes (f2)"), (24, "ConcatenatedTrap (f24)")]:
            opt = 64.0 if fid == 2 else 12.60
            f.write(f"---\n\n### Table: {fname} (True Optimum: {opt:.2f})\n\n")
            f.write("| Population Scale | Strategy / Configuration | Hits / 5 | Success % | Mean Best $\\pm$ Std | Evals to Optimum (Mean $\\pm$ Std) | Speedup vs Static $\\beta=1.5$ |\n")
            f.write("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |\n")

            for scale in scales:
                sub = [r for r in results if r["fid"] == fid and r["scale"] == scale]
                cfg_order = {c[0]: i for i, c in enumerate(CONFIGS)}
                sub = sorted(sub, key=lambda r: cfg_order.get(r["w_mode"], 99))

                base_r = next((r for r in sub if r["w_mode"] == "boltz1.5"), None)
                base_evals = base_r["mean_evals_succ"] if (base_r and not np.isnan(base_r["mean_evals_succ"])) else None

                for r in sub:
                    h = f"{r['n_hits']}/{r['n_runs']}"
                    s = f"{r['success_rate']*100:.0f}%"
                    mb = f"{r['mean_best']:.2f} $\\pm$ {r['std_best']:.2f}"
                    if not np.isnan(r["mean_evals_succ"]):
                        ev = f"{r['mean_evals_succ']:,.1f} $\\pm$ {r['std_evals_succ']:,.1f}"
                        if base_evals is not None and base_evals > 0:
                            ratio = base_evals / r["mean_evals_succ"]
                            diff_pct = (base_evals - r["mean_evals_succ"]) / base_evals * 100
                            spd = f"${ratio:.2f}\\times$ ({diff_pct:+.1f}%)"
                        else:
                            spd = "—"
                    else:
                        ev = "*(failed to hit opt)*"
                        spd = "—"

                    f.write(f"| **{scale}** | {r['w_label']} | {h} | {s} | {mb} | {ev} | {spd} |\n")
            f.write("\n")

        f.write("---\n\n## Visualizations\n\n")
        f.write("- **[Success Rates Bar Chart](file:///home/roberto/.gemini/antigravity-cli/brain/2e7509cf-352b-45db-a24b-6b3432c81eeb/adaptive_beta_scaffold_success.png)**\n")
        f.write("- **[Search Efficiency Bar Chart](file:///home/roberto/.gemini/antigravity-cli/brain/2e7509cf-352b-45db-a24b-6b3432c81eeb/adaptive_beta_scaffold_evals.png)**\n")
        f.write("- **[Parameter Trajectories Plot](file:///home/roberto/.gemini/antigravity-cli/brain/2e7509cf-352b-45db-a24b-6b3432c81eeb/adaptive_beta_scaffold_trajectories.png)**\n")

    print(f"Saved markdown report: {report_path}")


def main():
    jobs = generate_jobs()
    print(f"Starting JT Scaffold benchmark: {len(jobs)} cells across 14 CPU cores...")
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=14) as executor:
        future_map = {executor.submit(execute_job, job): job for job in jobs}
        for future in as_completed(future_map):
            job, code, elapsed, stderr, stdout = future.result()
            status = "OK" if code == 0 else "FAIL"
            print(f"[{status}] fid={job['fid']} scale={job['scale']} {job['w_label']} in {elapsed:.1f}s")
            if code != 0:
                print(f"Error in {job['w_label']} fid={job['fid']} scale={job['scale']}:\n{stderr[:400]}")

    total_time = time.time() - t0
    print(f"\nAll jobs completed in {total_time:.1f}s.")
    results = parse_results(jobs)
    plot_and_summarize(results)


if __name__ == "__main__":
    main()
