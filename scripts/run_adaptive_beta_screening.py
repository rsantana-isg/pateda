#!/usr/bin/env python3
"""
Run 5-run screening tests on f2 (LeadingOnes) and f24 (ConcatenatedTrap)
for the five adaptive beta strategies and two static baselines (beta=1.5 and beta=2.0)
using 14 parallel CPU workers on THIS COMPUTER.

Tested configurations (W axis):
- boltz1.5: Static beta=1.5 (baseline)
- boltz2.0: Static beta=2.0 (baseline)
- boltz_fps: Strategy 1 (Normalized Fitness Progress Schedule)
- boltz_vfs: Strategy 2 (Variance-Feedback Schedule / Extended SDS)
- boltz_ess: Strategy 3 (Effective Sample Size Targeter)
- boltz_dual: Strategy 4 (Dual Co-Adaptation of beta and rho)
- boltz_rtr: Strategy 5 (Niched RTR Acceptance Feedback)

Pipelines:
TriModel ensemble with hybrid sampling (S.hyb, RHO.0.5), improvement splitting,
mean_best threshold, RTR replacement, truncation selection top 50%.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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

ARTIFACT_DIR = "/home/roberto/.gemini/antigravity-cli/brain/2e7509cf-352b-45db-a24b-6b3432c81eeb"
OUT_ROOT = os.path.join(_ROOT, "results", "adaptive_beta_screening")
os.makedirs(OUT_ROOT, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)

CONFIGS = [
    ("boltz1.5", "Static beta=1.5"),
    ("boltz2.0", "Static beta=2.0"),
    ("boltz_fps", "S1: Progress (FPS)"),
    ("boltz_vfs", "S2: Variance (VFS)"),
    ("boltz_ess", "S3: ESS-Targeter"),
    ("boltz_dual", "S4: Dual (beta-rho)"),
    ("boltz_rtr", "S5: RTR-Feedback"),
]

FUNCS = [
    (2, "LeadingOnes (f2)", 64.0),
    (24, "ConcatenatedTrap (f24)", 8.75),
]

POP_SCALES = [
    (10, 640, 64640),      # N=10n, pop=640, cap=64640 (101*pop)
    (50, 3200, 323200),    # N=50n, pop=3200, cap=323200 (101*pop)
]


def generate_jobs():
    jobs = []
    for scale_mult, pop_size, cap_evals in POP_SCALES:
        for fid, fname, opt in FUNCS:
            for w_mode, w_label in CONFIGS:
                tag = (f"jts-L.tri_model-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-"
                       f"W.{w_mode}-SEL.1-SPLIT.improvement-TT.mean_best-MEM.uts")
                jobs.append({
                    "w_mode": w_mode,
                    "w_label": w_label,
                    "fid": fid,
                    "fname": fname,
                    "opt": opt,
                    "dim": 64,
                    "scale": f"N={scale_mult}n",
                    "pop": pop_size,
                    "cap": cap_evals,
                    "tag": tag,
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
    from pateda.algorithms.jts import parse_tag, format_tag
    for job in jobs:
        fmt_tag = format_tag(parse_tag(job["tag"]))
        folder_name = (f"{fmt_tag}_f{job['fid']}_dim{job['dim']}_p{job['pop']}_"
                       f"c{job['cap']}_i{job['instance']}_s{job['seed']}")
        trace_path = os.path.join(job["out_root"], folder_name, "jts_trace.json")
        if not os.path.isfile(trace_path):
            print(f"[WARN] Missing trace: {trace_path}")
            continue

        with open(trace_path, "r") as f:
            data = json.load(f)

        runs = data.get("runs", {})
        n_runs = len(runs)
        if n_runs == 0:
            continue

        bests = [r["best"] for r in runs.values()]
        evals = [r["evals"] for r in runs.values()]
        gens = [r["generations"] for r in runs.values()]
        opt = job["opt"]

        # Check hits
        hits = [1 if b >= opt - 1e-6 else 0 for b in bests]
        success_rate = float(np.mean(hits))
        succ_evals = [e for e, h in zip(evals, hits) if h == 1]
        mean_evals_succ = float(np.mean(succ_evals)) if succ_evals else float("nan")

        # Beta histories
        beta_trajs = []
        for r in runs.values():
            bh = r.get("beta_history", [])
            if bh:
                beta_trajs.append(bh)

        results.append({
            "w_mode": job["w_mode"],
            "w_label": job["w_label"],
            "fid": job["fid"],
            "fname": job["fname"],
            "scale": job["scale"],
            "pop": job["pop"],
            "cap": job["cap"],
            "opt": opt,
            "n_runs": n_runs,
            "success_rate": success_rate,
            "mean_best": float(np.mean(bests)),
            "std_best": float(np.std(bests)),
            "mean_evals_all": float(np.mean(evals)),
            "mean_evals_succ": mean_evals_succ,
            "mean_gens": float(np.mean(gens)),
            "beta_trajs": beta_trajs,
        })
    return results


def plot_and_summarize(results):
    summary_path = os.path.join(OUT_ROOT, "screening_summary.json")
    with open(summary_path, "w") as f:
        # Exclude large trajectories from summary json
        clean_res = [{k: v for k, v in r.items() if k != "beta_trajs"} for r in results]
        json.dump(clean_res, f, indent=2)
    print(f"Saved screening summary JSON: {summary_path}")

    # Plot 1: Success Rate & Evaluations Comparison (Bar chart)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    scales = ["N=10n", "N=50n"]
    fids = [2, 24]

    colors = ["#7f7f7f", "#333333", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    for row_idx, fid in enumerate(fids):
        fname = "LeadingOnes (f2)" if fid == 2 else "ConcatenatedTrap (f24)"
        for col_idx, scale in enumerate(scales):
            ax = axes[row_idx, col_idx]
            sub = [r for r in results if r["fid"] == fid and r["scale"] == scale]
            if not sub:
                continue

            labels = [r["w_label"] for r in sub]
            succs = [r["success_rate"] * 100 for r in sub]
            mean_bests = [r["mean_best"] for r in sub]

            x = np.arange(len(labels))
            bars = ax.bar(x, succs, color=colors[:len(labels)], alpha=0.85, edgecolor="black", width=0.6)

            ax.set_title(f"{fname} - {scale} (Success Rate)", fontsize=13, fontweight="bold")
            ax.set_ylabel("Success Rate (%)", fontsize=11)
            ax.set_ylim(0, 110)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.5, axis="y")

            # Annotate with mean best / success
            for bar, succ, mb in zip(bars, succs, mean_bests):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2.0, height + 2.0,
                        f"{succ:.0f}%\n(fit={mb:.2f})",
                        ha="center", va="bottom", fontsize=8, fontweight="bold")

    plot1_path = os.path.join(ARTIFACT_DIR, "adaptive_beta_screening_success.png")
    plt.savefig(plot1_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {plot1_path}")

    # Plot 2: Beta Adaptation Trajectories
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    adaptive_configs = [c for c in CONFIGS if c[0].startswith("boltz_")]
    traj_colors = {"boltz_fps": "#1f77b4", "boltz_vfs": "#ff7f0e", "boltz_ess": "#2ca02c",
                   "boltz_dual": "#d62728", "boltz_rtr": "#9467bd"}

    for row_idx, fid in enumerate(fids):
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
                # Truncate/interpolate to common length
                max_len = max(len(t) for t in trajs)
                padded = np.full((len(trajs), max_len), np.nan)
                for i, t in enumerate(trajs):
                    padded[i, :len(t)] = t
                mean_t = np.nanmean(padded, axis=0)
                gens = np.arange(len(mean_t))
                ax.plot(gens, mean_t, label=r["w_label"], color=traj_colors[w_mode], lw=2.2)

            ax.axhline(1.5, ls="--", color="#7f7f7f", alpha=0.6, label="Static b=1.5")
            ax.axhline(2.0, ls="--", color="#333333", alpha=0.6, label="Static b=2.0")
            ax.set_title(f"{fname} - {scale} (Mean Beta Trajectory)", fontsize=13, fontweight="bold")
            ax.set_xlabel("Generation", fontsize=11)
            ax.set_ylabel("Adapted Beta", fontsize=11)
            ax.set_ylim(0.2, 4.0)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(fontsize=8, loc="best")

    plot2_path = os.path.join(ARTIFACT_DIR, "adaptive_beta_screening_trajectories.png")
    plt.savefig(plot2_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {plot2_path}")


def main():
    parser = argparse.ArgumentParser(description="Run adaptive beta screening on f2 and f24")
    parser.add_argument("--workers", "-w", type=int, default=14)
    args = parser.parse_args()

    jobs = generate_jobs()
    n_total = len(jobs)
    print(f"=== Starting Adaptive Beta Screening: {n_total} jobs across {args.workers} CPU workers ===")

    t0 = time.time()
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(execute_job, job): job for job in jobs}
        for fut in as_completed(futures):
            job, code, elapsed, err, out = fut.result()
            completed += 1
            status = "OK" if code == 0 else f"FAIL({code})"
            print(f"[{completed:2d}/{n_total:2d}] {status} in {elapsed:5.1f}s: "
                  f"{job['fname'][:12]} {job['scale']} [{job['w_label']}]", flush=True)
            if code != 0:
                print(f"[ERROR in {job['tag']}]:\n{err}", file=sys.stderr)

    total_time = time.time() - t0
    print(f"\nAll {n_total} jobs completed in {total_time:.1f}s! Parsing results and generating charts...")

    results = parse_results(jobs)
    plot_and_summarize(results)
    print("=== Screening Complete ===")


if __name__ == "__main__":
    main()
