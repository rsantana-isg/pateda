#!/usr/bin/env python3
"""
Screening benchmark testing the refined adaptive beta strategies on:
- Functions: f2 (LeadingOnes) and f24 (ConcatenatedTrap)
- Dimensions: n=64 and n=100
- Population scale: N=10n (pop=640 for n=64, pop=1000 for n=100)
- Evaluation budget: 101 x pop evaluations
- 5 repetitions per cell across 14 local parallel CPU cores.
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
OUT_ROOT = os.path.join(_ROOT, "results", "adaptive_beta_n10n_study")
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

# (fid, fname, {dim: true_opt})
FUNCS = [
    (2, "LeadingOnes (f2)", {64: 64.0, 100: 100.0}),
    (24, "ConcatenatedTrap (f24)", {64: 12.60, 100: 20.0}),
]

DIMS = [64, 100]


def generate_jobs():
    jobs = []
    for dim in DIMS:
        pop_size = 10 * dim
        cap_evals = 101 * pop_size
        for fid, fname, opt_dict in FUNCS:
            true_opt = opt_dict[dim]
            for w_mode, w_label in CONFIGS:
                tag = (f"jts-L.tri_model-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-"
                       f"W.{w_mode}-SEL.1-SPLIT.improvement-TT.mean_best-MEM.uts")
                fmt_tag = format_tag(parse_tag(tag))
                jobs.append({
                    "w_mode": w_mode,
                    "w_label": w_label,
                    "fid": fid,
                    "fname": fname,
                    "true_opt": true_opt,
                    "dim": dim,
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
    summary_path = os.path.join(OUT_ROOT, "summary_n10n.json")
    clean_res = [{k: v for k, v in r.items() if k != "beta_trajs"} for r in results]
    with open(summary_path, "w") as f:
        json.dump(clean_res, f, indent=2)
    print(f"Saved summary JSON: {summary_path}")

    colors = ["#7f7f7f", "#333333", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    # 1. Success Rate Bar Chart
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    for row_idx, fid in enumerate([2, 24]):
        fname = "LeadingOnes (f2)" if fid == 2 else "ConcatenatedTrap (f24)"
        for col_idx, dim in enumerate(DIMS):
            ax = axes[row_idx, col_idx]
            sub = [r for r in results if r["fid"] == fid and r["dim"] == dim]
            if not sub:
                continue

            labels = [r["w_label"] for r in sub]
            succs = [r["success_rate"] * 100 for r in sub]
            hits = [r["n_hits"] for r in sub]
            mbs = [r["mean_best"] for r in sub]
            true_opt = sub[0]["true_opt"]

            x = np.arange(len(labels))
            bars = ax.bar(x, succs, color=colors[:len(labels)], alpha=0.88, edgecolor="black", width=0.6)
            ax.set_title(f"{fname} (n={dim}, N={10*dim}) - True Opt = {true_opt:.2f}", fontsize=12, fontweight="bold")
            ax.set_ylabel("Success Rate (%)", fontsize=11)
            ax.set_ylim(0, 118)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.5, axis="y")

            for bar, succ, hit, mb in zip(bars, succs, hits, mbs):
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2.0, h + 2.0,
                        f"{succ:.0f}% ({hit}/5)\n[fit={mb:.2f}]",
                        ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.suptitle("Refined Adaptive Beta Screening: Success Rates on N=10n", fontsize=15, fontweight="bold", y=0.98)
    fig1_path = os.path.join(ARTIFACT_DIR, "adaptive_beta_n10n_success.png")
    plt.savefig(fig1_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {fig1_path}")

    # 2. Evaluations to Optimum Bar Chart
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    for row_idx, fid in enumerate([2, 24]):
        fname = "LeadingOnes (f2)" if fid == 2 else "ConcatenatedTrap (f24)"
        for col_idx, dim in enumerate(DIMS):
            ax = axes[row_idx, col_idx]
            sub = [r for r in results if r["fid"] == fid and r["dim"] == dim]
            if not sub:
                continue

            labels = [r["w_label"] for r in sub]
            means = [r["mean_evals_succ"] if not np.isnan(r["mean_evals_succ"]) else 0 for r in sub]
            stds = [r["std_evals_succ"] if not np.isnan(r["std_evals_succ"]) else 0 for r in sub]
            hits = [r["n_hits"] for r in sub]

            x = np.arange(len(labels))
            bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors[:len(labels)], alpha=0.88, edgecolor="black", width=0.6)
            ax.set_title(f"{fname} (n={dim}, N={10*dim}) - Evals to Opt", fontsize=12, fontweight="bold")
            ax.set_ylabel("Evaluations to Optimum", fontsize=11)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.5, axis="y")

            base_val = means[0] if means and means[0] > 0 else None
            max_m = max(means) if max(means) > 0 else 1.0
            for bar, m, hit in zip(bars, means, hits):
                h = bar.get_height()
                if m > 0 and base_val is not None:
                    speedup = base_val / m
                    txt = f"{m:,.0f}\n({speedup:4.2f}x)"
                elif hit > 0:
                    txt = f"{m:,.0f}"
                else:
                    txt = "0 hits"
                ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.02 * max_m,
                        txt, ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.suptitle("Refined Adaptive Beta Screening: Search Efficiency on N=10n", fontsize=15, fontweight="bold", y=0.98)
    fig2_path = os.path.join(ARTIFACT_DIR, "adaptive_beta_n10n_evals.png")
    plt.savefig(fig2_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {fig2_path}")

    # 3. Dynamic Beta Trajectories
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    traj_colors = {
        "boltz_fps": ("#1f77b4", "S1: FPS (Progress)"),
        "boltz_vfs": ("#ff7f0e", "S2: VFS (Variance)"),
        "boltz_ess": ("#2ca02c", "S3: ESS-Targeter"),
        "boltz_dual": ("#d62728", "S4: Dual (b-rho)"),
        "boltz_rtr": ("#9467bd", "S5: RTR-Feedback"),
    }

    for row_idx, fid in enumerate([2, 24]):
        fname = "LeadingOnes (f2)" if fid == 2 else "ConcatenatedTrap (f24)"
        for col_idx, dim in enumerate(DIMS):
            ax = axes[row_idx, col_idx]
            sub = [r for r in results if r["fid"] == fid and r["dim"] == dim]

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
                col, label = traj_colors[w_mode]
                ax.plot(np.arange(len(mean_t)), mean_t, label=label, color=col, lw=2.2)

            ax.axhline(1.5, ls="--", color="#7f7f7f", alpha=0.7, label="Static b=1.5")
            ax.axhline(2.0, ls="--", color="#333333", alpha=0.7, label="Static b=2.0")
            ax.set_title(f"{fname} (n={dim}, N={10*dim}) - Beta Dynamics", fontsize=12, fontweight="bold")
            ax.set_xlabel("Generation", fontsize=11)
            ax.set_ylabel("Adapted Beta", fontsize=11)
            ax.set_ylim(0.2, 3.5)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(fontsize=8, loc="best")

    plt.suptitle("Refined Adaptive Beta Screening: Parameter Trajectories on N=10n", fontsize=15, fontweight="bold", y=0.98)
    fig3_path = os.path.join(ARTIFACT_DIR, "adaptive_beta_n10n_trajectories.png")
    plt.savefig(fig3_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {fig3_path}")


def main():
    jobs = generate_jobs()
    n_total = len(jobs)
    print(f"=== Starting Refined Adaptive Beta N=10n Study: {n_total} jobs across 14 CPUs ===")

    t0 = time.time()
    completed = 0
    with ProcessPoolExecutor(max_workers=14) as executor:
        futures = {executor.submit(execute_job, job): job for job in jobs}
        for fut in as_completed(futures):
            job, code, elapsed, err, out = fut.result()
            completed += 1
            status = "OK" if code == 0 else f"FAIL({code})"
            print(f"[{completed:2d}/{n_total:2d}] {status} in {elapsed:5.1f}s: "
                  f"{job['fname'][:12]} n={job['dim']} [{job['w_label']}]", flush=True)
            if code != 0:
                print(f"[ERROR in {job['tag']}]:\n{err}", file=sys.stderr)

    total_time = time.time() - t0
    print(f"\nAll {n_total} jobs completed in {total_time:.1f}s! Parsing results and generating charts...")

    results = parse_results(jobs)
    plot_and_summarize(results)
    print("=== Study Complete ===")


if __name__ == "__main__":
    main()
