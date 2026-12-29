#!/usr/bin/env python3
"""
Benchmark comparing the two variants of Strategy S4 in the TriScaffold ensemble:
- Variant A (multi_s4_spec): Model-specific partial sampling rates (beta_i, rho_i)
  - Scaffold 1 (FPS): rho_1 = 0.30 (tight local parent-clique exploitation)
  - Scaffold 2 (VFS): rho_2 = 0.50 (balanced baseline)
  - Scaffold 3 (Dual): dynamic rho_3 in [0.35, 0.75] adapted by S4
- Variant B (multi_s4_shared): Shared ensemble-level dynamic rho
  - All three scaffolds (FPS, VFS, Dual) share S4's dynamic rho
- Reference (multi_beta): Base TriScaffold (FPS, VFS, ESS) with fixed rho=0.50

Matrix:
- Functions: f2 (LeadingOnes) and f24 (ConcatenatedTrap)
- Dimension: n=64
- Populations: N=10n (640, cap 64,640) and N=50n (3200, cap 323,200)
- 5 repetitions per cell across 14 CPU cores.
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
OUT_ROOT = os.path.join(_ROOT, "results", "tri_scaffold_s4_comparison")
os.makedirs(OUT_ROOT, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)

CONFIGS = [
    ("multi_s4_spec", "Variant A: Model-Specific rho"),
    ("multi_s4_shared", "Variant B: Shared Dynamic rho"),
    ("multi_beta", "Reference: Base TriScaffold (FPS+VFS+ESS)"),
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
                tag = (f"jts-L.tri_scaffold-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-"
                       f"W.{w_mode}-SEL.1-SPLIT.improvement-TT.mean_best")
                fmt_tag = format_tag(parse_tag(tag))
                jobs.append({
                    "w_mode": w_mode,
                    "w_label": w_label,
                    "tag": tag,
                    "fmt_tag": fmt_tag,
                    "fid": fid,
                    "fname": fname,
                    "true_opt": true_opt,
                    "dim": DIM,
                    "scale": scale_lbl,
                    "factor": factor,
                    "pop": pop_size,
                    "cap": cap_evals,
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

        learn_traces = []
        for r in runs_t.values():
            lt = r.get("learn_trace", [])
            if lt:
                learn_traces.append(lt)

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
            "learn_traces": learn_traces,
        })
    return results


def plot_and_report(results):
    summary_path = os.path.join(OUT_ROOT, "tri_scaffold_s4_summary.json")
    clean_res = [{k: v for k, v in r.items() if not k.endswith("_traces")} for r in results]
    with open(summary_path, "w") as f:
        json.dump(clean_res, f, indent=2)
    print(f"Saved summary JSON: {summary_path}")

    # Plot 1: Success Rate & Evals Comparison
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    scales = ["N=10n", "N=50n"]
    colors = ["#2ca02c", "#1f77b4", "#7f7f7f"]

    for row_idx, fid in enumerate([2, 24]):
        fname = "LeadingOnes (f2)" if fid == 2 else "ConcatenatedTrap (f24)"
        for col_idx, scale in enumerate(scales):
            ax = axes[row_idx, col_idx]
            sub = [r for r in results if r["fid"] == fid and r["scale"] == scale]
            if not sub:
                continue

            cfg_order = {c[0]: i for i, c in enumerate(CONFIGS)}
            sub = sorted(sub, key=lambda r: cfg_order.get(r["w_mode"], 99))

            labels = [r["w_label"].split(":")[0] for r in sub]
            succs = [r["success_rate"] * 100 for r in sub]
            hits = [r["n_hits"] for r in sub]
            mbs = [r["mean_best"] for r in sub]
            evals = [r["mean_evals_succ"] if not np.isnan(r["mean_evals_succ"]) else 0 for r in sub]

            x = np.arange(len(labels))
            bars = ax.bar(x, succs, color=colors[:len(labels)], alpha=0.88, edgecolor="black", width=0.55)
            ax.set_title(f"{fname} ({scale})", fontsize=12, fontweight="bold")
            ax.set_ylabel("Success Rate (%)", fontsize=11)
            ax.set_ylim(0, 120)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.5, axis="y")

            for bar, succ, h, mb, ev in zip(bars, succs, hits, mbs, evals):
                y = bar.get_height()
                ev_str = f"{ev:,.0f} evals" if ev > 0 else "0 hits"
                ax.text(bar.get_x() + bar.get_width() / 2.0, y + 2.0,
                        f"{h}/5 ({succ:.0f}%)\nfit={mb:.2f}\n{ev_str}",
                        ha="center", va="bottom", fontsize=8, fontweight="bold")

    plot1_path = os.path.join(ARTIFACT_DIR, "tri_scaffold_s4_comparison.png")
    plt.savefig(plot1_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {plot1_path}")

    # Generate Markdown Report
    report_path = os.path.join(ARTIFACT_DIR, "tri_scaffold_s4_comparison_report.md")
    with open(report_path, "w") as f:
        f.write("# TriScaffold: Strategy S4 Variants Comparison ($n=64$)\n\n")
        f.write("## Executive Summary\n\n")
        f.write("This benchmark compares the two proposed variants for integrating **Strategy 4 (Dual Co-adaptation $\\beta$-$\\rho$)** into the multi-temperature **TriScaffold ensemble**:\n\n")
        f.write("1. **Variant A: Model-Specific Sampling Rates (`multi_s4_spec`)**:\n")
        f.write("   - **Scaffold 1 (FPS)**: Fixed $\\rho_1 = 0.30$ (tight local parent-clique exploitation).\n")
        f.write("   - **Scaffold 2 (VFS)**: Fixed $\\rho_2 = 0.50$ (balanced baseline exploration).\n")
        f.write("   - **Scaffold 3 (Dual)**: Dynamically adapts $\\beta_3 \\in [1.0, 1.8]$ AND partial sampling rate $\\rho_3 \\in [0.35, 0.75]$. Expands to $\\rho_3 = 0.75$ on stagnation to inject global macro-recombination.\n\n")
        f.write("2. **Variant B: Shared Dynamic Sampling Rate (`multi_s4_shared`)**:\n")
        f.write("   - The three scaffolds are controlled by FPS, VFS, and Dual.\n")
        f.write("   - Strategy 4's dynamic $\\rho(t)$ is applied **uniformly across all three scaffolds**, shifting the entire ensemble toward higher global sampling on stagnation and tightening exploitation during progress.\n\n")
        f.write("3. **Reference: Base TriScaffold (`multi_beta`)**:\n")
        f.write("   - Three scaffolds controlled by FPS, VFS, and ESS with fixed $\\rho = 0.50$.\n\n")

        for fid, fname, opt in FUNCS:
            f.write(f"---\n\n### Table: {fname} (True Optimum: {opt:.2f})\n\n")
            f.write("| Population Scale | Configuration | Hits / 5 | Success % | Mean Best $\\pm$ Std | Evals to Optimum (Mean $\\pm$ Std) |\n")
            f.write("| :--- | :--- | :---: | :---: | :---: | :---: |\n")

            for scale in scales:
                sub = [r for r in results if r["fid"] == fid and r["scale"] == scale]
                cfg_order = {c[0]: i for i, c in enumerate(CONFIGS)}
                sub = sorted(sub, key=lambda r: cfg_order.get(r["w_mode"], 99))

                for r in sub:
                    h = f"{r['n_hits']}/{r['n_runs']}"
                    s = f"{r['success_rate']*100:.0f}%"
                    mb = f"{r['mean_best']:.2f} $\\pm$ {r['std_best']:.2f}"
                    if not np.isnan(r["mean_evals_succ"]):
                        ev = f"{r['mean_evals_succ']:,.1f} $\\pm$ {r['std_evals_succ']:,.1f}"
                    else:
                        ev = "*(failed to hit opt)*"
                    f.write(f"| **{scale}** | {r['w_label']} | {h} | {s} | {mb} | {ev} |\n")
            f.write("\n")

        f.write("---\n\n## Visualizations\n\n")
        f.write("- **[Comparison Bar Chart](file:///home/roberto/.gemini/antigravity-cli/brain/2e7509cf-352b-45db-a24b-6b3432c81eeb/tri_scaffold_s4_comparison.png)**: Shows success rate and evaluation comparisons across problems and scales.\n")

    print(f"Saved markdown report: {report_path}")


def main():
    jobs = generate_jobs()
    print(f"Starting TriScaffold S4 comparison benchmark: {len(jobs)} cells across 14 CPU cores...")
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=14) as executor:
        future_map = {executor.submit(execute_job, job): job for job in jobs}
        for future in as_completed(future_map):
            job, code, elapsed, stderr, stdout = future.result()
            status = "OK" if code == 0 else "FAIL"
            print(f"[{status}] fid={job['fid']} scale={job['scale']} {job['w_mode']} in {elapsed:.1f}s")
            if code != 0:
                print(f"Error in {job['w_mode']} fid={job['fid']} scale={job['scale']}:\n{stderr[:400]}")

    total_time = time.time() - t0
    print(f"\nAll jobs completed in {total_time:.1f}s.")
    results = parse_results(jobs)
    plot_and_report(results)


if __name__ == "__main__":
    main()
