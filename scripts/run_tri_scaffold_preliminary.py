#!/usr/bin/env python3
"""
Preliminary benchmark for the TriScaffold multi-temperature ensemble:
- Learner: tri_scaffold (3 JT Scaffolds with k=8, each learning its own weighted MI)
  - Scaffold 1: beta_1 from FPS (Fitness Progress Schedule)
  - Scaffold 2: beta_2 from VFS (Variance-Feedback Schedule)
  - Scaffold 3: beta_3 from ESS (Effective Sample Size Targeter)
- Offspring allocation: SPLIT.improvement (mean_best threshold)
- Sampler: hybrid partial sampling (S.hyb, rho=0.5)
- Replacement: RTR (w = max(2, pop // 20))
- Dimension: n=64
- Populations: N=10n (640, cap 64,640) and N=50n (3200, cap 323,200)
- Functions: f2 (LeadingOnes) and f24 (ConcatenatedTrap)
- 5 repetitions per cell across 14 parallel CPU cores.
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
OUT_ROOT = os.path.join(_ROOT, "results", "tri_scaffold_preliminary")
os.makedirs(OUT_ROOT, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)

DIM = 64
FUNCS = [
    (2, "LeadingOnes (f2)", 64.0),
    (24, "ConcatenatedTrap (f24)", 12.60),
]

SCALES = [
    (10, "N=10n", 10 * DIM, 101 * 10 * DIM),
    (50, "N=50n", 50 * DIM, 101 * 50 * DIM),
]

TAG = "jts-L.tri_scaffold-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.multi_beta-SEL.1-SPLIT.improvement-TT.mean_best"


def generate_jobs():
    jobs = []
    fmt_tag = format_tag(parse_tag(TAG))
    for factor, scale_lbl, pop_size, cap_evals in SCALES:
        for fid, fname, true_opt in FUNCS:
            jobs.append({
                "tag": TAG,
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

        # Extract per-scaffold beta trajectories and allocation proportions
        learn_traces = []
        alloc_traces = []
        for r in runs_t.values():
            lt = r.get("learn_trace", [])
            tr = r.get("trace", [])
            if lt:
                learn_traces.append(lt)
            if tr:
                alloc_traces.append(tr)

        results.append({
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
            "alloc_traces": alloc_traces,
        })
    return results


def plot_and_report(results):
    summary_path = os.path.join(OUT_ROOT, "tri_scaffold_summary.json")
    clean_res = [{k: v for k, v in r.items() if not k.endswith("_traces")} for r in results]
    with open(summary_path, "w") as f:
        json.dump(clean_res, f, indent=2)
    print(f"Saved summary JSON: {summary_path}")

    # Plot: Multi-temperature Beta Trajectories & Offspring Proportions
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    scaffold_colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    labels = ["Scaffold 1: FPS", "Scaffold 2: VFS", "Scaffold 3: ESS"]

    for idx, r in enumerate(results):
        row = idx // 2
        col = idx % 2
        ax = axes[row, col]

        lts = r["learn_traces"]
        if lts:
            # Aggregate beta trajectories across runs
            # Each entry in lts is a list of dicts: {"gen": ..., "betas": [b1, b2, b3]}
            max_gens = max(len(lt) for lt in lts)
            b_arrays = [np.full((len(lts), max_gens), np.nan) for _ in range(3)]

            for run_i, lt in enumerate(lts):
                for g_i, entry in enumerate(lt):
                    betas = entry.get("betas", [])
                    for s_i in range(min(3, len(betas))):
                        b_arrays[s_i][run_i, g_i] = betas[s_i]

            gens = np.arange(max_gens)
            for s_i in range(3):
                mean_b = np.nanmean(b_arrays[s_i], axis=0)
                ax.plot(gens, mean_b, label=labels[s_i], color=scaffold_colors[s_i], lw=2.2)

        h = r["n_hits"]
        succ_pct = r["success_rate"] * 100
        mb = r["mean_best"]
        ev = f"{r['mean_evals_succ']:,.0f}" if not np.isnan(r["mean_evals_succ"]) else "N/A"

        ax.set_title(f"{r['fname']} ({r['scale']})\nHits: {h}/5 ({succ_pct:.0f}%), Mean Best: {mb:.2f}, Evals: {ev}",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Generation", fontsize=10)
        ax.set_ylabel("Adapted Beta", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=8, loc="best")

    plot_path = os.path.join(ARTIFACT_DIR, "tri_scaffold_trajectories.png")
    plt.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {plot_path}")

    # Generate Markdown Report
    report_path = os.path.join(ARTIFACT_DIR, "tri_scaffold_preliminary_report.md")
    with open(report_path, "w") as f:
        f.write("# TriScaffold Multi-Temperature Ensemble: Preliminary Study ($n=64$)\n\n")
        f.write("## Executive Summary\n\n")
        f.write("This benchmark evaluates the newly conceived **TriScaffold ensemble** variant:\n")
        f.write("- **Homogeneous Model Class**: Three Junction-Tree (JT) Scaffold models with $k=8$ candidate parents.\n")
        f.write("- **Thermal / Selection Pressure Heterogeneity**:\n")
        f.write("  - **Scaffold 1**: Learns its structure and CPDs under Boltzmann weights from **Strategy 1: FPS (Fitness Progress Schedule)**.\n")
        f.write("  - **Scaffold 2**: Learns its structure and CPDs under Boltzmann weights from **Strategy 2: VFS (Variance-Feedback Schedule)**.\n")
        f.write("  - **Scaffold 3**: Learns its structure and CPDs under Boltzmann weights from **Strategy 3: ESS-Targeter**.\n")
        f.write("- **Independent Mutual Information**: Each scaffold computes its own weighted MI matrix based on its specific weights $w^{(i)}$.\n")
        f.write("- **Dynamic Offspring Allocation**: Uses `SPLIT.improvement` with the mean-of-best-half threshold, acting as an online bandit allocating evaluations to whichever selection pressure regime produces superior improvements.\n")
        f.write("- **Sampling & Replacement**: Hybrid partial sampling ($\\rho=0.5$) and Restricted Tournament Replacement (RTR, $w=\\max(2, \\lfloor N/20 \\rfloor)$).\n\n")

        f.write("### Performance Results ($n=64$)\n\n")
        f.write("| Problem | Scale | Pop ($N$) | Cap Evals | Hits / 5 | Success % | Mean Best $\\pm$ Std | Evals to Optimum (Mean $\\pm$ Std) |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")

        for r in results:
            h = f"{r['n_hits']}/{r['n_runs']}"
            s = f"{r['success_rate']*100:.0f}%"
            mb = f"{r['mean_best']:.2f} $\\pm$ {r['std_best']:.2f}"
            if not np.isnan(r["mean_evals_succ"]):
                ev = f"{r['mean_evals_succ']:,.1f} $\\pm$ {r['std_evals_succ']:,.1f}"
            else:
                ev = "*(failed to hit opt)*"
            f.write(f"| **{r['fname']}** | **{r['scale']}** | {r['pop']} | {r['cap']:,} | {h} | {s} | {mb} | {ev} |\n")

        f.write("\n---\n\n## Visualizations\n\n")
        f.write("- **[Multi-Temperature Trajectories Plot](file:///home/roberto/.gemini/antigravity-cli/brain/2e7509cf-352b-45db-a24b-6b3432c81eeb/tri_scaffold_trajectories.png)**: Shows simultaneous adaptation of $\\beta_1$ (FPS), $\\beta_2$ (VFS), and $\\beta_3$ (ESS) across generations for all 4 scenarios.\n")

    print(f"Saved markdown report: {report_path}")


def main():
    jobs = generate_jobs()
    print(f"Starting TriScaffold preliminary benchmark: {len(jobs)} cells across 14 CPU cores...")
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=14) as executor:
        future_map = {executor.submit(execute_job, job): job for job in jobs}
        for future in as_completed(future_map):
            job, code, elapsed, stderr, stdout = future.result()
            status = "OK" if code == 0 else "FAIL"
            print(f"[{status}] fid={job['fid']} scale={job['scale']} in {elapsed:.1f}s")
            if code != 0:
                print(f"Error in fid={job['fid']} scale={job['scale']}:\n{stderr[:400]}")

    total_time = time.time() - t0
    print(f"\nAll jobs completed in {total_time:.1f}s.")
    results = parse_results(jobs)
    plot_and_report(results)


if __name__ == "__main__":
    main()
