#!/usr/bin/env python3
"""Exhaustive Benchmark Runner: Adaptive Boltzmann Selection Pressure on PBO.

Orchestrates execution of the adaptive Boltzmann selection pressure variants
across the 25 PBO benchmark functions under N=10n and N=50n scales:
1. TriModel Ensembles (S1, S2, S3, S4, S5)
2. Single JT Scaffold Models (S1, S2, S3, S4, S5)
3. TriScaffold Multi-Temperature Ensembles (Base, S4-spec, S4-shared, S5-local, S5-window)

Supports:
- Local parallel execution across 14 CPU cores
- Resume capability: skips jobs whose IOHprofiler output is already complete
- Trajectory tracking and statistical metric extraction
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from pateda.algorithms.jts import format_tag, parse_tag

OUT_ROOT = os.path.join(_ROOT, "results", "pbo_adaptive_beta_exhaustive")
os.makedirs(OUT_ROOT, exist_ok=True)

# 25 Functions of the PBO Benchmark
ALL_FIDS = list(range(1, 26))

# Core 14/15 Variants Dictionary
CORE_VARIANTS = {
    # Group 1: TriModel Ensembles
    "tri_model_fps": {
        "label": "TriModel (FPS)",
        "tag": "jts-L.tri_model-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.boltz_fps-SEL.1-SPLIT.improvement-TT.mean_best",
        "family": "TriModel",
    },
    "tri_model_vfs": {
        "label": "TriModel (VFS)",
        "tag": "jts-L.tri_model-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.boltz_vfs-SEL.1-SPLIT.improvement-TT.mean_best",
        "family": "TriModel",
    },
    "tri_model_ess": {
        "label": "TriModel (ESS)",
        "tag": "jts-L.tri_model-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.boltz_ess-SEL.1-SPLIT.improvement-TT.mean_best",
        "family": "TriModel",
    },
    "tri_model_dual": {
        "label": "TriModel (Dual S4)",
        "tag": "jts-L.tri_model-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.boltz_dual-SEL.1-SPLIT.improvement-TT.mean_best",
        "family": "TriModel",
    },
    "tri_model_rtr": {
        "label": "TriModel (RTR S5)",
        "tag": "jts-L.tri_model-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.boltz_rtr-SEL.1-SPLIT.improvement-TT.mean_best",
        "family": "TriModel",
    },
    # Group 2: Single JT Scaffold Models (k=8, MEM.s)
    "scaffold_fps": {
        "label": "Single Scaffold (FPS)",
        "tag": "jts-L.tri_model-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.boltz_fps-SEL.1-SPLIT.uniform-TT.mean_best-MEM.s",
        "family": "SingleScaffold",
    },
    "scaffold_vfs": {
        "label": "Single Scaffold (VFS)",
        "tag": "jts-L.tri_model-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.boltz_vfs-SEL.1-SPLIT.uniform-TT.mean_best-MEM.s",
        "family": "SingleScaffold",
    },
    "scaffold_ess": {
        "label": "Single Scaffold (ESS)",
        "tag": "jts-L.tri_model-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.boltz_ess-SEL.1-SPLIT.uniform-TT.mean_best-MEM.s",
        "family": "SingleScaffold",
    },
    "scaffold_dual": {
        "label": "Single Scaffold (Dual S4)",
        "tag": "jts-L.tri_model-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.boltz_dual-SEL.1-SPLIT.uniform-TT.mean_best-MEM.s",
        "family": "SingleScaffold",
    },
    "scaffold_rtr": {
        "label": "Single Scaffold (RTR S5)",
        "tag": "jts-L.tri_model-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.boltz_rtr-SEL.1-SPLIT.uniform-TT.mean_best-MEM.s",
        "family": "SingleScaffold",
    },
    # Group 3: TriScaffold Multi-Temperature Ensembles (The 10 Combinatorial Triples + Global Variants)
    "tri_scaf_base": {
        "label": "TriScaffold T1: Base (FPS+VFS+ESS)",
        "tag": "jts-L.tri_scaffold-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.multi_beta-SEL.1-SPLIT.improvement-TT.mean_best",
        "family": "TriScaffold",
    },
    "tri_scaf_s4_spec": {
        "label": "TriScaffold T2: S4 (Model-Specific rho)",
        "tag": "jts-L.tri_scaffold-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.multi_s4_spec-SEL.1-SPLIT.improvement-TT.mean_best",
        "family": "TriScaffold",
    },
    "tri_scaf_s4_shared": {
        "label": "TriScaffold T2: S4 (Shared Dynamic rho)",
        "tag": "jts-L.tri_scaffold-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.multi_s4_shared-SEL.1-SPLIT.improvement-TT.mean_best",
        "family": "TriScaffold",
    },
    "tri_scaf_s5_local": {
        "label": "TriScaffold T3: S5 (Local Feedback A_3)",
        "tag": "jts-L.tri_scaffold-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.multi_s5_local-SEL.1-SPLIT.improvement-TT.mean_best",
        "family": "TriScaffold",
    },
    "tri_scaf_s5_window": {
        "label": "TriScaffold T3: S5 (Window Scaled RTR)",
        "tag": "jts-L.tri_scaffold-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.multi_s5_window-SEL.1-SPLIT.improvement-TT.mean_best",
        "family": "TriScaffold",
    },
    "tri_scaf_t4": {
        "label": "TriScaffold T4: (FPS+ESS+Dual)",
        "tag": "jts-L.tri_scaffold-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.multi_t4-SEL.1-SPLIT.improvement-TT.mean_best",
        "family": "TriScaffold",
    },
    "tri_scaf_t5": {
        "label": "TriScaffold T5: (FPS+ESS+RTR)",
        "tag": "jts-L.tri_scaffold-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.multi_t5-SEL.1-SPLIT.improvement-TT.mean_best",
        "family": "TriScaffold",
    },
    "tri_scaf_t6": {
        "label": "TriScaffold T6: (FPS+Dual+RTR)",
        "tag": "jts-L.tri_scaffold-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.multi_t6-SEL.1-SPLIT.improvement-TT.mean_best",
        "family": "TriScaffold",
    },
    "tri_scaf_t7": {
        "label": "TriScaffold T7: (VFS+ESS+Dual)",
        "tag": "jts-L.tri_scaffold-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.multi_t7-SEL.1-SPLIT.improvement-TT.mean_best",
        "family": "TriScaffold",
    },
    "tri_scaf_t8": {
        "label": "TriScaffold T8: (VFS+ESS+RTR)",
        "tag": "jts-L.tri_scaffold-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.multi_t8-SEL.1-SPLIT.improvement-TT.mean_best",
        "family": "TriScaffold",
    },
    "tri_scaf_t9": {
        "label": "TriScaffold T9: (VFS+Dual+RTR)",
        "tag": "jts-L.tri_scaffold-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.multi_t9-SEL.1-SPLIT.improvement-TT.mean_best",
        "family": "TriScaffold",
    },
    "tri_scaf_t10": {
        "label": "TriScaffold T10: (ESS+Dual+RTR)",
        "tag": "jts-L.tri_scaffold-A.0.01-S.hyb-RHO.0.5-M.none-R.rts-W.multi_t10-SEL.1-SPLIT.improvement-TT.mean_best",
        "family": "TriScaffold",
    },
}

# The 17-Variant Suite (Excluding the 5 TriModels: 5 Single Scaffolds + 10 TriScaffold Triples + 2 Global Variants)
SUITE_17 = [
    "scaffold_fps", "scaffold_vfs", "scaffold_ess", "scaffold_dual", "scaffold_rtr",
    "tri_scaf_base", "tri_scaf_s4_spec", "tri_scaf_s4_shared", "tri_scaf_s5_local", "tri_scaf_s5_window",
    "tri_scaf_t4", "tri_scaf_t5", "tri_scaf_t6", "tri_scaf_t7", "tri_scaf_t8", "tri_scaf_t9", "tri_scaf_t10",
]


def generate_job_list(fids=ALL_FIDS, dims=(64,), scales=(10, 50), variants=None):
    if variants is None:
        variants = list(SUITE_17)

    jobs = []
    for v_key in variants:
        v_info = CORE_VARIANTS[v_key]
        raw_tag = v_info["tag"]
        fmt_tag = format_tag(parse_tag(raw_tag))

        for dim in dims:
            for s_mult in scales:
                pop_size = s_mult * dim
                cap_evals = 101 * pop_size
                for fid in fids:
                    folder_name = f"{fmt_tag}_f{fid}_dim{dim}_p{pop_size}_c{cap_evals}_i1_s1"
                    folder_path = os.path.join(OUT_ROOT, folder_name)

                    # Check if already completed (5 runs in IOH file)
                    completed = False
                    ioh_matches = glob.glob(os.path.join(folder_path, "IOHprofiler_*.json"))
                    if ioh_matches:
                        try:
                            with open(ioh_matches[0], "r") as f:
                                d = json.load(f)
                            if len(d.get("scenarios", [{}])[0].get("runs", [])) >= 5:
                                completed = True
                        except Exception:
                            completed = False

                    jobs.append({
                        "variant": v_key,
                        "label": v_info["label"],
                        "family": v_info["family"],
                        "tag": raw_tag,
                        "fmt_tag": fmt_tag,
                        "fid": fid,
                        "dim": dim,
                        "scale": f"N={s_mult}n",
                        "pop": pop_size,
                        "cap": cap_evals,
                        "seed": 1,
                        "n_runs": 5,
                        "instance": 1,
                        "out_root": OUT_ROOT,
                        "folder_path": folder_path,
                        "completed": completed,
                    })
    return jobs


def execute_single_job(job):
    if job.get("completed", False):
        return job, 0, 0.0, "", "ALREADY_COMPLETED"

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


def main():
    parser = argparse.ArgumentParser(description="PBO Adaptive Boltzmann Exhaustive Benchmark")
    parser.add_argument("--workers", type=int, default=14, help="Parallel worker processes (default: 14)")
    parser.add_argument("--dims", type=int, nargs="+", default=[64], help="Dimensions to evaluate (default: 64)")
    parser.add_argument("--fids", type=int, nargs="+", default=ALL_FIDS, help="Function IDs to evaluate (default: 1..25)")
    parser.add_argument("--variants", type=str, nargs="+", default=None, help="Subset of variants to run")
    parser.add_argument("--dry-run", action="store_true", help="Print summary of jobs without executing")
    args = parser.parse_args()

    jobs = generate_job_list(fids=args.fids, dims=args.dims, variants=args.variants)
    total_jobs = len(jobs)
    done_jobs = sum(1 for j in jobs if j["completed"])
    pending_jobs = [j for j in jobs if not j["completed"]]

    print(f"============================================================")
    print(f"PBO Adaptive Boltzmann Exhaustive Benchmark Runner")
    print(f"Total planned jobs: {total_jobs} ({total_jobs * 5:,} runs)")
    print(f"Already completed:  {done_jobs} jobs")
    print(f"Pending to execute: {len(pending_jobs)} jobs across {args.workers} workers")
    print(f"Output directory:   {OUT_ROOT}")
    print(f"============================================================")

    if args.dry_run or not pending_jobs:
        print("Dry run or all jobs complete. Exiting.")
        return

    t_start = time.time()
    completed_count = done_jobs

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(execute_single_job, job): job for job in pending_jobs}
        for fut in as_completed(futures):
            job, code, elapsed, err, out = fut.result()
            completed_count += 1
            status = "OK" if code == 0 else f"ERR({code})"
            print(f"[{completed_count:04d}/{total_jobs:04d}] {status} in {elapsed:.1f}s: "
                  f"{job['variant']} on f{job['fid']} ({job['scale']}, dim={job['dim']})")
            if code != 0:
                print(f"  STDERR: {err[:200]}")

    total_time = time.time() - t_start
    print(f"============================================================")
    print(f"All jobs finished in {total_time/60:.2f} minutes.")
    print(f"============================================================")


if __name__ == "__main__":
    main()
