#!/usr/bin/env python3
"""
Run any PATEDA experiment grid on THIS COMPUTER using local parallel CPU processes.
Requires NO Slurm, NO sbatch, and NO cluster queues.

Usage:
    # Run all jobs locally using 14 CPUs:
    python3 scripts/run_local_grid.py --workers 14

    # Run in background with logging:
    nohup python3 scripts/run_local_grid.py --workers 14 > local_tri_grid.log 2>&1 &
    tail -f local_tri_grid.log

    # Run only specific variants (e.g. uniform, improvement, correlation):
    TRI_VARIANTS=uniform,improvement,correlation python3 scripts/run_local_grid.py --workers 14

    # Dry-run / status check:
    python3 scripts/run_local_grid.py --dry-run
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_pending_jobs(generator_script: str) -> list[dict]:
    """Parse jobs directly from the grid generator without needing sbatch or slurm."""
    res = subprocess.run([sys.executable, generator_script],
                         cwd=_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        print(f"Error executing {generator_script}:\n{res.stderr}", file=sys.stderr)
        sys.exit(res.returncode)

    jobs = []
    for line in res.stdout.splitlines():
        line = line.strip()
        if not line.startswith("sbatch"):
            continue
        parts = line.split()
        try:
            s_idx = next(i for i, p in enumerate(parts) if p.endswith("slurm_pbo_jts.sh"))
            args = parts[s_idx + 1:]
            seed, n_runs, tag, fid, dim, pop, cap = args[:7]
            inst = args[7] if len(args) > 7 else "1"
            out_root = args[8] if len(args) > 8 else "results/pbo_jts_cluster"
            jobs.append({
                "seed": seed, "n_runs": n_runs, "tag": tag, "fid": fid,
                "dim": dim, "pop": pop, "cap": cap, "instance": inst,
                "out_root": out_root
            })
        except (StopIteration, ValueError, IndexError):
            continue
    return jobs


def execute_job(job: dict) -> tuple[dict, int, float, str]:
    """Execute a single job directly via python on this computer."""
    t0 = time.time()
    dat_dir = os.path.join(_ROOT, job["out_root"], "dat")
    os.makedirs(dat_dir, exist_ok=True)
    out_file = os.path.join(
        dat_dir,
        f"results_{job['tag']}_f{job['fid']}_dim{job['dim']}_p{job['pop']}_c{job['cap']}_i{job['instance']}_s{job['seed']}.dat"
    )

    # Check if already completed
    if os.path.isfile(out_file) and os.path.getsize(out_file) > 0:
        try:
            with open(out_file, "r") as fh:
                if "Done." in fh.read():
                    return job, 0, 0.0, "SKIPPED"
        except OSError:
            pass

    cmd = [
        sys.executable,
        os.path.join(_ROOT, "scripts", "run_pbo_jts.py"),
        job["seed"], job["n_runs"], job["tag"], job["fid"],
        job["dim"], job["pop"], job["cap"], job["instance"],
        job["out_root"]
    ]

    with open(out_file, "w") as out_fh:
        res = subprocess.run(cmd, cwd=_ROOT, stdout=out_fh, stderr=subprocess.PIPE, text=True)

    elapsed = time.time() - t0
    return job, res.returncode, elapsed, res.stderr


def format_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


def main():
    parser = argparse.ArgumentParser(
        description="Run any PATEDA experiment grid on THIS COMPUTER using local parallel CPU cores."
    )
    parser.add_argument("--workers", "-w", type=int, default=14,
                        help="Number of local parallel CPU cores to use (default: 14)")
    parser.add_argument("--script", "-s", type=str,
                        default=os.path.join("slurm", "launch_pbo_tri_model_experiments.py"),
                        help="Experiment grid specification script")
    parser.add_argument("--dry-run", action="store_true",
                        help="Only report how many jobs are pending without executing them")
    args = parser.parse_args()

    script_path = os.path.join(_ROOT, args.script) if not os.path.isabs(args.script) else args.script
    if not os.path.isfile(script_path):
        print(f"Error: Generator script not found: {script_path}", file=sys.stderr)
        sys.exit(1)

    print(f"=== Discovering jobs for THIS COMPUTER from {os.path.basename(script_path)} ===")
    jobs = get_pending_jobs(script_path)
    n_total = len(jobs)

    if n_total == 0:
        print("No pending jobs to run! (All jobs are already complete)")
        return

    print(f"Found {n_total} jobs to run.")
    if args.dry_run:
        print(f"Dry-run mode: would run {n_total} jobs locally using {args.workers} CPUs.")
        return

    print(f"Starting execution on THIS COMPUTER across {args.workers} parallel CPU workers...\n")
    t_start = time.time()
    completed = 0
    failed = 0
    skipped = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(execute_job, job): job for job in jobs}

        for fut in as_completed(futures):
            job, code, elapsed, err = fut.result()
            completed += 1
            if code == 0:
                if err == "SKIPPED":
                    skipped += 1
                    continue
                elapsed_total = time.time() - t_start
                avg_time = elapsed_total / max(1, completed - skipped)
                remaining_sec = avg_time * (n_total - completed) / min(args.workers, n_total)
                pct = (completed / n_total) * 100.0
                tag_abbr = job["tag"].split("-")[-1]

                print(f"[{completed:4d}/{n_total:4d} | {pct:5.1f}%] Done in {elapsed:5.1f}s: "
                      f"f{job['fid']:<2} dim={job['dim']:<3} pop={job['pop']:<4} [{tag_abbr}] "
                      f"(ETA: ~{format_duration(remaining_sec)})", flush=True)
            else:
                failed += 1
                print(f"[FAIL {failed}] Job failed ({code}) for f{job['fid']} dim={job['dim']}:\n{err}",
                      file=sys.stderr, flush=True)

    t_total = time.time() - t_start
    print(f"\n=== Finished on THIS COMPUTER in {format_duration(t_total)}! "
          f"Completed: {completed - failed}/{n_total} (Skipped already done: {skipped}), Failed: {failed} ===")


if __name__ == "__main__":
    main()
