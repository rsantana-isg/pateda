#!/usr/bin/env python3
"""
Compare the legacy scaffold grid (19 algs x 25 fids x 3 dims x 2 pops = 2850 jobs) with the
folders in results/pbo_scaffold_partial_cluster (or another strategy folder) and print the
`sbatch` lines of the incomplete cells. A cell is complete iff its folder holds an
IOHprofiler_f*.json with >= n_runs runs.

Usage (positional): python3 scripts/list_missing_scaffold_jobs.py [results_dir] [slurm_script] [n_gen] [n_runs]
Example:            python3 scripts/list_missing_scaffold_jobs.py results/pbo_scaffold_partial_cluster slurm/slurm_pbo_scaffold_partial.sh 100 5
"""
import json
import os
import sys

ALGS = ["direct", "sparse_gtest", "accumbp", "accumbp_gtest", "nmi", "nmi_gtest", "lt", "flt",
        "active_probe", "active_probe_dyn", "accumbp_probe", "diag_clean", "epoch",
        "mpc_feedback", "mpc_probe", "accumnmi_gtest", "mpc_clique_gom",
        "mpc_diagnosed_accumbp", "omnibus"]
DIMS = [16, 64, 100]
POP_MULTS = [10, 50]
FIDS = range(1, 26)


def complete(folder, n_runs):
    if not os.path.isdir(folder):
        return False
    for f in os.listdir(folder):
        if f.startswith("IOHprofiler_f") and f.endswith(".json"):
            try:
                with open(os.path.join(folder, f)) as fh:
                    d = json.load(fh)
                return sum(len(s.get("runs", [])) for s in d.get("scenarios", [])) >= n_runs
            except (OSError, ValueError):
                return False
    return False


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else "results/pbo_scaffold_partial_cluster"
    script = sys.argv[2] if len(sys.argv) > 2 else "slurm/slurm_pbo_scaffold_partial.sh"
    n_gen = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    n_runs = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    missing, total = [], 0
    for dim in DIMS:
        for m in POP_MULTS:
            pop = m * dim
            for fid in FIDS:
                for a in ALGS:
                    total += 1
                    name = f"jt_scaffold_{a}_f{fid}_dim{dim}_p{pop}_s1"
                    if not complete(os.path.join(res, name), n_runs):
                        missing.append(f"sbatch {script} 1 {n_runs} jt_scaffold_{a} {fid} {dim} {pop} {n_gen} 0.5")
    print(f"# grid {total}, missing/incomplete {len(missing)} in {res}", file=sys.stderr)
    print("\n".join(missing))


if __name__ == "__main__":
    main()
