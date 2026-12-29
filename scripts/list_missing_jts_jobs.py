#!/usr/bin/env python3
"""
Gate-G3 completeness check for a JTS experiment: rebuild the experiment grid from
slurm/launch_pbo_jts_experiments.py and report/print the `sbatch` lines of every job whose IOH
folder lacks a complete JSON (>= 5 runs).

Usage (positional): python3 scripts/list_missing_jts_jobs.py EXP [extra launcher options...]
Example:            python3 scripts/list_missing_jts_jobs.py E1a
                    python3 scripts/list_missing_jts_jobs.py E2 --learner nmi --dims 64
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "slurm"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
import launch_pbo_jts_experiments as L  # noqa: E402
from list_missing_scaffold_jobs import complete  # noqa: E402


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    sys.argv = [sys.argv[0], "--exp", sys.argv[1]] + sys.argv[2:]
    a = L.parse_args()
    jobs, out_root = L.build_jobs(a)
    missing = []
    for j in jobs:
        folder = os.path.join(out_root, f"{j['tag']}_f{j['fid']}_dim{j['dim']}_p{j['pop']}_c{j['cap']}"
                                        f"_i{j['instance']}_s{j['seed']}")
        if not complete(folder, L.N_RUNS):
            missing.append(j)
    print(f"# {a.exp}: {len(jobs)} jobs, {len(missing)} missing/incomplete "
          f"({100.0 * (len(jobs) - len(missing)) / max(1, len(jobs)):.1f}% complete)", file=sys.stderr)
    for j in missing:
        print(f"sbatch slurm/slurm_pbo_jts.sh {j['seed']} {L.N_RUNS} {j['tag']} {j['fid']} {j['dim']} "
              f"{j['pop']} {j['cap']} {j['instance']} {j['out_root']}")


if __name__ == "__main__":
    main()
