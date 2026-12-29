#!/usr/bin/env python3
"""
Master launcher of the second round of the PBO JTS studies (current code; all results in *_v2 folders, the first-round results are never touched).

    python3 slurm/launch_pbo_v2.py baseline  [launcher flags]   # PROBE R- = rtr+hyb50w under the current code: 150 jobs (do this first)
    python3 slurm/launch_pbo_v2.py e15       [launcher flags]   # E15 learners + the S1 anchor cells: 9 000 jobs   -> results/pbo_jts_s2_screening_v2
    python3 slurm/launch_pbo_v2.py e16       [launcher flags]   # BHC (A/B x 8 rules x TIE 0/1) + baseline: 4 950 jobs -> results/pbo_jts_bhc_v2
    python3 slurm/launch_pbo_v2.py e17       [launcher flags]   # MN-EDA (Kikuchi): 4 200 jobs                      -> results/pbo_jts_kikuchi_v2
    python3 slurm/launch_pbo_v2.py all --summary                 # e15, e16 and e17 one after the other (e15 already contains the baseline cells)

Examples:  python3 slurm/launch_pbo_v2.py e16 --summary  |  python3 slurm/launch_pbo_v2.py baseline > experiments.txt
Launcher flags (--summary, --dims, --fids, --part i/N, --no-skip-existing, ...) are those of slurm/launch_pbo_jts_experiments.py; the options of each
study are environment variables (S2_*, BHC_*, KIK_*), see the docstring of the individual launcher.
Note: the baseline cell (PROBE R-) is also part of e15 (anchor learner) and goes to the same root as 'baseline', so running 'baseline' first and e15
later does not repeat it (finished or queued jobs are skipped).  e16 carries its own baseline cell in results/pbo_jts_bhc_v2 (150 more jobs, same tag).
"""
import os
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = {
    "baseline": ("launch_pbo_s2_screening_v2_experiments.py", {"S2_LEARNERS": "anchor", "S2_INIT": "rand", "S2_ACC": "none"}),
    "e15": ("launch_pbo_s2_screening_v2_experiments.py", {}),
    "e16": ("launch_pbo_bhc_v2_experiments.py", {}),
    "e17": ("launch_pbo_kikuchi_experiments.py", {}),
    "tri": ("launch_pbo_tri_model_experiments.py", {}),
    "ensemble": ("launch_pbo_tri_model_experiments.py", {}),
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in list(PLAN) + ["all"]:
        print(__doc__)
        sys.exit(1)
    names = ["baseline", "e15", "e16", "e17"] if sys.argv[1] == "all" else [sys.argv[1]]
    if sys.argv[1] == "all":
        names = ["e15", "e16", "e17"]          # e15 already contains the baseline cells
    for name in names:
        script, env = PLAN[name]
        e = dict(os.environ)
        for k, v in env.items():
            e.setdefault(k, v)
        print(f"# ---- {name}: {script}", file=sys.stderr)
        r = subprocess.run([sys.executable, os.path.join(_HERE, script), *sys.argv[2:]], env=e)
        if r.returncode:
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
