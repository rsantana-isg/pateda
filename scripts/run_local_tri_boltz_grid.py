#!/usr/bin/env python3
"""
Run the Boltzmann TriModel grid (slurm/launch_pbo_tri_model_boltz_experiments.py: whole population, Boltzmann beta=1.5 weights) on THIS COMPUTER with local
parallel processes.  No Slurm, no sbatch.  Variant of scripts/run_local_grid.py (which does the work) with the new launcher as default.  Results go to
results/pbo_jts_tri_model_boltz/; finished jobs are skipped, so the run can be stopped and restarted.

Usage:
    python3 scripts/run_local_tri_boltz_grid.py --dry-run                    # count the pending jobs
    python3 scripts/run_local_tri_boltz_grid.py --workers 14
    nohup python3 scripts/run_local_tri_boltz_grid.py --workers 14 > local_tri_boltz.log 2>&1 &
    TRI_VARIANTS=uniform,tree_scaf python3 scripts/run_local_tri_boltz_grid.py --workers 14     # a subset of the eight configurations
    TRI_BLOCKS=1 (default) = seeds 1-5 per job; one job = one (configuration, function, n, population) cell
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_local_grid as G  # noqa: E402

if __name__ == "__main__":
    if not any(a in ("--script", "-s") for a in sys.argv[1:]):
        sys.argv += ["--script", os.path.join("slurm", "launch_pbo_tri_model_boltz_experiments.py")]
    G.main()
