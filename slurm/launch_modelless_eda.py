"""
SLURM launcher grid script for Model-Less EDA experiments.

Grid parameters:
- Seeds: 111..130 (20 seeds)
- Problems: onemax, deceptive3, trap5, nk (n_vars=20)
- Optimizers:
  1. hill_climbing
  2. discrete_greedy_search
  3. discrete_simulated_annealing
  4. variable_neighborhood_search
  5. random_restart_hc
  6. substructural_search
  7. contiguous_block_opt
  8. simulated_annealing

Usage:
    python3 slurm/launch_modelless_eda.py             # Print sbatch commands
    python3 slurm/launch_modelless_eda.py | bash      # Submit all jobs
"""

import os
import sys
import argparse

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SBATCH_SCRIPT = "slurm/slurm_modelless_eda.sh"
OUT_DIR = os.path.join(_ROOT, "results", "modelless_eda")

SEEDS = list(range(111, 131))  # Seeds 111..130
PROBLEMS = [
    ("onemax", 20),
    ("deceptive3", 21),
    ("trap5", 20),
    ("nk", 20),
]

OPTIMIZERS = [
    "hill_climbing",
    "discrete_greedy_search",
    "discrete_simulated_annealing",
    "variable_neighborhood_search",
    "random_restart_hc",
    "substructural_search",
    "contiguous_block_opt",
    "simulated_annealing",
]

POP_SIZE = 100
MAX_GEN = 50
MAX_EVALS = 10000


def main():
    parser = argparse.ArgumentParser(description="Launch Model-Less EDA SLURM jobs.")
    parser.add_argument("--max_jobs", type=int, default=100, help="Cap simultaneous jobs output")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    job_count = 0
    skipped_count = 0

    for seed in SEEDS:
        for obj_name, n_vars in PROBLEMS:
            for opt_name in OPTIMIZERS:
                out_filename = os.path.join(
                    OUT_DIR, f"modelless_{obj_name}_n{n_vars}_{opt_name}_s{seed}.json"
                )

                if os.path.exists(out_filename):
                    skipped_count += 1
                    continue

                cmd = f"sbatch {SBATCH_SCRIPT} {seed} {obj_name} {n_vars} {POP_SIZE} {MAX_GEN} {opt_name} {MAX_EVALS}"
                print(cmd)
                job_count += 1

                if job_count >= args.max_jobs:
                    break
            if job_count >= args.max_jobs:
                break
        if job_count >= args.max_jobs:
            break

    sys.stderr.write(f"Grid launcher: Generated {job_count} sbatch commands ({skipped_count} skipped/exists).\n")


if __name__ == "__main__":
    main()
