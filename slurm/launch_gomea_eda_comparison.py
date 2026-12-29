"""
Generate sbatch commands to launch the GOMEA vs PATEDA EDAs comparison experiments
on the bender cluster.

Grid:
    Problems & Dimensions:
        Trap5     : [20, 40, 80]
        StepTrap7 : [21, 42, 84]
        HIFF      : [16, 32, 64, 128]
        Ising     : [16, 36, 64, 100]
        MAX3SAT   : [20, 50, 100]

    Algorithms:
        GOMEA : [gom_univ, gom_bmp, gom_lt, gom_flt, gom_slt]
        EDAs  : [umda, tree, mk_eda, mnfda, mnfdag, mnfdag_r, bounded_bn, k2, bic]

    Seeds:
        1..10 (default)

    Evaluation Budget Tiers:
        dim <= 36  : 50,000 evaluations
        dim <= 84  : 200,000 evaluations
        dim >= 100 : 500,000 evaluations

Usage:
    # Print the full grid of sbatch lines
    python3 slurm/launch_gomea_eda_comparison.py

    # Keep <= 400 jobs in flight at a time (cluster convention)
    python3 slurm/launch_gomea_eda_comparison.py | head -400 | bash

    # Filter by problem or algorithm on the fly
    python3 slurm/launch_gomea_eda_comparison.py --problems Trap5,HIFF
    python3 slurm/launch_gomea_eda_comparison.py --algorithms gom_lt,tree,mnfda
"""

import sys
import argparse
from typing import Dict, List

# Problem-to-dimensions mapping matching the benchmark
PROBLEM_DIMS: Dict[str, List[int]] = {
    "Trap5": [20, 40, 80],
    "StepTrap7": [21, 42, 84],
    "HIFF": [16, 32, 64, 128],
    "Ising": [16, 36, 64, 100],
    "MAX3SAT": [20, 50, 100],
}

# GOMEA variants and PATEDA EDAs
GOMEA_ALGORITHMS = [
    "gom_univ",
    "gom_bmp",
    "gom_lt",
    "gom_flt",
    "gom_slt",
]

EDA_ALGORITHMS = [
    "umda",
    "tree",
    "mk_eda",
    "mnfda",
    "mnfdag",
    "mnfdag_r",
    "bounded_bn",
    "k2",
    "bic",
]

ALL_ALGORITHMS = GOMEA_ALGORITHMS + EDA_ALGORITHMS

SBATCH_SCRIPT = "slurm/slurm_gomea_eda_comparison.sh"
DEFAULT_OUT_DIR = "results/gomea_eda_comparison"


def get_budget_for_dim(dim: int) -> int:
    """Return tiered evaluation budget based on dimension."""
    if dim <= 36:
        return 50000
    elif dim <= 84:
        return 200000
    else:
        return 500000


def main():
    parser = argparse.ArgumentParser(description="Generate SLURM sbatch lines for GOMEA vs EDAs benchmark.")
    parser.add_argument("--problems", type=str, default=None,
                        help="Comma-separated list of problems (e.g. 'Trap5,HIFF,Ising')")
    parser.add_argument("--algorithms", type=str, default=None,
                        help="Comma-separated list of algorithms (e.g. 'gom_lt,tree,mnfda')")
    parser.add_argument("--seeds", type=str, default="1-10",
                        help="Seed range (e.g. '1-10' or '1,2,3')")
    parser.add_argument("--pop-size", type=str, default="auto",
                        help="Population size ('auto' for IMS / doubling schedule, or integer)")
    parser.add_argument("--fihc", action="store_true",
                        help="Enable memetic FIHC local search on EDAs")
    parser.add_argument("--weighting", type=str, default="proportional",
                        choices=["proportional", "uniform", "boltzmann"],
                        help="Solution weighting scheme for EDAs (default: proportional)")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR,
                        help="Output directory for results")
    args = parser.parse_args()

    # Parse problems
    if args.problems:
        sel_problems = [p.strip() for p in args.problems.split(",") if p.strip()]
        for p in sel_problems:
            if p not in PROBLEM_DIMS:
                valid = list(PROBLEM_DIMS.keys())
                print(f"Error: Unknown problem '{p}'. Valid: {valid}", file=sys.stderr)
                sys.exit(1)
    else:
        sel_problems = list(PROBLEM_DIMS.keys())

    # Parse algorithms
    if args.algorithms:
        sel_algos = [a.strip().lower() for a in args.algorithms.split(",") if a.strip()]
        for a in sel_algos:
            if a not in ALL_ALGORITHMS:
                print(f"Error: Unknown algorithm '{a}'. Valid: {ALL_ALGORITHMS}", file=sys.stderr)
                sys.exit(1)
    else:
        sel_algos = ALL_ALGORITHMS

    # Parse seeds
    if "-" in args.seeds:
        start_s, end_s = args.seeds.split("-", 1)
        seeds = list(range(int(start_s), int(end_s) + 1))
    else:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    fihc_val = "1" if args.fihc else "0"
    count = 0

    for problem in sel_problems:
        dims = PROBLEM_DIMS[problem]
        for dim in dims:
            budget = get_budget_for_dim(dim)
            for algo in sel_algos:
                for seed in seeds:
                    cmd = (
                        f"sbatch {SBATCH_SCRIPT} {problem} {dim} {algo} {seed} "
                        f"{budget} {args.out_dir} {args.pop_size} {fihc_val} {args.weighting}"
                    )
                    print(cmd)
                    count += 1

    print(f"# Generated {count} job submission commands", file=sys.stderr)


if __name__ == "__main__":
    main()
