"""
Generate sbatch commands to launch the P3 / LTGA / HBOA / FIHC vs PATEDA EDAs
comparison experiments on the bender cluster.

Grid:
    Problems & Dimensions:
        Trap5     : [20, 40, 80]
        StepTrap7 : [21, 42, 84]
        HIFF      : [16, 32, 64, 128]
        Ising     : [16, 36, 64, 100]
        MAX3SAT   : [20, 50, 100]

    Algorithms:
        External : [p3, ltga, phboa, fihc]
        EDAs     : [umda, tree, mk_eda, mnfda, mnfdag, mnfdag_r, bounded_bn, k2, bic]

    Seeds:
        1..10 (default)

    Evaluation Budget Tiers:
        dim <= 36  : 50,000 evaluations
        dim <= 84  : 200,000 evaluations
        dim >= 100 : 500,000 evaluations

Usage:
    # Print the full grid of sbatch lines
    python3 slurm/launch_p3_eda_comparison.py

    # Keep <= 400 jobs in flight at a time (project convention)
    python3 slurm/launch_p3_eda_comparison.py | head -400 | bash

    # Filter by problem or algorithm on the fly
    python3 slurm/launch_p3_eda_comparison.py --problems Trap5,Ising
    python3 slurm/launch_p3_eda_comparison.py --algorithms p3,tree,mnfda,bounded_bn
"""

import sys
import argparse
from typing import Dict, List

# Problem-to-dimensions mapping
PROBLEM_DIMS: Dict[str, List[int]] = {
    "Trap5": [20, 40, 80],
    "StepTrap7": [21, 42, 84],
    "HIFF": [16, 32, 64, 128],
    "Ising": [16, 36, 64, 100],
    "MAX3SAT": [20, 50, 100],
}

# External solvers and PATEDA EDAs
EXTERNAL_ALGORITHMS = ["p3", "ltga", "phboa", "fihc"]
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
ALL_ALGORITHMS = EXTERNAL_ALGORITHMS + EDA_ALGORITHMS

SBATCH_SCRIPT = "slurm/slurm_p3_eda_comparison.sh"
DEFAULT_OUT_DIR = "results/p3_eda_comparison"


def get_budget_for_dim(dim: int) -> int:
    """Return tiered evaluation budget based on dimension."""
    if dim <= 36:
        return 50000
    elif dim <= 84:
        return 200000
    else:
        return 500000


def main():
    parser = argparse.ArgumentParser(description="Generate SLURM sbatch lines for P3 vs EDAs benchmark.")
    parser.add_argument("--problems", type=str, default=None,
                        help="Comma-separated list of problems (e.g. 'Trap5,HIFF,Ising')")
    parser.add_argument("--algorithms", type=str, default=None,
                        help="Comma-separated list of algorithms (e.g. 'p3,tree,mnfda')")
    parser.add_argument("--seeds", type=str, default="1-10",
                        help="Seed range (e.g. '1-10' or '1,2,3')")
    parser.add_argument("--pop-size", type=str, default="auto",
                        help="Population size ('auto' for doubling schedule, or integer)")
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
                raise ValueError(f"Unknown problem: {p}. Available: {list(PROBLEM_DIMS.keys())}")
    else:
        sel_problems = list(PROBLEM_DIMS.keys())

    # Parse algorithms
    if args.algorithms:
        sel_algos = [a.strip().lower() for a in args.algorithms.split(",") if a.strip()]
        for a in sel_algos:
            if a not in ALL_ALGORITHMS:
                raise ValueError(f"Unknown algorithm: {a}. Available: {ALL_ALGORITHMS}")
    else:
        sel_algos = list(ALL_ALGORITHMS)

    # Parse seeds
    if "-" in args.seeds:
        start, end = args.seeds.split("-")
        seeds = list(range(int(start), int(end) + 1))
    else:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    fihc_flag = "1" if args.fihc else "0"

    total_jobs = sum(len(PROBLEM_DIMS[p]) * len(sel_algos) * len(seeds) for p in sel_problems)
    print(f"# {len(sel_problems)} problems x {len(sel_algos)} algorithms x {len(seeds)} seeds x weighting={args.weighting} = {total_jobs} total jobs",
          file=sys.stderr)

    try:
        for prob in sel_problems:
            dims = PROBLEM_DIMS[prob]
            for dim in dims:
                budget = get_budget_for_dim(dim)
                for algo in sel_algos:
                    for seed in seeds:
                        # For Ising, seeds must be in 0..199 (P3 provides 200 precomputed instances 0..199)
                        job_seed = (seed - 1) if prob == "Ising" else seed
                        print(f"sbatch {SBATCH_SCRIPT} "
                              f"{prob} {dim} {algo} {job_seed} {budget} "
                              f"{args.out_dir} {args.pop_size} {fihc_flag} {args.weighting}")
    except BrokenPipeError:
        pass


if __name__ == "__main__":
    main()
