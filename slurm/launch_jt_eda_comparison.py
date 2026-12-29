"""
Generate sbatch commands to launch the JT-family EDA comparison experiments.

Grid:
    Problems & Dimensions:
        Trap5     : [20, 40, 80]
        StepTrap7 : [21, 42, 84]
        HIFF      : [16, 32, 64, 128]
        Ising     : [16, 36, 64, 100]
        MAX3SAT   : [20, 50, 100]

    Algorithms (10 JT variants):
        Tabular : [jt_ebna_k2, jt_ebna_bic, jt_boa, jt_lfda, jt_sartre]
        Dec.Gr. : [jt_a1_dt, jt_a2_dg, jt_a3_fast, jt_a4_mdl, jt_a5_ndg]

    MPC : [0, 1]
    k   : [4, 8]

    Seeds:
        1..10 (default)

    Evaluation Budget Tiers:
        dim <= 36  : 50,000
        dim <= 84  : 200,000
        dim >= 100 : 500,000

    Weighting: proportional (default; parameter kept for future extension)

Usage:
    python3 slurm/launch_jt_eda_comparison.py
    python3 slurm/launch_jt_eda_comparison.py | head -400 | bash
    python3 slurm/launch_jt_eda_comparison.py --problems Trap5,HIFF
    python3 slurm/launch_jt_eda_comparison.py --algorithms jt_ebna_k2,jt_a2_dg
    python3 slurm/launch_jt_eda_comparison.py --mpc 0 --k 4
"""

import sys
import argparse
from typing import Dict, List

PROBLEM_DIMS: Dict[str, List[int]] = {
    "Trap5": [20, 40, 80],
    "StepTrap7": [21, 42, 84],
    "HIFF": [16, 32, 64, 128],
    "Ising": [16, 36, 64, 100],
    "MAX3SAT": [20, 50, 100],
}

JT_ALGORITHMS = [
    "jt_ebna_k2",
    "jt_ebna_bic",
    "jt_boa",
    "jt_lfda",
    "jt_sartre",
    "jt_a1_dt",
    "jt_a2_dg",
    "jt_a3_fast",
    "jt_a4_mdl",
    "jt_a5_ndg",
]

SBATCH_SCRIPT = "slurm/slurm_jt_eda_comparison.sh"
DEFAULT_OUT_DIR = "results/jt_eda_comparison"


def get_budget_for_dim(dim: int) -> int:
    if dim <= 36:
        return 50000
    elif dim <= 84:
        return 200000
    else:
        return 500000


def main():
    parser = argparse.ArgumentParser(
        description="Generate SLURM sbatch lines for JT-family EDA comparison.")
    parser.add_argument("--problems", type=str, default=None,
                        help="Comma-separated list of problems (e.g. 'Trap5,HIFF')")
    parser.add_argument("--algorithms", type=str, default=None,
                        help="Comma-separated list of JT algorithms")
    parser.add_argument("--seeds", type=str, default="1-10",
                        help="Seed range (e.g. '1-10' or '1,2,3')")
    parser.add_argument("--pop-size", type=str, default="auto",
                        help="Population size ('auto' for doubling, or integer)")
    parser.add_argument("--mpc", type=str, default=None,
                        help="MPC values to sweep: '0,1' (default) or '0' or '1'")
    parser.add_argument("--k", type=str, default=None,
                        help="Treewidth bounds to sweep: '4,8' (default) or single value")
    parser.add_argument("--weighting", type=str, default="proportional",
                        choices=["proportional", "uniform", "boltzmann"],
                        help="Selection weighting scheme (default: proportional)")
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
            if a not in JT_ALGORITHMS:
                raise ValueError(f"Unknown JT algorithm: {a}. Available: {JT_ALGORITHMS}")
    else:
        sel_algos = list(JT_ALGORITHMS)

    # Parse seeds
    if "-" in args.seeds:
        start, end = args.seeds.split("-")
        seeds = list(range(int(start), int(end) + 1))
    else:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    # Parse MPC values
    if args.mpc is not None:
        mpc_values = [v.strip() for v in args.mpc.split(",")]
    else:
        mpc_values = ["0", "1"]

    # Parse k values
    if args.k is not None:
        k_values = [v.strip() for v in args.k.split(",")]
    else:
        k_values = ["4", "8"]

    n_dims = sum(len(PROBLEM_DIMS[p]) for p in sel_problems)
    total_jobs = n_dims * len(sel_algos) * len(seeds) * len(mpc_values) * len(k_values)
    print(f"# {len(sel_problems)} problems ({n_dims} dim points) x "
          f"{len(sel_algos)} algorithms x {len(seeds)} seeds x "
          f"mpc={mpc_values} x k={k_values} x weighting={args.weighting} "
          f"= {total_jobs} total jobs",
          file=sys.stderr)

    try:
        for prob in sel_problems:
            dims = PROBLEM_DIMS[prob]
            for dim in dims:
                budget = get_budget_for_dim(dim)
                for algo in sel_algos:
                    for k_val in k_values:
                        for mpc_val in mpc_values:
                            for seed in seeds:
                                job_seed = (seed - 1) if prob == "Ising" else seed
                                print(f"sbatch {SBATCH_SCRIPT} "
                                      f"{prob} {dim} {algo} {job_seed} {budget} "
                                      f"{args.out_dir} {args.pop_size} {mpc_val} "
                                      f"{k_val} {args.weighting}")
    except BrokenPipeError:
        pass


if __name__ == "__main__":
    main()
