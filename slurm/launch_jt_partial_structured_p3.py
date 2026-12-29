"""
Generate sbatch commands to launch the Structured JT-family EDA comparison experiments
using an a priori interaction matrix and partial sampling on the P3 benchmark suite.

Settings:
    A priori interaction matrix R:
        Trap5     : variables in the same 5-bit block interact
        StepTrap7 : variables in the same 7-bit block interact
        HIFF      : variables in the same block of the highest hierarchy sub-level (two blocks of size n/2)
        Ising     : neighbors in the 2D toroidal lattice grid interact
        MAX3SAT   : variables co-occurring in > 1 clause interact
    Mutual information is computed only for interacting pairs (R[i, j] = 1); others set to 0.
    Replacement: ParentOffspringReplacement
    Clique selection: inverse_entropy
    Forbid current config: True

Grid:
    Problems & Dimensions (17 problem-dim pairs):
        Trap5     : [20, 40, 80]
        StepTrap7 : [21, 42, 84]
        HIFF      : [16, 32, 64, 128]
        Ising     : [16, 36, 64, 100]
        MAX3SAT   : [20, 50, 100]

    Algorithms (15 JT variants):
        Tabular      : [jt_ebna_k2, jt_ebna_bic, jt_boa, jt_lfda, jt_sartre]
        Dec.Graph    : [jt_a1_dt, jt_a2_dg, jt_a3_fast, jt_a4_mdl, jt_a5_ndg]
        Scaffold     : [jt_scaffold_direct]
        VID (probe)  : [jt_vid, jt_dsmga, jt_probe, jt_dsm]

    Clique sizes (treewidth bound k):
        [4, 8] (default)

    Number of cliques selected (partial sampling):
        [1, 4] (default)

    MPC:
        1 (default, True)

    Selection weighting:
        proportional (default)

    Seeds:
        1..10 (default)

    Evaluation Budget Tiers:
        dim <= 36  : 50,000
        dim <= 84  : 200,000
        dim >= 100 : 500,000

Usage:
    python3 slurm/launch_jt_partial_structured_p3.py
    python3 slurm/launch_jt_partial_structured_p3.py | head -100 | bash
    python3 slurm/launch_jt_partial_structured_p3.py --problems Trap5,HIFF
    python3 slurm/launch_jt_partial_structured_p3.py --algorithms jt_ebna_k2,jt_scaffold_direct
    python3 slurm/launch_jt_partial_structured_p3.py --clique-sizes 4 --n-cliques 1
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
    "jt_scaffold_direct",
    "jt_vid",
    "jt_dsmga",
    "jt_probe",
    "jt_dsm",
]

SBATCH_SCRIPT = "slurm/slurm_jt_partial_structured_p3.sh"
DEFAULT_OUT_DIR = "results/jt_partial_structured_p3_comparison"


def get_budget_for_dim(dim: int) -> int:
    if dim <= 36:
        return 50000
    elif dim <= 84:
        return 200000
    else:
        return 500000


def main():
    parser = argparse.ArgumentParser(
        description="Generate SLURM sbatch lines for Structured JT-family EDA partial sampling on P3 benchmarks."
    )
    parser.add_argument(
        "--problems",
        type=str,
        default=None,
        help="Comma-separated list of problems (e.g. 'Trap5,HIFF'). Default: all 5 P3 problems",
    )
    parser.add_argument(
        "--algorithms",
        type=str,
        default=None,
        help="Comma-separated list of JT algorithms. Default: all 15 JT variants",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="1-10",
        help="Seed range (e.g. '1-10' or '1,2,3'). Default: 1-10",
    )
    parser.add_argument(
        "--pop-size",
        type=str,
        default="auto",
        help="Population size ('auto' for doubling, or integer). Default: auto",
    )
    parser.add_argument(
        "--clique-sizes",
        "--k",
        dest="clique_sizes",
        type=str,
        default="4,8",
        help="Maximum clique sizes / treewidth bounds to sweep: '4,8' (default) or single value",
    )
    parser.add_argument(
        "--n-cliques",
        "-c",
        type=str,
        default="1,4",
        help="Number of cliques selected for partial sampling: '1,4' (default) or single value",
    )
    parser.add_argument(
        "--mpc",
        type=str,
        default="1",
        help="MPC values to sweep/set: '1' (default: True) or '0' or '0,1'",
    )
    parser.add_argument(
        "--weighting",
        type=str,
        default="proportional",
        help="Selection weighting scheme: 'proportional' (default), 'uniform', 'boltzmann', or comma-separated list",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for results (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--fihc",
        action="store_true",
        default=False,
        help="Enable memetic FIHC local search on JT EDAs",
    )
    parser.add_argument(
        "--fihc-values",
        type=str,
        default=None,
        help="Optional FIHC values to sweep/set: '0' or '1' or '0,1'. Defaults to '1' if --fihc is passed, else '0'",
    )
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

    # Parse clique sizes (k)
    clique_sizes = [v.strip() for v in args.clique_sizes.split(",") if v.strip()]

    # Parse n_cliques
    n_cliques_list = [v.strip() for v in args.n_cliques.split(",") if v.strip()]

    # Parse MPC values
    mpc_values = [v.strip() for v in args.mpc.split(",") if v.strip()]

    # Parse weighting schemes
    weighting_values = [v.strip().lower() for v in args.weighting.split(",") if v.strip()]

    # Parse FIHC values
    if args.fihc_values is not None:
        fihc_values = [v.strip() for v in args.fihc_values.split(",") if v.strip()]
    else:
        fihc_values = ["1"] if args.fihc else ["0"]

    n_dims = sum(len(PROBLEM_DIMS[p]) for p in sel_problems)
    total_jobs = (
        n_dims
        * len(sel_algos)
        * len(clique_sizes)
        * len(n_cliques_list)
        * len(mpc_values)
        * len(weighting_values)
        * len(fihc_values)
        * len(seeds)
    )

    print(
        f"# Structured JT-EDA: {len(sel_problems)} problems ({n_dims} dim points) x "
        f"{len(sel_algos)} algorithms x "
        f"clique_sizes={clique_sizes} x n_cliques={n_cliques_list} x "
        f"mpc={mpc_values} x weighting={weighting_values} x "
        f"fihc={fihc_values} x {len(seeds)} seeds = {total_jobs} total jobs",
        file=sys.stderr,
    )

    try:
        for prob in sel_problems:
            dims = PROBLEM_DIMS[prob]
            for dim in dims:
                budget = get_budget_for_dim(dim)
                for algo in sel_algos:
                    for k_val in clique_sizes:
                        for n_c_val in n_cliques_list:
                            for mpc_val in mpc_values:
                                for w_val in weighting_values:
                                    for f_val in fihc_values:
                                        for seed in seeds:
                                            job_seed = (seed - 1) if prob == "Ising" else seed
                                            print(
                                                f"sbatch {SBATCH_SCRIPT} "
                                                f"{prob} {dim} {algo} {job_seed} {budget} "
                                                f"{args.out_dir} {args.pop_size} {mpc_val} "
                                                f"{k_val} {n_c_val} {w_val} {f_val}"
                                            )
    except BrokenPipeError:
        pass


if __name__ == "__main__":
    main()
