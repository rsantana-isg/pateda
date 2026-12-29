#!/usr/bin/env python3
"""
Generate sbatch commands for the PBO suite experiments comparing the 19 JT Scaffold
variants against P3 and GOMEA on the SLURM cluster.

Grid:
    Algorithms (21 total):
        JT Scaffold (19):
            1.  jt_scaffold_direct             (Baseline: dense k-tree)
            2.  jt_scaffold_sparse_gtest       (G-test statistical independence pruning)
            3.  jt_scaffold_accumbp            (Accumulated bivariate probability tensor)
            4.  jt_scaffold_accumbp_gtest      (AccumBP + G-test statistical pruning)
            5.  jt_scaffold_nmi                (Normalized Mutual Information scaffold)
            6.  jt_scaffold_nmi_gtest          (NMI scaffold + G-test statistical pruning)
            7.  jt_scaffold_lt                 (Linkage Tree UPGMA hierarchical clustering)
            8.  jt_scaffold_flt                (Filtered Linkage Tree with cutoff)
            9.  jt_scaffold_active_probe       (Targeted candidate-edge active perturbation)
            10. jt_scaffold_active_probe_dyn   (Dynamic on-demand active probing with cache)
            11. jt_scaffold_accumbp_probe      (AccumBP + active probe confirmation)
            12. jt_scaffold_diag_clean         (Diagnostic local ascent signal booster)
            13. jt_scaffold_epoch              (Epoch-based structure stabilization)
            14. jt_scaffold_mpc_feedback       (MPC quality-feedback adaptive refresh)
            15. jt_scaffold_mpc_probe          (MPC-centered active perturbation probing)
            16. jt_scaffold_accumnmi_gtest     (Accumulated NMI + G-test pruning)
            17. jt_scaffold_mpc_clique_gom     (MPC Backbone + Clique Partial Sampling)
            18. jt_scaffold_mpc_diagnosed_accumbp (MPC Discrepancy Attribution)
            19. jt_scaffold_omnibus            (Comprehensive Unified Architecture)
        External Baselines (2):
            20. p3                             (Parameter-less Population Pyramid)
            21. gomea                          (Linkage Tree GOMEA, gom_lt)

    Population Sizing Multipliers:
        pop_size = 10n  (e.g., 160 for n=16, 640 for n=64, 1000 for n=100)
        pop_size = 50n  (e.g., 800 for n=16, 3200 for n=64, 5000 for n=100)

    Generations:
        100 generations (budget per run = pop_size * 101 evaluations)

    Dimensions:
        [16, 64, 100] (all perfect squares, required by f23 N-Queens)

    Functions:
        PBO f1..f25

    Seeds:
        Runs 5 seeds per job (base seed 1..5) into a single IOH data folder.

Usage:
    # Print all sbatch commands
    python3 slurm/launch_pbo_scaffold_experiments.py

    # Keep <= 400 jobs running simultaneously on the cluster:
    python3 slurm/launch_pbo_scaffold_experiments.py | head -400 | bash
    python3 slurm/launch_pbo_scaffold_experiments.py | sed -n '401,800p' | bash

    # Filter by population size or dimension:
    python3 slurm/launch_pbo_scaffold_experiments.py --pop-mults 10 --dims 16
    python3 slurm/launch_pbo_scaffold_experiments.py --algorithms jt_scaffold_direct,p3,gomea

    # Check total grid size summary:
    python3 slurm/launch_pbo_scaffold_experiments.py --summary

After jobs finish, analyze jointly with:
    python3 scripts/analyze_pbo_results.py results/pbo_scaffold_cluster
"""

import sys
import argparse

# Default experimental configuration
DEFAULT_BASE_SEED = 1
DEFAULT_N_RUNS = 5
DEFAULT_N_GEN = 100
DEFAULT_SEL_RATIO = 0.5

# PBO dimensions and functions
DEFAULT_DIMS = [16, 64, 100]
DEFAULT_FIDS = list(range(1, 26))
DEFAULT_POP_MULTS = [10, 50]

# All 19 JT Scaffold variants
SCAFFOLD_VARIANTS = [
    "jt_scaffold_direct",
    "jt_scaffold_sparse_gtest",
    "jt_scaffold_accumbp",
    "jt_scaffold_accumbp_gtest",
    "jt_scaffold_nmi",
    "jt_scaffold_nmi_gtest",
    "jt_scaffold_lt",
    "jt_scaffold_flt",
    "jt_scaffold_active_probe",
    "jt_scaffold_active_probe_dyn",
    "jt_scaffold_accumbp_probe",
    "jt_scaffold_diag_clean",
    "jt_scaffold_epoch",
    "jt_scaffold_mpc_feedback",
    "jt_scaffold_mpc_probe",
    "jt_scaffold_accumnmi_gtest",
    "jt_scaffold_mpc_clique_gom",
    "jt_scaffold_mpc_diagnosed_accumbp",
    "jt_scaffold_omnibus",
]

# Baseline algorithms
BASELINES = ["p3", "gomea"]

ALL_ALGORITHMS = SCAFFOLD_VARIANTS + BASELINES


def parse_args():
    parser = argparse.ArgumentParser(
        description="Launch PBO Scaffold vs P3 vs GOMEA experiments on SLURM."
    )
    parser.add_argument(
        "--algorithms", "--algs",
        type=str,
        default=None,
        help="Comma-separated algorithms to run (default: all 21 algorithms).",
    )
    parser.add_argument(
        "--dims",
        type=str,
        default=None,
        help="Comma-separated dimensions (default: 16,64,100).",
    )
    parser.add_argument(
        "--fids",
        type=str,
        default=None,
        help="Comma-separated function IDs 1..25 or ranges e.g. '1-5,18,19' (default: 1..25).",
    )
    parser.add_argument(
        "--pop-mults", "--pop-multipliers",
        type=str,
        default=None,
        help="Comma-separated population multipliers (default: 10,50).",
    )
    parser.add_argument(
        "--n-gen",
        type=int,
        default=DEFAULT_N_GEN,
        help=f"Generations per run (default: {DEFAULT_N_GEN}).",
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=DEFAULT_N_RUNS,
        help=f"Number of runs/seeds per job (default: {DEFAULT_N_RUNS}).",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=DEFAULT_BASE_SEED,
        help=f"Starting base seed (default: {DEFAULT_BASE_SEED}).",
    )
    parser.add_argument(
        "--sel-ratio",
        type=float,
        default=DEFAULT_SEL_RATIO,
        help=f"Selection ratio (default: {DEFAULT_SEL_RATIO}).",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print summary of grid size and exit without printing commands.",
    )
    return parser.parse_args()


def parse_int_list(arg_str):
    res = []
    for part in arg_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-")
            res.extend(range(int(lo), int(hi) + 1))
        else:
            res.append(int(part))
    return res


def main():
    args = parse_args()

    # Parse algorithms
    if args.algorithms:
        algs = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    else:
        algs = list(ALL_ALGORITHMS)

    # Parse dimensions
    dims = parse_int_list(args.dims) if args.dims else list(DEFAULT_DIMS)

    # Parse function IDs
    fids = parse_int_list(args.fids) if args.fids else list(DEFAULT_FIDS)

    # Parse population multipliers
    pop_mults = parse_int_list(args.pop_mults) if args.pop_mults else list(DEFAULT_POP_MULTS)

    total_jobs = len(dims) * len(fids) * len(pop_mults) * len(algs)

    if args.summary:
        print(f"PBO Scaffold vs P3 vs GOMEA Experiment Grid Summary:")
        print(f"  Algorithms ({len(algs)}):         {algs}")
        print(f"  Dimensions ({len(dims)}):         {dims}")
        print(f"  PBO Functions ({len(fids)}):      {fids}")
        print(f"  Pop Multipliers ({len(pop_mults)}): {pop_mults}n")
        print(f"  Generations:               {args.n_gen}")
        print(f"  Runs per Job:              {args.n_runs} (base seed: {args.base_seed})")
        print(f"  Selection Ratio:           {args.sel_ratio}")
        print(f"  Total SLURM Jobs:          {total_jobs}")
        return

    try:
        for dim in dims:
            for mult in pop_mults:
                pop_size = mult * dim
                for fid in fids:
                    for alg in algs:
                        cmd = (
                            f"sbatch slurm/slurm_pbo_scaffold.sh {args.base_seed} {args.n_runs} "
                            f"{alg} {fid} {dim} {pop_size} {args.n_gen} {args.sel_ratio}"
                        )
                        print(cmd)
    except BrokenPipeError:
        pass


if __name__ == "__main__":
    main()
