#!/usr/bin/env python3
"""
Generate sbatch commands for the PBO suite experiments comparing the 19 JT Scaffold
variants with PARTIAL SAMPLING + MPC + PARENT-OFFSPRING REPLACEMENT + ONLINE UNIVARIATE SEEDING (alpha=0.8)
on the SLURM cluster.

This is Set 1 of the new experiments requested by the user, extending
launch_pbo_scaffold_partial_experiments.py with OnlineUnivariateInit(alpha=0.8, enforce_unique=True).

Hardcoded settings (in the runner scripts/run_pbo_scaffold_partial_online_uv.py):
    seeding = OnlineUnivariateInit(alpha=0.8, enforce_unique=True)
    dynamic_cliques = True (criterion="gtest", alpha=0.01, linkage="average")
    partial_sampling = True (k=1 clique per individual)
    mpc = True (MPC injected into offspring)
    replacement = parent_offspring (1-to-1 tournament)
    selection_weighting = proportional
    clique_selection = inverse_entropy
    forbid_current = True

Grid:
    Algorithms (19 JT Scaffold variants):
        1.  jt_scaffold_direct             (Baseline: dense k-tree)
        2.  jt_scaffold_sparse_gtest       (G-test statistical pruning)
        3.  jt_scaffold_accumbp            (AccumBP)
        4.  jt_scaffold_accumbp_gtest      (AccumBP + G-test)
        5.  jt_scaffold_nmi                (NMI scaffold)
        6.  jt_scaffold_nmi_gtest          (NMI + G-test)
        7.  jt_scaffold_lt                 (Linkage Tree UPGMA)
        8.  jt_scaffold_flt                (Filtered Linkage Tree)
        9.  jt_scaffold_active_probe       (Active perturbation probing)
        10. jt_scaffold_active_probe_dyn   (Dynamic active probing)
        11. jt_scaffold_accumbp_probe      (AccumBP + active probe)
        12. jt_scaffold_diag_clean         (Diagnostic local ascent)
        13. jt_scaffold_epoch              (Epoch-based stabilization)
        14. jt_scaffold_mpc_feedback       (MPC quality feedback)
        15. jt_scaffold_mpc_probe          (MPC-centered probing)
        16. jt_scaffold_accumnmi_gtest     (AccumNMI + G-test)
        17. jt_scaffold_mpc_clique_gom     (MPC Backbone + Clique GOM)
        18. jt_scaffold_mpc_diagnosed_accumbp (MPC Discrepancy Attribution)
        19. jt_scaffold_omnibus            (Comprehensive Unified)

    Population Sizing Multipliers:
        pop_size = 10n, 50n

    Generations: 100
    Dimensions: [16, 64, 100]
    Functions: PBO f1..f25
    Seeds: 5 runs per job (base seed 1..5)

    Total: 19 algs x 2 pops x 25 funcs x 3 dims = 2850 jobs

Usage:
    python3 slurm/launch_pbo_scaffold_partial_online_uv_experiments.py
    python3 slurm/launch_pbo_scaffold_partial_online_uv_experiments.py --summary
    python3 slurm/launch_pbo_scaffold_partial_online_uv_experiments.py | head -400 | bash
    python3 slurm/launch_pbo_scaffold_partial_online_uv_experiments.py --algorithms jt_scaffold_nmi_gtest,jt_scaffold_mpc_diagnosed_accumbp
    python3 slurm/launch_pbo_scaffold_partial_online_uv_experiments.py --pop-mults 50 --dims 100
"""

import sys
import argparse

DEFAULT_BASE_SEED = 1
DEFAULT_N_RUNS = 5
DEFAULT_N_GEN = 100
DEFAULT_SEL_RATIO = 0.5

DEFAULT_DIMS = [16, 64, 100]
DEFAULT_FIDS = list(range(1, 26))
DEFAULT_POP_MULTS = [10, 50]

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

ALL_ALGORITHMS = SCAFFOLD_VARIANTS


def parse_args():
    parser = argparse.ArgumentParser(
        description="Launch PBO Scaffold PARTIAL SAMPLING + ONLINE UV SEEDING (alpha=0.8) experiments on SLURM."
    )
    parser.add_argument(
        "--algorithms", "--algs",
        type=str,
        default=None,
        help="Comma-separated algorithms to run (default: all 19 scaffold variants).",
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
        help="Comma-separated function IDs 1..25 or ranges e.g. '1-5,18,19'.",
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
        help="Print summary of grid size and exit.",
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

    if args.algorithms:
        algs = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    else:
        algs = list(ALL_ALGORITHMS)

    dims = parse_int_list(args.dims) if args.dims else list(DEFAULT_DIMS)
    fids = parse_int_list(args.fids) if args.fids else list(DEFAULT_FIDS)
    pop_mults = parse_int_list(args.pop_mults) if args.pop_mults else list(DEFAULT_POP_MULTS)

    total_jobs = len(dims) * len(fids) * len(pop_mults) * len(algs)

    if args.summary:
        print(f"PBO Scaffold PARTIAL SAMPLING + ONLINE UV SEEDING (alpha=0.8) Experiment Grid Summary:")
        print(f"  Algorithms ({len(algs)}):         {algs}")
        print(f"  Dimensions ({len(dims)}):         {dims}")
        print(f"  PBO Functions ({len(fids)}):      {fids}")
        print(f"  Pop Multipliers ({len(pop_mults)}): {pop_mults}n")
        print(f"  Generations:               {args.n_gen}")
        print(f"  Runs per Job:              {args.n_runs} (base seed: {args.base_seed})")
        print(f"  Selection Ratio:           {args.sel_ratio}")
        print(f"  --- Settings (hardcoded) ---")
        print(f"  seeding:                   OnlineUnivariateInit(alpha=0.8, enforce_unique=True)")
        print(f"  partial_sampling:          True (k=1)")
        print(f"  mpc:                       True")
        print(f"  replacement:               parent_offspring")
        print(f"  selection_weighting:        proportional")
        print(f"  clique_selection:           inverse_entropy")
        print(f"  forbid_current:            True")
        print(f"  Total SLURM Jobs:          {total_jobs}")
        return

    try:
        for dim in dims:
            for mult in pop_mults:
                pop_size = mult * dim
                for fid in fids:
                    for alg in algs:
                        cmd = (
                            f"sbatch slurm/slurm_pbo_scaffold_partial_online_uv.sh "
                            f"{args.base_seed} {args.n_runs} "
                            f"{alg} {fid} {dim} {pop_size} {args.n_gen} {args.sel_ratio}"
                        )
                        print(cmd)
    except BrokenPipeError:
        pass


if __name__ == "__main__":
    main()
