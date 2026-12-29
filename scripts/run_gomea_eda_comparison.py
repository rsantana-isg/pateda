"""
Main experiment runner comparing GOMEA algorithms with PATEDA EDAs.

Usage:
    python3 scripts/run_gomea_eda_comparison.py <problem> <dim> <algorithm> <seed> <eval_limit> <out_dir> [pop_size] [fihc] [weighting]

Arguments:
    problem     : Trap5, StepTrap7, HIFF, Ising, MAX3SAT
    dim         : Problem length / number of variables (e.g. 20, 21, 16, 36, 64...)
    algorithm   : GOMEA: gom_univ, gom_bmp, gom_lt, gom_flt, gom_slt
                  EDAs : umda, tree, mk_eda, mnfda, mnfdag, mnfdag_r, bounded_bn, k2, bic
                  Other: p3, ltga, phboa, fihc (optional external solvers)
    seed        : Integer random seed (>= 0)
    eval_limit  : Evaluation budget cap (e.g. 50000, 200000, 500000)
    out_dir     : Directory where output JSON file is saved
    pop_size    : (Optional) 'auto' (IMS for GOMEA, doubling for EDAs, default) or integer
    fihc        : (Optional) '0' (default) or '1' to enable memetic FIHC local search on EDAs
    weighting   : (Optional) 'proportional' (default), 'uniform', 'boltzmann' for EDAs
"""

import sys
import os
import json
from typing import Optional, Dict, Any

# Ensure repository root is on sys.path
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts.p3_benchmark_problems import get_p3_problem
from scripts.run_gomea_solver import run_gomea_solver, GOMEA_ALGORITHM_MAP
from scripts.run_pateda_solver import run_pateda_eda

# Check if external P3 solvers are available
try:
    from scripts.run_p3_solver import run_p3_external_solver, SOLVER_CONFIG_MAP
except ImportError:
    SOLVER_CONFIG_MAP = {}
    run_p3_external_solver = None


def is_gomea_solver(algorithm: str) -> bool:
    """Check if algorithm identifier belongs to GOMEA variants."""
    return algorithm.lower() in GOMEA_ALGORITHM_MAP


def main():
    if len(sys.argv) < 7:
        print("Usage: python3 scripts/run_gomea_eda_comparison.py "
              "<problem> <dim> <algorithm> <seed> <eval_limit> <out_dir> [pop_size] [fihc] [weighting]")
        sys.exit(1)

    problem_name = sys.argv[1]
    dim = int(sys.argv[2])
    algorithm = sys.argv[3].strip().lower()
    seed = int(sys.argv[4])
    eval_limit = int(sys.argv[5])
    out_dir = sys.argv[6]

    pop_arg = sys.argv[7] if len(sys.argv) > 7 else "auto"
    fihc_arg = sys.argv[8] if len(sys.argv) > 8 else "0"
    weighting_arg = sys.argv[9] if len(sys.argv) > 9 else "proportional"

    pop_size = None if pop_arg.lower() in ("auto", "none", "", "-1") else int(pop_arg)
    use_fihc = (fihc_arg in ("1", "true", "True", "yes", "FIHC"))
    weighting = weighting_arg.strip().lower()

    os.makedirs(out_dir, exist_ok=True)

    pop_tag = "auto" if pop_size is None else f"p{pop_size}"
    fihc_tag = "fihc1" if use_fihc else "fihc0"
    output_filename = f"res_{problem_name}_d{dim}_{algorithm}_s{seed}_b{eval_limit}_{pop_tag}_{fihc_tag}_w{weighting}.json"
    output_path = os.path.join(out_dir, output_filename)

    if os.path.exists(output_path):
        print(f"[SKIP] Result already exists: {output_path}")
        return

    print(f"=== Starting GOMEA / EDA Comparison Run ===")
    print(f"  Problem    : {problem_name} (dim={dim})")
    print(f"  Algorithm  : {algorithm}")
    print(f"  Seed       : {seed}")
    print(f"  Budget     : {eval_limit}")
    print(f"  Pop size   : {pop_tag}")
    print(f"  Memetic FIHC: {use_fihc}")
    print(f"  Weighting  : {weighting}")
    print(f"  Output     : {output_path}")

    if is_gomea_solver(algorithm):
        result = run_gomea_solver(
            problem=problem_name,
            length=dim,
            solver=algorithm,
            seed=seed,
            eval_limit=eval_limit,
            pop_size=pop_size,
        )
        result["weighting"] = "n/a"
        result["use_fihc"] = False
    elif algorithm in SOLVER_CONFIG_MAP and run_p3_external_solver is not None:
        result = run_p3_external_solver(
            solver=algorithm,
            problem=problem_name,
            length=dim,
            seed=seed,
            eval_limit=eval_limit,
            pop_size=pop_size,
        )
        result["weighting"] = "n/a"
        result["use_fihc"] = False
    else:
        prob = get_p3_problem(
            name=problem_name,
            length=dim,
            seed=seed,
        )
        result = run_pateda_eda(
            algorithm=algorithm,
            problem=prob,
            seed=seed,
            eval_limit=eval_limit,
            pop_size=pop_size,
            use_fihc=use_fihc,
            weighting=weighting,
        )

    # Save output JSON
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"=== Finished Run ===")
    print(f"  Success     : {result.get('success')}")
    print(f"  Evaluations : {result.get('evaluations')}")
    print(f"  Best Fitness: {result.get('best_fitness'):.6f}")
    print(f"  Elapsed (s) : {result.get('elapsed_seconds'):.3f}")
    print(f"  Saved to    : {output_path}\n")


if __name__ == "__main__":
    main()
