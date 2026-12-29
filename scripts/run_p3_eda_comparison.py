"""
Main experiment runner comparing P3 / LTGA / HBOA / FIHC with PATEDA EDAs.

Usage:
    python3 scripts/run_p3_eda_comparison.py <problem> <dim> <algorithm> <seed> <eval_limit> <out_dir> [pop_size] [fihc]

Arguments:
    problem     : Trap5, StepTrap7, HIFF, Ising, MAX3SAT
    dim         : Problem length / number of variables (e.g. 20, 21, 16, 36, 64, ...)
    algorithm   : External: p3, ltga, phboa, fihc
                  EDAs    : umda, tree, mk_eda, mnfda, mnfdag, mnfdag_r, bounded_bn, k2, bic
    seed        : Integer random seed (>= 0)
    eval_limit  : Evaluation budget cap (e.g. 50000, 200000, 500000)
    out_dir     : Directory where output JSON file is saved
    pop_size    : (Optional) Population size integer, or 'auto' for parameterless doubling (default: auto)
    fihc        : (Optional) '0' (default) or '1' to enable memetic FIHC local search
"""

import sys
import os
import json
import tempfile
from typing import Optional

# Ensure repository root is on sys.path
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts.p3_benchmark_problems import get_p3_problem
from scripts.run_p3_solver import run_p3_external_solver, SOLVER_CONFIG_MAP
from scripts.run_pateda_solver import run_pateda_eda


def main():
    if len(sys.argv) < 7:
        print("Usage: python3 scripts/run_p3_eda_comparison.py "
              "<problem> <dim> <algorithm> <seed> <eval_limit> <out_dir> [pop_size] [fihc]")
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

    print(f"=== Starting Run ===")
    print(f"  Problem    : {problem_name} (dim={dim})")
    print(f"  Algorithm  : {algorithm}")
    print(f"  Seed       : {seed}")
    print(f"  Budget     : {eval_limit}")
    print(f"  Pop size   : {pop_tag}")
    print(f"  Memetic FIHC: {use_fihc}")
    print(f"  Weighting  : {weighting}")
    print(f"  Output     : {output_path}")

    is_external = algorithm in SOLVER_CONFIG_MAP

    if is_external:
        result = run_p3_external_solver(
            solver=algorithm,
            problem=problem_name,
            length=dim,
            seed=seed,
            eval_limit=eval_limit,
            pop_size=pop_size,
        )
        result["weighting"] = "n/a"
    else:
        # For MAX3SAT, offset the problem seed to match the fix in
        # run_p3_solver.py that avoids the mt19937 seed collision.
        prob_seed = seed + 10000 if problem_name.upper() in ("MAX3SAT", "MAXSAT", "SAT") else seed
        prob = get_p3_problem(
            name=problem_name,
            length=dim,
            seed=prob_seed,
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

    # Enrich result dictionary with standard metadata
    result["raw_problem"] = problem_name
    result["pop_arg"] = pop_tag
    result["fihc_arg"] = fihc_tag
    result["weighting"] = weighting

    # Write output atomically
    temp_file = tempfile.NamedTemporaryFile("w", dir=out_dir, delete=False, suffix=".tmp")
    json.dump(result, temp_file, indent=2)
    temp_file.flush()
    os.fsync(temp_file.fileno())
    temp_file.close()

    os.replace(temp_file.name, output_path)
    print(f"=== Completed Run ===")
    print(f"  Success      : {result['success']}")
    print(f"  Best Fitness : {result['best_fitness']:.6f}")
    print(f"  Evaluations  : {result['evaluations']}")
    print(f"  Runtime (sec): {result['elapsed_seconds']:.4f}")
    print(f"  Saved to     : {output_path}\n")


if __name__ == "__main__":
    main()
