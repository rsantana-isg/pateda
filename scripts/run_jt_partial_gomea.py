#!/usr/bin/env python3
"""
Experiment runner for JT-family EDA comparison on GOMEA benchmark suite
using partial sampling with ParentOffspringReplacement, inverse-entropy clique
selection, and forbid_current=True.

Runs one (problem, dim, jt_algorithm, seed) configuration on the GOMEA benchmark suite
and writes a structured JSON result file.

Usage:
    python3 scripts/run_jt_partial_gomea.py \
        <problem> <dim> <algorithm> <seed> <eval_limit> <out_dir> \
        [pop_size] [mpc] [clique_size] [n_cliques] [weighting] [fihc]

Arguments:
    problem      : Trap5, StepTrap7, HIFF, Ising, MAX3SAT
    dim          : Problem dimension / variable count
    algorithm    : jt_ebna_k2, jt_ebna_bic, jt_boa, jt_lfda, jt_sartre,
                   jt_a1_dt, jt_a2_dg, jt_a3_fast, jt_a4_mdl, jt_a5_ndg,
                   jt_scaffold_direct (or jt_scaffold)
    seed         : Integer random seed (>= 0)
    eval_limit   : Evaluation budget cap (e.g. 50000, 200000, 500000)
    out_dir      : Output directory where the JSON result will be written
    pop_size     : (Optional) Population size integer, or 'auto' for doubling (default: auto)
    mpc          : (Optional) '1' (default) or '0' for Most Probable Configuration injection
    clique_size  : (Optional) Maximum clique size / treewidth bound k (default: 4)
    n_cliques    : (Optional) Number of cliques selected for partial sampling (default: 1)
    weighting    : (Optional) 'proportional' (default), 'uniform', 'boltzmann'
    fihc         : (Optional) '0' (default) or '1' to enable memetic FIHC local search
"""

import sys
import os
import json
import time
import tempfile
from typing import Dict, Any, Optional, List

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np

from scripts.p3_benchmark_problems import get_p3_problem, P3BenchmarkProblem
from pateda.algorithms.discrete import (
    JT_EBNA_K2, JT_EBNA_BIC, JT_BOA, JT_LFDA, JT_SARTRE,
    JT_A1_dt, JT_A2_dg, JT_A3_fast, JT_A4_mdl, JT_A5_ndg,
    JT_scaffold_direct,
)
from pateda.stop_conditions.composite import CompositeStop
from pateda.stop_conditions.max_evaluations import MaxEvaluations
from pateda.stop_conditions.max_generations import MaxGenerations

ALGORITHMS = {
    "jt_ebna_k2":         JT_EBNA_K2,
    "jt_ebna_bic":        JT_EBNA_BIC,
    "jt_boa":             JT_BOA,
    "jt_lfda":            JT_LFDA,
    "jt_sartre":          JT_SARTRE,
    "jt_a1_dt":           JT_A1_dt,
    "jt_a2_dg":           JT_A2_dg,
    "jt_a3_fast":         JT_A3_fast,
    "jt_a4_mdl":          JT_A4_mdl,
    "jt_a5_ndg":          JT_A5_ndg,
    "jt_scaffold_direct": JT_scaffold_direct,
    "jt_scaffold":        JT_scaffold_direct,
}

ALL_JT_ALGORITHMS = sorted(list(ALGORITHMS.keys()))

DEFAULT_POP_SIZES = [50, 100, 200, 500, 1000, 2000, 5000]


def run_jt_partial_experiment(
    algorithm: str,
    problem: P3BenchmarkProblem,
    seed: int = 1,
    eval_limit: int = 100000,
    pop_size: Optional[int] = None,
    n_gen: int = 200,
    clique_size: int = 4,
    n_cliques: int = 1,
    mpc: bool = True,
    weighting: str = "proportional",
    use_fihc: bool = False,
) -> Dict[str, Any]:
    """
    Run the JT EDA on a benchmark problem using:
    - ParentOffspringReplacement
    - clique_selection='inverse_entropy'
    - forbid_current=True
    - partial_sampling=n_cliques
    - treewidth k=clique_size
    - mpc=mpc
    - selection_weighting=weighting
    - optional memetic FIHC local search (use_fihc)
    """
    n_vars = problem.length
    evaluator = problem.eval_fn
    algo_key = algorithm.strip().lower()
    cls = ALGORITHMS[algo_key]

    if pop_size is not None:
        sizes = [pop_size]
    else:
        sizes = list(DEFAULT_POP_SIZES)

    total_evals_consumed = 0
    best_overall_fitness = -float("inf")
    best_result: Optional[Dict[str, Any]] = None
    all_runs_summary: List[Dict[str, Any]] = []

    for ps in sizes:
        remaining_budget = eval_limit - total_evals_consumed
        if remaining_budget <= 0:
            break

        # Cap generations so pop_size * n_gen does not wildly overshoot remaining budget
        effective_n_gen = min(n_gen, max(5, int(remaining_budget // ps) + 1))

        eda = cls(
            n_vars=n_vars,
            cardinality=2,
            fitness_func=evaluator,
            pop_size=ps,
            n_gen=effective_n_gen,
            k=clique_size,
            max_parents=clique_size,
            random_seed=seed,
            replacement="parent_offspring",
            selection_weighting=weighting,
            partial_sampling=n_cliques,
            clique_selection="inverse_entropy",
            forbid_current=True,
            mpc=mpc,
        )

        if use_fihc:
            from pateda.local_optimization.random_restart_hc import RandomRestartLocalOpt
            eda._eda.components.local_opt = RandomRestartLocalOpt(restarts=0, per_solution_budget=n_vars)

        # Enforce exact evaluation limit on the inner EDA
        eda._eda.components.stop_condition = CompositeStop(
            [MaxGenerations(effective_n_gen), MaxEvaluations(remaining_budget)],
            mode="any",
        )

        t0 = time.perf_counter()
        stats, best = eda.run(verbose=False)
        elapsed = time.perf_counter() - t0

        evals_used = eda.n_evaluations
        total_evals_consumed += evals_used

        best_fit = float(stats.best_fitness_overall) if hasattr(stats, "best_fitness_overall") else (
            float(best[1]) if isinstance(best, tuple) else float(getattr(eda, "best_fitness", -float("inf")))
        )
        is_success = bool(best_fit >= (problem.optimum - 1e-6))

        run_summary = {
            "pop_size": ps,
            "generations": eda.generation,
            "evaluations": evals_used,
            "best_fitness": best_fit,
            "success": is_success,
            "elapsed_seconds": elapsed,
        }
        all_runs_summary.append(run_summary)

        if best_fit > best_overall_fitness:
            best_overall_fitness = best_fit
            best_result = {
                "algorithm": algorithm,
                "problem": problem.name,
                "dim": n_vars,
                "seed": seed,
                "eval_limit": eval_limit,
                "best_fitness": best_fit,
                "optimum": problem.optimum,
                "success": is_success,
                "evaluations": total_evals_consumed,
                "elapsed_seconds": sum(r["elapsed_seconds"] for r in all_runs_summary),
                "pop_size": ps,
                "doubling_runs": len(all_runs_summary),
                "settings": {
                    "replacement": "parent_offspring",
                    "clique_selection": "inverse_entropy",
                    "forbid_current": True,
                    "clique_size": clique_size,
                    "n_cliques": n_cliques,
                    "mpc": mpc,
                    "weighting": weighting,
                    "use_fihc": use_fihc,
                },
                "all_runs": all_runs_summary,
            }

        # Stop doubling if optimal solution found
        if is_success:
            break

    return best_result or {
        "algorithm": algorithm,
        "problem": problem.name,
        "dim": n_vars,
        "seed": seed,
        "eval_limit": eval_limit,
        "best_fitness": best_overall_fitness,
        "optimum": problem.optimum,
        "success": False,
        "evaluations": total_evals_consumed,
        "elapsed_seconds": sum(r["elapsed_seconds"] for r in all_runs_summary),
        "pop_size": pop_size or DEFAULT_POP_SIZES[0],
        "doubling_runs": len(all_runs_summary),
        "settings": {
            "replacement": "parent_offspring",
            "clique_selection": "inverse_entropy",
            "forbid_current": True,
            "clique_size": clique_size,
            "n_cliques": n_cliques,
            "mpc": mpc,
            "weighting": weighting,
            "use_fihc": use_fihc,
        },
        "all_runs": all_runs_summary,
    }


def main():
    if len(sys.argv) < 7:
        print("Usage: python3 scripts/run_jt_partial_gomea.py \\")
        print("    <problem> <dim> <algorithm> <seed> <eval_limit> <out_dir> \\")
        print("    [pop_size] [mpc] [clique_size] [n_cliques] [weighting]")
        sys.exit(1)

    problem_name = sys.argv[1]
    dim = int(sys.argv[2])
    algorithm = sys.argv[3].lower()
    seed = int(sys.argv[4])
    eval_limit = int(sys.argv[5])
    out_dir = sys.argv[6]
    pop_arg = sys.argv[7] if len(sys.argv) > 7 else "auto"
    mpc_arg = sys.argv[8] if len(sys.argv) > 8 else "1"
    clique_size_arg = sys.argv[9] if len(sys.argv) > 9 else "4"
    n_cliques_arg = sys.argv[10] if len(sys.argv) > 10 else "1"
    weighting_arg = sys.argv[11] if len(sys.argv) > 11 else "proportional"
    fihc_arg = sys.argv[12] if len(sys.argv) > 12 else "0"

    pop_size = None if pop_arg.lower() in ("auto", "none", "", "-1") else int(pop_arg)
    use_mpc = str(mpc_arg).strip().lower() in ("1", "true", "yes")
    clique_size = int(clique_size_arg)
    n_cliques = int(n_cliques_arg)
    weighting = weighting_arg.strip().lower()
    use_fihc = str(fihc_arg).strip().lower() in ("1", "true", "yes", "fihc")

    if algorithm not in ALGORITHMS:
        print(f"Unknown JT algorithm '{algorithm}'. Available: {ALL_JT_ALGORITHMS}")
        sys.exit(1)

    os.makedirs(out_dir, exist_ok=True)

    pop_tag = "auto" if pop_size is None else f"p{pop_size}"
    mpc_tag = "mpc1" if use_mpc else "mpc0"
    fihc_tag = "fihc1" if use_fihc else "fihc0"
    output_filename = (
        f"res_{problem_name}_d{dim}_{algorithm}_s{seed}_b{eval_limit}"
        f"_{pop_tag}_{mpc_tag}_k{clique_size}_c{n_cliques}_{fihc_tag}_w{weighting}.json"
    )
    output_path = os.path.join(out_dir, output_filename)

    if os.path.exists(output_path):
        print(f"[SKIP] Result already exists: {output_path}")
        return

    print(f"=== Starting JT Partial Sampling Run (GOMEA Benchmark) ===")
    print(f"  Problem      : {problem_name} (dim={dim})")
    print(f"  Algorithm    : {algorithm}")
    print(f"  Seed         : {seed}")
    print(f"  Budget       : {eval_limit}")
    print(f"  Pop size     : {pop_tag}")
    print(f"  MPC          : {use_mpc}")
    print(f"  Clique size  : {clique_size}")
    print(f"  N cliques    : {n_cliques}")
    print(f"  Weighting    : {weighting}")
    print(f"  Memetic FIHC : {use_fihc}")
    print(f"  Settings     : ParentOffspringReplacement, inverse_entropy, forbid_current=True")
    print(f"  Output       : {output_path}")

    # Create problem instance (offset MAX3SAT seed to avoid RNG collision)
    prob_seed = seed + 10000 if problem_name.upper() in ("MAX3SAT", "MAXSAT", "SAT") else seed
    prob = get_p3_problem(
        name=problem_name,
        length=dim,
        seed=prob_seed,
    )

    result = run_jt_partial_experiment(
        algorithm=algorithm,
        problem=prob,
        seed=seed,
        eval_limit=eval_limit,
        pop_size=pop_size,
        clique_size=clique_size,
        n_cliques=n_cliques,
        mpc=use_mpc,
        weighting=weighting,
        use_fihc=use_fihc,
    )

    result["raw_problem"] = problem_name
    result["pop_arg"] = pop_tag
    result["mpc_arg"] = mpc_tag
    result["clique_size_arg"] = clique_size
    result["n_cliques_arg"] = n_cliques
    result["weighting_arg"] = weighting
    result["fihc_arg"] = fihc_tag
    result["use_fihc"] = use_fihc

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
