"""
Experiment runner for JT-family EDA comparison.

Runs one (problem, dim, jt_algorithm, seed) combination and writes a JSON
result file.  All JT variants use Restricted Tournament Replacement (RTR).

Usage:
    python3 scripts/run_jt_eda_comparison.py \
        <problem> <dim> <algorithm> <seed> <eval_limit> <out_dir> \
        [pop_size] [mpc] [k] [weighting]

Arguments:
    problem     : Trap5, StepTrap7, HIFF, Ising, MAX3SAT
    dim         : Problem length / number of variables
    algorithm   : jt_ebna_k2, jt_ebna_bic, jt_boa, jt_lfda, jt_sartre,
                  jt_a1_dt, jt_a2_dg, jt_a3_fast, jt_a4_mdl, jt_a5_ndg
    seed        : Integer random seed (>= 0)
    eval_limit  : Evaluation budget cap
    out_dir     : Directory where output JSON file is saved
    pop_size    : (Optional) Population size integer, or 'auto' for doubling (default: auto)
    mpc         : (Optional) '0' (default) or '1' to inject most-probable configuration
    k           : (Optional) Maximum clique size / treewidth bound (default: 8)
    weighting   : (Optional) 'proportional', 'uniform', 'boltzmann' (default: proportional)
"""

import sys
import os
import json
import time
import tempfile
from typing import Dict, Any, Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np

from scripts.p3_benchmark_problems import get_p3_problem

from pateda.core.eda import EDA
from pateda.core.components import EDAComponents
from pateda.seeding.random_init import RandomInit
from pateda.selection.truncation import TruncationSelection
from pateda.replacement.niching import RestrictedTournamentReplacement
from pateda.stop_conditions.max_generations import MaxGenerations
from pateda.learning.bounded_bn import LearnBoundedBN, LearnScaffoldDirect
from pateda.sampling.bayesian_network import SampleBayesianNetwork, SampleLocalStructureBN
from pateda.sampling.bounded_bn_mpc import SampleBNWithMPC

# Algorithm name → learner configuration
# Tabular variants
_TAB_CONFIGS = {
    "jt_ebna_k2":  dict(method="k2_pen"),
    "jt_ebna_bic": dict(method="bic"),
    "jt_boa":      dict(method="k2"),
    "jt_lfda":     dict(method="bic"),
    "jt_sartre":   dict(method="sartre"),
}
# Decision-graph variants
_DG_CONFIGS = {
    "jt_a1_dt":   dict(method="dt",     local_structure="dt"),
    "jt_a2_dg":   dict(method="dg",     local_structure="dg"),
    "jt_a3_fast": dict(method="dg",     local_structure="dg", fast_local_scoring=True),
    "jt_a4_mdl":  dict(method="dg",     local_structure="dg", max_leaves=32, split_score="mdl"),
    "jt_a5_ndg":  dict(method="dg_ndg", local_structure="dg"),
}
# Scaffold-direct (no scoring layer)
_SCAFFOLD_CONFIGS = {"jt_scaffold"}

ALL_JT_ALGORITHMS = (list(_TAB_CONFIGS.keys()) + list(_DG_CONFIGS.keys())
                     + list(_SCAFFOLD_CONFIGS))

DEFAULT_POP_SIZES = [50, 100, 200, 500, 1000, 2000, 5000]


def build_jt_eda(
    algorithm: str,
    n_vars: int,
    fitness_func,
    pop_size: int,
    n_gen: int,
    k: int = 8,
    max_parents: int = 6,
    alpha: float = 1.0,
    mpc: bool = False,
    window_size: int = 20,
    selection_ratio: float = 0.5,
    random_seed: Optional[int] = None,
):
    """Build a JT EDA with RTR replacement for any variant."""
    algo = algorithm.strip().lower()
    cardinality = np.full(n_vars, 2, dtype=int)

    is_scaffold = algo in _SCAFFOLD_CONFIGS
    is_dg = algo in _DG_CONFIGS

    if is_scaffold:
        learner = LearnScaffoldDirect(k=k, alpha=alpha)
        sampler = SampleBayesianNetwork(n_samples=pop_size)
    else:
        learn_kw = dict(_DG_CONFIGS[algo] if is_dg else _TAB_CONFIGS[algo])
        method = learn_kw.pop("method")
        local_structure = learn_kw.pop("local_structure", None)
        learner = LearnBoundedBN(
            method=method, k=k, max_parents=max_parents,
            alpha=alpha, local_structure=local_structure, **learn_kw,
        )
        if is_dg:
            sampler = SampleLocalStructureBN(n_samples=pop_size)
        else:
            sampler = SampleBayesianNetwork(n_samples=pop_size)

    if mpc:
        sampler = SampleBNWithMPC(base_sampler=sampler, n_samples=pop_size)

    components = EDAComponents(
        seeding=RandomInit(),
        selection=TruncationSelection(ratio=selection_ratio),
        learning=learner,
        sampling=sampler,
        stop_condition=MaxGenerations(n_gen),
        replacement=RestrictedTournamentReplacement(window_size=window_size),
    )

    return EDA(pop_size, n_vars, fitness_func, cardinality, components,
               random_seed=random_seed)


def run_jt_eda(
    algorithm: str,
    problem,
    seed: int = 1,
    eval_limit: int = 100000,
    pop_size: Optional[int] = None,
    n_gen: int = 200,
    k: int = 8,
    mpc: bool = False,
    weighting: str = "proportional",
) -> Dict[str, Any]:
    """Run a single JT EDA on a P3BenchmarkProblem and return result dict."""
    n_vars = problem.length
    evaluator = problem.eval_fn

    if pop_size is not None:
        sizes = [pop_size]
    else:
        sizes = list(DEFAULT_POP_SIZES)

    best_result = None

    for ps in sizes:
        eda = build_jt_eda(
            algorithm=algorithm,
            n_vars=n_vars,
            fitness_func=evaluator,
            pop_size=ps,
            n_gen=n_gen,
            k=k,
            mpc=mpc,
            random_seed=seed,
        )
        eda.selection_weighting = weighting

        t0 = time.perf_counter()
        stats, _cache = eda.run()
        elapsed = time.perf_counter() - t0

        evals_used = getattr(eda, "n_evaluations", ps * n_gen)
        best_fit = float(stats.best_fitness_overall)
        success = bool(best_fit >= (1.0 - 1e-6))

        result = {
            "solver": algorithm,
            "problem": problem.name,
            "length": n_vars,
            "seed": seed,
            "eval_limit": eval_limit,
            "pop_size": ps,
            "k": k,
            "mpc": mpc,
            "n_gen": n_gen,
            "evaluations": evals_used,
            "best_fitness": best_fit,
            "generation_found": int(stats.generation_found),
            "success": success,
            "elapsed_seconds": round(elapsed, 4),
        }

        if best_result is None or best_fit > best_result["best_fitness"]:
            best_result = result

        if success:
            break

        if evals_used >= eval_limit:
            break

    return best_result


def main():
    if len(sys.argv) < 7:
        print("Usage: python3 scripts/run_jt_eda_comparison.py "
              "<problem> <dim> <algorithm> <seed> <eval_limit> <out_dir> "
              "[pop_size] [mpc] [k] [weighting]")
        sys.exit(1)

    problem_name = sys.argv[1]
    dim = int(sys.argv[2])
    algorithm = sys.argv[3].strip().lower()
    seed = int(sys.argv[4])
    eval_limit = int(sys.argv[5])
    out_dir = sys.argv[6]

    pop_arg = sys.argv[7] if len(sys.argv) > 7 else "auto"
    mpc_arg = sys.argv[8] if len(sys.argv) > 8 else "0"
    k_arg = sys.argv[9] if len(sys.argv) > 9 else "8"
    weighting_arg = sys.argv[10] if len(sys.argv) > 10 else "proportional"

    pop_size = None if pop_arg.lower() in ("auto", "none", "", "-1") else int(pop_arg)
    use_mpc = mpc_arg in ("1", "true", "True", "yes")
    k = int(k_arg)
    weighting = weighting_arg.strip().lower()

    if algorithm not in ALL_JT_ALGORITHMS:
        print(f"Unknown JT algorithm '{algorithm}'. Available: {ALL_JT_ALGORITHMS}")
        sys.exit(1)

    os.makedirs(out_dir, exist_ok=True)

    pop_tag = "auto" if pop_size is None else f"p{pop_size}"
    mpc_tag = "mpc1" if use_mpc else "mpc0"
    output_filename = (f"res_{problem_name}_d{dim}_{algorithm}_s{seed}_b{eval_limit}"
                       f"_{pop_tag}_{mpc_tag}_k{k}_w{weighting}.json")
    output_path = os.path.join(out_dir, output_filename)

    if os.path.exists(output_path):
        print(f"[SKIP] Result already exists: {output_path}")
        return

    print(f"=== Starting JT EDA Run ===")
    print(f"  Problem    : {problem_name} (dim={dim})")
    print(f"  Algorithm  : {algorithm}")
    print(f"  Seed       : {seed}")
    print(f"  Budget     : {eval_limit}")
    print(f"  Pop size   : {pop_tag}")
    print(f"  MPC        : {use_mpc}")
    print(f"  k (tw)     : {k}")
    print(f"  Weighting  : {weighting}")
    print(f"  Output     : {output_path}")

    # Create problem instance (offset MAX3SAT seed to avoid RNG collision)
    prob_seed = seed + 10000 if problem_name.upper() in ("MAX3SAT", "MAXSAT", "SAT") else seed
    prob = get_p3_problem(
        name=problem_name,
        length=dim,
        seed=prob_seed,
    )

    result = run_jt_eda(
        algorithm=algorithm,
        problem=prob,
        seed=seed,
        eval_limit=eval_limit,
        pop_size=pop_size,
        k=k,
        mpc=use_mpc,
        weighting=weighting,
    )

    result["raw_problem"] = problem_name
    result["pop_arg"] = pop_tag
    result["mpc_arg"] = mpc_tag
    result["k_arg"] = k
    result["weighting"] = weighting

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
