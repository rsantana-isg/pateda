#!/usr/bin/env python3
"""
Experiment runner for Structured JT-family EDA comparison using an a priori interaction matrix
and partial sampling with ParentOffspringReplacement, inverse-entropy clique selection,
and forbid_current=True.

For each problem instance, the interaction matrix is computed as follows:
- Trap5: Only pairs of variables that belong to the same block or subfunction of size 5 interact.
- StepTrap7: Only pairs of variables that belong to the same block of size 7 interact.
- HIFF: Interacting variables are those that belong to the same block in the highest sub-level
        of the hierarchy (two blocks of size n/2).
- Ising: Neighbors in the 2D toroidal grid interact.
- MAXSAT: Two variables interact if they appear together in more than one clause.

Mutual information is learned only for pairs of variables that are 1 in the interaction matrix.
Other pairs have mutual information 0 and are not considered for dependencies in the BN.

Usage:
    python3 scripts/run_jt_partial_structured_p3.py \
        <problem> <dim> <algorithm> <seed> <eval_limit> <out_dir> \
        [pop_size] [mpc] [clique_size] [n_cliques] [weighting] [fihc]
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
    JT_VID,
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
    # Also support _r aliases
    "jt_ebna_k2_r":         JT_EBNA_K2,
    "jt_ebna_bic_r":        JT_EBNA_BIC,
    "jt_boa_r":             JT_BOA,
    "jt_lfda_r":            JT_LFDA,
    "jt_sartre_r":          JT_SARTRE,
    "jt_a1_dt_r":           JT_A1_dt,
    "jt_a2_dg_r":           JT_A2_dg,
    "jt_a3_fast_r":         JT_A3_fast,
    "jt_a4_mdl_r":          JT_A4_mdl,
    "jt_a5_ndg_r":          JT_A5_ndg,
    "jt_scaffold_direct_r": JT_scaffold_direct,
    # VID-based algorithms (structure learned via perturbation probing)
    "jt_vid":              JT_VID,
    "jt_dsmga":            JT_VID,
    "jt_probe":            JT_VID,
    "jt_dsm":              JT_VID,
}

_VID_ALGORITHMS = {"jt_vid", "jt_dsmga", "jt_probe", "jt_dsm"}

ALL_JT_ALGORITHMS = sorted(list(ALGORITHMS.keys()))

DEFAULT_POP_SIZES = [50, 100, 200, 500, 1000, 2000, 5000]


def run_jt_partial_structured_experiment(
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
    Run the Structured JT EDA on a benchmark problem using:
    - problem.interaction_matrix (prior problem structure)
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
    interaction_matrix = problem.interaction_matrix
    if interaction_matrix is None:
        raise ValueError(f"Problem {problem.name} has no interaction_matrix defined!")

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
            interaction_matrix=interaction_matrix,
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
        stats, _ = eda.run(verbose=False)
        elapsed = time.perf_counter() - t0

        evals_used = eda.n_evaluations
        total_evals_consumed += evals_used

        best_fit = float(stats.best_fitness_overall)
        gen_found = int(stats.generation_found)
        success = bool(best_fit >= (1.0 - 1e-6))

        run_record = {
            "pop_size": ps,
            "generations": len(stats.best_fitness),
            "generation_found": gen_found,
            "evaluations": evals_used,
            "best_fitness": best_fit,
            "success": success,
            "elapsed_seconds": round(elapsed, 4),
        }
        all_runs_summary.append(run_record)

        if best_fit > best_overall_fitness:
            best_overall_fitness = best_fit
            best_result = {
                "solver": algo_key,
                "problem": problem.name,
                "length": n_vars,
                "seed": seed,
                "eval_limit": eval_limit,
                "pop_size": ps,
                "clique_size": clique_size,
                "n_cliques": n_cliques,
                "mpc": mpc,
                "weighting": weighting,
                "replacement": "parent_offspring",
                "clique_selection": "inverse_entropy",
                "forbid_current": True,
                "structured": True,
                "n_interacting_pairs": int(np.sum(np.triu(interaction_matrix, k=1) != 0)),
                "evaluations": total_evals_consumed,
                "best_fitness": best_fit,
                "generation_found": gen_found,
                "success": success,
                "elapsed_seconds": round(sum(r["elapsed_seconds"] for r in all_runs_summary), 4),
                "runs_detail": all_runs_summary,
            }

        # If problem was solved to global optimum, stop sizing search
        if success:
            break

    if best_result is None:
        best_result = {
            "solver": algo_key,
            "problem": problem.name,
            "length": n_vars,
            "seed": seed,
            "eval_limit": eval_limit,
            "pop_size": sizes[0],
            "clique_size": clique_size,
            "n_cliques": n_cliques,
            "mpc": mpc,
            "weighting": weighting,
            "replacement": "parent_offspring",
            "clique_selection": "inverse_entropy",
            "forbid_current": True,
            "structured": True,
            "n_interacting_pairs": int(np.sum(np.triu(interaction_matrix, k=1) != 0)),
            "evaluations": total_evals_consumed,
            "best_fitness": 0.0,
            "generation_found": 0,
            "success": False,
            "elapsed_seconds": 0.0,
            "runs_detail": all_runs_summary,
        }

    return best_result


def run_jt_vid_experiment(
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
    n_baselines: int = 1,
    use_fihc: bool = False,
) -> Dict[str, Any]:
    """Run a JT_VID experiment: perturbation probe + fixed-scaffold EDA.

    The VID probe runs once; the remaining budget goes to EDA optimisation
    with pop-size doubling (each pop-size run reuses the same scaffold).
    """
    from pateda.learning.variable_interaction import detect_variable_interactions
    from pateda.learning.bounded_bn import build_mi_ktree
    from pateda.learning.fixed_scaffold import LearnFixedScaffoldBN
    from pateda.seeding.seed_thispop import SeedThisPop
    from pateda.sampling.partial import (
        SamplePartialJT, SampleInvEntropyCliquePartial, SampleEntropyCliquePartial,
    )
    from pateda.sampling.bounded_bn_mpc import SampleBNWithMPC
    from pateda.selection.truncation import TruncationSelection
    from pateda.replacement.niching import ParentOffspringReplacement
    from pateda.stop_conditions.max_generations import MaxGenerations
    from pateda.core.components import EDAComponents
    from pateda.core.eda import EDA

    n_vars = problem.length
    evaluator = problem.eval_fn
    algo_key = algorithm.strip().lower()
    rng = np.random.default_rng(seed)

    # --- Phase 1: VID probe (runs once) ---
    vid_result = detect_variable_interactions(
        evaluator, n_vars, rng=rng, n_baselines=n_baselines, eval_budget=eval_limit,
    )
    vid_evals = vid_result["eval_count"]
    total_evals_consumed = vid_evals
    R = vid_result["R"]
    n_interact = int(np.sum(np.triu(vid_result["adjacency"], k=1)))

    if not vid_result["complete"]:
        return {
            "solver": algo_key, "problem": problem.name, "length": n_vars,
            "seed": seed, "eval_limit": eval_limit, "pop_size": 0,
            "clique_size": clique_size, "n_cliques": n_cliques, "mpc": mpc,
            "weighting": weighting, "n_baselines": n_baselines,
            "replacement": "parent_offspring", "clique_selection": "inverse_entropy",
            "forbid_current": True, "structured": False, "vid_learned": False,
            "vid_evaluations": vid_evals, "n_interacting_pairs": n_interact,
            "evaluations": vid_evals,
            "best_fitness": vid_result["best_fitness"],
            "generation_found": 0, "success": False,
            "elapsed_seconds": 0.0, "runs_detail": [],
        }

    # --- Build scaffold from R (once) ---
    ktree, order, candidate_parents = build_mi_ktree(R, clique_size)
    adj = np.zeros((n_vars, n_vars), dtype=int)
    for v in range(n_vars):
        for pa in candidate_parents[v]:
            if vid_result["adjacency"][pa, v] != 0:
                adj[pa, v] = 1

    learner = LearnFixedScaffoldBN(
        adjacency=adj, order=order, ktree=ktree, k=clique_size, alpha=1.0,
    )

    probe_solutions = vid_result["all_solutions"]
    probe_fitness = vid_result["all_fitness"]

    # --- Phase 2: EDA with pop-size doubling (reuses scaffold) ---
    if pop_size is not None:
        sizes = [pop_size]
    else:
        sizes = list(DEFAULT_POP_SIZES)

    best_overall_fitness = vid_result["best_fitness"]
    best_result: Optional[Dict[str, Any]] = None
    all_runs_summary: List[Dict[str, Any]] = []

    for ps in sizes:
        remaining_budget = eval_limit - total_evals_consumed
        if remaining_budget <= 0:
            break

        effective_n_gen = min(n_gen, max(5, int(remaining_budget // ps) + 1))

        # Seed the initial population from probe solutions (best ps)
        if len(probe_fitness) >= ps:
            top_idx = np.argsort(probe_fitness)[-ps:]
            init_pop = probe_solutions[top_idx]
        else:
            n_extra = ps - len(probe_fitness)
            extra_pop = rng.integers(0, 2, size=(n_extra, n_vars)).astype(int)
            init_pop = np.vstack([probe_solutions, extra_pop]) if len(probe_solutions) > 0 else extra_pop

        # Set up sampler
        k_blocks = max(1, int(n_cliques))
        sampler = SampleInvEntropyCliquePartial(
            n_samples=ps, k=k_blocks, forbid_current=True,
        )
        if mpc:
            sampler = SampleBNWithMPC(base_sampler=sampler, n_samples=ps)

        stop = CompositeStop(
            [MaxGenerations(effective_n_gen), MaxEvaluations(remaining_budget)],
            mode="any",
        )
        seeder = SeedThisPop()
        components = EDAComponents(
            seeding=seeder,
            seeding_params={"initial_population": init_pop},
            selection=TruncationSelection(ratio=0.5),
            learning=learner,
            sampling=sampler,
            stop_condition=stop,
            replacement=ParentOffspringReplacement(window_size=1),
        )
        if use_fihc:
            from pateda.local_optimization.random_restart_hc import RandomRestartLocalOpt
            components.local_opt = RandomRestartLocalOpt(restarts=0, per_solution_budget=n_vars)

        eda = EDA(
            pop_size=ps, n_vars=n_vars, fitness_func=evaluator,
            cardinality=np.full(n_vars, 2), components=components,
            random_seed=seed, selection_weighting=weighting,
        )

        t0 = time.perf_counter()
        stats, _ = eda.run(verbose=False)
        elapsed = time.perf_counter() - t0

        evals_used = eda.n_evaluations
        total_evals_consumed += evals_used

        best_fit = float(stats.best_fitness_overall) if stats.best_fitness_overall is not None else 0.0
        gen_found = int(stats.generation_found) if stats.generation_found is not None else 0
        success = bool(best_fit >= (1.0 - 1e-6))

        run_record = {
            "pop_size": ps,
            "generations": len(stats.best_fitness) if stats.best_fitness else 0,
            "generation_found": gen_found,
            "evaluations": evals_used,
            "best_fitness": best_fit,
            "success": success,
            "elapsed_seconds": round(elapsed, 4),
        }
        all_runs_summary.append(run_record)

        if best_fit > best_overall_fitness:
            best_overall_fitness = best_fit
            best_result = {
                "solver": algo_key,
                "problem": problem.name,
                "length": n_vars,
                "seed": seed,
                "eval_limit": eval_limit,
                "pop_size": ps,
                "clique_size": clique_size,
                "n_cliques": n_cliques,
                "mpc": mpc,
                "weighting": weighting,
                "n_baselines": n_baselines,
                "replacement": "parent_offspring",
                "clique_selection": "inverse_entropy",
                "forbid_current": True,
                "structured": False,
                "vid_learned": True,
                "vid_evaluations": vid_evals,
                "n_interacting_pairs": n_interact,
                "evaluations": total_evals_consumed,
                "best_fitness": best_fit,
                "generation_found": gen_found,
                "success": success,
                "elapsed_seconds": round(sum(r["elapsed_seconds"] for r in all_runs_summary), 4),
                "runs_detail": all_runs_summary,
            }

        if success:
            break

    if best_result is None:
        best_result = {
            "solver": algo_key,
            "problem": problem.name,
            "length": n_vars,
            "seed": seed,
            "eval_limit": eval_limit,
            "pop_size": sizes[0] if sizes else 0,
            "clique_size": clique_size,
            "n_cliques": n_cliques,
            "mpc": mpc,
            "weighting": weighting,
            "n_baselines": n_baselines,
            "replacement": "parent_offspring",
            "clique_selection": "inverse_entropy",
            "forbid_current": True,
            "structured": False,
            "vid_learned": True,
            "vid_evaluations": vid_evals,
            "n_interacting_pairs": n_interact,
            "evaluations": total_evals_consumed,
            "best_fitness": best_overall_fitness,
            "generation_found": 0,
            "success": False,
            "elapsed_seconds": round(sum(r["elapsed_seconds"] for r in all_runs_summary), 4),
            "runs_detail": all_runs_summary,
        }

    return best_result


def main():
    if len(sys.argv) < 7:
        print(__doc__)
        sys.exit(1)

    problem_name = sys.argv[1]
    dim = int(sys.argv[2])
    algorithm = sys.argv[3]
    seed = int(sys.argv[4])
    eval_limit = int(sys.argv[5])
    out_dir = sys.argv[6]

    pop_size_arg = sys.argv[7] if len(sys.argv) > 7 else "auto"
    if pop_size_arg.lower() in ("auto", "none", "doubling"):
        pop_size = None
        pop_tag = "auto"
    else:
        pop_size = int(pop_size_arg)
        pop_tag = f"p{pop_size}"

    mpc_arg = sys.argv[8] if len(sys.argv) > 8 else "1"
    mpc = (mpc_arg in ("1", "true", "True"))
    mpc_tag = "mpc1" if mpc else "mpc0"

    clique_size_arg = sys.argv[9] if len(sys.argv) > 9 else "4"
    clique_size = int(clique_size_arg)

    n_cliques_arg = sys.argv[10] if len(sys.argv) > 10 else "1"
    n_cliques = int(n_cliques_arg)

    weighting_arg = sys.argv[11] if len(sys.argv) > 11 else "proportional"
    weighting = weighting_arg.strip().lower()

    fihc_arg = sys.argv[12] if len(sys.argv) > 12 else "0"
    use_fihc = fihc_arg in ("1", "true", "True")
    fihc_tag = "fihc1" if use_fihc else "fihc0"

    algo_lower = algorithm.strip().lower()

    os.makedirs(out_dir, exist_ok=True)
    out_filename = (
        f"res_{problem_name}_d{dim}_{algorithm}_s{seed}_b{eval_limit}_"
        f"{pop_tag}_{mpc_tag}_k{clique_size}_c{n_cliques}_{fihc_tag}_w{weighting}.json"
    )
    out_path = os.path.join(out_dir, out_filename)

    if os.path.exists(out_path):
        print(f"[SKIP] Result already exists: {out_path}")
        return

    prob_seed = seed + 10000 if problem_name.upper() in ("MAX3SAT", "MAXSAT", "SAT") else seed
    problem = get_p3_problem(problem_name, length=dim, seed=prob_seed)

    print(
        f"[Structured JT-EDA] prob={problem_name} dim={dim} algo={algorithm} seed={seed} "
        f"limit={eval_limit} pop={pop_tag} mpc={mpc} k={clique_size} c={n_cliques} "
        f"weighting={weighting} fihc={use_fihc}"
    )

    t0 = time.time()
    if algo_lower in _VID_ALGORITHMS:
        result = run_jt_vid_experiment(
            algorithm=algorithm,
            problem=problem,
            seed=seed,
            eval_limit=eval_limit,
            pop_size=pop_size,
            clique_size=clique_size,
            n_cliques=n_cliques,
            mpc=mpc,
            weighting=weighting,
            use_fihc=use_fihc,
        )
    else:
        result = run_jt_partial_structured_experiment(
            algorithm=algorithm,
            problem=problem,
            seed=seed,
            eval_limit=eval_limit,
            pop_size=pop_size,
            clique_size=clique_size,
            n_cliques=n_cliques,
            mpc=mpc,
            weighting=weighting,
            use_fihc=use_fihc,
        )
    wall_clock = time.time() - t0

    result["raw_problem"] = problem_name
    result["pop_arg"] = pop_tag
    result["mpc_arg"] = mpc_tag
    result["clique_size_arg"] = clique_size
    result["n_cliques_arg"] = n_cliques
    result["weighting_arg"] = weighting
    result["fihc_arg"] = fihc_tag
    result["use_fihc"] = use_fihc

    with tempfile.NamedTemporaryFile("w", dir=out_dir, delete=False) as tf:
        json.dump(result, tf, indent=2)
        temp_name = tf.name
    os.replace(temp_name, out_path)

    succ_str = "SUCCESS" if result["success"] else "FAIL"
    print(
        f"[Done] {succ_str} in {result['evaluations']} evals, "
        f"best_f={result['best_fitness']:.5f}, wall={wall_clock:.2f}s -> {out_path}"
    )


if __name__ == "__main__":
    main()
