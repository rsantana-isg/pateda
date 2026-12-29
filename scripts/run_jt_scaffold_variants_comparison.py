#!/usr/bin/env python3
"""
Benchmark and Comparison Runner for the 15 JT Scaffold Adaptive Variants.

Compares:
1.  jt_scaffold_direct       (Baseline: raw MI, dense k-tree scaffold)
2.  jt_scaffold_sparse_gtest (G-test statistical independence pruning)
3.  jt_scaffold_accumbp      (Accumulated bivariate probability tensor, EMA alpha=0.5)
4.  jt_scaffold_accumbp_gtest(AccumBP + G-test statistical pruning)
5.  jt_scaffold_nmi          (Normalized Mutual Information scaffold)
6.  jt_scaffold_nmi_gtest    (NMI scaffold + G-test statistical pruning)
7.  jt_scaffold_lt           (Linkage Tree UPGMA hierarchical clustering)
8.  jt_scaffold_flt          (Filtered Linkage Tree with significance cutoff)
9.  jt_scaffold_active_probe (Targeted candidate-edge active perturbation probing)
10. jt_scaffold_active_probe_dyn (Dynamic on-demand active probing with cache)
11. jt_scaffold_accumbp_probe(AccumBP + active probe confirmation)
12. jt_scaffold_diag_clean   (Diagnostic 1-bit local ascent signal booster)
13. jt_scaffold_epoch        (Epoch-based E=5 structure stabilization)
14. jt_scaffold_mpc_feedback (MPC quality-feedback adaptive refresh)
15. jt_scaffold_mpc_probe    (MPC-centered active perturbation probing)

Alongside Reference Baselines:
- jt_scaffold_direct_known_r (Scaffold with known a priori structure)
- jt_vid                     (Exhaustive Variable Interaction Detection)

Usage:
    python3 scripts/run_jt_scaffold_variants_comparison.py \\
        --problem Trap5 --dim 20 --algorithms jt_scaffold_direct,jt_scaffold_accumbp_gtest \\
        --seeds 1,2,3,4,5 --eval-limit 100000 --out-dir results/scaffold_variants
"""

import sys
import os
import json
import time
import argparse
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts.p3_benchmark_problems import get_p3_problem, P3BenchmarkProblem
from pateda import (
    JT_Scaffold_Direct,
    JT_Scaffold_Sparse_GTest,
    JT_Scaffold_AccumBP,
    JT_Scaffold_AccumBP_GTest,
    JT_Scaffold_NMI,
    JT_Scaffold_NMI_GTest,
    JT_Scaffold_LT,
    JT_Scaffold_FLT,
    JT_Scaffold_Active_Probe,
    JT_Scaffold_Active_Probe_Dyn,
    JT_Scaffold_AccumBP_Probe,
    JT_Scaffold_Diag_Clean,
    JT_Scaffold_Epoch,
    JT_Scaffold_MPC_Feedback,
    JT_Scaffold_MPC_Probe,
    JT_Scaffold_AccumNMI_GTest,
    JT_Scaffold_MPC_Clique_GOM,
    JT_Scaffold_MPC_Diagnosed_AccumBP,
    JT_Scaffold_Omnibus,
)
from pateda.stop_conditions.composite import CompositeStop
from pateda.stop_conditions.max_evaluations import MaxEvaluations
from pateda.stop_conditions.max_generations import MaxGenerations

SCAFFOLD_VARIANTS = {
    "jt_scaffold_direct":         JT_Scaffold_Direct,
    "jt_scaffold_sparse_gtest":   JT_Scaffold_Sparse_GTest,
    "jt_scaffold_accumbp":        JT_Scaffold_AccumBP,
    "jt_scaffold_accumbp_gtest":  JT_Scaffold_AccumBP_GTest,
    "jt_scaffold_nmi":            JT_Scaffold_NMI,
    "jt_scaffold_nmi_gtest":      JT_Scaffold_NMI_GTest,
    "jt_scaffold_lt":             JT_Scaffold_LT,
    "jt_scaffold_flt":            JT_Scaffold_FLT,
    "jt_scaffold_active_probe":   JT_Scaffold_Active_Probe,
    "jt_scaffold_active_probe_dyn": JT_Scaffold_Active_Probe_Dyn,
    "jt_scaffold_accumbp_probe":  JT_Scaffold_AccumBP_Probe,
    "jt_scaffold_diag_clean":     JT_Scaffold_Diag_Clean,
    "jt_scaffold_epoch":          JT_Scaffold_Epoch,
    "jt_scaffold_mpc_feedback":   JT_Scaffold_MPC_Feedback,
    "jt_scaffold_mpc_probe":      JT_Scaffold_MPC_Probe,
    "jt_scaffold_accumnmi_gtest": JT_Scaffold_AccumNMI_GTest,
    "jt_scaffold_mpc_clique_gom": JT_Scaffold_MPC_Clique_GOM,
    "jt_scaffold_mpc_diagnosed_accumbp": JT_Scaffold_MPC_Diagnosed_AccumBP,
    "jt_scaffold_omnibus":        JT_Scaffold_Omnibus,
}

ALL_VARIANTS = list(SCAFFOLD_VARIANTS.keys())

DEFAULT_POP_SIZES = [50, 100, 200, 500, 1000, 2000]


def run_single_scaffold_experiment(
    algorithm: str,
    problem_name: str,
    dim: int,
    seed: int = 1,
    eval_limit: int = 100000,
    pop_size: Optional[int] = None,
    n_gen: int = 200,
    clique_size: int = 4,
    n_cliques: int = 1,
    mpc: bool = True,
    weighting: str = "proportional",
    use_known_r: bool = False,
) -> Dict[str, Any]:
    """Run one configuration of a scaffold variant and evaluate performance and structure."""
    prob = get_p3_problem(problem_name, dim)
    n_vars = prob.length
    evaluator = prob.eval_fn
    interaction_matrix = prob.interaction_matrix if use_known_r else None
    gt_r = prob.interaction_matrix

    algo_key = algorithm.strip().lower()
    if algo_key not in SCAFFOLD_VARIANTS:
        raise ValueError(f"Unknown scaffold variant: {algo_key}")
    cls = SCAFFOLD_VARIANTS[algo_key]

    sizes = [pop_size] if pop_size is not None else list(DEFAULT_POP_SIZES)
    total_evals_consumed = 0
    best_overall_fitness = -float("inf")
    best_result: Optional[Dict[str, Any]] = None
    all_runs_summary: List[Dict[str, Any]] = []

    last_structure: Optional[np.ndarray] = None
    probe_evals_total = 0

    for ps in sizes:
        remaining_budget = eval_limit - total_evals_consumed
        if remaining_budget <= 0:
            break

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

        eda._eda.components.stop_condition = CompositeStop(
            [MaxGenerations(effective_n_gen), MaxEvaluations(remaining_budget)],
            mode="any",
        )

        t0 = time.perf_counter()
        stats, _ = eda.run(verbose=False)
        elapsed = time.perf_counter() - t0

        evals_used = eda.n_evaluations
        total_evals_consumed += evals_used

        best_fit = float(stats.best_fitness_overall) if stats.best_fitness_overall is not None else 0.0
        gen_found = int(stats.generation_found) if stats.generation_found is not None else 0
        success = bool(best_fit >= (1.0 - 1e-6))

        # Check model structure and probe evaluations
        learner = getattr(eda._eda.components, "learning", None)
        struct_candidate = None
        if hasattr(eda._eda, "model") and hasattr(eda._eda.model, "structure") and eda._eda.model.structure is not None:
            struct_candidate = eda._eda.model.structure
        elif hasattr(learner, "_last_structure") and learner._last_structure is not None:
            struct_candidate = learner._last_structure

        if struct_candidate is not None:
            if struct_candidate.sum() > 0 or last_structure is None:
                last_structure = struct_candidate
        if (last_structure is None or last_structure.sum() == 0) and hasattr(learner, "_active_structure") and learner._active_structure is not None:
            last_structure = learner._active_structure
        if hasattr(learner, "probe_tracker") and learner.probe_tracker is not None:
            probe_evals_total += learner.probe_tracker.eval_count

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

        if success:
            break

    # Structural accuracy evaluation against ground truth interaction matrix
    tp = 0
    fp = 0
    fn = 0
    true_edges = 0
    model_edges = 0
    precision = 0.0
    recall = 0.0

    if gt_r is not None and last_structure is not None:
        gt_sym = (np.asarray(gt_r) != 0).astype(int)
        np.fill_diagonal(gt_sym, 0)
        gt_sym = ((gt_sym + gt_sym.T) > 0).astype(int)
        true_edges = int(np.sum(np.triu(gt_sym, k=1)))

        learned_sym = ((last_structure + last_structure.T) > 0).astype(int)
        np.fill_diagonal(learned_sym, 0)
        model_edges = int(np.sum(np.triu(learned_sym, k=1)))

        triu_gt = np.triu(gt_sym, k=1)
        triu_m = np.triu(learned_sym, k=1)
        tp = int(np.sum((triu_m == 1) & (triu_gt == 1)))
        fp = int(np.sum((triu_m == 1) & (triu_gt == 0)))
        fn = int(np.sum((triu_m == 0) & (triu_gt == 1)))

        if (tp + fp) > 0:
            precision = round(float(tp / (tp + fp)), 4)
        if true_edges > 0:
            recall = round(float(tp / true_edges), 4)

    best_result = {
        "solver": algo_key,
        "problem": prob.name,
        "length": n_vars,
        "seed": seed,
        "eval_limit": eval_limit,
        "pop_size": sizes[0] if sizes else 0,
        "clique_size": clique_size,
        "n_cliques": n_cliques,
        "mpc": mpc,
        "weighting": weighting,
        "evaluations": total_evals_consumed,
        "probe_evaluations": probe_evals_total,
        "best_fitness": best_overall_fitness,
        "generation_found": all_runs_summary[-1]["generation_found"] if all_runs_summary else 0,
        "success": bool(best_overall_fitness >= (1.0 - 1e-6)),
        "true_edges": true_edges,
        "model_edges": model_edges,
        "tp_edges": tp,
        "fp_edges": fp,
        "precision": precision,
        "recall": recall,
        "elapsed_seconds": round(sum(r["elapsed_seconds"] for r in all_runs_summary), 4),
        "runs_detail": all_runs_summary,
    }
    return best_result


def run_benchmark_suite(
    problems: List[Tuple[str, int]],
    algorithms: List[str],
    seeds: List[int],
    eval_limit: int = 100000,
    clique_size: int = 4,
    n_cliques: int = 1,
    pop_size: Optional[int] = None,
    out_dir: str = "results/scaffold_variants_comparison",
    max_workers: int = 16,
) -> pd.DataFrame:
    """Run parallel benchmark comparisons across problems, dimensions, algorithms, and seeds."""
    os.makedirs(out_dir, exist_ok=True)
    tasks = []

    for prob_name, dim in problems:
        for algo in algorithms:
            for s in seeds:
                tasks.append((algo, prob_name, dim, s, eval_limit, pop_size, 200, clique_size, n_cliques, True, "proportional", False))

    print(f"Launching {len(tasks)} benchmark experiments across {max_workers} CPU workers...")
    results = []

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(run_single_scaffold_experiment, *t): t for t in tasks
        }
        done_count = 0
        for future in as_completed(future_map):
            task_info = future_map[future]
            try:
                res = future.result()
                results.append(res)
                # Save individual JSON
                fname = f"res_{res['problem']}_d{res['length']}_{res['solver']}_s{res['seed']}.json"
                with open(os.path.join(out_dir, fname), "w") as f:
                    json.dump(res, f, indent=2)
            except Exception as e:
                print(f"Error on {task_info[0]} {task_info[1]}_d{task_info[2]} seed={task_info[3]}: {e}")
            done_count += 1
            if done_count % 10 == 0 or done_count == len(tasks):
                print(f"[{done_count}/{len(tasks)}] experiments finished.")

    df = pd.DataFrame(results)
    csv_path = os.path.join(out_dir, "scaffold_variants_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nAll experiments complete. Results saved to {csv_path}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="JT Scaffold Variants Comparison Benchmark")
    parser.add_argument("--problem", type=str, default="Trap5", help="Problem name (e.g. Trap5, StepTrap7, Ising, HIFF)")
    parser.add_argument("--dim", type=int, default=20, help="Problem dimension")
    parser.add_argument("--algorithms", type=str, default="all", help="Comma-separated algorithms or 'all'")
    parser.add_argument("--seeds", type=str, default="1,2,3,4,5", help="Comma-separated random seeds")
    parser.add_argument("--eval-limit", type=int, default=100000, help="Evaluation limit cap")
    parser.add_argument("--pop-size", type=str, default="auto", help="Population size ('auto' or integer)")
    parser.add_argument("--clique-size", type=int, default=4, help="Treewidth k / clique size")
    parser.add_argument("--n-cliques", type=int, default=1, help="Number of cliques for partial sampling")
    parser.add_argument("--out-dir", type=str, default="results/scaffold_variants_comparison")
    parser.add_argument("--workers", type=int, default=16, help="Parallel worker threads")

    args = parser.parse_args()

    algos = ALL_VARIANTS if args.algorithms.lower() == "all" else [a.strip() for a in args.algorithms.split(",")]
    seed_list = [int(s.strip()) for s in args.seeds.split(",")]
    p_size = None if args.pop_size.lower() == "auto" else int(args.pop_size)

    run_benchmark_suite(
        problems=[(args.problem, args.dim)],
        algorithms=algos,
        seeds=seed_list,
        eval_limit=args.eval_limit,
        clique_size=args.clique_size,
        n_cliques=args.n_cliques,
        pop_size=p_size,
        out_dir=args.out_dir,
        max_workers=args.workers,
    )
