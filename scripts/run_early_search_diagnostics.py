#!/usr/bin/env python3
"""
Evaluate early-search dynamics (initial 5 generations) across 42 combinations of
model-learning and sampling algorithms on PBO functions (Option C with PIPE2).

Configurations:
- 14 Learners:
    Screeners (graph & ktree): scr_rand_graph, scr_rand_ktree,
                              scr_gtest_graph, scr_gtest_ktree,
                              scr_minlink_graph, scr_minlink_ktree
    Overlapping AP (graph & ktree): scr_apsoft_graph, scr_apsoft_ktree,
                                   scr_apmargin_graph, scr_apmargin_ktree,
                                   scr_apknn_graph, scr_apknn_ktree
    Controls: direct, sparse_gtest
- 3 Samplers:
    full (100% full model draws, rho=1.0)
    part (100% partial model draws, rho=0.0)
    hyb  (50% partial / 50% full model draws, rho=0.5)
- 6 Functions: f2, f7, f10, f17, f18, f24 (n=64, N=10n=640)
- 5 Seeds: 1, 2, 3, 4, 5
Total: 14 x 3 x 6 x 5 = 1,260 runs.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from scipy import stats
import ioh

# Ensure package imports work
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "src"))

from pateda.algorithms.jts import build_jts
from pateda.inference.model_logprob import model_logprob
from pateda.sampling.bounded_bn_mpc import mpc_from_bn
from pateda.selection.weighting import compute_selection_probabilities
from slurm.launch_pbo_jts_accum_experiments import PIPE2, SCR, CONTROLS


OUT_DIR = os.path.join(_REPO, "results", "early_search_diagnostics")
os.makedirs(OUT_DIR, exist_ok=True)

FUNCTIONS = [
    (2, "LeadingOnes"),
    (7, "OneMaxEpistasis"),
    (10, "OneMaxRuggedness3"),
    (17, "LeadingOnesRuggedness3"),
    (18, "LABS"),
    (24, "ConcatenatedTrap")
]
LEARNERS = SCR + CONTROLS
SAMPLERS = ["full", "part", "hyb"]
SEEDS = [1, 2, 3, 4, 5]
DIM = 64
POP_SIZE = 640


def run_single_cell(fid: int, fname: str, learner: str, sampler: str, seed: int) -> List[Dict[str, Any]]:
    """Execute a single 5-generation run and return metric records for each generation."""
    problem = ioh.get_problem(fid, instance=1, dimension=DIM, problem_class=ioh.ProblemClass.PBO)
    card = np.full(DIM, 2, dtype=int)
    seen_solutions = set()

    def fitness_wrapper(x):
        tup = tuple(int(v) for v in np.asarray(x).ravel())
        seen_solutions.add(tup)
        return float(problem(x))

    # Construct tag matching PIPE2
    kw = {}
    if sampler == "full":
        kw["sampler"] = "full"
        kw["rho"] = 1.0
    elif sampler == "part":
        kw["sampler"] = "part"
        kw["rho"] = 0.0
    else:
        kw["sampler"] = "hyb"
        kw["rho"] = 0.5
    tag = PIPE2(learner, **kw)

    # Build JTS EDA
    eda_wrapper = build_jts(tag, n_vars=DIM, fitness_func=fitness_wrapper,
                            pop_size=POP_SIZE, n_gen=5, seed=seed)
    eda = eda_wrapper._eda

    # Generation 0: Seeding
    eda.generation = 0
    eda.population = eda.components.seeding.seed(
        eda.n_vars, eda.pop_size, eda.cardinality, rng=eda.rng,
        fitness_func=fitness_wrapper, **eda.components.seeding_params
    )
    if hasattr(eda.components.seeding, "pop_fitness") and eda.components.seeding.pop_fitness is not None:
        eda.fitness = np.asarray(eda.components.seeding.pop_fitness, dtype=float).reshape(-1, 1)
        eda.components.seeding.pop_fitness = None
    else:
        eda.fitness = np.array([fitness_wrapper(sol) for sol in eda.population]).reshape(-1, 1)

    f_init = eda.fitness.ravel()
    sigma_f0 = float(np.std(f_init))
    if sigma_f0 < 1e-12:
        sigma_f0 = 1.0

    # Family & representation categorization
    if learner in CONTROLS:
        family = "control"
        form = "ktree"
    else:
        parts = learner.split("_")
        family = parts[1]
        form = parts[2]

    records = []

    for gen in range(1, 6):
        eda.generation = gen
        pop_prev = eda.population.copy()
        fit_prev = eda.fitness.ravel().copy()
        worst_fit_prev = float(np.min(fit_prev))
        best_fit_prev = float(np.max(fit_prev))
        mean_fit_prev = float(np.mean(fit_prev))

        # 1. Selection & Weighting
        sel_pop, sel_fit = eda.components.selection.select(
            eda.population, eda.fitness, rng=eda.rng, **eda.components.selection_params
        )
        p = compute_selection_probabilities(
            sel_fit, mode=getattr(eda, "selection_weighting", "boltzmann"),
            beta=getattr(eda, "weighting_beta", 1.5)
        )

        # 2. Learning
        model = eda.components.learning.learn(
            gen, eda.n_vars, eda.cardinality, sel_pop, sel_fit,
            rng=eda.rng, p=p, **eda.components.learning_params
        )
        eda.model = model

        # 3. Sampling
        n_seen_before_sample = len(seen_solutions)
        new_pop = eda.components.sampling.sample(
            eda.n_vars, model, eda.cardinality,
            aux_pop=eda.population, aux_fitness=eda.fitness,
            rng=eda.rng, **eda.components.sampling_params
        )

        # 4. Evaluation
        new_fit = np.array([fitness_wrapper(sol) for sol in new_pop]).reshape(-1, 1)
        n_seen_after_sample = len(seen_solutions)

        # Novelty and improvement metrics
        n_new_unique = n_seen_after_sample - n_seen_before_sample
        new_f_arr = new_fit.ravel()
        n_improve_worst = int(np.sum(new_f_arr > worst_fit_prev))
        n_improve_best = int(np.sum(new_f_arr > best_fit_prev))

        # 5. Model diagnostics
        mpc_sol = mpc_from_bn(DIM, model, card)
        mpc_fit = fitness_wrapper(mpc_sol)
        logp_mpc = float(model_logprob(model, mpc_sol, card))
        prob_mpc = float(np.exp(np.clip(logp_mpc, -700, 0)))

        best_idx_curr = int(np.argmax(fit_prev))
        best_sol_curr = pop_prev[best_idx_curr]
        logp_best = float(model_logprob(model, best_sol_curr, card))
        prob_best = float(np.exp(np.clip(logp_best, -700, 0)))

        logp_pop = model_logprob(model, pop_prev, card)
        if np.std(logp_pop) > 1e-12 and np.std(fit_prev) > 1e-12:
            corr_pearson, _ = stats.pearsonr(logp_pop, fit_prev)
            corr_spearman, _ = stats.spearmanr(logp_pop, fit_prev)
        else:
            corr_pearson, corr_spearman = 0.0, 0.0

        sigma_f_curr = float(np.std(fit_prev))
        std_sd_fitness = sigma_f_curr / sigma_f0
        mpc_rank = 1 + int(np.sum(fit_prev > mpc_fit))
        dist_mpc_best = int(np.sum(mpc_sol != best_sol_curr))

        # 6. Replacement
        eda.population, eda.fitness = eda.components.replacement.replace(
            eda.population, eda.fitness, new_pop, new_fit, rng=eda.rng,
            **eda.components.replacement_params
        )

        records.append({
            "fid": fid,
            "function": fname,
            "learner": learner,
            "family": family,
            "form": form,
            "sampler": sampler,
            "seed": seed,
            "generation": gen,
            "novel_solutions": n_new_unique,
            "novel_fraction": n_new_unique / POP_SIZE,
            "improve_worst": n_improve_worst,
            "improve_worst_frac": n_improve_worst / POP_SIZE,
            "improve_best": n_improve_best,
            "prob_mpc": prob_mpc,
            "logp_mpc": logp_mpc,
            "prob_best": prob_best,
            "logp_best": logp_best,
            "delta_logp": logp_mpc - logp_best,
            "corr_prob_fit": corr_spearman,
            "corr_pearson": corr_pearson,
            "std_sd_fitness": std_sd_fitness,
            "mpc_rank": mpc_rank,
            "mpc_fitness": mpc_fit,
            "best_fitness": best_fit_prev,
            "worst_fitness": worst_fit_prev,
            "mean_fitness": mean_fit_prev,
            "dist_mpc_best": dist_mpc_best,
            "post_best_fitness": float(np.max(eda.fitness)),
            "post_mean_fitness": float(np.mean(eda.fitness)),
        })

    return records


def main():
    tasks = []
    for fid, fname in FUNCTIONS:
        for learner in LEARNERS:
            for sampler in SAMPLERS:
                for seed in SEEDS:
                    tasks.append((fid, fname, learner, sampler, seed))

    total_tasks = len(tasks)
    print(f"=== Early Search Diagnostics (Option C, PIPE2) ===")
    print(f"Total tasks: {total_tasks} runs (14 learners x 3 samplers x 6 functions x 5 seeds)")
    print(f"Dimension: {DIM}, Population: {POP_SIZE}, Generations: 1-5")
    print(f"Parallel workers: 14 processes")
    
    t0 = time.time()
    all_results = []
    completed = 0

    with ProcessPoolExecutor(max_workers=14) as executor:
        futures = {
            executor.submit(run_single_cell, fid, fname, learner, sampler, seed): (fid, fname, learner, sampler, seed)
            for (fid, fname, learner, sampler, seed) in tasks
        }
        for fut in as_completed(futures):
            try:
                res = fut.result()
                all_results.extend(res)
            except Exception as e:
                task_info = futures[fut]
                print(f"Error on task {task_info}: {e}", file=sys.stderr)
            completed += 1
            if completed % 100 == 0 or completed == total_tasks:
                elapsed = time.time() - t0
                rate = completed / elapsed
                remaining = (total_tasks - completed) / max(0.01, rate)
                print(f"[{completed}/{total_tasks}] runs finished ({completed/total_tasks*100:.1f}%) | "
                      f"Rate: {rate:.1f} runs/s | ETA: {remaining:.1f}s")

    elapsed_total = time.time() - t0
    print(f"\nAll {total_tasks} runs finished in {elapsed_total:.2f} seconds ({elapsed_total/60:.2f} minutes)!")

    # Save raw records
    df = pd.DataFrame(all_results)
    raw_path = os.path.join(OUT_DIR, "raw_records.csv")
    df.to_csv(raw_path, index=False)
    print(f"Saved raw records ({len(df)} rows) to: {raw_path}")

    # Generate summary tables
    # 1. Sampler contrasts across all learners and functions
    sampler_summary = df.groupby(["sampler", "generation"]).agg({
        "novel_fraction": ["mean", "std"],
        "improve_worst_frac": ["mean", "std"],
        "improve_best": ["mean", "sum"],
        "corr_prob_fit": ["mean", "std"],
        "std_sd_fitness": ["mean", "std"],
        "mpc_rank": ["mean", "median"],
        "delta_logp": ["mean", "std"]
    }).round(4)
    sampler_summary.to_csv(os.path.join(OUT_DIR, "sampler_summary_by_gen.csv"))

    # 2. Learner comparison (pooled over samplers and seeds)
    learner_summary = df.groupby(["learner", "family", "form", "generation"]).agg({
        "novel_fraction": "mean",
        "improve_worst_frac": "mean",
        "improve_best": "mean",
        "corr_prob_fit": "mean",
        "std_sd_fitness": "mean",
        "mpc_rank": "mean",
        "delta_logp": "mean"
    }).round(4)
    learner_summary.to_csv(os.path.join(OUT_DIR, "learner_summary_by_gen.csv"))

    # 3. Overall Learner x Sampler contrast matrix
    learner_sampler_matrix = df.groupby(["learner", "sampler"]).agg({
        "novel_fraction": "mean",
        "improve_worst_frac": "mean",
        "improve_best": "mean",
        "corr_prob_fit": "mean",
        "std_sd_fitness": "mean",
        "mpc_rank": "mean"
    }).round(4)
    learner_sampler_matrix.to_csv(os.path.join(OUT_DIR, "learner_sampler_matrix.csv"))

    # 4. Function-specific dynamics
    func_summary = df.groupby(["function", "sampler", "generation"]).agg({
        "novel_fraction": "mean",
        "improve_worst_frac": "mean",
        "improve_best": "mean",
        "corr_prob_fit": "mean",
        "std_sd_fitness": "mean",
        "mpc_rank": "mean",
        "delta_logp": "mean"
    }).round(4)
    func_summary.to_csv(os.path.join(OUT_DIR, "function_sampler_summary.csv"))

    print("Generated all aggregate summary tables in results/early_search_diagnostics/")


if __name__ == "__main__":
    main()
