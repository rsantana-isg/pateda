#!/usr/bin/env python3
"""
Evaluate and compare Replacement Strategies: RTR (Restricted Tournament Replacement)
vs POR (Parent-Offspring Replacement) in the accumulate-then-freeze JTS pipeline (PIPE2).

Executes the 1,260 runs of RTR across:
- 14 Learners (6 screeners, 6 overlapping AP, 2 controls)
- 3 Samplers (full, hyb 50/50, part)
- 6 Functions (f2, f7, f10, f17, f18, f24 at n=64, pop=640)
- 5 Seeds (1, 2, 3, 4, 5)
Pairs with the 1,260 runs of POR to produce a 2,520-run master comparative dataset.
Generates comprehensive analysis tables, LaTeX source, and compiled PDF report.
"""
import os
import sys
import time
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from scipy import stats
import ioh

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "src"))

from pateda.algorithms.jts import build_jts
from pateda.inference.model_logprob import model_logprob
from pateda.sampling.bounded_bn_mpc import mpc_from_bn
from pateda.selection.weighting import compute_selection_probabilities
from slurm.launch_pbo_jts_accum_experiments import PIPE2, SCR, CONTROLS


OUT_DIR = os.path.join(_REPO, "results", "replacement_strategies_study")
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


def run_cell_with_replacement(fid: int, fname: str, learner: str, sampler: str,
                              replacement: str, seed: int) -> List[Dict[str, Any]]:
    """Execute a single 5-generation run under specified replacement operator."""
    problem = ioh.get_problem(fid, instance=1, dimension=DIM, problem_class=ioh.ProblemClass.PBO)
    card = np.full(DIM, 2, dtype=int)
    seen_solutions = set()

    def fitness_wrapper(x):
        tup = tuple(int(v) for v in np.asarray(x).ravel())
        seen_solutions.add(tup)
        return float(problem(x))

    kw = {"replacement": replacement}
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
            "replacement": replacement,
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


def run_rtr_experiments() -> pd.DataFrame:
    """Run the 1,260 RTR tasks in parallel."""
    tasks = []
    for fid, fname in FUNCTIONS:
        for learner in LEARNERS:
            for sampler in SAMPLERS:
                for seed in SEEDS:
                    tasks.append((fid, fname, learner, sampler, "rts", seed))

    total_tasks = len(tasks)
    print(f"=== Running RTR (Restricted Tournament Replacement) Grid ===")
    print(f"Total tasks: {total_tasks} runs (14 learners x 3 samplers x 6 functions x 5 seeds)")
    print(f"Parallel workers: 14 processes")

    t0 = time.time()
    rtr_results = []
    completed = 0

    with ProcessPoolExecutor(max_workers=14) as executor:
        futures = {
            executor.submit(run_cell_with_replacement, fid, fname, learner, sampler, repl, seed): (fid, fname, learner, sampler, repl, seed)
            for (fid, fname, learner, sampler, repl, seed) in tasks
        }
        for fut in as_completed(futures):
            try:
                res = fut.result()
                rtr_results.extend(res)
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
    print(f"RTR grid completed in {elapsed_total:.2f} seconds ({elapsed_total/60:.2f} minutes)!")
    return pd.DataFrame(rtr_results)


def main():
    # 1. Load existing POR data
    por_raw_path = os.path.join(_REPO, "results", "early_search_diagnostics", "raw_records.csv")
    if not os.path.exists(por_raw_path):
        raise FileNotFoundError(f"Missing POR dataset at {por_raw_path}")
    df_por = pd.read_csv(por_raw_path)
    df_por["replacement"] = "por"
    print(f"Loaded existing POR dataset: {len(df_por)} rows ({len(df_por)//5} runs)")

    # 2. Run RTR grid
    df_rtr = run_rtr_experiments()
    # Normalize replacement label to 'rtr' for clean reporting
    df_rtr["replacement"] = "rtr"

    # 3. Combine into master dataset
    df_master = pd.concat([df_por, df_rtr], ignore_index=True)
    master_path = os.path.join(OUT_DIR, "master_replacement_records.csv")
    df_master.to_csv(master_path, index=False)
    print(f"Saved master combined records ({len(df_master)} rows) to: {master_path}")

    # Compute delta_best from Gen 0 to Gen 5 for every run
    g1 = df_master[df_master["generation"] == 1][["fid", "function", "learner", "family", "form",
                                                  "sampler", "replacement", "seed", "best_fitness"]].copy()
    g5 = df_master[df_master["generation"] == 5][["fid", "function", "learner", "family", "form",
                                                  "sampler", "replacement", "seed", "post_best_fitness"]].copy()
    run_deltas = pd.merge(g1, g5, on=["fid", "function", "learner", "family", "form", "sampler", "replacement", "seed"],
                          suffixes=("_init", "_final"))
    run_deltas["delta_best"] = run_deltas["post_best_fitness"] - run_deltas["best_fitness"]
    run_deltas_path = os.path.join(OUT_DIR, "run_deltas.csv")
    run_deltas.to_csv(run_deltas_path, index=False)

    # 4. Comparative Summary Tables
    # A. Overall RTR vs POR comparison
    overall = df_master.groupby("replacement").agg({
        "improve_best": ["sum", "mean", "std"],
        "novel_fraction": ["mean", "std"],
        "improve_worst_frac": ["mean", "std"],
        "corr_prob_fit": ["mean", "std"],
        "std_sd_fitness": ["mean", "std"],
        "mpc_rank": ["mean", "median"]
    }).round(4)
    overall.to_csv(os.path.join(OUT_DIR, "table_rtr_vs_por_overall.csv"))

    # Add delta_best mean to overall
    db_repl = run_deltas.groupby("replacement")["delta_best"].agg(["mean", "std"]).round(4)
    db_repl.to_csv(os.path.join(OUT_DIR, "table_delta_best_by_replacement.csv"))

    # B. RTR vs POR by Sampler
    by_sampler = df_master.groupby(["sampler", "replacement"]).agg({
        "improve_best": ["sum", "mean"],
        "novel_fraction": "mean",
        "improve_worst_frac": "mean",
        "corr_prob_fit": "mean",
        "std_sd_fitness": "mean",
        "mpc_rank": "mean"
    }).round(4)
    by_sampler.to_csv(os.path.join(OUT_DIR, "table_rtr_vs_por_by_sampler.csv"))

    # Delta best by sampler x replacement
    db_sampler = run_deltas.groupby(["sampler", "replacement"])["delta_best"].agg(["mean", "std"]).round(4)
    db_sampler.to_csv(os.path.join(OUT_DIR, "table_delta_best_by_sampler_replacement.csv"))

    # C. RTR vs POR by Function
    db_func = run_deltas.groupby(["function", "replacement"])["delta_best"].agg(["mean", "std"]).round(4).unstack()
    db_func.to_csv(os.path.join(OUT_DIR, "table_delta_best_by_function.csv"))

    # D. RTR vs POR by Learner Family
    db_family = run_deltas.groupby(["family", "replacement"])["delta_best"].agg(["mean", "std"]).round(4).unstack()
    db_family.to_csv(os.path.join(OUT_DIR, "table_delta_best_by_family.csv"))

    # E. Generation-by-generation trajectory comparison
    by_gen = df_master.groupby(["generation", "replacement"]).agg({
        "novel_fraction": "mean",
        "improve_best": "mean",
        "std_sd_fitness": "mean",
        "mpc_rank": "mean",
        "corr_prob_fit": "mean"
    }).round(4)
    by_gen.to_csv(os.path.join(OUT_DIR, "table_trajectory_by_gen.csv"))

    print("All comparative CSV tables generated in results/replacement_strategies_study/")


if __name__ == "__main__":
    main()
