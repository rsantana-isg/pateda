#!/usr/bin/env python3
"""
Benchmark comparison: MN-FDA + Local Search on Deceptive3 (n=615)
Compares runtime and solution quality with and without Cython acceleration across 5 seeds.
"""

import time
import numpy as np
from pateda.core.dispatch import set_cython_acceleration
from pateda._accelerated import get_acceleration_status
from pateda.algorithms.discrete import MNFDA
from pateda.local_optimization import DiscreteGreedySearch
from pateda.functions.discrete_binary.toy_functions.deceptive import deceptive3


def run_experiment(seeds, n_vars=615, pop_size=100, n_gen=15, trials=50):
    results = {"cython": [], "python": []}
    
    print("=" * 80)
    print(f" EXPERIMENT: MN-FDA + DiscreteGreedySearch on Deceptive3")
    print(f" Parameters: n_vars={n_vars} (205 blocks, max_opt={n_vars/3:.1f}), pop_size={pop_size},")
    print(f"             n_gen={n_gen}, local_opt_trials={trials}, seeds={seeds}")
    print("=" * 80)
    
    # 1. Benchmark with Cython Acceleration Enabled
    print("\n>>> Phase 1: Running with CYTHON ACCELERATION ENABLED...")
    set_cython_acceleration(True)
    status = get_acceleration_status()
    print(f"    Acceleration status: {status}")
    
    for seed in seeds:
        np.random.seed(seed)
        lo = DiscreteGreedySearch(trials=trials, tolerance=0.0, num_flips=1)
        eda = MNFDA(
            n_vars=n_vars,
            cardinality=2,
            fitness_func=deceptive3,
            pop_size=pop_size,
            n_gen=n_gen,
            random_seed=seed,
            local_opt=lo,
            local_opt_params={"seed": seed},
        )
        t0 = time.perf_counter()
        stats, cache = eda.run(verbose=False)
        elapsed = time.perf_counter() - t0
        best_fit = stats.best_fitness_overall
        best_gen = stats.generation_found
        results["cython"].append({
            "seed": seed,
            "time": elapsed,
            "best_fitness": best_fit,
            "best_gen": best_gen,
            "history": list(stats.best_fitness),
        })
        print(f"    [Cython] Seed {seed:4d}: Time = {elapsed:6.2f}s | Best Fitness = {best_fit:6.2f} (gen {best_gen:2d})")
    
    # 2. Benchmark with Pure Python (Cython Acceleration Disabled)
    print("\n>>> Phase 2: Running with PURE PYTHON (CYTHON DISABLED)...")
    set_cython_acceleration(False)
    status_py = get_acceleration_status()
    print(f"    Acceleration status: {status_py}")
    
    for seed in seeds:
        np.random.seed(seed)
        lo = DiscreteGreedySearch(trials=trials, tolerance=0.0, num_flips=1)
        eda = MNFDA(
            n_vars=n_vars,
            cardinality=2,
            fitness_func=deceptive3,
            pop_size=pop_size,
            n_gen=n_gen,
            random_seed=seed,
            local_opt=lo,
            local_opt_params={"seed": seed},
        )
        t0 = time.perf_counter()
        stats, cache = eda.run(verbose=False)
        elapsed = time.perf_counter() - t0
        best_fit = stats.best_fitness_overall
        best_gen = stats.generation_found
        results["python"].append({
            "seed": seed,
            "time": elapsed,
            "best_fitness": best_fit,
            "best_gen": best_gen,
            "history": list(stats.best_fitness),
        })
        print(f"    [Python] Seed {seed:4d}: Time = {elapsed:6.2f}s | Best Fitness = {best_fit:6.2f} (gen {best_gen:2d})")

    # Reset back to Cython enabled
    set_cython_acceleration(True)
    
    # 3. Print Statistical Comparison Summary
    print("\n" + "=" * 80)
    print("                     PERFORMANCE COMPARISON SUMMARY")
    print("=" * 80)
    
    cy_times = [r["time"] for r in results["cython"]]
    py_times = [r["time"] for r in results["python"]]
    cy_fits = [r["best_fitness"] for r in results["cython"]]
    py_fits = [r["best_fitness"] for r in results["python"]]
    
    print(f"{'Seed':<8} | {'Cython Time (s)':<17} | {'Python Time (s)':<17} | {'Speedup':<10} | {'Cython Best Fit':<17} | {'Python Best Fit':<17}")
    print("-" * 95)
    for i, seed in enumerate(seeds):
        cy_t = cy_times[i]
        py_t = py_times[i]
        sp = py_t / cy_t if cy_t > 0 else float("nan")
        cy_f = cy_fits[i]
        py_f = py_fits[i]
        print(f"{seed:<8} | {cy_t:<17.3f} | {py_t:<17.3f} | {sp:<9.2f}x | {cy_f:<17.2f} | {py_f:<17.2f}")
    print("-" * 95)
    
    mean_cy_t, std_cy_t = np.mean(cy_times), np.std(cy_times)
    mean_py_t, std_py_t = np.mean(py_times), np.std(py_times)
    mean_cy_f, std_cy_f = np.mean(cy_fits), np.std(cy_fits)
    mean_py_f, std_py_f = np.mean(py_fits), np.std(py_fits)
    avg_speedup = mean_py_t / mean_cy_t
    
    print(f"{'MEAN':<8} | {mean_cy_t:6.3f} ± {std_cy_t:4.3f}s   | {mean_py_t:6.3f} ± {std_py_t:4.3f}s   | {avg_speedup:8.2f}x  | {mean_cy_f:6.2f} ± {std_cy_f:4.2f}     | {mean_py_f:6.2f} ± {std_py_f:4.2f}")
    print("=" * 95)

    return results


if __name__ == "__main__":
    seeds = [42, 101, 202, 303, 404]
    run_experiment(seeds=seeds, n_vars=615, pop_size=100, n_gen=15, trials=50)
