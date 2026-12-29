#!/usr/bin/env python3
"""
Large-Scale Benchmark: MN-FDA + Local Search on Deceptive3 (n=615, pop=6150, 30 generations)
Comparing Cython Acceleration vs. Pure Python executed in parallel across 5 CPU cores.
Selection: Proportional fitness selection weighting.
"""

import os
import sys
import time
import json
import numpy as np
from multiprocessing import Process, Queue

from pateda.core.dispatch import set_cython_acceleration, get_acceleration_status
from pateda.algorithms.discrete import MNFDA
from pateda.local_optimization import DiscreteGreedySearch
from pateda.functions.discrete_binary.toy_functions.deceptive import deceptive3


class GenerationProgressReporter:
    def __init__(self, prefix, n_gen):
        self.prefix = prefix
        self.n_gen = n_gen
        self.t_start = time.perf_counter()
        self.t_prev = self.t_start

    def collect(self, generation, population, fitness, model, **kwargs):
        now = time.perf_counter()
        gen_time = now - self.t_prev
        total_time = now - self.t_start
        self.t_prev = now
        best_f = float(np.max(fitness))
        mean_f = float(np.mean(fitness))
        print(f"[{self.prefix}] Gen {generation:2d}/{self.n_gen} | Best: {best_f:6.2f} | Mean: {mean_f:6.2f} | Gen Time: {gen_time:5.1f}s | Elapsed: {total_time:6.1f}s", flush=True)
        return {"gen_time": gen_time}


def _run_single_seed_worker(mode, seed, n_vars, pop_size, n_gen, trials, out_queue):
    """Worker process running one seed of MNFDA under Cython or Pure Python."""
    try:
        if mode == "python":
            os.environ["PATEDA_DISABLE_C_EXT"] = "1"
            set_cython_acceleration(False)
        else:
            os.environ.pop("PATEDA_DISABLE_C_EXT", None)
            set_cython_acceleration(True)
        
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
        # Enable proportional fitness selection weighting
        eda._eda.selection_weighting = "proportional"
        
        # Attach custom progress logger
        prefix = f"{mode.upper():6s} Seed {seed:4d}"
        eda._eda.components.statistics = GenerationProgressReporter(prefix, n_gen)
        
        t0 = time.perf_counter()
        stats, cache = eda.run(verbose=False)
        elapsed = time.perf_counter() - t0
        
        best_fitness = float(stats.best_fitness_overall)
        best_gen = int(stats.generation_found)
        history = [float(f) for f in stats.best_fitness]
        mean_history = [float(f) for f in stats.mean_fitness]
        
        out_queue.put({
            "mode": mode,
            "seed": seed,
            "success": True,
            "time": elapsed,
            "best_fitness": best_fitness,
            "best_gen": best_gen,
            "history": history,
            "mean_history": mean_history,
        })
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"[{mode.upper()} Seed {seed}] ERROR: {e}\n{tb}", flush=True)
        out_queue.put({
            "mode": mode,
            "seed": seed,
            "success": False,
            "error": str(e),
            "traceback": tb,
        })


def run_parallel_benchmark(seeds, n_vars=615, pop_size=6150, n_gen=30, trials=50):
    print("=" * 100)
    print(" PATEDA LARGE-SCALE BENCHMARK: MN-FDA + LOCAL SEARCH ON DECEPTIVE3")
    print(f" Configuration: n_vars={n_vars} (205 blocks, theoretical optimum = {n_vars/3:.1f})")
    print(f"                pop_size={pop_size} (10 * n), n_gen={n_gen} generations")
    print(f"                selection_weighting='proportional', local_opt_trials={trials}")
    print(f"                seeds={seeds} (5 independent runs in parallel)")
    print("=" * 100)
    
    all_results = {"cython": [], "python": []}
    
    # -------------------------------------------------------------------------
    # PHASE 1: Cython-Accelerated Runs in Parallel
    # -------------------------------------------------------------------------
    print("\n" + "#" * 80)
    print(">>> PHASE 1: Launching 5 CYTHON-ACCELERATED runs in parallel...")
    print("#" * 80, flush=True)
    
    cy_queue = Queue()
    cy_processes = []
    t_start_cy = time.perf_counter()
    
    for seed in seeds:
        p = Process(
            target=_run_single_seed_worker,
            args=("cython", seed, n_vars, pop_size, n_gen, trials, cy_queue),
        )
        p.start()
        cy_processes.append(p)
    
    cy_results = {}
    for _ in range(len(seeds)):
        item = cy_queue.get()
        cy_results[item["seed"]] = item
        all_results["cython"].append(item)
    
    for p in cy_processes:
        p.join()
        
    t_total_cy = time.perf_counter() - t_start_cy
    print(f"\n>>> Phase 1 (Cython) Completed in {t_total_cy:.2f}s total wall-clock time.", flush=True)
    
    # -------------------------------------------------------------------------
    # PHASE 2: Pure Python Runs in Parallel (1 per CPU)
    # -------------------------------------------------------------------------
    print("\n" + "#" * 80)
    print(">>> PHASE 2: Launching 5 PURE-PYTHON runs in parallel (1 process per CPU core)...")
    print(f"    Expected duration: ~65-70 minutes total concurrent runtime.")
    print("#" * 80, flush=True)
    
    py_queue = Queue()
    py_processes = []
    t_start_py = time.perf_counter()
    
    for seed in seeds:
        p = Process(
            target=_run_single_seed_worker,
            args=("python", seed, n_vars, pop_size, n_gen, trials, py_queue),
        )
        p.start()
        py_processes.append(p)
    
    py_results = {}
    for _ in range(len(seeds)):
        item = py_queue.get()
        py_results[item["seed"]] = item
        all_results["python"].append(item)
    
    for p in py_processes:
        p.join()
        
    t_total_py = time.perf_counter() - t_start_py
    print(f"\n>>> Phase 2 (Pure Python) Completed in {t_total_py:.2f}s total wall-clock time.", flush=True)
    
    # -------------------------------------------------------------------------
    # STATISTICAL SUMMARY & REPORTING
    # -------------------------------------------------------------------------
    print("\n" + "=" * 105)
    print("                              FINAL EXPERIMENT RESULTS")
    print("=" * 105)
    print(f"{'Seed':<8} | {'Cython Time':<17} | {'Python Time':<17} | {'Speedup':<12} | {'Cython Best Fit':<18} | {'Python Best Fit':<18}")
    print("-" * 105)
    
    cy_times = []
    py_times = []
    cy_fits = []
    py_fits = []
    
    for seed in seeds:
        cr = cy_results[seed]
        pr = py_results[seed]
        c_time = cr["time"]
        p_time = pr["time"]
        c_fit = cr["best_fitness"]
        p_fit = pr["best_fitness"]
        sp = p_time / c_time if c_time > 0 else float("nan")
        
        cy_times.append(c_time)
        py_times.append(p_time)
        cy_fits.append(c_fit)
        py_fits.append(p_fit)
        
        print(f"{seed:<8} | {c_time:<17.2f} | {p_time:<17.2f} | {sp:<11.2f}x | {c_fit:<18.2f} | {p_fit:<18.2f}")
    
    print("-" * 105)
    mean_cy_t, std_cy_t = np.mean(cy_times), np.std(cy_times)
    mean_py_t, std_py_t = np.mean(py_times), np.std(py_times)
    mean_cy_f, std_cy_f = np.mean(cy_fits), np.std(cy_fits)
    mean_py_f, std_py_f = np.mean(py_fits), np.std(py_fits)
    avg_speedup = mean_py_t / mean_cy_t
    
    print(f"{'MEAN':<8} | {mean_cy_t:6.2f} ± {std_cy_t:4.2f}s   | {mean_py_t:6.2f} ± {std_py_t:4.2f}s   | {avg_speedup:10.2f}x  | {mean_cy_f:6.2f} ± {std_cy_f:4.2f}      | {mean_py_f:6.2f} ± {std_py_f:4.2f}")
    print("=" * 105)
    
    # Save output to JSON
    os.makedirs("results", exist_ok=True)
    out_file = "results/benchmark_mnfda_n615_pop6150_30gen.json"
    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nDetailed run history saved to: {out_file}\n")


if __name__ == "__main__":
    seeds = [42, 101, 202, 303, 404]
    run_parallel_benchmark(seeds=seeds, n_vars=615, pop_size=6150, n_gen=30, trials=50)
