#!/usr/bin/env python3
"""
Benchmark script to measure computational scaling gains of Cython/C acceleration
in PATEDA across all roadmap phases (Phases 1, 2, 3, 4, 5).
"""
import time
import numpy as np

from pateda._accelerated import (
    set_cython_acceleration,
    has_cython,
    get_acceleration_status,
    c_local_search,
)
from pateda.learning.utils.mutual_information import compute_mutual_information_matrix
from pateda.learning.utils.marginal_prob import learn_fda_parameters, find_marginal_prob
from pateda.selection.utils.pareto import find_pareto_set, pareto_ranking
from pateda.selection.tournament import TournamentSelection
from pateda.sampling.gibbs import SampleGibbs
from pateda.sampling.fda import SampleFDA
from pateda.core.models import MarkovNetworkModel
from pateda.local_optimization.discrete_greedy_search import DiscreteGreedySearch
from pateda.functions.discrete_binary.problems.ubqp import load_ubqp_benchmark_instance, generate_random_ubqp
from pateda.functions.discrete_binary.problems.ising import load_ising_benchmark_instance, eval_ising
from pateda.functions.discrete_binary.problems.nk_landscape import NKLandscape


def benchmark_routine(run_fn, *args, repeat=5, warmup=1, **kwargs):
    """Run function multiple times and return median execution time in seconds."""
    for _ in range(warmup):
        run_fn(*args, **kwargs)
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        run_fn(*args, **kwargs)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


# ---------------------------------------------------------------------------
# Phase 1: Model Learning
# ---------------------------------------------------------------------------
def run_mi_matrix_benchmark():
    grid_n = [20, 50, 100]
    n_samples = 1000
    print(f"\n==================================================================")
    print(f" [Phase 1] Mutual Information Matrix (N={n_samples} samples)")
    print(f"==================================================================")
    print(f"{'n_vars':>8} | {'Python (s)':>12} | {'Cython (s)':>12} | {'Speedup':>10}")
    print("-" * 52)

    rng = np.random.default_rng(42)
    for n in grid_n:
        pop = rng.integers(0, 2, size=(n_samples, n), dtype=np.int64)
        card = np.full(n, 2, dtype=np.int64)

        set_cython_acceleration(False)
        t_py = benchmark_routine(compute_mutual_information_matrix, pop, card, repeat=3)

        set_cython_acceleration(True)
        t_cy = benchmark_routine(compute_mutual_information_matrix, pop, card, repeat=5)

        speedup = t_py / t_cy if t_cy > 0 else float("inf")
        print(f"{n:>8} | {t_py:>12.4f} | {t_cy:>12.4f} | {speedup:>9.1f}x")


# ---------------------------------------------------------------------------
# Phase 2: Sampling
# ---------------------------------------------------------------------------
def run_gibbs_benchmark():
    print(f"\n==================================================================")
    print(f" [Phase 2] Gibbs Sampling (Markov Network MOA, N=2000, iters=20)")
    print(f"==================================================================")
    print(f"{'n_vars':>8} | {'Python (s)':>12} | {'Cython (s)':>12} | {'Speedup':>10}")
    print("-" * 52)

    grid_n = [10, 20, 40]
    for n in grid_n:
        rng = np.random.default_rng(42)
        cliques = np.empty(n, dtype=object)
        tables = []
        for i in range(n):
            if i == 0:
                cliques[i] = np.array([0])
                tables.append(np.array([0.5, 0.5]))
            else:
                cliques[i] = np.array([i, i - 1])
                tables.append(np.array([[0.9, 0.1], [0.2, 0.8]]))
        model = MarkovNetworkModel(structure=cliques, parameters=tables, metadata={"model_type": "MOA"})
        sampler = SampleGibbs(n_samples=2000, n_iterations=20)
        card = np.full(n, 2, dtype=int)

        set_cython_acceleration(False)
        t_py = benchmark_routine(sampler.sample, n, model, card, repeat=2, warmup=1)

        set_cython_acceleration(True)
        t_cy = benchmark_routine(sampler.sample, n, model, card, repeat=3, warmup=1)

        speedup = t_py / t_cy if t_cy > 0 else float("inf")
        print(f"{n:>8} | {t_py:>12.4f} | {t_cy:>12.4f} | {speedup:>9.1f}x")


# ---------------------------------------------------------------------------
# Phase 3: Selection & Pareto Fronts
# ---------------------------------------------------------------------------
def run_pareto_benchmark():
    print(f"\n==================================================================")
    print(f" [Phase 3] Non-Dominated Sorting (M=3 objectives, Pareto ranking)")
    print(f"==================================================================")
    print(f"{'N_pop':>8} | {'Python (s)':>12} | {'Cython (s)':>12} | {'Speedup':>10}")
    print("-" * 52)

    grid_N = [500, 1000, 2000]
    rng = np.random.default_rng(42)
    for N in grid_N:
        fit = rng.uniform(0.0, 100.0, size=(N, 3))

        set_cython_acceleration(False)
        t_py = benchmark_routine(pareto_ranking, fit, repeat=3, warmup=1)

        set_cython_acceleration(True)
        t_cy = benchmark_routine(pareto_ranking, fit, repeat=5, warmup=1)

        speedup = t_py / t_cy if t_cy > 0 else float("inf")
        print(f"{N:>8} | {t_py:>12.4f} | {t_cy:>12.4f} | {speedup:>9.1f}x")


# ---------------------------------------------------------------------------
# Phase 4: Local Search Optimization
# ---------------------------------------------------------------------------
def run_local_search_benchmark():
    print(f"\n==================================================================")
    print(f" [Phase 4] Discrete Greedy Hill Climbing (n=100 vars, 200 trials)")
    print(f"==================================================================")
    print(f"{'N_pop':>8} | {'Python (s)':>12} | {'Cython (s)':>12} | {'Speedup':>10}")
    print("-" * 52)

    inst, _ = load_ubqp_benchmark_instance("bqp100")
    def fitness_func(x):
        return inst.evaluate(x)[0]

    n = inst.n_vars
    card = np.full(n, 2, dtype=int)
    rng = np.random.default_rng(42)

    for N in [5, 10, 20]:
        pop = rng.integers(0, 2, size=(N, n), dtype=int)
        fit = np.array([fitness_func(x) for x in pop])

        set_cython_acceleration(False)
        t_py = benchmark_routine(DiscreteGreedySearch(trials=200).optimize, pop, fit, fitness_func, card, repeat=2, warmup=1)

        set_cython_acceleration(True)
        t_cy = benchmark_routine(DiscreteGreedySearch(trials=200).optimize, pop, fit, fitness_func, card, repeat=3, warmup=1)

        speedup = t_py / t_cy if t_cy > 0 else float("inf")
        print(f"{N:>8} | {t_py:>12.4f} | {t_cy:>12.4f} | {speedup:>9.1f}x")


# ---------------------------------------------------------------------------
# Phase 5: Objective Functions & Delta-Evaluations
# ---------------------------------------------------------------------------
def run_problems_and_delta_benchmark():
    print(f"\n==================================================================")
    print(f" [Phase 5] Problem Evaluations (UBQP, Ising, NK-Landscape)")
    print(f"==================================================================")
    print(f"{'Benchmark':>24} | {'Python (s)':>12} | {'Cython (s)':>12} | {'Speedup':>10}")
    print("-" * 68)

    # 1. UBQP bqp100 (N=2000)
    inst, _ = load_ubqp_benchmark_instance("bqp100")
    rng = np.random.default_rng(42)
    pop_ubqp = rng.integers(0, 2, size=(2000, 100), dtype=int)

    set_cython_acceleration(False)
    t_py_ubqp = benchmark_routine(inst.evaluate, pop_ubqp, repeat=3)

    set_cython_acceleration(True)
    t_cy_ubqp = benchmark_routine(inst.evaluate, pop_ubqp, repeat=5)

    sp_ubqp = t_py_ubqp / t_cy_ubqp
    print(f"{'UBQP bqp100 (N=2000)':>24} | {t_py_ubqp:>12.4f} | {t_cy_ubqp:>12.4f} | {sp_ubqp:>9.1f}x")

    # 2. Ising SG_100_1 (N=2000)
    n_vars, lattice, inter, _ = load_ising_benchmark_instance("SG_100_1")
    pop_ising = rng.integers(0, 2, size=(2000, n_vars), dtype=int)

    set_cython_acceleration(False)
    t_py_ising = benchmark_routine(eval_ising, pop_ising, lattice, inter, repeat=3)

    set_cython_acceleration(True)
    t_cy_ising = benchmark_routine(eval_ising, pop_ising, lattice, inter, repeat=5)

    sp_ising = t_py_ising / t_cy_ising
    print(f"{'Ising SG_100 (N=2000)':>24} | {t_py_ising:>12.4f} | {t_cy_ising:>12.4f} | {sp_ising:>9.1f}x")

    # 3. NK-Landscape (N=2000, n=50, k=4)
    nk = NKLandscape(n_vars=50, k=4, random_seed=42)
    pop_nk = rng.integers(0, 2, size=(2000, 50), dtype=int)

    set_cython_acceleration(False)
    t_py_nk = benchmark_routine(nk.evaluate_population, pop_nk, repeat=3)

    set_cython_acceleration(True)
    t_cy_nk = benchmark_routine(nk.evaluate_population, pop_nk, repeat=5)

    sp_nk = t_py_nk / t_cy_nk
    print(f"{'NK (n=50, k=4, N=2000)':>24} | {t_py_nk:>12.4f} | {t_cy_nk:>12.4f} | {sp_nk:>9.1f}x")

    # 4. Pure C Local Search via Delta-Evaluations vs Full Re-evaluations
    print(f"\n==================================================================")
    print(f" [Phase 5] Local Search: Full Evaluation vs O(deg(k)) Delta-Eval")
    print(f"==================================================================")
    print(f"{'Problem':>16} | {'Full Eval (s)':>14} | {'Delta Eval (s)':>14} | {'Speedup':>10}")
    print("-" * 64)

    inst._ensure_c_data()
    edge_i, edge_j, weights, diag, adj_offsets, adj_degrees, adj_neighbors, adj_weights = inst._c_data[0]
    x_init = rng.integers(0, 2, size=inst.n_vars, dtype=np.int64)
    f_init = float(inst.evaluate(x_init)[0])

    def run_full_eval_hc(x, f, max_evals=5000):
        # Python steepest ascent with full re-evaluations
        cand = x.copy()
        cur_f = f
        n_ev = 0
        while n_ev < max_evals:
            best_f = cur_f
            best_k = -1
            for k in range(len(x)):
                if n_ev >= max_evals: break
                n_ev += 1
                cand[k] = 1 - cand[k]
                val = inst.evaluate(cand)[0]
                cand[k] = 1 - cand[k]
                if val > best_f:
                    best_f = val
                    best_k = k
            if best_k >= 0 and best_f > cur_f:
                cand[best_k] = 1 - cand[best_k]
                cur_f = best_f
            else:
                break
        return cand, cur_f

    def run_delta_eval_hc(x, f, max_evals=5000):
        return c_local_search.c_ubqp_1flip_local_search(
            x, f, diag, adj_offsets, adj_degrees, adj_neighbors, adj_weights, max_evals=max_evals
        )

    t_full = benchmark_routine(run_full_eval_hc, x_init, f_init, repeat=3, warmup=1)
    t_delta = benchmark_routine(run_delta_eval_hc, x_init, f_init, repeat=10, warmup=2)
    sp_delta = t_full / t_delta

    print(f"{'bqp100 (5k evals)':>16} | {t_full:>14.4f} | {t_delta:>14.6f} | {sp_delta:>9.1f}x")


def main():
    print("==================================================================")
    print("      PATEDA COMPLETE HARDWARE ACCELERATION BENCHMARK SUITE       ")
    print("==================================================================")
    print(f"Acceleration Status: {get_acceleration_status()}")

    if not has_cython():
        print("ERROR: Cython acceleration is not active! Cannot run benchmarks.")
        return

    run_mi_matrix_benchmark()
    run_gibbs_benchmark()
    run_pareto_benchmark()
    run_local_search_benchmark()
    run_problems_and_delta_benchmark()


if __name__ == "__main__":
    main()
