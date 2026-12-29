"""
Computational Scaling Benchmarks for Phase 2 & Phase 3 Cython Acceleration.
Measures wall-clock execution times and speedup factors across a scaling grid.
"""
import time
import numpy as np
from pateda._accelerated import (
    has_c_gibbs,
    has_c_fda_sampling,
    has_c_pareto,
    has_c_tournament,
    set_cython_acceleration,
)
from pateda.sampling.gibbs import SampleGibbs
from pateda.sampling.fda import SampleFDA
from pateda.learning.moa import LearnMOA
from pateda.learning.fda import LearnFDA
from pateda.selection.utils.pareto import find_pareto_set, pareto_ranking
from pateda.selection.tournament import TournamentSelection


def time_benchmark(func, *args, repeat=3, warmup=1):
    for _ in range(warmup):
        func(*args)
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        func(*args)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def benchmark_gibbs_sampling():
    print("\n=======================================================")
    print(" 1. BENCHMARK: GIBBS SAMPLING (c_gibbs vs Python)")
    print("=======================================================")
    if not has_c_gibbs():
        print("c_gibbs not available!")
        return

    n_vars_list = [20, 50]
    n_samples = 200
    it_factor = 2

    print(f"{'n_vars':>8} | {'N_samples':>10} | {'Python (s)':>12} | {'Cython (s)':>12} | {'Speedup':>10}")
    print("-" * 62)

    for n in n_vars_list:
        rng = np.random.default_rng(42)
        card = np.full(n, 2, dtype=int)
        pop = rng.integers(0, 2, size=(300, n))
        learner = LearnMOA(k_neighbors=4)
        model = learner.learn(0, n, card, pop, None)

        sampler = SampleGibbs(n_samples=n_samples, IT=it_factor)

        # Pure Python (single chain loop)
        set_cython_acceleration(False)
        t_py = time_benchmark(sampler.sample, n, model, card, repeat=1, warmup=0)

        # Cython OpenMP
        set_cython_acceleration(True)
        t_cy = time_benchmark(sampler.sample, n, model, card, repeat=3, warmup=1)

        speedup = t_py / t_cy if t_cy > 0 else float("inf")
        print(f"{n:>8} | {n_samples:>10} | {t_py:>12.4f} | {t_cy:>12.4f} | {speedup:>9.2f}x")


def benchmark_fda_sampling():
    print("\n=======================================================")
    print(" 2. BENCHMARK: FDA SAMPLING (c_fda_sampling vs Python)")
    print("=======================================================")
    if not has_c_fda_sampling():
        print("c_fda_sampling not available!")
        return

    n_vars = 50
    n_samples_list = [500, 2000]

    print(f"{'n_vars':>8} | {'N_samples':>10} | {'Python (s)':>12} | {'Cython (s)':>12} | {'Speedup':>10}")
    print("-" * 62)

    card = np.full(n_vars, 2, dtype=int)
    rng = np.random.default_rng(123)
    train_pop = rng.integers(0, 2, size=(400, n_vars))
    learner = LearnFDA()
    model = learner.learn(0, n_vars, card, train_pop, None)

    for n_samples in n_samples_list:
        sampler = SampleFDA(n_samples=n_samples)

        set_cython_acceleration(False)
        t_py = time_benchmark(sampler.sample, n_vars, model, card, repeat=1, warmup=0)

        set_cython_acceleration(True)
        t_cy = time_benchmark(sampler.sample, n_vars, model, card, repeat=3, warmup=1)

        speedup = t_py / t_cy if t_cy > 0 else float("inf")
        print(f"{n_vars:>8} | {n_samples:>10} | {t_py:>12.4f} | {t_cy:>12.4f} | {speedup:>9.2f}x")


def benchmark_pareto_operations():
    print("\n=======================================================")
    print(" 3. BENCHMARK: PARETO SORTING & RANKING (c_pareto vs Python)")
    print("=======================================================")
    if not has_c_pareto():
        print("c_pareto not available!")
        return

    configs = [
        (500, 2),
        (1000, 3),
        (2000, 3),
    ]

    print(f"{'N_samples':>10} | {'M_obj':>6} | {'Py Pareto (s)':>14} | {'Cy Pareto (s)':>14} | {'Speedup':>10}")
    print("-" * 64)

    for n, m in configs:
        rng = np.random.default_rng(42)
        fitness = rng.uniform(0.0, 100.0, size=(n, m))

        # find_pareto_set
        set_cython_acceleration(False)
        t_py_front = time_benchmark(find_pareto_set, fitness, True, False, repeat=3, warmup=0)

        set_cython_acceleration(True)
        t_cy_front = time_benchmark(find_pareto_set, fitness, True, False, repeat=3, warmup=1)

        speedup_front = t_py_front / t_cy_front if t_cy_front > 0 else float("inf")
        print(f"{n:>10} | {m:>6} | {t_py_front:>14.5f} | {t_cy_front:>14.5f} | {speedup_front:>9.2f}x")

    print("\n--- Non-Dominated Sorting (pareto_ranking) ---")
    print(f"{'N_samples':>10} | {'M_obj':>6} | {'Py Rank (s)':>14} | {'Cy Rank (s)':>14} | {'Speedup':>10}")
    print("-" * 64)

    for n, m in configs:
        rng = np.random.default_rng(42)
        fitness = rng.uniform(0.0, 100.0, size=(n, m))

        set_cython_acceleration(False)
        t_py_rank = time_benchmark(pareto_ranking, fitness, True, repeat=1, warmup=0)

        set_cython_acceleration(True)
        t_cy_rank = time_benchmark(pareto_ranking, fitness, True, repeat=3, warmup=1)

        speedup_rank = t_py_rank / t_cy_rank if t_cy_rank > 0 else float("inf")
        print(f"{n:>10} | {m:>6} | {t_py_rank:>14.5f} | {t_cy_rank:>14.5f} | {speedup_rank:>9.2f}x")


def benchmark_tournament_selection():
    print("\n=======================================================")
    print(" 4. BENCHMARK: TOURNAMENT SELECTION (c_tournament vs Python)")
    print("=======================================================")
    if not has_c_tournament():
        print("c_tournament not available!")
        return

    n_samples_list = [2000, 10000]
    n_vars = 20
    k_tourn = 4

    print(f"{'N_pop':>10} | {'N_select':>10} | {'Python (s)':>12} | {'Cython (s)':>12} | {'Speedup':>10}")
    print("-" * 62)

    for pop_size in n_samples_list:
        n_select = pop_size // 2
        rng = np.random.default_rng(42)
        population = rng.integers(0, 2, size=(pop_size, n_vars))
        fitness = rng.uniform(0.0, 100.0, size=pop_size)

        selector = TournamentSelection(tournament_size=k_tourn, n_select=n_select, replacement=True)

        set_cython_acceleration(False)
        t_py = time_benchmark(selector.select, population, fitness, repeat=3, warmup=0)

        set_cython_acceleration(True)
        t_cy = time_benchmark(selector.select, population, fitness, repeat=3, warmup=1)

        speedup = t_py / t_cy if t_cy > 0 else float("inf")
        print(f"{pop_size:>10} | {n_select:>10} | {t_py:>12.5f} | {t_cy:>12.5f} | {speedup:>9.2f}x")


if __name__ == "__main__":
    benchmark_gibbs_sampling()
    benchmark_fda_sampling()
    benchmark_pareto_operations()
    benchmark_tournament_selection()
