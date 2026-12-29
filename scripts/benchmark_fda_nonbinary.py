#!/usr/bin/env python3
"""
Benchmark FDA parameter learning with integer (non-binary) cardinalities
and clique blocks of size >= 3 (e.g. 3, 4, and 5 variables per clique).
"""
import time
import numpy as np

from pateda._accelerated import set_cython_acceleration, has_cython
from pateda.learning.utils.marginal_prob import learn_fda_parameters


def benchmark_timing(fn, *args, repeat=5, warmup=2):
    for _ in range(warmup):
        fn(*args)
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def build_clique_structure(n_cliques, block_size, overlap_size):
    """
    Build a valid clique structure where each clique has `block_size` variables.
    Row format: [n_overlap, n_new, overlap_indices..., new_indices...] padded with zeros.
    """
    n_new = block_size - overlap_size
    assert n_new >= 1 and overlap_size >= 0

    max_width = 2 + block_size
    cliques_list = []

    # Root clique: 0 overlap, block_size new variables (vars 0 .. block_size-1)
    root = [0, block_size] + list(range(block_size))
    cliques_list.append(root + [0] * (max_width - len(root)))

    current_var = block_size
    for c in range(1, n_cliques):
        # Overlap with previous overlap_size variables
        overlap_vars = list(range(current_var - overlap_size, current_var))
        new_vars = list(range(current_var, current_var + n_new))
        row = [overlap_size, n_new] + overlap_vars + new_vars
        cliques_list.append(row + [0] * (max_width - len(row)))
        current_var += n_new

    total_vars = current_var
    return np.array(cliques_list, dtype=np.int64), total_vars


def run_benchmarks():
    if not has_cython():
        print("Cython acceleration not available!")
        return

    configs = [
        # (name, block_size, overlap_size, cardinality, n_cliques, n_samples)
        ("Block-3 (2 overlap + 1 new), Card=4", 3, 2, 4, 30, 1000),
        ("Block-3 (2 overlap + 1 new), Card=4", 3, 2, 4, 30, 2000),
        ("Block-3 (2 overlap + 1 new), Card=5", 3, 2, 5, 30, 2000),
        ("Block-3 (2 overlap + 1 new), Card=8", 3, 2, 8, 30, 2000),
        ("Block-3 (1 overlap + 2 new), Card=5", 3, 1, 5, 30, 2000),
        ("Block-4 (2 overlap + 2 new), Card=3", 4, 2, 3, 25, 2000),
        ("Block-4 (2 overlap + 2 new), Card=4", 4, 2, 4, 25, 2000),
        ("Block-4 (3 overlap + 1 new), Card=4", 4, 3, 4, 25, 2000),
        ("Block-4 (2 overlap + 2 new), Card=5", 4, 2, 5, 20, 2000),
        ("Block-5 (3 overlap + 2 new), Card=3", 5, 3, 3, 20, 2000),
        ("Block-5 (3 overlap + 2 new), Card=4", 5, 3, 4, 15, 2000),
    ]

    print("\n" + "=" * 90)
    print(" FDA Parameter Learning Benchmark: Non-Binary Cardinality & Block Size >= 3")
    print("=" * 90)
    print(f"{'Configuration':<38} | {'Card':>4} | {'N':>5} | {'Python (s)':>11} | {'Cython (s)':>11} | {'Speedup':>9}")
    print("-" * 90)

    rng = np.random.default_rng(42)

    for desc, block_sz, overlap_sz, card_val, n_cliques, n_samples in configs:
        cliques, n_vars = build_clique_structure(n_cliques, block_sz, overlap_sz)
        card = np.full(n_vars, card_val, dtype=np.int64)
        pop = rng.integers(0, card_val, size=(n_samples, n_vars), dtype=np.int64)

        # 1. Verification of exact equivalence
        set_cython_acceleration(False)
        t_py = benchmark_timing(learn_fda_parameters, cliques, pop, n_vars, card, repeat=3, warmup=1)
        res_py = learn_fda_parameters(cliques, pop, n_vars, card)

        set_cython_acceleration(True)
        t_cy = benchmark_timing(learn_fda_parameters, cliques, pop, n_vars, card, repeat=5, warmup=1)
        res_cy = learn_fda_parameters(cliques, pop, n_vars, card)

        for c_idx in range(len(cliques)):
            diff = np.max(np.abs(res_cy[c_idx] - res_py[c_idx]))
            assert diff <= 1e-11, f"Equivalence failed on clique {c_idx}: diff={diff}"

        speedup = t_py / t_cy if t_cy > 0 else float("inf")
        print(f"{desc:<38} | {card_val:>4} | {n_samples:>5} | {t_py:>11.4f} | {t_cy:>11.4f} | {speedup:>8.1f}x")

    print("=" * 90)
    print("All equivalence checks passed with max absolute difference <= 1e-11.")


if __name__ == "__main__":
    run_benchmarks()
