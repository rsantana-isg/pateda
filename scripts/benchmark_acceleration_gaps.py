#!/usr/bin/env python3
"""
Benchmark script measuring speedups for the newly accelerated PATEDA components:
1. Tree & K-Tree learning (c_ktree: Chow-Liu MST, Bounded-BN scaffold)
2. Local Search & Selection (c_local_search: RMHC, c_tournament: truncation)
3. Benchmark Objective Functions (c_problems: Trap, StepTrap, OneMax, HIFF, MaxCut, MaxClique, DominatingSet, SAT)
"""

import time
import numpy as np

from pateda._accelerated import (
    set_cython_acceleration,
    has_cython,
    c_ktree,
    c_local_search,
    c_tournament,
    c_problems,
)
from pateda.learning.tree import LearnTreeModel
from pateda.learning.bounded_bn import LearnBoundedBN
from pateda.selection.truncation import TruncationSelection
from pateda.local_optimization.hill_climbing import StochasticHillClimber
from pateda.functions.discrete_binary.toy_functions.trap import create_trap_objective_function, create_step_trap_objective_function
from pateda.functions.discrete_binary.toy_functions.onemax import onemax, evaluate_onemax_population
from pateda.functions.discrete_binary.toy_functions.hierarchical_functions.hiff import create_hiff_objective_function
from pateda.functions.discrete_binary.problems.max_cut import MaxCutInstance, create_max_cut_objective_function
from pateda.functions.discrete_binary.problems.max_clique import MaxCliqueInstance, create_max_clique_objective_function
from pateda.functions.discrete_binary.problems.dominating_set import DominatingSetInstance, create_dominating_set_objective_function
from pateda.functions.discrete_binary.problems.sat import SATInstance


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


def benchmark_tree_learning():
    print("\n" + "=" * 65)
    print(" 1. Tree & K-Tree Model Learning (c_ktree)")
    print("=" * 65)
    print(f"{'Routine':<28} | {'Python (ms)':>11} | {'Cython (ms)':>11} | {'Speedup':>9}")
    print("-" * 65)

    rng = np.random.default_rng(42)

    # Chow-Liu MST on N=200 variables
    n = 200
    mi_raw = rng.uniform(0.01, 1.0, size=(n, n))
    mi_mat = (mi_raw + mi_raw.T) / 2.0
    np.fill_diagonal(mi_mat, 0.0)
    shuff = rng.permutation(n).astype(np.int64)

    tree_learner = LearnTreeModel()
    # Python path
    set_cython_acceleration(False)
    t_tree_py = benchmark_routine(tree_learner._create_tree_structure, mi_mat, n, repeat=5) * 1000

    # Cython path
    set_cython_acceleration(True)
    t_tree_cy = benchmark_routine(tree_learner._create_tree_structure, mi_mat, n, repeat=5) * 1000
    sp_tree = t_tree_py / max(t_tree_cy, 1e-6)
    print(f"{'Chow-Liu MST (N=200)':<28} | {t_tree_py:11.2f} | {t_tree_cy:11.2f} | {sp_tree:8.1f}x")

    # K-Tree scaffold on N=100, k=3
    n_k, k = 100, 3
    mi_raw_k = rng.uniform(0.01, 1.0, size=(n_k, n_k))
    mi_mat_k = (mi_raw_k + mi_raw_k.T) / 2.0
    np.fill_diagonal(mi_mat_k, 0.0)

    # Pure Python k-tree
    from itertools import combinations
    def py_ktree(mi, k):
        n = mi.shape[0]
        order = list(np.argsort(mi.sum(axis=1))[::-1].astype(int))
        ktree = np.zeros((n, n), dtype=int)
        candidate_parents = {int(v): [] for v in range(n)}
        n_init = min(k + 1, n)
        init = [int(order[j]) for j in range(n_init)]
        for a in range(n_init):
            for b in range(a):
                ktree[init[a], init[b]] = ktree[init[b], init[a]] = 1
            candidate_parents[init[a]] = init[:a]
        k_cliques = ([tuple(sorted(c)) for c in combinations(init, k)] if n_init >= k and k > 0 else [])
        for j in range(n_init, n):
            u = int(order[j])
            best_c, best_w = k_cliques[0], -np.inf
            for c in k_cliques:
                w = float(mi[u, list(c)].sum())
                if w > best_w:
                    best_w, best_c = w, c
            parents = list(best_c)
            candidate_parents[u] = parents
            for x in parents:
                ktree[u, x] = ktree[x, u] = 1
            for x in parents:
                nc = tuple(sorted(set(parents) - {x} | {u}))
                if len(nc) == k:
                    k_cliques.append(nc)
        return ktree, order, candidate_parents

    t_ktree_py = benchmark_routine(py_ktree, mi_mat_k, k, repeat=5) * 1000
    t_ktree_cy = benchmark_routine(c_ktree.c_build_mi_ktree, mi_mat_k, k, repeat=5) * 1000
    sp_ktree = t_ktree_py / max(t_ktree_cy, 1e-6)
    print(f"{'K-Tree Scaffold (N=100, k=3)':<28} | {t_ktree_py:11.2f} | {t_ktree_cy:11.2f} | {sp_ktree:8.1f}x")


def benchmark_local_search_and_selection():
    print("\n" + "=" * 65)
    print(" 2. Local Search & Selection (c_local_search & c_tournament)")
    print("=" * 65)
    print(f"{'Routine':<28} | {'Python (ms)':>11} | {'Cython (ms)':>11} | {'Speedup':>9}")
    print("-" * 65)

    rng = np.random.default_rng(42)

    # Truncation selection: N=50,000, select top 10,000 (ratio=0.2)
    pop_size = 50000
    pop = rng.integers(0, 2, size=(pop_size, 10), dtype=int)
    fitness = rng.uniform(0, 1000, size=pop_size)
    sel = TruncationSelection(ratio=0.2)

    set_cython_acceleration(False)
    t_sel_py = benchmark_routine(sel.select, pop, fitness, repeat=5) * 1000

    set_cython_acceleration(True)
    t_sel_cy = benchmark_routine(sel.select, pop, fitness, repeat=5) * 1000
    sp_sel = t_sel_py / max(t_sel_cy, 1e-6)
    print(f"{'Truncation (N=50k, top 20%)':<28} | {t_sel_py:11.2f} | {t_sel_cy:11.2f} | {sp_sel:8.1f}x")

    # RMHC Local Search: N=50 solutions, budget=5000 evaluations
    n_vars = 50
    init_pop = rng.integers(0, 2, size=(50, n_vars), dtype=int)
    init_fit = np.array([onemax(x) for x in init_pop])
    climber = StochasticHillClimber(subset_fraction=1.0, evaluation_budget=5000)

    set_cython_acceleration(False)
    t_rmhc_py = benchmark_routine(
        climber.optimize, init_pop.copy(), init_fit.copy(), onemax, np.full(n_vars, 2), repeat=3
    ) * 1000

    set_cython_acceleration(True)
    t_rmhc_cy = benchmark_routine(
        climber.optimize, init_pop.copy(), init_fit.copy(), onemax, np.full(n_vars, 2), repeat=3
    ) * 1000
    sp_rmhc = t_rmhc_py / max(t_rmhc_cy, 1e-6)
    print(f"{'RMHC (5000 evals)':<28} | {t_rmhc_py:11.2f} | {t_rmhc_cy:11.2f} | {sp_rmhc:8.1f}x")


def benchmark_problem_evaluations():
    print("\n" + "=" * 65)
    print(" 3. Objective Functions (OpenMP prange vs Pure Python)")
    print("=" * 65)
    print(f"{'Problem (Pop Size, N_vars)':<28} | {'Python (ms)':>11} | {'Cython (ms)':>11} | {'Speedup':>9}")
    print("-" * 65)

    rng = np.random.default_rng(42)
    pop_size = 2000

    # 1. Trap-5 (N=100 vars, Pop=2000)
    n_vars = 100
    pop = rng.integers(0, 2, size=(pop_size, n_vars), dtype=int)
    trap_obj = create_trap_objective_function(n_trap=5)

    set_cython_acceleration(False)
    t_py = benchmark_routine(trap_obj, pop, repeat=5) * 1000
    set_cython_acceleration(True)
    t_cy = benchmark_routine(trap_obj, pop, repeat=5) * 1000
    print(f"{'Trap-5 (2000, 100)':<28} | {t_py:11.2f} | {t_cy:11.2f} | {t_py/max(t_cy, 1e-6):8.1f}x")

    # 2. Step-Trap-7 (N=140 vars, Pop=2000)
    n_vars = 140
    pop = rng.integers(0, 2, size=(pop_size, n_vars), dtype=int)
    step_obj = create_step_trap_objective_function(k=7, s=2)

    set_cython_acceleration(False)
    t_py = benchmark_routine(step_obj, pop, repeat=5) * 1000
    set_cython_acceleration(True)
    t_cy = benchmark_routine(step_obj, pop, repeat=5) * 1000
    print(f"{'Step-Trap-7 (2000, 140)':<28} | {t_py:11.2f} | {t_cy:11.2f} | {t_py/max(t_cy, 1e-6):8.1f}x")

    # 3. HIFF (N=128 vars, Pop=2000)
    n_vars = 128
    pop = rng.integers(0, 2, size=(pop_size, n_vars), dtype=int)
    hiff_obj = create_hiff_objective_function()

    set_cython_acceleration(False)
    t_py = benchmark_routine(hiff_obj, pop, repeat=5) * 1000
    set_cython_acceleration(True)
    t_cy = benchmark_routine(hiff_obj, pop, repeat=5) * 1000
    print(f"{'HIFF (2000, 128)':<28} | {t_py:11.2f} | {t_cy:11.2f} | {t_py/max(t_cy, 1e-6):8.1f}x")

    # 4. Max-Cut (N=100 nodes, Pop=2000)
    n_nodes = 100
    w = rng.uniform(0.5, 5.0, size=(n_nodes, n_nodes))
    w = (w + w.T) / 2.0
    np.fill_diagonal(w, 0.0)
    adj = (w > 2.0)
    cut_inst = MaxCutInstance(n_nodes, adj, w)
    pop = rng.integers(0, 2, size=(pop_size, n_nodes), dtype=int)
    cut_obj = create_max_cut_objective_function(cut_inst)

    set_cython_acceleration(False)
    t_py = benchmark_routine(cut_obj, pop, repeat=5) * 1000
    set_cython_acceleration(True)
    t_cy = benchmark_routine(cut_obj, pop, repeat=5) * 1000
    print(f"{'Max-Cut (2000, 100)':<28} | {t_py:11.2f} | {t_cy:11.2f} | {t_py/max(t_cy, 1e-6):8.1f}x")

    # 5. Dominating Set (N=100 nodes, Pop=2000)
    dom_inst = DominatingSetInstance(n_nodes, adj)
    dom_obj = create_dominating_set_objective_function(dom_inst)

    set_cython_acceleration(False)
    t_py = benchmark_routine(dom_obj, pop, repeat=5) * 1000
    set_cython_acceleration(True)
    t_cy = benchmark_routine(dom_obj, pop, repeat=5) * 1000
    print(f"{'Dominating Set (2000, 100)':<28} | {t_py:11.2f} | {t_cy:11.2f} | {t_py/max(t_cy, 1e-6):8.1f}x")

    # 6. SAT (200 clauses, N=100 vars, Pop=2000)
    sat_inst = SATInstance()
    clauses = []
    for _ in range(200):
        v = rng.choice(n_nodes, size=3, replace=False) + 1
        negs = rng.integers(0, 2, size=3)
        clauses.append((int(v[0]), int(v[1]), int(v[2]), int(negs[0]), int(negs[1]), int(negs[2])))
    sat_inst.add_formula(clauses)

    set_cython_acceleration(False)
    t_py = benchmark_routine(sat_inst.evaluate, pop, repeat=5) * 1000
    set_cython_acceleration(True)
    t_cy = benchmark_routine(sat_inst.evaluate, pop, repeat=5) * 1000
    print(f"{'3-SAT (2000, 100)':<28} | {t_py:11.2f} | {t_cy:11.2f} | {t_py/max(t_cy, 1e-6):8.1f}x")


if __name__ == "__main__":
    benchmark_tree_learning()
    benchmark_local_search_and_selection()
    benchmark_problem_evaluations()
