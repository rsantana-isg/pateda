"""
Phase 5 Equivalence and Correctness Tests: Objective Functions & Delta-Evaluations.

Validates that:
1. UBQP single and population evaluations in Cython match pure-Python reference (atol <= 1e-11).
2. UBQP delta-evaluations exactly match the change from full evaluations.
3. Known benchmark optima (e.g. bqp100 = 3955) evaluate identically.
4. Ising model single, population, and delta-evaluations match reference.
5. NK-landscape single and population evaluations match reference.
"""

import pytest
import numpy as np

from pateda._accelerated import (
    has_cython,
    has_c_problems,
    set_cython_acceleration,
    c_problems,
)
from pateda.functions.discrete_binary.problems.ubqp import (
    UBQPInstance,
    generate_random_ubqp,
    load_ubqp_benchmark_instance,
    evaluate_ubqp,
)
from pateda.functions.discrete_binary.problems.ising import (
    load_ising_benchmark_instance,
    eval_ising,
    eval_ising_delta,
)
from pateda.functions.discrete_binary.problems.nk_landscape import (
    NKLandscape,
    generate_nk_s1,
    evaluate_nk_landscape,
)


@pytest.mark.skipif(not has_c_problems(), reason="c_problems extension unavailable")
class TestUBQPEquivalence:
    """Tests for UBQP full evaluation and delta-evaluations."""

    @pytest.mark.parametrize("n_vars", [20, 50, 100])
    @pytest.mark.parametrize("density", [0.1, 0.3])
    def test_random_ubqp_evaluation(self, n_vars, density):
        inst = generate_random_ubqp(n_vars=n_vars, density=density, seed=42)
        rng = np.random.default_rng(123)
        pop = rng.integers(0, 2, size=(50, n_vars), dtype=int)

        set_cython_acceleration(False)
        py_single = inst.evaluate(pop[0])
        py_pop = inst.evaluate(pop)

        set_cython_acceleration(True)
        cy_single = inst.evaluate(pop[0])
        cy_pop = inst.evaluate(pop)

        np.testing.assert_allclose(cy_single, py_single, atol=1e-11)
        np.testing.assert_allclose(cy_pop, py_pop, atol=1e-11)

    def test_multiobjective_ubqp(self):
        inst = generate_random_ubqp(n_vars=30, density=0.2, n_objectives=3, seed=777)
        rng = np.random.default_rng(888)
        pop = rng.integers(0, 2, size=(25, 30), dtype=int)

        set_cython_acceleration(False)
        py_pop = inst.evaluate(pop)

        set_cython_acceleration(True)
        cy_pop = inst.evaluate(pop)

        assert py_pop.shape == (25, 3)
        assert cy_pop.shape == (25, 3)
        np.testing.assert_allclose(cy_pop, py_pop, atol=1e-11)

    def test_bqp100_known_optimum(self):
        inst, known_opt = load_ubqp_benchmark_instance("bqp100")
        assert known_opt == 3955
        assert inst.n_vars == 100

        rng = np.random.default_rng(999)
        pop = rng.integers(0, 2, size=(30, 100), dtype=int)

        set_cython_acceleration(False)
        py_vals = inst.evaluate(pop)

        set_cython_acceleration(True)
        cy_vals = inst.evaluate(pop)

        np.testing.assert_allclose(cy_vals, py_vals, atol=1e-11)

    def test_ubqp_delta_evaluation(self):
        inst, _ = load_ubqp_benchmark_instance("bqp100")
        rng = np.random.default_rng(42)
        sol = rng.integers(0, 2, size=inst.n_vars, dtype=int)

        f_base = inst.evaluate(sol)[0]

        # Verify delta for every single bit flip in the problem
        for k in range(inst.n_vars):
            # Compute reference delta via full re-evaluation
            sol_flipped = sol.copy()
            sol_flipped[k] = 1 - sol_flipped[k]
            f_flipped = inst.evaluate(sol_flipped)[0]
            true_delta = f_flipped - f_base

            # Compute via delta_evaluate
            cy_delta = inst.delta_evaluate(sol, k)
            assert abs(cy_delta - true_delta) < 1e-11, (
                f"Delta mismatch on bit {k}: true={true_delta}, cy={cy_delta}"
            )

    def test_ubqp_all_1flip_deltas(self):
        inst, _ = load_ubqp_benchmark_instance("bqp100")
        inst._ensure_c_data()
        edge_i, edge_j, weights, diag, adj_offsets, adj_degrees, adj_neighbors, adj_weights = inst._c_data[0]

        rng = np.random.default_rng(42)
        sol = np.ascontiguousarray(rng.integers(0, 2, size=inst.n_vars), dtype=np.int64)

        all_deltas = np.zeros(inst.n_vars, dtype=np.float64)
        c_problems.c_ubqp_all_1flip_deltas(
            sol, diag, adj_offsets, adj_degrees, adj_neighbors, adj_weights, all_deltas
        )

        for k in range(inst.n_vars):
            single_delta = inst.delta_evaluate(sol, k)
            assert abs(all_deltas[k] - single_delta) < 1e-11


@pytest.mark.skipif(not has_c_problems(), reason="c_problems extension unavailable")
class TestIsingEquivalence:
    """Tests for Ising spin glass evaluation and delta-evaluations."""

    def test_ising_benchmark_instances(self):
        for inst_name in ["SG_100_1", "SG_100_2"]:
            n_vars, lattice, inter, opt = load_ising_benchmark_instance(inst_name)
            assert n_vars == 100
            # corrected known optima (see tests/test_release_bugfixes.py)
            assert opt == {"SG_100_1": 136, "SG_100_2": 142}[inst_name]

            rng = np.random.default_rng(42)
            pop = rng.integers(0, 2, size=(30, n_vars), dtype=int)

            set_cython_acceleration(False)
            py_single = eval_ising(pop[0], lattice, inter)
            py_pop = eval_ising(pop, lattice, inter)

            set_cython_acceleration(True)
            cy_single = eval_ising(pop[0], lattice, inter)
            cy_pop = eval_ising(pop, lattice, inter)

            assert abs(cy_single - py_single) < 1e-11
            np.testing.assert_allclose(cy_pop, py_pop, atol=1e-11)

    def test_ising_delta_evaluation(self):
        n_vars, lattice, inter, _ = load_ising_benchmark_instance("SG_100_1")
        rng = np.random.default_rng(123)
        ind = rng.integers(0, 2, size=n_vars, dtype=int)

        base_val = eval_ising(ind, lattice, inter)

        # Check all 100 spins
        for k in range(n_vars):
            ind_flipped = ind.copy()
            ind_flipped[k] = 1 - ind_flipped[k]
            true_delta = eval_ising(ind_flipped, lattice, inter) - base_val

            cy_delta = eval_ising_delta(ind, k, lattice, inter)
            assert abs(cy_delta - true_delta) < 1e-11, (
                f"Ising delta mismatch on spin {k}: true={true_delta}, cy={cy_delta}"
            )


@pytest.mark.skipif(not has_c_problems(), reason="c_problems extension unavailable")
class TestNKLandscapeEquivalence:
    """Tests for NK landscape evaluation."""

    @pytest.mark.parametrize("n_vars", [20, 50])
    @pytest.mark.parametrize("k", [2, 4])
    def test_circular_nk_landscape(self, n_vars, k):
        nk = NKLandscape(n_vars=n_vars, k=k, random_seed=42)
        rng = np.random.default_rng(42)
        pop = rng.integers(0, 2, size=(30, n_vars), dtype=int)

        set_cython_acceleration(False)
        py_single = nk.evaluate(pop[0])
        py_pop = nk.evaluate_population(pop)

        set_cython_acceleration(True)
        cy_single = nk.evaluate(pop[0])
        cy_pop = nk.evaluate_population(pop)

        assert abs(cy_single - py_single) < 1e-11
        np.testing.assert_allclose(cy_pop, py_pop, atol=1e-11)

    def test_nk_s1_consecutive_optimum(self):
        nk_s1 = generate_nk_s1(n_vars=25, k=5, random_seed=123, compute_optimum=True)
        assert nk_s1.optimum is not None
        assert nk_s1.optimum_solution is not None

        set_cython_acceleration(False)
        eval_py = nk_s1.evaluate(nk_s1.optimum_solution)

        set_cython_acceleration(True)
        eval_cy = nk_s1.evaluate(nk_s1.optimum_solution)

        assert abs(eval_py - nk_s1.optimum) < 1e-6
        assert abs(eval_cy - nk_s1.optimum) < 1e-6
        assert abs(eval_cy - eval_py) < 1e-11
