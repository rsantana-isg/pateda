"""
Phase 4 Equivalence and Correctness Tests: Local Search Optimization Operators.

Validates that:
1. Discrete greedy search in Cython preserves non-worsening property across discrete domains.
2. Deterministic hill climbing (DHC) produces identical trajectories with identical seeds.
3. First improvement hill climbing produces valid monotonic improvements within budget.
4. Pure C UBQP local search achieves guaranteed local optimality (all 1-bit neighbors <= f_best).
"""

import pytest
import numpy as np

from pateda._accelerated import (
    has_cython,
    has_c_local_search,
    has_c_problems,
    set_cython_acceleration,
    c_local_search,
)
from pateda.local_optimization.discrete_greedy_search import DiscreteGreedySearch
from pateda.local_optimization.hill_climbing import (
    DeterministicHillClimber,
    FirstImprovementHillClimber,
    StochasticHillClimber,
)
from pateda.functions.discrete_binary.problems.ubqp import load_ubqp_benchmark_instance


def sphere_fitness(x: np.ndarray) -> float:
    """Negative sphere function (maximize -> optimum at 0)."""
    return -float(np.sum(x ** 2))


def onepoint_fitness(x: np.ndarray) -> float:
    """Sum of bits (OneMax)."""
    return float(np.sum(x))


@pytest.mark.skipif(not has_c_local_search(), reason="c_local_search extension unavailable")
class TestDiscreteGreedySearchEquivalence:
    """Tests for DiscreteGreedySearch with in-place mutation and rollback."""

    @pytest.mark.parametrize("cardinality_val", [2, 4, 8])
    def test_greedy_search_monotonicity(self, cardinality_val):
        n_vars = 20
        n_ind = 10
        card = np.full(n_vars, cardinality_val, dtype=int)
        rng = np.random.default_rng(42)
        pop = rng.integers(0, cardinality_val, size=(n_ind, n_vars), dtype=int)
        fit = np.array([sphere_fitness(x) for x in pop])

        set_cython_acceleration(True)
        greedy = DiscreteGreedySearch(trials=100, num_flips=1)
        opt_pop, opt_fit = greedy.optimize(pop, fit, sphere_fitness, card, seed=123)

        assert opt_pop.shape == pop.shape
        assert opt_fit.shape == fit.shape
        # Assert non-worsening guarantee
        assert np.all(opt_fit >= fit), f"Worsened: {opt_fit - fit}"
        # Assert valid domains
        for i in range(n_vars):
            assert np.all(opt_pop[:, i] >= 0)
            assert np.all(opt_pop[:, i] < cardinality_val)

    def test_greedy_search_multi_flips(self):
        n_vars = 30
        card = np.full(n_vars, 2, dtype=int)
        rng = np.random.default_rng(99)
        pop = rng.integers(0, 2, size=(5, n_vars), dtype=int)
        fit = np.array([onepoint_fitness(x) for x in pop])

        set_cython_acceleration(True)
        greedy = DiscreteGreedySearch(trials=80, num_flips=2)
        opt_pop, opt_fit = greedy.optimize(pop, fit, onepoint_fitness, card, seed=456)

        assert np.all(opt_fit >= fit)


@pytest.mark.skipif(not has_c_local_search(), reason="c_local_search extension unavailable")
class TestBudgetedHillClimberEquivalence:
    """Tests for budgeted hill climbers (DHC, FirstImprovement)."""

    def test_dhc_exact_reproducibility(self):
        n_vars = 15
        card = np.full(n_vars, 2, dtype=int)
        rng = np.random.default_rng(77)
        pop = rng.integers(0, 2, size=(3, n_vars), dtype=int)
        fit = np.array([sphere_fitness(x) for x in pop])

        # Python reference
        set_cython_acceleration(False)
        dhc_py = DeterministicHillClimber(evaluation_budget=100, seed=42)
        py_pop, py_fit = dhc_py.optimize(pop, fit, sphere_fitness, card)

        # Cython accelerated
        set_cython_acceleration(True)
        dhc_cy = DeterministicHillClimber(evaluation_budget=100, seed=42)
        cy_pop, cy_fit = dhc_cy.optimize(pop, fit, sphere_fitness, card)

        np.testing.assert_array_equal(cy_pop, py_pop)
        np.testing.assert_allclose(cy_fit, py_fit, atol=1e-11)

    def test_first_improvement_monotonicity(self):
        n_vars = 25
        card = np.full(n_vars, 3, dtype=int)
        rng = np.random.default_rng(101)
        pop = rng.integers(0, 3, size=(5, n_vars), dtype=int)
        fit = np.array([sphere_fitness(x) for x in pop])

        set_cython_acceleration(True)
        fhc = FirstImprovementHillClimber(evaluation_budget=150, seed=555)
        opt_pop, opt_fit = fhc.optimize(pop, fit, sphere_fitness, card)

        assert np.all(opt_fit >= fit)


@pytest.mark.skipif(not (has_c_local_search() and has_c_problems()), reason="c_local_search / c_problems unavailable")
class TestUBQPLocalOptimality:
    """Tests for pure C UBQP local search kernel."""

    def test_ubqp_reaches_true_local_optimum(self):
        inst, known_opt = load_ubqp_benchmark_instance("bqp100")
        inst._ensure_c_data()
        edge_i, edge_j, weights, diag, adj_offsets, adj_degrees, adj_neighbors, adj_weights = inst._c_data[0]

        rng = np.random.default_rng(42)
        x_init = rng.integers(0, 2, size=inst.n_vars, dtype=np.int64)
        f_init = float(inst.evaluate(x_init)[0])

        best_x, best_f, n_evals = c_local_search.c_ubqp_1flip_local_search(
            x_init,
            f_init,
            diag,
            adj_offsets,
            adj_degrees,
            adj_neighbors,
            adj_weights,
            max_evals=10000,
            first_improvement=0,
        )

        # 1. Assert significant improvement from random start
        assert best_f > f_init, f"Did not improve: initial {f_init}, final {best_f}"

        # 2. Assert fitness equals exact full re-evaluation
        f_verify = float(inst.evaluate(best_x)[0])
        assert abs(best_f - f_verify) < 1e-10, f"Fitness mismatch: {best_f} vs {f_verify}"

        # 3. Assert true local optimality: no 1-bit flip improves best_x
        for k in range(inst.n_vars):
            delta = inst.delta_evaluate(best_x, k)
            assert delta <= 1e-9, f"Bit {k} still improves by delta={delta}!"
