"""
Equivalence tests for RMHC local search and truncation selection.

Validates:
1. StochasticHillClimber (RMHC) monotonically improves/preserves fitness and respects evaluation budgets.
2. c_truncation_select correctly selects the highest-fitness individuals equivalent to partial/full sorting.
"""

import pytest
import numpy as np

from pateda._accelerated import (
    has_c_local_search,
    has_c_tournament,
    c_tournament,
    set_cython_acceleration,
)
from pateda.local_optimization.hill_climbing import StochasticHillClimber
from pateda.selection.truncation import TruncationSelection
from pateda.functions.discrete_binary.toy_functions.onemax import onemax


@pytest.mark.skipif(not has_c_local_search(), reason="c_local_search extension unavailable")
class TestStochasticHillClimberEquivalence:
    """Tests for StochasticHillClimber (RMHC)."""

    def test_stochastic_hill_climber_budget_and_improvement(self):
        n_vars = 30
        pop_size = 10
        cardinality = np.full(n_vars, 2, dtype=int)
        rng = np.random.default_rng(42)
        init_pop = rng.integers(0, 2, size=(pop_size, n_vars), dtype=int)
        init_fitness = np.array([onemax(x) for x in init_pop])

        eval_budget = 200
        climber = StochasticHillClimber(
            subset_fraction=1.0,
            evaluation_budget=eval_budget,
            per_solution_budget=50,
        )

        for cython_flag in [False, True]:
            set_cython_acceleration(cython_flag)
            eval_count = 0

            def counting_evaluator(x):
                nonlocal eval_count
                eval_count += 1
                return onemax(x)

            new_pop, new_fitness = climber.optimize(
                population=init_pop.copy(),
                fitness=init_fitness.copy(),
                fitness_func=counting_evaluator,
                cardinality=cardinality,
                rng=np.random.default_rng(123),
            )

            # Budget must be strictly respected
            assert eval_count <= eval_budget

            # Fitness must never decrease
            assert np.all(new_fitness >= init_fitness)


@pytest.mark.skipif(not has_c_tournament(), reason="c_tournament extension unavailable")
class TestTruncationSelectionEquivalence:
    """Tests for TruncationSelection fast path."""

    @pytest.mark.parametrize("pop_size", [20, 100, 500])
    @pytest.mark.parametrize("ratio", [0.1, 0.3, 0.5, 0.8])
    def test_truncation_selection_equivalence(self, pop_size, ratio):
        rng = np.random.default_rng(42)
        n_vars = 15
        pop = rng.integers(0, 2, size=(pop_size, n_vars), dtype=int)
        # Unique fitness values to test exact indexing
        fitness = rng.permutation(pop_size).astype(float)

        sel = TruncationSelection(ratio=ratio)

        set_cython_acceleration(False)
        py_pop, py_fit = sel.select(population=pop, fitness=fitness)

        set_cython_acceleration(True)
        cy_pop, cy_fit = sel.select(population=pop, fitness=fitness)

        np.testing.assert_array_equal(cy_fit, py_fit)
        np.testing.assert_array_equal(cy_pop, py_pop)

    def test_truncation_multi_objective(self):
        rng = np.random.default_rng(43)
        pop_size = 50
        n_vars = 10
        pop = rng.integers(0, 2, size=(pop_size, n_vars), dtype=int)
        fitness = rng.uniform(0.0, 100.0, size=(pop_size, 3))

        sel = TruncationSelection(ratio=0.4)

        set_cython_acceleration(False)
        py_pop, py_fit = sel.select(population=pop, fitness=fitness)

        set_cython_acceleration(True)
        cy_pop, cy_fit = sel.select(population=pop, fitness=fitness)

        np.testing.assert_allclose(cy_fit, py_fit, atol=1e-11)
        np.testing.assert_array_equal(cy_pop, py_pop)
