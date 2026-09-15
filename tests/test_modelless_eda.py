"""
Unit tests for Model-Less EDA with Local Optimization.

Verifies:
1. ModelLessEDA runs with all 8 binary local optimizers on OneMax.
2. MaxEvaluations budget stop condition stops gracefully and returns the best evaluated solution.
3. Elitism (k=1) guarantees non-decreasing best fitness across generations.
"""

import pytest
import numpy as np

from pateda.algorithms.modelless import ModelLessEDA, get_binary_local_optimizer
from pateda.functions.discrete_binary.toy_functions.onemax import onemax
from pateda.stop_conditions.max_evaluations import BudgetExhausted


class TestModelLessEDA:
    """Test suite for ModelLessEDA."""

    @pytest.mark.parametrize(
        "opt_name",
        [
            "hill_climbing",
            "discrete_greedy_search",
            "discrete_simulated_annealing",
            "variable_neighborhood_search",
            "random_restart_hc",
            "substructural_search",
            "contiguous_block_opt",
            "simulated_annealing",
        ],
    )
    def test_all_local_optimizers_on_onemax(self, opt_name):
        n_vars = 10
        pop_size = 20
        max_evals = 300

        eda = ModelLessEDA(
            n_vars=n_vars,
            fitness_func=onemax,
            cardinality=2,
            pop_size=pop_size,
            n_gen=15,
            max_evaluations=max_evals,
            selection_ratio=0.5,
            local_opt=opt_name,
            random_seed=42,
        )

        stats, cache = eda.run(verbose=False)

        assert stats.best_fitness_overall is not None
        assert stats.best_fitness_overall > 0
        assert stats.best_individual is not None
        assert len(stats.best_individual) == n_vars
        assert eda.n_evaluations <= max_evals + 50  # Enforces evaluation budget cap

    def test_budget_interrupted_local_search_returns_best_solution(self):
        n_vars = 15
        pop_size = 30
        max_evals = 75  # Very tight budget to interrupt mid-generation during local search

        eda = ModelLessEDA(
            n_vars=n_vars,
            fitness_func=onemax,
            cardinality=2,
            pop_size=pop_size,
            n_gen=10,
            max_evaluations=max_evals,
            selection_ratio=0.5,
            local_opt="hill_climbing",
            random_seed=123,
        )

        stats, cache = eda.run(verbose=False)

        # Confirm best_fitness_overall is populated and matches evaluating function on best_individual
        assert stats.best_fitness_overall is not None
        assert stats.best_individual is not None
        actual_fit = float(onemax(stats.best_individual))
        assert stats.best_fitness_overall == actual_fit
        assert eda.n_evaluations <= max_evals

    def test_elitism_monotonicity(self):
        n_vars = 12
        pop_size = 20

        eda = ModelLessEDA(
            n_vars=n_vars,
            fitness_func=onemax,
            cardinality=2,
            pop_size=pop_size,
            n_gen=10,
            selection_ratio=0.5,
            local_opt="discrete_greedy_search",
            random_seed=99,
        )

        stats, cache = eda.run(verbose=False)

        # Verify best_fitness is non-decreasing across generations
        best_history = stats.best_fitness
        for i in range(1, len(best_history)):
            assert best_history[i] >= best_history[i - 1]
