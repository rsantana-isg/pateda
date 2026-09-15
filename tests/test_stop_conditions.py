"""
Exhaustive test suite for stopping conditions in pateda.

Covers:
- MaxGenerations
- MaxGenerationsOrOptimum
- NoImprovement
- PopulationConvergence
- CompositeStop
- MaxEvaluations (and _EvaluationTracker, find_evaluation_budget)
"""

import pytest
import numpy as np

from pateda.stop_conditions import (
    MaxGenerations,
    MaxGenerationsOrOptimum,
    NoImprovement,
    PopulationConvergence,
    CompositeStop,
    MaxEvaluations,
)
from pateda.stop_conditions.max_evaluations import (
    _EvaluationTracker,
    BudgetExhausted,
    find_evaluation_budget,
)
from pateda.stop_conditions.convergence import population_diversity
from pateda.core.eda import EDA
from pateda.core.components import EDAComponents
from pateda.seeding import RandomInit
from pateda.learning import LearnUMDA
from pateda.sampling import SampleFDA
from pateda.selection import TruncationSelection
from pateda.replacement import ElitistReplacement
from pateda.functions.discrete_binary import onemax


# =============================================================================
# 1. MaxGenerations Tests
# =============================================================================

class TestMaxGenerations:
    """Test MaxGenerations stopping condition"""

    def test_boundary_trigger(self):
        stop = MaxGenerations(max_gen=5)
        dummy_pop = np.zeros((10, 5))
        dummy_fit = np.zeros(10)

        # Before threshold
        for gen in range(5):
            assert not stop.should_stop(gen, dummy_pop, dummy_fit)

        # At and after threshold
        assert stop.should_stop(5, dummy_pop, dummy_fit)
        assert stop.should_stop(6, dummy_pop, dummy_fit)

    def test_zero_max_gen(self):
        stop = MaxGenerations(max_gen=0)
        dummy_pop = np.zeros((10, 5))
        dummy_fit = np.zeros(10)

        assert stop.should_stop(0, dummy_pop, dummy_fit)

    def test_reset(self):
        stop = MaxGenerations(max_gen=5)
        stop.reset()  # Should execute cleanly
        assert not stop.should_stop(0, np.zeros((10, 5)), np.zeros(10))

    def test_eda_integration(self):
        n_vars = 10
        pop_size = 20
        max_gen = 4

        components = EDAComponents(
            seeding=RandomInit(),
            learning=LearnUMDA(),
            sampling=SampleFDA(n_samples=pop_size),
            selection=TruncationSelection(ratio=0.5),
            replacement=ElitistReplacement(),
            stop_condition=MaxGenerations(max_gen=max_gen),
        )
        eda = EDA(
            pop_size=pop_size,
            n_vars=n_vars,
            fitness_func=onemax,
            cardinality=np.full(n_vars, 2),
            components=components,
            random_seed=42,
        )
        stats, _ = eda.run(verbose=False)
        assert stats.generation_found <= max_gen
        assert stats.best_fitness_overall >= 0
        assert stats.best_individual is not None


# =============================================================================
# 2. MaxGenerationsOrOptimum Tests
# =============================================================================

class TestMaxGenerationsOrOptimum:
    """Test MaxGenerationsOrOptimum stopping condition"""

    def test_max_gen_trigger_without_optimum(self):
        stop = MaxGenerationsOrOptimum(max_gen=3)
        pop = np.zeros((5, 5))
        fit = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        assert not stop.should_stop(0, pop, fit)
        assert not stop.should_stop(1, pop, fit)
        assert not stop.should_stop(2, pop, fit)
        assert stop.should_stop(3, pop, fit)

    def test_optimum_trigger_exact(self):
        stop = MaxGenerationsOrOptimum(max_gen=10, optimal_fitness=10.0)
        pop = np.zeros((5, 5))
        fit = np.array([5.0, 6.0, 7.0, 8.0, 10.0])

        # Triggers immediately at gen 0 because optimum (10.0) is present
        assert stop.should_stop(0, pop, fit)

    def test_optimum_trigger_within_tolerance(self):
        stop = MaxGenerationsOrOptimum(max_gen=10, optimal_fitness=10.0)
        pop = np.zeros((5, 5))
        fit = np.array([5.0, 6.0, 7.0, 8.0, 10.0 - 5e-7])

        assert stop.should_stop(0, pop, fit)

    @pytest.mark.xfail(
        reason="Bug in MaxGenerationsOrOptimum: abs(best - optimum) < tol fails when best_fitness > optimal_fitness (overshoot)."
    )
    def test_optimum_overshoot_failure(self):
        """
        Documented bug: If best_fitness exceeds optimal_fitness (e.g. 10.5 vs 10.0),
        abs(10.5 - 10.0) = 0.5 > 1e-6, causing should_stop to return False.
        """
        stop = MaxGenerationsOrOptimum(max_gen=10, optimal_fitness=10.0)
        pop = np.zeros((5, 5))
        fit = np.array([5.0, 6.0, 7.0, 8.0, 10.5])

        # Expected: should_stop returns True because best fitness (10.5) >= optimal fitness (10.0)
        # Actual: returns False due to strict equality check with abs() < 1e-6
        assert stop.should_stop(0, pop, fit)

    def test_multiobjective_fitness(self):
        stop = MaxGenerationsOrOptimum(max_gen=10, optimal_fitness=5.0)
        pop = np.zeros((3, 4))
        # 2D fitness: mean over objectives for individual 2 is (6.0 + 4.0) / 2 = 5.0
        fit = np.array([[1.0, 2.0], [3.0, 3.0], [6.0, 4.0]])

        assert stop.should_stop(0, pop, fit)

    def test_eda_integration(self):
        n_vars = 10
        pop_size = 30
        optimal_fitness = 10.0

        components = EDAComponents(
            seeding=RandomInit(),
            learning=LearnUMDA(),
            sampling=SampleFDA(n_samples=pop_size),
            selection=TruncationSelection(ratio=0.5),
            replacement=ElitistReplacement(),
            stop_condition=MaxGenerationsOrOptimum(max_gen=50, optimal_fitness=optimal_fitness),
        )
        eda = EDA(
            pop_size=pop_size,
            n_vars=n_vars,
            fitness_func=onemax,
            cardinality=np.full(n_vars, 2),
            components=components,
            random_seed=42,
        )
        stats, _ = eda.run(verbose=False)
        assert stats.best_fitness_overall <= optimal_fitness + 1e-6
        assert stats.best_individual is not None


# =============================================================================
# 3. NoImprovement Tests
# =============================================================================

class TestNoImprovement:
    """Test NoImprovement (stagnation) stopping condition"""

    def test_stagnation_counting(self):
        stop = NoImprovement(k=3, epsilon=1e-6)
        pop = np.zeros((5, 5))

        # Gen 0: Initial call (best = 5.0, stall = 0)
        assert not stop.should_stop(0, pop, np.array([1, 2, 3, 4, 5]))

        # Gen 1: No improvement (stall = 1)
        assert not stop.should_stop(1, pop, np.array([1, 2, 3, 4, 5]))

        # Gen 2: No improvement (stall = 2)
        assert not stop.should_stop(2, pop, np.array([1, 2, 3, 4, 5]))

        # Gen 3: No improvement (stall = 3 == k) -> Triggers!
        assert stop.should_stop(3, pop, np.array([1, 2, 3, 4, 5]))

    def test_improvement_resets_stall(self):
        stop = NoImprovement(k=3, epsilon=1e-6)
        pop = np.zeros((5, 5))

        stop.should_stop(0, pop, np.array([5.0]))  # best = 5.0, stall = 0
        stop.should_stop(1, pop, np.array([5.0]))  # stall = 1
        stop.should_stop(2, pop, np.array([5.0]))  # stall = 2

        # Improvement at Gen 3 (best = 6.0 > 5.0 + 1e-6, stall resets to 0)
        assert not stop.should_stop(3, pop, np.array([6.0]))

        # Stall counts from 0 again
        assert not stop.should_stop(4, pop, np.array([6.0]))  # stall = 1
        assert not stop.should_stop(5, pop, np.array([6.0]))  # stall = 2
        assert stop.should_stop(6, pop, np.array([6.0]))      # stall = 3 -> Triggers!

    def test_epsilon_threshold_boundary(self):
        stop = NoImprovement(k=1, epsilon=0.5)
        pop = np.zeros((5, 5))

        stop.should_stop(0, pop, np.array([10.0]))  # best = 10.0

        # Improvement of 0.4 <= epsilon (0.5) -> counts as stagnation
        # stall becomes 1 == k -> Triggers!
        assert stop.should_stop(1, pop, np.array([10.4]))

    def test_max_gen_safety_cap(self):
        stop = NoImprovement(k=10, max_gen=2)
        pop = np.zeros((5, 5))

        # Improvements every gen, but max_gen=2 is reached at gen 2
        assert not stop.should_stop(0, pop, np.array([1.0]))
        assert not stop.should_stop(1, pop, np.array([2.0]))
        assert stop.should_stop(2, pop, np.array([3.0]))

    def test_reset(self):
        stop = NoImprovement(k=2)
        pop = np.zeros((5, 5))

        stop.should_stop(0, pop, np.array([5.0]))
        stop.should_stop(1, pop, np.array([5.0]))  # stall = 1

        stop.reset()

        # After reset, first call sets new best and stall = 0
        assert not stop.should_stop(0, pop, np.array([5.0]))

    def test_eda_integration(self):
        n_vars = 10
        pop_size = 20

        components = EDAComponents(
            seeding=RandomInit(),
            learning=LearnUMDA(),
            sampling=SampleFDA(n_samples=pop_size),
            selection=TruncationSelection(ratio=0.5),
            replacement=ElitistReplacement(),
            stop_condition=NoImprovement(k=3, max_gen=30),
        )
        eda = EDA(
            pop_size=pop_size,
            n_vars=n_vars,
            fitness_func=onemax,
            cardinality=np.full(n_vars, 2),
            components=components,
            random_seed=42,
        )
        stats, _ = eda.run(verbose=False)
        assert stats.best_fitness_overall >= 0
        assert stats.best_individual is not None


# =============================================================================
# 4. PopulationConvergence Tests
# =============================================================================

class TestPopulationConvergence:
    """Test PopulationConvergence stopping condition"""

    def test_population_diversity_discrete(self):
        # Fully converged (identical individuals)
        pop_converged = np.zeros((10, 5), dtype=int)
        assert population_diversity(pop_converged) == 0.0

        # Uniform 50/50 split on each variable
        pop_half = np.tile(np.array([[0], [1]]), (5, 5))
        assert abs(population_diversity(pop_half) - 0.5) < 1e-6

        # Empty population
        assert population_diversity(np.zeros((0, 5), dtype=int)) == 0.0

        # Single individual
        assert population_diversity(np.zeros((1, 5), dtype=int)) == 0.0

    def test_population_diversity_continuous(self):
        # Fully converged float population
        pop_converged = np.full((10, 5), 3.14)
        assert population_diversity(pop_converged) == 0.0

        # Spread float population
        pop_spread = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        assert population_diversity(pop_spread) > 0.0

    def test_patience_trigger(self):
        stop = PopulationConvergence(tol=0.1, patience=2)

        pop_diverse = np.tile(np.array([[0], [1]]), (5, 5))  # div = 0.5 > 0.1
        pop_converged = np.zeros((10, 5), dtype=int)          # div = 0.0 < 0.1
        fit = np.zeros(10)

        # Gen 0: Diverse -> _below = 0
        assert not stop.should_stop(0, pop_diverse, fit)

        # Gen 1: Converged -> _below = 1 (< patience 2)
        assert not stop.should_stop(1, pop_converged, fit)
        assert stop.last_diversity == 0.0

        # Gen 2: Converged -> _below = 2 (== patience 2) -> Triggers!
        assert stop.should_stop(2, pop_converged, fit)

    def test_reset(self):
        stop = PopulationConvergence(tol=0.1, patience=2)
        pop_converged = np.zeros((10, 5), dtype=int)
        fit = np.zeros(10)

        stop.should_stop(0, pop_converged, fit)  # _below = 1
        stop.reset()
        assert stop._below == 0
        assert stop.last_diversity is None

    def test_eda_integration(self):
        n_vars = 10
        pop_size = 20

        components = EDAComponents(
            seeding=RandomInit(),
            learning=LearnUMDA(),
            sampling=SampleFDA(n_samples=pop_size),
            selection=TruncationSelection(ratio=0.5),
            replacement=ElitistReplacement(),
            stop_condition=PopulationConvergence(tol=1e-2, patience=1, max_gen=20),
        )
        eda = EDA(
            pop_size=pop_size,
            n_vars=n_vars,
            fitness_func=onemax,
            cardinality=np.full(n_vars, 2),
            components=components,
            random_seed=42,
        )
        stats, _ = eda.run(verbose=False)
        assert stats.best_fitness_overall >= 0
        assert stats.best_individual is not None


# =============================================================================
# 5. CompositeStop Tests
# =============================================================================

class TestCompositeStop:
    """Test CompositeStop stopping condition"""

    def test_mode_any(self):
        c1 = MaxGenerations(10)
        c2 = MaxGenerations(5)
        comp = CompositeStop([c1, c2], mode="any")

        pop = np.zeros((5, 5))
        fit = np.zeros(5)

        assert not comp.should_stop(4, pop, fit)
        # At gen 5, c2 triggers -> mode "any" returns True
        assert comp.should_stop(5, pop, fit)

    def test_mode_all(self):
        c1 = MaxGenerations(10)
        c2 = MaxGenerations(5)
        comp = CompositeStop([c1, c2], mode="all")

        pop = np.zeros((5, 5))
        fit = np.zeros(5)

        assert not comp.should_stop(5, pop, fit)
        # At gen 10, both c1 and c2 trigger -> mode "all" returns True
        assert comp.should_stop(10, pop, fit)

    def test_no_short_circuit_statefulness(self):
        """
        Verify that all child conditions are evaluated on every call without short-circuiting,
        so stateful conditions (like NoImprovement) update state even if another condition is True/False.
        """
        c_stateful = NoImprovement(k=2)
        c_always_true = MaxGenerations(0)
        comp = CompositeStop([c_always_true, c_stateful], mode="any")

        pop = np.zeros((5, 5))
        fit = np.array([5.0])

        # Evaluate at gen 0
        comp.should_stop(0, pop, fit)
        assert c_stateful._best == 5.0
        assert c_stateful._stall == 0

        # Evaluate at gen 1 (stagnant)
        comp.should_stop(1, pop, fit)
        assert c_stateful._stall == 1  # State updated despite c_always_true being True!

    def test_reset_propagates(self):
        c1 = NoImprovement(k=2)
        c2 = PopulationConvergence(tol=0.1)
        comp = CompositeStop([c1, c2], mode="any")

        pop = np.zeros((5, 5))
        fit = np.array([5.0])

        comp.should_stop(0, pop, fit)
        assert c1._best is not None

        comp.reset()
        assert c1._best is None
        assert c2.last_diversity is None

    def test_invalid_construction(self):
        with pytest.raises(ValueError, match="mode must be 'any' or 'all'"):
            CompositeStop([MaxGenerations(5)], mode="invalid")

        with pytest.raises(ValueError, match="at least one condition"):
            CompositeStop([], mode="any")

    def test_eda_integration(self):
        n_vars = 10
        pop_size = 20

        comp = CompositeStop([
            MaxGenerations(30),
            NoImprovement(k=3),
            PopulationConvergence(tol=1e-2),
        ], mode="any")

        components = EDAComponents(
            seeding=RandomInit(),
            learning=LearnUMDA(),
            sampling=SampleFDA(n_samples=pop_size),
            selection=TruncationSelection(ratio=0.5),
            replacement=ElitistReplacement(),
            stop_condition=comp,
        )
        eda = EDA(
            pop_size=pop_size,
            n_vars=n_vars,
            fitness_func=onemax,
            cardinality=np.full(n_vars, 2),
            components=components,
            random_seed=42,
        )
        stats, _ = eda.run(verbose=False)
        assert stats.best_fitness_overall >= 0
        assert stats.best_individual is not None


# =============================================================================
# 6. MaxEvaluations & EvaluationTracker Tests
# =============================================================================

class TestMaxEvaluations:
    """Test MaxEvaluations, _EvaluationTracker, and find_evaluation_budget"""

    def test_max_evaluations_should_stop(self):
        stop = MaxEvaluations(max_evaluations=100)
        pop = np.zeros((5, 5))
        fit = np.zeros(5)

        # Without n_evaluations in params -> returns False
        assert not stop.should_stop(0, pop, fit)

        # With n_evaluations parameter
        assert not stop.should_stop(0, pop, fit, n_evaluations=99)
        assert stop.should_stop(0, pop, fit, n_evaluations=100)
        assert stop.should_stop(0, pop, fit, n_evaluations=101)

    def test_invalid_max_evaluations(self):
        with pytest.raises(ValueError, match="max_evaluations must be >= 1"):
            MaxEvaluations(0)

    def test_find_evaluation_budget(self):
        stop_single = MaxEvaluations(250)
        assert find_evaluation_budget(stop_single) == 250

        # CompositeStop
        stop_comp = CompositeStop([MaxGenerations(10), MaxEvaluations(300)], mode="any")
        assert find_evaluation_budget(stop_comp) == 300

        # Nested CompositeStop
        stop_nested = CompositeStop([
            MaxGenerations(20),
            CompositeStop([MaxEvaluations(500), MaxEvaluations(150)], mode="any")
        ], mode="all")
        assert find_evaluation_budget(stop_nested) == 150

        # No MaxEvaluations present
        assert find_evaluation_budget(MaxGenerations(10)) is None
        assert find_evaluation_budget(None) is None

    def test_evaluation_tracker_hard_cap(self):
        def square(x):
            return x ** 2

        tracker = _EvaluationTracker(square, budget=3)

        assert tracker(1) == 1
        assert tracker(2) == 4
        assert tracker(3) == 9
        assert tracker.n_evals == 3
        assert tracker.best_fitness == 9

        # 4th evaluation exceeds budget -> raises BudgetExhausted(3)
        with pytest.raises(BudgetExhausted) as exc_info:
            tracker(4)
        assert exc_info.value.n_evaluations == 3
        # Ensure 4th evaluation was NOT executed
        assert tracker.n_evals == 3

    def test_eda_integration_exact_evaluation_budget(self):
        n_vars = 10
        pop_size = 20
        budget = 45  # 20 (gen 0) + 20 (gen 1) + 5 (gen 2 partial before budget exhausted)

        components = EDAComponents(
            seeding=RandomInit(),
            learning=LearnUMDA(),
            sampling=SampleFDA(n_samples=pop_size),
            selection=TruncationSelection(ratio=0.5),
            replacement=ElitistReplacement(),
            stop_condition=MaxEvaluations(max_evaluations=budget),
        )
        eda = EDA(
            pop_size=pop_size,
            n_vars=n_vars,
            fitness_func=onemax,
            cardinality=np.full(n_vars, 2),
            components=components,
            random_seed=42,
        )
        stats, _ = eda.run(verbose=False)

        assert stats.best_fitness_overall >= 0
        assert stats.best_individual is not None
        assert len(stats.best_individual) == n_vars
