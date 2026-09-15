"""Tests for the evaluation-budget stopping condition (Problem P7).

Covers:
* the budget is a hard cap (the EDA performs at most ``max_evaluations`` and
  never more), including when the budget is reached mid-population;
* local-optimizer evaluations count toward the budget;
* the best solution/fitness is always returned, even for an interrupted run;
* composition with other conditions via CompositeStop;
* the find_evaluation_budget helper and MaxEvaluations edge cases.
"""
import numpy as np
import pytest

from pateda import UMDA
from pateda.stop_conditions import MaxEvaluations, MaxGenerations, CompositeStop
from pateda.stop_conditions.max_evaluations import (
    _EvaluationTracker, BudgetExhausted, find_evaluation_budget,
)


def onemax(x):
    return float(np.sum(x))


def _run(stop, n=20, pop=30, n_gen=100, seed=1, local_opt=None):
    alg = UMDA(n_vars=n, cardinality=2, fitness_func=onemax, pop_size=pop,
               n_gen=n_gen, random_seed=seed)
    alg._eda.components.stop_condition = stop
    if local_opt is not None:
        alg._eda.components.local_opt = local_opt
    stats, _ = alg.run(verbose=False)
    return alg._eda, stats


# --------------------------------------------------------------------------- #
# Hard cap: never exceeds the budget, including mid-population.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("budget", [1, 17, 30, 37, 130, 500])
def test_budget_is_a_hard_cap(budget):
    eda, stats = _run(MaxEvaluations(budget), pop=30)
    assert eda.n_evaluations <= budget
    # With no generation limit the run consumes the whole budget exactly.
    assert eda.n_evaluations == budget
    # Best is always returned, even when the budget (<30) interrupts gen 0.
    assert stats.best_individual is not None
    assert stats.best_fitness_overall is not None


def test_best_individual_matches_reported_fitness():
    eda, stats = _run(MaxEvaluations(25), pop=40)   # 25 < 40 -> interrupts gen 0
    assert eda.n_evaluations == 25
    assert onemax(stats.best_individual) == stats.best_fitness_overall


def test_budget_one_returns_a_solution():
    eda, stats = _run(MaxEvaluations(1), pop=30)
    assert eda.n_evaluations == 1
    assert stats.best_individual is not None
    assert onemax(stats.best_individual) == stats.best_fitness_overall


# --------------------------------------------------------------------------- #
# Local-optimizer evaluations count toward the budget.
# --------------------------------------------------------------------------- #
def test_local_optimizer_evaluations_are_counted():
    from pateda.local_optimization.hill_climbing import DeterministicHillClimber
    lo = DeterministicHillClimber(subset_fraction=1.0, per_solution_budget=100,
                                  seed=3)
    eda, stats = _run(MaxEvaluations(250), n=20, pop=30, local_opt=lo)
    # If local-search evaluations were NOT counted, the cap could not be hit
    # inside the first generation's local search; the hard cap proves they are.
    assert eda.n_evaluations == 250
    assert stats.best_individual is not None


# --------------------------------------------------------------------------- #
# Composition with other conditions.
# --------------------------------------------------------------------------- #
def test_composite_generations_stop_first():
    # gen limit (3) reached before the huge budget -> 4 populations of 30 = 120.
    eda, stats = _run(
        CompositeStop([MaxGenerations(3), MaxEvaluations(10 ** 6)], mode="any"),
        pop=30)
    assert eda.n_evaluations == 30 * 4
    assert stats.best_fitness_overall is not None


def test_composite_budget_stops_first():
    eda, stats = _run(
        CompositeStop([MaxGenerations(10 ** 6), MaxEvaluations(200)], mode="any"),
        pop=30)
    assert eda.n_evaluations == 200


# --------------------------------------------------------------------------- #
# Unit-level: tracker, helper, edge cases.
# --------------------------------------------------------------------------- #
def test_tracker_counts_and_caps():
    calls = {"n": 0}

    def f(x):
        calls["n"] += 1
        return float(np.sum(x))

    tr = _EvaluationTracker(f, budget=3)
    x = np.ones(5)
    assert tr(x) == 5.0
    assert tr(x) == 5.0
    assert tr(x) == 5.0
    assert tr.n_evals == 3
    with pytest.raises(BudgetExhausted):
        tr(x)                      # 4th call raises before evaluating
    assert calls["n"] == 3         # the surplus evaluation never happened
    assert tr.best_fitness == 5.0
    assert tr.best_x is not None


def test_tracker_no_budget_never_raises():
    tr = _EvaluationTracker(lambda x: float(np.sum(x)), budget=None)
    for _ in range(50):
        tr(np.ones(4))
    assert tr.n_evals == 50


def test_find_evaluation_budget():
    assert find_evaluation_budget(MaxEvaluations(500)) == 500
    assert find_evaluation_budget(MaxGenerations(10)) is None
    assert find_evaluation_budget(None) is None
    comp = CompositeStop([MaxGenerations(10), MaxEvaluations(500),
                          MaxEvaluations(200)], mode="any")
    assert find_evaluation_budget(comp) == 200   # tightest wins


def test_max_evaluations_validation():
    with pytest.raises(ValueError):
        MaxEvaluations(0)
    with pytest.raises(ValueError):
        MaxEvaluations(-5)


def test_should_stop_without_count_is_false():
    # Used outside the EDA loop (no n_evaluations passed) it cannot fire.
    assert MaxEvaluations(10).should_stop(0, np.zeros((2, 2)), np.zeros(2)) is False
    assert MaxEvaluations(10).should_stop(
        0, np.zeros((2, 2)), np.zeros(2), n_evaluations=10) is True


def test_n_evaluations_zero_before_run():
    alg = UMDA(n_vars=10, cardinality=2, fitness_func=onemax, pop_size=20,
               n_gen=5, random_seed=1)
    assert alg._eda.n_evaluations == 0
