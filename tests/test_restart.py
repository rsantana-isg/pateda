"""Tests for restart strategies (Problem P4).

* regeneration keeps the incumbent (k=1 elitism) and restores diversity;
* the stagnation / convergence / scheduled triggers fire as specified;
* wired into an EDA, a restart regenerates the population, preserves the incumbent
  best, and the run continues to the end.
"""
import numpy as np
import pytest

from pateda import UMDA
from pateda.core.components import CacheConfig
from pateda.stop_conditions.convergence import population_diversity
from pateda.restart import (
    RestartStrategy, StagnationRestart, ConvergenceRestart, ScheduledRestart,
    CompositeRestart, luby,
)


def onemax(x):
    return float(np.sum(x))


# --------------------------------------------------------------------------- #
# Regeneration.
# --------------------------------------------------------------------------- #
def test_regenerate_injects_incumbent_and_randomizes():
    strat = StagnationRestart(keep_best=True)
    rng = np.random.default_rng(0)
    n, pop = 20, 50
    incumbent = np.ones(n, dtype=int)
    new_pop = strat.regenerate(n, pop, np.full(n, 2), incumbent, 20.0, rng=rng)
    assert new_pop.shape == (pop, n)
    assert np.array_equal(new_pop[0], incumbent)          # k=1 elitism
    assert new_pop.min() >= 0 and new_pop.max() <= 1      # within domain
    # the rest is diverse (not all equal to the incumbent)
    assert population_diversity(new_pop) > 0.3


def test_regenerate_without_incumbent():
    strat = StagnationRestart(keep_best=True)
    new_pop = strat.regenerate(10, 30, np.full(10, 2), None, None,
                               rng=np.random.default_rng(1))
    assert new_pop.shape == (30, 10)


def test_partial_regeneration_keeps_fraction():
    strat = StagnationRestart(regeneration="partial", keep_fraction=1.0,
                              keep_best=False)
    incumbent = np.ones(12, dtype=int)
    # keep_fraction=1.0 -> every locus kept -> whole population equals incumbent
    new_pop = strat.regenerate(12, 40, np.full(12, 2), incumbent, None,
                               rng=np.random.default_rng(2))
    assert np.all(new_pop == 1)


# --------------------------------------------------------------------------- #
# Triggers.
# --------------------------------------------------------------------------- #
def test_stagnation_trigger():
    strat = StagnationRestart(patience=3)
    pop = np.zeros((10, 5), dtype=int)
    fit = np.full((10, 1), 5.0)                 # constant best -> stagnating
    fires = [strat.should_restart(g, pop, fit) for g in range(5)]
    # first call sets the baseline (stall 0); fires once stall reaches patience
    assert fires == [False, False, False, True, True]


def test_stagnation_resets_on_improvement():
    strat = StagnationRestart(patience=2)
    pop = np.zeros((5, 4), dtype=int)
    assert strat.should_restart(0, pop, np.full((5, 1), 1.0)) is False
    assert strat.should_restart(1, pop, np.full((5, 1), 1.0)) is False
    assert strat.should_restart(2, pop, np.full((5, 1), 2.0)) is False  # improved
    assert strat.should_restart(3, pop, np.full((5, 1), 2.0)) is False
    assert strat.should_restart(4, pop, np.full((5, 1), 2.0)) is True   # 2 stalls


def test_convergence_trigger():
    strat = ConvergenceRestart(tol=0.05, patience=1)
    diverse = np.random.default_rng(0).integers(0, 2, size=(50, 10))
    collapsed = np.ones((50, 10), dtype=int)
    assert strat.should_restart(0, diverse, np.zeros((50, 1))) is False
    assert strat.should_restart(1, collapsed, np.zeros((50, 1))) is True
    assert strat.last_diversity == 0.0


@pytest.mark.parametrize("schedule,base,expected_gaps", [
    ("fixed", 3, [3, 3, 3, 3]),
    ("doubling", 2, [2, 4, 8, 16]),
    ("luby", 1, [1, 1, 2, 1]),
])
def test_scheduled_gaps(schedule, base, expected_gaps):
    strat = ScheduledRestart(schedule=schedule, base=base)
    gaps, since = [], 0
    for _ in range(len(expected_gaps)):
        # count generations until it fires, then reset (as the EDA does)
        g = 0
        while not strat.should_restart(0, None, None):
            g += 1
        gaps.append(g + 1)
        strat.reset()
    assert gaps == expected_gaps


def test_luby_sequence():
    assert [luby(i) for i in range(1, 16)] == \
        [1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8]


def test_composite_restart_or():
    never = ScheduledRestart(schedule="fixed", base=10_000)
    always = ScheduledRestart(schedule="fixed", base=1)
    comp = CompositeRestart([never, always])
    assert comp.should_restart(0, None, None) is True


# --------------------------------------------------------------------------- #
# Integration: restart inside an EDA preserves the incumbent and continues.
# --------------------------------------------------------------------------- #
def test_restart_in_eda_preserves_best_and_continues():
    n, pop, n_gen = 20, 40, 30
    alg = UMDA(n_vars=n, cardinality=2, fitness_func=onemax, pop_size=pop,
               n_gen=n_gen, random_seed=1)
    strat = StagnationRestart(patience=2, keep_best=True)
    alg._eda.components.restart = strat
    stats, cache = alg.run(
        cache_config=CacheConfig(cache_fitness=True), verbose=False)

    # at least one restart happened, and the run continued to the end
    assert strat.n_restarts > 0
    assert len(stats.custom["restart_generations"]) == strat.n_restarts
    assert len(cache.fitness_values) == n_gen + 1          # ran to completion

    # the incumbent best is never lost: reported best == global max ever evaluated
    global_max = max(float(np.max(f)) for f in cache.fitness_values)
    assert stats.best_fitness_overall == global_max
    assert onemax(stats.best_individual) == stats.best_fitness_overall


def test_restart_regenerates_population():
    # With cached populations, the population right after a restart generation must
    # differ from the (near-converged) one that triggered it.
    n, pop, n_gen = 16, 40, 25
    alg = UMDA(n_vars=n, cardinality=2, fitness_func=onemax, pop_size=pop,
               n_gen=n_gen, random_seed=3)
    strat = ConvergenceRestart(tol=0.15, patience=1, keep_best=True)
    alg._eda.components.restart = strat
    stats, cache = alg.run(
        cache_config=CacheConfig(cache_populations=True), verbose=False)
    assert strat.n_restarts > 0
    # The restart replaces the population before the per-generation cache write, so
    # the cached population AT each restart generation is the freshly regenerated
    # one: its diversity is high (a converged population, which triggered the
    # restart at tol=0.15, could never reach this), proving regeneration happened.
    for g in stats.custom["restart_generations"]:
        assert population_diversity(cache.populations[g]) > 0.3
