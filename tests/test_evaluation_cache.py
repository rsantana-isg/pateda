"""M3: unique-evaluation accounting (EDA(cache_evaluations=True) and EvaluationCache)."""
import numpy as np

from pateda import EDA
from pateda.core.components import EDAComponents
from pateda.learning import LearnUMDA
from pateda.replacement import ElitistReplacement
from pateda.sampling import SampleFDA
from pateda.seeding import RandomInit
from pateda.selection import TruncationSelection
from pateda.stop_conditions import CompositeStop, EvaluationCache, MaxEvaluations, MaxGenerations

N, POP = 20, 50


def _eda(cache, stop, f, seed=1, alpha=1.0):
    comps = EDAComponents(seeding=RandomInit(), selection=TruncationSelection(ratio=0.3),
                          learning=LearnUMDA(alpha=alpha), sampling=SampleFDA(n_samples=POP),
                          replacement=ElitistReplacement(), stop_condition=stop)
    return EDA(pop_size=POP, n_vars=N, fitness_func=f, cardinality=np.full(N, 2),
               components=comps, random_seed=seed, cache_evaluations=cache)


class _Counting:
    def __init__(self):
        self.keys = []

    def __call__(self, x):
        self.keys.append(x.tobytes())
        return float(np.sum(x))


class _CountingBatch(_Counting):
    def evaluate_population(self, pop):
        self.keys.extend(pop[i].tobytes() for i in range(pop.shape[0]))
        return pop.sum(axis=1).astype(float)


def test_unique_count_equals_bruteforce_set_and_objective_sees_each_once():
    f = _Counting()
    stats, _ = _eda(True, MaxGenerations(30), f).run(verbose=False)
    assert stats.n_evaluations == stats.n_unique_evals == len(f.keys) == len(set(f.keys))
    assert stats.duplicate_fraction > 0.3            # a converging UMDA repeats solutions


def test_batch_objective_is_deduplicated_too():
    f = _CountingBatch()
    stats, _ = _eda(True, MaxGenerations(30), f).run(verbose=False)
    assert stats.n_unique_evals == len(f.keys) == len(set(f.keys))


def test_count_stays_flat_on_converged_population():
    # no smoothing (alpha=0): the marginals collapse to 0/1 and the population converges
    short, _ = _eda(True, MaxGenerations(40), _Counting(), alpha=0.0).run(verbose=False)
    long_, _ = _eda(True, MaxGenerations(80), _Counting(), alpha=0.0).run(verbose=False)
    # 40 extra generations (40 x POP more requests) on a converged population add no
    # unique evaluation: the count stays flat while the generations advance
    assert long_.n_calls - short.n_calls == 40 * POP
    assert long_.n_unique_evals == short.n_unique_evals
    assert long_.duplicate_fraction > short.duplicate_fraction


def test_same_trajectory_as_uncached_run():
    a, _ = _eda(False, MaxGenerations(15), _Counting()).run(verbose=False)
    b, _ = _eda(True, MaxGenerations(15), _Counting()).run(verbose=False)
    assert list(a.best_fitness) == list(b.best_fitness)
    assert a.n_evaluations == 16 * POP and b.n_evaluations < a.n_evaluations   # 16 populations


def test_budget_counts_unique_evaluations_and_is_a_hard_cap():
    f = _Counting()
    stop = CompositeStop([MaxEvaluations(200), MaxGenerations(500)], mode="any")
    stats, _ = _eda(True, stop, f).run(verbose=False)
    assert stats.n_evaluations == 200 == len(set(f.keys)) == len(f.keys)


def test_legacy_mode_counts_every_request():
    f = _Counting()
    stats, _ = _eda(False, MaxGenerations(10), f).run(verbose=False)
    assert stats.n_evaluations == len(f.keys) == 11 * POP          # 11 populations
    assert stats.n_unique_evals is None


def test_evaluations_at_best_matches_first_hit():
    seen = []

    def f(x):
        v = float(np.sum(x))
        seen.append(v)
        return v

    stats, _ = _eda(True, MaxGenerations(30), f).run(verbose=False)
    assert stats.evaluations_at_best == seen.index(max(seen)) + 1


def test_evaluation_cache_wrapper():
    f = _CountingBatch()
    c = EvaluationCache(f)
    x = np.array([1, 0, 1, 1])
    assert c(x) == c(x.copy()) == 3.0
    assert (c.n_calls, c.n_unique) == (2, 1)
    P = np.array([[1, 0, 1, 1], [0, 0, 0, 1], [0, 0, 0, 1], [1, 1, 1, 1]])
    out = c.evaluate_population(P)
    assert out.tolist() == [3.0, 1.0, 1.0, 4.0]
    assert c.n_unique == 3 and c.n_calls == 6
    assert len(f.keys) == 1 + 2                       # one scalar call + two new batch rows
    assert abs(c.duplicate_fraction - 0.5) < 1e-12


def test_cache_and_tracker_handle_mixed_scalar_and_2d_batch_and_empty():
    import pytest
    from pateda.stop_conditions.max_evaluations import _EvaluationTracker

    class Batch2D:
        def __call__(self, x):
            return float(np.sum(x))

        def evaluate_population(self, P):
            return np.sum(P, axis=1, keepdims=True).astype(float)

    c = EvaluationCache(Batch2D())
    assert c(np.array([1, 0, 1])) == 2.0
    out = c.evaluate_population(np.array([[1, 0, 1], [1, 1, 1]]))
    assert out.tolist() == [2.0, 3.0]

    t = _EvaluationTracker(Batch2D(), unique=True)
    assert t(np.array([1, 0, 1])) == 2.0
    out_t = t.evaluate_batch(np.array([[1, 0, 1], [1, 1, 1]]), Batch2D().evaluate_population)
    assert out_t.tolist() == [2.0, 3.0]
    assert t.evaluate_batch(np.zeros((0, 3), int), Batch2D().evaluate_population).shape == (0,)

    # Negative zero canonicalisation and object-dtype guard
    assert EvaluationCache.key(np.array([-0.0, 1.0])) == EvaluationCache.key(np.array([0.0, 1.0]))
    with pytest.raises(TypeError):
        EvaluationCache.key(np.array([object()], dtype=object))


def test_cache_does_not_alias_mutable_multiobjective_arrays_and_ignores_nan():
    from pateda.stop_conditions.max_evaluations import _EvaluationTracker

    c = EvaluationCache(lambda x: np.array([float(x.sum()), float(-x.sum())]))
    x = np.array([1, 1, 0])
    v1 = c(x)
    v1[0] = -999.0
    assert c(x).tolist() == [2.0, -2.0]

    # NaN does not poison best_fitness in scalar or batch paths
    t = _EvaluationTracker(lambda x: float("nan") if x[0] == 0 else float(x.sum()))
    t(np.array([0, 1, 1]))
    assert t.best_fitness is None
    t(np.array([1, 0, 0]))
    assert t.best_fitness == 1.0
    P = np.array([[0, 1, 1], [1, 1, 1]])
    t.evaluate_batch(P, lambda arr: np.array([np.nan, 3.0]))
    assert t.best_fitness == 3.0


def test_composite_all_budget_hard_stop_generation_found_and_exception_restore():
    import pytest

    # CompositeStop(..., mode="all") with cache_evaluations=True still hard-stops at budget
    f = _Counting()
    comps = EDAComponents(seeding=RandomInit(), selection=TruncationSelection(ratio=0.3),
                          learning=LearnUMDA(alpha=0.0), sampling=SampleFDA(n_samples=20),
                          replacement=ElitistReplacement(),
                          stop_condition=CompositeStop([MaxEvaluations(8), MaxGenerations(20)], mode="all"))
    eda = EDA(pop_size=20, n_vars=3, fitness_func=f, cardinality=np.full(3, 2),
              components=comps, random_seed=0, cache_evaluations=True)
    stats, _ = eda.run(verbose=False)
    assert stats.n_evaluations <= 8 and len(stats.best_fitness) <= 2

    # generation_found updates accurately when BudgetExhausted interrupts gen 1 after a new best
    calls = {"n": 0}
    def spiked(x):
        calls["n"] += 1
        return 100.0 if calls["n"] == 15 else 1.0

    comps2 = EDAComponents(seeding=RandomInit(), selection=TruncationSelection(ratio=0.5),
                           learning=LearnUMDA(), sampling=SampleFDA(n_samples=10),
                           replacement=ElitistReplacement(), stop_condition=MaxEvaluations(16))
    eda2 = EDA(pop_size=10, n_vars=4, fitness_func=spiked, cardinality=np.full(4, 2),
               components=comps2, random_seed=0)
    s2, _ = eda2.run(verbose=False)
    assert s2.best_fitness_overall == 100.0 and s2.evaluations_at_best == 15 and s2.generation_found == 1

    # fitness_func is restored if an exception aborts EDA.run()
    def boom(x):
        raise RuntimeError("boom")
    eda3 = _eda(True, MaxGenerations(2), boom)
    with pytest.raises(RuntimeError, match="boom"):
        eda3.run(verbose=False)
    assert eda3.fitness_func is boom
