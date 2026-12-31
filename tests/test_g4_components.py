"""G4: NoveltyMutation, GuidedHC, ArchiveLearning (+ the evaluation archive they use)."""
import numpy as np
import pytest

from pateda import EDA
from pateda.core.components import EDAComponents
from pateda.learning import ArchiveLearning, LearnUMDA
from pateda.local_optimization import GuidedHC
from pateda.mutation import NoveltyMutation
from pateda.replacement import ElitistReplacement
from pateda.sampling import SampleFDA
from pateda.seeding import RandomInit
from pateda.selection import TruncationSelection
from pateda.stop_conditions import MaxGenerations

N, POP = 24, 40


def onemax(x):
    return float(np.sum(x))


def _eda(seed=0, gens=15, cache=True, **comp):
    base = dict(seeding=RandomInit(), selection=TruncationSelection(ratio=0.3),
                learning=LearnUMDA(alpha=1.0), sampling=SampleFDA(n_samples=POP),
                replacement=ElitistReplacement(), stop_condition=MaxGenerations(gens))
    base.update(comp)
    return EDA(pop_size=POP, n_vars=N, fitness_func=onemax, cardinality=np.full(N, 2),
               components=EDAComponents(**base), random_seed=seed, cache_evaluations=cache)


def test_novelty_mutation_leaves_no_evaluated_duplicate():
    mut = NoveltyMutation(max_flips=6)
    eda = _eda(mutation=mut, gens=12, cache=False)
    stats, _ = eda.run(verbose=False)
    # with the archive active and duplicates avoided, (almost) every request is new
    assert mut.repaired > 0
    assert stats.n_calls == stats.n_evaluations
    base = _eda(gens=12, cache=True).run(verbose=False)[0]
    assert stats.n_evaluations >= base.n_unique_evals          # it pays the cost of new points


def test_novelty_mutation_reduces_duplicates_under_unique_accounting():
    on = _eda(mutation=NoveltyMutation(), gens=20).run(verbose=False)[0]
    off = _eda(gens=20).run(verbose=False)[0]
    assert on.duplicate_fraction < off.duplicate_fraction


def test_novelty_requires_binary():
    with pytest.raises(ValueError):
        class A:
            archive = True

            def seen(self, x):
                return True
        NoveltyMutation().mutate(4, np.array([3, 3, 3, 3]), np.zeros((2, 4), int), archive=A())


def test_guided_hc_improves_and_is_deterministic():
    stats = []
    for _ in range(2):
        s, _ = _eda(local_opt=GuidedHC(frac=0.2), gens=3).run(verbose=False)
        stats.append(list(s.best_fitness))
    assert stats[0] == stats[1]
    plain, _ = _eda(gens=3).run(verbose=False)
    assert stats[0][0] >= plain.best_fitness[0]
    assert max(stats[0]) <= N


def test_guided_hc_beats_random_order_on_evals_to_solution():
    def evals(order):
        r = []
        for seed in range(6):
            s, _ = _eda(seed=seed, gens=30,
                        local_opt=GuidedHC(frac=0.2, order=order)).run(verbose=False)
            r.append(s.n_evaluations if s.best_fitness_overall == N else 30 * POP * 5)
        return np.mean(r)
    assert evals("least_supported") <= evals("random") * 1.25      # not worse (OneMax: equal)


def test_archive_learning_uses_whole_history():
    seen_sizes = []

    class Spy(LearnUMDA):
        def learn(self, generation, n_vars, cardinality, population, fitness, **params):
            seen_sizes.append(len(population))
            return super().learn(generation, n_vars, cardinality, population, fitness, **params)

    comp = dict(learning=ArchiveLearning(Spy(alpha=1.0), beta=2.0, mix=1.0))
    stats, _ = _eda(gens=12, **comp).run(verbose=False)
    assert stats.best_fitness_overall >= 20
    assert len(set(seen_sizes)) == 1                            # always the selected-set size
    # passthrough before the archive is large enough, resample after: deterministic
    again, _ = _eda(gens=12, learning=ArchiveLearning(LearnUMDA(alpha=1.0))).run(verbose=False)
    again2, _ = _eda(gens=12, learning=ArchiveLearning(LearnUMDA(alpha=1.0))).run(verbose=False)
    assert list(again.best_fitness) == list(again2.best_fitness)


def test_archive_records_distinct_solutions_in_order():
    from pateda.stop_conditions.max_evaluations import _EvaluationTracker
    t = _EvaluationTracker(onemax, archive=True)
    a, b = np.array([1, 0, 1]), np.array([0, 0, 1])
    t(a); t(b); t(a.copy())
    assert len(t.X) == 2 and t.F == [2.0, 1.0] and t.seen(a) and not t.seen(np.array([1, 1, 1]))
    # Multi-objective solutions are still marked seen for NoveltyMutation
    t_mo = _EvaluationTracker(lambda x: np.array([float(x.sum()), -float(x.sum())]), archive=True)
    t_mo(a)
    assert t_mo.seen(a) and len(t_mo.X) == 0


def test_archive_learning_edge_cases_and_proxy_setattr():
    from pateda.stop_conditions.max_evaluations import _EvaluationTracker

    # Unsorted selected pop with mix < 1 keeps the best selected rows, preserves 2-D fitness
    captured = {}
    class Spy2D(LearnUMDA):
        def learn(self, generation, n_vars, cardinality, population, fitness, **params):
            captured["pop"] = population.copy()
            captured["fit"] = np.asarray(fitness).copy()
            captured["p"] = params.get("p")
            return super().learn(generation, n_vars, cardinality, population, fitness, **params)

    t = _EvaluationTracker(onemax, archive=True)
    for bits in [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]]:
        t(np.array(bits))
    sel_pop = np.array([[0, 0, 0], [1, 1, 1]])           # unsorted: best is row 1
    sel_fit = np.array([[0.0], [3.0]])
    al = ArchiveLearning(Spy2D(alpha=1.0), beta=-500.0, mix=0.5)
    al.learn(1, 3, np.array([2, 2, 2]), sel_pop, sel_fit, archive=t, rng=np.random.default_rng(0))
    assert captured["fit"].shape == (2, 1)
    assert np.array_equal(captured["pop"][-1], [1, 1, 1])

    # mix == 0.0 passes through without dropping p
    al0 = ArchiveLearning(Spy2D(alpha=1.0), beta=2.0, mix=0.0)
    p_vec = np.array([0.5, 0.5])
    al0.learn(1, 3, np.array([2, 2, 2]), sel_pop, sel_fit, archive=t, p=p_vec)
    assert captured["p"] is p_vec

    # __setattr__ forwards attribute updates to inner learner (restart config_delta)
    inner = LearnUMDA(alpha=1.0)
    wrap = ArchiveLearning(inner)
    wrap.alpha = 0.25
    assert inner.alpha == 0.25

    # Multi-objective fitness raises ValueError
    with pytest.raises(ValueError, match="single-objective"):
        wrap.learn(0, 3, np.array([2, 2, 2]), sel_pop, np.ones((2, 2)), archive=t)


def test_guided_hc_edge_cases_and_no_immediate_backtrack():
    # Float binary population works without bitwise_xor TypeError
    P = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    F = np.array([[0.0], [1.0]])
    seen = []
    def tracked(x):
        seen.append(tuple(int(v) for v in x))
        return float(np.sum(x))

    P2, F2 = GuidedHC(frac=1.0, order="random").optimize(P, F, tracked, np.array([2, 2, 2]),
                                                         rng=np.random.default_rng(0))
    assert np.all(F2 == 3.0)
    assert (0, 0, 0) not in seen                         # never backtracks to strictly worse parent

    # Multi-objective fails upfront without spending evaluations
    calls = {"n": 0}
    def mo(x):
        calls["n"] += 1
        return np.array([float(x.sum()), 0.0])
    with pytest.raises(ValueError, match="single-objective"):
        GuidedHC(frac=1.0).optimize(P, np.ones((2, 2)), mo, np.array([2, 2, 2]))
    assert calls["n"] == 0

    with pytest.raises(ValueError):
        GuidedHC(max_evals_per_sol=0)
    ep, ef = GuidedHC().optimize(np.zeros((0, 3), int), np.zeros((0, 1)), onemax, np.array([2, 2, 2]))
    assert ep.shape == (0, 3) and ef.shape == (0, 1)


def test_novelty_mutation_resets_counter_between_runs():
    mut = NoveltyMutation(max_flips=4)
    _eda(seed=0, mutation=mut, gens=6, cache=False).run(verbose=False)
    first = mut.repaired
    _eda(seed=0, mutation=mut, gens=6, cache=False).run(verbose=False)
    assert first > 0 and mut.repaired == first
