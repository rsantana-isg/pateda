"""Vectorized MOEA/D UMDA neighbourhood marginals (roadmap 4.1.6)."""
import time

import numpy as np
import pytest

from pateda.core.components import EDAComponents
from pateda.learning.umda import LearnUMDA
from pateda.multiobjective.moead import MOEAD
from pateda.multiobjective.moead_umda import UMDANeighbourhoodCounts
from pateda.multiobjective.weights import generate_weights, weight_neighbourhoods
from pateda.sampling.fda import SampleFDA
from pateda.seeding import RandomInit
from pateda.selection import CrowdingDistanceSelection
from pateda.stop_conditions import MaxGenerations


def _setup(m=40, n=30, t=8, seed=0, mixed=False):
    rng = np.random.default_rng(seed)
    card = rng.integers(2, 5, n) if mixed else np.full(n, 2)
    w = generate_weights(2, m)
    nb = weight_neighbourhoods(w, t)
    pop = np.column_stack([rng.integers(0, c, len(w)) for c in card])
    return rng, card, nb, pop


def _reference(pop, nb, card, i, alpha):
    pool = pop[nb[i]]
    model = LearnUMDA(alpha=alpha).learn(0, pop.shape[1], card, pool, None)
    return np.array([np.pad(t, (0, int(card.max()) - len(t))) for t in model.parameters])


@pytest.mark.parametrize("mixed", [False, True])
def test_marginals_match_learn_umda_to_1e12_through_replacements(mixed):
    rng, card, nb, pop = _setup(mixed=mixed)
    cnt = UMDANeighbourhoodCounts(pop, nb, card, alpha=1.0)
    for step in range(60):                       # a stream of replacements
        j = int(rng.integers(len(pop)))
        child = np.array([rng.integers(0, c) for c in card])
        cnt.replace(j, pop[j], child)
        pop[j] = child
    for i in range(len(nb)):
        np.testing.assert_allclose(cnt.probabilities(i), _reference(pop, nb, card, i, 1.0),
                                   rtol=0, atol=1e-12)
    allpop = LearnUMDA(alpha=1.0).learn(0, pop.shape[1], card, pop, None)
    ref = np.array([np.pad(t, (0, int(card.max()) - len(t))) for t in allpop.parameters])
    np.testing.assert_allclose(cnt.probabilities(None), ref, rtol=0, atol=1e-12)


def test_sample_one_respects_cardinality_and_distribution():
    rng, card, nb, pop = _setup(mixed=True)
    cnt = UMDANeighbourhoodCounts(pop, nb, card)
    p = cnt.probabilities(3)
    draws = np.array([cnt.sample_one(p, rng) for _ in range(4000)])
    assert np.all(draws < card) and draws.min() >= 0
    j = int(np.argmax(card))
    emp = np.bincount(draws[:, j], minlength=card[j]) / len(draws)
    np.testing.assert_allclose(emp, p[j, :card[j]], atol=0.04)


def _driver(n, m, fast, gens=6, seed=3):
    f = lambda x: np.array([float(np.sum(x)), float(len(x) - np.sum(x))])
    comp = EDAComponents(seeding=RandomInit(), selection=CrowdingDistanceSelection(),
                         learning=LearnUMDA(alpha=1.0), sampling=SampleFDA(n_samples=1),
                         stop_condition=MaxGenerations(gens))
    return MOEAD(n, np.full(n, 2), f, comp, n_obj=2, n_weights=m, neighbourhood_size=20,
                 n_gen=gens, random_seed=seed, fast_umda=fast)


def test_fast_driver_solves_and_is_reproducible():
    a = _driver(20, 30, True, gens=12).run()
    b = _driver(20, 30, True, gens=12).run()
    np.testing.assert_array_equal(a.pareto_solutions, b.pareto_solutions)
    assert np.allclose(a.pareto_objectives.sum(axis=1), 20.0)
    assert a.pareto_objectives.shape[0] >= 5
    ref = _driver(20, 30, False, gens=12).run()
    assert abs(len(a.pareto_objectives) - len(ref.pareto_objectives)) <= 12


def test_fast_flag_rejected_when_not_applicable():
    d = _driver(10, 10, True)
    d.model_scope = "global"
    with pytest.raises(ValueError):
        d.run()


@pytest.mark.slow
def test_speed_gate_n1802_m500():
    """>= 5x faster than the reference path at n=1802, M=500 (one generation)."""
    def timed(fast):
        d = _driver(1802, 500, fast, gens=1)
        t = time.perf_counter()
        d.run()
        return time.perf_counter() - t
    ref, fast = timed(False), timed(True)
    assert ref / fast >= 5.0, f"speedup {ref / fast:.1f}x (ref {ref:.1f}s, fast {fast:.1f}s)"


@pytest.mark.parametrize("maximize", [True, False])
def test_vectorized_archive_matches_reference_loop(maximize):
    from pateda.multiobjective.archive import ParetoArchive
    from pateda.selection.utils.pareto import pareto_dominates

    def ref_add(objs, o, tol=1e-12):
        rm = []
        for i, e in enumerate(objs):
            if np.allclose(e, o, atol=tol, rtol=0.0) or pareto_dominates(e, o, maximize):
                return False, objs
            if pareto_dominates(o, e, maximize):
                rm.append(i)
        return True, [e for k, e in enumerate(objs) if k not in rm] + [o]

    rng = np.random.default_rng(0)
    arch, ref = ParetoArchive(maximize=maximize), []
    for _ in range(400):
        o = rng.integers(0, 12, 3).astype(float)       # many ties / duplicates
        ok_ref, ref = ref_add(ref, o)
        assert arch.add(np.zeros(2), o) == ok_ref
    np.testing.assert_array_equal(np.array(arch.objectives), np.array(ref))
    # Identical inf objectives must be rejected as duplicates just like np.allclose
    arch_inf = ParetoArchive(maximize=maximize)
    assert arch_inf.add(np.zeros(2), np.array([np.inf, 1.0])) is True
    assert arch_inf.add(np.zeros(2), np.array([np.inf, 1.0])) is False
