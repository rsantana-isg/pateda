"""Compiled Kikuchi Gibbs sampler vs the NumPy sampler vs the exact target (Phase 1b, §2.3).

The target is ``p~(x) = k(x) / Z`` with ``k(x) = prod_R p(x_R)**c_R`` (Santana 2005, Eq. 3); on a
small model it is enumerated exactly, so both samplers can be checked against it (the compiled one
advances each chain independently with its own random stream, the NumPy one advances all chains
together; only their *distributions* have to agree).
"""
import itertools

import numpy as np
import pytest

from pateda._accelerated import has_c_gibbs
from pateda.learning.mnkikuchi import LearnKikuchi
from pateda.sampling.kikuchi import SampleKikuchi, kikuchi_logscore, _flatten_regions

pytestmark = pytest.mark.skipif(not has_c_gibbs(), reason="compiled c_gibbs not available")


def _model(n=6, N=400, seed=0):
    rng = np.random.default_rng(seed)
    pop = np.zeros((N, n), dtype=int)
    for b in range(0, n, 3):                               # two correlated triples
        anchor = rng.integers(0, 2, size=N)
        for j in range(3):
            pop[:, b + j] = np.where(rng.random(N) < 0.15, 1 - anchor, anchor)
    card = np.full(n, 2)
    fit = pop.sum(axis=1).astype(float)
    model = LearnKikuchi(alpha=0.1).learn(0, n, card, pop, fit)
    return model, card, n


def _exact(model, card, n):
    X = np.array(list(itertools.product(*[range(c) for c in card])))
    lk = kikuchi_logscore(model, X, card)
    p = np.exp(lk - lk.max())
    p /= p.sum()
    return X, p


def _tv(p, q):
    return 0.5 * float(np.abs(p - q).sum())


def _dist(model, card, n, use_c, m=20000, iters=40, seed=1):
    s = SampleKikuchi(n_samples=m, n_iterations=iters, use_c=use_c)
    pop = s.sample(n, model, card, rng=np.random.default_rng(seed))
    X, p = _exact(model, card, n)
    code = lambda A: (A * (1 << np.arange(A.shape[1]))[None, :]).sum(axis=1)
    emp = np.bincount(code(pop), minlength=len(X)) / len(pop)
    return pop, emp[code(X)], p


@pytest.mark.parametrize("use_c", [True, False])
def test_both_samplers_converge_to_the_exact_kikuchi_distribution(use_c):
    model, card, n = _model()
    pop, emp, p = _dist(model, card, n, use_c)
    assert pop.shape == (20000, n) and pop.min() >= 0 and pop.max() <= 1
    assert _tv(emp, p) < 0.03


def test_compiled_and_numpy_samplers_agree_with_each_other():
    model, card, n = _model(seed=2)
    _, e_c, p = _dist(model, card, n, True, seed=3)
    _, e_p, _ = _dist(model, card, n, False, seed=4)
    assert _tv(e_c, e_p) < 0.04
    assert _tv(e_c, p) < 0.03 and _tv(e_p, p) < 0.03


def test_fixed_visiting_order_and_non_binary_cardinality():
    rng = np.random.default_rng(5)
    n, card = 4, np.array([3, 2, 3, 2])
    N = 500
    pop = np.column_stack([rng.integers(0, c, N) for c in card])
    pop[:, 1] = pop[:, 0] % 2
    model = LearnKikuchi(alpha=0.3).learn(0, n, card, pop, pop.sum(axis=1).astype(float))
    X = np.array(list(itertools.product(*[range(c) for c in card])))
    lk = kikuchi_logscore(model, X, card)
    p = np.exp(lk - lk.max()); p /= p.sum()
    stride = np.cumprod([1] + list(card[:-1]))
    for ro in (True, False):
        s = SampleKikuchi(n_samples=20000, n_iterations=60, random_order=ro, use_c=True)
        out = s.sample(n, model, card, rng=np.random.default_rng(7))
        assert (out < card[None, :]).all() and out.min() >= 0
        emp = np.bincount((out * stride).sum(axis=1), minlength=len(X)) / len(out)
        assert _tv(emp[(X * stride).sum(axis=1)], p) < 0.04


def test_deterministic_for_a_fixed_rng_and_independent_of_thread_count(monkeypatch):
    model, card, n = _model(seed=3)
    s = SampleKikuchi(n_samples=300, n_iterations=10, use_c=True)
    a = s.sample(n, model, card, rng=np.random.default_rng(11))
    b = s.sample(n, model, card, rng=np.random.default_rng(11))
    assert np.array_equal(a, b)
    from pateda._accelerated import _threads
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    _threads.reset_thread_cache()
    c = s.sample(n, model, card, rng=np.random.default_rng(11))
    monkeypatch.undo()
    _threads.reset_thread_cache()
    assert np.array_equal(a, c)                              # each chain owns its random stream


def test_init_pop_is_respected_and_returned_with_the_requested_shape():
    model, card, n = _model()
    init = np.random.default_rng(0).integers(0, 2, (50, n))
    s = SampleKikuchi(n_samples=999, n_iterations=0, use_c=True)
    out = s.sample(n, model, card, rng=np.random.default_rng(1), init_pop=init)
    assert np.array_equal(out, init)                         # zero sweeps: unchanged


def test_flattened_region_data_is_consistent():
    model, card, n = _model()
    c, reg_off, reg_vars, reg_acc, tab_off, log_tab, counting, vr_off, vr_region, vr_pos = _flatten_regions(model, card)
    n_reg = len(model.structure)
    assert len(reg_off) == len(tab_off) == n_reg + 1 and len(vr_off) == n + 1
    assert len(counting) == n_reg and reg_off[-1] == len(reg_vars) == len(reg_acc)
    for r, rv in enumerate(model.structure):
        assert list(reg_vars[reg_off[r]:reg_off[r + 1]]) == list(rv)
    for i in range(n):
        for j in range(vr_off[i], vr_off[i + 1]):
            r, pos = vr_region[j], vr_pos[j]
            assert reg_vars[reg_off[r] + pos] == i


def test_compiled_sampler_is_faster():
    import time
    rng = np.random.default_rng(0)
    n, N = 60, 300
    pop = np.zeros((N, n), dtype=int)
    for b in range(0, n, 3):
        a = rng.integers(0, 2, N)
        for j in range(3):
            pop[:, b + j] = np.where(rng.random(N) < 0.1, 1 - a, a)
    model = LearnKikuchi(alpha=0.1).learn(0, n, np.full(n, 2), pop, pop.sum(1).astype(float))
    ts = {}
    for use_c in (True, False):
        s = SampleKikuchi(n_samples=N, n_iterations=6, use_c=use_c)
        t0 = time.perf_counter()
        s.sample(n, model, np.full(n, 2), rng=np.random.default_rng(1))
        ts[use_c] = time.perf_counter() - t0
    assert ts[True] < ts[False]


def test_the_compiled_chains_are_opt_in_and_the_default_stream_is_unchanged():
    """Default: the NumPy stream that ``kikuchi_hybrid.gibbs_sweeps`` documents to reproduce."""
    from pateda.sampling import kikuchi_hybrid as kh
    assert SampleKikuchi(n_samples=5).use_c is False
    model, card, n = _model(seed=1)
    start = np.random.default_rng(0).integers(0, 2, (30, n))
    a = kh.gibbs_sweeps(model, card, start, 3, np.random.default_rng(7))
    b = SampleKikuchi(n_samples=30, n_iterations=3).sample(n, model, card, rng=np.random.default_rng(7),
                                                           init_pop=start)
    assert np.array_equal(a, b)


def test_mneda_can_opt_in_to_the_compiled_gibbs_chains():
    from pateda import MNEDA

    def decep3(x):
        x = np.asarray(x, int)
        return sum(1.0 if x[i:i + 3].sum() == 3 else 0.9 - 0.3 * x[i:i + 3].sum() for i in range(0, len(x) // 3 * 3, 3))

    for flag in (False, True):
        alg = MNEDA(n_vars=12, cardinality=2, fitness_func=decep3, pop_size=80, n_gen=4,
                    random_seed=1, use_c_gibbs=flag)
        alg.run(verbose=False)
        assert np.all(np.isfinite(alg._eda.fitness)) and alg._eda.population.shape == (80, 12)


def test_empty_regions_and_init_pop_validation():
    from pateda.core.models import MarkovNetworkModel
    m_empty = MarkovNetworkModel(
        structure=[], parameters=[],
        metadata={"counting_numbers": [], "regions_of_var": [[], [], []], "cardinality": np.array([2, 2, 2])},
    )
    s = SampleKikuchi(n_samples=12, n_iterations=3, use_c=True)
    out = s.sample(3, m_empty, np.array([2, 2, 2]), rng=np.random.default_rng(0))
    assert out.shape == (12, 3) and out.min() >= 0 and out.max() <= 1
    with pytest.raises(ValueError):
        s.sample(3, m_empty, np.array([2, 2, 2]), init_pop=np.zeros((4, 2), dtype=int), rng=np.random.default_rng(0))
    with pytest.raises(ValueError):
        s.sample(3, m_empty, np.array([2, 2, 2]), init_pop=np.array([[0, 2, 0]]), rng=np.random.default_rng(0))
