"""POM bug fixes (roadmap 4.5.5): fresh_random exhaustion, exact kmpc on band models,
baseline-consistent EvalStore.last_signed."""
import itertools

import numpy as np
import pytest

from pateda.pom.mk import fit_mk
from pateda.pom.optimizer import POMOptimizer
from pateda.pom.store import BudgetExhausted, EvalStore, SearchSpaceExhausted, canonical_second_difference


class _Dummy(POMOptimizer):
    def start(self): ...
    def step(self): ...


def _opt(n=4):
    from pateda.pom.problems import make_problem
    from pateda.pom.config import POMConfig
    return _Dummy(POMConfig(), make_problem("onemax", n, 0), 10 ** 6, 0)


def test_fresh_random_exhaustion_raises_cleanly():
    o = _opt(4)
    seen = set()
    for _ in range(16):                       # the whole space of n=4
        y = o.fresh_random()
        assert tuple(y) not in seen
        seen.add(tuple(y))
        o.store.evaluate(y, op="t")
    assert len(seen) == 16
    with pytest.raises(SearchSpaceExhausted):
        o.fresh_random()
    assert issubclass(SearchSpaceExhausted, BudgetExhausted)   # run() stops cleanly


@pytest.mark.parametrize("n,w,seed", [(8, 2, 0), (10, 3, 1), (12, 1, 2), (9, 0, 3)])
def test_band_kmpc_matches_bruteforce(n, w, seed):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, (300, n))
    X[:, 1:] ^= (X[:, :-1] & rng.integers(0, 2, (300, n - 1)))   # some structure
    seq = list(rng.permutation(n))
    model = fit_mk(n, seq, w, X, np.ones(300))
    allx = np.array(list(itertools.product((0, 1), repeat=n)))
    lp = model.logprob_batch(allx)
    K = 5
    expect = lp[np.argsort(-lp, kind="stable")[:K]]
    got_x = model.kmpc(K)
    got = model.logprob_batch(got_x)
    np.testing.assert_allclose(np.sort(got)[::-1], expect, atol=1e-10)
    assert len({tuple(r) for r in got_x}) == len(got_x) == K


def test_canonical_second_difference_is_corner_independent():
    f = lambda a, b: 3.0 * (a == b) - 1.0 * (a != b) + 0.5 * a      # any pair function
    vals = {}
    for xi, xj in itertools.product((0, 1), repeat=2):
        d = f(xi, xj) + f(1 - xi, 1 - xj) - f(1 - xi, xj) - f(xi, 1 - xj)
        vals[(xi, xj)] = canonical_second_difference(np.array([xi, xj]), 0, 1, d)
    assert len(set(vals.values())) == 1
    assert vals[(0, 0)] == pytest.approx(f(0, 0) + f(1, 1) - f(0, 1) - f(1, 0))


def test_store_last_signed_same_from_any_corner():
    # f = 4*x0*x1 pairwise term: canonical D = 4 regardless of the mined corner
    for order in itertools.permutations([(0, 0), (0, 1), (1, 0), (1, 1)]):
        st = EvalStore(lambda x: 4.0 * x[0] * x[1], 2, 100, seed=0)
        for c in order:
            st.evaluate(np.array(c), op="t")
        ps = st.pair_stat(0, 1)
        assert ps is not None and ps.last_signed == pytest.approx(4.0)


def test_thread_resolution_respects_slurm_and_omp(monkeypatch):
    from pateda._accelerated._threads import resolve_num_threads, reset_thread_cache

    def r(n):
        reset_thread_cache()   # the env cap is cached per process
        return resolve_num_threads(n)

    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    assert r(0) == 0 and r(3) == 3
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    assert r(0) == 2 and r(5) == 5
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    assert r(0) == 1
    monkeypatch.setenv("OMP_NUM_THREADS", "garbage")
    assert r(0) == 2
    reset_thread_cache()


def test_thread_resolution_is_cached_until_reset(monkeypatch):
    from pateda._accelerated import _threads
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    _threads.reset_thread_cache()
    assert _threads.resolve_num_threads(0) == 3
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    assert _threads.resolve_num_threads(0) == 3          # cached: env not re-read
    _threads.reset_thread_cache()
    assert _threads.resolve_num_threads(0) == 1
    _threads.reset_thread_cache()


def test_worker_pinning_resets_thread_cache(monkeypatch):
    from pateda._accelerated import _threads
    from pateda.pipelines.meta_optimizer import _pin_worker_threads
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    _threads.reset_thread_cache()
    assert _threads.resolve_num_threads(0) == 8
    _pin_worker_threads()
    assert _threads.resolve_num_threads(0) == 1
    _threads.reset_thread_cache()


def test_c_marginal_prob_resolves_threads_once(monkeypatch):
    from pateda._accelerated import has_c_marginal_prob, c_marginal_prob, _threads
    if not has_c_marginal_prob():
        pytest.skip("c_marginal_prob unavailable")
    calls = []
    orig = _threads.resolve_num_threads
    def spy(req=0):
        res = orig(req)
        calls.append(res)
        return res
    monkeypatch.setattr(c_marginal_prob, "_resolve_num_threads", spy)
    pop = np.zeros((20, 10), dtype=np.int64)
    card = np.full(10, 2, dtype=np.int64)
    c_marginal_prob.c_find_marginal_prob(pop, 10, card)
    assert len(calls) == 1
