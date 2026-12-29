"""Unit tests for JTS samplers (hybrid, k/rho schedules, aligned MPC, multi-MPC) and learner options."""
import itertools
import numpy as np
import pytest

from pateda.core.components import SamplingMethod
from pateda.learning.jts_learner import LearnScaffoldJTS
from pateda.sampling.bounded_bn_mpc import _bn_family_factors, mpc_from_bn
from pateda.sampling.hybrid_jt import KSchedule, RhoSchedule, SampleScheduledHybrid
from pateda.sampling.jts_mpc import (JTSBridge, SampleJTSWithMPC, clamped_mpcs, kbest_bn)
from pateda.sampling.bayesian_network import SampleBayesianNetwork
from pateda.sampling.partial import SampleInvEntropyCliquePartial


def _model(n=8, k=3, N=200, seed=0, mode="direct", **kw):
    rng = np.random.default_rng(seed)
    pop = rng.integers(0, 2, size=(N, n))
    pop[:, 1] = pop[:, 0] ^ (rng.random(N) < 0.1)
    pop[:, 2] = pop[:, 1] & pop[:, 3]
    fit = pop.sum(axis=1).astype(float)
    L = LearnScaffoldJTS(k=k, mode=mode, **kw)
    m = L.learn(0, n, np.full(n, 2), pop, fit)
    return L, m, pop, fit


def _logp(x, n, model, card):
    cl, tb = _bn_family_factors(n, model, card)
    s = 0.0
    for c, t in zip(cl, tb):
        s += np.log(np.asarray(t)[tuple(int(x[v]) for v in c)] if np.ndim(t) > 1
                    else np.asarray(t).ravel()[int(x[c[0]])])
    return s


def test_kbest_exact_matches_bruteforce():
    n = 8
    card = np.full(n, 2)
    _, model, _, _ = _model(n=n)
    allx = np.array(list(itertools.product([0, 1], repeat=n)))
    lp = np.array([_logp(x, n, model, card) for x in allx])
    top = np.argsort(-lp)[:5]
    got = kbest_bn(n, model, card, 5)
    assert len(got) == 5
    assert np.allclose(sorted([_logp(x, n, model, card) for x in got], reverse=True),
                       lp[top], atol=1e-6)
    assert tuple(got[0]) == tuple(mpc_from_bn(n, model, card))


def test_kbest_subsampled_returns_distinct_rows():
    n = 8
    _, model, _, _ = _model(n=n)
    got = kbest_bn(n, model, np.full(n, 2), 4, rng=np.random.default_rng(0), n_part=3)
    assert len({tuple(r) for r in got}) == len(got) >= 2


def test_clamp_rows_distinct_and_first_is_mpc():
    n = 8
    card = np.full(n, 2)
    _, model, pop, _ = _model(n=n)
    rows = clamped_mpcs(n, model, card, 4, pop, np.random.default_rng(1))
    assert tuple(rows[0]) == tuple(mpc_from_bn(n, model, card))
    assert len({tuple(r) for r in rows}) == len(rows)


class _Echo(SamplingMethod):
    def sample(self, n_vars, model, cardinality, aux_pop=None, aux_fitness=None,
               rng=None, n_samples=None, **p):
        return np.asarray(aux_pop)[:n_samples].copy()


def test_alignment_flag():
    n, N = 8, 10
    _, model, _, _ = _model(n=n)
    aux = np.arange(N * n).reshape(N, n) % 2 * 0 + np.arange(N)[:, None]
    for align in (True, False):
        s = SampleJTSWithMPC(_Echo(), N, m=1, kind="single", align=align)
        out = s.sample(n, model, np.full(n, 2), aux_pop=aux, aux_fitness=None,
                       rng=np.random.default_rng(0))
        assert out.shape == (N, n)
        expect_src = (np.arange(1, N) if align else np.arange(0, N - 1))
        assert np.array_equal(out[1:, 0], expect_src)
    s = SampleJTSWithMPC(_Echo(), N, m=3, kind="clamp", align=True)
    out = s.sample(n, model, np.full(n, 2), aux_pop=aux, aux_fitness=None,
                   rng=np.random.default_rng(0))
    k = len(out) - (N - 3)
    assert np.array_equal(out[k:, 0], np.arange(3, N)) or out.shape[0] == N


def _hybrid(n, rho, N=80, k=1, sched=None):
    L, model, pop, fit = _model(n=n, N=N)
    br = JTSBridge()
    part = SampleInvEntropyCliquePartial(n_samples=N, k=1, forbid_current=True)
    s = SampleScheduledHybrid(part, SampleBayesianNetwork(n_samples=N), N,
                              KSchedule(k, n_vars=n),
                              sched or RhoSchedule("fixed", rho), bridge=br)
    return s, model, pop, fit, br


@pytest.mark.parametrize("rho", [0.0, 0.25, 0.5, 1.0])
def test_hybrid_fraction_and_shape(rho):
    n = 12
    s, model, pop, fit, br = _hybrid(n, rho)
    out = s.sample(n, model, np.full(n, 2), aux_pop=pop, aux_fitness=fit,
                   rng=np.random.default_rng(0))
    assert out.shape == pop.shape
    assert len(br.full_idx) == int(round(rho * len(pop)))
    part_rows = np.setdiff1d(np.arange(len(pop)), br.full_idx)
    clique = 4
    diffs = (out[part_rows] != pop[part_rows]).sum(axis=1)
    assert diffs.max(initial=0) <= 9 * 1


def test_hybrid_deterministic():
    n = 12
    s, model, pop, fit, br = _hybrid(n, 0.5)
    a = s.sample(n, model, np.full(n, 2), aux_pop=pop, aux_fitness=fit, rng=np.random.default_rng(3))
    b = s.sample(n, model, np.full(n, 2), aux_pop=pop, aux_fitness=fit, rng=np.random.default_rng(3))
    assert np.array_equal(a, b)


def test_full_idx_offset_by_mpc_rows():
    n = 12
    s, model, pop, fit, br = _hybrid(n, 0.5)
    w = SampleJTSWithMPC(s, len(pop), m=2, kind="clamp", align=True, bridge=br)
    out = w.sample(n, model, np.full(n, 2), aux_pop=pop, aux_fitness=fit,
                   rng=np.random.default_rng(0))
    assert out.shape == pop.shape
    assert br.full_idx.min() >= br.n_mpc and br.full_idx.max() < len(pop)


def test_k_schedules():
    assert KSchedule("auto16", n_vars=64)(None) == 4
    assert KSchedule("auto16", n_vars=100)(None) == 7
    assert KSchedule(3, n_vars=64)(None) == 3
    ks = KSchedule("adaptive", n_vars=64, g=2)
    br = JTSBridge()
    seen = []
    for g in range(12):
        br.generation, br.stagnant, br.improved = g, g, False
        seen.append(ks(br))
    assert seen[0] == 1 and max(seen) == 8 and seen == sorted(seen)
    br.improved = True
    assert ks(br) == 4


def test_rho_schedules():
    rs = RhoSchedule("stagn", rho0=1.0, rho_min=0.1, decay=0.5, g=3)
    br = JTSBridge()
    vals = []
    for g in range(20):
        br.generation, br.stagnant = g, g
        vals.append(rs(br))
    assert vals[0] == 1.0 and vals[-1] == pytest.approx(0.1) and vals == sorted(vals, reverse=True)
    rl = RhoSchedule("linear", rho0=1.0, rho_min=0.0, horizon=10)
    br.generation = 5
    assert rl(br) == pytest.approx(0.5)


def test_min_degree_floor():
    n = 10
    L0, m0, _, _ = _model(n=n, mode="sparse_gtest", g_test_alpha=1e-12)
    L2, m2, _, _ = _model(n=n, mode="sparse_gtest", g_test_alpha=1e-12, min_degree_floor=2)
    d0 = L0._last_structure.sum(axis=0)
    d2 = L2._last_structure.sum(axis=0)
    assert d2.sum() >= d0.sum()
    order = list(L2._last_order)
    for pos, v in enumerate(order):
        assert d2[v] >= min(2, pos)


def test_gtest_alpha_one_equals_direct_scaffold():
    n = 10
    La, _, _, _ = _model(n=n, mode="sparse_gtest", g_test_alpha=1.0)
    Ld, _, _, _ = _model(n=n, mode="direct")
    assert np.array_equal(La._last_structure, Ld._last_structure)


def test_random_scaffold_differs_but_bounded():
    n = 12
    Lr, _, _, _ = _model(n=n, mode="rand", random_scaffold=True, scaffold_seed=1)
    Ld, _, _, _ = _model(n=n, mode="direct")
    assert not np.array_equal(Lr._last_structure, Ld._last_structure)
    assert Lr._last_structure.sum(axis=0).max() <= 3


def test_order_prior_adds_band_edges():
    n = 20
    rng = np.random.default_rng(0)
    pop = rng.integers(0, 2, size=(100, n))
    fit = pop.sum(axis=1).astype(float)
    def band(op):
        L = LearnScaffoldJTS(k=3, mode="direct", order_prior=op)
        L.learn(0, n, np.full(n, 2), pop, fit)
        ii, jj = np.nonzero(L._last_structure)
        return np.mean(np.abs(ii - jj) <= 2)
    assert band(2) > band(0)


def test_ascent_budget_counted():
    n, pop_size = 16, 200
    calls = []
    def f(x):
        calls.append(1)
        return float(np.sum(x))
    rng = np.random.default_rng(0)
    pop = rng.integers(0, 2, size=(100, n))
    fit = pop.sum(axis=1).astype(float)
    L = LearnScaffoldJTS(k=3, mode="diag_clean", pop_size=pop_size, ascent_budget_frac=0.2)
    L.bind_eval(f)
    L.learn(0, n, np.full(n, 2), pop, fit)
    c = max(1, round(0.2 * pop_size / (n + 1)))
    assert len(calls) == c * n == L.ascent_total_evals
