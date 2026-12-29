"""Tests of the model capabilities added in the cycle-2 review and of the model-heavy sketches Q1-Q5."""
import itertools

import numpy as np
import pytest

from pateda.pom import build_pom, make_problem
from pateda.pom.model import POMModel
from pateda.pom.q1 import omp_pairs


def _fit(n=6, m=200, seed=0, edges=((0, 1, 1.0), (1, 2, 1.0), (3, 4, 1.0))):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, (m, n))
    w = rng.random(m) + 0.1
    return POMModel.fit(n, list(edges), X, w, 4, 1.0)


def test_conditional_mpc_matches_bruteforce():
    n = 7
    rng = np.random.default_rng(1)
    for seed in range(6):
        m = _fit(n=n, seed=seed, edges=((0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (4, 5, 1.0)))
        allx = np.array(list(itertools.product([0, 1], repeat=n)))
        lp = np.array([m.logprob(x) for x in allx])
        for _ in range(5):
            k = int(rng.integers(1, 4))
            vs = rng.choice(n, k, replace=False)
            assign = {int(v): int(rng.integers(0, 2)) for v in vs}
            mask = np.all([allx[:, v] == s for v, s in assign.items()], axis=0)
            best = lp[mask].max()
            x = m.conditional_mpc(assign)
            assert all(x[v] == s for v, s in assign.items())
            assert abs(m.logprob(x) - best) < 1e-8


def test_conditional_mpc_empty_assign_is_mpc():
    m = _fit()
    assert abs(m.logprob(m.conditional_mpc({})) - m.logprob(m.mpc())) < 1e-9


def test_optimistic_model_is_a_distribution_and_can_change_argmax():
    n = 4
    X = np.zeros((20, n), dtype=int)
    X[:2, 0] = 1                                   # state 1 of x0 is rare (2 of 20)
    m = POMModel.fit(n, [], X, np.ones(20), 4, 1.0)
    base = [np.argmax(t, axis=1) for t in m.fdm.parameters]
    assert any(t[0] == 0 for t in base)
    opt = m.optimistic_model(50.0)
    for t in opt.fdm.parameters:
        assert np.allclose(t.sum(axis=1), 1.0) and np.all(t > 0)
    changed = [np.argmax(t, axis=1) for t in opt.fdm.parameters]
    assert any((a != b).any() for a, b in zip(base, changed))
    # zero bonus reproduces the mean model
    for a, b in zip(m.optimistic_model(0.0).fdm.parameters, m.fdm.parameters):
        assert np.allclose(a, b)


def test_posterior_counts_scale_with_ess_not_weight_mass():
    rng = np.random.default_rng(2)
    X = rng.integers(0, 2, (100, 3))
    w = np.ones(100)
    m1 = POMModel.fit(3, [], X, w, 4, 1.0)
    m2 = POMModel.fit(3, [], X, 10.0 * w, 4, 1.0)   # same ESS, 10x weight mass
    for a, b in zip(m1.counts, m2.counts):
        assert np.allclose(a, b)
    for a, b in zip(m1.fdm.parameters, m2.fdm.parameters):
        assert np.allclose(a, b, atol=0.05)


def test_omp_pairs_recovers_planted_pairs():
    rng = np.random.default_rng(3)
    n, m = 12, 600
    X = rng.integers(0, 2, (m, n))
    S = 2 * X - 1
    f = S[:, 0] * S[:, 1] + 0.9 * S[:, 4] * S[:, 7] + 0.3 * S[:, 2] + 0.05 * rng.standard_normal(m)
    sel = omp_pairs(X, f)
    assert {(0, 1), (4, 7)} <= set(sel)
    assert len(sel) <= 3


def test_omp_pairs_false_positive_rate_is_small_on_noise():
    hits = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        X = rng.integers(0, 2, (400, 12))
        hits += len(omp_pairs(X, rng.standard_normal(400))) > 0
    assert hits <= 4          # Bonferroni 5% level over 66 pairs: about 1-2 expected


@pytest.mark.parametrize("tag", [
    "pom-ALG.q1", "pom-ALG.q1-RM.2", "pom-ALG.q2", "pom-ALG.q3", "pom-ALG.q4", "pom-ALG.q5",
])
def test_q_sketches_respect_budget_and_dedup(tag):
    p = make_problem("trap3", 12, 1)
    calls = []
    orig = p.fitness

    def counted(x):
        calls.append(tuple(x))
        return orig(x)

    p.fitness = counted
    o = build_pom(tag, p, 200, 5)
    r = o.run()
    assert r["n_evals"] <= 200
    assert len(calls) == r["n_evals"] == len(set(calls))
    assert len(o.store.ledger.tags) == r["n_evals"]


def test_q5_recovers_trap3_blocks_and_solves():
    p = make_problem("trap3", 30, 1)
    o = build_pom("pom-ALG.q5", p, 1200, 1)
    r = o.run()
    q = o.edge_quality()
    assert q["edge_recall"] == 1.0 and q["edge_precision"] >= 0.9
    assert r["best_f"] >= p.optimum - 1e-9
    assert r["n_evals"] < 800


def test_solve_surrogate_and_q5_on_ising():
    from pateda.pom.q1 import omp_model, solve_surrogate
    p = make_problem("ising", 16, 1)
    rng = np.random.default_rng(1)
    X = rng.integers(0, 2, (16 * 16, 16))
    f = np.array([p.fitness(x) for x in X])
    sel, couplings, singles, w0 = omp_model(X, f, adaptive=True)
    cand = solve_surrogate(16, singles, couplings, rng)
    assert p.fitness(cand) == p.optimum or p.fitness(1 - cand) == p.optimum

    o = build_pom("pom-ALG.q5", p, 400, 1)
    r = o.run()
    assert r["success"] is True and r["best_f"] == p.optimum


def test_q5_solves_trap5():
    p = make_problem("trap5", 15, 1)
    o = build_pom("pom-ALG.q5", p, 600, 1)
    r = o.run()
    assert r["success"] is True and r["best_f"] == p.optimum

