"""Tests of the Markov-k antipodal sketches M1-M10 (docs/POM_mk_model_family.md)."""
import itertools

import numpy as np
import pytest

from pateda.pom import build_pom, make_problem
from pateda.pom.config import POMConfig, format_tag, parse_tag
from pateda.pom.mk import (M6, build_sequences, fit_mk, greedy_extend, sample_window,
                           seq_parents, top_configs)

TAGS = [f"pom-ALG.m{i}-W.boltz" for i in range(1, 11)]


def _data(n=8, m=150, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, (m, n)), rng.random(m) + 0.1


def test_config_roundtrip_mk_keys():
    cfg = POMConfig(alg="m6", mk_kmax=3, struct_every=6, refresh=12)
    assert parse_tag(format_tag(cfg)) == cfg
    with pytest.raises(ValueError):
        POMConfig(alg="m6", struct_every=0)


def test_sequences_follow_mi_and_share_prefix():
    n = 12
    rng = np.random.default_rng(0)
    mi = 0.01 * rng.random((n, n))
    mi = (mi + mi.T) / 2
    chain = [5, 2, 9, 0, 7, 11, 1, 3, 10, 4, 8, 6]
    for a, b in zip(chain[:-1], chain[1:]):
        mi[a, b] = mi[b, a] = 1.0
    fmi = np.zeros(n)
    fmi[5] = 1.0
    seqs = build_sequences(mi, fmi, 4, rng, top=1)
    assert seqs[1] == chain
    for k in range(5):
        assert sorted(seqs[k]) == list(range(n))
        assert seqs[k][: min(k, 2)] == chain[: min(k, 2)] and seqs[k][0] == 5
    for k in (2, 3, 4):
        assert seqs[k][:k] == seqs[1][:k]
    assert greedy_extend([5], mi, 1, rng, until=3) == [5, 2, 9]


def test_first_variable_is_among_the_top_fitness_mi():
    n = 10
    mi = np.random.default_rng(1).random((n, n))
    fmi = np.arange(n, dtype=float)
    rng = np.random.default_rng(2)
    firsts = {build_sequences(mi, fmi, 2, rng, top=3)[1][0] for _ in range(40)}
    assert firsts <= {9, 8, 7} and len(firsts) > 1


def test_parents_are_the_previous_k_variables_of_the_sequence():
    seq = [4, 1, 7, 0, 3, 6, 2, 5]
    for k in range(5):
        par = seq_parents(seq, k)
        for pos, v in enumerate(seq):
            assert par[v] == sorted(seq[max(0, pos - k): pos]) and len(par[v]) == min(k, pos)
    X, w = _data()
    m = fit_mk(8, seq, 3, X, w)
    assert m.order == seq and all(m.parents[v] == seq_parents(seq, 3)[v] for v in range(8))
    assert all(np.allclose(t.sum(axis=1), 1.0) for t in m.fdm.parameters)


@pytest.mark.parametrize("k", [0, 1, 2, 3, 4])
def test_top_configs_are_exact(k):
    n = 9
    X, w = _data(n)
    seq = [int(v) for v in np.random.default_rng(k).permutation(n)]
    m = fit_mk(n, seq, k, X, w)
    allx = np.array(list(itertools.product([0, 1], repeat=n)))
    lp = m.logprob_batch(allx)
    top = top_configs(m, k, 4)
    assert np.allclose([s for s, _ in top], np.sort(lp)[::-1][:4])
    assert all(abs(m.logprob(x) - s) < 1e-9 for s, x in top)
    assert abs(m.logprob(m.mpc()) - top[0][0]) < 1e-9


def test_window_resampling_changes_only_the_window():
    n = 10
    X, w = _data(n)
    seq = list(range(n))[::-1]
    m = fit_mk(n, seq, 2, X, w)
    rng = np.random.default_rng(0)
    x = rng.integers(0, 2, n)
    for _ in range(30):
        y = sample_window(m, x, 3, 3, rng)
        outside = [seq[p] for p in list(range(0, 3)) + list(range(6, n))]
        assert np.array_equal(y[outside], x[outside])


def test_segment_and_partial_reshuffle_keep_the_rest_of_the_sequence():
    p = make_problem("trap3", 24, 1)
    o = build_pom("pom-ALG.m6-W.boltz", p, 400, 3)
    o.store.target = None
    o.start()
    k = 3
    seq = [int(v) for v in np.random.default_rng(0).permutation(24)]
    assert o.segment([], k, 6) is None
    a, b = o.segment([5, 6, 7, 15], k, 6)
    assert 3 <= b - a <= 6 and a <= 5 and b >= 8                       # the cluster with most members
    a, b = o.segment([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], k, 6)
    assert b - a == 6
    mi = np.random.default_rng(1).random((24, 24))
    mi = mi + mi.T
    for mode in ("greedy", "random"):
        o.RESHUF = mode
        new = o.reshuffle(seq, (6, 12), mi, k)
        assert new[:6] == seq[:6] and new[12:] == seq[12:] and sorted(new[6:12]) == sorted(seq[6:12])
        pa0, pa1 = seq_parents(seq, k), seq_parents(new, k)
        same = [seq[q] for q in list(range(0, 6)) + list(range(12 + k, 24))]
        assert all(pa0[v] == pa1[v] for v in same)                      # untouched factors keep their parents


def test_linear_control_uses_the_identity_sequence_and_never_remakes():
    p = make_problem("trap3", 15, 1)
    o = build_pom("pom-ALG.m9-W.boltz", p, 300, 2)
    r = o.run()
    assert all(s == list(range(15)) for s in o.seqs.values())
    assert r["remakes"] == 0


@pytest.mark.parametrize("tag", TAGS)
def test_m_sketches_respect_budget_and_dedup(tag):
    p = make_problem("trap3", 12, 1)
    calls = []
    orig = p.fitness

    def counted(x):
        calls.append(tuple(x))
        return orig(x)

    p.fitness = counted
    o = build_pom(tag, p, 150, 3)
    r = o.run()
    assert r["n_evals"] <= 150
    assert len(calls) == r["n_evals"] == len(set(calls))
    assert len(o.store.ledger.tags) == r["n_evals"]


def test_models_cover_k_0_to_4_and_scores_are_cross_validated():
    p = make_problem("nk3", 20, 1)
    o = build_pom("pom-ALG.m2-W.boltz", p, 200, 2)
    r = o.run()
    assert sorted(o.models) == [0, 1, 2, 3, 4]
    assert all(-1.0 <= m.rho <= 1.0 for m in o.models.values())
    assert o.cur.rho == max(m.rho for m in o.models.values())
    for k, m in o.models.items():
        assert max(len(m.model.parents[v]) for v in range(20)) == k
    assert len(r["mk_rho"]) == 5


def test_mpc_all_scores_models_by_fitness():
    p = make_problem("trap3", 18, 1)
    o = build_pom("pom-ALG.m1-W.boltz", p, 300, 2)
    r = o.run()
    assert r["refreshes"] >= 3 and sum(r["model_use"]) > 0
    assert abs(o.mpcfit - 0.5).max() > 0                      # the MPC fitness moved the model scores


def test_partial_variants_count_their_reshuffles_and_gate_only_rejects():
    p = make_problem("trap3", 24, 1)
    for tag in ("pom-ALG.m6-W.boltz", "pom-ALG.m8-W.boltz"):
        o = build_pom(tag, p, 480, 3)
        r = o.run()
        assert r["partial_try"] >= r["partial_acc"] + r["partial_rej"]
    assert r["partial_try"] > 0
    assert M6.GATE is False


def test_permuted_problem_is_the_same_landscape():
    for name in ("trap3", "nk3", "ising"):
        n = 25 if name == "ising" else 30
        q = make_problem(name + "~p", n, 2)
        p = make_problem(name, n, 2)
        assert q.fitness(q.opt_solution) == pytest.approx(q.optimum) == pytest.approx(p.optimum)
        assert len(q.true_edges) == len(p.true_edges)
        assert q.true_edges != p.true_edges
