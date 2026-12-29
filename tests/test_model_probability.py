"""Tests for model_logprob, clique_deltas and the rank diagnostics.

Every claim is checked by brute force: the scores are compared with the model's own
sampler/table conventions (sum over all configurations, existing log-prob helpers)
and every clique delta is compared with a full recomputation of ``model_logprob``.
"""
import itertools

import numpy as np
import pytest

from pateda.core.models import BayesianNetworkModel
from pateda.inference import (
    clique_deltas, factorized_config_logprob, mixture_config_logprob,
    model_logprob, model_quality_report, model_rank_correlation, model_score_info,
    rank_correlation, rank_discrepancy,
)
from pateda.learning.bounded_bn import LearnBoundedBN
from pateda.learning.ebna import LearnEBNA
from pateda.learning.hboa import LearnHBOA
from pateda.learning.mixture_kikuchi import LearnMixtureKikuchi
from pateda.learning.mixture_trees import LearnMixtureTrees
from pateda.learning.mnfda import LearnMNFDA
from pateda.learning.mnkikuchi import LearnKikuchi
from pateda.learning.moa import LearnMOA
from pateda.learning.tree import LearnTreeModel
from pateda.learning.umda import LearnUMDA
from pateda.sampling.kikuchi import kikuchi_logscore

N = 7
CARD = np.full(N, 2)
ALL = np.array(list(itertools.product(range(2), repeat=N)))


def _population(seed=0, m=1200):
    rng = np.random.default_rng(seed)
    X = np.zeros((m, N), dtype=int)
    for blk in [(0, 1, 2), (3, 4, 5), (6,)]:
        a = rng.integers(0, 2, m)
        for j in blk:
            X[:, j] = a ^ (rng.random(m) < 0.15)
    return X


@pytest.fixture(scope="module")
def pop():
    return _population()


def _models(pop):
    return {
        "umda": LearnUMDA().learn(0, N, CARD, pop, None),
        "tree": LearnTreeModel().learn(0, N, CARD, pop, None),
        "mnfda": LearnMNFDA(return_factorized=True).learn(0, N, CARD, pop, None),
        "mnfda_mn": LearnMNFDA(return_factorized=False).learn(0, N, CARD, pop, None),
        "ebna": LearnEBNA().learn(0, N, CARD, pop, None),
        "hboa": LearnHBOA().learn(0, N, CARD, pop, None),
        "jt_bn": LearnBoundedBN(method="dg", k=3).learn(0, N, CARD, pop, None),
        "moa": LearnMOA().learn(0, N, CARD, pop, None),
        "kikuchi": LearnKikuchi(alpha=0.5, max_neighbors=4).learn(0, N, CARD, pop, None),
        "mix_trees": LearnMixtureTrees(n_components=3).learn(0, N, CARD, pop, None),
        "mix_kikuchi": LearnMixtureKikuchi(n_components=2).learn(0, N, CARD, pop, None),
    }


@pytest.fixture(scope="module")
def models(pop):
    return _models(pop)


NORMALIZED = ["umda", "tree", "mnfda", "mnfda_mn", "ebna", "hboa", "jt_bn", "mix_trees"]


@pytest.mark.parametrize("name", NORMALIZED)
def test_logprob_is_a_normalized_distribution(models, name):
    lp = model_logprob(models[name], ALL, CARD)
    assert np.exp(lp).sum() == pytest.approx(1.0, abs=1e-6)
    assert model_score_info(models[name], CARD)["normalized"]


def test_logprob_matches_existing_helpers(models):
    for name in ("umda", "tree", "mnfda"):
        m = models[name]
        ref = [factorized_config_logprob(m.structure, m.parameters, CARD, x) for x in ALL]
        assert np.allclose(model_logprob(m, ALL, CARD), ref)
    m = models["mix_trees"]
    ref = [mixture_config_logprob(m, CARD, x) for x in ALL]
    assert np.allclose(model_logprob(m, ALL, CARD), ref)
    k = models["kikuchi"]
    assert np.allclose(model_logprob(k, ALL, CARD), kikuchi_logscore(k, ALL, CARD), atol=1e-9)


def test_bn_logprob_matches_manual_chain_rule(models):
    m = models["ebna"]
    x = ALL[37]
    tot = 0.0
    for v in range(N):
        info = m.parameters[v]
        pa = [int(p) for p in info["parents"]]
        cpd = np.asarray(info["cpd"], float)
        if not pa:
            p = cpd.ravel()[x[v]]
        else:
            mult = np.cumprod([1] + [int(CARD[q]) for q in pa[:-1]])
            p = cpd[int((x[pa] * mult).sum()), x[v]]
        tot += np.log(p)
    assert model_logprob(m, x, CARD) == pytest.approx(tot)


def test_unnormalized_models_are_flagged(models):
    assert model_score_info(models["kikuchi"], CARD)["kind"] == "unnormalized"
    assert model_score_info(models["moa"], CARD)["kind"] == "pseudo_likelihood"
    assert not model_score_info(models["mix_kikuchi"], CARD)["normalized"]


def test_unsupported_model_raises():
    from pateda.core.models import GaussianModel
    with pytest.raises(NotImplementedError):
        model_logprob(GaussianModel(), np.zeros((2, 3)), np.full(3, 2))


@pytest.mark.parametrize("name", list(_models(_population()).keys()))
@pytest.mark.parametrize("scope", ["new", "all", "variables"])
def test_deltas_match_brute_force(models, name, scope):
    """Every entry of every delta table == full recomputation of model_logprob."""
    m = models[name]
    rng = np.random.default_rng(3)
    X = rng.integers(0, 2, (3, N))
    res = clique_deltas(m, X, CARD, scope=scope, return_tables=True)
    base = model_logprob(m, X, CARD)
    assert np.allclose(res.logprob, base)
    for c, S in enumerate(res.variables):
        D = res.tables[c]
        for cfg in itertools.product(*[range(2)] * len(S)):
            Y = X.copy()
            Y[:, list(S)] = cfg
            exact = model_logprob(m, Y, CARD) - base
            assert np.allclose(D[(slice(None),) + cfg], exact, atol=1e-9), (name, scope, S, cfg)
        # the reported best alternative is the argmax over configurations != current
        for r in range(len(X)):
            cur = tuple(X[r, list(S)])
            vals = {cfg: D[(r,) + cfg] for cfg in itertools.product(*[range(2)] * len(S))
                    if cfg != cur}
            bcfg = max(vals, key=vals.get)
            assert res.delta[r, c] == pytest.approx(vals[bcfg])
            assert tuple(res.best[c][r]) != cur
            assert tuple(res.best[c][r]) == bcfg or vals[tuple(res.best[c][r])] == pytest.approx(vals[bcfg])


def test_population_batch_equals_single_rows(models):
    m = models["jt_bn"]
    rng = np.random.default_rng(7)
    X = rng.integers(0, 2, (5, N))
    batch = clique_deltas(m, X, CARD)
    for r in range(5):
        single = clique_deltas(m, X[r], CARD)
        assert np.allclose(single.delta[0], batch.delta[r])
        for c in range(len(batch.variables)):
            assert np.array_equal(single.best[c][0], batch.best[c][r])


def test_mixed_cardinality_bn_and_fda():
    rng = np.random.default_rng(1)
    card = np.array([2, 3, 4, 2, 3])
    n = len(card)
    X = np.stack([rng.integers(0, c, 800) for c in card], axis=1)
    X[:, 1] = (X[:, 0] + (rng.random(800) < .2) * rng.integers(0, 3, 800)) % 3
    X[:, 4] = (X[:, 2] + (rng.random(800) < .2)) % 3
    for m in (LearnEBNA().learn(0, n, card, X, None),
              LearnMNFDA(return_factorized=True).learn(0, n, card, X, None)):
        allx = np.array(list(itertools.product(*[range(c) for c in card])))
        assert np.exp(model_logprob(m, allx, card)).sum() == pytest.approx(1.0, abs=1e-6)
        x = allx[rng.integers(len(allx))]
        res = clique_deltas(m, x, card, scope="all", return_tables=True)
        base = model_logprob(m, x, card)
        for c, S in enumerate(res.variables):
            for cfg in itertools.product(*[range(card[v]) for v in S]):
                y = x.copy()
                y[list(S)] = cfg
                assert res.tables[c][(0,) + cfg] == pytest.approx(model_logprob(m, y, card) - base)


def test_marginal_selection_uses_reference_marginals(models, pop):
    m = models["jt_bn"]
    x = pop[0]
    res = clique_deltas(m, x, CARD, scope="variables", selection="marginal",
                        reference_population=pop)
    for v in range(N):
        marg1 = (pop[:, v].sum() + 1) / (len(pop) + 2)
        expect = 1 if marg1 > 0.5 else 0
        if x[v] == expect:           # most frequent value is current -> the other one
            expect = 1 - expect
        assert res.best[v][0][0] == expect
        y = x.copy()
        y[v] = res.best[v][0][0]
        assert res.delta[0, v] == pytest.approx(
            model_logprob(m, y, CARD) - model_logprob(m, x, CARD))


def test_apply_and_ranking(models, pop):
    m = models["jt_bn"]
    res = clique_deltas(m, pop[:2], CARD, scope="variables")
    c, S, vals, d = res.best_move(1)
    y = res.apply(pop[:2], 1, c)
    assert model_logprob(m, y, CARD) - model_logprob(m, pop[1], CARD) == pytest.approx(d)
    assert d == res.delta[1].max()


def test_rank_diagnostics_known_values():
    f = np.arange(10.0)
    assert rank_correlation(f, f) == pytest.approx(1.0)
    assert rank_correlation(-f, f) == pytest.approx(-1.0)
    assert rank_correlation(f, f, "kendall", maximize=False) == pytest.approx(-1.0)
    assert np.allclose(rank_discrepancy(f, f), 0.0)
    d = rank_discrepancy(f[::-1], f)
    assert d[0] == pytest.approx(1.0) and d[-1] == pytest.approx(-1.0)
    assert np.isnan(rank_correlation(np.ones(10), f))


def test_model_quality_orders_models_on_deceptive_function(pop):
    """On a trap the univariate model has a lower rank correlation than a model with
    the right dependencies."""
    rng = np.random.default_rng(5)
    n = 15
    card = np.full(n, 2)
    P = (rng.random((1500, n)) < 0.55).astype(int)
    u = P.reshape(len(P), -1, 5).sum(2)
    f = np.where(u == 5, 5, 4 - u).sum(1).astype(float)
    order = np.argsort(-f)
    sel = P[order[:450]]
    mask = np.zeros(len(P), bool)
    mask[order[:450]] = True
    rho = {}
    for name, learner in [("umda", LearnUMDA()), ("jt", LearnBoundedBN(method="dg", k=4))]:
        m = learner.learn(0, n, card, sel, None)
        rho[name] = model_rank_correlation(m, P, f, card)
        rep = model_quality_report(m, P, f, card, mask=mask)
        assert rep["spearman"] == pytest.approx(rho[name])
        assert rep["uncertainty"].shape == (len(P),)
        assert "spearman_not_selected" in rep
    assert rho["jt"] > rho["umda"]
