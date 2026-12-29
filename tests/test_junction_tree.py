"""Calibrated junction-tree marginals / max-marginals, checked against enumeration."""
import itertools

import numpy as np
import pytest
from scipy.special import logsumexp

from pateda.inference import (
    JunctionTreeIntractable, build_junction_tree, clique_deltas, compute_model_mpc,
    model_logprob, normalized_logprob,
)
from pateda.inference.model_logprob import build_factor_graph
from tests.test_model_probability import ALL, CARD, N, NORMALIZED, _models, _population


@pytest.fixture(scope="module")
def models():
    return _models(_population())


SINGLE = ["umda", "tree", "mnfda", "mnfda_mn", "ebna", "hboa", "jt_bn", "moa", "kikuchi"]


def _enum_marginal(score, S):
    """Exact marginal of exp(score) over S by enumeration, axes in sorted-S order."""
    p = np.exp(score - logsumexp(score))
    out = np.zeros([int(CARD[v]) for v in S])
    for x, pr in zip(ALL, p):
        out[tuple(x[list(S)])] += pr
    return out


def _enum_maxmarg(score, S):
    out = np.full([int(CARD[v]) for v in S], -np.inf)
    for x, s in zip(ALL, score):
        i = tuple(x[list(S)])
        out[i] = max(out[i], s)
    return out


@pytest.mark.parametrize("name", SINGLE)
def test_marginals_and_max_marginals_match_enumeration(models, name):
    g = build_factor_graph(models[name], CARD)
    score = g.logprob(ALL)
    scopes = [s.all for s in g.scopes] + [(0,), (3, 4), (1, 5)]
    jt = build_junction_tree(g, query_scopes=[(3, 4), (1, 5)])
    assert jt.log_partition == pytest.approx(logsumexp(score), abs=1e-8)
    assert jt.log_max_score == pytest.approx(score.max(), abs=1e-8)
    for S in scopes:
        S = tuple(sorted(S))
        assert np.allclose(jt.marginal(S), _enum_marginal(score, S), atol=1e-9), (name, S)
        assert np.allclose(jt.max_marginal(S), _enum_maxmarg(score, S), atol=1e-8), (name, S)


@pytest.mark.parametrize("name", ["umda", "tree", "ebna", "jt_bn", "mnfda"])
def test_global_max_equals_model_mpc(models, name):
    m = models[name]
    g = build_factor_graph(m, CARD)
    mpc = compute_model_mpc(m, CARD)
    assert g.logprob(mpc[None])[0] == pytest.approx(build_junction_tree(g).log_max_score, abs=1e-8)


@pytest.mark.parametrize("name", ["umda", "tree", "ebna", "jt_bn", "kikuchi"])
def test_scaffold_or_any_elimination_order_gives_same_answers(models, name):
    g = build_factor_graph(models[name], CARD)
    score = g.logprob(ALL)
    order = list(np.random.default_rng(3).permutation(N))
    try:
        jt = build_junction_tree(g, elimination_order=order)
    except JunctionTreeIntractable:
        pytest.skip("random order too wide")
    assert np.allclose(jt.marginal((2,)), _enum_marginal(score, (2,)), atol=1e-9)
    assert np.allclose(jt.max_marginal((2,)), _enum_maxmarg(score, (2,)), atol=1e-8)


def test_forest_and_isolated_variables(models):
    # UMDA is a forest of singletons: per-tree logmax must be added across trees
    g = build_factor_graph(models["umda"], CARD)
    jt = build_junction_tree(g)
    assert len(jt.roots) == N
    score = g.logprob(ALL)
    for v in range(N):
        assert np.allclose(jt.max_marginal((v,)), _enum_maxmarg(score, (v,)), atol=1e-9)


def test_mixed_cardinalities():
    from pateda.learning.bounded_bn import LearnBoundedBN
    card = np.array([2, 3, 2, 4, 3])
    rng = np.random.default_rng(1)
    X = np.stack([rng.integers(0, c, 600) for c in card], axis=1)
    X[:, 1] = (X[:, 0] + rng.integers(0, 2, 600)) % 3
    X[:, 3] = (X[:, 1] + X[:, 2]) % 4
    m = LearnBoundedBN(method="dg", k=2).learn(0, 5, card, X, None)
    g = build_factor_graph(m, card)
    allx = np.array(list(itertools.product(*[range(int(c)) for c in card])))
    score = g.logprob(allx)
    jt = build_junction_tree(g, query_scopes=[(1, 3)])
    assert jt.log_partition == pytest.approx(0.0, abs=1e-8)
    p = np.exp(score)
    ref = np.zeros((3, 4))
    mm = np.full((3, 4), -np.inf)
    for x, pr, s in zip(allx, p, score):
        ref[x[1], x[3]] += pr
        mm[x[1], x[3]] = max(mm[x[1], x[3]], s)
    assert np.allclose(jt.marginal((1, 3)), ref, atol=1e-9)
    assert np.allclose(jt.max_marginal((1, 3)), mm, atol=1e-8)


def test_mixture_marginals(models):
    for name in ("mix_trees", "mix_kikuchi"):
        g = build_factor_graph(models[name], CARD)
        S = (0, 4)
        jt = build_junction_tree(g, query_scopes=[S])
        comp = []
        for lw, c in zip(g.log_weights, g.components):
            sc = c.logprob(ALL)
            comp.append(np.exp(lw) * _enum_marginal(sc, S))
        assert np.allclose(jt.marginal(S), sum(comp), atol=1e-9), name
        with pytest.raises(NotImplementedError):
            jt.max_marginal(S)


@pytest.mark.parametrize("name", ["kikuchi", "moa", "mix_kikuchi"] + NORMALIZED)
def test_normalize_true_gives_a_distribution(models, name):
    lp = model_logprob(models[name], ALL, CARD, normalize=True)
    assert np.exp(lp).sum() == pytest.approx(1.0, abs=1e-8)


def test_normalize_is_noop_for_normalized_models(models):
    for name in NORMALIZED:
        assert np.allclose(model_logprob(models[name], ALL, CARD, normalize=True),
                           model_logprob(models[name], ALL, CARD))


def test_unnormalized_logprob_differs_by_log_partition(models):
    g = build_factor_graph(models["kikuchi"], CARD)
    lz = logsumexp(g.logprob(ALL))
    assert np.allclose(normalized_logprob(g, ALL), g.logprob(ALL) - lz)


def test_intractable_treewidth_raises():
    from pateda.inference.model_logprob import FactorGraph, CliqueScope, TableFactor
    n = 12
    card = np.full(n, 2)
    rng = np.random.default_rng(0)
    facs, scs = [], []
    for i in range(n):
        for j in range(i + 1, n):
            facs.append(TableFactor((i, j), rng.normal(size=(2, 2))))
            scs.append(CliqueScope((j,), (i, j), 0))
    g = FactorGraph(card, facs, scs, False, "dense")
    with pytest.raises(JunctionTreeIntractable):
        build_junction_tree(g, max_table_size=64)


def test_unqueryable_scope_is_reported(models):
    jt = build_junction_tree(build_factor_graph(models["tree"], CARD))
    with pytest.raises(ValueError):
        jt.marginal((0, 1, 2, 3, 4, 5, 6))


# ------------------------------------------------------------------ clique_deltas
@pytest.mark.parametrize("name", ["umda", "tree", "ebna", "jt_bn", "mnfda", "kikuchi", "moa"])
@pytest.mark.parametrize("scope", ["new", "all", "variables"])
def test_exact_marginal_selection(models, name, scope):
    m = models[name]
    g = build_factor_graph(m, CARD)
    score = g.logprob(ALL)
    X = ALL[[5, 77, 100]]
    res = clique_deltas(m, X, CARD, scope=scope, selection="marginal", graph=g)
    assert res.marginal_source == "exact"
    for c, S in enumerate(res.variables):
        marg = _enum_marginal(score, S).ravel()
        for r in range(len(X)):
            cur = np.ravel_multi_index(tuple(X[r, list(S)]), [int(CARD[v]) for v in S])
            if len(marg) == 1:
                continue
            marg2 = marg.copy()
            marg2[cur] = -1
            want = np.unravel_index(marg2.argmax(), [int(CARD[v]) for v in S])
            got = tuple(res.best[c][r])
            # ties in the marginal may legitimately pick another argmax
            assert marg2[np.ravel_multi_index(got, [int(CARD[v]) for v in S])] == pytest.approx(marg2.max())


@pytest.mark.parametrize("name", ["umda", "tree", "ebna", "jt_bn", "mnfda", "kikuchi", "moa"])
def test_max_marginal_selection_and_completion_gain(models, name):
    m = models[name]
    g = build_factor_graph(m, CARD)
    score = g.logprob(ALL)
    X = ALL[[5, 77, 100]]
    res = clique_deltas(m, X, CARD, scope="new", selection="max_marginal", graph=g)
    lp = g.logprob(X)
    for c, S in enumerate(res.variables):
        mm = _enum_maxmarg(score, S).ravel()
        cards = [int(CARD[v]) for v in S]
        for r in range(len(X)):
            cur = np.ravel_multi_index(tuple(X[r, list(S)]), cards)
            mm2 = mm.copy()
            mm2[cur] = -np.inf
            if len(mm) == 1:
                continue
            gi = np.ravel_multi_index(tuple(res.best[c][r]), cards)
            assert mm2[gi] == pytest.approx(mm2.max())
            assert res.completion_gain[r, c] == pytest.approx(mm2.max() - lp[r])
            # delta is still the exact change of the chosen move
            x2 = X[r].copy()
            x2[list(S)] = res.best[c][r]
            assert res.delta[r, c] == pytest.approx(g.logprob(x2[None])[0] - lp[r])
            # completion can never be worse than the plain move
            assert res.completion_gain[r, c] >= res.delta[r, c] - 1e-9


def test_max_marginal_not_for_mixtures(models):
    with pytest.raises(NotImplementedError):
        clique_deltas(models["mix_trees"], ALL[:2], CARD, selection="max_marginal")


def test_mixture_exact_marginal_selection(models):
    res = clique_deltas(models["mix_trees"], ALL[:3], CARD, scope="new", selection="marginal")
    assert res.marginal_source == "exact"
    assert np.isfinite(res.delta).all() or np.isneginf(res.delta).any()


def test_population_source_still_works(models):
    res = clique_deltas(models["tree"], ALL[:3], CARD, selection="marginal",
                        reference_population=_population())
    assert res.marginal_source == "population"
    res = clique_deltas(models["tree"], ALL[:3], CARD, selection="marginal",
                        marginal_source="exact", reference_population=_population())
    assert res.marginal_source == "exact"


def test_best_completion_of_global_mpc_has_zero_gain(models):
    m = models["jt_bn"]
    x = compute_model_mpc(m, CARD)
    res = clique_deltas(m, x, CARD, scope="variables", selection="max_marginal")
    g = build_factor_graph(m, CARD)
    # at the MPC every best alternative completes to something no better than x
    assert (res.completion_gain <= 1e-9).all()
