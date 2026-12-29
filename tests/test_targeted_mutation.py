"""SampleTargetedMutation (roadmap 4.3.1)."""
import numpy as np
import pytest

from pateda.inference.model_logprob import model_logprob
from pateda.learning.fda import LearnFDA
from pateda.learning.tree import LearnTreeModel
from pateda.sampling.targeted_mutation import SampleTargetedMutation

N = 12
CARD = np.full(N, 2)


def _data(seed=0, n=200):
    rng = np.random.default_rng(seed)
    pop = rng.integers(0, 2, (n, N))
    for i in range(0, N, 3):                 # coupled triples
        pop[:, i + 1] = pop[:, i]
        pop[:, i + 2] = pop[:, i]
    fit = pop.sum(1).astype(float) + rng.normal(0, 0.1, n)
    return pop, fit


def test_shape_and_validity():
    pop, fit = _data()
    model = LearnTreeModel().learn(0, N, CARD, pop[:80], fit[:80])
    out = SampleTargetedMutation(50).sample(N, model, CARD, pop, fit, rng=np.random.default_rng(1))
    assert out.shape == (50, N) and set(np.unique(out)) <= {0, 1}


def test_moves_increase_model_logprob():
    rng = np.random.default_rng(5)
    pop = np.zeros((200, N), dtype=int)
    bits = rng.random((200, 4)) < 0.8           # four coupled triples, mostly ones
    for i in range(4):
        pop[:, 3 * i:3 * i + 3] = bits[:, [i]]
    fit = rng.normal(size=200)                  # fitness unrelated: discrepancy is noise
    cliques = np.array([[0, 3, 3 * i, 3 * i + 1, 3 * i + 2] for i in range(4)])
    model = LearnFDA(cliques=cliques).learn(0, N, CARD, pop, fit)
    out = SampleTargetedMutation(100, fallback="copy").sample(
        N, model, CARD, pop, fit, rng=np.random.default_rng(2))
    # mutants are moves toward higher model probability: they are on average more
    # probable than the population they were derived from
    lp_pop = model_logprob(model, pop, CARD)
    lp_out = model_logprob(model, out, CARD)
    assert lp_out.mean() > lp_pop.mean()


def test_reproducible_and_focus_modes():
    pop, fit = _data(3)
    model = LearnTreeModel().learn(0, N, CARD, pop, fit)
    for focus in ("both", "overconfident", "blind"):
        s = SampleTargetedMutation(30, focus=focus)
        a = s.sample(N, model, CARD, pop, fit, rng=np.random.default_rng(7))
        b = s.sample(N, model, CARD, pop, fit, rng=np.random.default_rng(7))
        np.testing.assert_array_equal(a, b)


def test_stacking_changes_disjoint_cliques():
    # 4 independent coupled triples, strongly biased to all-ones; source starts at all-zeros.
    rng = np.random.default_rng(4)
    pop = np.ones((200, N), dtype=int)
    pop[:20] = 0
    fit = rng.normal(size=200)
    cliques = np.array([[0, 3, 0, 1, 2], [0, 3, 3, 4, 5],
                        [0, 3, 6, 7, 8], [0, 3, 9, 10, 11]])
    model = LearnFDA(cliques=cliques).learn(0, N, CARD, pop, fit)
    # Feed only all-zero sources (discrepant against all-ones model) so every mutant has 4 moves
    src = np.zeros((20, N), dtype=int)
    src_fit = np.arange(20, dtype=float)
    r1 = SampleTargetedMutation(40, max_cliques=1, fallback="copy").sample(
        N, model, CARD, src, src_fit, rng=np.random.default_rng(1))
    r3 = SampleTargetedMutation(40, max_cliques=3, fallback="copy").sample(
        N, model, CARD, src, src_fit, rng=np.random.default_rng(1))
    assert r1.shape == r3.shape == (40, N)
    assert np.all(r1.sum(axis=1) == 3)   # exactly 1 triple flipped
    assert np.all(r3.sum(axis=1) == 9)   # 3 factor-disjoint triples flipped
    assert model_logprob(model, r3, CARD).mean() > model_logprob(model, r1, CARD).mean()


def test_stacking_respects_factor_coupling():
    """On a chain 0-1-2-3, cliques (0,1) and (2,3) are variable-disjoint yet
    coupled via factor (1,2). Stacking must not apply both conflicting moves."""
    from pateda.core.models import FactorizedModel

    struct = np.array([[0, 1, 0, 0], [1, 1, 0, 1], [1, 1, 1, 2], [1, 1, 2, 3]])
    tables = [
        np.array([0.5, 0.5]),
        np.array([[0.9, 0.1], [0.1, 0.9]]),
        np.array([[0.99, 0.01], [0.01, 0.99]]),
        np.array([[0.9, 0.1], [0.1, 0.9]]),
    ]
    tm = FactorizedModel(structure=struct, parameters=tables, metadata={})
    x0 = np.array([[0, 0, 1, 1], [0, 0, 0, 0]])
    f0 = np.array([0.0, 1.0])
    lp_before = model_logprob(tm, x0[0], np.full(4, 2))
    out = SampleTargetedMutation(20, max_cliques=2, fallback="copy").sample(
        4, tm, np.full(4, 2), x0, f0, rng=np.random.default_rng(0))
    lp_after = model_logprob(tm, out, np.full(4, 2))
    # Every mutant derived from [0,0,1,1] must strictly improve logP (no [1,1,0,0] cancellation)
    assert np.all(lp_after > lp_before)


def test_requires_aux_population():
    pop, fit = _data()
    model = LearnTreeModel().learn(0, N, CARD, pop, fit)
    with pytest.raises(ValueError):
        SampleTargetedMutation(5).sample(N, model, CARD)


def test_invalid_args():
    with pytest.raises(ValueError):
        SampleTargetedMutation(5, focus="x")
    with pytest.raises(ValueError):
        SampleTargetedMutation(5, max_cliques=0)
    with pytest.raises(ValueError):
        SampleTargetedMutation(5, scope="bogus")
