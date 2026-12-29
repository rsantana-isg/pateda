"""Vectorized SampleTemplateKMAP (roadmap 2.3)."""
import itertools
import time

import numpy as np
import pytest

from pateda.inference.kmpc import compute_kmpc
from pateda.inference.model_logprob import build_factor_graph, model_logprob
from pateda.learning.fda import LearnFDA
from pateda.learning.tree import LearnTreeModel
from pateda.sampling.kmap_sampling import (
    SampleTemplateKMAP, _conditional_from_prepared, _conditional_log_marginals,
    _prepare_conditionals, _sample_variable_from_model)


def _tree(n=8, seed=0):
    rng = np.random.default_rng(seed)
    pop = rng.integers(0, 2, (400, n))
    for i in range(1, n):
        pop[:, i] = np.where(rng.random(400) < 0.8, pop[:, i - 1], pop[:, i])
    return LearnTreeModel().learn(0, n, np.full(n, 2), pop, pop.sum(1)), np.full(n, 2)


def test_conditionals_match_bruteforce_for_order3_factors():
    # 3-variable cliques: the scalar reference mis-indexes these; the factor-graph route is exact
    n = 6
    rng = np.random.default_rng(1)
    pop = rng.integers(0, 2, (300, n))
    pop[:, 1] = pop[:, 0] ^ (rng.random(300) < 0.1)
    cl = np.array([[0, 1, 0], [1, 1, 0, 1], [2, 1, 0, 1, 2][:2] + [2],
                   [0, 3, 3, 4, 5]], dtype=object)
    structure = np.array([[0, 1, 0, -1, -1], [1, 1, 0, 1, -1], [2, 1, 0, 1, 2], [0, 3, 3, 4, 5]])
    model = LearnFDA(cliques=structure).learn(0, n, np.full(n, 2), pop, pop.sum(1))
    card = np.full(n, 2)
    g = build_factor_graph(model, card)
    X = rng.integers(0, 2, (20, n))
    for v in range(n):
        lm = _conditional_log_marginals(g, X, v, 2)
        for r in range(len(X)):
            vals = []
            for a in (0, 1):
                y = X[r].copy(); y[v] = a
                vals.append(model_logprob(model, y, card, graph=g))
            np.testing.assert_allclose(lm[r, 1] - lm[r, 0], vals[1] - vals[0], atol=1e-10)
        prep = _prepare_conditionals(g, v, 2)
        np.testing.assert_allclose(_conditional_from_prepared(prep, g, X, v, 2), lm, atol=1e-12)


def test_distribution_matches_reference_loop():
    model, card = _tree(8)
    n = 8
    a = SampleTemplateKMAP(3000, k=4, vectorized=True).sample(n, model, card, rng=np.random.default_rng(0))
    b = SampleTemplateKMAP(3000, k=4, vectorized=False).sample(n, model, card, rng=np.random.default_rng(1))
    np.testing.assert_allclose(a.mean(axis=0), b.mean(axis=0), atol=0.05)
    # pairwise agreement of neighbours (the model's dependency) is also preserved
    np.testing.assert_allclose((a[:, 1:] == a[:, :-1]).mean(axis=0),
                               (b[:, 1:] == b[:, :-1]).mean(axis=0), atol=0.05)


def test_first_of_each_group_is_pure_template_and_shape():
    model, card = _tree(8)
    k = 4
    templates = compute_kmpc(model, card, k).configurations[:k]
    out = SampleTemplateKMAP(41, k=k).sample(8, model, card, rng=np.random.default_rng(3))
    assert out.shape == (41, 8) and set(np.unique(out)) <= {0, 1}
    sizes = SampleTemplateKMAP._compute_group_sizes(41, k)
    starts = np.cumsum([0] + sizes[:-1])
    for st, t in zip(starts, templates):
        np.testing.assert_array_equal(out[st], t)


def test_reproducible_and_min_template_vars():
    model, card = _tree(8)
    s = SampleTemplateKMAP(60, k=3, template_prob=0.0, min_template_vars=3)
    a = s.sample(8, model, card, rng=np.random.default_rng(5))
    b = s.sample(8, model, card, rng=np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)
    templates = compute_kmpc(model, card, 3).configurations[:3]
    sizes = SampleTemplateKMAP._compute_group_sizes(60, 3)
    rows_t = np.concatenate([np.full(sz, g) for g, sz in enumerate(sizes)])
    same = (a == templates[rows_t]).sum(axis=1)
    assert same.min() >= 3                            # >= 3 inherited from template


@pytest.mark.slow
def test_speed_gate_n64_N500():
    n = 64
    model, card = _tree(n, 2)
    s = SampleTemplateKMAP(500, k=5)
    T = compute_kmpc(model, card, 5).configurations[:5]
    gs = s._compute_group_sizes(500, 5)
    ts = []
    for _ in range(10):
        t = time.perf_counter()
        s._sample_vectorized(n, model, card, T, gs, 500, 0.5, np.random.default_rng(1))
        ts.append(time.perf_counter() - t)
    assert min(ts) < 0.005, f"template step {min(ts) * 1e3:.1f} ms"
    # Whole call including compute_kmpc must meet the roadmap < 0.3 s target.
    totals = []
    for _ in range(3):
        t = time.perf_counter()
        s.sample(n, model, card, rng=np.random.default_rng(1))
        totals.append(time.perf_counter() - t)
    assert min(totals) < 0.3, f"{min(totals):.3f}s"
