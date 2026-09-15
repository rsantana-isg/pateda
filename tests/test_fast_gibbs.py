"""Correctness tests for the accelerated (vectorized) Gibbs sampler (Problem P8).

The vectorized fast path must sample from the *same* distribution as the default
per-sample path: we check it against known exact marginals/conditionals and against
the standard sampler.
"""
import numpy as np
import pytest

from pateda.core.models import MarkovNetworkModel
from pateda.sampling.gibbs import SampleGibbs
from pateda.learning.moa import LearnMOA


def _independent_model(probs):
    """MOA-layout model of independent variables: table[v] = marginal P(v)."""
    n = len(probs)
    cliques = np.array([[v] for v in range(n)], dtype=object)
    tables = [np.array([1 - p, p]) for p in probs]
    return MarkovNetworkModel(structure=cliques, parameters=tables,
                              metadata={"model_type": "MOA",
                                        "neighbors": [[] for _ in range(n)]})


def test_vectorized_recovers_exact_marginals():
    probs = [0.2, 0.8, 0.5, 0.9, 0.35, 0.6]
    model = _independent_model(probs)
    n = len(probs)
    out = SampleGibbs(n_samples=20000, IT=3, vectorized=True).sample(
        n, model, np.full(n, 2), rng=np.random.default_rng(7))
    assert out.shape == (20000, n)
    emp = out.mean(axis=0)
    assert np.max(np.abs(emp - np.array(probs))) < 0.02      # exact up to MC noise


def test_vectorized_recovers_exact_conditional():
    # 2-variable chain: x0 ~ Bernoulli(0.5); x1 | x0 with a known conditional table.
    cliques = np.array([[0], [1, 0]], dtype=object)
    p_x0 = np.array([0.5, 0.5])
    p_x1_given_x0 = np.array([[0.9, 0.1],     # x0=0 -> P(x1=1)=0.1
                              [0.2, 0.8]])    # x0=1 -> P(x1=1)=0.8
    model = MarkovNetworkModel(structure=cliques, parameters=[p_x0, p_x1_given_x0],
                               metadata={"model_type": "MOA"})
    out = SampleGibbs(n_samples=30000, IT=5, vectorized=True).sample(
        2, model, np.full(2, 2), rng=np.random.default_rng(3))
    x0, x1 = out[:, 0], out[:, 1]
    assert abs(x1[x0 == 0].mean() - 0.1) < 0.03
    assert abs(x1[x0 == 1].mean() - 0.8) < 0.03


def test_vectorized_matches_standard_on_learned_moa():
    rng = np.random.default_rng(0)
    n, N = 6, 300
    base = rng.integers(0, 2, size=(N, 1))
    pop = np.concatenate([(base + (rng.random((N, 1)) < 0.15)) % 2
                          for _ in range(n)], axis=1).astype(int)
    card = np.full(n, 2)
    model = LearnMOA().learn(0, n, card, pop, None)
    std = SampleGibbs(n_samples=1500, IT=3).sample(
        n, model, card, rng=np.random.default_rng(1))
    vec = SampleGibbs(n_samples=1500, IT=3, vectorized=True).sample(
        n, model, card, rng=np.random.default_rng(1))
    # marginals agree within Monte-Carlo noise of ~1500 samples
    assert np.max(np.abs(std.mean(axis=0) - vec.mean(axis=0))) < 0.06


# --------------------------------------------------------------------------- #
# Chromatic (blocked) Gibbs -- second fast path.
# --------------------------------------------------------------------------- #
def test_chromatic_recovers_exact_marginals():
    probs = [0.2, 0.8, 0.5, 0.9, 0.35, 0.6]
    model = _independent_model(probs)      # no edges -> a single colour class
    n = len(probs)
    out = SampleGibbs(n_samples=20000, IT=3, chromatic=True).sample(
        n, model, np.full(n, 2), rng=np.random.default_rng(7))
    assert np.max(np.abs(out.mean(axis=0) - np.array(probs))) < 0.02


def test_chromatic_recovers_exact_conditional():
    cliques = np.array([[0], [1, 0]], dtype=object)
    p_x0 = np.array([0.5, 0.5])
    p_x1_given_x0 = np.array([[0.9, 0.1], [0.2, 0.8]])
    model = MarkovNetworkModel(structure=cliques, parameters=[p_x0, p_x1_given_x0],
                               metadata={"model_type": "MOA"})
    out = SampleGibbs(n_samples=30000, IT=5, chromatic=True).sample(
        2, model, np.full(2, 2), rng=np.random.default_rng(3))
    x0, x1 = out[:, 0], out[:, 1]
    assert abs(x1[x0 == 0].mean() - 0.1) < 0.03
    assert abs(x1[x0 == 1].mean() - 0.8) < 0.03


def test_chromatic_matches_standard_on_learned_moa():
    rng = np.random.default_rng(0)
    n, N = 6, 300
    base = rng.integers(0, 2, size=(N, 1))
    pop = np.concatenate([(base + (rng.random((N, 1)) < 0.15)) % 2
                          for _ in range(n)], axis=1).astype(int)
    card = np.full(n, 2)
    model = LearnMOA().learn(0, n, card, pop, None)
    std = SampleGibbs(n_samples=1500, IT=3).sample(
        n, model, card, rng=np.random.default_rng(1))
    chrom = SampleGibbs(n_samples=1500, IT=3, chromatic=True).sample(
        n, model, card, rng=np.random.default_rng(1))
    assert np.max(np.abs(std.mean(axis=0) - chrom.mean(axis=0))) < 0.06


def test_greedy_coloring_is_proper():
    # neighbours describe a path 0-1-2-3; a proper colouring must give adjacent
    # variables different colours.
    neigh = [np.array([1]), np.array([0, 2]), np.array([1, 3]), np.array([2])]
    colours = SampleGibbs._greedy_coloring(neigh, 4)
    colour_of = {}
    for c, members in enumerate(colours):
        for v in members:
            colour_of[int(v)] = c
    for v in range(4):
        for u in neigh[v]:
            assert colour_of[v] != colour_of[int(u)]      # no adjacent same colour


def test_default_path_unchanged_and_flag():
    assert SampleGibbs(n_samples=10).vectorized is False        # default off
    assert SampleGibbs(n_samples=10).chromatic is False         # default off
    model = _independent_model([0.5, 0.5, 0.5])
    out = SampleGibbs(n_samples=50, IT=2).sample(
        3, model, np.full(3, 2), rng=np.random.default_rng(0))
    assert out.shape == (50, 3)


def test_non_moa_model_falls_back(monkeypatch):
    # A non-MOA model with vectorized=True must fall back to the general path,
    # not crash. Use a single-clique joint (general Markov) layout.
    cliques = np.array([[0, 1]], dtype=object)
    joint = np.array([0.4, 0.1, 0.1, 0.4])         # P(x0,x1) over 4 configs
    model = MarkovNetworkModel(structure=cliques, parameters=[joint],
                               metadata={"model_type": "MarkovNet"})
    out = SampleGibbs(n_samples=100, IT=2, vectorized=True).sample(
        2, model, np.full(2, 2), rng=np.random.default_rng(0))
    assert out.shape == (100, 2)
