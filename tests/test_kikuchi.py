"""Tests for the Kikuchi-approximation EDAs (Problem P9).

* the region-based decomposition + counting numbers reproduce the paper's example
  and satisfy the validity condition (Eq. 2);
* MN-EDA (LearnKikuchi + SampleKikuchi) learns, samples validly, and improves
  fitness on Deceptive3 / Trap5;
* the mixture of Kikuchi approximations learns m components with normalized weights
  and samples validly.
"""
import numpy as np
import pytest

from pateda import MNEDA, MixKikuchiEDA
from pateda.learning.mnkikuchi import (
    LearnKikuchi, build_region_decomposition, counting_numbers_valid,
)
from pateda.sampling.kikuchi import SampleKikuchi, kikuchi_logscore
from pateda.learning.mixture_kikuchi import LearnMixtureKikuchi
from pateda.sampling.mixture_kikuchi import SampleMixtureKikuchi


def decep3(x):
    x = np.asarray(x, int)
    t = 0.0
    for i in range(0, (len(x) // 3) * 3, 3):
        u = int(x[i:i + 3].sum())
        t += 1.0 if u == 3 else (0.9 - 0.3 * u)
    return t


def trap5(x):
    x = np.asarray(x, int)
    t = 0.0
    for i in range(0, (len(x) // 5) * 5, 5):
        u = int(x[i:i + 5].sum())
        t += 5.0 if u == 5 else (4 - u)
    return t


def _block_population(n, N, block, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    pop = np.zeros((N, n), dtype=int)
    for b in range(n // block):
        anchor = rng.integers(0, 2, size=N)
        for j in range(block):
            pop[:, block * b + j] = np.where(rng.random(N) < noise, 1 - anchor, anchor)
    return pop


# --------------------------------------------------------------------------- #
# Region-based decomposition + counting numbers (paper Alg. 1 / Example 2).
# --------------------------------------------------------------------------- #
def test_region_decomposition_matches_paper_example():
    # LastKikuchiLast.pdf Example 2: maximal cliques -> c=1, pairs -> c=-1,
    # singletons -> c=1, and the decomposition is valid (Eq. 2).
    R0 = [(1, 2, 5), (1, 3, 6), (1, 2, 3), (2, 3, 4),
          (2, 4, 5), (3, 4, 6), (4, 5, 6), (1, 5, 6)]
    regions, counts = build_region_decomposition(R0)
    c = {R: cc for R, cc in zip(regions, counts)}
    assert all(c[R] == 1 for R in regions if len(R) == 3)
    assert all(c[R] == -1 for R in regions if len(R) == 2)
    assert all(c[R] == 1 for R in regions if len(R) == 1)
    assert c[(1, 2)] == -1                       # Eq. 4 worked example
    assert counting_numbers_valid(regions, counts, 7)


def test_counting_numbers_valid_after_learning():
    n = 12
    pop = _block_population(n, 300, 3)
    model = LearnKikuchi(alpha=0.5, max_neighbors=6).learn(
        0, n, np.full(n, 2), pop, None)
    regions = model.structure
    counts = model.metadata["counting_numbers"]
    assert counting_numbers_valid(regions, counts, n)      # Eq. 2 holds


# --------------------------------------------------------------------------- #
# MN-EDA learning + sampling.
# --------------------------------------------------------------------------- #
def test_kikuchi_sampling_valid_and_captures_structure():
    n = 12
    pop = _block_population(n, 400, 3, noise=0.1)
    card = np.full(n, 2)
    model = LearnKikuchi(alpha=0.5, max_neighbors=6).learn(0, n, card, pop, None)
    out = SampleKikuchi(n_samples=600, IT=3).sample(
        n, model, card, rng=np.random.default_rng(1))
    assert out.shape == (600, n)
    assert out.min() >= 0 and out.max() <= 1                # in-domain
    # within-block dependence is captured; cross-block stays ~independent
    within = np.mean(out[:, 0] == out[:, 1])
    cross = np.mean(out[:, 0] == out[:, 3])
    assert within > 0.65
    assert 0.4 < cross < 0.6
    assert np.all(np.isfinite(kikuchi_logscore(model, out)))


def test_mnkeda_improves_on_deceptive3():
    n = 15
    alg = MNEDA(n_vars=n, cardinality=2, fitness_func=decep3, pop_size=200,
                n_gen=15, random_seed=1)
    stats, _ = alg.run(verbose=False)
    assert stats.best_individual is not None
    assert stats.best_fitness[-1] >= stats.best_fitness[0]         # improved
    assert stats.best_fitness_overall >= 0.9 * (n // 3)            # near optimum


def test_mnkeda_one_generation_trap5():
    alg = MNEDA(n_vars=10, cardinality=2, fitness_func=trap5, pop_size=150,
                n_gen=1, random_seed=2)
    stats, _ = alg.run(verbose=False)
    assert stats.best_individual is not None
    assert stats.best_individual.shape == (10,)


# --------------------------------------------------------------------------- #
# Mixture of Kikuchi approximations.
# --------------------------------------------------------------------------- #
def test_mixture_learn_and_sample():
    n = 9
    pop = _block_population(n, 200, 3)
    card = np.full(n, 2)
    model = LearnMixtureKikuchi(n_components=2, em_iters=3).learn(
        0, n, card, pop, None)
    comps = model.parameters["components"]
    weights = model.parameters["weights"]
    assert len(comps) == 2
    assert np.isclose(weights.sum(), 1.0) and np.all(weights > 0)
    out = SampleMixtureKikuchi(n_samples=200, IT=3).sample(
        n, model, card, rng=np.random.default_rng(1))
    assert out.shape == (200, n)
    assert out.min() >= 0 and out.max() <= 1


def test_mixkikuchi_eda_one_generation():
    alg = MixKikuchiEDA(n_vars=9, cardinality=2, fitness_func=decep3, pop_size=120,
                        n_gen=1, n_components=2, em_iters=2, random_seed=1)
    stats, _ = alg.run(verbose=False)
    assert stats.best_individual is not None
