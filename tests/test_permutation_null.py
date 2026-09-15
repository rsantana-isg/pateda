"""Tests for the empirical permutation null for MN-FDA edge detection.

The permutation null (shuffle each column -> marginal-matched null MI) provides a
better-calibrated dependency test than the asymptotic chi-square when marginals are
skewed. These tests check the null construction, the empirical p-values, calibration
on pure-null data, power on a clear dependency, and the LearnMNFDA/MNFDA toggle.
"""
import numpy as np
import pytest

from pateda.learning.utils.mnfda_fast import (
    compute_mi_matrix_fast, permutation_null_mi, permutation_pvalues,
    corrected_adjacency,
)
from pateda.learning.mnfda import LearnMNFDA
from pateda import MNFDA


def test_permutation_null_is_small_for_independent_data():
    rng = np.random.default_rng(0)
    n, N = 20, 500
    pop = rng.integers(0, 2, size=(N, n))
    card = np.full(n, 2)
    null = permutation_null_mi(pop, card, rng=rng)
    assert null.shape == (n, n)
    # off-diagonal null MI is at the finite-sample floor (~1/N bits), small
    off = null[np.triu_indices(n, 1)]
    assert off.mean() < 0.02


def test_permutation_pvalues_detect_dependency():
    rng = np.random.default_rng(1)
    n, N = 12, 500
    pop = rng.integers(0, 2, size=(N, n))
    # make (0,1) strongly dependent
    pop[:, 1] = np.where(rng.random(N) < 0.05, 1 - pop[:, 0], pop[:, 0])
    card = np.full(n, 2)
    mi = compute_mi_matrix_fast(pop, card)
    null = permutation_null_mi(pop, card, rng=rng)
    P = permutation_pvalues(mi, null, pop.mean(axis=0))
    assert P[0, 1] < 0.01                                   # true edge: significant
    # a random independent pair is not significant at 1%
    assert P[5, 9] > 0.01


def test_permutation_pvalues_calibrated_on_pure_null():
    # On independent data the empirical p-values are ~uniform -> false-positive
    # rate at alpha is close to alpha (no systematic mis-calibration).
    rng = np.random.default_rng(2)
    n, N = 40, 500
    fprs = []
    for _ in range(6):
        pop = rng.integers(0, 2, size=(N, n))
        card = np.full(n, 2)
        mi = compute_mi_matrix_fast(pop, card)
        null = permutation_null_mi(pop, card, rng=rng)
        P = permutation_pvalues(mi, null, pop.mean(axis=0))
        pv = P[np.triu_indices(n, 1)]
        fprs.append(np.mean(pv < 0.05))
    assert abs(np.mean(fprs) - 0.05) < 0.03


def test_corrected_adjacency_pvals_override():
    rng = np.random.default_rng(3)
    n, N = 15, 400
    pop = rng.integers(0, 2, size=(N, n))
    pop[:, 1] = pop[:, 0]                                   # perfect dependency
    card = np.full(n, 2)
    mi = compute_mi_matrix_fast(pop, card)
    null = permutation_null_mi(pop, card, rng=rng)
    P = permutation_pvalues(mi, null, pop.mean(axis=0))
    adj = corrected_adjacency(mi, N, 0.05, "none", cardinality=card,
                              pvals_override=P)
    assert adj[0, 1] == 1 and adj[1, 0] == 1               # detected


def test_learn_mnfda_permutation_toggle():
    rng = np.random.default_rng(4)
    n, N = 24, 300
    pop = np.zeros((N, n), int)
    for b in range(n // 3):                                 # dependent blocks
        a = rng.integers(0, 2, N)
        for j in range(3):
            pop[:, 3 * b + j] = np.where(rng.random(N) < 0.1, 1 - a, a)
    card = np.full(n, 2)
    for flag in (False, True):
        m = LearnMNFDA(use_permutation_null=flag, random_state=1).learn(
            0, n, card, pop, None)
        assert m.structure.shape[0] > 0                    # a valid factorization


def test_mnfda_wrapper_accepts_flag():
    def onemax(x):
        return float(np.sum(x))
    alg = MNFDA(n_vars=12, cardinality=2, fitness_func=onemax, pop_size=60,
                n_gen=3, random_seed=1, use_permutation_null=True)
    stats, _ = alg.run(verbose=False)
    assert stats.best_individual is not None
