"""Tests for the ESS-preserving selection-weighting schemes (signal-boost work).

ranking / log / boltzmann_ess give ESS-controlled concentration on the fittest
individuals, which (per scripts/mnfda_signal_boost.py) raises the MN-FDA detection
noncentrality without collapsing the effective sample size.
"""
import numpy as np
import pytest

from pateda.selection.weighting import (
    compute_selection_probabilities, effective_sample_size_from_p,
    ess_targeted_boltzmann,
)


def _ess(p, n):
    return n if p is None else effective_sample_size_from_p(p)


@pytest.fixture
def fitness():
    # a spread, heavy-tailed selected-set fitness (a few near-optimal outliers)
    rng = np.random.default_rng(0)
    return np.sort(rng.gamma(2.0, 5.0, 40))[::-1]


# --------------------------------------------------------------------------- #
# Ranking (bounded weight ratio -> ESS-preserving).
# --------------------------------------------------------------------------- #
def test_ranking_preserves_ess_and_is_monotone(fitness):
    p = compute_selection_probabilities(fitness, mode="ranking", beta=1.8)
    assert p is not None and np.isclose(p.sum(), 1.0)
    # bounded weight ratio -> ESS stays a large fraction of N even on heavy tails
    assert _ess(p, len(fitness)) > 0.7 * len(fitness)
    # fittest individual gets the largest weight
    assert np.argmax(p) == np.argmax(fitness)


def test_ranking_pressure_one_is_uniform(fitness):
    assert compute_selection_probabilities(fitness, mode="ranking", beta=1.0) is None


# --------------------------------------------------------------------------- #
# Log-fitness (compresses range -> very gentle).
# --------------------------------------------------------------------------- #
def test_log_weighting_gentle(fitness):
    p = compute_selection_probabilities(fitness, mode="log")
    assert p is not None and np.isclose(p.sum(), 1.0)
    assert _ess(p, len(fitness)) > 0.8 * len(fitness)      # gentler than proportional
    assert np.argmax(p) == np.argmax(fitness)


# --------------------------------------------------------------------------- #
# ESS-targeted Boltzmann (hits the requested ESS fraction).
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("target", [0.5, 0.7, 0.9])
def test_boltzmann_ess_hits_target(fitness, target):
    p = ess_targeted_boltzmann(fitness, target_ess_fraction=target)
    assert p is not None
    ess = effective_sample_size_from_p(p)
    assert abs(ess / len(fitness) - target) < 0.05          # bisection accuracy
    # and it concentrates toward the fittest
    assert np.argmax(p) == np.argmax(fitness)


def test_boltzmann_ess_degenerate_returns_none():
    assert ess_targeted_boltzmann(np.ones(20), 0.7) is None      # all equal
    assert ess_targeted_boltzmann(np.arange(20.0), 1.0) is None   # target >= 1


def test_boltzmann_ess_via_dispatch(fitness):
    p = compute_selection_probabilities(fitness, mode="boltzmann_ess", beta=0.6)
    assert abs(effective_sample_size_from_p(p) / len(fitness) - 0.6) < 0.05


# --------------------------------------------------------------------------- #
# ESS ordering: ESS-preserving schemes keep more effective samples than fixed
# aggressive Boltzmann on a heavy-tailed fitness.
# --------------------------------------------------------------------------- #
def test_ess_ordering(fitness):
    n = len(fitness)
    ess = {m: _ess(compute_selection_probabilities(fitness, mode=m, beta=b), n)
           for m, b in [("uniform", 1.0), ("ranking", 1.8), ("log", 1.0),
                        ("boltzmann", 2.0)]}
    # ranking and log keep more effective samples than aggressive fixed Boltzmann
    assert ess["ranking"] > ess["boltzmann"]
    assert ess["log"] > ess["boltzmann"]


def test_effective_sample_size_helper():
    assert effective_sample_size_from_p(None) == float("inf")
    p = np.array([0.25, 0.25, 0.25, 0.25])
    assert np.isclose(effective_sample_size_from_p(p), 4.0)
    concentrated = np.array([0.97, 0.01, 0.01, 0.01])
    assert effective_sample_size_from_p(concentrated) < 1.3
