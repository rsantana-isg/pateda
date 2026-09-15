"""Tests for the swappable MNFDA dependency threshold + symbolic-regression pieces
(Problem P16)."""
import os
import sys

import numpy as np
import pytest

from pateda import MNFDA
from pateda.learning.mnfda import LearnMNFDA
from pateda.learning.utils.threshold_formula import (
    ThresholdFormula, as_threshold_formula, PRESETS,
)
from pateda.learning.utils.mnfda_fast import (
    compute_mi_matrix_fast, corrected_adjacency,
)


def onemax(x):
    return float(np.sum(x))


# --------------------------------------------------------------------------- #
# ThresholdFormula.
# --------------------------------------------------------------------------- #
def test_threshold_formula_eval_and_clamp():
    f = ThresholdFormula("0.05")
    assert f(16, 200) == pytest.approx(0.05)
    g = ThresholdFormula("1.0/(n*(n-1)/2)")
    assert g(10, 200) == pytest.approx(1.0 / 45)
    # clamped into (0, 1)
    assert 0.0 < ThresholdFormula("5.0")(3, 10) < 1.0
    assert ThresholdFormula("-1.0")(3, 10) > 0.0


def test_threshold_formula_uses_n_and_N():
    f = ThresholdFormula("N/(n*1000.0)")
    assert f(10, 500) == pytest.approx(0.05)
    assert f(100, 500) == pytest.approx(0.005)


def test_bad_expression_falls_back():
    f = ThresholdFormula("this is not valid python !!")
    assert f(10, 100) == pytest.approx(0.05)     # fallback


def test_as_threshold_formula():
    assert as_threshold_formula(None) is None
    assert isinstance(as_threshold_formula("0.05"), ThresholdFormula)
    tf = ThresholdFormula("0.1")
    assert as_threshold_formula(tf) is tf
    assert callable(as_threshold_formula(lambda n, N: 0.05))
    assert "current" in PRESETS


# --------------------------------------------------------------------------- #
# corrected_adjacency alpha_fn override.
# --------------------------------------------------------------------------- #
def test_alpha_fn_overrides_and_looser_gives_more_edges():
    rng = np.random.default_rng(0)
    n, N = 12, 300
    pop = rng.integers(0, 2, size=(N, n))
    mi = compute_mi_matrix_fast(pop, np.full(n, 2), np.ones(N))
    tight = corrected_adjacency(mi, N, 0.05, "none", cardinality=np.full(n, 2),
                                alpha_fn=ThresholdFormula("0.001"), n_vars=n, pop_size=N)
    loose = corrected_adjacency(mi, N, 0.05, "none", cardinality=np.full(n, 2),
                                alpha_fn=ThresholdFormula("0.5"), n_vars=n, pop_size=N)
    assert loose.sum() >= tight.sum()
    # alpha_fn=None keeps the plain fixed-alpha behaviour
    plain = corrected_adjacency(mi, N, 0.5, "none", cardinality=np.full(n, 2))
    assert np.array_equal(plain, loose)


# --------------------------------------------------------------------------- #
# LearnMNFDA / MNFDA toggle.
# --------------------------------------------------------------------------- #
def test_learn_mnfda_default_unchanged():
    lm = LearnMNFDA()
    assert lm.threshold_formula is None          # default: fixed-threshold behaviour


def test_mnfda_runs_with_and_without_formula():
    for tf in (None, "0.05", "min(0.5, 0.05*(n/16.0)**0.5)"):
        alg = MNFDA(n_vars=15, cardinality=2, fitness_func=onemax, pop_size=60,
                    n_gen=3, random_seed=1, threshold_formula=tf)
        stats, _ = alg.run(verbose=False)
        assert stats.best_individual is not None


# --------------------------------------------------------------------------- #
# Symbolic-regression script internals.
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def symreg():
    scripts = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts")
    sys.path.insert(0, scripts)
    import mnfda_threshold_symreg as m
    return m


def test_truth_edges_block_structure(symreg):
    # Deceptive3: within-block complete, no cross-block edges.
    iu, ju, truth = symreg.truth_edges(6, 3)
    for a, b, t in zip(iu, ju, truth):
        assert t == ((a // 3) == (b // 3))
    # OneMax: no edges.
    _, _, t0 = symreg.truth_edges(6, 1)
    assert not t0.any()


def test_entry_score_perfect_and_bad(symreg):
    truth = np.array([True, True, False, False])
    assert symreg._entry_score(truth.copy(), truth, 4) == pytest.approx(1.0)   # perfect
    none = np.zeros(4, dtype=bool)
    assert symreg._entry_score(none, truth, 4) == 0.0                           # miss all
    # OneMax-like (no true edges): spurious edges relative to n are penalised
    empty = np.zeros(4, dtype=bool)
    assert symreg._entry_score(empty, empty, 4) == pytest.approx(1.0)
    fp = np.array([True, True, True, True])
    assert symreg._entry_score(fp, empty, 2) < 1.0


def test_score_formula_on_small_bank(symreg):
    bank = symreg.build_bank(0, ns=[16], Ns=[300], reps=1)
    overall, per_func, per_fn = symreg.score_formula(
        bank, ThresholdFormula("0.05"), correction="fdr_bh")
    assert 0.0 <= overall <= 1.0
    assert set(per_func) == {"OneMax", "Deceptive3", "Trap5"}
