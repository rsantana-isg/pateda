"""Unit tests for overlapping Affinity Propagation algorithms."""

import numpy as np
import pytest

from pateda.learning.overlapping_ap import (
    run_affinity_propagation,
    overlapping_ap_fuzzy_softmax,
    overlapping_ap_margin,
    overlapping_ap_exemplar_knn,
    build_candidate_graph,
)


def test_run_affinity_propagation():
    # Simple 2-block similarity matrix
    n = 10
    S = np.zeros((n, n))
    S[0:5, 0:5] = 1.0
    S[5:10, 5:10] = 1.0
    np.fill_diagonal(S, 0.0)

    ex, A, R, U = run_affinity_propagation(S, random_state=42)
    assert len(ex) >= 2
    assert A.shape == (n, n)
    assert R.shape == (n, n)
    assert U.shape == (n, len(ex))


def test_overlapping_ap_fuzzy_softmax():
    n = 10
    S = np.zeros((n, n))
    S[0:5, 0:5] = 1.0
    S[5:10, 5:10] = 1.0
    # Overlap variable at index 4 and 5
    S[4, 5] = S[5, 4] = 0.8
    np.fill_diagonal(S, 0.0)

    cands, info = overlapping_ap_fuzzy_softmax(S, k_max=4, random_state=42)
    assert len(cands) == n
    for i, deps in cands.items():
        assert len(deps) <= 4
        assert i not in deps

    adj_and = build_candidate_graph(cands, n=n, rule="and")
    assert adj_and.shape == (n, n)
    assert np.all(adj_and == adj_and.T)
    assert np.all(np.diag(adj_and) == 0)


def test_overlapping_ap_margin():
    n = 10
    S = np.zeros((n, n))
    S[0:5, 0:5] = 1.0
    S[5:10, 5:10] = 1.0
    S[4, 5] = S[5, 4] = 0.8
    np.fill_diagonal(S, 0.0)

    cands, info = overlapping_ap_margin(S, k_max=4, delta_ratio=0.75, random_state=42)
    assert len(cands) == n
    for i, deps in cands.items():
        assert len(deps) <= 4
        assert i not in deps

    adj_or = build_candidate_graph(cands, n=n, rule="or")
    assert adj_or.shape == (n, n)
    assert np.all(adj_or == adj_or.T)


def test_overlapping_ap_exemplar_knn():
    n = 10
    S = np.zeros((n, n))
    S[0:5, 0:5] = 1.0
    S[5:10, 5:10] = 1.0
    S[4, 5] = S[5, 4] = 0.8
    np.fill_diagonal(S, 0.0)

    cands, info = overlapping_ap_exemplar_knn(S, k_max=4, alpha=0.2, random_state=42)
    assert len(cands) == n
    for i, deps in cands.items():
        assert len(deps) <= 4
        assert i not in deps

    adj_and = build_candidate_graph(cands, n=n, rule="and")
    assert adj_and.shape == (n, n)
    assert np.all(adj_and == adj_and.T)
