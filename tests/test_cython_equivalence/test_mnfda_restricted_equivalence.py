"""
Equivalence + speed gate for the masked-MI path of LearnMNFDAR / LearnMNFDAGR
(roadmap 2.2, covid_vaccine C8).

The adjacency matrix built from ``pair_mask`` + vectorized chi-square must be
identical to the reference per-pair Python loops, on binary and multi-valued
data.
"""
import time

import numpy as np
import pytest
from scipy import stats

from pateda.learning.mnfda_r import LearnMNFDAR
from pateda.learning.mnfdag_r import LearnMNFDAGR
from pateda.learning.utils.mutual_information import (
    compute_pairwise_mi, chi_square_test, g_test_statistic,
)


def _random_mask(n, density, rng):
    m = np.triu(rng.random((n, n)) < density, 1)
    return (m | m.T).astype(int)


def _data(n_samples, card, rng):
    n = len(card)
    pop = np.column_stack([rng.integers(0, c, n_samples) for c in card])
    # plant a few real dependencies so the test has both outcomes
    for i in range(0, n - 1, 3):
        flip = rng.random(n_samples) < 0.1
        pop[:, i + 1] = np.where(flip, pop[:, i + 1], pop[:, i] % card[i + 1])
    return pop.astype(np.int64)


def _ref_mnfdar(pop, card, mask, thr):
    n = pop.shape[1]
    adj = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            if mask[i, j] == 0:
                continue
            mi = compute_pairwise_mi(pop, i, j, int(card[i]), int(card[j]))
            _, dep = chi_square_test(mi, pop.shape[0], thr)
            if dep:
                adj[i, j] = adj[j, i] = 1
    np.fill_diagonal(adj, 1)
    return adj


def _ref_mnfdagr(pop, card, mask, alpha):
    n = pop.shape[1]
    adj = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            if mask[i, j] == 0:
                continue
            mi = compute_pairwise_mi(pop, i, j, int(card[i]), int(card[j]))
            _, p = g_test_statistic(mi, pop.shape[0], int(card[i]), int(card[j]))
            if p < alpha:
                adj[i, j] = adj[j, i] = 1
    np.fill_diagonal(adj, 1)
    return adj


@pytest.mark.parametrize("card_kind", ["binary", "multivalued"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_adjacency_matches_reference(card_kind, seed):
    rng = np.random.default_rng(seed)
    n = 60
    card = (np.full(n, 2) if card_kind == "binary"
            else rng.integers(2, 5, n)).astype(np.int64)
    pop = _data(300, card, rng)
    mask = _random_mask(n, 0.15, rng)

    r = LearnMNFDAR(interaction_matrix=mask, threshold=0.05)
    got_r = r._build_restricted_dependency_graph(pop, pop.shape[0], card)
    np.testing.assert_array_equal(got_r, _ref_mnfdar(pop, card, mask, 0.05))

    g = LearnMNFDAGR(interaction_matrix=mask, alpha=0.05)
    got_g = g._build_restricted_dependency_graph_gtest(pop, pop.shape[0], card)
    np.testing.assert_array_equal(got_g, _ref_mnfdagr(pop, card, mask, 0.05))
    assert got_r.sum() > n and got_g.sum() > n  # some edges detected


def test_mask_outside_never_creates_edges():
    rng = np.random.default_rng(5)
    n = 30
    card = np.full(n, 2, dtype=np.int64)
    pop = _data(200, card, rng)
    mask = np.zeros((n, n), dtype=int)
    g = LearnMNFDAGR(interaction_matrix=mask, alpha=0.05)
    adj = g._build_restricted_dependency_graph_gtest(pop, 200, card)
    np.testing.assert_array_equal(adj, np.eye(n, dtype=int))


def test_mnfdagr_default_alpha_and_mi_ranking_and_1d_structure():
    rng = np.random.default_rng(7)
    n = 6
    card = np.full(n, 2, dtype=np.int64)
    pop = rng.integers(0, 2, (400, n))
    pop[:, 5] = pop[:, 0]  # strong dependence (MI ~ 1 bit)
    flip = rng.random(400) < 0.30
    pop[:, 1] = np.where(flip, 1 - pop[:, 0], pop[:, 0])  # weaker dependence
    R = np.ones((n, n), dtype=int) - np.eye(n, dtype=int)

    # Default alpha must be 0.05 (not 1.05, which yielded NaN and zero edges)
    g_def = LearnMNFDAGR(interaction_matrix=R)
    assert g_def.alpha == pytest.approx(0.05)
    adj = g_def._build_restricted_dependency_graph_gtest(pop, len(pop), card)
    assert adj[0, 5] == 1 and adj[0, 1] == 1

    # max_neighborhood=1 must keep the highest-MI neighbor (5, not 1) and
    # return a 1-D object array of cliques even when all sizes are equal.
    m = LearnMNFDAGR(interaction_matrix=R, max_neighborhood=1, return_factorized=False).learn(
        0, n, card, pop, None
    )
    assert m.structure.ndim == 1
    assert 5 in list(m.structure[0]) and 1 not in list(m.structure[0])


def test_restricted_learners_respect_weights_and_asymmetric_mask():
    from pateda.learning.utils.mnfda_fast import compute_mi_matrix_fast, chi2_adjacency_masked

    rng = np.random.default_rng(11)
    n = 6
    card = np.full(n, 2, dtype=np.int64)
    pop = rng.integers(0, 2, (400, n))
    pop[:200, 1] = pop[:200, 0]
    pop[200:, 3] = pop[200:, 2]
    R = np.ones((n, n), dtype=int) - np.eye(n, dtype=int)
    p = np.array([1.0 / 200] * 200 + [0.0] * 200)

    adj_r = LearnMNFDAR(interaction_matrix=R, threshold=0.05)._build_restricted_dependency_graph(
        pop, len(pop), card, weights=p * len(pop)
    )
    adj_g = LearnMNFDAGR(interaction_matrix=R, alpha=0.05)._build_restricted_dependency_graph_gtest(
        pop, len(pop), card, weights=p * len(pop)
    )
    assert adj_r[0, 1] == 1 and adj_r[2, 3] == 0
    assert adj_g[0, 1] == 1 and adj_g[2, 3] == 0

    # Lower-triangular pair_mask must yield the same MI and adjacency as symmetric
    lower = np.tril(R, -1)
    mi_sym = compute_mi_matrix_fast(pop, card, pair_mask=R)
    mi_low = compute_mi_matrix_fast(pop, card, pair_mask=lower)
    np.testing.assert_allclose(mi_low, mi_sym)
    np.testing.assert_array_equal(
        chi2_adjacency_masked(mi_low, len(pop), card, 0.05, lower),
        chi2_adjacency_masked(mi_sym, len(pop), card, 0.05, R),
    )


@pytest.mark.slow
def test_speed_gate_n1802_sparse_mask():
    """n=1802, 5% mask, one generation of structure learning < 0.5 s."""
    from pateda._accelerated import has_c_mutual_info
    if not has_c_mutual_info():
        pytest.skip("compiled c_mutual_info unavailable")
    rng = np.random.default_rng(0)
    n, N = 1802, 500
    card = np.full(n, 2, dtype=np.int64)
    pop = rng.integers(0, 2, (N, n)).astype(np.int64)
    mask = _random_mask(n, 0.05, rng)
    g = LearnMNFDAGR(interaction_matrix=mask, alpha=0.05)
    g._build_restricted_dependency_graph_gtest(pop, N, card)  # warm-up
    t = time.perf_counter()
    g._build_restricted_dependency_graph_gtest(pop, N, card)
    dt = time.perf_counter() - t
    assert dt < 0.5, f"masked G-test graph took {dt:.2f}s"
