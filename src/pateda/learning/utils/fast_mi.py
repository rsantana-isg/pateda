"""
Fast (vectorised, memory-light) mutual-information and maximum-spanning-tree
utilities for tree-structured learners (Tree-EDA, Tree-EDA_r, Int-FDA, ...).

Motivation
----------
The reference implementation of ``LearnTreeModel`` / ``LearnTreeModelR``

  1. builds *all* n(n-1)/2 dense bivariate tables (``find_marginal_prob``),
     whose memory is ``sum_{i<j} card_i * card_j`` floats (tens of GB for
     high-cardinality variables),
  2. evaluates the mutual information with a pure-Python double loop over the
     cells of every table (``card_i * card_j`` iterations per pair), and
  3. (when the compiled ``c_ktree`` extension is not available, e.g. in the
     pure-Python PyPI wheel) selects the maximum spanning tree with a
     Python Prim loop that is O(n^3).

The functions below compute exactly the same quantities (same smoothing
convention as :func:`pateda.learning.utils.marginal_prob.find_marginal_prob`)
without materialising the bivariate tables:

* binary variables: dense BLAS co-occurrence counts, O(m n^2) time, O(n^2)
  memory;
* general cardinalities: per-pair *sparse* counting over the m selected
  samples (O(m log m) per pair) plus a closed form for the cells that were not
  observed (they only carry the smoothing mass), O(1) extra memory per pair.

The Prim routine is O(n^2) and vectorised with numpy.
"""

from typing import Optional

import numpy as np
from scipy.special import xlogy


def _univariate_probs(population, cardinality, alpha, w):
    """Smoothed univariate marginals, identical to ``find_marginal_prob``."""
    n_vars = population.shape[1]
    probs = []
    for i in range(n_vars):
        c = np.bincount(population[:, i].astype(np.int64), weights=w,
                        minlength=int(cardinality[i])).astype(float)
        c += alpha
        t = c.sum()
        probs.append(c / t if t > 0 else np.ones(int(cardinality[i])) / int(cardinality[i]))
    return probs


def _entropies(univ):
    return np.array([-np.sum(xlogy(p, p)) for p in univ])


def _mi_binary_dense(population, alpha, w, univ):
    """Pairwise MI for all-binary variables with BLAS co-occurrence counts."""
    X = population.astype(np.float64)
    m, n = X.shape
    Xw = X if w is None else X * w[:, None]
    W = float(m) if w is None else float(w.sum())
    s = Xw.sum(axis=0)                       # weighted number of ones
    n11 = Xw.T @ X
    Z = W + 4.0 * alpha
    p1 = np.array([u[1] for u in univ])      # smoothed P(x_i = 1)
    p0 = np.array([u[0] for u in univ])
    mi = np.zeros((n, n))
    cells = (
        (n11, p1[:, None] * p1[None, :]),
        (s[:, None] - n11, p1[:, None] * p0[None, :]),
        (s[None, :] - n11, p0[:, None] * p1[None, :]),
        (W - s[:, None] - s[None, :] + n11, p0[:, None] * p0[None, :]),
    )
    for counts, prod in cells:
        p = (np.maximum(counts, 0.0) + alpha) / Z
        ok = prod > 0
        ratio = np.divide(p, prod, out=np.ones_like(p), where=ok)
        mi += np.where(ok, xlogy(p, ratio), 0.0)
    np.fill_diagonal(mi, 0.0)
    return mi


def _mi_pair_sparse(xi, xj, ci, cj, alpha, w, W, pi, pj, Li, Lj, positive=False):
    """MI of one pair from sparse counts; unobserved cells in closed form."""
    code = xi.astype(np.int64) * cj + xj.astype(np.int64)
    uniq, inv = np.unique(code, return_inverse=True)
    cnt = np.bincount(inv, weights=w, minlength=len(uniq)).astype(float)
    a = uniq // cj
    b = uniq % cj
    Z = W + alpha * ci * cj
    if alpha == 0.0 and positive:
        # lean path (all observed cells have positive mass): no masks needed
        p_obs = cnt / Z
        return float(np.sum(p_obs * np.log(p_obs / (pi[a] * pj[b]))))
    p_obs = (cnt + alpha) / Z
    prod = pi[a] * pj[b]
    ok = prod > 0
    ratio = np.divide(p_obs, prod, out=np.ones_like(p_obs), where=ok)
    obs_term = np.where(ok, xlogy(p_obs, ratio), 0.0)
    if alpha > 0:
        pa = alpha / Z
        base = pa * (ci * cj * np.log(pa) - cj * Li - ci * Lj)
        alpha_term = pa * (np.log(pa) - np.log(prod))
        return base + float(np.sum(obs_term - alpha_term))
    return float(np.sum(obs_term))


def normalized_mi_matrix(
    population: np.ndarray,
    cardinality: np.ndarray,
    alpha: float = 0.0,
    weights: Optional[np.ndarray] = None,
    pair_mask: Optional[np.ndarray] = None,
    normalize: bool = True,
) -> np.ndarray:
    """
    Symmetric-uncertainty matrix ``2 I(X_i;X_j) / (H_i + H_j)`` in [0, 1].

    Numerically equivalent to ``LearnTreeModel._compute_mutual_information_matrix``
    applied to ``find_marginal_prob(population, ..., alpha, weights)``.

    Args:
        population: (m, n) integer matrix of selected individuals.
        cardinality: (n,) variable cardinalities.
        alpha: smoothing pseudo-count per cell (as in ``find_marginal_prob``).
        weights: optional count-scale per-sample weights.
        pair_mask: optional (n, n) boolean/int matrix; only pairs with a
            non-zero entry are evaluated (others are returned as 0). Used by
            Tree-EDA_r to skip non-interacting pairs.
    """
    population = np.asarray(population)
    cardinality = np.asarray(cardinality).astype(np.int64)
    m, n = population.shape
    w = None if weights is None else np.asarray(weights, dtype=float)
    W = float(m) if w is None else float(w.sum())

    univ = _univariate_probs(population, cardinality, alpha, w)
    H = _entropies(univ)
    positive = w is None or bool(np.all(w > 0))

    if np.all(cardinality == 2):
        mi = _mi_binary_dense(population, alpha, w, univ)
        if pair_mask is not None:
            mi = np.where(np.asarray(pair_mask) != 0, mi, 0.0)
    else:
        mi = np.zeros((n, n))
        L = [float(np.sum(np.log(u))) if alpha > 0 else 0.0 for u in univ]
        if pair_mask is None:
            pairs = zip(*np.triu_indices(n, k=1))
        else:
            pm = np.triu(np.asarray(pair_mask) != 0, k=1)
            pairs = zip(*np.nonzero(pm))
        for i, j in pairs:
            v = _mi_pair_sparse(
                population[:, i], population[:, j], int(cardinality[i]), int(cardinality[j]),
                alpha, w, W, univ[i], univ[j], L[i], L[j], positive,
            )
            mi[i, j] = mi[j, i] = v

    if not normalize:
        out = mi / np.log(2.0)          # bits, like the compiled routine
        np.fill_diagonal(out, 0.0)
        return out

    denom = H[:, None] + H[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        nmi = np.where(denom > 0, 2.0 * mi / denom, 0.0)
    nmi = np.clip(nmi, 0.0, 1.0)
    np.fill_diagonal(nmi, 0.0)
    return nmi


def max_spanning_tree_cliques(
    mi_matrix: np.ndarray,
    mi_threshold: float,
    shuffle: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Maximum-weight spanning tree (Prim, O(n^2) vectorised) returned in the
    MATEDA clique format used by :class:`LearnTreeModel`:
    rows ``[n_parents, 1, parent, child]`` (or ``[0, 1, root, 0]`` for roots),
    ordered by insertion so that parents precede children.

    Semantics follow the reference loop: the root is the first variable of the
    largest MI entry; the next variable is the non-tree variable with the
    strongest connection to the tree (ties broken by the random ``shuffle``);
    if that connection does not exceed ``mi_threshold`` the variable becomes an
    isolated root (it still joins the tree and may later act as a parent).
    """
    n = mi_matrix.shape[0]
    if shuffle is None:
        shuffle = np.random.permutation(n)
    cliques = np.zeros((n, 4), dtype=int)
    cliques[:, 1] = 1

    root = int(np.unravel_index(np.argmax(mi_matrix), mi_matrix.shape)[0])
    cliques[root, :] = [0, 1, root, 0]
    in_tree = np.zeros(n, dtype=bool)
    in_tree[root] = True
    rank = np.empty(n, dtype=np.int64)
    rank[shuffle] = np.arange(n)
    best_val = mi_matrix[:, root].astype(float).copy()
    best_par = np.full(n, root, dtype=int)
    best_val[in_tree] = -np.inf
    index = [root]

    for _ in range(n - 1):
        j = int(shuffle[np.argmax(best_val[shuffle])])
        val = best_val[j]
        par = int(best_par[j])
        index.append(j)
        if val > mi_threshold:
            cliques[j, :] = [1, 1, par, j]
        else:
            cliques[j, :] = [0, 1, j, 0]
        in_tree[j] = True
        best_val[j] = -np.inf
        col = mi_matrix[:, j]
        # strictly better, or equal and the new parent is earlier in shuffle order
        upd = ((col > best_val) | ((col == best_val) & (rank[j] < rank[best_par]))) & ~in_tree
        best_val[upd] = mi_matrix[upd, j]
        best_par[upd] = j

    return cliques[index, :]
