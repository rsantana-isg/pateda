"""Information tools over the weighted archive (no evaluations are spent).

* ``pair_mi``: weighted pairwise mutual information (pateda ``compute_mutual_information_matrix``).
* ``fitness_mi``: ``I(x_i ; y)`` with ``y`` the objective discretized in quantile bins.
* ``synergy``: ``I((x_i,x_j); y) - I(x_i; y) - I(x_j; y)`` with a Miller-Madow bias correction;
  large positive values flag pairs whose joint state explains fitness beyond their parts.
"""
from typing import Optional

import numpy as np

from pateda.learning.utils.mutual_information import compute_mutual_information_matrix


def pair_mi(X: np.ndarray, w: Optional[np.ndarray] = None) -> np.ndarray:
    n = X.shape[1]
    return compute_mutual_information_matrix(np.asarray(X, dtype=int), np.full(n, 2), w)


def discretize(y: np.ndarray, bins: int = 3) -> np.ndarray:
    """Quantile bins by rank (ties broken by order), values ``0..bins-1``."""
    r = np.argsort(np.argsort(y, kind="stable"), kind="stable")
    return np.minimum((r * bins) // max(1, len(y)), bins - 1)


def _entropy(p: np.ndarray, axis=None) -> np.ndarray:
    q = np.where(p > 0, p, 1.0)
    return -(p * np.log(q)).sum(axis=axis)


def fitness_mi(X: np.ndarray, y: np.ndarray, bins: int = 3) -> np.ndarray:
    m, n = X.shape
    yb = discretize(y, bins)
    Y = np.eye(bins)[yb]                      # (m, B)
    Z1 = X.astype(float)                      # (m, n)
    # counts[i, a, b]
    c1 = Z1.T @ Y
    c0 = (1 - Z1).T @ Y
    c = np.stack([c0, c1], axis=1) / m        # (n, 2, B)
    px = c.sum(axis=2)
    py = Y.mean(axis=0)
    return _entropy(px, axis=1) + _entropy(py) - _entropy(c.reshape(n, -1), axis=1)


def synergy(X: np.ndarray, y: np.ndarray, bins: int = 3) -> np.ndarray:
    """Matrix ``S[i,j] = I((xi,xj);y) - I(xi;y) - I(xj;y) - bias`` (diagonal 0)."""
    m, n = X.shape
    yb = discretize(y, bins)
    Y = np.eye(bins)[yb]
    Zs = [(1 - X).astype(float), X.astype(float)]
    # joint counts J[a][c][b] = (Z_a * Y_b)^T Z_c  -> (n, n) per (a, c, b)
    cells = np.zeros((2, 2, bins, n, n))
    for a in range(2):
        for b in range(bins):
            Za = Zs[a] * Y[:, b:b + 1]
            for c in range(2):
                cells[a, c, b] = Za.T @ Zs[c]
    cells /= m
    h_joint_xy = _entropy(cells.reshape(4 * bins, n, n), axis=0)
    p_xx = cells.sum(axis=2)                                  # (2,2,n,n)
    h_xx = _entropy(p_xx.reshape(4, n, n), axis=0)
    py = Y.mean(axis=0)
    i_pair_y = h_xx + _entropy(py) - h_joint_xy
    i1 = fitness_mi(X, y, bins)
    syn = i_pair_y - i1[:, None] - i1[None, :]
    bias = (4 - 1) * (bins - 1) / (2.0 * m) - 2 * (1 * (bins - 1)) / (2.0 * m)
    syn = syn - bias
    np.fill_diagonal(syn, 0.0)
    return syn
