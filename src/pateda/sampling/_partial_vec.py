"""Batch (whole-population) kernels shared by the partial / clique samplers.

The original partial samplers looped over individuals and, inside, over the chosen
cliques, calling ``rng.choice`` and the index<->configuration converters once per
(individual, clique) pair.  Everything here works on the whole batch instead:

* :func:`draw_k_vector` / :func:`draw_chosen_mask` choose, for every row at once,
  how many cliques to re-sample and which ones (weighted sampling without
  replacement, exactly the successive-sampling law of ``Generator.choice(replace=False,
  p=...)``, via exponential keys);
* :func:`apply_joint_cliques` re-samples the *joint* configuration of each chosen
  clique ``{Pa(v), v}`` for all rows that chose it, by inverse CDF, optionally
  excluding the row's current configuration (``forbid_current``);
* :func:`apply_conditional_rows` re-samples the new variables of a clique given the
  (kept) overlap values -- the "block" samplers.

Cliques are applied one after the other in the caller's order (topological order for
BNs), so a later clique sees the values written by earlier ones, as in the
per-individual loops.  The Python-level loop is over cliques, never over individuals.

RNG-stream bit-identity with the old loops is *not* preserved (the draws are batched);
the sampling distribution is, and ``tests/test_partial_sampling_vectorized.py``
checks it.
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, Union

import numpy as np


def acc_card(card: np.ndarray) -> np.ndarray:
    """Accumulated cardinalities ``[1, c0, c0*c1, ...]`` (first variable fastest)."""
    card = np.asarray(card, dtype=np.int64)
    if card.size == 0:
        return np.zeros(0, dtype=np.int64)
    out = np.ones(card.size, dtype=np.int64)
    if card.size > 1:
        np.cumprod(card[:-1], out=out[1:])
    return out


def decode(idx: np.ndarray, acc: np.ndarray, card: np.ndarray) -> np.ndarray:
    """Configuration indices ``(m,)`` -> values ``(m, len(acc))``."""
    return (idx[:, None] // acc[None, :]) % np.asarray(card, dtype=np.int64)[None, :]


def draw_k_vector(n_rows: int, n_pool: int, k_param: Union[int, float, str, Callable],
                  rng: np.random.Generator) -> np.ndarray:
    """Number of cliques to re-sample per row (``1 <= k <= n_pool``)."""
    if callable(k_param):
        ks = np.array([int(k_param(i, rng)) for i in range(n_rows)], dtype=np.int64)
    elif isinstance(k_param, str) and k_param == "random":
        ks = rng.integers(1, n_pool + 1, size=n_rows)
    elif isinstance(k_param, str) and k_param == "half_random":
        ks = rng.integers(1, max(2, n_pool // 2 + 1), size=n_rows)
    elif isinstance(k_param, float):
        ks = np.full(n_rows, int(round(k_param * n_pool)), dtype=np.int64)
    else:
        ks = np.full(n_rows, int(k_param), dtype=np.int64)
    return np.clip(ks, 1, n_pool)


def draw_chosen_mask(n_rows: int, n_blocks: int, ks: np.ndarray,
                     weights: Optional[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Boolean ``(n_rows, n_blocks)``: row ``i`` has exactly ``ks[i]`` True entries.

    Weighted sampling without replacement through exponential keys
    (Efraimidis-Spirakis), which has the same law as successive sampling
    proportional to the remaining weights.  Zero-weight blocks are never chosen as
    long as ``ks[i]`` does not exceed the number of positive-weight blocks.
    """
    keys = rng.exponential(size=(n_rows, n_blocks))
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        with np.errstate(divide="ignore"):
            keys = keys / w[None, :]
    if np.all(ks == ks[0]) and ks[0] == 1:
        mask = np.zeros((n_rows, n_blocks), dtype=bool)
        mask[np.arange(n_rows), np.argmin(keys, axis=1)] = True
        return mask
    srt = np.sort(keys, axis=1)
    thr = srt[np.arange(n_rows), ks - 1]
    mask = keys <= thr[:, None]
    # ties at the threshold (probability ~0, or several infinite keys): keep exactly ks
    extra = mask.sum(axis=1) - ks
    if np.any(extra > 0):
        for i in np.flatnonzero(extra > 0):
            on = np.flatnonzero(mask[i])
            drop = on[np.argsort(keys[i, on])[ks[i]:]]
            mask[i, drop] = False
    return mask


def sample_cdf_excluding(cdf: np.ndarray, curr: Optional[np.ndarray], m: int,
                         rng: np.random.Generator,
                         probs: Optional[np.ndarray] = None) -> np.ndarray:
    """Draw ``m`` configuration indices from the table whose cumulative sum is ``cdf``.

    With ``curr`` (``(m,)`` current indices) the current configuration is excluded
    from each draw (renormalised); a row whose only mass is the current configuration
    falls back to the uniform law over the other configurations (as the old loop did).
    """
    n_cfg = cdf.size
    total = cdf[-1]
    if curr is None:
        u = rng.random(m) * total
        return np.minimum(np.searchsorted(cdf, u, side="right"), n_cfg - 1)
    if probs is None:
        probs = np.diff(cdf, prepend=0.0)
    pc = probs[curr]
    before = cdf[curr] - pc
    rem = total - pc
    u = rng.random(m) * np.maximum(rem, 0.0)
    u = np.where(u >= before, u + pc, u)
    idx = np.minimum(np.searchsorted(cdf, u, side="right"), n_cfg - 1)
    bad = rem <= 1e-300
    if np.any(bad) and n_cfg > 1:
        r = rng.integers(0, n_cfg - 1, size=int(bad.sum()))
        idx[bad] = r + (r >= curr[bad])
    elif np.any(bad):
        idx[bad] = curr[bad]
    # numerical safety: never return the excluded configuration when others exist
    same = (idx == curr) & (n_cfg > 1)
    if np.any(same):
        r = rng.integers(0, n_cfg - 1, size=int(same.sum()))
        idx[same] = r + (r >= curr[same])
    return idx


def apply_joint_cliques(pop: np.ndarray, order: Sequence[int], chosen: np.ndarray,
                        cliques: Sequence[Sequence[int]], accs: Sequence[np.ndarray],
                        cards: Sequence[np.ndarray], probs: Sequence[np.ndarray],
                        forbid_current: bool, rng: np.random.Generator) -> None:
    """In-place: re-sample the joint configuration of every chosen clique.

    ``order`` is the application order (a permutation of clique indices);
    ``chosen`` is the ``(n_rows, n_cliques)`` mask of :func:`draw_chosen_mask`.
    """
    for v in order:
        rows = np.flatnonzero(chosen[:, v])
        if rows.size == 0:
            continue
        cv = np.asarray(cliques[v], dtype=np.int64)
        acc = np.asarray(accs[v], dtype=np.int64)
        pv = np.asarray(probs[v], dtype=float)
        cdf = np.cumsum(pv)
        rr = rows[:, None]
        cc = cv[None, :]
        curr = None
        if forbid_current:
            curr = pop[rr, cc].astype(np.int64) @ acc
        idx = sample_cdf_excluding(cdf, curr, rows.size, rng, pv)
        pop[rr, cc] = decode(idx, acc, cards[v])


def row_cdf(table: np.ndarray) -> np.ndarray:
    """Row-normalised cumulative sums of a ``(n_cfg, n_vals)`` conditional table
    (rows with no mass become uniform)."""
    t = np.asarray(table, dtype=float)
    if t.ndim == 1:
        t = t.reshape(1, -1)
    s = t.sum(axis=1, keepdims=True)
    uniform = (s <= 0).ravel()
    if np.any(uniform):
        t = t.copy()
        t[uniform] = 1.0
        s = t.sum(axis=1, keepdims=True)
    return np.cumsum(t / s, axis=1)


def sample_rows_from_cdf(cdf_rows: np.ndarray, cfg: np.ndarray,
                         rng: np.random.Generator) -> np.ndarray:
    """One draw per row from the conditional row ``cdf_rows[cfg[i]]`` (inverse CDF)."""
    u = rng.random(cfg.size)
    sel = cdf_rows[cfg]
    idx = (sel <= u[:, None] * sel[:, -1:]).sum(axis=1)
    return np.minimum(idx, cdf_rows.shape[1] - 1)
