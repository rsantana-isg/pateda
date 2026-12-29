"""Incremental univariate marginals for MOEA/D neighbourhoods.

With ``model_scope="neighbourhood"`` the reference MOEA/D driver learns a fresh model from
the mating pool of every sub-problem for every child: with a univariate model this costs
``O(T * n)`` per child *plus* building a model object, and it is repeated ``M`` times per
generation.  Because the neighbourhood pools change only when a child replaces a member,
the per-neighbourhood value counts can be *maintained incrementally*: a replacement of
member ``j`` updates only the neighbourhoods that contain ``j`` (``O(|rev(j)| * n)``,
vectorised), and the marginals of any sub-problem are then a single array expression.

The marginals are **identical** (to floating-point rounding, tested to ``1e-12``) to what
``LearnUMDA(alpha)`` returns for the same pool, i.e. ``(count + alpha) / (N + alpha * c_v)``.
Equivalently ``counts = W_mask @ onehot(population)`` for the 0/1 neighbourhood matrix
``W_mask``; the incremental form avoids recomputing that product after every replacement.

Cost model (documented because it decides the fast path): the reference path pays
``M * (T * n)`` marginal work + model construction per generation; this path pays
``n`` per child for the probabilities and ``rev * n`` per accepted replacement.  Other
models (trees, Bayesian networks, ...) have no such incremental form and keep using the
reference path -- their per-neighbourhood learning cost is inherent (``"neighbourhood"``
scope relearns the structure ``M`` times per generation; prefer ``"global"`` scope for them
at large ``M``).
"""
import numpy as np


class UMDANeighbourhoodCounts:
    """Value counts of every neighbourhood pool (and of the whole population)."""

    def __init__(self, population: np.ndarray, neighbours: np.ndarray,
                 cardinality: np.ndarray, alpha: float = 1.0):
        pop = np.asarray(population, dtype=np.int64)
        self.n_members, self.n_vars = pop.shape
        self.card = np.asarray(cardinality, dtype=np.int64)
        self.cmax = int(self.card.max())
        self.alpha = float(alpha)
        self.neighbours = np.asarray(neighbours, dtype=np.int64)
        m = self.neighbours.shape[0]
        # reverse neighbour lists: rev[j] = sub-problems whose pool contains member j
        buckets = [[] for _ in range(self.n_members)]
        for i in range(m):
            for j in np.unique(self.neighbours[i]):
                buckets[j].append(i)
        self.rev = [np.asarray(b, dtype=np.int64) for b in buckets]
        self.pool_size = np.array([len(np.unique(self.neighbours[i])) for i in range(m)], float)
        # onehot(population) summed over each pool:  W_mask @ onehot
        onehot = np.zeros((self.n_members, self.n_vars, self.cmax))
        onehot[np.arange(self.n_members)[:, None], np.arange(self.n_vars)[None, :], pop] = 1.0
        w_mask = np.zeros((m, self.n_members))
        for i in range(m):
            w_mask[i, np.unique(self.neighbours[i])] = 1.0
        self.counts = np.tensordot(w_mask, onehot, axes=(1, 0))        # (M, n, cmax)
        self.global_counts = onehot.sum(axis=0)                        # (n, cmax)
        self._valid = (np.arange(self.cmax)[None, :] < self.card[:, None])   # (n, cmax)
        self._ar = np.arange(self.n_vars)

    # ------------------------------------------------------------------
    def probabilities(self, i: int = None) -> np.ndarray:
        """``(n, cmax)`` marginals of pool ``i`` (``None``: the whole population),
        zero outside each variable's cardinality, rows summing to 1."""
        if i is None:
            c, size = self.global_counts, float(self.n_members)
        else:
            c, size = self.counts[i], self.pool_size[i]
        p = (c + self.alpha) / (size + self.alpha * self.card)[:, None]
        return np.where(self._valid, p, 0.0)

    def replace(self, j: int, old: np.ndarray, new: np.ndarray) -> None:
        """Member ``j`` changed from ``old`` to ``new``: update every pool containing it."""
        old = np.asarray(old, dtype=np.int64)
        new = np.asarray(new, dtype=np.int64)
        changed = np.flatnonzero(old != new)         # unchanged variables keep their counts
        if changed.size == 0:
            return
        o, nw = old[changed], new[changed]
        r = self.rev[j]
        if r.size:
            self.counts[r[:, None], changed[None, :], o[None, :]] -= 1.0
            self.counts[r[:, None], changed[None, :], nw[None, :]] += 1.0
        self.global_counts[changed, o] -= 1.0
        self.global_counts[changed, nw] += 1.0

    def sample_one(self, p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """One individual from marginals ``p`` by inverse-CDF (one uniform per variable)."""
        cdf = np.cumsum(p, axis=1)
        cdf[:, -1] = 1.0
        u = rng.random((self.n_vars, 1))
        return (u >= cdf).sum(axis=1).clip(max=self.card - 1)
