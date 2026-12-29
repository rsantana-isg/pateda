"""Per-solution draw of the number of cliques ``k`` re-sampled by partial sampling.

``KDraw`` is passed as the ``k`` argument of
:class:`~pateda.sampling.partial.SampleDifferentCliquePartial`.  For every solution
``i`` of the population it returns ``k_i in {1..K_max}`` with
``K_max = max(1, n_cliques // div)`` (``n_cliques`` = number of model cliques offered
by the sampler).

Modes
-----
``pow``   power-law ``P(k) ~ k^-beta`` (fast-mutation style: mostly 1, rare large jumps).
``geo``   geometric with mean ``kmean``.
``poi``   ``1 + Poisson(kmean - 1)``.
``rank``  geometric whose mean grows with the solution's fitness rank:
          ``mean_i = 1 + (K_max - 1) * r_i**gamma`` (``r_i`` = 0 for the best solution,
          1 for the worst), so bad solutions mutate more and good ones less.
``slot``  per-slot adaptation.  Parent-offspring replacement gives each slot a success
          signal (its fitness went up): halve ``k_i`` after an improvement, double it
          after ``g`` consecutive failures.  Initialised from the ``rank`` rule.
"""
from typing import Optional

import numpy as np

MODES = ("pow", "geo", "poi", "rank", "slot")


def _scalar(fitness) -> np.ndarray:
    f = np.asarray(fitness, dtype=float)
    if f.ndim == 2:
        f = f.mean(axis=1)
    return f.reshape(-1)


class KDraw:
    def __init__(self, mode: str = "pow", div: int = 10, beta: float = 1.5,
                 gamma: float = 2.0, kmean: float = 2.0, g: int = 2, tol: float = 1e-12):
        if mode not in MODES:
            raise ValueError(f"KDraw mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.div = max(1, int(div))
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.kmean = max(1.0, float(kmean))
        self.g = max(1, int(g))
        self.tol = float(tol)
        self.k_max = 1
        self._table = None
        self._lam: Optional[np.ndarray] = None
        self._k: Optional[np.ndarray] = None
        self._fail: Optional[np.ndarray] = None
        self._prev: Optional[np.ndarray] = None
        self.last_ks: Optional[np.ndarray] = None

    # -- called by the sampler -------------------------------------------------
    def set_pool(self, n_cliques: int) -> None:
        self.k_max = int(max(1, min(int(n_cliques), int(n_cliques) // self.div)))
        self._table = None

    def prepare(self, fitness, n_samples: int, rng: np.random.Generator) -> None:
        self._n = int(n_samples)
        f = _scalar(fitness) if fitness is not None else None
        if f is not None and len(f) != n_samples:
            f = None
        if self.mode in ("rank", "slot"):
            self._lam = self._rank_mean(f, n_samples)
        if self.mode == "slot":
            self._update_slots(f, n_samples)
        self.last_ks = np.zeros(n_samples, dtype=int)

    def __call__(self, i: int, rng: np.random.Generator) -> int:
        K = self.k_max
        if K <= 1:
            k = 1
        elif self.mode == "pow":
            if self._table is None:
                w = np.arange(1, K + 1, dtype=float) ** (-self.beta)
                self._table = w / w.sum()
            k = int(rng.choice(K, p=self._table)) + 1
        elif self.mode == "geo":
            k = int(rng.geometric(1.0 / self.kmean))
        elif self.mode == "poi":
            k = 1 + int(rng.poisson(self.kmean - 1.0))
        elif self.mode == "rank":
            k = int(rng.geometric(1.0 / max(1.0, float(self._lam[i]))))
        else:  # slot
            k = int(self._k[i])
        k = max(1, min(K, k))
        if self.last_ks is not None and i < len(self.last_ks):
            self.last_ks[i] = k
        return k

    # -- internals ------------------------------------------------------------
    def _rank_mean(self, f, n: int) -> np.ndarray:
        if f is None or n < 2:
            return np.ones(n)
        order = np.argsort(-f, kind="stable")          # best first
        r = np.empty(n)
        r[order] = np.arange(n) / (n - 1)
        return 1.0 + (self.k_max - 1.0) * r ** self.gamma

    def _update_slots(self, f, n: int) -> None:
        if self._k is None or len(self._k) != n:
            self._k = np.clip(np.rint(self._lam), 1, self.k_max).astype(int)
            self._fail = np.zeros(n, dtype=int)
            self._prev = None if f is None else f.copy()
            return
        if f is not None and self._prev is not None:
            improved = f > self._prev + self.tol
            self._k[improved] = np.maximum(1, self._k[improved] // 2)
            self._fail[improved] = 0
            self._fail[~improved] += 1
            grow = self._fail >= self.g
            self._k[grow] = np.minimum(self.k_max, self._k[grow] * 2)
            self._fail[grow] = 0
            self._prev = f.copy()
        self._k = np.minimum(self._k, self.k_max)
