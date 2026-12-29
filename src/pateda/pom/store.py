"""Evidence store of the POM (Probe-and-Model) optimizers.

Every evaluated solution is kept and never evaluated twice.  The store owns the
evaluation budget (hard cap), the incumbent, the per-evaluation ledger and the
**square index**: whenever a newly evaluated ``x`` closes a square
``{x, x^i, x^j, x^ij}`` with solutions already in the archive, the pairwise
interaction ``D_ij = f(x) + f(x^ij) - f(x^i) - f(x^j)`` is computed at no cost.
Binary variables only.
"""
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


class BudgetExhausted(RuntimeError):
    """Raised when a *new* evaluation is requested after the cap was reached."""


class SearchSpaceExhausted(BudgetExhausted):
    """Raised when no unevaluated point is left to propose (every point was evaluated)."""


def canonical_second_difference(x, i: int, j: int, d: float) -> float:
    """Orient the second difference ``d = f(x) + f(x^ij) - f(x^i) - f(x^j)`` so that it does
    not depend on which of the four corners ``x`` is: the canonical value is
    ``f(same bits) - f(different bits)`` of the pair ``(i, j)``.  ``d`` is negated when the
    baseline ``x`` itself has ``x_i != x_j``."""
    return -d if (int(x[i]) ^ int(x[j])) else d


@dataclass
class PairStat:
    max_abs: float = 0.0
    n_ctx: int = 0          # number of squares (contexts) observed
    n_nonzero: int = 0      # squares with |D| > tol
    last_signed: float = 0.0


class Ledger:
    """Per-evaluation record: operator, purpose tags, improvement, model prediction."""

    def __init__(self):
        self.ops: List[str] = []
        self.tags: List[str] = []
        self.pred: List[float] = []
        self.f: List[float] = []

    def add(self, op: str, tags: str, f: float, pred: Optional[float]) -> int:
        self.ops.append(op)
        self.tags.append(tags)
        self.f.append(f)
        self.pred.append(np.nan if pred is None else float(pred))
        return len(self.ops) - 1

    def add_tag(self, idx: int, tag: str) -> None:
        if tag not in self.tags[idx]:
            self.tags[idx] += tag

    def summary(self) -> Dict:
        n = len(self.ops)
        out: Dict = {"n": n}
        for t in "XSPM":
            out[f"share_{t}"] = (sum(t in s for s in self.tags) / n) if n else 0.0
        out["share_multi"] = (sum(len(s) >= 2 for s in self.tags) / n) if n else 0.0
        ops: Dict[str, int] = {}
        for o in self.ops:
            ops[o] = ops.get(o, 0) + 1
        out["ops"] = ops
        return out

    def prequential_rho(self, window: int = 50) -> Optional[float]:
        """Spearman between model log-prob (computed *before* evaluating) and fitness
        over the last ``window`` evaluations that carried a prediction."""
        idx = [i for i, p in enumerate(self.pred) if not np.isnan(p)][-window:]
        if len(idx) < 5:
            return None
        from scipy.stats import spearmanr
        p = np.array([self.pred[i] for i in idx])
        f = np.array([self.f[i] for i in idx])
        if np.ptp(p) == 0 or np.ptp(f) == 0:
            return 0.0
        return float(spearmanr(p, f).correlation)


class EvalStore:
    def __init__(self, fitness: Callable[[np.ndarray], float], n_vars: int, cap_evals: int,
                 seed: Optional[int] = None, target: Optional[float] = None,
                 mine_squares: bool = True, tol_rel: float = 1e-9):
        self._fitness = fitness
        self.n = int(n_vars)
        self.cap = int(cap_evals)
        self.rng = np.random.default_rng(seed)
        self.target = target
        self.mine_squares = bool(mine_squares)
        self.tol_rel = float(tol_rel)
        self.X = np.zeros((self.cap + 1, self.n), dtype=np.int8)
        self.F = np.zeros(self.cap + 1, dtype=float)
        self.m = 0
        self._index: Dict[bytes, int] = {}
        self.best_idx = -1
        self.best_f = -np.inf
        self.first_hit = 0              # evaluation count at which the incumbent was found
        self.curve: List[Tuple[int, float]] = []
        self.pair_stats: Dict[Tuple[int, int], PairStat] = {}
        self.ledger = Ledger()
        self.cache_hits = 0
        self._extra_cache: Dict[bytes, float] = {}
        self.last_idx = -1
        self.last_new = False
        self.reached = False
        self._scale = 1.0

    # -- basic access ------------------------------------------------------
    @property
    def n_evals(self) -> int:
        return self.m

    @property
    def remaining(self) -> int:
        return self.cap - self.m

    @property
    def tol(self) -> float:
        return self.tol_rel * max(1.0, self._scale)

    @property
    def incumbent(self) -> np.ndarray:
        return self.X[self.best_idx].astype(int)

    @staticmethod
    def key(x) -> bytes:
        return np.asarray(x, dtype=np.int8).tobytes()

    def get(self, x) -> Optional[float]:
        k = self.key(x)
        i = self._index.get(k)
        if i is not None:
            return float(self.F[i])
        return self._extra_cache.get(k)

    def contains(self, x) -> bool:
        k = self.key(x)
        return (k in self._index) or (k in self._extra_cache)

    def insert_known(self, x, f: float) -> None:
        """Cache a known solution (e.g. from symmetry) without charging budget."""
        x = np.asarray(x, dtype=np.int8)
        k = x.tobytes()
        if k not in self._index and k not in self._extra_cache:
            self._extra_cache[k] = float(f)

    def top(self, m: int) -> np.ndarray:
        order = np.argsort(-self.F[: self.m], kind="stable")[:m]
        return self.X[order].astype(int)

    # -- evaluation ---------------------------------------------------------
    def evaluate(self, x, op: str = "", tags: str = "", pred: Optional[float] = None) -> float:
        """Evaluate ``x`` (free when already known).  Raises ``BudgetExhausted``."""
        x = np.asarray(x, dtype=np.int8)
        k = x.tobytes()
        j = self._index.get(k)
        if j is not None:
            self.cache_hits += 1
            self.last_idx, self.last_new = j, False
            return float(self.F[j])
        if k in self._extra_cache:
            self.cache_hits += 1
            self.last_idx, self.last_new = -1, False
            return float(self._extra_cache[k])
        if self.m >= self.cap:
            raise BudgetExhausted(f"cap {self.cap} reached")
        f = float(self._fitness(x.astype(int)))
        idx = self.m
        self.X[idx] = x
        self.F[idx] = f
        self._index[k] = idx
        self.m += 1
        self._scale = max(self._scale, abs(f))
        if f > self.best_f:
            self.best_f, self.best_idx = f, idx
            self.first_hit = self.m
            self.curve.append((self.m, f))
            if "X" not in tags:
                tags += "X"
        rec = self.ledger.add(op, tags, f, pred)
        assert rec == idx
        self.last_idx, self.last_new = idx, True
        if self.target is not None and self.best_f >= self.target - self.tol:
            self.reached = True
        if self.mine_squares:
            self._mine(idx)
        return f

    def tag_last(self, tag: str) -> None:
        if self.last_idx >= 0:
            self.ledger.add_tag(self.last_idx, tag)

    # -- square index -------------------------------------------------------
    def _mine(self, idx: int) -> None:
        n = self.n
        kb = bytearray(self.X[idx].tobytes())
        fx = self.F[idx]
        nb: List[Tuple[int, float]] = []
        for i in range(n):
            kb[i] ^= 1
            j = self._index.get(bytes(kb))
            kb[i] ^= 1
            if j is not None:
                nb.append((i, self.F[j]))
        if len(nb) < 2:
            return
        tol = self.tol
        for a in range(len(nb)):
            i, fi = nb[a]
            kb[i] ^= 1
            for b in range(a + 1, len(nb)):
                j, fj = nb[b]
                kb[j] ^= 1
                k = self._index.get(bytes(kb))
                kb[j] ^= 1
                if k is not None:
                    d = fx + self.F[k] - fi - fj
                    key = (i, j) if i < j else (j, i)
                    st = self.pair_stats.get(key)
                    if st is None:
                        st = self.pair_stats[key] = PairStat()
                    st.n_ctx += 1
                    if abs(d) > tol:
                        st.n_nonzero += 1
                    st.max_abs = max(st.max_abs, abs(d))
                    st.last_signed = canonical_second_difference(self.X[idx], i, j, d)
            kb[i] ^= 1

    def certify_group(self, group, strength: float = 0.0) -> None:
        """Record that ``group`` interacts (a positive deviation from additivity was measured on this
        minimal set): all its pairs become certain edges."""
        g = sorted(int(v) for v in group)
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                st = self.pair_stats.get((g[a], g[b]))
                if st is None:
                    st = self.pair_stats[(g[a], g[b])] = PairStat()
                st.n_ctx += 1
                st.n_nonzero += 1
                st.max_abs = max(st.max_abs, abs(strength))

    def pair_stat(self, i: int, j: int) -> Optional[PairStat]:
        return self.pair_stats.get((i, j) if i < j else (j, i))

    def edges(self) -> List[Tuple[int, int, float]]:
        """Pairs with at least one nonzero square, as ``(i, j, max|D|)`` (certain edges)."""
        return [(i, j, s.max_abs) for (i, j), s in self.pair_stats.items() if s.n_nonzero > 0]

    # -- probes -------------------------------------------------------------
    def probe_pair(self, b, i: int, j: int, op: str = "pair") -> float:
        """Interaction ``D_ij(b)``; evaluates the (up to 3) missing corners of the square
        ``{b, b^i, b^j, b^ij}``.  ``b`` must be in the archive."""
        b = np.asarray(b, dtype=np.int8).copy()
        fb = self.get(b)
        if fb is None:
            raise ValueError("baseline must be evaluated first")
        c = []
        for flips in ((i,), (j,), (i, j)):
            y = b.copy()
            for t in flips:
                y[t] ^= 1
            c.append(self.evaluate(y, op=op, tags="S"))
        return fb + c[2] - c[0] - c[1]

    def unresolved_corners(self, b, i: int, j: int) -> int:
        """Number of evaluations ``probe_pair`` would still have to pay."""
        b = np.asarray(b, dtype=np.int8)
        cost = 0
        for flips in ((i,), (j,), (i, j)):
            y = b.copy()
            for t in flips:
                y[t] ^= 1
            cost += 0 if self.contains(y) else 1
        return cost

    # -- data for learners ----------------------------------------------------
    def weighted_archive(self, mode: str = "prop", beta: float = 1.0,
                         frac: float = 0.3) -> Tuple[np.ndarray, np.ndarray]:
        """Archive rows and weights.  ``prop``: ``f - f_min + 0.01*range`` (proportional
        selection, shifted to be positive); ``boltz``: ``exp(beta*(f-f_max)/std)``;
        ``uniform``: all ones; ``trunc``: weight 1 on the best ``max(10, frac*m)`` rows,
        0 elsewhere."""
        X = self.X[: self.m].astype(int)
        f = self.F[: self.m]
        if mode == "uniform" or self.m < 2:
            return X, np.ones(self.m)
        rng = float(f.max() - f.min())
        if mode == "prop":
            w = f - f.min() + (0.01 * rng if rng > 0 else 1.0)
        elif mode == "boltz":
            sd = float(f.std())
            w = np.exp(beta * (f - f.max()) / (sd if sd > 0 else 1.0))
        elif mode == "trunc":
            keep = np.argsort(-f, kind="stable")[: max(10, int(frac * self.m))]
            w = np.zeros(self.m)
            w[keep] = 1.0
        else:
            raise ValueError(f"unknown weighting {mode!r}")
        return X, w
