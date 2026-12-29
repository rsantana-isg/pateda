"""Block-discovery toolkit shared by every POM sketch (``BX`` config key; docs/POM_trap5_blocks.md).

``BlockEngine`` finds, around the incumbent ``x``, groups of variables whose joint flip is *better
than the sum of the single flips* (positive deviation from additivity):

    dev(T) = f(x^T) - f(x) - sum_{i in T} (f(x^i) - f(x)).

For a deceptive trap block the deviation is positive exactly when ``T`` contains a whole block
(``00000 -> 11111``), so random large subsets ``T`` reveal blocks, a halving/deletion search shrinks
``T`` to a minimal group ``T*`` (about ``2 log2 |T| + |T*|`` evaluations) and ``x^{T*}`` is accepted when
it improves the incumbent (monotone, like gene-optimal mixing, but the donor block is the complement
of the incumbent's block instead of a population member).  A minimal group that did not improve is
remembered as a *dead* group and its variables leave the sampling pool until the incumbent changes
(they are a block already in its best state, e.g. ``11111``).

``BXMixin`` hands the engine a share of the evaluations of any sketch (``step`` is overridden); the
share decays when the engine has not improved the incumbent for a while, so smooth problems (OneMax,
NK) lose little.
"""
from typing import List, Optional

import numpy as np


class BlockEngine:
    DEAD_TTL = 10           # units per variable a dead group keeps its variables out of the sampling pool
    ENUM_MAX = 5            # largest group whose whole pattern space may be enumerated (2^k - 1 evaluations)

    def __init__(self, opt, fracs=(0.5, 0.7, 0.85), min_pool: int = 6, mode: int = 1):
        self.mode = mode
        self.opt = opt
        self.st = opt.store
        self.rng = opt.rng
        self.n = opt.n
        self.fracs = fracs
        self.min_pool = min_pool
        self.delta = np.zeros(self.n)
        self.fresh = np.zeros(self.n, dtype=bool)
        self.xkey: Optional[bytes] = None
        self.x: Optional[np.ndarray] = None
        self.dead = []                              # (group, unit) of groups that did not improve
        self.units = 0
        self.evals = 0
        self.last_gain_eval = 0
        self.certified: List[List[int]] = []         # every minimal group with a positive deviation
        self.groups: List[List[int]] = []            # minimal groups that improved the incumbent
        self.n_gain = 0
        self.n_dead = 0

    # -- bookkeeping -----------------------------------------------------------------
    def _ev(self, y) -> float:
        before = self.st.m
        f = self.st.evaluate(y, op="bx")
        self.evals += self.st.m - before
        return f

    def _sync(self) -> None:
        """Refresh the single-flip deltas of the incumbent: all of them on the first call, afterwards
        only the bits that differ from the previous incumbent (the others are kept: exact for
        separable parts, a guide otherwise -- acceptance always uses true fitness).  A neighbour
        better than the incumbent becomes the incumbent (this is a first-improvement climb)."""
        st = self.st
        while True:
            x = st.incumbent
            key = x.astype(np.int8).tobytes()
            if key == self.xkey:
                return
            if self.x is not None:
                moved = set(np.flatnonzero(self.x != x).tolist())
                self.fresh[list(moved)] = False
                self.dead = [(d, u) for d, u in self.dead if not moved & set(d)]
                for g in self.certified:                       # partners of moved bits: deltas are stale
                    if moved & set(g):
                        self.fresh[g] = False
            todo = np.flatnonzero(~self.fresh).tolist()
            self.x, self.xkey = x, key
            fx = st.best_f
            for i in todo:
                y = x.copy()
                y[i] ^= 1
                self.delta[i] = self._ev(y) - fx
                self.fresh[i] = True
                if st.best_f > fx:
                    self.fresh[i] = False
                    break
            else:
                return

    def _hit(self, d: float) -> bool:
        """Does a deviation reveal an interaction?  Mode 1: only a gain over additivity; mode 2: any
        departure from additivity."""
        return (abs(d) if self.mode == 2 else d) > self.st.tol

    def _dev(self, x, fx, U) -> float:
        U = np.asarray(U, dtype=int)
        y = x.copy()
        y[U] ^= 1
        return self._ev(y) - fx - self.delta[U].sum()

    # -- one unit of work ----------------------------------------------------------------
    def unit(self) -> None:
        st = self.st
        self._sync()
        x, fx = self.x, st.best_f
        tol = st.tol
        self.units += 1
        self.dead = [(d, u) for d, u in self.dead if self.units - u <= self.DEAD_TTL * self.n]
        ban = {j for d, _ in self.dead for j in d}
        pool = [i for i in range(self.n) if i not in ban]
        if len(pool) < self.min_pool:
            self.dead = []
            pool = list(range(self.n))
        t = max(2, int(self.rng.choice(self.fracs) * len(pool)))
        T = self.rng.choice(pool, t, replace=False)
        if not self._hit(self._dev(x, fx, T)):
            return
        cur = [int(i) for i in T]
        while len(cur) > 1:                                     # halving
            h = len(cur) // 2
            a, b = cur[:h], cur[h:]
            if self._hit(self._dev(x, fx, a)):
                cur = a
            elif self._hit(self._dev(x, fx, b)):
                cur = b
            else:
                break
        for i in list(cur):                                     # deletion
            if len(cur) == 1:
                break
            rest = [j for j in cur if j != i]
            if self._hit(self._dev(x, fx, rest)):
                cur = rest
        if len(cur) > 1:
            self.st.certify_group(cur, self._dev(x, fx, cur))
            self.certified.append(sorted(cur))
        if self._move(x, fx, sorted(cur)):
            self.groups.append(sorted(cur))
            self._gain(len(cur))
        else:
            self.dead.append((cur, self.units))
            self.n_dead += 1

    # -- configurations of a group ------------------------------------------------------------
    def _patterns(self, x, G):
        """Candidate settings of the group ``G`` (other than its current one), best guess first.
        Mode 1: the complement of the incumbent's setting.  Mode 2: settings seen on ``G`` in the
        archive (ranked by the best fitness of a row carrying them), then, for small groups, every
        remaining setting in random order."""
        k = len(G)
        cur = x[G]
        if self.mode == 1:
            return [1 - cur]
        st = self.st
        w = 1 << np.arange(k)
        code = lambda P: (np.asarray(P) * w).sum(axis=-1)
        c0 = int(code(cur))
        rows = st.X[: st.m][:, G].astype(int)
        best = {}
        for c, f in zip(code(rows).tolist(), st.F[: st.m].tolist()):
            if c != c0 and f > best.get(c, -np.inf):
                best[c] = f
        order = [c for c, _ in sorted(best.items(), key=lambda t: -t[1])]
        if k <= self.ENUM_MAX:
            rest = [c for c in range(1 << k) if c != c0 and c not in best]
            self.rng.shuffle(rest)
            order += rest
        return [(np.array([(c >> b) & 1 for b in range(k)])) for c in order]

    def _move(self, x, fx, G) -> bool:
        """Try the candidate settings of ``G`` until one improves the incumbent."""
        for pat in self._patterns(x, np.array(G)):
            y = x.copy()
            y[np.array(G)] = pat
            if self._ev(y) > fx:
                return True
        return False

    def _gain(self, size: int) -> None:
        self.n_gain += 1
        self.last_gain_eval = self.evals


class BXMixin:
    """Gives ``BlockEngine`` a share of the evaluations of the wrapped sketch."""
    BX_FLOOR = 0.1          # share when the engine has stopped paying off
    BX_WINDOW = 150         # engine evaluations without a gain before the share decays

    def start(self):
        super().start()
        self.engine = BlockEngine(self, mode=self.cfg.bx)

    def bx_share(self) -> float:
        e = self.engine
        top = self.cfg.bx_share
        if e.evals - e.last_gain_eval > self.BX_WINDOW:
            return min(top, self.BX_FLOOR)
        return top

    def step(self):
        e = self.engine
        if e.evals < self.bx_share() * self.store.m:
            e.unit()
        else:
            super().step()

    def extra(self):
        out = super().extra()
        e = self.engine
        out.update({"bx_evals": e.evals, "bx_gains": e.n_gain, "bx_dead": e.n_dead,
                    "bx_groups": [list(g) for g in e.groups[-12:]]})
        return out
