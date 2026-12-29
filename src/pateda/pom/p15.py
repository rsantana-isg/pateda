"""P15: W-model layer peeling (decomposition specialist) for the PBO compositions f4-f17.

Evidence-driven pipeline, every evaluation through the EvalStore:
  1. random baseline b (never the all-zero string: under neutrality/ruggedness it looks fully neutral),
     full star -> single-flip deltas;
  2. additivity certificate (class A, dummy layer): flip every positive-delta variable at once; if the value
     is f(b) + sum of the positive deltas the function is additive on this move and that point is optimal
     (dead variables are irrelevant); cost n + 2;
  3. otherwise probe the adjacent pairs (i, i+1), i < 12, at b: the pattern of linked / unlinked pairs gives a
     hint of the aligned block size k (neutrality groups, epistasis blocks);
  4. block-ascent passes over aligned windows of size k (all 2^k - 1 flip patterns of the window applied to the
     incumbent, unseen ones only); k=1 is the single-flip sweep that solves leading-ones-type cores.  Window
     sizes are tried in the order [hint, 1, 4, 3, 2]: a size is repeated while its pass improves the incumbent
     and escalates when a pass does not.
"""
from typing import Dict, List, Optional
import numpy as np

from .optimizer import POMOptimizer


def block_size_hint(linked: List[bool], kmax: int = 4) -> Optional[int]:
    """Smallest aligned block size k (2..kmax) consistent with the adjacent-pair link pattern
    ``linked[i]`` = D(i, i+1) != 0: no link crosses a block boundary and at least one link lies inside."""
    L = len(linked)
    for k in range(2, kmax + 1):
        if L < k:
            break
        cross = [linked[i] for i in range(L) if (i + 1) % k == 0]
        inside = [linked[i] for i in range(L) if (i + 1) % k != 0]
        if not any(cross) and any(inside):
            return k
    return None


class P15(POMOptimizer):
    KS = (1, 4, 3, 2)
    LINK_PAIRS = 12

    def start(self) -> None:
        st, n = self.store, self.n
        self.x0 = self.random_point()
        self.f0 = st.evaluate(self.x0, op="seed", tags="S")
        self.delta = np.zeros(n)
        for i in self.rng.permutation(n):
            y = self.x0.copy()
            y[i] ^= 1
            self.delta[i] = st.evaluate(y, op="seed", tags="S") - self.f0

        self.additive: Optional[bool] = None
        self.dead_vars = [int(i) for i in range(n) if abs(self.delta[i]) <= st.tol]
        self.dummy_vars = set(self.dead_vars)
        self.blocks_peeled = 0
        self._additive_pending = True
        self.linked: List[bool] = []
        self._links_pending = n >= 4
        self.hint: Optional[int] = None
        self.k_list: List[int] = []
        self.k_idx = 0
        self.pos = 0
        self.queue: List[np.ndarray] = []
        self.pass_best = -np.inf
        self.passes = 0
        self.final_k: Optional[int] = None
        self.core_evals = 0

    def _additivity_step(self) -> None:
        st = self.store
        self._additive_pending = False
        pos = self.delta > st.tol
        x_add = self.x0.copy()
        x_add[pos] ^= 1
        if int(pos.sum()) < 2 or st.contains(x_add):
            return
        pred = self.f0 + float(self.delta[pos].sum())
        f = st.evaluate(x_add, op="additive_jump", tags="X", pred=pred)
        self.additive = bool(abs(f - pred) <= 1e-6 * max(1.0, abs(f)))

    def _links_step(self) -> None:
        st, n = self.store, self.n
        self._links_pending = False
        L = min(n - 1, self.LINK_PAIRS)
        for i in range(L):
            if st.unresolved_corners(self.x0, i, i + 1) > st.remaining - 1:
                break
            D = st.probe_pair(self.x0, i, i + 1, op="adj_link")
            self.linked.append(abs(D) > 1e-6 * max(1.0, abs(self.f0)))
        self.hint = block_size_hint(self.linked)
        order = ([self.hint] if self.hint else []) + [k for k in self.KS if k != self.hint]
        self.k_list = [k for k in order if k <= n]
        self.pass_best = self.store.best_f

    def _next_window(self) -> bool:
        """Build the candidate queue of the next window; False when the pass ended and no k is left."""
        st, n = self.store, self.n
        k = self.k_list[self.k_idx]
        if self.pos >= n:
            self.passes += 1
            improved = st.best_f > self.pass_best + st.tol
            self.pass_best = st.best_f
            self.pos = 0
            if not improved:
                self.k_idx += 1
                if self.k_idx >= len(self.k_list):
                    self.k_idx = len(self.k_list) - 1
                    return False
            return True
        inc = st.incumbent
        blk = list(range(self.pos, min(self.pos + k, n)))
        self.pos += k
        self.blocks_peeled += 1
        self.final_k = k
        for mask in range(1, 1 << len(blk)):
            y = inc.copy()
            for b_idx, v in enumerate(blk):
                if (mask >> b_idx) & 1:
                    y[v] ^= 1
            if not st.contains(y):
                self.queue.append(y)
        return True

    def step(self) -> None:
        st = self.store
        if self._additive_pending:
            self._additivity_step()
            return
        if self.additive:
            return self._fallback()
        if self._links_pending:
            self._links_step()
            return
        while not self.queue:
            if not self._next_window():
                return self._fallback()
        cand = self.queue.pop(0)
        if not st.contains(cand):
            st.evaluate(cand, op="block_peel", tags="P")
            self.core_evals += 1

    def _fallback(self) -> None:
        st = self.store
        cand = self.random_unseen_flip(st.incumbent)
        if cand is None:
            cand = self.fresh_random()
        st.evaluate(cand, op="fallback", tags="P")

    def extra(self) -> Dict:
        return {
            "dead_vars_count": len(self.dead_vars),
            "dummy_vars_count": len(self.dead_vars),
            "blocks_peeled": self.blocks_peeled,
            "additive": self.additive,
            "block_hint": self.hint,
            "final_k": self.final_k,
            "passes": self.passes,
            "core_evals": self.core_evals,
        }
