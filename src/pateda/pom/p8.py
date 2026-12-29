"""P8 -- Trust-Region MPC Ladder (TuRBO on the Boolean Hypercube).

Constrains the Hamming distance from the incumbent within which the model is trusted,
adapting the trust radius dynamically from success/failure feedback:
  1. Trust radius r in [1, n // 2] (Hamming distance).
  2. Candidate generation: clamps n - r coordinates to the incumbent x*, following
     the model's MPC within the Hamming ball B(x*, r).
  3. Dynamic adaptation:
     - On success (f > f(x*)): doubles radius r <- min(2r, n // 2), resets failures.
     - On failure (f <= f(x*)): increments failure count; after 3 consecutive failures,
       halves radius r <- max(1, r // 2).
  4. Failure analysis: failed multi-bit proposals are mined for adverse interactions,
     probing pairs within the attempted flip set to resolve coupling.
  5. Degeneration: at r=1 degenerates to local hill climbing; at large r leaps globally.
"""
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .model import POMModel
from .optimizer import POMOptimizer


class P8(POMOptimizer):
    KMAX = 8

    def start(self) -> None:
        cfg = self.cfg
        self.x0 = self.seed_star() if cfg.seed_kind == "star" else self.seed_path()
        self._model: Optional[POMModel] = None
        self._model_key = None
        self._kmpc_cache = {}

        # Trust region state
        self.radius = max(1, int(cfg.init_radius))
        self.max_radius = max(2, self.n // 2)
        self.consecutive_failures = 0
        self.fail_limit = 3

        # Stats
        self.tr_mpc_evals = 0
        self.tr_successes = 0
        self.tr_failures = 0
        self.failure_probes = 0
        self.step_idx = 0

    # -- model fitting --------------------------------------------------------
    def model(self) -> POMModel:
        st, cfg = self.store, self.cfg
        edges = st.edges()
        key = (st.m, len(edges))
        if self._model is None or key != self._model_key:
            X, w = st.weighted_archive(cfg.weight, cfg.beta, cfg.frac)
            self._model = POMModel.fit(self.n, edges, X, w, cfg.max_parents, cfg.alpha)
            self._model_key = key
        return self._model

    # -- candidate dedup helpers ----------------------------------------------
    def _unseen(self, cands) -> Optional[np.ndarray]:
        for c in cands:
            if not self.store.contains(c):
                return np.asarray(c, dtype=int)
        return None

    def _kmpc_unseen(self, m: POMModel, mpc0) -> Optional[np.ndarray]:
        key = None if mpc0 is None else mpc0.astype(np.int8).tobytes()
        k, lst = self._kmpc_cache.get(key, (1, []))
        while True:
            x = self._unseen(lst)
            if x is not None:
                return x
            if k >= self.KMAX:
                return None
            k = max(2, 2 * k)
            try:
                lst = list(m.kmpc(k))
            except Exception:
                lst = []
            self._kmpc_cache[key] = (k, lst)

    # -- trust-region MPC proposal --------------------------------------------
    GUIDED = True   # choose the r flips inside D by model log-probability instead of at random

    def _clamp(self, m: POMModel, inc: np.ndarray, diff: List[int], r: int) -> List[int]:
        """Subset of ``diff`` (size <= r) to flip.  Guided: greedy forward selection on the
        model log-probability of the resulting configuration (the model-optimal point of the ball)."""
        if len(diff) <= r:
            return list(diff)
        if not self.GUIDED:
            return [int(i) for i in self.rng.choice(diff, r, replace=False)]
        cur, chosen, rest = inc.copy(), [], list(diff)
        for _ in range(r):
            best, best_lp = None, -np.inf
            for i in rest:
                cur[i] ^= 1
                lp = m.logprob(cur)
                cur[i] ^= 1
                if lp > best_lp:
                    best, best_lp = i, lp
            cur[best] ^= 1
            chosen.append(int(best))
            rest.remove(best)
        return chosen

    def _unseen_subset(self, m: POMModel, inc: np.ndarray, diff: List[int], r: int
                       ) -> Optional[List[int]]:
        st = self.store
        first = self._clamp(m, inc, diff, r)
        cand = inc.copy()
        cand[first] ^= 1
        if not st.contains(cand):
            return first
        k = min(len(diff), r)
        for _ in range(8):
            sub = [int(i) for i in self.rng.choice(diff, k, replace=False)]
            c = inc.copy()
            c[sub] ^= 1
            if not st.contains(c):
                return sub
        return None

    def get_tr_candidate(self) -> Optional[Tuple[np.ndarray, List[int]]]:
        """Model proposal inside the Hamming ball B(x*, r).  When every proposal at the current
        radius is already archived the ball is exhausted and r is escalated (otherwise a star-seeded
        local optimum with r=1 would stall forever: no evaluation, hence no radius feedback)."""
        st = self.store
        inc = st.incumbent
        m = self.model()
        try:
            mpc = m.mpc()
        except Exception:
            mpc = None
        if mpc is None or np.array_equal(mpc, inc):
            mpc = m.partial_sample(inc, self.rng, self.cfg.k_part)
        diff = [int(i) for i in np.where(mpc != inc)[0]]
        if not diff:
            return None

        r = self.radius
        while True:
            sub = self._unseen_subset(m, inc, diff, r)
            if sub is not None:
                self.radius = r
                cand = inc.copy()
                cand[sub] ^= 1
                return cand, sub
            if r >= min(len(diff), self.max_radius):
                return None
            r = min(2 * r, self.max_radius, len(diff))

    def baseline(self) -> np.ndarray:
        """Probe baseline per ``cfg.base`` (init: x0 -- singles already known, so a square costs 1)."""
        st = self.store
        if self.cfg.base == "init":
            return self.x0
        if self.cfg.base == "inc":
            return st.incumbent
        k = max(1, st.m // 4)
        return st.top(k)[self.rng.integers(0, min(k, st.m))]

    # -- step execution -------------------------------------------------------
    def _probe_unresolved(self, inc: np.ndarray, pairs) -> bool:
        st = self.store
        for i, j in pairs:
            i, j = (i, j) if i < j else (j, i)
            ps = st.pair_stat(i, j)
            if ps is not None and ps.n_nonzero > 0:
                continue
            cost = st.unresolved_corners(inc, i, j)
            if cost > 0 and st.remaining >= cost:
                st.probe_pair(inc, i, j, op="fail_analysis")
                self.failure_probes += 1
                return True
        return False

    def step(self) -> None:
        self.step_idx += 1
        st = self.store
        m_before = st.m
        best_before = st.best_f
        inc = st.incumbent
        m = self.model()

        tr_res = self.get_tr_candidate()
        if tr_res is not None:
            cand, flipped_vars = tr_res
            f = st.evaluate(cand, op="tr_mpc", tags="M", pred=m.logprob(cand))
            self.tr_mpc_evals += 1

            if f > best_before:
                self.tr_successes += 1
                self.radius = min(2 * self.radius, self.max_radius)
                self.consecutive_failures = 0
                return
            self.tr_failures += 1
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.fail_limit:
                self.radius = max(1, self.radius // 2)
                self.consecutive_failures = 0

            # Failure mining: only a significantly worse multi-bit move is adverse evidence.
            if len(flipped_vars) >= 2 and f < best_before - st.tol and st.remaining >= 1:
                order = [int(v) for v in self.rng.permutation(flipped_vars)]
                pairs = [(order[a], order[b]) for a in range(len(order)) for b in range(a + 1, len(order))]
                if self._probe_unresolved(inc, pairs):
                    return

        # Structure probe on a random unresolved pair
        if st.remaining >= 1:
            b = self.baseline()
            for _ in range(16):
                i, j = self.rng.choice(self.n, 2, replace=False)
                i, j = (int(i), int(j)) if i < j else (int(j), int(i))
                ps = st.pair_stat(i, j)
                if ps is not None and (ps.n_nonzero > 0 or ps.n_ctx >= self.cfg.maxctx):
                    continue
                cost = st.unresolved_corners(b, i, j)
                if cost > 0 and st.remaining >= cost:
                    st.probe_pair(b, i, j, op="probe")
                    return

        if st.m == m_before:
            cand = self.random_unseen_flip(inc)
            if cand is None:
                cand = self.fresh_random()
            st.evaluate(cand, op="fallback", tags="P", pred=m.logprob(cand))

    def extra(self) -> Dict:
        return {
            "final_radius": self.radius,
            "tr_mpc_evals": self.tr_mpc_evals,
            "tr_successes": self.tr_successes,
            "tr_failures": self.tr_failures,
            "failure_probes": self.failure_probes,
        }
