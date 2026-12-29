"""P12: Count-profile scan (Class B specialist).

Hypothesis f(x) = g(||x ^ s||_1) for a hidden centre s and an arbitrary profile g.  A star at a random x0
(n+1 evals) splits the variables into the two classes whose single flip moves the distance to s by -1 / +1.
Two scan paths from x0 (class A then B, class B then A) visit every distance 0..n, so g is known in full and
its maximiser is in the store: cost n+1 + (n-1) when the first path is the "wrong bits first" one, at most
3n-2 otherwise (the first path point of each path is a star point and the end points coincide).  A baseline
with a single effect class (neutral plateau around x0) is redrawn.
"""
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from .model import POMModel
from .optimizer import POMOptimizer


class P12(POMOptimizer):
    KMAX = 8
    MAX_BASELINES = 6

    def start(self) -> None:
        st = self.store
        n = self.n
        self.profile_evals = 0
        self.scan_steps = 0
        self.completed_profile = False
        self.hypothesis_ok = True
        self.baselines = 0
        self.degenerate = False
        self.C1: List[int] = []
        self.C2: List[int] = []

        # Star at a random baseline; a baseline whose single flips all have the same effect (neutral
        # plateau around x0, or x0 = s) cannot separate the two classes: draw another baseline.
        while True:
            self.baselines += 1
            self.x0 = self.random_point()
            fx0 = st.evaluate(self.x0, op="seed", tags="S")
            delta = np.zeros(n, dtype=float)
            for i in range(n):
                y = self.x0.copy()
                y[i] ^= 1
                delta[i] = st.evaluate(y, op="star", tags="S") - fx0
            ok = self._partition_variables(delta)
            if ok or self.baselines >= self.MAX_BASELINES:
                self.degenerate = not ok
                break

        # Two scan paths from x0 sharing only x0 and the complement: class A then B, and B then A.  The distance
        # to s along "wrong bits first" runs d0 -> 0 -> n-d0; along "right bits first" d0 -> n -> n-d0; the
        # union covers every distance 0..n whatever the sign of g's slope.  Within a class the flip order is
        # irrelevant for g, so points with equal (a, b) flip counts must share a fitness (hypothesis check).
        A, B = self.C1, self.C2
        self.scan_path: List[np.ndarray] = []
        self._scan_key: List[Tuple[int, int, int]] = []
        for first, second, pid in ((A, B, 0), (B, A, 1)):
            cur = self.x0.copy()
            for t, idx in enumerate(first):
                cur = cur.copy()
                cur[idx] ^= 1
                self.scan_path.append(cur)
                self._scan_key.append((pid, t + 1, 0))
            for t, idx in enumerate(second):
                cur = cur.copy()
                cur[idx] ^= 1
                self.scan_path.append(cur)
                self._scan_key.append((pid, len(first), t + 1))
        self.scan_idx = 0
        self._profile: Dict[Tuple[int, int], float] = {}

        # Model caching for post-scan exploration
        self._model: Optional[POMModel] = None
        self._model_key = None
        self._kmpc_cache = {}

    def _partition_variables(self, delta: np.ndarray) -> bool:
        """Split variables into the two single-flip effect classes; ordered so C1 has the larger effect (the
        class that most likely moves towards the maximum is scanned first).  False if degenerate."""
        n = len(delta)
        order = np.argsort(delta, kind="stable")
        sd = delta[order]
        gaps = np.diff(sd)
        if n < 2 or gaps.size == 0 or float(np.max(gaps)) <= 1e-7 * max(1.0, float(np.max(np.abs(sd)))):
            mid = n // 2
            self.C1, self.C2 = list(range(mid)), list(range(mid, n))
            return False
        cut = int(np.argmax(gaps)) + 1
        low, high = order[:cut], order[cut:]
        self.C1 = [int(i) for i in high]
        self.C2 = [int(i) for i in low]
        # more than two distinct effects: the count-profile hypothesis is violated at this baseline
        spread = max(float(np.ptp(delta[high])), float(np.ptp(delta[low])))
        if spread > 1e-7 * max(1.0, float(np.max(np.abs(delta)))):
            self.hypothesis_ok = False
        return True

    def model(self) -> POMModel:
        st, cfg = self.store, self.cfg
        edges = st.edges()
        key = (st.m, len(edges))
        if self._model is None or key != self._model_key:
            X, w = st.weighted_archive(cfg.weight, cfg.beta, cfg.frac)
            self._model = POMModel.fit(self.n, edges, X, w, cfg.max_parents, cfg.alpha)
            self._model_key = key
        return self._model

    def step(self) -> None:
        st = self.store

        # Phase 1: advance the scan paths (points already in the store, e.g. the star, cost nothing)
        while self.hypothesis_ok and self.scan_idx < len(self.scan_path):
            cand = self.scan_path[self.scan_idx]
            pid, a, b = self._scan_key[self.scan_idx]
            self.scan_idx += 1
            known = st.contains(cand)
            f = st.evaluate(cand, op="profile_scan", tags="S")
            if not known:
                self.profile_evals += 1
                self.scan_steps += 1
            ref = self._profile.setdefault((a, b) if pid == 0 else (b, a), f)
            if abs(ref - f) > 1e-7 * max(1.0, abs(ref)):
                self.hypothesis_ok = False
            if not known:
                return

        if self.hypothesis_ok and not self.degenerate:
            self.completed_profile = True

        # Phase 2: Post-scan refinement (incumbent greedy flips, model MPC, or fresh random)
        inc = st.incumbent
        cand = self.random_unseen_flip(inc)
        if cand is not None:
            st.evaluate(cand, op="local_flip", tags="P")
            return

        # Model MPC or fresh random
        m = self.model()
        try:
            mpc = m.mpc()
        except Exception:
            mpc = None
        if mpc is not None and not st.contains(mpc):
            st.evaluate(mpc, op="mpc", tags="M", pred=m.logprob(mpc))
            return

        cand = self.fresh_random()
        st.evaluate(cand, op="fallback", tags="P")

    def extra(self) -> Dict:
        return {
            "clusters": (len(self.C1), len(self.C2)),
            "scan_steps": self.scan_steps,
            "completed_profile": self.completed_profile,
            "profile_evals": self.profile_evals,
            "baselines": self.baselines,
            "hypothesis_ok": self.hypothesis_ok,
            "degenerate": self.degenerate,
        }
