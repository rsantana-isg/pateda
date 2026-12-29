"""P3 -- Path-Drift and Additivity Bisection (Group Testing).

Detects interactions in groups and localizes them via bisection:
  1. Star + Path seed: evaluates x0, its n star neighbours, and an n-step cumulative
     path sharing x0 (2n + 1 evaluations total).
  2. Path drift analysis: for step t, drift = (f(x_t) - f(x_{t-1})) - delta_{pi_t}.
     Nonzero drift flags pi_t as interacting with prefix S_{t-1}.
  3. Bisection: recursively bisects candidate groups by evaluating subset flips
     around x0, localizing interacting pairs in O(m log n) evaluations.
  4. Additivity jump test: evaluates x0 xor P+ where P+ = {i : delta_i > 0}.
  5. Exploitation: fits POMModel on confirmed edges and runs MPC / partial sampling.
"""
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .model import POMModel
from .optimizer import POMOptimizer


class P3(POMOptimizer):
    KMAX = 8

    def start(self) -> None:
        cfg = self.cfg
        st = self.store

        # Seeding: Star + Path sharing x0
        self.x0, self.perm, self.path_states = self.seed_both()

        # Extract delta_i at x0
        f0 = st.get(self.x0)
        assert f0 is not None
        self.f0 = f0
        self.delta = np.zeros(self.n, dtype=float)
        for i in range(self.n):
            y = self.x0.copy()
            y[i] ^= 1
            fy = st.get(y)
            self.delta[i] = (fy - f0) if fy is not None else 0.0

        # Calculate path drifts and populate bisection queue
        self.bisection_queue: List[Tuple[int, List[int], float]] = []  # (target, group, drift)
        prefix: List[int] = []
        for t in range(1, len(self.path_states)):
            pi_t = int(self.perm[t - 1])
            f_prev = st.get(self.path_states[t - 1])
            f_cur = st.get(self.path_states[t])
            if f_prev is not None and f_cur is not None:
                g_t = f_cur - f_prev
                drift = g_t - self.delta[pi_t]
                if abs(drift) > 1e-6 and prefix:
                    self.bisection_queue.append((pi_t, list(prefix), drift))
            prefix.append(pi_t)

        # Additivity jump test on positive main effects
        self.jump_tested = False
        pos_vars = [i for i in range(self.n) if self.delta[i] > 1e-6]
        if len(pos_vars) >= 2 and st.remaining >= 1:
            jump = self.x0.copy()
            for i in pos_vars:
                jump[i] ^= 1
            if not st.contains(jump):
                st.evaluate(jump, op="add_jump", tags="SX")
                self.jump_tested = True

        # Model & operational state
        self._model: Optional[POMModel] = None
        self._model_key = None
        self._kmpc_cache = {}
        self.bisect_evals = 0
        self.mpc_evals = 0
        self.mpc_improved = 0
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

    # -- bisection operator ---------------------------------------------------
    def bisect_step(self) -> bool:
        if not self.bisection_queue:
            return False
        st = self.store
        target, group, drift = self.bisection_queue.pop(0)

        # Small group (<= 3): enumerate every member against the target at x0
        if len(group) <= 3:
            spent = False
            remaining = drift
            for u in group:
                pair = (min(u, target), max(u, target))
                cost = st.unresolved_corners(self.x0, u, target)
                if cost > 0 and st.remaining < cost:
                    break
                before = st.m
                d_u = st.probe_pair(self.x0, pair[0], pair[1], op="bisect_pair")
                self.bisect_evals += st.m - before
                spent = spent or st.m > before
                remaining -= d_u
                if abs(remaining) <= 1e-6:
                    break
            return spent

        # Bisect group into A and B
        mid = len(group) // 2
        grp_A = group[:mid]
        grp_B = group[mid:]

        xA = self.x0.copy()
        for u in grp_A:
            xA[u] ^= 1

        xA_target = xA.copy()
        xA_target[target] ^= 1

        # Evaluate missing configurations to measure drift in context A
        fA = st.get(xA)
        if fA is None:
            if st.remaining < 1:
                return False
            fA = st.evaluate(xA, op="bisect_ctx", tags="S")
            self.bisect_evals += 1

        fA_target = st.get(xA_target)
        if fA_target is None:
            if st.remaining < 1:
                return False
            fA_target = st.evaluate(xA_target, op="bisect_ctx", tags="S")
            self.bisect_evals += 1

        delta_A = fA_target - fA
        drift_A = delta_A - self.delta[target]

        if abs(drift_A) > 1e-6:
            self.bisection_queue.append((target, grp_A, drift_A))
        if abs(drift - drift_A) > 1e-6:
            self.bisection_queue.append((target, grp_B, drift - drift_A))

        return True

    # -- step execution -------------------------------------------------------
    def step(self) -> None:
        self.step_idx += 1
        m_before = self.store.m

        # Prioritize bisection when interactions are queued
        if self.bisection_queue and (self.step_idx % 3 != 0):
            if self.bisect_step():
                return

        # Otherwise exploit model MPC and partial sampling
        r = self.step_idx % 3
        if r == 0:
            self.mpc_step()
        elif r == 1:
            self.sample_step()
        else:
            if not self.bisect_step():
                self.mpc_step()

        # Fallback guarantee
        if self.store.m == m_before:
            cand = self.random_unseen_flip(self.store.incumbent)
            if cand is None:
                cand = self.fresh_random()
            m = self.model()
            self.store.evaluate(cand, op="fallback", tags="P", pred=m.logprob(cand))

    def mpc_step(self) -> None:
        st = self.store
        m = self.model()
        try:
            x = m.mpc()
        except Exception:
            x = None
        mpc0 = x
        if x is None or st.contains(x):
            x = self._kmpc_unseen(m, mpc0)
        if x is None and mpc0 is not None:
            for _ in range(8):
                x = self._unseen([m.partial_sample(mpc0, self.rng, 1)])
                if x is not None:
                    break
        if x is None:
            x = self.random_unseen_flip(st.incumbent)
        if x is None:
            x = self.fresh_random()

        prev = st.best_f
        f = st.evaluate(x, op="mpc", tags="M", pred=m.logprob(x))
        self.mpc_evals += 1
        if f > prev:
            self.mpc_improved += 1

    def sample_step(self) -> None:
        st = self.store
        m = self.model()
        inc = st.incumbent
        for _ in range(8):
            if self.cfg.sampler == "full":
                cand = m.sample(self.rng, 1)[0]
            else:
                cand = m.partial_sample(inc, self.rng, self.cfg.k_part)
            if not st.contains(cand):
                st.evaluate(cand, op="sample", tags="P", pred=m.logprob(cand))
                return
        cand = self.random_unseen_flip(inc)
        if cand is None:
            cand = self.fresh_random()
        st.evaluate(cand, op="sample", tags="P", pred=m.logprob(cand))

    def extra(self) -> Dict:
        return {
            "bisect_evals": self.bisect_evals,
            "queued_groups": len(self.bisection_queue),
            "jump_tested": self.jump_tested,
            "mpc_evals": self.mpc_evals,
            "mpc_improved": self.mpc_improved,
        }
