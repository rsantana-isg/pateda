"""P4 -- Mined Hill Climbing (Hill Climbing with Automatic Interaction Readout).

A hill climber whose every evaluation is automatically mined for structure:
  1. SEED_STAR; incumbent x*.
  2. HCSTEP: evaluates neighbours of x* in descending model-predicted gain.
     First improvement is accepted immediately.
  3. Mined interaction readout: moves along the cube close squares with earlier
     stars and neighbours; pairwise interaction coefficients D_ij are computed
     for free by EvalStore's square mining without extra evaluations.
  4. Local optimum escape: when all neighbours of x* are exhausted or non-improving,
     escapes via model MPC leap, deceptive pair probe (flipping two neutral variables),
     or fresh exploration.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np

from .model import POMModel
from .optimizer import POMOptimizer


class P4(POMOptimizer):
    KMAX = 8

    def start(self) -> None:
        cfg = self.cfg
        st = self.store
        self.x0 = self.seed_star() if cfg.seed_kind == "star" else self.seed_path()

        # Initial single-flip effects from star
        f0 = st.get(self.x0)
        assert f0 is not None
        self.delta0 = np.zeros(self.n, dtype=float)
        for i in range(self.n):
            y = self.x0.copy()
            y[i] ^= 1
            fy = st.get(y)
            self.delta0[i] = (fy - f0) if fy is not None else 0.0

        self._model: Optional[POMModel] = None
        self._model_key = None
        self._kmpc_cache = {}

        # Stats
        self.hc_moves = 0
        self.hc_evals = 0
        self.mpc_escapes = 0
        self.deceptive_probes = 0
        self.mpc_improved = 0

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

    # -- predicted gains ------------------------------------------------------
    def predicted_neighbour_order(self) -> np.ndarray:
        st, n = self.store, self.n
        inc = st.incumbent
        m = self.model()

        # Compute predicted gains for all n single flips
        gains = np.zeros(n, dtype=float)
        lp_inc = m.logprob(inc)
        has_edges = len(st.edges()) > 0

        for i in range(n):
            y = inc.copy()
            y[i] ^= 1
            if st.contains(y):
                gains[i] = -float("inf")
            elif has_edges:
                gains[i] = m.logprob(y) - lp_inc
            else:
                # star delta measured at x0; flipping a bit already flipped w.r.t. x0 reverses its sign
                gains[i] = self.delta0[i] if inc[i] == self.x0[i] else -self.delta0[i]

        return np.argsort(-gains)

    # -- step execution -------------------------------------------------------
    def step(self) -> None:
        st = self.store
        m_before = st.m
        inc = st.incumbent
        best_before = st.best_f
        m = self.model()

        # 1. Try HC step in descending predicted order
        order = self.predicted_neighbour_order()
        for idx in order:
            y = inc.copy()
            y[idx] ^= 1
            if not st.contains(y):
                self.hc_evals += 1
                f = st.evaluate(y, op="hcstep", tags="X", pred=m.logprob(y))
                if f > best_before:
                    self.hc_moves += 1
                    return
                # If first candidate didn't improve, check budget
                if st.remaining < 1:
                    return

        # 2. Local optimum reached: try MPC escape leap
        cand = None
        try:
            cand = m.mpc()
        except Exception:
            cand = None
        mpc0 = cand
        if cand is None or st.contains(cand):
            cand = self._kmpc_unseen(m, mpc0)
        if cand is not None:
            self.mpc_escapes += 1
            f = st.evaluate(cand, op="mpc_escape", tags="M", pred=m.logprob(cand))
            if f > best_before:
                self.mpc_improved += 1
            return

        # 3. Try deceptive pair probe (flip two neutral variables)
        neutral_order = [int(v) for v in np.argsort(np.abs(self.delta0), kind="stable")]
        for a in range(len(neutral_order)):
            for b in range(a + 1, len(neutral_order)):
                i, j = neutral_order[a], neutral_order[b]
                y = inc.copy()
                y[i] ^= 1
                y[j] ^= 1
                if not st.contains(y):
                    self.deceptive_probes += 1
                    st.evaluate(y, op="deceptive_pair", tags="SX", pred=m.logprob(y))
                    return

        # 4. Fallback guarantee: fresh random or unseen single flip
        if st.m == m_before:
            cand = self.random_unseen_flip(inc)
            if cand is None:
                cand = self.fresh_random()
            st.evaluate(cand, op="fallback", tags="P", pred=m.logprob(cand))

    def extra(self) -> Dict:
        return {
            "hc_moves": self.hc_moves,
            "hc_evals": self.hc_evals,
            "mpc_escapes": self.mpc_escapes,
            "deceptive_probes": self.deceptive_probes,
            "mpc_improved": self.mpc_improved,
        }
