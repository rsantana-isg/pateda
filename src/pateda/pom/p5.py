"""P5 -- Information-Screened Probing (Fitness-MI & Permutation Null).

Spends zero evaluations deciding which pairs to probe by screening the archive:
  1. SEED_STAR (or path); archive grows with every evaluation.
  2. AUDIT: after each batch of evaluations (~n/4), computes pairwise MI,
     variable-fitness MI, and fitness synergy S(i, j).
  3. Permutation null test: evaluates synergy under shuffled fitness to compute
     exact z-scores, filtering out spurious correlations and sampling bias.
  4. Ranked probing: probes pairs prioritizing highest synergy and MI z-scores
     to complete squares and confirm true physical dependencies.
  5. Exploitation: builds graphical model from confirmed probes and exploits
     via partial sampling around incumbent and MPC leaps.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np

from .infotools import pair_mi, synergy
from .model import POMModel
from .optimizer import POMOptimizer


class P5(POMOptimizer):
    N_CAND = 64
    KMAX = 8

    def start(self) -> None:
        cfg = self.cfg
        self.x0 = self.seed_star() if cfg.seed_kind == "star" else self.seed_path()

        self._model: Optional[POMModel] = None
        self._model_key = None
        self._kmpc_cache = {}

        # Screened pair list from audit
        self.screened_pairs: List[Tuple[int, int]] = []
        self.last_audit_m = self.store.m
        self.audit_freq = max(8, min(cfg.audit_freq, max(1, self.n // 4)))
        self.audit_count = 0

        # Operational counters
        self.screen_probes = 0
        self.sample_evals = 0
        self.mpc_evals = 0
        self.mpc_improved = 0
        self.step_idx = 0

        # Run initial audit if archive has enough points
        self.run_audit()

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

    # -- information screening audit ------------------------------------------
    def run_audit(self) -> None:
        st, n = self.store, self.n
        if st.m < 15:
            return

        self.last_audit_m = st.m
        self.audit_count += 1
        X = st.X[: st.m].astype(int)
        F = st.F[: st.m].copy()

        # 1. Compute empirical synergy and pairwise MI
        try:
            s_mat = synergy(X, F)
        except Exception:
            s_mat = np.zeros((n, n))

        _, w = st.weighted_archive(self.cfg.weight, self.cfg.beta, self.cfg.frac)
        try:
            mi_mat = pair_mi(X, w)
        except Exception:
            mi_mat = np.zeros((n, n))

        # 2. Permutation null distribution (20 shuffles for speed)
        n_perm = 20
        null_syn = np.zeros((n_perm, n, n))
        for p in range(n_perm):
            F_perm = self.rng.permutation(F)
            try:
                null_syn[p] = synergy(X, F_perm)
            except Exception:
                pass

        mu_null = null_syn.mean(axis=0)
        std_null = null_syn.std(axis=0) + 1e-6
        z_syn = (s_mat - mu_null) / std_null

        # 3. Combine synergy z-score with MI signal
        score_mat = z_syn + 0.5 * (mi_mat / (mi_mat.mean() + 1e-6))

        # Gather unconfirmed pairs and rank
        pair_scores = []
        for i in range(n):
            for j in range(i + 1, n):
                ps = st.pair_stat(i, j)
                if ps is not None and (ps.n_nonzero > 0 or ps.n_ctx >= self.cfg.maxctx):
                    continue
                pair_scores.append(((i, j), float(score_mat[i, j])))

        pair_scores.sort(key=lambda t: -t[1])
        self.screened_pairs = [p for p, _ in pair_scores]

    # -- operators ------------------------------------------------------------
    def probe_screened(self) -> bool:
        st = self.store
        b = st.incumbent

        for i, j in self.screened_pairs:
            ps = st.pair_stat(i, j)
            if ps is not None and (ps.n_nonzero > 0 or ps.n_ctx >= self.cfg.maxctx):
                continue
            cost = st.unresolved_corners(b, i, j)
            if cost > 0 and st.remaining >= cost:
                st.probe_pair(b, i, j, op="screen_probe")
                self.screen_probes += 1
                return True

        # Fallback to random unconfirmed pair if screened queue exhausted
        tries = 0
        while tries < self.N_CAND:
            tries += 1
            i, j = self.rng.choice(self.n, 2, replace=False)
            i, j = (int(i), int(j)) if i < j else (int(j), int(i))
            ps = st.pair_stat(i, j)
            if ps is not None and (ps.n_nonzero > 0 or ps.n_ctx >= self.cfg.maxctx):
                continue
            cost = st.unresolved_corners(b, i, j)
            if cost > 0 and st.remaining >= cost:
                st.probe_pair(b, i, j, op="screen_probe")
                self.screen_probes += 1
                return True

        return False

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
                self.sample_evals += 1
                return
        cand = self.random_unseen_flip(inc)
        if cand is None:
            cand = self.fresh_random()
        st.evaluate(cand, op="sample", tags="P", pred=m.logprob(cand))
        self.sample_evals += 1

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

    # -- step execution -------------------------------------------------------
    def step(self) -> None:
        self.step_idx += 1
        st = self.store
        m_before = st.m

        # Check periodic audit trigger
        if st.m - self.last_audit_m >= self.audit_freq:
            self.run_audit()

        # Ratio schedule: 4 probe : 2 sample : 1 mpc
        r = self.step_idx % 7
        if r in (0, 2, 4, 6):
            if not self.probe_screened():
                self.sample_step()
        elif r in (1, 3):
            self.sample_step()
        else:
            self.mpc_step()

        # Fallback guarantee
        if st.m == m_before:
            cand = self.random_unseen_flip(st.incumbent)
            if cand is None:
                cand = self.fresh_random()
            m = self.model()
            st.evaluate(cand, op="fallback", tags="P", pred=m.logprob(cand))

    def extra(self) -> Dict:
        return {
            "audits": self.audit_count,
            "screen_probes": self.screen_probes,
            "sample_evals": self.sample_evals,
            "mpc_evals": self.mpc_evals,
            "mpc_improved": self.mpc_improved,
        }
