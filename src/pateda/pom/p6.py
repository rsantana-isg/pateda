"""P6 -- Walsh-MRF (Surrogate-First Energy Model).

Treats optimization as a Bayesian regression problem on the Boolean hypercube:
  1. Spin representation: maps x in {0, 1}^n to spins s in {-1, +1}^n.
  2. Order-2 Walsh expansion:
     f(x) ~ w0 + sum w_i s_i + sum_{(i,j) in E} w_ij s_i s_j.
     Fits ridge regression with Bayesian posterior variance on active pairs.
  3. Graph discovery: edges are pairs with significant interaction weight |w_ij|
     and square-mined evidence.
  4. Acquisition (Bayesian Design of Experiments):
     Evaluates candidates maximizing alpha(x) = mu(x) + lambda * sigma(x),
     where sigma^2(x) = phi(x)^T (Phi^T Phi + reg*I)^{-1} phi(x) represents
     model uncertainty.
  5. Exploitation: interleaves acquisition-maximizing candidates, model MPC,
     and targeted pair probes.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np

from .model import POMModel
from .optimizer import POMOptimizer


class P6(POMOptimizer):
    N_CAND = 64
    KMAX = 8

    def start(self) -> None:
        cfg = self.cfg
        self.x0 = self.seed_star() if cfg.seed_kind == "star" else self.seed_path()
        self._model: Optional[POMModel] = None
        self._model_key = None
        self._kmpc_cache = {}

        self.lam_acq = float(cfg.surrogate_lambda)
        self.reg = 1.0

        # Stats
        self.acq_evals = 0
        self.acq_improved = 0
        self.mpc_evals = 0
        self.mpc_improved = 0
        self.probe_evals = 0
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

    # -- surrogate regression -------------------------------------------------
    ALL_PAIRS_N = 16     # keep all couplings up to this n (spec: n <= 16)
    MAX_PAIRS_FACTOR = 3  # cap on the active pair set: MAX_PAIRS_FACTOR * n
    SURR_PROBE_N = 40    # surrogate-ranked probing needs the all-pairs ridge: only up to this n

    def _active_pairs(self) -> List[Tuple[int, int]]:
        """All couplings for n <= 16; else the confirmed square edges (|D| > tol), strongest first."""
        n = self.n
        if n <= self.ALL_PAIRS_N:
            return [(i, j) for i in range(n) for j in range(i + 1, n)]
        ranked = sorted(((ps.max_abs, ij) for ij, ps in self.store.pair_stats.items()
                         if ps.n_nonzero > 0), reverse=True)
        return sorted(ij for _, ij in ranked[: self.MAX_PAIRS_FACTOR * n])

    def _features(self, S: np.ndarray, pairs: List[Tuple[int, int]]) -> np.ndarray:
        M = S.shape[0]
        feats = [np.ones((M, 1)), S]
        if pairs:
            ii = np.fromiter((p[0] for p in pairs), dtype=int, count=len(pairs))
            jj = np.fromiter((p[1] for p in pairs), dtype=int, count=len(pairs))
            feats.append(S[:, ii] * S[:, jj])
        return np.hstack(feats)

    def _ridge(self, pairs: List[Tuple[int, int]], need_inv: bool = True):
        """Ridge fit on standardized fitness (UCB is then scale invariant); the intercept is not
        penalized.  Returns (w, inv_A, y_mean, y_std, noise_var)."""
        st = self.store
        M = st.m
        S = 2.0 * st.X[:M].astype(float) - 1.0
        y = st.F[:M].copy()
        ym, ys = float(y.mean()), float(y.std())
        ys = ys if ys > 0 else 1.0
        yz = (y - ym) / ys
        Phi = self._features(S, pairs)
        pen = np.full(Phi.shape[1], self.reg)
        pen[0] = 1e-8
        A = Phi.T @ Phi + np.diag(pen)
        if need_inv:
            inv_A = np.linalg.inv(A)   # A is SPD (ridge): ~10x cheaper than the SVD of pinv
            w = inv_A @ (Phi.T @ yz)
        else:
            inv_A = None
            w = np.linalg.solve(A, Phi.T @ yz)
        resid = yz - Phi @ w
        noise = max(float(np.mean(resid ** 2)), 0.05)
        return w, inv_A, ym, ys, noise, Phi

    def fit_surrogate(self) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
        pairs = self._active_pairs()
        w, inv_A, _, _, noise, _ = self._ridge(pairs)
        return w, noise * inv_A, pairs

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

    # -- acquisition step -----------------------------------------------------
    def acquisition_step(self) -> bool:
        st, n = self.store, self.n
        m = self.model()
        inc = st.incumbent

        try:
            w_surr, inv_A, pairs = self.fit_surrogate()
        except Exception:
            return False

        # Gather candidate pool
        cands = []
        # Model MPC and partial samples
        try:
            mpc = m.mpc()
            if mpc is not None:
                cands.append(mpc)
        except Exception:
            pass
        for _ in range(8):
            cands.append(m.partial_sample(inc, self.rng, self.cfg.k_part))
        # Single flips from incumbent
        for i in range(n):
            y = inc.copy()
            y[i] ^= 1
            cands.append(y)
        # Double flips along active couplings (the moves a quadratic model can rank)
        if pairs:
            for t in self.rng.permutation(len(pairs))[: 2 * n]:
                i, j = pairs[int(t)]
                y = inc.copy()
                y[i] ^= 1
                y[j] ^= 1
                cands.append(y)
        # Random candidates
        for _ in range(8):
            cands.append(self.rng.integers(0, 2, n))

        unseen = [c for c in cands if not st.contains(c)]
        if not unseen:
            return False

        # Evaluate surrogate acquisition: mu(x) + lambda * sigma(x)
        S_cands = 2.0 * np.asarray(unseen, dtype=float) - 1.0
        Phi_cands = self._features(S_cands, pairs)

        mu = Phi_cands @ w_surr            # standardized fitness units
        var = np.sum((Phi_cands @ inv_A) * Phi_cands, axis=1)   # inv_A already scaled by noise var
        sigma = np.sqrt(np.maximum(var, 0.0))
        acq = mu + self.lam_acq * sigma

        best_idx = int(np.argmax(acq))
        chosen = unseen[best_idx]

        prev = st.best_f
        f = st.evaluate(chosen, op="surr_acq", tags="P", pred=m.logprob(chosen))
        self.acq_evals += 1
        if f > prev:
            self.acq_improved += 1
        return True

    def _surrogate_pair(self, b: np.ndarray) -> Optional[Tuple[int, int]]:
        """Unresolved pair with the largest |w_ij| of the all-pairs ridge fit (graph discovery)."""
        st, n = self.store, self.n
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        w, _, _, _, _, _ = self._ridge(pairs, need_inv=False)
        wij = np.abs(w[1 + n:])
        for t in np.argsort(-wij, kind="stable"):
            i, j = pairs[int(t)]
            ps = st.pair_stat(i, j)
            if ps is not None and (ps.n_nonzero > 0 or ps.n_ctx >= self.cfg.maxctx):
                continue
            cost = st.unresolved_corners(b, i, j)
            if cost > 0 and st.remaining >= cost:
                return i, j
        return None

    def baseline(self) -> np.ndarray:
        """Probe baseline per ``cfg.base`` (init: x0 -- singles already known, so a square costs 1)."""
        st = self.store
        if self.cfg.base == "init":
            return self.x0
        if self.cfg.base == "inc":
            return st.incumbent
        k = max(1, st.m // 4)
        return st.top(k)[self.rng.integers(0, min(k, st.m))]

    def probe_step(self) -> bool:
        st, n = self.store, self.n
        b = self.baseline()
        if n <= self.SURR_PROBE_N and st.m > n and self.probe_evals % 2 == 0:
            try:
                ij = self._surrogate_pair(b)
            except Exception:
                ij = None
            if ij is not None:
                st.probe_pair(b, ij[0], ij[1], op="probe_surr")
                self.probe_evals += 1
                return True
        tries = 0
        while tries < self.N_CAND:
            tries += 1
            i, j = self.rng.choice(n, 2, replace=False)
            i, j = (int(i), int(j)) if i < j else (int(j), int(i))
            ps = st.pair_stat(i, j)
            if ps is not None and (ps.n_nonzero > 0 or ps.n_ctx >= self.cfg.maxctx):
                continue
            cost = st.unresolved_corners(b, i, j)
            if cost > 0 and st.remaining >= cost:
                st.probe_pair(b, i, j, op="probe")
                self.probe_evals += 1
                return True
        return False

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

        r = self.step_idx % 5
        # Interleave surrogate acquisition, MPC, and pair probing
        if r in (0, 2, 4):
            if not self.acquisition_step():
                self.mpc_step()
        elif r == 1:
            self.mpc_step()
        else:
            if not self.probe_step():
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
            "acq_evals": self.acq_evals,
            "acq_improved": self.acq_improved,
            "mpc_evals": self.mpc_evals,
            "probe_evals": self.probe_evals,
            "mpc_improved": self.mpc_improved,
        }
