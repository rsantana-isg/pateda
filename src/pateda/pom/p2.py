"""P2 -- Posterior-MPC: Bayesian-Optimization Flavour of POM.

Maintains Dirichlet / Beta posteriors over conditional probability tables and
balances exploitation with Bayesian exploration:
  - Thompson-MPC: draws a Dirichlet sample of the conditional tables, evaluates its MPC.
  - UCB-MPC: evaluates the MPC of an optimistic model (mean + c * posterior std).
  - Structural acquisition: evaluates pair probes prioritized by
    a(i, j) = q_ij * (1 - q_ij) * sensitivity_ij / cost,
    where sensitivity_ij is maximized for pairs inside the difference set
    D = MPC xor x* (variables that the model wants to flip).
"""
from typing import Dict, List, Optional, Tuple

import numpy as np

from pateda.core.models import FactorizedModel

from .infotools import synergy
from .model import POMModel
from .optimizer import POMOptimizer


class P2(POMOptimizer):
    N_CAND = 64
    KMAX = 8

    def start(self) -> None:
        cfg = self.cfg
        self.x0 = self.seed_star() if cfg.seed_kind == "star" else self.seed_path()
        self._model: Optional[POMModel] = None
        self._model_key = None
        self._kmpc_cache = {}
        self.syn_cache = None

        # Bayes parameters
        self.bayes_mode = cfg.bayes_mode  # 'thompson' or 'ucb'
        self.c_ucb_base = float(cfg.c_ucb)

        # Operational counters
        self.spent = {"probe": 0, "bayes_mpc": 0, "mean_mpc": 0, "sample": 0}
        self.thompson_evals = 0
        self.ucb_evals = 0
        self.probe_evals = 0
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

    @staticmethod
    def _ucb_model(base: POMModel, c: float) -> POMModel:
        return base.optimistic_model(c)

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

    def _get_mpc_candidate(self, m: POMModel) -> Optional[np.ndarray]:
        try:
            x = m.mpc()
        except Exception:
            x = None
        mpc0 = x
        if x is None or self.store.contains(x):
            x = self._kmpc_unseen(m, mpc0)
        if x is None and mpc0 is not None:
            for _ in range(8):
                x = self._unseen([m.partial_sample(mpc0, self.rng, 1)])
                if x is not None:
                    break
        return x

    # -- structural acquisition -----------------------------------------------
    def structural_probe(self) -> bool:
        st, n = self.store, self.n
        b = st.incumbent
        m = self.model()

        # Determine difference set D = MPC xor x*
        try:
            mpc = m.mpc()
            diff_set = set(np.where(mpc != b)[0])
        except Exception:
            diff_set = set()

        # Gather eligible candidate pairs
        cands = []
        costs = []
        tries = 0
        while len(cands) < self.N_CAND and tries < 6 * self.N_CAND:
            tries += 1
            i, j = self.rng.choice(n, 2, replace=False)
            i, j = (int(i), int(j)) if i < j else (int(j), int(i))
            ps = st.pair_stat(i, j)
            if ps is not None and (ps.n_nonzero > 0 or ps.n_ctx >= self.cfg.maxctx):
                continue
            c = st.unresolved_corners(b, i, j)
            if c == 0:
                continue
            cands.append((i, j))
            costs.append(c)

        if not cands:
            return False

        # Calculate acquisition for candidate pairs
        # q_ij (probability of interaction) from synergy or default 0.5
        acqs = np.zeros(len(cands))
        s_mat = None
        if st.m >= 20:
            if self.syn_cache is None or self.syn_cache[0] != st.m // 10:
                try:
                    s_mat = synergy(st.X[: st.m].astype(int), st.F[: st.m])
                    self.syn_cache = (st.m // 10, s_mat)
                except Exception:
                    pass
            elif self.syn_cache is not None:
                s_mat = self.syn_cache[1]

        for idx, (i, j) in enumerate(cands):
            if s_mat is not None:
                syn_val = float(max(0.0, s_mat[i, j]))
                q_ij = np.clip(syn_val / (syn_val + 0.1), 0.1, 0.9)
            else:
                q_ij = 0.5

            uncertainty = q_ij * (1.0 - q_ij)
            if i in diff_set and j in diff_set:
                sens = 1.0
            elif i in diff_set or j in diff_set:
                sens = 0.5
            else:
                sens = 0.1

            acqs[idx] = (uncertainty * sens) / float(costs[idx])

        # Pick best acquisition pair
        best_idx = int(np.argmax(acqs))
        pair = cands[best_idx]
        st.probe_pair(b, pair[0], pair[1], op="bayes_probe")
        self.probe_evals += 1
        return True

    # -- step execution -------------------------------------------------------
    def step(self) -> None:
        self.step_idx += 1
        m_before = self.store.m
        r = self.step_idx % 6

        # Ratio schedule:
        # r in (0, 2, 4): Structural probe
        # r in (1, 5): Bayesian exploration MPC (Thompson or UCB)
        # r == 3: Exploitation MPC of posterior mean
        if r in (0, 2, 4):
            if not self.structural_probe():
                self.bayes_mpc_step()
        elif r in (1, 5):
            self.bayes_mpc_step()
        else:
            self.mean_mpc_step()

        # Fallback guarantee
        if self.store.m == m_before:
            cand = self.random_unseen_flip(self.store.incumbent)
            if cand is None:
                cand = self.fresh_random()
            m = self.model()
            self.store.evaluate(cand, op="fallback", tags="P", pred=m.logprob(cand))

    def bayes_mpc_step(self) -> None:
        st = self.store
        base_m = self.model()

        if self.bayes_mode == "thompson":
            m_eval = base_m.sample_posterior(self.rng)
            op_name = "thompson_mpc"
            self.thompson_evals += 1
        else:  # UCB
            c_annealed = self.c_ucb_base * max(0.1, 1.0 - (st.m / max(1, st.cap)))
            m_eval = base_m.optimistic_model(c_annealed)
            op_name = "ucb_mpc"
            self.ucb_evals += 1

        cand = self._get_mpc_candidate(m_eval)
        if cand is None:
            cand = self._get_mpc_candidate(base_m)
        if cand is None:
            cand = self.random_unseen_flip(st.incumbent)
        if cand is None:
            cand = self.fresh_random()

        prev = st.best_f
        f = st.evaluate(cand, op=op_name, tags="M", pred=base_m.logprob(cand))
        self.mpc_evals += 1
        if f > prev:
            self.mpc_improved += 1

    def mean_mpc_step(self) -> None:
        st = self.store
        m = self.model()
        cand = self._get_mpc_candidate(m)
        if cand is None:
            cand = self.random_unseen_flip(st.incumbent)
        if cand is None:
            cand = self.fresh_random()

        prev = st.best_f
        f = st.evaluate(cand, op="mean_mpc", tags="M", pred=m.logprob(cand))
        self.mpc_evals += 1
        if f > prev:
            self.mpc_improved += 1

    def extra(self) -> Dict:
        return {
            "bayes_mode": self.bayes_mode,
            "thompson_evals": self.thompson_evals,
            "ucb_evals": self.ucb_evals,
            "probe_evals": self.probe_evals,
            "mpc_evals": self.mpc_evals,
            "mpc_improved": self.mpc_improved,
        }
