"""P9 -- Operator Bandit Controller with Prequential Model-Accuracy Gauge.

Learns the operator schedule online instead of using a fixed ratio.
Arms:
  - probe_rand: pairwise probe with random pair selection
  - probe_sens: pairwise probe with sensitivity weighting
  - probe_syn:  pairwise probe with fitness synergy weighting
  - probe_loc:  pairwise probe with clique-closure / locality weighting
  - sample:     draw from model (full or partial around incumbent)
  - mpc:        evaluate model's most probable configuration (or k-MPC)
  - hcstep:     model-guided 1-flip hill climbing step from incumbent

The bandit (EXP3) balances exploration and exploitation, modulated by the
prequential model accuracy gauge (Spearman rho between predicted log-prob
and observed fitness). When rho is high, exploit arms (mpc, sample, hcstep)
are boosted; when rho is low or model is uncertain, structure-learning
probe arms receive greater probability.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np

from .infotools import synergy
from .model import POMModel
from .optimizer import POMOptimizer


class P9(POMOptimizer):
    ARMS = [
        "probe_rand",
        "probe_sens",
        "probe_syn",
        "probe_loc",
        "sample",
        "mpc",
        "hcstep",
    ]
    N_CAND = 64
    KMAX = 8
    REWARD_PER_EVAL = True

    def start(self) -> None:
        cfg = self.cfg
        self.x0 = self.seed_star() if cfg.seed_kind == "star" else self.seed_path()
        self._model: Optional[POMModel] = None
        self._model_key = None
        self.n_edges_seen = len(self.store.edges())
        self.syn_cache = None
        self._kmpc_cache = {}

        # Bandit state
        self.K = len(self.ARMS)
        self.arm_indices = {a: i for i, a in enumerate(self.ARMS)}
        self.weights = np.ones(self.K, dtype=float)
        self.arm_pulls = {a: 0 for a in self.ARMS}
        self.arm_evals = {a: 0 for a in self.ARMS}
        self.arm_rewards = {a: 0.0 for a in self.ARMS}

        self.gamma = float(cfg.gamma)
        self.eta = 0.2
        self.rho_thresh = float(cfg.rho_thresh)

        # Track MPC improvement
        self.mpc_evals = 0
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

    # -- bandit distribution with gauge modulation ----------------------------
    def arm_probabilities(self) -> np.ndarray:
        # Base EXP3 distribution
        w_sum = self.weights.sum()
        if w_sum <= 0 or not np.isfinite(w_sum):
            self.weights = np.ones(self.K, dtype=float)
            w_sum = float(self.K)
        p = (1.0 - self.gamma) * (self.weights / w_sum) + (self.gamma / self.K)

        # Gauge modulation
        rho = self.store.ledger.prequential_rho()
        exploit_idx = [self.arm_indices[a] for a in ("mpc", "sample", "hcstep")]
        explore_idx = [self.arm_indices[a] for a in ("probe_rand", "probe_sens", "probe_syn", "probe_loc")]

        if rho is not None:
            if rho >= self.rho_thresh:
                # Model is predictive -> boost exploit arms
                boost = 1.0 + min(1.0, max(0.0, rho))
                p[exploit_idx] *= boost
            else:
                # Model is uncertain/noisy -> boost structure discovery arms
                boost = 1.0 + max(0.0, 1.0 - max(0.0, rho))
                p[explore_idx] *= boost

        p_sum = p.sum()
        return p / p_sum if p_sum > 0 else np.full(self.K, 1.0 / self.K)

    # -- main step ------------------------------------------------------------
    def step(self) -> None:
        p = self.arm_probabilities()

        m_before = self.store.m
        best_before = self.store.best_f
        edges_before = len(self.store.edges())

        # Draw an arm; an arm that cannot act (all pairs resolved, no unseen 1-flip, ...) is
        # masked and another one is drawn, so a fallback evaluation is never credited to it.
        failed: List[int] = []
        arm_idx, q = -1, p
        while len(failed) < self.K:
            q = p.copy()
            q[failed] = 0.0
            q = q / q.sum()
            arm_idx = int(self.rng.choice(self.K, p=q))
            if self.execute_arm(self.ARMS[arm_idx]) and self.store.m > m_before:
                break
            failed.append(arm_idx)
        else:
            self.fallback_step()
            return
        arm = self.ARMS[arm_idx]
        p = q

        evals_spent = self.store.m - m_before
        delta_f = max(0.0, self.store.best_f - best_before)
        new_edges = len(self.store.edges()) - edges_before

        # Calculate reward
        tags_new = self.store.ledger.tags[m_before:self.store.m]
        share_multi = sum(len(t) >= 2 for t in tags_new) / max(1, len(tags_new))

        # Reward components: incumbent improvement, new structure, multi-purpose tags
        r_imp = 1.0 if delta_f > 0 else 0.0
        r_str = min(1.0, float(new_edges))
        r_mul = share_multi
        # per-evaluation reward (a pair probe pays up to 3 evaluations, the other arms 1)
        reward = (0.5 * r_imp + 0.3 * r_str + 0.2 * r_mul) / (max(1, evals_spent) if self.REWARD_PER_EVAL else 1)

        # EXP3 update with importance weight
        p_chosen = max(1e-6, float(p[arm_idx]))
        r_hat = min(reward / p_chosen, 5.0)
        self.weights[arm_idx] *= np.exp(self.eta * r_hat / self.K)

        # Update arm statistics
        self.arm_pulls[arm] += 1
        self.arm_evals[arm] += evals_spent
        self.arm_rewards[arm] += reward

    def execute_arm(self, arm: str) -> bool:
        if arm == "probe_rand":
            return self.probe_op("rand")
        elif arm == "probe_sens":
            return self.probe_op("sens")
        elif arm == "probe_syn":
            return self.probe_op("syn")
        elif arm == "probe_loc":
            return self.probe_op("loc")
        elif arm == "sample":
            self.sample_op()
            return True
        elif arm == "mpc":
            self.mpc_op()
            return True
        elif arm == "hcstep":
            return self.hcstep_op()
        return False

    def fallback_step(self) -> None:
        cand = self.random_unseen_flip(self.store.incumbent)
        if cand is None:
            cand = self.fresh_random()
        m = self.model()
        self.store.evaluate(cand, op="fallback", tags="P", pred=m.logprob(cand))

    # -- probe operator -------------------------------------------------------
    def baseline(self) -> np.ndarray:
        st = self.store
        if self.cfg.base == "init":
            return self.x0
        if self.cfg.base == "inc":
            return st.incumbent
        k = max(1, st.m // 4)
        return st.top(k)[self.rng.integers(0, min(k, st.m))]

    def _pair_weights(self, cands: np.ndarray, b: np.ndarray, pol: str) -> np.ndarray:
        st, n = self.store, self.n
        if pol == "rand":
            return np.ones(len(cands))
        if pol == "sens":
            d = np.zeros(n)
            fb = st.get(b)
            for i in range(n):
                y = b.copy()
                y[i] ^= 1
                fy = st.get(y)
                d[i] = abs(fy - fb) if fy is not None else 0.0
            d = d + 0.1 * (d.mean() + 1e-9)
            return d[cands[:, 0]] * d[cands[:, 1]]
        if pol == "syn":
            if st.m < 20:
                return np.ones(len(cands))
            if self.syn_cache is None or self.syn_cache[0] != st.m // 10:
                self.syn_cache = (st.m // 10, synergy(st.X[: st.m].astype(int), st.F[: st.m]))
            s = self.syn_cache[1]
            v = np.maximum(s[cands[:, 0], cands[:, 1]], 0.0)
            return v + 0.05 * (v.mean() + 1e-9)
        # loc: closure of confirmed edges
        adj = [set() for _ in range(n)]
        for i, j, _ in st.edges():
            adj[i].add(j)
            adj[j].add(i)
        cn = np.array([len(adj[i] & adj[j]) + (2 if j in adj[i] else 0) +
                       0.5 * (len(adj[i]) > 0) + 0.5 * (len(adj[j]) > 0) for i, j in cands], dtype=float)
        return cn + 0.2

    def choose_pair(self, b: np.ndarray, pol: str) -> Optional[Tuple[int, int]]:
        st, n, cfg = self.store, self.n, self.cfg
        all_pairs = n * (n - 1) // 2
        cands, costs = [], []
        tries = 0
        while len(cands) < self.N_CAND and tries < 6 * self.N_CAND:
            tries += 1
            i, j = self.rng.choice(n, 2, replace=False)
            i, j = (int(i), int(j)) if i < j else (int(j), int(i))
            ps = st.pair_stat(i, j)
            if ps is not None and (ps.n_nonzero > 0 or ps.n_ctx >= cfg.maxctx):
                continue
            c = st.unresolved_corners(b, i, j)
            if c == 0:
                continue
            cands.append((i, j))
            costs.append(c)
            if len(cands) >= all_pairs:
                break
        if not cands:
            return None
        cands_a = np.array(cands)
        w = self._pair_weights(cands_a, b, pol) / np.array(costs, dtype=float)
        if pol == "rand":
            m = min(costs)
            idx = [t for t, c in enumerate(costs) if c == m]
            return cands[int(self.rng.choice(idx))]
        w = np.maximum(w, 1e-12)
        return cands[int(self.rng.choice(len(cands), p=w / w.sum()))]

    def probe_op(self, pol: str) -> bool:
        b = self.baseline()
        if not self.store.contains(b):
            b = self.x0
        pair = self.choose_pair(b, pol)
        if pair is None and self.cfg.base != "inc":
            b = self.store.incumbent
            pair = self.choose_pair(b, pol)
        if pair is None:
            return False
        self.store.probe_pair(b, pair[0], pair[1], op=f"probe_{pol}")
        return True

    # -- model candidates -----------------------------------------------------
    def _unseen(self, cands) -> Optional[np.ndarray]:
        for c in cands:
            if not self.store.contains(c):
                return np.asarray(c, dtype=int)
        return None

    def sample_op(self) -> None:
        st, cfg = self.store, self.cfg
        m = self.model()
        x = None
        for _ in range(4):
            if cfg.sampler == "full":
                cands = m.sample(self.rng, 8)
            else:
                inc = st.incumbent
                cands = [m.partial_sample(inc, self.rng, cfg.k_part) for _ in range(8)]
            x = self._unseen(cands)
            if x is not None:
                break
        if x is None:
            x = self.random_unseen_flip(st.incumbent)
        if x is None:
            x = self.fresh_random()
        st.evaluate(x, op="sample", tags="P", pred=m.logprob(x))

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

    def mpc_op(self) -> None:
        st = self.store
        m = self.model()
        x = None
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

    # -- model-guided hill-climbing step --------------------------------------
    def hcstep_op(self) -> bool:
        st, n = self.store, self.n
        inc = st.incumbent
        m = self.model()
        base_lp = m.logprob(inc)

        # Rank unevaluated 1-flips by model-predicted logprob gain
        cands = []
        for i in range(n):
            y = inc.copy()
            y[i] ^= 1
            if not st.contains(y):
                pred_gain = m.logprob(y) - base_lp
                cands.append((pred_gain, y))

        if not cands:
            return False

        # Sort descending by predicted gain, evaluate top candidate
        cands.sort(key=lambda item: item[0], reverse=True)
        chosen = cands[0][1]
        st.evaluate(chosen, op="hcstep", tags="X", pred=m.logprob(chosen))
        return True

    # -- diagnostic output ----------------------------------------------------
    def extra(self) -> Dict:
        rates = {
            a: (self.arm_rewards[a] / max(1, self.arm_evals[a]))
            for a in self.ARMS
        }
        best_a = max(self.ARMS, key=lambda a: rates[a])
        ranked = sorted(self.ARMS, key=lambda a: rates[a], reverse=True)
        return {
            "arm_pulls": self.arm_pulls.copy(),
            "arm_evals": self.arm_evals.copy(),
            "arm_rewards": {a: round(r, 3) for a, r in self.arm_rewards.items()},
            "arm_weights": {a: round(float(w), 4) for a, w in zip(self.ARMS, self.weights)},
            "best_arm": best_a,
            "arm_ranking": ranked,
            "mpc_evals": self.mpc_evals,
            "mpc_improved": self.mpc_improved,
        }
