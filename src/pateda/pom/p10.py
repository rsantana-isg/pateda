"""P10 -- Model Committee with Prequential Racing.

Maintains multiple graphical model hypotheses simultaneously:
  - Model 0 (univariate): independent marginals (empty structure)
  - Model 1 (sparse_tree): Chow-Liu / MST spanning tree from confirmed edges or MI (max_parents=1)
  - Model 2 (confirmed_dag): empirical probe-confirmed square edges (max_parents=cfg.max_parents)
  - Model 3 (dense_synergy): synergy/MI-enriched structure with alternative smoothing

Each step, evaluates models prequentially on observed solutions:
  - Cumulative score: S_c <- discount * S_c + log p_c(x)
  - Softmax weighting: w_c = exp(S_c / tau) / sum(exp(S_k / tau))
  - Top models (leader and runner-up) are tracked.

Next evaluation policy:
  1. Leader MPC: MPC of the winning model if unseen in archive.
  2. Runner-up MPC: MPC of the runner-up if leader MPC is already in archive.
  3. Disagreement probe:
     - Pair disagreement: probe a pair (i, j) where top two models disagree on edge presence (tag S).
     - Configuration disagreement: candidate maximizing |log p_1(x) - log p_2(x)| (tag M/S).
  4. Mixture sample: draw candidate from committee mixture according to model weights (tag P).
  5. Retirement / Refresh: periodically replace the lowest-scoring model with a newly parameterized scaffold.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np

from .infotools import pair_mi, synergy
from .model import POMModel
from .optimizer import POMOptimizer


class P10(POMOptimizer):
    N_CAND = 64
    KMAX = 8
    N_MODELS = 4

    def start(self) -> None:
        cfg = self.cfg
        self.x0 = self.seed_star() if cfg.seed_kind == "star" else self.seed_path()
        self.models: List[Optional[POMModel]] = [None] * self.N_MODELS
        self.model_names = ["univariate", "sparse_tree", "confirmed_dag", "dense_synergy"]
        self.model_keys = [None] * self.N_MODELS

        # Prequential racing state
        self.scores = np.zeros(self.N_MODELS, dtype=float)
        self.weights = np.full(self.N_MODELS, 1.0 / self.N_MODELS, dtype=float)
        self.discount = 0.95
        self.tau = 1.0
        self.last_scored_idx = 0

        # Stats
        self.mpc_evals = 0
        self.mpc_improved = 0
        self.disagree_evals = 0
        self.mix_evals = 0
        self.probe_evals = 0
        self.leader_history = []
        self._kmpc_cache = {}

        # Retirement cycle counter; per-model smoothing variants used when a model is replaced
        self.refresh_counter = 0
        self.n_fallthrough = 0
        self.alphas = [cfg.alpha, cfg.alpha, cfg.alpha, 0.2]
        self.n_retired = [0] * self.N_MODELS
        self._mi_cache = None
        self._syn_cache = None

        # Fit the committee on the seed data.  The seed points are NOT scored (they would be
        # scored by models fitted on them, which is not prequential).
        self.update_models()
        self.last_scored_idx = self.store.m

    # -- model fitting & committee management --------------------------------
    def _mi(self, X, w):
        st = self.store
        if self._mi_cache is None or self._mi_cache[0] != st.m // 10:
            self._mi_cache = (st.m // 10, pair_mi(X, w))
        return self._mi_cache[1]

    def _syn(self):
        st = self.store
        if self._syn_cache is None or self._syn_cache[0] != st.m // 10:
            self._syn_cache = (st.m // 10, synergy(st.X[: st.m].astype(int), st.F[: st.m]))
        return self._syn_cache[1]

    def update_models(self) -> None:
        st, cfg, n = self.store, self.cfg, self.n
        edges = st.edges()
        X, w = st.weighted_archive(cfg.weight, cfg.beta, cfg.frac)

        # 0: Univariate (0 edges)
        key0 = (st.m, 0, self.alphas[0])
        if self.models[0] is None or self.model_keys[0] != key0:
            self.models[0] = POMModel.fit(n, [], X, w, max_parents=1, alpha=self.alphas[0])
            self.model_keys[0] = key0

        # 1: Sparse tree (max_parents=1, top edges)
        key1 = (st.m, len(edges), "tree", self.alphas[1])
        if self.models[1] is None or self.model_keys[1] != key1:
            if edges:
                tree_edges = sorted(edges, key=lambda e: -abs(e[2]))[:max(1, n - 1)]
            elif st.m >= 10:
                mi = self._mi(X, w)
                iu = np.triu_indices(n, 1)
                sel = mi[iu] > 1e-4
                mi_edges = [(int(i), int(j), float(v)) for i, j, v in zip(iu[0][sel], iu[1][sel], mi[iu][sel])]
                tree_edges = sorted(mi_edges, key=lambda e: -e[2])[:max(1, n - 1)]
            else:
                tree_edges = []
            self.models[1] = POMModel.fit(n, tree_edges, X, w, max_parents=1, alpha=self.alphas[1])
            self.model_keys[1] = key1

        # 2: Confirmed DAG (all confirmed square edges)
        key2 = (st.m, len(edges), "dag", self.alphas[2])
        if self.models[2] is None or self.model_keys[2] != key2:
            self.models[2] = POMModel.fit(n, edges, X, w, max_parents=cfg.max_parents, alpha=self.alphas[2])
            self.model_keys[2] = key2

        # 3: Dense synergy / alternative scaffold
        key3 = (st.m, len(edges), "syn", self.alphas[3])
        if self.models[3] is None or self.model_keys[3] != key3:
            known = {(i, j) for i, j, _ in edges}
            syn_edges = list(edges)
            if st.m >= 20:
                try:
                    s_mat = self._syn()
                    iu = np.triu_indices(n, 1)
                    sel = s_mat[iu] > 0.05
                    for i, j, v in zip(iu[0][sel], iu[1][sel], s_mat[iu][sel]):
                        if (int(i), int(j)) not in known:
                            syn_edges.append((int(i), int(j), float(v)))
                except Exception:
                    pass
            self.models[3] = POMModel.fit(
                n, syn_edges, X, w, max_parents=min(cfg.max_parents + 2, 8), alpha=self.alphas[3]
            )
            self.model_keys[3] = key3

    def update_racing(self) -> None:
        """Prequential update: the points evaluated since the last call are scored by the
        models fitted *before* they were evaluated (call this before ``update_models``).
        The log-probability is weighted by the point's (normalized) fitness weight, i.e. the
        score is the fitness-weighted predictive log-likelihood: a model is rewarded for
        giving probability to good points, and a leader is not rewarded for the (possibly
        mediocre) points that its own MPC proposed."""
        st, cfg = self.store, self.cfg
        if self.last_scored_idx >= st.m:
            return
        _, w_all = st.weighted_archive(cfg.weight, cfg.beta, cfg.frac)
        wmax = float(w_all.max()) if len(w_all) and w_all.max() > 0 else 1.0

        for idx in range(self.last_scored_idx, st.m):
            x = st.X[idx].astype(int)
            wi = float(w_all[idx]) / wmax
            for c in range(self.N_MODELS):
                m = self.models[c]
                if m is not None:
                    try:
                        lp = m.logprob(x)
                    except Exception:
                        lp = -float(self.n)
                    self.scores[c] = self.discount * self.scores[c] + wi * lp

        self.last_scored_idx = st.m

        # Softmax weights with numerical stability
        shifted = self.scores - np.max(self.scores)
        exp_s = np.exp(np.clip(shifted / self.tau, -20.0, 0.0))
        s_sum = exp_s.sum()
        self.weights = exp_s / s_sum if s_sum > 0 else np.full(self.N_MODELS, 1.0 / self.N_MODELS)

        leader = int(np.argmax(self.weights))
        self.leader_history.append(leader)

    def retire_and_refresh(self) -> None:
        """Retire the lowest-weight non-univariate model and replace it by a scaffold with a
        different smoothing (pseudo-count) and, for the dag/synergy models, a different
        parent cap; the new model starts from the median score."""
        c = int(np.argmin(self.weights[1:])) + 1
        cycle = (0.3, 3.0, 1.0, 0.1)
        self.n_retired[c] += 1
        self.alphas[c] = cycle[self.n_retired[c] % len(cycle)] if c != 3 else (0.05, 2.0)[self.n_retired[c] % 2]
        self.model_keys[c] = None
        self.scores[c] = float(np.median(self.scores))
        self.update_models()
        self.last_scored_idx = self.store.m

    # -- candidate generation & dedup helpers ---------------------------------
    def _unseen(self, cands) -> Optional[np.ndarray]:
        for c in cands:
            if not self.store.contains(c):
                return np.asarray(c, dtype=int)
        return None

    def _kmpc_unseen(self, m: POMModel, mpc0, c: int = -1) -> Optional[np.ndarray]:
        key = (c, None if mpc0 is None else mpc0.astype(np.int8).tobytes())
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

    def _get_mpc_candidate(self, m: POMModel, c: int = -1) -> Optional[np.ndarray]:
        try:
            x = m.mpc()
        except Exception:
            x = None
        if x is not None and not self.store.contains(x):
            return x
        return self._kmpc_unseen(m, x, c)

    # -- step execution -------------------------------------------------------
    def step(self) -> None:
        self.update_racing()
        self.update_models()

        # Check periodic model retirement
        self.refresh_counter += 1
        if self.refresh_counter >= 25:
            self.retire_and_refresh()
            self.refresh_counter = 0

        # Rank models by committee weight
        ranking = np.argsort(-self.weights)
        lead_idx = int(ranking[0])
        runner_idx = int(ranking[1])
        m_lead = self.models[lead_idx]
        m_runner = self.models[runner_idx]

        m_before = self.store.m

        # Strategy hierarchy:
        # 1. Attempt leader MPC
        x_lead = self._get_mpc_candidate(m_lead, lead_idx)
        if x_lead is not None:
            self.mpc_eval(x_lead, m_lead, op="lead_mpc")
            return

        # 2. Attempt runner-up MPC
        x_runner = self._get_mpc_candidate(m_runner, runner_idx)
        if x_runner is not None:
            self.mpc_eval(x_runner, m_runner, op="runner_mpc")
            return

        # 3. Once both MPCs are in the archive, alternate exploitation and disagreement:
        #    a disagreement probe every third step, otherwise a mixture sample.  (Trying the
        #    disagreement probe first would spend ~all evaluations on it, since the MPC
        #    candidates are exhausted after a few steps.)
        self.n_fallthrough += 1
        if self.n_fallthrough % 3 == 0:
            if self.disagreement_probe(m_lead, m_runner):
                return
            if self.mixture_sample():
                return
        else:
            if self.mixture_sample():
                return
            if self.disagreement_probe(m_lead, m_runner):
                return

        # 5. Fallback guarantee: single flip or fresh random
        if self.store.m == m_before:
            cand = self.random_unseen_flip(self.store.incumbent)
            if cand is None:
                cand = self.fresh_random()
            self.store.evaluate(cand, op="fallback", tags="P", pred=m_lead.logprob(cand))

    def mpc_eval(self, x: np.ndarray, m: POMModel, op: str) -> None:
        prev = self.store.best_f
        f = self.store.evaluate(x, op=op, tags="M", pred=m.logprob(x))
        self.mpc_evals += 1
        if f > prev:
            self.mpc_improved += 1

    def disagreement_probe(self, m1: POMModel, m2: POMModel) -> bool:
        """Probe where the two top models disagree most (edge probe or predictive contrast)."""
        st, n = self.store, self.n

        # A. Edge disagreement probe
        # Extract edge sets of the two models
        edges1 = {(min(u, v), max(u, v)) for v in range(n) for u in m1.parents[v]}
        edges2 = {(min(u, v), max(u, v)) for v in range(n) for u in m2.parents[v]}
        diff_edges = list((edges1 ^ edges2))

        if diff_edges:
            self.rng.shuffle(diff_edges)
            b = st.incumbent
            for i, j in diff_edges:
                ps = st.pair_stat(i, j)
                if ps is not None and (ps.n_nonzero > 0 or ps.n_ctx >= self.cfg.maxctx):
                    continue
                cost = st.unresolved_corners(b, i, j)
                if cost > 0 and st.remaining >= cost:
                    st.probe_pair(b, i, j, op="disagree_edge")
                    self.disagree_evals += 1
                    return True

        # B. Prediction disagreement probe
        # Generate candidate pool and find max |log p1(x) - log p2(x)|
        cands = []
        inc = st.incumbent
        for _ in range(6):
            cands.append(m1.partial_sample(inc, self.rng, self.cfg.k_part))
            cands.append(m2.partial_sample(inc, self.rng, self.cfg.k_part))
        cands.extend(m1.sample(self.rng, 4))
        cands.extend(m2.sample(self.rng, 4))

        unseen_cands = [c for c in cands if not st.contains(c)]
        if unseen_cands:
            best_cand = None
            max_diff = -1.0
            for c in unseen_cands:
                try:
                    diff = abs(m1.logprob(c) - m2.logprob(c))
                except Exception:
                    diff = 0.0
                if diff > max_diff:
                    max_diff = diff
                    best_cand = c
            if best_cand is not None:
                st.evaluate(best_cand, op="disagree_pred", tags="MS", pred=m1.logprob(best_cand))
                self.disagree_evals += 1
                return True

        return False

    def mixture_sample(self) -> bool:
        """Sample from the committee mixture according to model weights."""
        st = self.store
        c = int(self.rng.choice(self.N_MODELS, p=self.weights))
        m = self.models[c]
        if m is None:
            return False

        inc = st.incumbent
        for _ in range(8):
            if self.cfg.sampler == "full":
                cand = m.sample(self.rng, 1)[0]
            else:
                cand = m.partial_sample(inc, self.rng, self.cfg.k_part)
            if not st.contains(cand):
                st.evaluate(cand, op="mix_sample", tags="P", pred=m.logprob(cand))
                self.mix_evals += 1
                return True
        return False

    def extra(self) -> Dict:
        return {
            "mpc_evals": self.mpc_evals,
            "mpc_improved": self.mpc_improved,
            "disagree_evals": self.disagree_evals,
            "mix_evals": self.mix_evals,
            "final_weights": {name: round(float(w), 4) for name, w in zip(self.model_names, self.weights)},
            "winning_model": self.model_names[int(np.argmax(self.weights))],
        }
