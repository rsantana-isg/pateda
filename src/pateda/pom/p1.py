"""P1 -- StarPairMPC: the direct realization of the user's SKETCH 1.

n+1 star seeds -> empty graph + weighted univariate model; then a ratio schedule
``probe : sample : mpc`` over evaluations.  *probe* tests a pair for dependence by
completing a square around a baseline (new edge => model update); *sample* draws a
candidate from the current model; *mpc* evaluates the model's most probable
configuration (kmpc with doubling k when already evaluated).  Evaluations are tagged
S (structure), P (parameters), M (MPC probe), X (incumbent improved; automatic).
"""
from typing import Dict, List, Optional, Tuple

import numpy as np

from .infotools import synergy
from .model import POMModel
from .optimizer import POMOptimizer


class P1(POMOptimizer):
    N_CAND = 64
    KMAX = 8

    def start(self) -> None:
        cfg = self.cfg
        self.x0 = self.seed_star() if cfg.seed_kind == "star" else self.seed_path()
        self._model: Optional[POMModel] = None
        self._model_key = None
        self.spent = {"probe": 0, "sample": 0, "mpc": 0}
        self.n_edges_seen = len(self.store.edges())
        self.edges_changed = False
        self.mpc_stats: List[Tuple[float, float]] = []     # (f_mpc, incumbent before)
        self.mpc_improved = 0
        self.syn_cache = None
        self._kmpc_cache = {}
        tot = sum(cfg.ratio_tuple)
        self.share = {k: v / tot for k, v in zip(("probe", "sample", "mpc"), cfg.ratio_tuple)}
        if cfg.mpc_trigger == "chg":
            self.share["mpc"] = 0.0

    # -- model ---------------------------------------------------------------------
    def model(self) -> POMModel:
        st, cfg = self.store, self.cfg
        edges = st.edges()
        key = (st.m, len(edges))
        if self._model is None or key != self._model_key:
            X, w = st.weighted_archive(cfg.weight, cfg.beta, cfg.frac)
            self._model = POMModel.fit(self.n, edges, X, w, cfg.max_parents, cfg.alpha)
            self._model_key = key
        return self._model

    # -- scheduling ------------------------------------------------------------------
    def pick_op(self) -> str:
        tot = sum(self.spent.values()) + 1
        if self.cfg.mpc_trigger == "chg" and self.edges_changed:
            return "mpc"
        return max(("probe", "sample", "mpc"), key=lambda k: self.share[k] * tot - self.spent[k]
                   + 1e-6 * self.rng.random())

    def step(self) -> None:
        op = self.pick_op()
        before = self.store.m
        if op == "probe":
            if not self.probe_op():
                op = "sample"
                self.sample_op()
        elif op == "sample":
            self.sample_op()
        else:
            self.mpc_op()
        self.spent[op] += self.store.m - before
        ne = len(self.store.edges())
        if ne != self.n_edges_seen:
            self.edges_changed = ne > self.n_edges_seen or self.edges_changed
            self.n_edges_seen = ne
        if op == "mpc":
            self.edges_changed = False

    # -- probe -------------------------------------------------------------------------
    def baseline(self) -> np.ndarray:
        st = self.store
        if self.cfg.base == "init":
            return self.x0
        if self.cfg.base == "inc":
            return st.incumbent
        k = max(1, st.m // 4)
        return st.top(k)[self.rng.integers(0, min(k, st.m))]

    def _pair_weights(self, cands: np.ndarray, b: np.ndarray) -> np.ndarray:
        st, pol, n = self.store, self.cfg.pair, self.n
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
        # loc: closure of confirmed edges (common neighbours) with a small floor
        adj = [set() for _ in range(n)]
        for i, j, _ in st.edges():
            adj[i].add(j)
            adj[j].add(i)
        cn = np.array([len(adj[i] & adj[j]) + (2 if j in adj[i] else 0) +
                       0.5 * (len(adj[i]) > 0) + 0.5 * (len(adj[j]) > 0) for i, j in cands], dtype=float)
        return cn + 0.2

    def choose_pair(self, b: np.ndarray) -> Optional[Tuple[int, int]]:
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
        w = self._pair_weights(cands_a, b) / np.array(costs, dtype=float)
        if cfg.pair == "rand":
            m = min(costs)
            idx = [t for t, c in enumerate(costs) if c == m]
            return cands[int(self.rng.choice(idx))]
        w = np.maximum(w, 1e-12)
        return cands[int(self.rng.choice(len(cands), p=w / w.sum()))]

    def probe_op(self) -> bool:
        b = self.baseline()
        if not self.store.contains(b):
            b = self.x0
        pair = self.choose_pair(b)
        if pair is None and self.cfg.base != "inc":
            b = self.store.incumbent
            pair = self.choose_pair(b)
        if pair is None:
            return False
        self.store.probe_pair(b, pair[0], pair[1], op="probe")
        return True

    # -- candidates from the model --------------------------------------------------------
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
        """Unevaluated member of the k-best list of the (cached) model, k doubling to KMAX."""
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
        self.mpc_stats.append((f, prev))
        if f > prev:
            self.mpc_improved += 1

    def extra(self) -> Dict:
        ms = self.mpc_stats
        return {"mpc_evals": len(ms), "mpc_improved": self.mpc_improved,
                "mpc_hit_best": bool(ms and max(f for f, _ in ms) >= self.store.best_f)}
