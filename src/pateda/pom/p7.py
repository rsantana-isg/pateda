"""P7 -- Block Completion (Subcube Enumeration).

Once structure is discovered, stops estimating and measures:
  1. SEED_STAR (or path); initial structure discovered through probe pairs.
  2. Block formation: extracts connected components / cliques from confirmed edges,
     partitioned into blocks B of size |B| <= max_block_size (default 4).
  3. Subcube enumeration: for block B, enumerates all 2^|B| configurations
     conditioned on the incumbent x*. The best configuration finds the exact
     optimum for block B in this context.
  4. Interleaving: rotates through blocks in coordinate-ascent fashion and
     interleaves with full model MPC leaps.
"""
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .model import POMModel
from .optimizer import POMOptimizer


class P7(POMOptimizer):
    KMAX = 8
    N_CAND = 16
    # Optional oracle structure (iterable of (i, j) pairs) for stand-alone exploitation studies.
    # When set, it replaces the square-mined graph and structure probing is disabled.
    ORACLE_EDGES = None

    def start(self) -> None:
        cfg = self.cfg
        self.x0 = self.seed_star() if cfg.seed_kind == "star" else self.seed_path()
        self._model: Optional[POMModel] = None
        self._model_key = None
        self._kmpc_cache = {}

        self.max_block_size = int(cfg.max_block_size)
        self.block_queue: List[List[int]] = []
        self.block_idx = 0
        self._edge_key = None

        # Stats
        self.block_evals = 0
        self.blocks_completed = 0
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

    # -- block extraction -----------------------------------------------------
    def _graph_edges(self) -> List[Tuple[int, int]]:
        if self.ORACLE_EDGES is not None:
            return sorted({(min(i, j), max(i, j)) for i, j in self.ORACLE_EDGES})
        return sorted((i, j) for i, j, _ in self.store.edges())

    def update_blocks(self) -> None:
        n = self.n
        edges = self._graph_edges()
        adj = [set() for _ in range(n)]
        for i, j in edges:
            adj[i].add(j)
            adj[j].add(i)

        # Connected components via BFS; the BFS order is kept so that the chunks cut from an
        # oversized component are graph-connected rather than index-contiguous.
        visited = [False] * n
        blocks: List[List[int]] = []
        for i in range(n):
            if visited[i]:
                continue
            comp, queue = [], [i]
            visited[i] = True
            while queue:
                u = queue.pop(0)
                comp.append(u)
                for v in sorted(adj[u]):
                    if not visited[v]:
                        visited[v] = True
                        queue.append(v)
            for s0 in range(0, len(comp), self.max_block_size):
                blocks.append(sorted(comp[s0:s0 + self.max_block_size]))

        blocks.sort(key=lambda b: -len(b))   # non-singleton blocks first
        self.block_queue = blocks
        self.block_idx = 0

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

    # -- block subcube enumeration --------------------------------------------
    def _block_cells(self, block: List[int], inc: np.ndarray) -> List[np.ndarray]:
        """Unevaluated configurations of the subcube of ``block`` in the context ``inc``."""
        k = len(block)
        cells = []
        for cfg_int in range(1 << k):
            y = inc.copy()
            for bit_pos in range(k):
                y[block[bit_pos]] = (cfg_int >> bit_pos) & 1
            if not self.store.contains(y):
                cells.append(y)
        return cells

    def enumerate_block_step(self) -> bool:
        """Enumerate the next block that still has unevaluated cells in the incumbent's
        context (at most ``2^|B| - 1`` evaluations).  Returns False if every block is complete."""
        st = self.store
        key = len(self._graph_edges())
        if key != self._edge_key or not self.block_queue:
            self._edge_key = key
            self.update_blocks()
        inc = st.incumbent
        nb = len(self.block_queue)
        for off in range(nb):
            b_idx = (self.block_idx + off) % nb
            block = self.block_queue[b_idx]
            cells = self._block_cells(block, inc)
            if not cells:
                continue
            self.block_idx = b_idx + 1
            m = self.model()
            for y in cells:
                if st.remaining < 1:
                    break
                st.evaluate(y, op="block_enum", tags="S", pred=m.logprob(y))
                self.block_evals += 1
            self.blocks_completed += 1
            return True
        return False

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
        if self.ORACLE_EDGES is not None:
            return False
        st, n = self.store, self.n
        b = self.baseline()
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

        r = self.step_idx % 4
        # Coordinate ascent block enumeration interleaved with MPC and structure probing
        if r in (0, 2):
            if not self.enumerate_block_step():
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
            "block_evals": self.block_evals,
            "blocks_completed": self.blocks_completed,
            "mpc_evals": self.mpc_evals,
            "probe_evals": self.probe_evals,
            "mpc_improved": self.mpc_improved,
        }
