"""Base class of POM optimizers: budget loop, seeding, dedup helpers, result record."""
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import POMConfig, format_tag
from .problems import Problem
from .store import BudgetExhausted, EvalStore, SearchSpaceExhausted


class POMOptimizer:
    """Subclasses implement :meth:`start` (seeding) and :meth:`step` (one operator
    application).  All fitness calls go through ``self.store`` (hard cap, never twice)."""

    def __init__(self, cfg: POMConfig, problem: Problem, cap_evals: int, seed: int):
        self.cfg = cfg
        self.problem = problem
        self.n = problem.n
        self.seed = seed
        self.store = EvalStore(problem.fitness, problem.n, cap_evals, seed=seed + 7919,
                               target=problem.optimum)
        self.rng = self.store.rng
        self.x0: Optional[np.ndarray] = None
        self.t_run = 0.0

    # -- hooks ----------------------------------------------------------------
    def start(self) -> None:
        raise NotImplementedError

    def step(self) -> None:
        raise NotImplementedError

    # -- main loop ---------------------------------------------------------------
    def run(self) -> Dict:
        t = time.time()
        st = self.store
        idle = 0
        try:
            self.start()
            while not st.reached and st.remaining > 0:
                before = st.m
                self.step()
                idle = idle + 1 if st.m == before else 0
                if idle > 1000 or st.m >= 2 ** min(self.n, 60):
                    break
        except BudgetExhausted:
            pass
        self.t_run = time.time() - t
        return self.result()

    # -- shared operators ---------------------------------------------------------
    def random_point(self) -> np.ndarray:
        return self.rng.integers(0, 2, self.n)

    def seed_star(self, x0: Optional[np.ndarray] = None) -> np.ndarray:
        """Evaluate ``x0`` and its ``n`` single flips in random order (tag ``S``)."""
        st = self.store
        x0 = self.random_point() if x0 is None else np.asarray(x0, dtype=int)
        st.evaluate(x0, op="seed", tags="S")
        for i in self.rng.permutation(self.n):
            y = x0.copy()
            y[i] ^= 1
            st.evaluate(y, op="seed", tags="S")
        return x0

    def seed_path(self) -> np.ndarray:
        """Evaluate ``x0`` then apply the ``n`` flips cumulatively in random order."""
        st = self.store
        x = self.random_point()
        x0 = x.copy()
        st.evaluate(x, op="seed", tags="S")
        for i in self.rng.permutation(self.n):
            x = x.copy()
            x[i] ^= 1
            st.evaluate(x, op="seed", tags="S")
        return x0

    def seed_both(self, x0: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        """Evaluate ``x0``, its ``n`` star neighbours, and an ``n``-step cumulative path sharing ``x0`` (tag ``S``).
        Returns ``(x0, permutation, path_states)``. Spends ``2n + 1`` evaluations total."""
        st = self.store
        x0 = self.random_point() if x0 is None else np.asarray(x0, dtype=int)
        st.evaluate(x0, op="seed", tags="S")
        for i in self.rng.permutation(self.n):
            y = x0.copy()
            y[i] ^= 1
            st.evaluate(y, op="seed", tags="S")
        perm = self.rng.permutation(self.n)
        path_states = [x0.copy()]
        cur = x0.copy()
        for i in perm:
            cur = cur.copy()
            cur[i] ^= 1
            st.evaluate(cur, op="seed", tags="S")
            path_states.append(cur.copy())
        return x0, perm, path_states

    def random_unseen_flip(self, x: np.ndarray, tries: int = 0) -> Optional[np.ndarray]:
        """Unevaluated single flip of ``x`` (random order), else ``None``."""
        for i in self.rng.permutation(self.n):
            y = np.array(x, dtype=int)
            y[i] ^= 1
            if not self.store.contains(y):
                return y
        return None

    def fresh_random(self) -> np.ndarray:
        """A random point that has not been evaluated yet.

        Raises :class:`SearchSpaceExhausted` (a ``BudgetExhausted`` subclass, so
        ``run()`` ends the search cleanly) when every point of the space has been
        evaluated.  For ``n <= 22`` this is decided exactly; for larger ``n``,
        1000 consecutive duplicate draws are treated as exhaustion (the space is
        then astronomically unlikely to have an unseen point left by chance).
        """
        for _ in range(1000):
            y = self.random_point()
            if not self.store.contains(y):
                return y
        if self.n <= 22:
            for code in self.rng.permutation(1 << self.n):
                y = np.array([(int(code) >> b) & 1 for b in range(self.n)], dtype=int)
                if not self.store.contains(y):
                    return y
        raise SearchSpaceExhausted(
            f"no unevaluated point found among {self.store.m} evaluated of 2^{self.n}")

    # -- reporting ----------------------------------------------------------------
    def edge_quality(self) -> Dict:
        found = {(i, j) for i, j, _ in self.store.edges()}
        true = self.problem.true_edges
        tp = len(found & true)
        return {"edges_found": len(found), "edges_true": len(true),
                "edge_precision": (tp / len(found)) if found else (1.0 if not true else 0.0),
                "edge_recall": (tp / len(true)) if true else 1.0}

    def result(self) -> Dict:
        st = self.store
        opt = self.problem.optimum
        success = bool(st.best_f >= opt - 1e-9 * max(1.0, abs(opt)))
        led = st.ledger.summary()
        out = {
            "tag": format_tag(self.cfg), "problem": self.problem.name, "n": self.n, "seed": self.seed,
            "cap": st.cap, "n_evals": st.m, "best_f": st.best_f, "optimum": opt,
            "gap_ratio": (st.best_f / opt) if opt else None,
            "success": success, "first_hit": st.first_hit if success else None,
            "cache_hits": st.cache_hits, "time_s": round(self.t_run, 3),
            "prequential_rho": st.ledger.prequential_rho(),
        }
        out.update(self.edge_quality())
        out.update({k: v for k, v in led.items() if k != "n"})
        out.update(self.extra())
        return out

    def extra(self) -> Dict:
        return {}
