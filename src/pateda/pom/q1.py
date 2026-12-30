"""Q1/Q2/Q3/Q4/Q5 -- model-heavy POM sketches (see docs/POM_model_heavy_sketches.md).

Q1 (RSP, residual-screened probing): a random "unbiased" archive of ``rand_mult * n`` points is
   evaluated first; pairs are screened via residual-Walsh-2 selection (or OMP) and probed with
   active-context baselines; discovered edges feed the Bayesian network model.
Q2 (CGT, completion-gain targeting): the MPC operator is replaced by a pool of conditional MPCs
   from ``clique_deltas(selection="max_marginal")``, the mean MPC, and optimistic models,
   ranked by predicted gain and table-coverage bonus.
Q3 = Q1 screening + Q2 operator.
Q4 (Screened discovery + P7): screened edges feed P7's exact subcube enumeration of connected
   components and blocks.
Q5 (OMP-P7 + Surrogate Hamiltonian Optimization): discovers the interaction graph from an unbiased
   random archive by greedy residual selection (OMP), solves large components via surrogate
   Hamiltonian local search / annealing, and exploits deceptive blocks via exact subcube enumeration.
"""
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from pateda.inference.clique_moves import clique_deltas

from .model import POMModel
from .optimizer import POMOptimizer
from .p1 import P1
from .p7 import P7


def omp_model(
    X: np.ndarray,
    f: np.ndarray,
    thr: float = 3.7,
    kmax: Optional[int] = None,
    adaptive: bool = False,
) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], float], np.ndarray, float]:
    """Greedy forward selection of pair interactions (orthogonal matching pursuit),
    returning (selected_pairs, couplings_dict, single_weights, intercept)."""
    m, n = X.shape
    S = 2.0 * np.asarray(X, dtype=float) - 1.0
    f_std = float(f.std()) + 1e-12
    f_mean = float(f.mean())
    fc = (f - f_mean) / f_std
    iu, ju = np.triu_indices(n, 1)
    sel: List[Tuple[int, int]] = []
    chosen = np.zeros(len(iu), dtype=bool)
    base = np.concatenate([np.ones((m, 1)), S], axis=1)
    kmax = 3 * n if kmax is None else kmax
    prods: List[np.ndarray] = []

    current_thr = thr
    while len(sel) < kmax:
        A = np.concatenate([base] + ([np.stack(prods, axis=1)] if prods else []), axis=1)
        w = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ fc)
        r = fc - A @ w
        r = r / (r.std() + 1e-12)
        Z = np.abs((S * r[:, None]).T @ S)[iu, ju] / np.sqrt(m)
        Z[chosen] = 0.0
        t = int(np.argmax(Z))
        if Z[t] < current_thr:
            if adaptive and current_thr > 2.8 and len(sel) < min(n // 2, 8):
                current_thr = 2.8
                if Z[t] < current_thr:
                    break
            else:
                break
        chosen[t] = True
        u, v = int(iu[t]), int(ju[t])
        sel.append((u, v))
        prods.append(S[:, u] * S[:, v])

    A = np.concatenate([base] + ([np.stack(prods, axis=1)] if prods else []), axis=1)
    w = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ fc)
    w_unscaled = w * f_std
    w0 = float(w_unscaled[0] + f_mean)
    singles = w_unscaled[1 : n + 1]
    couplings = {pair: float(weight) for pair, weight in zip(sel, w_unscaled[n + 1 :])}
    return sel, couplings, singles, w0


def omp_pairs(
    X: np.ndarray,
    f: np.ndarray,
    thr: float = 3.7,
    kmax: Optional[int] = None,
    adaptive: bool = False,
) -> List[Tuple[int, int]]:
    """Greedy forward selection of pair interactions (orthogonal matching pursuit).

    Ridge-fit ``1 + s_i`` (+ products of the selected pairs) to the standardised fitness; the
    unselected pair with the largest standardised order-2 Walsh coefficient of the residual
    (~N(0,1) under the null) enters while it exceeds ``thr`` (3.7 ~ Bonferroni 5% for 400 pairs).
    Returns the selected ``(i, j)`` list in order of entry."""
    sel, _, _, _ = omp_model(X, f, thr=thr, kmax=kmax, adaptive=adaptive)
    return sel


def fit_pair_model(
    X: np.ndarray, f: np.ndarray, pairs: List[Tuple[int, int]], ridge: float = 1e-3,
) -> Tuple[Dict[Tuple[int, int], float], np.ndarray, float]:
    """Ridge fit of ``f ~ w0 + sum_i w_i s_i + sum_(u,v) w_uv s_u s_v`` (``s = 2x - 1``) on the
    given pairs; returns ``(couplings, singles, intercept)`` in the units of ``f``."""
    m, n = X.shape
    S = 2.0 * np.asarray(X, dtype=float) - 1.0
    f_std = float(f.std()) + 1e-12
    f_mean = float(f.mean())
    cols = [np.ones((m, 1)), S] + ([np.stack([S[:, u] * S[:, v] for u, v in pairs], axis=1)] if pairs else [])
    A = np.concatenate(cols, axis=1)
    w = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ ((f - f_mean) / f_std)) * f_std
    return ({p: float(c) for p, c in zip(pairs, w[n + 1:])}, w[1:n + 1], float(w[0] + f_mean))


def holdout_rank_score(X: np.ndarray, f: np.ndarray, pairs: List[Tuple[int, int]],
                       folds: np.ndarray, ridge: float = 1e-3) -> float:
    """Mean Spearman rank correlation between the pair model's prediction and ``f`` on held-out
    folds (the model is refitted on the other folds)."""
    from pateda.inference.model_quality import rank_correlation
    S = 2.0 * np.asarray(X, dtype=float) - 1.0
    cols = [S] + ([np.stack([S[:, u] * S[:, v] for u, v in pairs], axis=1)] if pairs else [])
    A = np.concatenate([np.ones((len(f), 1))] + cols, axis=1)
    scores = []
    for k in np.unique(folds):
        te = folds == k
        tr = ~te
        if tr.sum() < 2 or te.sum() < 5 or np.ptp(f[te]) == 0:
            continue
        ft = (f[tr] - f[tr].mean()) / (float(f[tr].std()) + 1e-12)
        w = np.linalg.solve(A[tr].T @ A[tr] + ridge * np.eye(A.shape[1]), A[tr].T @ ft)
        r = rank_correlation(A[te] @ w, f[te], method="spearman", maximize=True)
        if not np.isnan(r):
            scores.append(float(r))
    return float(np.mean(scores)) if scores else 0.0


def holdout_select_pairs(
    X: np.ndarray, f: np.ndarray, rng: Optional[np.random.Generator] = None, n_folds: int = 3, n_cand: int = 4,
    min_gain: float = 2e-3, kmax: Optional[int] = None,
    allowed: Optional[np.ndarray] = None, start: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[List[Tuple[int, int]], List[float]]:
    """Forward selection of pair interactions accepted by **hold-out rank correlation** (Q7).

    At each step the ``n_cand`` unselected pairs with the largest residual order-2 Walsh
    coefficient (the OMP score, fitted on the current edge set) are candidates; each is added to
    the ridge model and scored by :func:`holdout_rank_score` (``n_folds``-fold, folds drawn from
    an unbiased archive; ``rng=None`` uses the deterministic folds ``index % n_folds``); the best is accepted only if it raises the hold-out score by at least
    ``min_gain``, otherwise selection stops.  No fixed significance threshold is involved.
    ``allowed`` (n x n bool) restricts the candidate pairs; ``start`` seeds the edge set.
    Returns ``(selected_pairs, hold-out score after each acceptance)``."""
    m, n = X.shape
    S = 2.0 * np.asarray(X, dtype=float) - 1.0
    iu, ju = np.triu_indices(n, 1)
    ok = np.ones(len(iu), dtype=bool) if allowed is None else np.asarray(allowed)[iu, ju].astype(bool)
    fc = (f - f.mean()) / (f.std() + 1e-12)
    folds = (np.arange(m) if rng is None else rng.permutation(m)) % max(2, n_folds)
    sel: List[Tuple[int, int]] = []
    chosen = np.zeros(len(iu), dtype=bool)
    pos = {(int(u), int(v)): t for t, (u, v) in enumerate(zip(iu, ju))}
    for u, v in (start or []):
        u, v = int(u), int(v)
        if u == v:
            continue
        p = (u, v) if u < v else (v, u)
        t = pos[p]
        if not chosen[t]:
            chosen[t] = True
            sel.append(p)
    cur = holdout_rank_score(X, f, sel, folds)
    history: List[float] = []
    kmax = 3 * n if kmax is None else kmax
    while len(sel) < kmax:
        cols = [np.ones((m, 1)), S] + ([np.stack([S[:, u] * S[:, v] for u, v in sel], axis=1)] if sel else [])
        A = np.concatenate(cols, axis=1)
        w = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ fc)
        r = fc - A @ w
        r = r / (r.std() + 1e-12)
        Z = np.abs((S * r[:, None]).T @ S)[iu, ju] / np.sqrt(m)
        Z[chosen | ~ok] = 0.0
        cand = np.argsort(-Z)[:n_cand]
        cand = [int(t) for t in cand if Z[t] > 0]
        if not cand:
            break
        best_t, best_s = None, cur
        for t in cand:
            sc = holdout_rank_score(X, f, sel + [(int(iu[t]), int(ju[t]))], folds)
            if sc > best_s:
                best_t, best_s = t, sc
        if best_t is None or best_s < cur + min_gain:
            break
        chosen[best_t] = True
        sel.append((int(iu[best_t]), int(ju[best_t])))
        cur = best_s
        history.append(cur)
    return sel, history


def solve_surrogate(
    n: int,
    singles: np.ndarray,
    couplings: Dict[Tuple[int, int], float],
    rng: np.random.Generator,
    n_restarts: int = 30,
) -> np.ndarray:
    """Optimize 2-spin surrogate Hamiltonian offline:
    H(s) = sum_i singles[i]*s_i + sum_{(u,v)} couplings[(u,v)]*s_u*s_v
    via fast vectorized multi-start simulated annealing / local search."""
    J = np.zeros((n, n), dtype=float)
    for (u, v), w in couplings.items():
        J[u, v] += w
        J[v, u] += w

    best_s = None
    best_val = -1e18
    for _ in range(n_restarts):
        s = rng.choice([-1.0, 1.0], size=n)
        T = 1.0
        for _ in range(250):
            grad = singles + J @ s
            flip_gains = -2.0 * s * grad
            idx = int(np.argmax(flip_gains))
            if flip_gains[idx] > 0 or rng.random() < np.exp(flip_gains[idx] / max(T, 1e-4)):
                s[idx] *= -1.0
            T *= 0.98

        for _ in range(n):
            grad = singles + J @ s
            flip_gains = -2.0 * s * grad
            idx = int(np.argmax(flip_gains))
            if flip_gains[idx] <= 0:
                break
            s[idx] *= -1.0

        val = float(np.dot(singles, s) + 0.5 * (s @ J @ s))
        if val > best_val:
            best_val = val
            best_s = s.copy()

    return ((best_s + 1) // 2).astype(int)


class _Screen:
    def start_screen(self) -> None:
        st = self.store
        self.unbiased: List[int] = list(range(st.m))
        self._screen_key = None
        self._screen = None
        self.screen_edges: List[Tuple[int, int]] = []
        target = st.m + int(round(self.cfg.rand_mult * self.n))
        while st.m < min(target, st.cap - 1) and not st.reached:
            x = self.random_point()
            if st.contains(x):
                continue
            self.unbiased.append(st.m)
            st.evaluate(x, op="rand", tags="P")
        if len(self.unbiased) >= min(8, self.n):
            U = np.asarray(self.unbiased, dtype=int)
            sel, couplings, singles, w0 = omp_model(st.X[U].astype(int), st.F[U], adaptive=True)
            self.screen_edges = sel
            self.surrogate_couplings = couplings
            self.surrogate_singles = singles
            self.surrogate_w0 = w0

    def screen_scores(self) -> np.ndarray:
        st, n = self.store, self.n
        edges = self._graph_edges() if hasattr(self, "_graph_edges") else [(i, j, 1.0) for i, j, _ in st.edges()]
        key = (st.m, len(edges))
        if self._screen_key == key and self._screen is not None:
            return self._screen
        U = np.asarray(self.unbiased, dtype=int) if getattr(self, "unbiased", None) else np.arange(min(st.m, 16 * n))
        if len(U) < 2:
            return np.zeros((n, n))
        S = 2.0 * st.X[U].astype(float) - 1.0
        f = st.F[U]
        fc = (f - f.mean()) / (f.std() + 1e-12)
        cols = [np.ones((len(U), 1)), S]
        pair_list = [(i, j) for i, j, *_ in edges]
        if pair_list:
            cols.append(np.stack([S[:, i] * S[:, j] for i, j in pair_list[: 3 * n]], axis=1))
        A = np.concatenate(cols, axis=1)
        w = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ fc)
        r = fc - A @ w
        Z = np.abs((S * r[:, None]).T @ S) / np.sqrt(len(U))
        np.fill_diagonal(Z, 0.0)
        for i, j in pair_list:
            Z[i, j] = Z[j, i] = 0.0
        self._screen_key, self._screen = key, Z
        return Z

    def choose_pair(self, b: np.ndarray) -> Optional[Tuple[int, int]]:
        st, n, cfg = self.store, self.n, self.cfg
        Z = self.screen_scores()
        iu, ju = np.triu_indices(n, 1)
        z = Z[iu, ju]
        order = np.argsort(-z)
        best, best_v, seen = None, -1.0, 0
        for t in order:
            i, j = int(iu[t]), int(ju[t])
            ps = st.pair_stat(i, j)
            if ps is not None and (ps.n_nonzero > 0 or ps.n_ctx >= cfg.maxctx):
                continue
            c = st.unresolved_corners(b, i, j)
            if c == 0:
                continue
            v = z[t] / c
            if v > best_v:
                best, best_v = (i, j), v
            seen += 1
            if seen >= 24:
                break
        if best is None or self.rng.random() < 0.15:
            return self._random_pair(b)
        return best

    def _random_pair(self, b):
        st, n, cfg = self.store, self.n, self.cfg
        for _ in range(64):
            i, j = self.rng.choice(n, 2, replace=False)
            i, j = (int(i), int(j)) if i < j else (int(j), int(i))
            ps = st.pair_stat(i, j)
            if ps is not None and (ps.n_nonzero > 0 or ps.n_ctx >= cfg.maxctx):
                continue
            if st.unresolved_corners(b, i, j) > 0:
                return (i, j)
        return None


class Q1(_Screen, P1):
    def start(self) -> None:
        P1.start(self)
        self.start_screen()
        self._last_m = self.store.m

    def _graph_edges(self) -> List[Tuple[int, int]]:
        mined = {(i, j) for i, j, _ in self.store.edges()}
        screen = getattr(self, "screen_edges", [])
        return sorted(mined | set(screen))

    def model(self) -> POMModel:
        st, cfg = self.store, self.cfg
        edges = [(i, j, 1.0) for i, j in self._graph_edges()]
        key = (st.m, len(edges))
        if self._model is None or key != self._model_key:
            X, w = st.weighted_archive(cfg.weight, cfg.beta, cfg.frac)
            self._model = POMModel.fit(self.n, edges, X, w, cfg.max_parents, cfg.alpha)
            self._model_key = key
        return self._model

    def baseline(self) -> np.ndarray:
        st = self.store
        if self.cfg.base == "init" and self.rng.random() < 0.6 and st.m > 10:
            k = max(1, st.m // 4)
            return st.top(k)[self.rng.integers(0, min(k, st.m))]
        return P1.baseline(self)

    def step(self) -> None:
        st = self.store
        if st.m - getattr(self, "_last_m", 0) >= self.n and st.remaining > 1:
            m_sub = min(st.m, 24 * self.n)
            sel, _, _, _ = omp_model(st.X[:m_sub].astype(int), st.F[:m_sub], adaptive=True)
            self.screen_edges = sel
            self._last_m = st.m
        super().step()

    def extra(self) -> Dict:
        d = P1.extra(self)
        d["n_unbiased"] = len(self.unbiased)
        d["screen_edges"] = len(getattr(self, "screen_edges", []))
        return d


class _CGT:
    KC = 6

    def _coverage(self, m: POMModel, x: np.ndarray) -> float:
        tot = 0.0
        for r, v in enumerate(m.order):
            pa = m.parents[v]
            pidx = int(sum(int(x[p]) << b for b, p in enumerate(pa)))
            tot += 1.0 / float(m.counts[r][pidx].sum())
        return tot

    def _pool(self, m: POMModel, inc: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
        pool: List[np.ndarray] = []
        gains: List[float] = []
        try:
            cd = clique_deltas(m.fdm, inc, m.card, scope="new", selection="max_marginal")
            gain = np.where(np.isnan(cd.completion_gain[0]), -np.inf, cd.completion_gain[0])
            for c in np.argsort(-gain)[: self.KC]:
                if not np.isfinite(gain[c]):
                    break
                assign = {int(v): int(s) for v, s in zip(cd.variables[c], cd.best[c][0])}
                pool.append(m.conditional_mpc(assign))
                gains.append(float(gain[c]))
            self.cgt_pool_gain = float(gain.max()) if len(gain) else 0.0
        except Exception:
            self.cgt_fallback = getattr(self, "cgt_fallback", 0) + 1
        try:
            pool.append(m.mpc())
            gains.append(0.0)
        except Exception:
            pass
        try:
            c_ucb = getattr(self.cfg, "c_ucb", 1.0)
            opt_m = m.optimistic_model(c_ucb)
            pool.append(opt_m.mpc())
            gains.append(0.0)
        except Exception:
            pass
        try:
            for kx in list(m.kmpc(4)):
                pool.append(kx)
                gains.append(0.0)
        except Exception:
            pass
        # 1-flip neighborhood polish of top conditional candidate
        if pool:
            best_c = pool[0].copy()
            flip_v = int(self.rng.integers(0, self.n))
            best_c[flip_v] ^= 1
            pool.append(best_c)
            gains.append(0.0)

        out, out_gains, seen = [], [], set()
        for x, g in zip(pool, gains + [0.0] * max(0, len(pool) - len(gains))):
            k = np.asarray(x, dtype=np.int8).tobytes()
            if k not in seen and not self.store.contains(x):
                seen.add(k)
                out.append(np.asarray(x, dtype=int))
                out_gains.append(g)
        return out, np.asarray(out_gains, dtype=float)

    def mpc_op(self) -> None:
        st, cfg = self.store, self.cfg
        m = self.model()
        inc = st.incumbent
        pool, cgains = self._pool(m, inc)
        if not pool:
            return super().mpc_op()
        lp = np.array([m.logprob(x) for x in pool]) - m.logprob(inc)
        cov = np.array([self._coverage(m, x) for x in pool])
        z = lambda a: (a - a.mean()) / (a.std() + 1e-12) if len(a) > 1 else np.zeros(len(a))
        rho = st.ledger.prequential_rho()
        lam = cfg.lam_cov * (1.0 if rho is None else 1.0 - float(np.clip(rho, 0.0, 1.0)))
        score = z(lp) + 0.5 * z(cgains) + lam * z(cov)
        k = int(np.argmax(score))
        x = pool[k]
        prev = st.best_f
        f = st.evaluate(x, op="cgt", tags="MP", pred=m.logprob(x))
        self.mpc_stats.append((f, prev))
        if f > prev:
            self.mpc_improved += 1


class Q2(_CGT, P1):
    pass


class Q3(_CGT, Q1):
    pass


class Q4(_Screen, P7):
    """Screened discovery (Q1) feeding P7's subcube enumeration of the discovered blocks."""

    def start(self) -> None:
        P7.start(self)
        self.max_block_size = max(int(self.cfg.max_block_size), 5)
        self.start_screen()
        self.soft = list(getattr(self, "screen_edges", []))
        self._last_m = self.store.m

    def _graph_edges(self) -> List[Tuple[int, int]]:
        mined = {(i, j) for i, j, _ in self.store.edges()}
        soft = getattr(self, "soft", [])
        return sorted(mined | set(soft))

    def baseline(self) -> np.ndarray:
        st = self.store
        if st.m > 10 and self.rng.random() < 0.7:
            k = max(1, st.m // 4)
            return st.top(k)[self.rng.integers(0, min(k, st.m))]
        return P7.baseline(self)

    def probe_step(self) -> bool:
        st = self.store
        b = self.baseline()
        pair = self.choose_pair(b)
        if pair is None and self.cfg.base != "inc":
            b = st.incumbent
            pair = self.choose_pair(b)
        if pair is None or st.remaining < st.unresolved_corners(b, *pair):
            return False
        st.probe_pair(b, pair[0], pair[1], op="probe")
        self.probe_evals += 1
        return True

    def step(self) -> None:
        st = self.store
        if st.m - getattr(self, "_last_m", 0) >= self.n and st.remaining > 1:
            m_sub = min(st.m, 24 * self.n)
            sel, _, _, _ = omp_model(st.X[:m_sub].astype(int), st.F[:m_sub], adaptive=True)
            self.soft = sorted(set(sel))
            self._last_m = st.m
        super().step()

    def edge_quality(self) -> Dict:
        found = set(self._graph_edges())
        true = self.problem.true_edges
        tp = len(found & true)
        return {
            "edges_found": len(found),
            "edges_true": len(true),
            "edge_precision": (tp / len(found)) if found else (1.0 if not true else 0.0),
            "edge_recall": (tp / len(true)) if true else 1.0,
        }

    def extra(self) -> Dict:
        d = P7.extra(self)
        d.update({"soft_edges": len(self.soft), "n_unbiased": len(self.unbiased)})
        return d


class Q5(P7):
    """Q5 (OMP-P7): discover the interaction graph from an unbiased random archive by greedy
    residual (OMP) selection, growing the archive in batches of ``n`` until the selected graph is
    stable (>= 16n points, <= min(24n, cap/2)), then exploit it with P7's exact subcube
    enumeration of the connected components (blocks <= ``max_block_size``), surrogate Hamiltonian
    optimization, and model MPCs."""

    BATCH_MULT = 1.0

    def start(self) -> None:
        P7.start(self)
        st, n = self.store, self.n
        self.max_block_size = max(int(self.cfg.max_block_size), 5)
        self.soft: List[Tuple[int, int]] = []
        self.rand_idx: List[int] = []
        self.refits = 0
        self.surrogate_couplings: Dict[Tuple[int, int], float] = {}
        self.surrogate_singles: np.ndarray = np.zeros(n)
        self.surrogate_w0: float = 0.0
        cap_rand = int(min(24 * n, 0.5 * st.cap))
        batch = max(4, int(self.BATCH_MULT * n))
        prev = None
        while len(self.rand_idx) < cap_rand and not st.reached and st.remaining > 1:
            for _ in range(min(batch, cap_rand - len(self.rand_idx))):
                x = self.random_point()
                if st.contains(x):
                    continue
                self.rand_idx.append(st.m)
                st.evaluate(x, op="rand", tags="P")
            if len(self.rand_idx) < 8 * n:
                continue
            idx = np.asarray(self.rand_idx)
            sel, couplings, singles, w0 = self._select_edges(st.X[idx].astype(int), st.F[idx])
            self.refits += 1
            cur = set(sel)
            self.soft = sorted(cur)
            self.surrogate_couplings = couplings
            self.surrogate_singles = singles
            self.surrogate_w0 = w0
            if prev is not None and cur == prev and len(cur) > 0 and len(self.rand_idx) >= 16 * n:
                break
            prev = cur

        # Exploit surrogate Hamiltonian offline for global structure leaps
        if self.surrogate_couplings and st.remaining > 0 and not st.reached:
            cand = solve_surrogate(n, self.surrogate_singles, self.surrogate_couplings, self.rng)
            if not st.contains(cand) and st.remaining > 0:
                st.evaluate(cand, op="surrogate", tags="M", pred=self.surrogate_w0)
            comp = 1 - cand
            if not st.contains(comp) and st.remaining > 0:
                st.evaluate(comp, op="surrogate", tags="M", pred=self.surrogate_w0)

    def _select_edges(self, X: np.ndarray, F: np.ndarray):
        """Edge selection on the unbiased archive (Q5: OMP with the Bonferroni threshold);
        returns ``(pairs, couplings, singles, intercept)``.  Overridden by Q7."""
        return omp_model(X, F, adaptive=True)

    def _graph_edges(self) -> List[Tuple[int, int]]:
        mined = {(i, j) for i, j, _ in self.store.edges()}
        return sorted(mined | set(self.soft))

    def model(self) -> POMModel:
        st, cfg = self.store, self.cfg
        edges = [(i, j, 1.0) for i, j in self._graph_edges()]
        key = (st.m, len(edges))
        if self._model is None or key != self._model_key:
            X, w = st.weighted_archive(cfg.weight, cfg.beta, cfg.frac)
            self._model = POMModel.fit(self.n, edges, X, w, cfg.max_parents, cfg.alpha)
            self._model_key = key
        return self._model

    def probe_step(self) -> bool:
        return False

    def mpc_step(self) -> None:
        st, n = self.store, self.n
        if self.surrogate_couplings and self.step_idx % 3 == 0 and st.remaining > 0:
            cand = solve_surrogate(n, self.surrogate_singles, self.surrogate_couplings, self.rng, n_restarts=10)
            if not st.contains(cand):
                prev = st.best_f
                f = st.evaluate(cand, op="surrogate", tags="M", pred=self.surrogate_w0)
                self.mpc_evals += 1
                if f > prev:
                    self.mpc_improved += 1
                return
        super().mpc_step()

    def edge_quality(self) -> Dict:
        found = set(self._graph_edges())
        true = self.problem.true_edges
        tp = len(found & true)
        return {
            "edges_found": len(found),
            "edges_true": len(true),
            "edge_precision": (tp / len(found)) if found else (1.0 if not true else 0.0),
            "edge_recall": (tp / len(true)) if true else 1.0,
        }

    def extra(self) -> Dict:
        d = P7.extra(self)
        d.update({"soft_edges": len(self.soft), "n_random": len(self.rand_idx), "refits": self.refits})
        return d


class Q7(Q5):
    """Q7 (hold-out rank-correlation edge acceptance): Q5 with the fixed 3.7-sigma OMP threshold
    replaced by :func:`holdout_select_pairs`.

    A candidate pair (the best residual Walsh-2 scores) enters the model only if the Spearman
    rank correlation between the ridge model's prediction and the fitness on **held-out folds of
    the unbiased random archive** rises by at least ``cfg.holdout_gain`` (tag ``HG``).  The
    threshold is therefore data-scaled instead of a Bonferroni constant: ``HG`` trades precision
    for recall (measured offline at 16n random points: ``HG=0`` NK3 recall 0.37-0.39 / precision
    0.8 against Q5's 0.21 / 0.98; trap5 recall 0.30 / precision 0.65 against 0.21 / 0.82).
    Folds are ``index % 3`` so the selected set is stable between archive refits (Q5's stopping
    rule)."""

    N_FOLDS = 3
    N_CAND = 4

    def _select_edges(self, X: np.ndarray, F: np.ndarray):
        sel, hist = holdout_select_pairs(X, F, None, n_folds=self.N_FOLDS, n_cand=self.N_CAND,
                                         min_gain=float(self.cfg.holdout_gain))
        couplings, singles, w0 = fit_pair_model(X, F, sel)
        self.holdout_history = hist
        return sel, couplings, singles, w0

    def extra(self) -> Dict:
        d = super().extra()
        h = getattr(self, "holdout_history", [])
        d.update({"holdout_score": (h[-1] if h else None), "holdout_accepted": len(h)})
        return d


def omp_residual_pairs(
    X: np.ndarray, f: np.ndarray, blocks: List[List[int]], thr: float = 4.5,
    kmax: Optional[int] = None, ridge: float = 1e-3,
) -> List[Tuple[int, int]]:
    """Inter-block pairs from the residual of the block-additive model (Q5b).

    The model is ``1 + s_i + (one-hot states of every block of >= 2 variables)``, fitted by ridge
    on the archive ``X``; pairs ``(u, v)`` of *different* blocks are then selected by greedy OMP on
    the residual (the selected products enter the regressors, as in :func:`omp_model`) while
    their standardised order-2 Walsh coefficient stays above ``thr``."""
    m, n = X.shape
    S = 2.0 * np.asarray(X, dtype=float) - 1.0
    fc = (f - f.mean()) / (f.std() + 1e-12)
    cols = [np.ones((m, 1)), S]
    block_of = np.full(n, -1)
    for b, blk in enumerate(blocks):
        block_of[list(blk)] = b
        if len(blk) >= 2:
            code = (np.asarray(X)[:, blk].astype(int) * (1 << np.arange(len(blk)))).sum(axis=1)
            oh = np.zeros((m, 1 << len(blk)))
            oh[np.arange(m), code] = 1.0
            cols.append(oh[:, 1:])
    base = np.concatenate(cols, axis=1)
    iu, ju = np.triu_indices(n, 1)
    if len(iu) == 0:
        return []
    ok = (block_of[iu] != block_of[ju]) | (block_of[iu] < 0)
    chosen = np.zeros(len(iu), dtype=bool)
    sel: List[Tuple[int, int]] = []
    prods: List[np.ndarray] = []
    kmax = n if kmax is None else kmax
    while len(sel) < kmax:
        A = np.concatenate([base] + ([np.stack(prods, axis=1)] if prods else []), axis=1)
        w = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ fc)
        r = fc - A @ w
        r = r / (r.std() + 1e-12)
        Z = np.abs((S * r[:, None]).T @ S)[iu, ju] / np.sqrt(m)
        Z[chosen | ~ok] = -np.inf
        t = int(np.argmax(Z))
        if not ok[t] or chosen[t] or Z[t] < thr:
            break
        chosen[t] = True
        u, v = int(iu[t]), int(ju[t])
        sel.append((u, v))
        prods.append(S[:, u] * S[:, v])
    return sel


class Q5b(Q5):
    """Q5b (iterated Q5): after the blocks found by the first OMP pass are enumerated, a second
    OMP pass on the **residual of the solved blocks** looks for couplings *between* blocks
    (Ising / NK, where blocks overlap).

    The pass runs once every block of the current graph is fully enumerated in the incumbent's
    context, at least ``PASS_GAP * n`` evaluations after the previous pass, up to ``MAX_PASSES``
    times.  It uses the whole archive (biased towards good blocks, hence the stricter threshold
    ``PASS_THR``), adds the new inter-block edges to the soft graph, rebuilds the blocks and
    refits the surrogate Hamiltonian on the unbiased random archive with all edges."""

    PASS_GAP = 4.0
    MAX_PASSES = 2
    PASS_THR = 4.5

    def start(self) -> None:
        self.passes = 0
        self.pass_edges: List[Tuple[int, int]] = []
        self._last_pass_m = self.store.m
        super().start()
        self._last_pass_m = self.store.m

    def _blocks_exhausted(self) -> bool:
        inc = self.store.incumbent
        if not self.block_queue:
            return False
        return all(not self._block_cells(b, inc) for b in self.block_queue if len(b) >= 2)

    def _second_pass(self) -> None:
        st, n = self.store, self.n
        X, F = st.X[: st.m].astype(int), st.F[: st.m]
        known = set(self._graph_edges())
        new = [e for e in omp_residual_pairs(X, F, self.block_queue, thr=self.PASS_THR) if e not in known]
        self.passes += 1
        self._last_pass_m = st.m
        if not new:
            return
        self.pass_edges.extend(new)
        self.soft = sorted(set(self.soft) | set(new))
        idx = np.asarray(self.rand_idx)
        if len(idx):
            self.surrogate_couplings, self.surrogate_singles, self.surrogate_w0 = fit_pair_model(
                st.X[idx].astype(int), st.F[idx], list(self._graph_edges()))
        self._edge_key = None            # rebuild the blocks from the enlarged graph
        self.block_queue = []
        self._model = None
        self._kmpc_cache = {}

    def step(self) -> None:
        super().step()
        st, n = self.store, self.n
        if (self.passes < self.MAX_PASSES and st.remaining > 2 * n and not st.reached
                and st.m - self._last_pass_m >= self.PASS_GAP * n and self._blocks_exhausted()):
            self._second_pass()

    def extra(self) -> Dict:
        d = super().extra()
        true = self.problem.true_edges
        uniq_pass = set(self.pass_edges)
        d.update({"passes": self.passes, "pass_edges": len(self.pass_edges),
                  "pass_edge_precision": (len(uniq_pass & true) / len(uniq_pass))
                  if uniq_pass and true else None})
        return d
