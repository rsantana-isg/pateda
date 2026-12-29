"""P14: Offset-structured pairwise energy / lattice specialist (Class E1 specialist).

Hypothesis: f(x) = c + sum_i h_i t_i + sum_{(i,j) in E} J_ij t_i t_j with t = 1 - 2x and the edge set E
made of a few periodic index offsets (1D ring, 2D torus, triangular lattice).

Pipeline (every evaluation goes through the EvalStore):
  1. baseline b = 0, complement test f(~b) == f(b), full star (n evals; reused by every probe);
  2. offset screening: one pair (0, delta) per delta in 1..n//2 (1 extra evaluation each); a second anchor
     is only tried if no offset was found;
  3. probe all pairs (i, i+delta) of the active offsets: D_ij = 4 J_ij exactly (1 evaluation each);
  4. fields from the star, h_i = -delta_i/2 - sum_j J_ij;
  5. exact MAP of the surrogate by variable elimination (no evaluation cost), verified with one evaluation
     whose predicted value is stored in the ledger (so the surrogate exactness is measurable).
"""
from typing import Dict, List, Optional, Tuple
import numpy as np

from .optimizer import POMOptimizer


class SurrogateIntractable(RuntimeError):
    pass


def _min_fill_order(n: int, adj: List[set]) -> List[int]:
    adj = [set(a) for a in adj]
    alive = set(range(n))
    order = []
    while alive:
        best, best_cost = None, None
        for v in alive:
            nb = list(adj[v])
            fill = sum(1 for a in range(len(nb)) for b in range(a + 1, len(nb)) if nb[b] not in adj[nb[a]])
            cost = (fill, len(nb))
            if best_cost is None or cost < best_cost:
                best, best_cost = v, cost
        v = best
        nb = list(adj[v])
        for a in nb:
            adj[a].discard(v)
            for b in nb:
                if a != b:
                    adj[a].add(b)
        alive.discard(v)
        order.append(v)
    return order


def solve_quadratic(n: int, h: np.ndarray, J: Dict[Tuple[int, int], float],
                    max_scope: int = 22) -> Tuple[np.ndarray, float]:
    """Exact maximizer of ``sum_i h_i t_i + sum J_ij t_i t_j`` over ``x in {0,1}^n`` with ``t = 1 - 2x``
    (max-sum variable elimination, min-fill order).  Returns ``(x, value)``.  Raises
    :class:`SurrogateIntractable` if an elimination scope exceeds ``max_scope`` variables."""
    sgn = np.array([1.0, -1.0])
    factors: List[Tuple[Tuple[int, ...], np.ndarray]] = []
    adj: List[set] = [set() for _ in range(n)]
    for i in range(n):
        if h[i] != 0.0:
            factors.append(((i,), h[i] * sgn))
    for (i, j), w in J.items():
        if w == 0.0 or i == j:
            continue
        a, b = (i, j) if i < j else (j, i)
        factors.append(((a, b), w * np.outer(sgn, sgn)))
        adj[a].add(b)
        adj[b].add(a)
    order = _min_fill_order(n, adj)
    by_var: Dict[int, List[int]] = {v: [] for v in range(n)}
    alive_f: Dict[int, Tuple[Tuple[int, ...], np.ndarray]] = {}
    nid = 0
    for sc, arr in factors:
        alive_f[nid] = (sc, arr)
        for v in sc:
            by_var[v].append(nid)
        nid += 1
    const = 0.0
    back: List[Tuple[int, Tuple[int, ...], np.ndarray]] = []
    for v in order:
        fids = [f for f in by_var[v] if f in alive_f]
        if not fids:
            back.append((v, (), np.array(0)))
            continue
        scope = sorted({u for f in fids for u in alive_f[f][0]})
        if len(scope) > max_scope:
            raise SurrogateIntractable(f"elimination scope {len(scope)} > {max_scope}")
        pos = {u: k for k, u in enumerate(scope)}
        tab = np.zeros((2,) * len(scope))
        for f in fids:
            sc, arr = alive_f.pop(f)
            shape = [1] * len(scope)
            for u in sc:
                shape[pos[u]] = 2
            tab = tab + arr.reshape(shape)
        ax = pos[v]
        rest = tuple(u for u in scope if u != v)
        arg = np.argmax(tab, axis=ax)
        new = np.max(tab, axis=ax)
        back.append((v, rest, arg))
        if rest:
            alive_f[nid] = (rest, new)
            for u in rest:
                by_var[u].append(nid)
            nid += 1
        else:
            const += float(new)
    x = np.zeros(n, dtype=int)
    for v, rest, arg in reversed(back):
        x[v] = int(arg[tuple(x[u] for u in rest)]) if rest else int(arg)
    return x, float(const)


def _anneal(n: int, h: np.ndarray, J: Dict[Tuple[int, int], float], rng, restarts: int = 20,
            sweeps: int = 60) -> np.ndarray:
    nbr: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for (i, j), w in J.items():
        nbr[i].append((j, w))
        nbr[j].append((i, w))
    best_x, best_e = None, -np.inf
    for _ in range(restarts):
        t = rng.choice([-1, 1], size=n)
        e = float(sum(h[i] * t[i] for i in range(n)) + sum(w * t[i] * t[j] for (i, j), w in J.items()))
        if best_x is None or e > best_e:
            best_x, best_e = t.copy(), e
        T = 1.0
        for _s in range(sweeps):
            for i in rng.permutation(n):
                field = h[i] + sum(w * t[j] for j, w in nbr[i])
                diff = -2.0 * t[i] * field
                if diff > 0 or rng.random() < np.exp(diff / max(T, 1e-6)):
                    t[i] = -t[i]
                    e += diff
                    if e > best_e:
                        best_e, best_x = e, t.copy()
            T *= 0.93
    return ((1 - best_x) // 2).astype(int)


class P14(POMOptimizer):
    anchors = (0, 1)

    def start(self) -> None:
        st, n = self.store, self.n
        self.x0 = np.zeros(n, dtype=int)
        self.f0 = st.evaluate(self.x0, op="seed", tags="S")

        f1 = st.evaluate(np.ones(n, dtype=int), op="sym_test", tags="S")
        self.compl_invariant = bool(abs(self.f0 - f1) <= st.tol)

        self.star = np.zeros(n)
        for i in range(n):
            y = self.x0.copy()
            y[i] = 1
            self.star[i] = st.evaluate(y, op="seed", tags="S") - self.f0

        self.candidate_offsets = list(range(1, n // 2 + 1))
        self.active_offsets: List[int] = []
        self.screen_idx = 0
        self.anchor_idx = 0
        self.screening_done = n < 4
        self.edges_to_probe: List[Tuple[int, int]] = []
        self.probe_idx = 0
        self.couplings: Dict[Tuple[int, int], float] = {}
        self.surrogate_cands: List[Tuple[np.ndarray, float]] = []
        self.surrogate_solved = False
        self.surrogate_exact: Optional[bool] = None
        self.solver = ""
        self.edges_probed = 0
        self.surrogate_evals = 0

    def _D(self, u: int, v: int) -> float:
        """Second difference of the square {b, b^u, b^v, b^uv} read from the archive (b = x0)."""
        st, b = self.store, self.x0
        c = []
        for flips in ((u,), (v,), (u, v)):
            y = b.copy()
            for t in flips:
                y[t] ^= 1
            c.append(st.get(y))
        return self.f0 + c[2] - c[0] - c[1]

    def _probe(self, u: int, v: int, op: str) -> bool:
        """Record the coupling of pair (u, v); returns False when the budget does not allow it
        (one evaluation is always kept for the surrogate optimum)."""
        st = self.store
        u, v = (u, v) if u < v else (v, u)
        if (u, v) in self.couplings:
            return True
        cost = st.unresolved_corners(self.x0, u, v)
        if cost > 0 and st.remaining < cost + 1:
            return False
        if cost > 0:
            st.probe_pair(self.x0, u, v, op=op)
            self.edges_probed += 1
        self.couplings[(u, v)] = self._D(u, v) / 4.0
        return True

    def _screen_step(self) -> None:
        n = self.n
        if self.screen_idx >= len(self.candidate_offsets):
            if not self.active_offsets and self.anchor_idx + 1 < len(self.anchors):
                self.anchor_idx += 1
                self.screen_idx = 0
                return
            self.screening_done = True
            edge_set = {(min(i, (i + d) % n), max(i, (i + d) % n)) for d in self.active_offsets for i in range(n)}
            self.edges_to_probe = sorted(edge_set)
            return
        d = self.candidate_offsets[self.screen_idx]
        self.screen_idx += 1
        a = self.anchors[self.anchor_idx]
        u, v = a % n, (a + d) % n
        if u == v:
            return
        if not self._probe(u, v, "offset_screen"):
            self.screen_idx = len(self.candidate_offsets)
            self.anchor_idx = len(self.anchors)
            return
        if abs(self.couplings[(min(u, v), max(u, v))]) > 1e-5 and d not in self.active_offsets:
            self.active_offsets.append(d)

    def _probe_step(self) -> bool:
        """Probe the next unprobed edge; True while an evaluation was spent."""
        while self.probe_idx < len(self.edges_to_probe):
            u, v = self.edges_to_probe[self.probe_idx]
            self.probe_idx += 1
            before = self.store.m
            if not self._probe(u, v, "lattice_edge"):
                self.probe_idx = len(self.edges_to_probe)
                return False
            if self.store.m > before:
                return True
        return False

    def _fields(self) -> np.ndarray:
        h = -self.star / 2.0
        for (u, v), w in self.couplings.items():
            h[u] -= w
            h[v] -= w
        return h

    def _predict(self, x: np.ndarray, h: np.ndarray) -> float:
        t = 1 - 2 * x
        val = self.f0 + float(h @ (t - 1))
        for (u, v), w in self.couplings.items():
            val += w * (t[u] * t[v] - 1)
        return val

    def _solve_surrogate(self) -> None:
        h = self._fields()
        J = {k: w for k, w in self.couplings.items() if abs(w) > 1e-12}
        try:
            x, _ = solve_quadratic(self.n, h, J)
            self.solver = "elimination"
        except SurrogateIntractable:
            x = _anneal(self.n, h, J, self.rng)
            self.solver = "anneal"
        self.surrogate_cands.append((x, self._predict(x, h)))
        self.surrogate_solved = True

    def step(self) -> None:
        st = self.store
        if not self.screening_done:
            self._screen_step()
            return
        if self._probe_step():
            return
        if not self.surrogate_solved:
            self._solve_surrogate()
        while self.surrogate_cands:
            cand, pred = self.surrogate_cands.pop(0)
            if not st.contains(cand):
                f = st.evaluate(cand, op="surrogate_opt", tags="X", pred=pred)
                self.surrogate_evals += 1
                self.surrogate_exact = bool(abs(f - pred) <= 1e-6 * max(1.0, abs(f)))
                return
        cand = self.random_unseen_flip(st.incumbent)
        if cand is not None:
            st.evaluate(cand, op="local_flip", tags="P")
            return
        st.evaluate(self.fresh_random(), op="fallback", tags="P")

    def extra(self) -> Dict:
        return {
            "compl_invariant": self.compl_invariant,
            "active_offsets": list(self.active_offsets),
            "edges_probed": self.edges_probed,
            "surrogate_evals": self.surrogate_evals,
            "surrogate_exact": self.surrogate_exact,
            "solver": self.solver,
        }
