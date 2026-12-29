"""Graph-driven factorized model for POM optimizers (binary variables).

An undirected edge set (typically probe-confirmed interactions) is oriented into a
DAG with the degeneracy ordering (every variable has at most ``degeneracy`` parents,
capped by ``max_parents``: the weakest edges are dropped until the cap holds), and the
conditional tables ``P(x_v | parents)`` are fitted from a *weighted archive*.  The result
is a standard :class:`pateda.core.models.FactorizedModel`, so every pateda tool applies
unchanged: ``compute_model_mpc``, ``compute_kmpc``, ``SampleFDA``,
``SampleDifferentCliquePartial``, ``factorized_config_logprob``.
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pateda.core.models import FactorizedModel
from pateda.inference.model_mpc import compute_model_mpc, factorized_config_logprob


def orient_edges(n: int, edges: Sequence[Tuple[int, int, float]], max_parents: int
                 ) -> Tuple[List[int], List[List[int]], List[Tuple[int, int, float]]]:
    """Degeneracy orientation.  Returns ``(order, parents, dropped_edges)`` where
    ``order`` lists variables roots-first and ``parents[v]`` are earlier neighbours."""
    strength: Dict[Tuple[int, int], float] = {}
    for i, j, s in edges:
        if i != j:
            strength[(min(i, j), max(i, j))] = float(s)
    dropped: List[Tuple[int, int, float]] = []
    while True:
        adj = [set() for _ in range(n)]
        for (i, j) in strength:
            adj[i].add(j)
            adj[j].add(i)
        deg = [len(a) for a in adj]
        alive = [True] * n
        removal: List[int] = []
        for _ in range(n):
            v = min((u for u in range(n) if alive[u]), key=lambda u: (deg[u], u))
            alive[v] = False
            removal.append(v)
            for u in adj[v]:
                if alive[u]:
                    deg[u] -= 1
        order = removal[::-1]
        pos = {v: k for k, v in enumerate(order)}
        parents = [sorted(u for u in adj[v] if pos[u] < pos[v]) for v in range(n)]
        worst = max(range(n), key=lambda v: len(parents[v]))
        if len(parents[worst]) <= max_parents:
            return order, parents, dropped
        cand = [((min(worst, p), max(worst, p))) for p in parents[worst]]
        e = min(cand, key=lambda k: strength[k])
        dropped.append((e[0], e[1], strength.pop(e)))


class POMModel:
    """Fitted model + the pateda calls the optimizers need."""

    def __init__(self, n: int, order, parents, fdm: FactorizedModel, dropped=(), counts=None):
        self.n = n
        self.order = list(order)
        self.parents = parents
        self.fdm = fdm
        self.dropped = list(dropped)
        self.card = np.full(n, 2, dtype=int)
        self.counts = list(counts) if counts is not None else []

    # -- construction -------------------------------------------------------
    @classmethod
    def fit(cls, n: int, edges: Sequence[Tuple[int, int, float]], X: np.ndarray, w: np.ndarray,
            max_parents: int = 8, alpha: float = 1.0) -> "POMModel":
        order, parents, dropped = orient_edges(n, edges, max_parents)
        return cls.from_dag(n, order, parents, X, w, alpha, dropped, len(edges) - len(dropped))

    @classmethod
    def from_dag(cls, n: int, order, parents, X: np.ndarray, w: np.ndarray, alpha: float = 1.0,
                 dropped=(), n_edges: Optional[int] = None) -> "POMModel":
        """Fit the conditional tables of an explicit DAG (``order`` roots-first, ``parents[v]``
        earlier variables), e.g. a sequence-defined Markov-k model."""
        width = 2 + max((len(p) for p in parents), default=0) + 1
        rows = np.zeros((n, width), dtype=int)
        tables: List[np.ndarray] = []
        counts: List[np.ndarray] = []
        X = np.asarray(X, dtype=int)
        w = np.asarray(w, dtype=float)
        sw = float(w.sum())
        # posterior counts use the Kish effective sample size, not the raw weight mass
        ess_scale = sw / max(float((w ** 2).sum()), 1e-300) if sw > 0 else 1.0
        for r, v in enumerate(order):
            pa = parents[v]
            rows[r, 0] = len(pa)
            rows[r, 1] = 1
            rows[r, 2:2 + len(pa)] = pa
            rows[r, 2 + len(pa)] = v
            if pa:
                pidx = (X[:, pa] << np.arange(len(pa))).sum(axis=1)
            else:
                pidx = np.zeros(X.shape[0], dtype=int)
            cnt = np.bincount(pidx * 2 + X[:, v], weights=w,
                              minlength=2 * (1 << len(pa))).reshape(1 << len(pa), 2) + alpha
            tables.append(cnt / cnt.sum(axis=1, keepdims=True))
            counts.append((cnt - alpha) * ess_scale + alpha)
        fdm = FactorizedModel(structure=rows, parameters=tables,
                              metadata={"model_type": "FDA", "edges": n_edges})
        return cls(n, order, parents, fdm, dropped, counts)

    def sample_posterior(self, rng: np.random.Generator) -> "POMModel":
        """Draw a Dirichlet (Beta) posterior sample of conditional tables."""
        sampled_tables = []
        for cnt in self.counts:
            gam = rng.gamma(np.maximum(cnt, 1e-6), 1.0)
            sampled_tables.append(gam / gam.sum(axis=1, keepdims=True))
        fdm = FactorizedModel(structure=self.fdm.structure.copy(), parameters=sampled_tables,
                              metadata={"model_type": "FDA", "sample": True})
        return POMModel(self.n, self.order, self.parents, fdm, self.dropped, self.counts)

    def optimistic_model(self, c_ucb: float = 1.0) -> "POMModel":
        """Optimistic tables ``log p + c_ucb * sd(p) / p`` (delta-method sd of log p).

        For binary variables sd(p0) == sd(p1), so the rarer state gets the larger bonus and the
        table argmax (hence the MPC) can actually change; adding the same amount to both states
        would only shrink toward 0.5."""
        opt_tables = []
        for cnt in self.counts:
            tot = cnt.sum(axis=1, keepdims=True)
            p = cnt / tot
            sd = np.sqrt(p * (1.0 - p) / (tot + 1.0))
            lp = np.log(p) + c_ucb * sd / p
            lp -= lp.max(axis=1, keepdims=True)
            q = np.exp(lp)
            opt_tables.append(q / q.sum(axis=1, keepdims=True))
        fdm = FactorizedModel(structure=self.fdm.structure.copy(), parameters=opt_tables,
                              metadata={"model_type": "FDA", "optimistic": True})
        return POMModel(self.n, self.order, self.parents, fdm, self.dropped, self.counts)

    # -- pateda tools -------------------------------------------------------
    def logprob(self, x) -> float:
        return factorized_config_logprob(self.fdm.structure, self.fdm.parameters,
                                         self.card, np.asarray(x, dtype=int))

    def logprob_batch(self, X) -> np.ndarray:
        """Vectorised ``logprob`` of the rows of ``X``."""
        X = np.asarray(X, dtype=int).reshape(-1, self.n)
        lp = np.zeros(len(X))
        for r, v in enumerate(self.order):
            pa = self.parents[v]
            idx = (X[:, pa] << np.arange(len(pa))).sum(axis=1) if pa else 0
            lp += np.log(np.asarray(self.fdm.parameters[r])[idx, X[:, v]])
        return lp

    def mpc(self) -> np.ndarray:
        return np.asarray(compute_model_mpc(self.fdm, self.card), dtype=int)

    def conditional_mpc(self, assign) -> np.ndarray:
        """Most probable configuration with ``x[v] = s`` for ``assign = {v: s}`` (exact).

        The rows of the clamped variables keep only the probability of the clamped state
        (unnormalised, ``P(s | pa)``), so the max-product value includes that factor."""
        tabs = [np.array(t, dtype=float) for t in self.fdm.parameters]
        for r in range(self.fdm.structure.shape[0]):
            v = int(self.fdm.structure[r, 2 + int(self.fdm.structure[r, 0])])
            if v in assign:
                keep = tabs[r][:, int(assign[v])].copy()
                tabs[r][:] = 0.0
                tabs[r][:, int(assign[v])] = keep
        fdm = FactorizedModel(structure=self.fdm.structure, parameters=tabs,
                              metadata={"model_type": "FDA"})
        x = np.asarray(compute_model_mpc(fdm, self.card), dtype=int)
        for v, sv in assign.items():
            x[v] = sv
        return x

    def band_width(self) -> int:
        """Width ``w`` of the band of this DAG: every parent of a variable lies within the ``w``
        positions that precede it in ``order`` (0 for a univariate model)."""
        pos = {v: p for p, v in enumerate(self.order)}
        return max((pos[v] - min(pos[u] for u in pa)
                    for v, pa in enumerate(self.parents) if pa), default=0)

    def kmpc(self, k: int) -> np.ndarray:
        """The ``k`` most probable configurations, **exact**.

        Band models (Markov-``k`` over a variable sequence, the POM-MK family) are solved by
        an exact list-Viterbi over the sequence (:func:`pateda.pom.mk.top_configs`, state =
        values of the last ``w`` variables).  The generic ``compute_kmpc`` factor engine is
        *not* exact on overlapping band structures (it can miss the true MPC), so it is used
        only for other DAGs whose band is too wide for the Viterbi state (``w > 14``).
        """
        w = self.band_width()
        if w <= 14:
            from .mk import top_configs
            tops = top_configs(self, w, int(k))
            return np.asarray([x for _, x in tops], dtype=int).reshape(-1, self.n)
        from pateda.inference.kmpc import compute_kmpc
        joint = []
        for r in range(self.fdm.structure.shape[0]):
            n_pa = int(self.fdm.structure[r, 0])
            t = np.asarray(self.fdm.parameters[r])
            j = t.reshape((2,) * (n_pa + 1)).transpose(list(range(n_pa - 1, -1, -1)) + [n_pa])
            joint.append(j)
        m = FactorizedModel(structure=self.fdm.structure, parameters=joint,
                            metadata={"model_type": "FDA"})
        return np.asarray(compute_kmpc(m, self.card, k).configurations, dtype=int)

    def sample(self, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        from pateda.sampling.fda import SampleFDA
        return np.asarray(SampleFDA(n_samples=n).sample(self.n, self.fdm, self.card, rng=rng), dtype=int)

    def partial_sample(self, x, rng: np.random.Generator, k: int = 1,
                       forbid_current: bool = True, clique_selection: str = "uniform") -> np.ndarray:
        """Resample ``k`` cliques ``{Pa(v), v}`` of ``x`` from the model tables."""
        from pateda.sampling.partial import SampleDifferentCliquePartial
        s = SampleDifferentCliquePartial(n_samples=1, k=k, forbid_current=forbid_current,
                                         clique_selection=clique_selection)
        out = s.sample(self.n, self.fdm, self.card, aux_pop=np.asarray(x, dtype=int).reshape(1, -1),
                       rng=rng)
        return np.asarray(out, dtype=int).reshape(-1)
