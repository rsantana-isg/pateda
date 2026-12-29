"""Calibrated junction trees: exact clique marginals and max-marginals of a model.

One collect + one distribute pass over a junction tree built from the model's factors
(:func:`~pateda.inference.model_logprob.build_factor_graph`) gives, for **every**
clique at once,

* the **marginal** ``P(x_C)`` (sum-product), and
* the **max-marginal** ``max_{x'} score(x') s.t. x'_C = s`` (max-product), i.e. the
  score of the best completion of each clique configuration -- the quantity the
  current VE-based MPC (``max_product_mpc``: collect + backtrack, one solution) does
  not provide.

It works for any factor graph of bounded treewidth: UMDA/trees/Markov chains/FDA/
MN-FDA, BNs (tabular and decision-graph CPDs; JT-bounded BNs have treewidth <= k by
construction), Kikuchi/MN-EDA (``log Z`` and true marginals of the normalized Gibbs
distribution), and mixtures (marginals only).  ``JunctionTreeIntractable`` (a subclass
of ``MPCIntractable``) is raised when the treewidth makes a cluster table too large.

Construction: variable elimination order (min-fill, or a caller-supplied order such as
the reversed scaffold ``metadata["order"]`` of JT-bounded BNs) -> elimination tree
(cluster of ``v`` = ``v`` + its neighbours at elimination time; parent = cluster of
the earliest-eliminated neighbour; a forest if the model is disconnected).  Messages
are computed in log space; the distribute pass uses Hugin updates (subtracting the
upward message).  Scores are in the model's score units: for a normalized model the
max-marginal is a true ``log P``; for an unnormalized one (Kikuchi) it is
``log P + log Z`` (see ``log_partition``).
"""

from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import logsumexp

from pateda.core.models import Model
from pateda.inference.max_product_mpc import MPCIntractable, _min_fill_order
from pateda.inference.model_logprob import (
    FactorGraph,
    MixtureGraph,
    build_factor_graph,
)


class JunctionTreeIntractable(MPCIntractable):
    """The treewidth of the model (plus forced query cliques) is too high."""


def _embed(vars_sub: Tuple[int, ...], arr: np.ndarray, vars_full: Tuple[int, ...]) -> np.ndarray:
    """Reshape ``arr`` (axes ``vars_sub``, sorted) to broadcast over ``vars_full`` (sorted)."""
    sub = set(vars_sub)
    shape = [arr.shape[vars_sub.index(v)] if v in sub else 1 for v in vars_full]
    return arr.reshape(shape)


class JunctionTree:
    """Junction (elimination) tree of one :class:`FactorGraph` with two-pass inference."""

    def __init__(self, graph: FactorGraph, order_method: str = "min_fill",
                 elimination_order: Optional[Sequence[int]] = None,
                 query_scopes: Optional[Sequence[Sequence[int]]] = None,
                 max_table_size: int = 1 << 22, max_total_entries: int = 1 << 25):
        self.graph = graph
        card = graph.cardinality
        self.card = card
        n = graph.n_vars
        scopes = [tuple(sorted(f.scope)) for f in graph.factors]
        forced = [tuple(sorted(int(v) for v in S)) for S in (query_scopes or [])]
        interaction = scopes + forced

        if elimination_order is not None:
            order = [int(v) for v in elimination_order]
            if sorted(order) != list(range(n)):
                raise ValueError("elimination_order must be a permutation of all variables")
        else:
            if order_method not in ("min_fill", "min_degree"):
                raise ValueError("order_method must be 'min_fill' or 'min_degree'")
            order = _order(interaction, n, order_method)
        self.order = order
        pos = {v: i for i, v in enumerate(order)}

        # ---- elimination tree
        adj = [set() for _ in range(n)]
        for sc in interaction:
            for a in sc:
                adj[a].update(b for b in sc if b != a)
        remaining = set(range(n))
        self.cluster: Dict[int, Tuple[int, ...]] = {}
        self.parent: Dict[int, Optional[int]] = {}
        total = 0
        for v in order:
            nb = adj[v] & remaining
            cl = tuple(sorted(nb | {v}))
            entries = int(np.prod([int(card[u]) for u in cl]))
            total += entries
            if entries > max_table_size or total > max_total_entries:
                raise JunctionTreeIntractable(
                    f"junction tree intractable: variable {v} needs a cluster over "
                    f"{len(cl)} variables ({entries} entries); treewidth too high")
            self.cluster[v] = cl
            self.parent[v] = min(nb, key=pos.__getitem__) if nb else None
            for a in nb:
                adj[a].update(b for b in nb if b != a)
            remaining.discard(v)
        self.children: Dict[int, List[int]] = {v: [] for v in order}
        for v in order:
            if self.parent[v] is not None:
                self.children[self.parent[v]].append(v)
        self.root_of: Dict[int, int] = {}
        for v in reversed(order):
            self.root_of[v] = v if self.parent[v] is None else self.root_of[self.parent[v]]
        self.roots = [v for v in order if self.parent[v] is None]
        self.treewidth = max(len(c) for c in self.cluster.values()) - 1

        # ---- clique potentials (each factor goes to its earliest-eliminated variable)
        self.potential: Dict[int, np.ndarray] = {
            v: np.zeros([int(card[u]) for u in cl]) for v, cl in self.cluster.items()}
        for f, sc in zip(graph.factors, scopes):
            if not sc:
                continue
            host = min(sc, key=pos.__getitem__)
            sv, tab = f.dense(card)
            self.potential[host] = self.potential[host] + _embed(sv, tab, self.cluster[host])
        self._beliefs: Dict[str, Dict[int, np.ndarray]] = {}
        self._tree_total: Dict[str, Dict[int, float]] = {}

    # ------------------------------------------------------------------ passes
    def _calibrate(self, mode: str):
        if mode in self._beliefs:
            return
        red = (lambda a, ax: logsumexp(a, axis=ax)) if mode == "sum" else (lambda a, ax: np.max(a, axis=ax))
        base: Dict[int, np.ndarray] = {}
        up: Dict[int, np.ndarray] = {}
        for v in self.order:                                   # collect: children first
            b = self.potential[v]
            cl = self.cluster[v]
            for c in self.children[v]:
                b = b + _embed(tuple(u for u in self.cluster[c] if u != c), up[c], cl)
            base[v] = b
            up[v] = red(b, cl.index(v))
        belief: Dict[int, np.ndarray] = {}
        for v in reversed(self.order):                         # distribute: parents first
            p = self.parent[v]
            if p is None:
                belief[v] = base[v]
                continue
            cl_p, sep = self.cluster[p], tuple(u for u in self.cluster[v] if u != v)
            drop = tuple(i for i, u in enumerate(cl_p) if u not in sep)
            down = (red(belief[p], drop) if drop else belief[p]) - up[v]
            belief[v] = base[v] + _embed(sep, down, self.cluster[v])
        total = {r: float(red(belief[r], tuple(range(belief[r].ndim)))) for r in self.roots}
        self._beliefs[mode] = belief
        self._tree_total[mode] = total

    # ------------------------------------------------------------------ queries
    @property
    def log_partition(self) -> float:
        """``log Z = log sum_x exp(score(x))`` (0 for a normalized model)."""
        self._calibrate("sum")
        return float(sum(self._tree_total["sum"].values()))

    @property
    def log_max_score(self) -> float:
        """``max_x score(x)`` (``log P`` of the MPC for a normalized model)."""
        self._calibrate("max")
        return float(sum(self._tree_total["max"].values()))

    def _host(self, S: Tuple[int, ...]) -> int:
        best = None
        for v, cl in self.cluster.items():
            if set(S) <= set(cl) and (best is None or len(cl) < len(self.cluster[best])):
                best = v
        if best is None:
            raise ValueError(
                f"variables {S} are not contained in a junction-tree clique; pass them "
                "as query_scopes when building the tree")
        return best

    def _reduce_to(self, mode: str, S: Tuple[int, ...]) -> np.ndarray:
        S = tuple(sorted(int(v) for v in S))
        self._calibrate(mode)
        h = self._host(S)
        cl, b = self.cluster[h], self._beliefs[mode][h]
        drop = tuple(i for i, u in enumerate(cl) if u not in S)
        if not drop:
            return b
        return logsumexp(b, axis=drop) if mode == "sum" else np.max(b, axis=drop)

    def log_marginal(self, S: Sequence[int]) -> np.ndarray:
        """``log P(x_S = s)`` (normalized by ``Z``), axes in increasing variable order."""
        S = tuple(sorted(int(v) for v in S))
        h = self._host(S)
        out = self._reduce_to("sum", S)
        return out - self._tree_total["sum"][self.root_of[h]]

    def marginal(self, S: Sequence[int]) -> np.ndarray:
        """``P(x_S = s)`` as a tensor with axes ``S`` in increasing variable order."""
        return np.exp(self.log_marginal(S))

    def max_marginal(self, S: Sequence[int]) -> np.ndarray:
        """Score of the best completion, ``max_{x'} score(x') s.t. x'_S = s`` (log
        scale, score units), axes in increasing variable order."""
        S = tuple(sorted(int(v) for v in S))
        h = self._host(S)
        out = self._reduce_to("max", S)
        others = sum(t for r, t in self._tree_total["max"].items() if r != self.root_of[h])
        return out + others


def _order(interaction, n, method):
    from pateda.inference.max_product_mpc import _min_degree_order
    fn = _min_fill_order if method == "min_fill" else _min_degree_order
    facs = [SimpleNamespace(vars=list(sc)) for sc in interaction if len(sc) > 0]
    order = fn(facs)
    seen = set(order)
    return order + [v for v in range(n) if v not in seen]      # variables in no factor


class MixtureJunctionTree:
    """One junction tree per mixture component; marginals combine as ``sum_k w_k P_k``."""

    def __init__(self, graph: MixtureGraph, **kw):
        self.graph = graph
        self.trees = [JunctionTree(c, **kw) for c in graph.components]
        self.log_weights = graph.log_weights
        self.treewidth = max(t.treewidth for t in self.trees)

    @property
    def log_partition(self) -> np.ndarray:
        return np.array([t.log_partition for t in self.trees])

    def marginal(self, S: Sequence[int]) -> np.ndarray:
        w = np.exp(self.log_weights)
        return sum(wk * t.marginal(S) for wk, t in zip(w, self.trees))

    def log_marginal(self, S: Sequence[int]) -> np.ndarray:
        return np.log(np.maximum(self.marginal(S), 1e-300))

    def max_marginal(self, S):
        raise NotImplementedError(
            "max-marginals of a mixture are not decomposable over components; "
            "use the per-component trees (MixtureJunctionTree.trees[k])")

    log_max_score = property(lambda self: (_ for _ in ()).throw(
        NotImplementedError("max score of a mixture is not available")))


def build_junction_tree(model_or_graph, cardinality: Optional[np.ndarray] = None,
                        order_method: str = "min_fill",
                        elimination_order: Optional[Sequence[int]] = None,
                        query_scopes: Optional[Sequence[Sequence[int]]] = None,
                        max_table_size: int = 1 << 22):
    """Junction tree of a model (or of an already built factor graph).

    ``query_scopes`` are variable sets that must lie inside a single cluster (so their
    marginals / max-marginals can be queried); factor scopes are always covered.
    ``elimination_order`` is only valid for a single (non-mixture) model.
    """
    g = (model_or_graph if isinstance(model_or_graph, (FactorGraph, MixtureGraph))
         else build_factor_graph(model_or_graph, cardinality))
    kw = dict(order_method=order_method, query_scopes=query_scopes,
              max_table_size=max_table_size)
    if isinstance(g, MixtureGraph):
        if elimination_order is not None:
            raise ValueError("elimination_order is not supported for mixtures")
        return MixtureJunctionTree(g, **kw)
    return JunctionTree(g, elimination_order=elimination_order, **kw)


def normalized_logprob(graph, X: np.ndarray) -> np.ndarray:
    """Log-probability under the *normalized* distribution of an unnormalized graph
    (``score - log Z``); mixtures normalize each component separately."""
    if isinstance(graph, MixtureGraph):
        cols = []
        for lw, c in zip(graph.log_weights, graph.components):
            lz = 0.0 if c.normalized else JunctionTree(c).log_partition
            cols.append(lw + c.logprob(X) - lz)
        T = np.stack(cols, axis=1)
        m = T.max(axis=1)
        return m + np.log(np.exp(T - m[:, None]).sum(axis=1))
    return graph.logprob(X) - JunctionTree(graph).log_partition
