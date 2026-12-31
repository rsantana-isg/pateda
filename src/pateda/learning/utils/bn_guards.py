"""Candidate-parent screening and treewidth guard for Bayesian-network EDAs.

* :func:`mi_top_k_mask` - symmetric top-K mutual-information candidate-parent mask
  (passed to ``bayes_nets`` through ``interaction_matrix``), computed with the
  compiled pairwise-MI kernel when available.
* :func:`enforce_treewidth` - guarantees the moralised graph of a learned DAG has
  treewidth <= ``k`` by removing the lowest-MI arcs from over-wide elimination
  cliques (the width certificate is a min-fill elimination ordering, so the
  guarantee is an upper bound on the true treewidth).
* :class:`LFDABICScoringMethod` - exact bit-form LFDA score
  ``-M * H(B, D) - alpha * PA * log2(M)``.

References:
- Behjati, S., & Beigy, H. (2020). Improved K2 algorithm for Bayesian network
  structure learning. Engineering Applications of AI, 91, 103617.
- Muehlenbein, H., & Mahnig, T. (1999). FDA - a scalable evolutionary algorithm
  for the optimization of additively decomposed functions. Evol. Comput. 7(4).
- Bodlaender, H. L., & Koster, A. M. C. A. (2010). Treewidth computations I:
  upper bounds. Information and Computation, 208(3), 259-275.
"""

from typing import List, Optional

import numpy as np
from bayes_nets import BICScoringMethod

from pateda.learning.utils.mnfda_fast import compute_mi_matrix_fast
from pateda.learning.utils.weights import count_weights_from_p


def mi_matrix(data: np.ndarray, cardinality: np.ndarray, p: Optional[np.ndarray] = None) -> np.ndarray:
    """Symmetric pairwise MI matrix (bits) with a zero diagonal."""
    w = count_weights_from_p(p, data.shape[0]) if p is not None else None
    mi = np.asarray(compute_mi_matrix_fast(data, cardinality, w), dtype=float)
    mi = np.maximum(mi, mi.T)
    np.fill_diagonal(mi, 0.0)
    return mi


def mi_top_k_mask(mi: np.ndarray, top_k: int, base: Optional[np.ndarray] = None) -> np.ndarray:
    """Symmetric 0/1 mask keeping, for each variable, its ``top_k`` MI neighbours.

    The mask is the union (i keeps j or j keeps i), so a parent can be proposed
    from either side.  ``base`` (optional 0/1 matrix) is AND-ed in.
    """
    n = mi.shape[0]
    k = max(1, min(int(top_k), n - 1))
    mask = np.zeros((n, n), dtype=int)
    order = np.argsort(-mi, axis=1, kind="stable")
    for i in range(n):
        picked = [j for j in order[i] if j != i][:k]
        mask[i, picked] = 1
    mask = ((mask + mask.T) > 0).astype(int)
    np.fill_diagonal(mask, 0)
    if base is not None:
        mask = mask * (np.asarray(base) != 0)
    return mask


def moral_graph(adj: np.ndarray):
    """Moralised undirected graph (networkx) of the DAG ``adj[u, v] = 1 <=> u -> v``."""
    import networkx as nx
    n = adj.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for v in range(n):
        pa = np.flatnonzero(adj[:, v])
        for u in pa:
            G.add_edge(int(u), v)
        for a in range(len(pa)):
            for b in range(a + 1, len(pa)):
                G.add_edge(int(pa[a]), int(pa[b]))
    return G


def treewidth_upper_bound(adj: np.ndarray):
    """(width, widest bag) of a min-fill tree decomposition of the moral graph."""
    from networkx.algorithms.approximation import treewidth_min_fill_in
    width, tree = treewidth_min_fill_in(moral_graph(np.asarray(adj)))
    bags = list(tree.nodes)
    widest = max(bags, key=len) if bags else frozenset()
    return int(width), set(widest)


def enforce_treewidth(adj: np.ndarray, k: int, mi: Optional[np.ndarray] = None) -> np.ndarray:
    """Remove arcs until the min-fill treewidth bound of the moral graph is <= ``k``.

    While a bag of the decomposition has more than ``k + 1`` variables, the
    lowest-MI DAG arc with both ends in that bag is deleted (falling back to the
    lowest-MI arc touching the bag when the bag is closed only by fill-in edges).
    """
    adj = np.array(adj, dtype=int)
    if k < 1:
        raise ValueError("max_treewidth must be >= 1")
    score = np.zeros(adj.shape) if mi is None else np.asarray(mi, dtype=float)
    while True:
        width, bag = treewidth_upper_bound(adj)
        if width <= k:
            return adj
        b = sorted(bag)
        arcs = [(u, v) for u in b for v in b if adj[u, v]]
        if not arcs:
            arcs = [(u, v) for u, v in zip(*np.nonzero(adj)) if u in bag or v in bag]
        u, v = min(arcs, key=lambda e: (score[e[0], e[1]], e))
        adj[u, v] = 0


class LFDABICScoringMethod(BICScoringMethod):
    """Exact bit-form LFDA score: ``-M * H(B, D) - alpha * PA * log2(M)``.

    ``H(B, D) = sum_i H(X_i | Pa_i)`` is the maximum-likelihood conditional entropy
    in bits, ``M`` the sample size, ``PA = sum_i (r_i - 1) * prod_{p in Pa_i} r_p``
    the number of free CPD parameters (``2**|Pa_i|`` for binary variables, per
    Muehlenbein & Mahnig 1999, Eq. 1.21) and ``weight`` (paper ``alpha``) the
    penalty weight (``weight=0.5`` recovers Schwarz's BIC in bits).
    """

    def __init__(self, weight: float = 1.0, alpha: float = 1.0,
                 sample_weights: Optional[np.ndarray] = None) -> None:
        super().__init__(alpha=alpha, sample_weights=sample_weights)
        self.weight = float(weight)
        self._sw = None if sample_weights is None else np.asarray(sample_weights, dtype=float)

    def local_score(self, var: int, parents: List[int], data: np.ndarray,
                    cardinality: np.ndarray) -> float:
        M = data.shape[0]
        pa_card = 1
        for p in parents:
            pa_card *= int(cardinality[p])
        n_params = (int(cardinality[var]) - 1) * pa_card

        # Fast path: use bayes_nets native tabular_ll_score (in nats, alpha=0)
        # divided by ln(2) to obtain exact -M * H(X_var | Pa_var) in bits.
        if pa_card < (1 << 20):
            from bayes_nets import _native
            data_T, card_i64, w_f64 = self._get_native_arrays(data, cardinality)
            pa_arr = np.asarray(parents, dtype=np.int64)
            ll_nats = float(_native.tabular_ll_score(data_T, card_i64, int(var), pa_arr, w_f64, 0.0))
            return float(ll_nats / np.log(2.0) - self.weight * n_params * np.log2(M))

        w = np.ones(M) if self._sw is None else self._sw * M
        x = data[:, var].astype(np.int64)
        if pa_card < (1 << 60):
            pa = np.zeros(M, dtype=np.int64)
            for p in parents:
                pa = pa * int(cardinality[p]) + data[:, p].astype(np.int64)
            _, pa = np.unique(pa, return_inverse=True)
        else:
            _, pa = np.unique(data[:, parents], axis=0, return_inverse=True)
        _, xi = np.unique(x, return_inverse=True)
        n_x = int(xi.max()) + 1
        joint = np.bincount(pa * n_x + xi, weights=w, minlength=(int(pa.max()) + 1) * n_x)
        joint = joint.reshape(-1, n_x)
        marg = joint.sum(axis=1, keepdims=True)
        nz = joint > 0
        ent = -np.sum(joint[nz] * np.log2(joint[nz] / np.broadcast_to(marg, joint.shape)[nz]))
        return float(-ent - self.weight * n_params * np.log2(M))


def candidate_mask(data, cardinality, p, top_k, base=None):
    """``interaction_matrix`` restricting candidate parents to the top-K MI neighbours."""
    return mi_top_k_mask(mi_matrix(data, cardinality, p), top_k, base)


def guard_treewidth(bn, data, cardinality, p, max_treewidth, alpha, sample_weights, mi=None):
    """Enforce ``max_treewidth`` on a fitted ``bayes_nets`` network (re-fits CPDs if arcs
    were removed).  Returns the width certificate (min-fill upper bound) after repair."""
    adj = np.asarray(bn.to_adjacency_matrix(), dtype=int)
    if mi is None:
        mi = mi_matrix(data, cardinality, p)
    fixed = enforce_treewidth(adj, max_treewidth, mi)
    if not np.array_equal(fixed, adj):
        bn.set_structure(fixed)
        bn.learn_parameters(data, alpha=alpha, sample_weights=sample_weights)
    return treewidth_upper_bound(fixed)[0]
