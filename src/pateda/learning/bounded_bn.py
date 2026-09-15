"""Bounded-treewidth ("junction-tree") BN learning for BN-based EDAs.

This is the library home of the Phase-2 MI **k-tree scaffold** learner (idea #2 of
``docs/BN_bounded_clique_learning.md``, validated in
``docs/BN_treewidth_phase012_results.md``).  A k-tree scaffold, built from the same
pairwise-MI statistic used by the fast BN learners, restricts every variable's
parent search to the k-clique it attaches to, so every family lies inside a
scaffold clique of size <= k+1.  Because a k-tree is already triangulated, the
learned BN's moral graph is a subgraph of the k-tree and its **treewidth is <= k by
construction** -- the guarantee that mutual-information candidate restriction alone
could not give.  A junction tree is therefore obtained "for free" (no
moralize/triangulate step), which is why the resulting EDAs are the *junction-tree*
family (``JT_*`` in :mod:`pateda.algorithms.discrete`).

The same code path serves every ``bayes_nets`` DAG learner (BIC/K2 greedy,
decision-tree/graph local structure, SARTRE, PC-Stable, ...), since they all
restrict candidates through ``(permutation, interaction_matrix)``.

These functions/classes used to live in ``scripts/hboa_bounded_tw.py`` (which now
re-exports them for backward compatibility); they were promoted into the library so
the bounded/junction-tree BN-EDAs can be first-class, importable algorithms
alongside the original unbounded BN-EDAs (see ``docs/BN_EDA_naming_analysis.md``).

Exports
-------
build_mi_ktree(mi, k)          -> (ktree_adj, order, candidate_parents)
treewidth_via_order(adj, order)-> guaranteed treewidth witnessed by the scaffold
bounded_bn_learn(data, card, method, k, **variant_kwargs) -> (adj, cpds, ktree, order)
LearnBoundedBN                 -> a pateda LearningMethod for end-to-end EDA use
VARIANT_KW, BN_EDA_KW          -> per-variant bayes_nets kwargs
"""
from itertools import combinations

import numpy as np

from pateda.core.components import LearningMethod
from pateda.core.models import BayesianNetworkModel


def build_mi_ktree(mi, k):
    """MI-guided k-tree: introduce variables high-MI-degree first, attach each
    new node to the existing k-clique with which it shares the most MI.

    Returns (ktree adjacency, introduction order, {var: attach-clique parents}).
    Guarantee: a DAG whose parents come from candidate_parents has treewidth<=k.
    """
    mi = np.asarray(mi, dtype=float).copy()
    np.fill_diagonal(mi, 0.0)
    n = mi.shape[0]
    k = max(1, min(int(k), n - 1))
    order = list(np.argsort(mi.sum(axis=1))[::-1].astype(int))   # hubs first

    ktree = np.zeros((n, n), dtype=int)
    candidate_parents = {int(v): [] for v in range(n)}
    n_init = min(k + 1, n)
    init = [int(order[j]) for j in range(n_init)]
    for a in range(n_init):
        for b in range(a):
            ktree[init[a], init[b]] = ktree[init[b], init[a]] = 1
        candidate_parents[init[a]] = init[:a]

    k_cliques = ([tuple(sorted(c)) for c in combinations(init, k)]
                 if n_init >= k and k > 0 else [])

    for j in range(n_init, n):
        u = int(order[j])
        if k_cliques:
            # attach to the k-clique sharing the most MI with u
            best_c, best_w = k_cliques[0], -np.inf
            for c in k_cliques:
                w = float(mi[u, list(c)].sum())
                if w > best_w:
                    best_w, best_c = w, c
            parents = list(best_c)
        else:
            parents = init[:k]
        candidate_parents[u] = parents
        for x in parents:
            ktree[u, x] = ktree[x, u] = 1
        for x in parents:
            nc = tuple(sorted(set(parents) - {x} | {u}))
            if len(nc) == k:
                k_cliques.append(nc)

    return ktree, np.asarray(order, dtype=int), candidate_parents


def treewidth_via_order(adj, order):
    """Treewidth of the MORAL graph witnessed by eliminating in reverse
    introduction order.

    For a BN whose families lie inside k-tree cliques, eliminating the moral
    graph in the scaffold's reverse order gives max induced clique <= k+1, so
    this returns the *guaranteed* treewidth (unlike the min-fill heuristic,
    which can overestimate by a little on dense-but-bounded graphs)."""
    adj = np.asarray(adj)
    n = adj.shape[0]
    # Moral graph: skeleton + edges between co-parents of every node.
    nb = {v: set(np.where((adj[v] | adj[:, v]) != 0)[0]) for v in range(n)}
    for v in range(n):
        pa = list(np.where(adj[:, v] != 0)[0])
        for a in pa:
            nb[a].update(p for p in pa if p != a)
    pos = {int(v): i for i, v in enumerate(np.asarray(order, dtype=int))}
    maxc = 1
    for v in sorted(range(n), key=lambda x: -pos[x]):     # last introduced first
        earlier = [u for u in nb[v] if pos[u] < pos[v]]
        maxc = max(maxc, len(earlier) + 1)
        for a in earlier:                                  # fill remaining clique
            nb[a].update(x for x in earlier if x != a)
        for u in nb:
            nb[u].discard(v)
    return maxc - 1


def bounded_bn_learn(data, card, method, k, *, alpha=1.0, max_parents=6,
                     sample_weights=None, **variant_kwargs):
    """Learn a treewidth-<=k BN structure for one selected population.

    ``method`` is any ``bayes_nets`` DAG-learning method (e.g. "bic", "k2",
    "k2_pen", "stable_pc", "sartre", "dt", "dg", "dg_ndg"); ``variant_kwargs``
    carries the per-variant knobs (local_structure, fast_local_scoring,
    max_leaves, split_score, ...).

    Returns ``(adjacency, cpds, ktree, order)``.
    """
    from bayes_nets.bayesian_network import BayesianNetwork
    from bayes_nets.polytree_learning import _pairwise_mutual_information
    data = np.asarray(data, dtype=int)
    card = np.asarray(card, dtype=int)
    n = data.shape[1]

    mi = np.asarray(_pairwise_mutual_information(data, card, sample_weights),
                    dtype=float)
    ktree, order, _ = build_mi_ktree(mi, k)

    bn = BayesianNetwork(n_vars=n, cardinality=card)
    fit_kwargs = dict(method=method, max_parents=min(int(max_parents), int(k)),
                      alpha=alpha, limit_table_size=False,
                      sample_weights=sample_weights,
                      interaction_matrix=ktree, permutation=order)
    fit_kwargs.update(variant_kwargs)
    bn.fit(data, **fit_kwargs)
    # Guarantee a samplable DAG: constraint-based learners (e.g. stable_pc) can
    # return a cyclic CPDAG even under a permutation.  Break the cycles and
    # re-estimate the CPDs.  The repair only re-orients the (k-tree-restricted)
    # skeleton, so the treewidth stays <= k.
    if not bn.is_dag():
        from pateda.learning.ebna import _acyclic_orientation
        bn.set_structure(_acyclic_orientation(bn.to_adjacency_matrix()))
        bn.learn_parameters(data, alpha=alpha, sample_weights=sample_weights)
    return bn.to_adjacency_matrix(), bn.cpds, ktree, order


# Backwards-compatible alias: the learn function was always method-generic and
# was historically named after HBOA-Light, where it was first prototyped.
bounded_hboa_learn = bounded_bn_learn


# Per-variant decision-graph kwargs (mirrors the HBOA_Light_A* wrappers).
VARIANT_KW = {
    "A1_dt":   dict(method="dt",     local_structure="dt"),
    "A2_dg":   dict(method="dg",     local_structure="dg"),
    "A3_fast": dict(method="dg",     local_structure="dg", fast_local_scoring=True),
    "A4_mdl":  dict(method="dg",     local_structure="dg", max_leaves=32,
                    split_score="mdl"),
    "A5_ndg":  dict(method="dg_ndg", local_structure="dg"),
}

# The full report BN-EDA set -> bayes_nets method for the bounded scaffold.
# All are DAG learners that honour (permutation, interaction_matrix), so the
# k-tree scaffold gives every one a guaranteed treewidth <= k.  LFDA shares the
# BIC greedy search with EBNA_BIC (they differ only by warm-start, which does
# not apply to a single learn); PC only *removes* edges from the k-tree
# skeleton, so its result stays a subgraph of the scaffold.
BN_EDA_KW = {
    "EBNA_BIC":   dict(method="bic"),
    "EBNA_K2":    dict(method="k2_pen"),
    "EBNA_PC":    dict(method="stable_pc"),
    "LFDA":       dict(method="bic"),
    "BOA":        dict(method="k2"),
    "SARTRE":     dict(method="sartre"),
    "A1_dt":      dict(method="dt",     local_structure="dt"),
    "A2_dg":      dict(method="dg",     local_structure="dg"),
    "A3_fast":    dict(method="dg",     local_structure="dg", fast_local_scoring=True),
    "A4_mdl":     dict(method="dg",     local_structure="dg", max_leaves=32,
                       split_score="mdl"),
    "A5_ndg":     dict(method="dg_ndg", local_structure="dg"),
}


class LearnBoundedBN(LearningMethod):
    """A pateda LearningMethod that learns a treewidth-<=k BN each generation via
    the MI k-tree scaffold, for any ``bayes_nets`` ``method``.

    Pair with :class:`~pateda.sampling.bayesian_network.SampleBayesianNetwork`
    (tabular methods: bic/k2/k2_pen/stable_pc/sartre) or
    :class:`~pateda.sampling.bayesian_network.SampleLocalStructureBN`
    (decision-graph/tree methods: dt/dg/dg_ndg).  Wrap the sampler in
    :class:`~pateda.sampling.bounded_bn_mpc.SampleBNWithMPC` for the
    MPC-injecting ("_MPC") variants.
    """

    def __init__(self, method="dg", k=8, max_parents=6, alpha=1.0,
                 local_structure=None, **variant_kwargs):
        self.method = method
        self.k = int(k)
        self.max_parents = int(max_parents)
        self.alpha = float(alpha)
        self.local_structure = local_structure
        self.variant_kwargs = variant_kwargs

    def learn(self, generation, n_vars, cardinality, population, fitness,
              **params):
        from pateda.learning.utils.weights import normalize_probabilities
        data = np.asarray(population, dtype=int)
        card = np.asarray(cardinality, dtype=int)
        sw = normalize_probabilities(params.get("p"), data.shape[0])
        kw = dict(self.variant_kwargs)
        if self.local_structure is not None:
            kw["local_structure"] = self.local_structure
        adj, cpds, _, _ = bounded_bn_learn(
            data, card, method=self.method, k=self.k, alpha=self.alpha,
            max_parents=self.max_parents, sample_weights=sw, **kw)
        return BayesianNetworkModel(
            structure=adj, parameters=cpds,
            metadata={"generation": generation, "model_type": "BoundedBN",
                      "method": self.method, "treewidth_bound": self.k})
