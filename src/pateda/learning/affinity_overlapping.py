"""
Overlapping Affinity-Propagation EDA learner (AffEDA-Overlapping).

Standard Aff_EDA (Santana, Larranaga & Lozano, 2010) partitions the variables into
DISJOINT clusters (a marginal product model), severing the dependencies of boundary
variables on overlapping epistatic landscapes (e.g. overlapping Trap-5).  This
learner runs an overlapping affinity-propagation variant
(:mod:`pateda.learning.overlapping_ap`) to obtain clusters that may share
variables, and links them into a **junction forest** with the running-intersection
property (:func:`~pateda.learning.overlapping_ap.clusters_to_junction_forest`), so
the resulting :class:`~pateda.core.models.FactorizedModel` is sampled exactly by
PLS (``SampleFDA``) or with the exact most probable configuration
(``SampleFDAWithMPC``).

Options
-------
* ``method``: ``"softmax"`` (soft-membership AP) or ``"margin"`` (net-affinity
  margin AP).
* ``n_init``: multi-initialisation - AP is run with several preference scalings and
  the clustering of highest within-cluster MI mass is kept.
* ``sparse``: AffEDA-Sparse pre-processing - the variables are split into the
  connected components of a multiple-testing-corrected sparse dependency graph and
  AP is run per component (components that already fit in ``max_clique_size`` are a
  single cluster).

References:
- Santana, R., Larranaga, P., & Lozano, J. A. (2010). Learning factorizations in
  estimation of distribution algorithms using affinity propagation. Evolutionary
  Computation, 18(4), 515-546.
- Ding, S., et al. (2010) and Wang, S., & Gao, L. (2010) for the overlapping AP
  variants used here.
"""

from typing import Any, List, Optional, Set

import numpy as np

from pateda.core.components import LearningMethod
from pateda.core.models import FactorizedModel
from pateda.learning.overlapping_ap import (
    clusters_to_junction_forest,
    overlapping_ap_fuzzy_softmax,
    overlapping_ap_margin,
)
from pateda.learning.utils.mnfda_fast import (
    compute_clique_tables_fast,
    compute_mi_matrix_fast,
    corrected_adjacency,
)
from pateda.learning.utils.weights import count_weights_from_p


def _mi_mass(clusters: List[Set[int]], mi: np.ndarray) -> float:
    total = 0.0
    for c in clusters:
        idx = sorted(c)
        if len(idx) > 1:
            total += float(np.triu(mi[np.ix_(idx, idx)], 1).sum())
    return total


class LearnAffinityOverlapping(LearningMethod):
    """Learn an overlapping-AP junction-forest factorization (see module docstring)."""

    def __init__(self, max_clique_size: int = 5, method: str = "softmax", k_max: int = 8,
                 n_init: int = 1, sparse: bool = False, threshold: float = 0.05,
                 correction: str = "fdr_bh", alpha: float = 1.0, prior: bool = True,
                 random_state: Optional[int] = None):
        if method not in ("softmax", "margin"):
            raise ValueError("method must be 'softmax' or 'margin'")
        self.max_clique_size = int(max_clique_size)
        self.method = method
        self.k_max = int(k_max)
        self.n_init = max(1, int(n_init))
        self.sparse = bool(sparse)
        self.threshold = float(threshold)
        self.correction = correction
        self.alpha = float(alpha)
        self.prior = bool(prior)
        self._rng = np.random.default_rng(random_state)

    def _ap_clusters(self, S: np.ndarray) -> List[Set[int]]:
        fn = overlapping_ap_fuzzy_softmax if self.method == "softmax" else overlapping_ap_margin
        n = S.shape[0]
        if n <= self.max_clique_size:
            return [set(range(n))]
        positive = S[S > 0]
        base = float(np.median(positive)) if positive.size else 0.0
        best, best_mass = None, -np.inf
        for t in range(self.n_init):
            scale = 1.0 if t == 0 else float(self._rng.uniform(0.25, 2.0))
            _, info = fn(S, k_max=self.k_max, preference=base * scale,
                         random_state=int(self._rng.integers(1 << 30)))
            clusters = [set(int(v) for v in members) for members in info["clusters"].values() if members]
            mass = _mi_mass(clusters, S)
            if mass > best_mass:
                best, best_mass = clusters, mass
        return best

    def learn(self, generation: int, n_vars: int, cardinality: np.ndarray,
              population: np.ndarray, fitness: np.ndarray, **params: Any) -> FactorizedModel:
        data = np.asarray(population, dtype=int)
        card = np.asarray(cardinality, dtype=int)
        n = data.shape[0]
        weights = params.get("weights", None)
        if weights is None:
            weights = count_weights_from_p(params.get("p"), n)
        mi = np.asarray(compute_mi_matrix_fast(data, card, weights), dtype=float)
        mi = np.maximum(mi, mi.T)
        np.fill_diagonal(mi, 0.0)

        clusters: List[Set[int]] = []
        if self.sparse:
            import networkx as nx
            adj = np.asarray(corrected_adjacency(mi, n, self.threshold, self.correction,
                                                 cardinality=card), dtype=int)
            G = nx.from_numpy_array(((adj + adj.T) > 0).astype(int) - np.eye(n_vars, dtype=int).clip(0, 1) * 0)
            G.remove_edges_from(nx.selfloop_edges(G))
            for comp in nx.connected_components(G):
                idx = sorted(comp)
                if len(idx) == 1:
                    continue
                for c in self._ap_clusters(mi[np.ix_(idx, idx)]):
                    clusters.append({idx[i] for i in c})
        else:
            clusters = self._ap_clusters(mi)

        structure = clusters_to_junction_forest(clusters, mi, self.max_clique_size, n_vars=n_vars)
        tables = compute_clique_tables_fast(data, structure, card, weights, self.prior, self.alpha)
        return FactorizedModel(
            structure=structure, parameters=tables,
            metadata={"generation": generation, "model_type": "AffEDA-Overlapping",
                      "method": self.method, "n_clusters": len(clusters),
                      "n_cliques": int(structure.shape[0]), "sparse": self.sparse,
                      "max_clique_size": self.max_clique_size, "running_intersection": True})
