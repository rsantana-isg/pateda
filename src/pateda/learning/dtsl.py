"""
Decision-tree Markov-network structure learning (DTSL) for discrete EDAs.

Pairwise-MI tests (MN-FDA, MOA) have a noise floor of order 1/ESS and miss
interactions that are only visible conditionally (e.g. Trap-5 at large n).
DTSL (Lowd & Davis, 2014) fits a decision tree per variable that predicts it
from all the others; the split variables of the tree form that variable's Markov
blanket.  The symmetrised union of blankets is the Markov structure, which this
learner converts into a bounded-treewidth running-intersection forest
(:class:`~pateda.core.models.FactorizedModel`, sampled exactly by PLS) or a
:class:`~pateda.core.models.MarkovNetworkModel` (for ``SampleGibbs`` / ``MAPInference``).

The structure search is delegated to ``bayes_nets.learn_markov_structure``
(``bayes_nets >= 0.2.2``); everything after it re-uses the MN-FDA machinery.

Reference:
- Lowd, D., & Davis, J. (2014). Improving Markov network structure learning
  using decision trees. Journal of Machine Learning Research, 15, 501-532.
"""

from typing import Any, Optional

import numpy as np

from pateda.core.components import LearningMethod
from pateda.core.models import FactorizedModel, MarkovNetworkModel
from pateda.learning.utils.markov_network import (
    as_object_array as _as_object_array,
    fda_to_markov_network,
)
from pateda.learning.utils.mnfda_fast import (
    bound_neighborhood,
    build_per_variable_cliques,
    build_running_intersection_forest,
    compute_clique_tables_fast,
    compute_mi_matrix_fast,
    remove_subsumed_cliques,
)
from pateda.learning.utils.weights import count_weights_from_p, normalize_probabilities

MIN_BAYES_NETS = "0.2.2"


def _require_dtsl():
    """Return ``bayes_nets.learn_markov_structure`` or raise an informative error."""
    try:
        import bayes_nets
    except ImportError as e:  # pragma: no cover - bayes_nets is a hard dependency
        raise ImportError(
            f"DTSL needs bayes_nets>={MIN_BAYES_NETS}: pip install 'bayes_nets>={MIN_BAYES_NETS}'"
        ) from e
    fn = getattr(bayes_nets, "learn_markov_structure", None)
    if fn is None:
        raise RuntimeError(
            f"DTSL needs bayes_nets>={MIN_BAYES_NETS} (found "
            f"{getattr(bayes_nets, '__version__', 'unknown')}, which lacks "
            f"learn_markov_structure). Upgrade with: pip install -U 'bayes_nets>={MIN_BAYES_NETS}'"
        )
    return fn


class LearnDTSL(LearningMethod):
    """Learn a Markov structure by decision-tree structure learning (DTSL).

    Parameters
    ----------
    max_clique_size : int
        Target clique size ``k`` of the forest (bounds treewidth by ``k - 1``).
    max_parents : int or None
        Max split variables per per-variable decision tree (None = unbounded).
    max_depth : int or None
        Max decision-tree depth.
    tree_alpha : float
        Dirichlet smoothing of the tree scorer.
    max_neighborhood : int or None
        Per-variable cap on the strongest-MI DTSL neighbours before building cliques.
    alpha : float
        Laplace smoothing of the clique tables (when ``prior``).
    prior : bool
        Smooth the clique tables.
    limit_table_size : bool
        Never create a clique whose joint table exceeds the number of samples.
    return_factorized : bool
        True: running-intersection forest ``FactorizedModel`` (PLS sampling).
        False: ``MarkovNetworkModel`` (for ``SampleGibbs`` / ``MAPInference``).
    random_state : int or None
        Seed for tie-breaking when assembling the forest.
    """

    def __init__(self, max_clique_size: int = 5, max_parents: Optional[int] = None,
                 max_depth: Optional[int] = None, tree_alpha: float = 1.0,
                 max_neighborhood: Optional[int] = 6, alpha: float = 1.0, prior: bool = True,
                 limit_table_size: bool = True, return_factorized: bool = True,
                 random_state: Optional[int] = None):
        _require_dtsl()
        self.max_clique_size = int(max_clique_size)
        self.max_parents = max_parents
        self.max_depth = max_depth
        self.tree_alpha = float(tree_alpha)
        self.max_neighborhood = max_neighborhood
        self.alpha = float(alpha)
        self.prior = bool(prior)
        self.limit_table_size = bool(limit_table_size)
        self.return_factorized = bool(return_factorized)
        self._rng = np.random.default_rng(random_state)

    def learn(self, generation: int, n_vars: int, cardinality: np.ndarray,
              population: np.ndarray, fitness: np.ndarray, **params: Any):
        learn_markov_structure = _require_dtsl()
        data = np.asarray(population, dtype=int)
        card = np.asarray(cardinality, dtype=int)
        n = data.shape[0]
        weights = params.get("weights", None)
        if weights is None:
            weights = count_weights_from_p(params.get("p"), n)
        p = normalize_probabilities(params.get("p"), n)
        kw = dict(max_parents=self.max_parents, alpha=self.tree_alpha, max_depth=self.max_depth)
        if p is not None:
            kw["sample_weights"] = p
        ms = learn_markov_structure(data, card, method="dtsl", **kw)
        adjacency = np.asarray(ms.adjacency, dtype=int)
        adjacency = ((adjacency + adjacency.T) > 0).astype(int)
        np.fill_diagonal(adjacency, 1)
        mi = compute_mi_matrix_fast(data, card, weights)
        adjacency = bound_neighborhood(adjacency, mi, self.max_neighborhood)
        max_table = n if self.limit_table_size else None
        cliques = build_per_variable_cliques(mi, adjacency, self.max_clique_size,
                                             cardinality=card, max_table_size=max_table)
        cliques = remove_subsumed_cliques(cliques)
        structure = build_running_intersection_forest(cliques, rng=self._rng)
        tables = compute_clique_tables_fast(data, structure, card, weights, self.prior, self.alpha)
        meta = {
            "generation": generation, "model_type": "DTSL",
            "n_cliques": int(structure.shape[0]) if structure.shape[0] else 0,
            "max_clique_size": self.max_clique_size,
            "n_dtsl_edges": int(np.triu(adjacency, 1).sum()),
            "n_features": len(getattr(ms, "features", []) or []),
            "running_intersection": True,
            "dtsl_adjacency": np.triu(adjacency, 1).astype(np.int8),
        }
        if self.return_factorized:
            return FactorizedModel(structure=structure, parameters=tables, metadata=meta)
        cl, pots = fda_to_markov_network(structure, tables, card)
        meta["fda_structure"], meta["fda_tables"] = structure, tables
        return MarkovNetworkModel(structure=_as_object_array(cl), parameters=pots, metadata=meta)
