"""Tri-model ensemble learning (Univariate, Connected Tree, JT Scaffold).

Learns three models on the selected population:
1. Univariate model (k=0, independent marginals)
2. Connected Tree model (maximum spanning tree on MI matrix, strictly connected)
3. JT Scaffold model with k=8 parents (bounded-treewidth Bayesian network)

The tree and scaffold share the exact same Mutual Information (MI) matrix.
Spearman rank correlations between each model's log-probability and solution
fitness are computed on the selected population for predictive accuracy tracking.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np

from bayes_nets.bayesian_network import BayesianNetwork
from pateda.core.components import LearningMethod
from pateda.core.models import Model, BayesianNetworkModel
from pateda.learning.bounded_bn import build_mi_ktree
from pateda.learning.tree import LearnTreeModel
from pateda.learning.utils.mutual_information import compute_mutual_information_matrix
from pateda.learning.utils.weights import normalize_probabilities
try:
    from pateda.inference.model_logprob import model_logprob
    from pateda.inference.model_quality import rank_correlation
except ImportError:
    model_logprob = None
    rank_correlation = None


@dataclass
class TriModel(Model):
    """Container holding the three learned models and their shared statistics."""
    structure: Any = None
    parameters: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    univariate: Optional[BayesianNetworkModel] = None
    tree: Optional[BayesianNetworkModel] = None
    scaffold: Optional[BayesianNetworkModel] = None
    mi_matrix: Optional[np.ndarray] = None
    weights: Optional[np.ndarray] = None  # shape (3,), non-negative Spearman correlations

    def __post_init__(self):
        if self.structure is None and (self.tree is not None or self.univariate is not None or self.scaffold is not None):
            self.structure = [m.structure if m is not None else None
                              for m in (self.univariate, self.tree, self.scaffold)]
        if self.parameters is None:
            self.parameters = {"weights": self.weights}

    @property
    def models(self) -> List[BayesianNetworkModel]:
        return [self.univariate, self.tree, self.scaffold]


class LearnTriModel(LearningMethod):
    """Learn a 3-model ensemble over a shared mutual information matrix."""

    def __init__(self, k: int = 8, alpha: float = 1.0, bridge: Optional[Any] = None,
                 members: tuple = (0, 1, 2)):
        self.k = int(k)
        self.alpha = float(alpha)
        self.bridge = bridge
        self.members = tuple(sorted(int(m) for m in members))

    def learn(self, generation: int, n_vars: int, cardinality: np.ndarray,
              population: np.ndarray, fitness: np.ndarray, **params: Any) -> TriModel:
        data = np.asarray(population, dtype=int)
        card = np.asarray(cardinality, dtype=int)
        fit_arr = np.ravel(fitness)
        sw = normalize_probabilities(params.get("p"), data.shape[0])

        # Step 1: Compute pairwise MI matrix once on selected population
        mi = compute_mutual_information_matrix(data, card, weights=sw)

        # Step 2: Model 0 - Univariate
        if 0 in self.members:
            bn_u = BayesianNetwork(n_vars=n_vars, cardinality=card)
            bn_u.set_structure(np.zeros((n_vars, n_vars), dtype=int))
            bn_u.learn_parameters(data, alpha=self.alpha, sample_weights=sw)
            m_u = BayesianNetworkModel(
                structure=bn_u.to_adjacency_matrix(),
                parameters=bn_u.cpds,
                metadata={"topological_order": list(range(n_vars)),
                          "model_type": "TriModel_Univariate"}
            )
        else:
            m_u = None

        # Step 3: Model 1 - Connected Tree (MST on mi, mi_threshold=-1.0 forces connected tree)
        if 1 in self.members:
            lt = LearnTreeModel(mi_threshold=-1.0)
            cliques = lt._create_tree_structure(mi, n_vars)
            adj_t = np.zeros((n_vars, n_vars), dtype=int)
            for row in cliques:
                if row[0] == 1:
                    adj_t[int(row[2]), int(row[3])] = 1
            bn_t = BayesianNetwork(n_vars=n_vars, cardinality=card)
            bn_t.set_structure(adj_t)
            bn_t.learn_parameters(data, alpha=self.alpha, sample_weights=sw)
            m_t = BayesianNetworkModel(
                structure=bn_t.to_adjacency_matrix(),
                parameters=bn_t.cpds,
                metadata={"topological_order": bn_t.topological_order(),
                          "model_type": "TriModel_ConnectedTree"}
            )
        else:
            m_t = None

        # Step 4: Model 2 - JT Scaffold with k=8 parents on the exact same MI matrix
        if 2 in self.members:
            ktree, order, candidate_parents = build_mi_ktree(mi, k=self.k)
            adj_s = np.zeros((n_vars, n_vars), dtype=int)
            for v in range(n_vars):
                for p in candidate_parents[v]:
                    adj_s[int(p), int(v)] = 1
            bn_s = BayesianNetwork(n_vars=n_vars, cardinality=card)
            bn_s.set_structure(adj_s)
            bn_s.learn_parameters(data, alpha=self.alpha, sample_weights=sw)
            m_s = BayesianNetworkModel(
                structure=bn_s.to_adjacency_matrix(),
                parameters=bn_s.cpds,
                metadata={"topological_order": list(order),
                          "model_type": f"TriModel_JTScaffold_k{self.k}"}
            )
        else:
            m_s = None

        # Step 5: Evaluate predictive accuracy: Spearman rank correlation on selected pop
        r_u, r_t, r_s = 0.0, 0.0, 0.0
        corr_weights = np.zeros(3, dtype=float)
        if model_logprob is not None and rank_correlation is not None:
            if m_u is not None:
                lp_u = model_logprob(m_u, data, card)
                r_u_val = rank_correlation(lp_u, fit_arr, method="spearman", maximize=True)
                r_u = 0.0 if np.isnan(r_u_val) else max(0.0, float(r_u_val))
                corr_weights[0] = r_u
            if m_t is not None:
                lp_t = model_logprob(m_t, data, card)
                r_t_val = rank_correlation(lp_t, fit_arr, method="spearman", maximize=True)
                r_t = 0.0 if np.isnan(r_t_val) else max(0.0, float(r_t_val))
                corr_weights[1] = r_t
            if m_s is not None:
                lp_s = model_logprob(m_s, data, card)
                r_s_val = rank_correlation(lp_s, fit_arr, method="spearman", maximize=True)
                r_s = 0.0 if np.isnan(r_s_val) else max(0.0, float(r_s_val))
                corr_weights[2] = r_s
        else:
            for m in self.members:
                corr_weights[m] = 1.0 / len(self.members)

        tri_model = TriModel(
            univariate=m_u,
            tree=m_t,
            scaffold=m_s,
            mi_matrix=mi,
            weights=corr_weights,
            metadata={"generation": generation, "k": self.k}
        )

        if self.bridge is not None:
            self.bridge.model_ref = tri_model
            self.bridge.sel_pop = data.copy()
            self.bridge.corr_weights = corr_weights.copy()
            self.bridge.learn_trace.append({
                "gen": generation,
                "corr_weights": list(corr_weights),
                "r_univariate": r_u,
                "r_tree": r_t,
                "r_scaffold": r_s,
            })

        return tri_model
