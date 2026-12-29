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
from pateda.selection.weighting import compute_selection_probabilities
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
    """Learn a 3-model ensemble over a shared mutual information matrix.

    ``struct_beta`` decouples the *structure* temperature from the *parameter*
    temperature (Adaptive Beta v2).  By default (``None``) the MI matrix and the
    conditional tables are both estimated under the selection weights ``p`` that ``EDA``
    computes with its own beta (beta_param).  With ``struct_beta`` set, the MI matrix --
    and hence the tree / k-tree structures -- is estimated under Boltzmann weights of
    inverse temperature beta_struct, while the tables keep ``p``.  It can be

    * a number: a fixed beta_struct (``0`` = unweighted MI);
    * a controller name of :data:`pateda.selection.adaptive_beta.CONTROLLER_REGISTRY`
      (``"ess_struct"`` keeps a high effective sample size so few spurious edges appear);
    * a controller instance (anything with an ``update`` method).

    Call :meth:`bind_eda` so controllers see the whole population and the statistics.
    """

    def __init__(self, k: int = 8, alpha: float = 1.0, bridge: Optional[Any] = None,
                 members: tuple = (0, 1, 2), struct_beta: Any = None):
        self.k = int(k)
        self.alpha = float(alpha)
        self.bridge = bridge
        self.members = tuple(sorted(int(m) for m in members))
        self.eda_ref: Optional[Any] = None
        self.struct_beta = struct_beta
        self.struct_controller = None
        self.last_struct_beta: Optional[float] = None
        if isinstance(struct_beta, str):
            from pateda.selection.adaptive_beta import build_adaptive_beta_controller
            try:
                self.struct_controller = build_adaptive_beta_controller(struct_beta, k=self.k)
            except TypeError:
                self.struct_controller = build_adaptive_beta_controller(struct_beta)
        elif struct_beta is not None and hasattr(struct_beta, "update"):
            self.struct_controller = struct_beta
        elif struct_beta is not None:
            if isinstance(struct_beta, bool):
                raise ValueError(
                    f"struct_beta must be None, a non-negative finite number, a controller name "
                    f"or a controller instance, got {struct_beta!r}")
            try:
                val = float(struct_beta)       # validate: must be a non-negative finite number
            except (TypeError, ValueError):
                raise ValueError(
                    f"struct_beta must be None, a non-negative finite number, a controller name "
                    f"or a controller instance, got {struct_beta!r}") from None
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(f"struct_beta must be finite and >= 0, got {struct_beta!r}")

    def bind_eda(self, eda: Any):
        """Bind the parent EDA (population / statistics seen by a beta_struct controller)."""
        self.eda_ref = eda

    def _structure_weights(self, generation: int, data: np.ndarray, fit_arr: np.ndarray,
                           sw: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Sample weights used to estimate the MI matrix (the structure)."""
        if self.struct_beta is None:
            self.last_struct_beta = None
            return sw
        if self.struct_controller is not None:
            pop, fit = data, fit_arr
            ref = self.eda_ref
            if ref is not None:
                full_pop = getattr(ref, "population", None)
                full_fit = getattr(ref, "fitness", None)
                if (full_pop is not None and full_fit is not None
                        and np.asarray(full_pop).ndim == 2
                        and np.asarray(full_pop).shape[1] == data.shape[1]
                        and np.asarray(full_pop).shape[0] >= data.shape[0]):
                    pop, fit = np.asarray(full_pop), np.ravel(full_fit)
            beta = float(self.struct_controller.update(
                generation, pop, fit, data, fit_arr,
                statistics=getattr(ref, "statistics", None), eda=ref))
        else:
            beta = float(self.struct_beta)
        self.last_struct_beta = beta
        if beta == 0.0:
            return None
        return compute_selection_probabilities(fit_arr, mode="boltzmann", beta=beta)

    def learn(self, generation: int, n_vars: int, cardinality: np.ndarray,
              population: np.ndarray, fitness: np.ndarray, **params: Any) -> TriModel:
        data = np.asarray(population, dtype=int)
        card = np.asarray(cardinality, dtype=int)
        fit_arr = np.ravel(fitness)
        sw = normalize_probabilities(params.get("p"), data.shape[0])

        # Step 1: Compute pairwise MI matrix once on selected population (the structure
        # temperature beta_struct may differ from the parameter temperature behind ``sw``)
        sw_struct = self._structure_weights(generation, data, fit_arr, sw)
        mi = compute_mutual_information_matrix(data, card, weights=sw_struct)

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
                "beta_struct": self.last_struct_beta,
            })

        return tri_model
