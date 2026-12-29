"""Tri-Scaffold Multi-Temperature Ensemble Learning.

Ensemble of three Junction-Tree (JT) Scaffold models ($k=8$ parents bounded-treewidth
Bayesian networks) trained over the same population, where each scaffold is learned
under a different adaptive Boltzmann selection pressure:
- Scaffold 1: Controlled by Strategy 1 (Fitness Progress Schedule - FPS)
- Scaffold 2: Controlled by Strategy 2 (Variance-Feedback Schedule - VFS)
- Scaffold 3: Controlled by Strategy 3 (Effective Sample Size Targeter - ESS)

Each scaffold computes its own weighted mutual information (MI) matrix based on its
respective Boltzmann weights, and extracts its own bounded-treewidth Bayesian network.
Offspring allocation, sampling, and replacement follow the standard TriModel pipeline.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from bayes_nets.bayesian_network import BayesianNetwork
from pateda.core.components import LearningMethod
from pateda.core.models import Model, BayesianNetworkModel
from pateda.learning.bounded_bn import build_mi_ktree
from pateda.learning.tri_model import TriModel
from pateda.learning.utils.mutual_information import compute_mutual_information_matrix
from pateda.learning.utils.weights import normalize_probabilities
from pateda.selection.adaptive_beta import build_adaptive_beta_controller

try:
    from pateda.inference.model_logprob import model_logprob
    from pateda.inference.model_quality import rank_correlation
except ImportError:
    model_logprob = None
    rank_correlation = None


class LearnTriScaffold(LearningMethod):
    """Learn a 3-scaffold ensemble with heterogeneous, dynamically controlled Boltzmann selection pressures."""

    def __init__(
        self,
        k: int = 8,
        alpha: float = 1.0,
        bridge: Optional[Any] = None,
        controllers: Sequence[str] = ("fps", "vfs", "ess"),
        rho_mode: str = "shared",
        controller_inputs: str = "full",
    ):
        self.k = int(k)
        self.alpha = float(alpha)
        self.bridge = bridge
        self.rho_mode = str(rho_mode).lower()  # "shared" or "specific"
        # What the beta controllers see as ``population`` / ``fitness``: the whole current
        # population ("full", like the single-controller path of ``EDA``; the controllers'
        # sample-size logic assumes it) or the selected set ("selected", the behaviour before
        # Adaptive Beta v2, kept to reproduce earlier results).
        if controller_inputs not in ("full", "selected"):
            raise ValueError(f"controller_inputs must be 'full' or 'selected', got {controller_inputs!r}")
        self.controller_inputs = controller_inputs
        self.controller_names = list(controllers)
        if len(self.controller_names) != 3:
            raise ValueError(f"LearnTriScaffold requires exactly 3 controllers, got {self.controller_names}")

        self.controllers = [build_adaptive_beta_controller(c) for c in self.controller_names]
        self.beta_history: List[List[float]] = [[], [], []]
        self.eda_ref: Optional[Any] = None

    def bind_eda(self, eda: Any):
        """Bind parent EDA instance for statistics and sampler manipulation."""
        self.eda_ref = eda

    def learn(
        self,
        generation: int,
        n_vars: int,
        cardinality: np.ndarray,
        population: np.ndarray,
        fitness: np.ndarray,
        **params: Any,
    ) -> TriModel:
        data = np.asarray(population, dtype=int)
        card = np.asarray(cardinality, dtype=int)
        fit_arr = np.ravel(fitness)

        # Standardize fitness for Boltzmann weighting
        std_f = float(np.std(fit_arr))
        if std_f > 1e-12:
            z = (fit_arr - float(np.mean(fit_arr))) / std_f
        else:
            z = np.zeros_like(fit_arr)

        scaffold_models: List[BayesianNetworkModel] = []
        current_betas: List[float] = []

        # ``EDA.run`` publishes its ``Statistics`` as ``eda.statistics``: FPS needs its
        # mean/std history, and every controller logs its beta into ``statistics.custom``.
        stats_obj = getattr(self.eda_ref, "statistics", None) if self.eda_ref is not None else None

        ctrl_pop, ctrl_fit = data, fit_arr
        if self.controller_inputs == "full" and self.eda_ref is not None:
            full_pop = getattr(self.eda_ref, "population", None)
            full_fit = getattr(self.eda_ref, "fitness", None)
            if (full_pop is not None and full_fit is not None
                    and np.asarray(full_pop).ndim == 2
                    and np.asarray(full_pop).shape[1] == data.shape[1]
                    and np.asarray(full_pop).shape[0] >= data.shape[0]):
                ctrl_pop = np.asarray(full_pop)
                ctrl_fit = np.ravel(full_fit)

        # Update each controller and build its corresponding JT Scaffold model
        for i, (ctrl, ctrl_name) in enumerate(zip(self.controllers, self.controller_names)):
            # Update adaptive controller
            beta_i = ctrl.update(
                generation,
                ctrl_pop,
                ctrl_fit,
                data,
                fit_arr,
                statistics=stats_obj,
                eda=self.eda_ref,
            )
            current_betas.append(float(beta_i))
            self.beta_history[i].append(float(beta_i))

            # Compute Boltzmann sample weights for this controller's beta
            lp = beta_i * z
            lp -= np.max(lp)
            w = np.exp(lp)
            sw = w / np.sum(w) if np.sum(w) > 0 else np.full(len(w), 1.0 / len(w))

            # Compute distinct weighted Mutual Information matrix for model i
            mi_i = compute_mutual_information_matrix(data, card, weights=sw)

            # Build JT Scaffold (k-tree) on mi_i
            ktree_i, order_i, candidate_parents_i = build_mi_ktree(mi_i, k=self.k)
            adj_i = np.zeros((n_vars, n_vars), dtype=int)
            for v in range(n_vars):
                for p in candidate_parents_i[v]:
                    adj_i[int(p), int(v)] = 1

            # Estimate Conditional Probability Distributions (CPDs)
            bn_i = BayesianNetwork(n_vars=n_vars, cardinality=card)
            bn_i.set_structure(adj_i)
            bn_i.learn_parameters(data, alpha=self.alpha, sample_weights=sw)

            m_i = BayesianNetworkModel(
                structure=bn_i.to_adjacency_matrix(),
                parameters=bn_i.cpds,
                metadata={
                    "topological_order": list(order_i),
                    "model_type": f"TriScaffold_k{self.k}_{ctrl_name}",
                    "controller": ctrl_name,
                    "beta": float(beta_i),
                },
            )
            scaffold_models.append(m_i)

        # Handle hybrid sampling rate adjustment if Dual (S4) controller is present
        dual_ctrl = next((c for c in self.controllers if hasattr(c, "rho")), None)
        active_rhos = None
        if dual_ctrl is not None and self.eda_ref is not None:
            if hasattr(self.eda_ref, "components") and hasattr(self.eda_ref.components, "sampling"):
                sampler = self.eda_ref.components.sampling
                if self.rho_mode == "specific":
                    # Model-specific: Scaffold 1 = 0.30, Scaffold 2 = 0.50, Scaffold 3 = dynamic S4 rho
                    sampler.model_rhos = [0.30, 0.50, float(dual_ctrl.rho)]
                    active_rhos = list(sampler.model_rhos)
                else:
                    # Shared ensemble-level: all models share dynamic S4 rho
                    sampler.model_rhos = None
                    sampler.rho = float(dual_ctrl.rho)
                    active_rhos = float(dual_ctrl.rho)

        # Step 4: Evaluate predictive accuracy / rank correlation
        corr_weights = np.zeros(3, dtype=float)
        r_vals = [0.0, 0.0, 0.0]
        if model_logprob is not None and rank_correlation is not None:
            for i, m in enumerate(scaffold_models):
                lp_m = model_logprob(m, data, card)
                r_m = rank_correlation(lp_m, fit_arr, method="spearman", maximize=True)
                r_clean = 0.0 if np.isnan(r_m) else max(0.0, float(r_m))
                r_vals[i] = r_clean
                corr_weights[i] = r_clean
        else:
            corr_weights = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=float)

        # Wrap in TriModel container (maps to models 0, 1, 2)
        tri_model = TriModel(
            univariate=scaffold_models[0],
            tree=scaffold_models[1],
            scaffold=scaffold_models[2],
            weights=corr_weights,
            metadata={
                "generation": generation,
                "k": self.k,
                "betas": current_betas,
                "controllers": self.controller_names,
                "rho_mode": self.rho_mode,
                "active_rhos": active_rhos,
            },
        )

        if self.bridge is not None:
            self.bridge.model_ref = tri_model
            self.bridge.sel_pop = data.copy()
            self.bridge.corr_weights = corr_weights.copy()
            self.bridge.learn_trace.append({
                "gen": generation,
                "betas": current_betas,
                "controllers": self.controller_names,
                "corr_weights": list(corr_weights),
                "r_scaffolds": r_vals,
                "rho_mode": self.rho_mode,
                "active_rhos": active_rhos,
            })

        return tri_model
