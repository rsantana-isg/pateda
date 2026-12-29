"""Mixture of Kikuchi Approximations — learning via the Kikuchi-EM algorithm.

Faithful implementation of the learning step of the Mixture of Kikuchi
Approximations EDA of

    R. Santana, P. Larranaga, J. A. Lozano, "Mixtures of Kikuchi
    Approximations", ECML 2006, LNAI 4212:365-376.
    (docs/papers_for_PROBLEMS/Kikuchi/Mixtures of Kikuchi Approximations.pdf)

A mixture of Kikuchi approximations is (paper Eq. 4)

    k^m(x) = sum_{j=1}^m lambda_j k_j(x),   lambda_j > 0,  sum_j lambda_j = 1,

where each component ``k_j`` is a Kikuchi approximation (:class:`LearnKikuchi`). The
components are fit by a **Kikuchi-EM** algorithm (paper Algorithm 1), whose scheme
mirrors mixture-of-trees EM but with Kikuchi-specific E/M steps:

  E-step (Eqs. 7-9): posterior responsibilities from the *raw Kikuchi values*
      gamma_j(x^i) = lambda_j k_j(x^i) / sum_{j'} lambda_{j'} k_{j'}(x^i),
      Gamma_j = sum_i gamma_j(x^i),   q^j(x^i) = gamma_j(x^i)/Gamma_j .
  M-step: re-learn each Kikuchi component k_j from the data *weighted by q^j*, and
      set lambda_j = Gamma_j / N.

Because Kikuchi approximations are unnormalized, the E-step uses the raw ``k_j``
values (paper §3, after Eq. 6) rather than true likelihoods — an explicit
approximation, stated as such in the paper. The initial mixture uses a heuristic:
each component is learned with a *different* significance ``alpha`` (paper §3, end).

See ``docs/kikuchi_implementation_notes.md`` for the block-by-block map to the paper.
"""

from typing import Any, List, Optional

import numpy as np

from pateda.core.components import LearningMethod
from pateda.core.models import MixtureModel, MarkovNetworkModel
from pateda.learning.mnkikuchi import LearnKikuchi
from pateda.sampling.kikuchi import kikuchi_logscore
from pateda.learning.utils.weights import count_weights_from_p


class LearnMixtureKikuchi(LearningMethod):
    """Learn a mixture of ``m`` Kikuchi approximations with the Kikuchi-EM algorithm.

    Parameters
    ----------
    n_components : int
        Number ``m`` of Kikuchi components.
    em_iters : int
        Maximum EM iterations (paper terminates on small log-likelihood change).
    tol : float
        Convergence tolerance on the mean log-mixture value between iterations.
    alphas : list of float, optional
        Per-component significance levels for the initial components (paper's
        heuristic). Defaults to values spread over ``[0.3, 0.9]``.
    max_neighbors, max_clique_size, laplace : see :class:`LearnKikuchi`.
    random_state : int, optional
        Seed for the responsibility-driven resampling used to re-learn components.
    """

    def __init__(self, n_components: int = 3, em_iters: int = 5, tol: float = 1e-3,
                 alphas: Optional[List[float]] = None, max_neighbors: int = 9,
                 max_clique_size: Optional[int] = None, laplace: float = 1.0,
                 random_state: Optional[int] = None):
        self.n_components = int(n_components)
        self.em_iters = int(em_iters)
        self.tol = float(tol)
        self.alphas = alphas
        self.max_neighbors = int(max_neighbors)
        self.max_clique_size = max_clique_size
        self.laplace = float(laplace)
        self._rng = np.random.default_rng(random_state)

    def _component_learner(self, alpha):
        return LearnKikuchi(alpha=alpha, max_neighbors=self.max_neighbors,
                            max_clique_size=self.max_clique_size,
                            laplace=self.laplace)

    def _fit_component(self, data, n_vars, cardinality, sample_weights, alpha: float = 0.5):
        """M-step component fit: learn a Kikuchi approximation from ``data`` weighted
        by ``sample_weights`` (a probability vector over the rows)."""
        return self._component_learner(alpha).learn(
            0, n_vars, cardinality, data, None, p=sample_weights)

    def learn(self, generation, n_vars, cardinality, population, fitness,
              **params) -> MixtureModel:
        data = np.asarray(population, dtype=int)
        N = data.shape[0]
        cardinality = np.asarray(cardinality, dtype=int)
        m = self.n_components

        # Base selection weights (customized selection): fold into the per-row prior.
        base_w = count_weights_from_p(params.get("p"), N)
        base_p = (np.ones(N) / N if base_w is None
                  else np.asarray(base_w, float) / np.sum(base_w))

        # --- initial mixture: one Kikuchi per component, each with a different alpha
        if self.alphas is not None:
            user_alphas = list(self.alphas)
            if len(user_alphas) == 0:
                raise ValueError("alphas must be non-empty when specified.")
            if len(user_alphas) < m:
                # Pad by repeating the last alpha so indexing j in range(m) never crashes
                user_alphas = user_alphas + [user_alphas[-1]] * (m - len(user_alphas))
            alphas = user_alphas[:m]
        else:
            alphas = list(np.linspace(0.3, 0.9, m))
        components = [self._component_learner(a).learn(
            0, n_vars, cardinality, data, None, p=base_p) for a in alphas]
        weights = np.ones(m) / m

        prev_score = -np.inf
        for _ in range(self.em_iters):
            # E-step (Eqs. 7-9): responsibilities from raw Kikuchi values (log space).
            logk = np.stack([kikuchi_logscore(c, data, cardinality)
                             for c in components], axis=1)          # (N, m)
            logw = np.log(np.maximum(weights, 1e-300))[None, :]
            log_num = logk + logw
            mmax = log_num.max(axis=1, keepdims=True)
            denom = mmax[:, 0] + np.log(np.exp(log_num - mmax).sum(axis=1))
            mean_score = float(np.mean(denom))
            gamma = np.exp(log_num - denom[:, None])                # (N, m), rows sum 1
            gamma *= base_p[:, None]                                # fold selection prior
            Gamma = gamma.sum(axis=0)                               # (m,)  Eq. 8

            # M-step: re-learn each component from data weighted by q^j; lambda=Gamma/Z.
            total = Gamma.sum()
            weights = Gamma / total if total > 0 else np.ones(m) / m
            new_components = []
            for j in range(m):
                if Gamma[j] < 1e-9:
                    new_components.append(components[j])            # keep degenerate comp
                    continue
                q_j = gamma[:, j] / Gamma[j]                        # Eq. 9 (sums to 1)
                new_components.append(
                    self._fit_component(data, n_vars, cardinality, q_j, alpha=alphas[j]))
            components = new_components

            if abs(mean_score - prev_score) < self.tol:
                break
            prev_score = mean_score

        return MixtureModel(
            structure=[c.structure for c in components],
            parameters={"components": components, "weights": weights},
            metadata={"model_type": "MIX-KIKUCHI", "n_components": m,
                      "cardinality": cardinality, "generation": generation},
        )
