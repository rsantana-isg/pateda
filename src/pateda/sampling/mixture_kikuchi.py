"""Sampling from a mixture of Kikuchi approximations (MK-EDA sampling step).

Implements the sampling of Algorithm 2 of

    R. Santana, P. Larranaga, J. A. Lozano, "Mixtures of Kikuchi
    Approximations", ECML 2006, LNAI 4212:365-376.
    (docs/papers_for_PROBLEMS/Kikuchi/Mixtures of Kikuchi Approximations.pdf)

A mixture ``k^m(x) = sum_j lambda_j k_j(x)`` is sampled by the standard latent-choice
scheme: for each new individual draw a component ``j`` with probability
``lambda_j`` and then generate the individual by **Gibbs sampling** from the Kikuchi
approximation ``k_j`` (paper: "To generate points from the Kikuchi approximations, a
Gibbs sampling algorithm is used"). This reuses :class:`pateda.sampling.kikuchi.SampleKikuchi`
per component and batches all individuals assigned to the same component into one
vectorized Gibbs run, matching the mixture-of-trees sampling pattern.
"""

from typing import Any, Optional

import numpy as np

from pateda.core.components import SamplingMethod
from pateda.core.models import Model, MixtureModel
from pateda.sampling.kikuchi import SampleKikuchi


class SampleMixtureKikuchi(SamplingMethod):
    """Sample a mixture of Kikuchi approximations: pick a component ~ lambda, then
    Gibbs-sample from it.

    Parameters
    ----------
    n_samples : int
        Number of individuals to generate.
    n_iterations, IT, random_order : forwarded to the per-component
        :class:`~pateda.sampling.kikuchi.SampleKikuchi`.
    """

    def __init__(self, n_samples: int, n_iterations: Optional[int] = None,
                 IT: int = 4, random_order: bool = True):
        self.n_samples = int(n_samples)
        self.n_iterations = n_iterations
        self.IT = int(IT)
        self.random_order = bool(random_order)

    def sample(self, n_vars: int, model: Model, cardinality: np.ndarray,
               aux_pop: Optional[np.ndarray] = None,
               aux_fitness: Optional[np.ndarray] = None,
               rng: Optional[np.random.Generator] = None, **params: Any) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()
        if not isinstance(model, MixtureModel):
            raise TypeError("SampleMixtureKikuchi requires a MixtureModel.")
        cardinality = np.asarray(cardinality, dtype=int)
        m = int(params.get("n_samples", self.n_samples))

        components = model.parameters["components"]
        weights = np.asarray(model.parameters["weights"], dtype=float)
        weights = weights / weights.sum()

        # Latent choice variable Z ~ Categorical(lambda): assign each individual to a
        # component, then Gibbs-sample all individuals of a component in one batch.
        assign = rng.choice(len(components), size=m, p=weights)
        out = np.empty((m, n_vars), dtype=int)
        sampler = SampleKikuchi(n_samples=1, n_iterations=self.n_iterations,
                                IT=self.IT, random_order=self.random_order)
        for j, comp in enumerate(components):
            rows = np.where(assign == j)[0]
            if rows.size == 0:
                continue
            out[rows] = sampler.sample(n_vars, comp, cardinality,
                                       rng=rng, n_samples=rows.size)
        return out
