"""Sampling from a multivariate Student-t model (StudentTEDA)."""

from typing import Any, Optional

import numpy as np

from pateda.core.components import SamplingMethod
from pateda.core.models import Model


def sample_student_t(mean: np.ndarray, scatter: np.ndarray, dof: float, n_samples: int,
                     rng: np.random.Generator) -> np.ndarray:
    """Draw from t_dof(mean, scatter) as mean + L z / sqrt(g / dof), g ~ chi2(dof)."""
    d = len(mean)
    try:
        L = np.linalg.cholesky(scatter)
    except np.linalg.LinAlgError:
        L = np.linalg.cholesky(scatter + 1e-8 * np.eye(d))
    z = rng.standard_normal((n_samples, d))
    g = rng.chisquare(dof, size=n_samples) / dof
    return mean + (z @ L.T) / np.sqrt(g)[:, None]


class SampleStudentT(SamplingMethod):
    """Sampler for models produced by :class:`LearnStudentT`.

    Samples are clipped to the variable bounds (``cardinality`` of shape (2, n_vars)).
    """

    def __init__(self, n_samples: int, var_scaling: float = 1.0):
        self.n_samples = n_samples
        self.var_scaling = var_scaling

    def sample(self, n_vars: int, model: Model, cardinality: np.ndarray,
               aux_pop: Optional[np.ndarray] = None, aux_fitness: Optional[np.ndarray] = None,
               rng: Optional[np.random.Generator] = None, **params: Any) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()
        mp = model.parameters
        scale = params.get("var_scaling", self.var_scaling)
        pop = sample_student_t(mp["mean"], mp["scatter"] * scale, mp["dof"], self.n_samples, rng)
        card = np.asarray(cardinality, dtype=float)
        if card.shape == (2, n_vars):
            pop = np.clip(pop, card[0], card[1])
        return pop
