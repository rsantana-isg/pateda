"""Block-Gibbs sampling of a binary RBM model (see ``pateda.learning.rbm``)."""

from typing import Any, Optional

import numpy as np

from pateda.core.components import SamplingMethod
from pateda.core.models import Model


def _sigmoid(a):
    return 0.5 * (1.0 + np.tanh(0.5 * a))


class SampleRBM(SamplingMethod):
    """Sample binary vectors from an RBM by block Gibbs sampling.

    Parameters
    ----------
    n_samples : int
        Number of individuals.
    n_gibbs : int
        Gibbs sweeps per chain (one independent chain per individual).
    """

    def __init__(self, n_samples: int, n_gibbs: int = 25):
        self.n_samples = n_samples
        self.n_gibbs = n_gibbs

    def sample(self, n_vars: int, model: Model, cardinality: np.ndarray,
               aux_pop: Optional[np.ndarray] = None, aux_fitness: Optional[np.ndarray] = None,
               rng: Optional[np.random.Generator] = None, **params: Any) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()
        W, b, c = model.parameters["W"], model.parameters["b"], model.parameters["c"]
        n = self.n_samples
        if aux_pop is not None and len(aux_pop) > 0:
            v = np.asarray(aux_pop, dtype=float)[rng.integers(0, len(aux_pop), n)]
        else:
            v = (rng.random((n, n_vars)) < _sigmoid(b)).astype(float)
        for _ in range(self.n_gibbs):
            ph = _sigmoid(v @ W + c)
            h = (rng.random(ph.shape) < ph).astype(float)
            pv = _sigmoid(h @ W.T + b)
            v = (rng.random(pv.shape) < pv).astype(float)
        return v.astype(int)
