"""
Pure-NumPy binary Restricted Boltzmann Machine (RBM) learning for discrete EDAs.

The RBM defines p(v, h) ~ exp(b.v + c.h + v'Wh) over binary visible units v
(the solution variables) and binary hidden units h. It is trained by
contrastive divergence (CD-k) on the selected population, and sampled by block
Gibbs sampling (see ``pateda.sampling.rbm``). No PyTorch is required.

References:
- Tang, H., Shim, V. A., Tan, K. C., & Chia, J. Y. (2010). Restricted Boltzmann
  machine based algorithm for multi-objective optimization. IEEE CEC.
- Probst, M., & Rothlauf, F. (2020). Deep Boltzmann machines in estimation of
  distribution algorithms for combinatorial optimization. arXiv:1509.06535.
- Hinton, G. E. (2002). Training products of experts by minimizing contrastive
  divergence. Neural Computation, 14(8), 1771-1800.
"""

from typing import Any, Optional

import numpy as np

from pateda.core.components import LearningMethod
from pateda.core.models import Model
from pateda.learning.utils.weights import normalize_probabilities


def _sigmoid(a: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * a))


class LearnRBM(LearningMethod):
    """Train a binary RBM on the selected population (CD-k).

    Parameters
    ----------
    n_hidden : int or None
        Hidden units; default ``max(4, n_vars // 2)``.
    epochs : int
        Passes over the selected population per generation.
    lr : float
        Learning rate.
    k : int
        Contrastive-divergence Gibbs steps.
    batch_size : int
        Mini-batch size (``max(10, N // 20)`` when None).
    weight_decay : float
        L2 penalty on the weights.
    warm_start : bool
        Continue from the previous generation's weights (default True).
    seed : int or None
        Seed of the training RNG (initial weights, CD sampling).
    """

    def __init__(self, n_hidden: Optional[int] = None, epochs: int = 20, lr: float = 0.1,
                 k: int = 1, batch_size: Optional[int] = None, weight_decay: float = 1e-4,
                 warm_start: bool = True, seed: Optional[int] = None):
        if int(k) < 1:
            raise ValueError(f"CD steps k must be >= 1, got {k}")
        if int(epochs) < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}")
        self.n_hidden = n_hidden
        self.epochs = int(epochs)
        self.lr = lr
        self.k = int(k)
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.warm_start = warm_start
        self._rng = np.random.default_rng(seed)
        self._W = self._b = self._c = None

    def learn(self, generation: int, n_vars: int, cardinality: np.ndarray,
              population: np.ndarray, fitness: np.ndarray, **params: Any) -> Model:
        x = np.asarray(population, dtype=float)
        if np.any((x != 0) & (x != 1)):
            raise ValueError("RBM-EDA is defined for binary variables (values 0/1)")
        n = x.shape[0]
        nh = self.n_hidden or max(4, n_vars // 2)
        p = normalize_probabilities(params.get("p"), n)
        rng = self._rng
        fresh = (generation == 0 or self._W is None or not self.warm_start
                 or self._W.shape != (n_vars, nh))
        if fresh:
            self._W = 0.01 * rng.standard_normal((n_vars, nh))
            mean_x = np.average(x, axis=0, weights=p) if p is not None else x.mean(0)
            m = np.clip(mean_x, 0.02, 0.98)
            self._b = np.log(m / (1 - m))
            self._c = np.zeros(nh)
        W, b, c = self._W, self._b, self._c
        bs = self.batch_size or max(10, n // 20)
        for _ in range(self.epochs):
            order = rng.choice(n, size=n, p=p) if p is not None else rng.permutation(n)
            for s in range(0, n, bs):
                v0 = x[order[s:s + bs]]
                ph0 = _sigmoid(v0 @ W + c)
                h = (rng.random(ph0.shape) < ph0).astype(float)
                for _k in range(self.k):
                    pv = _sigmoid(h @ W.T + b)
                    v = (rng.random(pv.shape) < pv).astype(float)
                    phk = _sigmoid(v @ W + c)
                    h = (rng.random(phk.shape) < phk).astype(float)
                m_b = len(v0)
                W += self.lr * ((v0.T @ ph0 - v.T @ phk) / m_b - self.weight_decay * W)
                b += self.lr * (v0 - v).mean(0)
                c += self.lr * (ph0 - phk).mean(0)
        return Model(structure=None,
                     parameters={"W": W.copy(), "b": b.copy(), "c": c.copy(), "type": "rbm"},
                     metadata={"generation": generation, "model_type": "RBM",
                               "n_hidden": nh})
