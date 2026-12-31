"""
Model-guided first-improvement hill climber (GuidedHC)

First-improvement bit-flip hill climbing applied to the best ``frac`` of the population.
The flip order is *model-guided*: bits are tried from the **least supported** to the most
supported by the population, where the support of a bit is the marginal frequency of its
current value among the best ``trunc`` fraction of the population.  A bit that the
population contradicts is the most likely to be a wrong choice, so flipping it first
finds improvements with fewer evaluations than a blind order (``order="random"``, which
reproduces the order of P3's hill climber).

Binary variables only.  Every evaluation goes through the EDA's objective wrapper, so
evaluation budgets and unique-evaluation counts see them.

References
----------
- Prototype in the EDA-vs-P3 campaign (``campaign/operators.py``, operator O3).
- Goldman & Punch (2014), "Parameter-less population pyramid", GECCO (first-improvement
  hill climbing with random order).
"""

from typing import Any, Callable, Optional, Tuple

import numpy as np

from pateda.core.components import LocalOptMethod


class GuidedHC(LocalOptMethod):
    """Model-guided first-improvement hill climber (see module docstring).

    Parameters
    ----------
    frac : float
        Fraction of the population (the best individuals) that is climbed.
    order : {"least_supported", "random"}
        Bit order of each scan.
    trunc : float
        Fraction of the population whose marginals define the support.
    max_evals_per_sol : int or None
        Cap on the evaluations spent on one individual (``None`` = until a local optimum).
    """

    accepts_rng = True

    def __init__(self, frac: float = 0.1, order: str = "least_supported", trunc: float = 0.3,
                 max_evals_per_sol: Optional[int] = None):
        if order not in ("least_supported", "random"):
            raise ValueError("order must be 'least_supported' or 'random'")
        if not (0 < frac <= 1 and 0 < trunc <= 1):
            raise ValueError("frac and trunc must be in (0, 1]")
        if max_evals_per_sol is not None and int(max_evals_per_sol) < 1:
            raise ValueError("max_evals_per_sol must be >= 1")
        self.frac = float(frac)
        self.order = order
        self.trunc = float(trunc)
        self.cap = None if max_evals_per_sol is None else int(max_evals_per_sol)

    def optimize(self, population: np.ndarray, fitness: np.ndarray, fitness_func: Callable,
                 cardinality: np.ndarray, rng: Optional[np.random.Generator] = None,
                 **params: Any) -> Tuple[np.ndarray, np.ndarray]:
        card = np.asarray(cardinality)
        if card.ndim != 1 or np.any(card != 2):
            raise ValueError("GuidedHC supports binary variables only")
        fit_arr = np.asarray(fitness, dtype=float)
        if fit_arr.ndim == 2 and fit_arr.shape[1] != 1:
            raise ValueError("GuidedHC supports single-objective problems only")
        if len(population) == 0:
            return population.copy(), fit_arr.copy()
        rng = rng or np.random.default_rng()
        P = population.copy()
        F = fit_arr.reshape(len(P), -1)[:, 0].copy()
        n = P.shape[1]
        top = np.argsort(-F, kind="stable")[: max(2, int(len(P) * self.trunc))]
        p = np.clip(P[top].mean(0), 0.02, 0.98)
        for r in np.argsort(-F, kind="stable")[: max(1, int(len(P) * self.frac))]:
            x, fx = P[r], F[r]
            tried = np.zeros(n, bool)
            improved, used = True, 0
            while improved and (self.cap is None or used < self.cap):
                improved = False
                support = np.where(x == 1, p, 1 - p)
                order = rng.permutation(n) if self.order == "random" \
                    else np.argsort(support + 1e-6 * rng.random(n))
                for i in order:
                    if tried[i]:
                        continue
                    if self.cap is not None and used >= self.cap:
                        break
                    x[i] = 1 - x[i]
                    fn = float(np.asarray(fitness_func(x)).ravel()[0])
                    used += 1
                    if fn > fx:
                        fx, improved = fn, True
                        tried[:] = False
                        tried[i] = True        # flipping bit i back revisits the worse parent
                        break                  # re-rank the bits with the new support
                    x[i] = 1 - x[i]
                    tried[i] = True
            F[r] = fx
        return P, F.reshape(fit_arr.shape)
