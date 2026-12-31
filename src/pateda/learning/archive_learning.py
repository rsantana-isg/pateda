"""
Archive learning: learn from a fitness-weighted resample of *all* evaluated solutions

Wraps a learner.  Instead of fitting the model to the current selected set only, it fits
it to a resample of the run's whole evaluation archive, drawn with softmax weights over
the z-scored fitness (``beta = 0`` -> uniform), optionally mixed with the selected set.
This is the model-side counterpart of a population pyramid's memory.  Until the archive
holds at least twice the selected-set size the inner learner sees the selected set
unchanged.

The EDA driver gives the learner the run's evaluation archive (``needs_archive``).
Single-objective problems only (the archive stores scalar fitness).

References
----------
- Prototype in the EDA-vs-P3 campaign (``campaign/operators.py``, operator O2).
"""

from typing import Any, Optional

import numpy as np

from pateda.core.components import LearningMethod


class ArchiveLearning(LearningMethod):
    """Wrap ``inner`` so it learns from an archive resample (see module docstring).

    Parameters
    ----------
    inner : LearningMethod
        The wrapped learner.
    beta : float
        Inverse temperature of the softmax weights over z-scored archive fitness.
    mix : float in [0, 1]
        Fraction of the learning sample drawn from the archive; the rest is the best of
        the selected set.
    """

    needs_archive = True
    accepts_rng = True

    def __init__(self, inner: LearningMethod, beta: float = 2.0, mix: float = 1.0):
        if not 0.0 <= mix <= 1.0:
            raise ValueError("mix must be in [0, 1]")
        self.inner = inner
        self.beta = float(beta)
        self.mix = float(mix)

    def learn(self, generation: int, n_vars: int, cardinality: np.ndarray,
              population: np.ndarray, fitness: np.ndarray, archive: Any = None,
              rng: Optional[np.random.Generator] = None, **params: Any):
        fit_arr = np.asarray(fitness, dtype=float)
        if fit_arr.ndim == 2 and fit_arr.shape[1] > 1:
            raise ValueError("ArchiveLearning supports single-objective problems only")
        if getattr(self.inner, "accepts_rng", False) and rng is not None:
            params = {**params, "rng": rng}
        m = 0 if archive is None else len(archive.X)
        k = len(population)
        k_arch = int(round(self.mix * k))
        if m == 0 or k == 0 or k_arch == 0 or m < 2 * k:
            return self.inner.learn(generation, n_vars, cardinality, population, fitness,
                                    **params)
        rng = rng or np.random.default_rng(generation)
        X = np.asarray(archive.X)
        F = np.asarray(archive.F, dtype=float)
        finite = np.isfinite(F)
        if not np.any(finite):
            w = np.full(m, 1.0 / m)
        else:
            f_fin = F[finite]
            z = np.zeros(m, dtype=float)
            z[finite] = (f_fin - f_fin.mean()) / (f_fin.std() + 1e-12)
            logits = self.beta * z
            logits = logits - logits[finite].max()
            w = np.zeros(m, dtype=float)
            w[finite] = np.exp(logits[finite])
            s = w.sum()
            w = w / s if s > 0 and np.isfinite(s) else np.where(finite, 1.0 / finite.sum(), 0.0)
        idx = rng.choice(m, size=k_arch, replace=True, p=w)
        if k_arch < k:
            sel_f = fit_arr.reshape(-1)
            top = np.argsort(-sel_f, kind="stable")[: k - k_arch]
            pop = np.vstack([X[idx], population[top]])
            fit = np.concatenate([F[idx], sel_f[top]])
        else:
            pop, fit = X[idx], F[idx]
        if fit_arr.ndim == 2:
            fit = fit[:, np.newaxis]
        params = {kk: v for kk, v in params.items() if kk != "p"}   # weights no longer match rows
        return self.inner.learn(generation, n_vars, cardinality, pop, fit, **params)

    def __getattr__(self, name: str):
        if name == "inner":                    # not yet set (copy / pickle)
            raise AttributeError(name)
        return getattr(self.inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in ("inner", "beta", "mix") and "inner" in self.__dict__ and hasattr(self.inner, name):
            setattr(self.inner, name, value)
        else:
            super().__setattr__(name, value)
