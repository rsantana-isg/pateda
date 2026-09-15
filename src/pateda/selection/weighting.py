"""
Selection-probability weighting for customized selection.

In a standard EDA, the model is learned from the selected population giving
every selected individual the same importance (uniform weight ``1/N``).
*Customized selection* (Santana, Mendiburu & Lozano, 2014) instead assigns
each selected individual ``i`` a probability ``p_i`` (with ``sum_i p_i == 1``)
that the learning method uses to weight its counts / probability tables.

This module turns a fitness vector over the selected population into such a
probability vector ``p`` according to a chosen *weighting* scheme:

* ``"uniform"``       -> ``p_i = 1/N`` (returned as ``None``, the
                         unweighted fast path).
* ``"proportional"``  -> ``p_i ∝ f_i`` after shifting fitness to be
                         non-negative (fitness-proportional / roulette).
* ``"boltzmann"``     -> ``p_i ∝ exp(beta * z_i)`` where ``z_i`` is the
                         standardised fitness, ``beta`` an inverse-temperature
                         controlling the sharpness of the distribution.

Fitness is assumed to be *maximised* (consistent with the rest of pateda),
so higher fitness always yields higher probability.
"""

from typing import Optional

import numpy as np

# Recognised weighting-scheme aliases.
UNIFORM_ALIASES = {None, "uniform", "none", "equal"}
PROPORTIONAL_ALIASES = {"proportional", "fitness_proportional", "fp", "roulette"}
BOLTZMANN_ALIASES = {"boltzmann", "boltzman", "exponential", "exp"}
RANKING_ALIASES = {"ranking", "rank", "linear_ranking"}
LOG_ALIASES = {"log", "logfitness", "log_fitness"}
BOLTZMANN_ESS_ALIASES = {"boltzmann_ess", "ess", "ess_boltzmann", "adaptive_boltzmann"}


def effective_sample_size_from_p(p: Optional[np.ndarray]) -> float:
    """Kish effective sample size ``(sum p)^2 / sum p^2`` of a probability vector
    (``= N`` for the uniform ``p = None``)."""
    if p is None:
        return float("inf")
    p = np.asarray(p, dtype=float)
    s2 = float(np.sum(p * p))
    return (float(np.sum(p)) ** 2 / s2) if s2 > 0 else float(len(p))


def ess_targeted_boltzmann(
    fitness: np.ndarray, target_ess_fraction: float = 0.7, max_beta: float = 50.0
) -> Optional[np.ndarray]:
    """Boltzmann weights whose inverse-temperature ``beta`` is chosen so that the
    effective sample size equals ``target_ess_fraction * N``.

    This is the ESS-preserving alternative to a fixed-``beta`` Boltzmann: it
    concentrates weight on the fittest individuals as much as the ESS budget
    allows and *no more*, so the finite-sample MI noise floor (``~ 1/ESS``) is
    kept under control while the true-dependency signal is boosted. ``beta`` is
    found by bisection on the (monotone) ESS(beta) curve. Returns ``None`` when
    the fitness is degenerate (all equal) or the target is >= 1 (uniform).
    """
    f = _to_1d_fitness(fitness)
    n = f.shape[0]
    if n == 0:
        return None
    std = np.std(f)
    if std <= 0 or target_ess_fraction >= 1.0:
        return None
    z = (f - np.mean(f)) / std
    target = float(np.clip(target_ess_fraction, 1e-3, 1.0)) * n

    def ess_at(beta: float) -> float:
        lp = beta * z
        lp -= lp.max()
        w = np.exp(lp)
        w /= w.sum()
        return effective_sample_size_from_p(w)

    if ess_at(max_beta) > target:      # even the sharpest beta keeps ESS high enough
        beta = max_beta
    else:
        lo, hi = 0.0, max_beta
        for _ in range(40):            # bisection: ESS is decreasing in beta
            mid = 0.5 * (lo + hi)
            if ess_at(mid) > target:
                lo = mid
            else:
                hi = mid
        beta = 0.5 * (lo + hi)
    lp = beta * z
    lp -= lp.max()
    w = np.exp(lp)
    total = w.sum()
    return w / total if total > 0 else None


def _to_1d_fitness(fitness: np.ndarray) -> np.ndarray:
    """Collapse a (N,) / (N, 1) / (N, m) fitness array to a 1-D vector.

    For multi-objective fitness the mean across objectives is used, mirroring
    :class:`~pateda.selection.boltzmann.BoltzmannSelection`.
    """
    f = np.asarray(fitness, dtype=float)
    if f.ndim == 2:
        if f.shape[1] == 1:
            f = f[:, 0]
        else:
            f = np.mean(f, axis=1)
    return f


def compute_selection_probabilities(
    fitness: np.ndarray,
    mode: Optional[str] = "uniform",
    beta: float = 1.0,
) -> Optional[np.ndarray]:
    """
    Compute a per-individual probability vector ``p`` from fitness.

    Args:
        fitness: Fitness of the selected individuals.  Shape ``(N,)``,
                 ``(N, 1)`` or ``(N, m)`` (multi-objective uses the mean).
        mode: Weighting scheme — ``"uniform"``, ``"proportional"`` or
              ``"boltzmann"`` (aliases accepted, case-insensitive).
        beta: Inverse-temperature for the Boltzmann scheme (ignored
              otherwise).  Larger ``beta`` concentrates probability on the
              fittest individuals; ``beta = 0`` recovers the uniform vector.

    Returns:
        A probability vector of length ``N`` summing to 1, or ``None`` when
        the scheme is uniform or degenerate (e.g. all fitness values equal).
        Returning ``None`` lets the learning methods take their original
        unweighted code path.

    Raises:
        ValueError: If ``mode`` is not a recognised weighting scheme.
    """
    key = mode.lower() if isinstance(mode, str) else mode

    if key in UNIFORM_ALIASES:
        return None

    f = _to_1d_fitness(fitness)
    n = f.shape[0]
    if n == 0:
        return None

    if key in PROPORTIONAL_ALIASES:
        shifted = f - np.min(f)
        total = shifted.sum()
        if total <= 0:
            # All fitness values equal -> uniform.
            return None
        return shifted / total

    if key in BOLTZMANN_ALIASES:
        # Standardise fitness so that ``beta`` has a scale-independent meaning
        # across problems with very different fitness magnitudes.
        mean = np.mean(f)
        std = np.std(f)
        if std <= 0:
            return None
        z = (f - mean) / std
        log_p = beta * z
        log_p -= np.max(log_p)  # log-sum-exp stability
        w = np.exp(log_p)
        total = w.sum()
        if total <= 0:
            return None
        return w / total

    if key in RANKING_ALIASES:
        # Linear ranking (Baker/Whitley): the fittest gets weight ``s`` and the
        # worst ``2-s``, linearly interpolated by rank, with pressure ``s = beta``
        # clamped to [1, 2]. Bounded weight ratio -> ESS stays ~O(N) regardless of
        # the fitness distribution (the ESS-preserving virtue vs Boltzmann).
        s = float(np.clip(beta, 1.0, 2.0))
        if s <= 1.0:
            return None
        order = np.argsort(f)                       # ascending: worst -> best
        rank = np.empty(n, dtype=float)
        rank[order] = np.arange(n)                  # 0 (worst) .. n-1 (best)
        w = (2.0 - s) + 2.0 * (s - 1.0) * rank / max(1, n - 1)
        total = w.sum()
        return w / total if total > 0 else None

    if key in LOG_ALIASES:
        # Log-fitness weighting: ``p_i ∝ log(1 + (f_i - f_min))``. Compresses the
        # fitness range, so a few outliers cannot dominate -> ESS-preserving.
        shifted = f - np.min(f)
        w = np.log1p(shifted)
        total = w.sum()
        if total <= 0:
            return None
        return w / total

    if key in BOLTZMANN_ESS_ALIASES:
        # ESS-targeted Boltzmann: ``beta`` here is the *target ESS fraction*.
        target = beta if 0.0 < beta < 1.0 else 0.7
        return ess_targeted_boltzmann(f, target_ess_fraction=target)

    raise ValueError(
        f"Unknown weighting mode {mode!r}. Choose 'uniform', 'proportional', "
        f"'boltzmann', 'ranking', 'log' or 'boltzmann_ess'."
    )
