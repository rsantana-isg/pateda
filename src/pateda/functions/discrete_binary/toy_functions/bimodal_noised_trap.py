"""
Noised Bimodal Deceptive Trap function for optimization benchmarking.

Introduced by Przewozniczek, Frej, & Komarnicki (2020) to increase the number
of suboptima and make suboptima vary in unitation.

Definition:
-----------
For a block of size k=10 with unitation u:
    f(u) = [4, 0, 2, 1, 3, 2, 3, 1, 2, 0, 4] for u in 0..10

The genome is split into non-overlapping blocks of size 10 and per-block values
are summed. Global optima are all-zeros and all-ones strings.

References
----------
- Michal W. Przewozniczek, Bartosz Frej, and Marcin M. Komarnicki (2020).
  "On measuring and improving the quality of linkage learning in modern
  evolutionary algorithms applied to solve partially additively separable problems."
  GECCO '20, pp. 742-750. Section 6.1, Table 1.
"""

from typing import Callable
import numpy as np

from pateda._accelerated import has_c_problems, c_problems

# Table 1: Values for order-10 noised bimodal deceptive function
_NOISED_BIMODAL_TABLE = np.array([4.0, 0.0, 2.0, 1.0, 3.0, 2.0, 3.0, 1.0, 2.0, 0.0, 4.0])


def bimodal_noised_trap_partition(vector: np.ndarray) -> float:
    """Evaluate a single 10-bit block of the noised bimodal deceptive trap."""
    u = int(np.sum(vector))
    if 0 <= u <= 10:
        return float(_NOISED_BIMODAL_TABLE[u])
    raise ValueError(f"Block size must be 10, got unitation {u}")


def bimodal_noised_trap_n(vector: np.ndarray) -> float:
    """
    Evaluate the concatenated noised bimodal deceptive trap (blocks of size 10).

    Args:
        vector: Binary solution vector of length n (must be a multiple of 10).

    Returns:
        Sum of per-block noised bimodal trap values.
    """
    if vector.ndim == 2:
        vector = vector.flatten()

    n = len(vector)
    if n % 10 != 0:
        raise ValueError(f"bimodal_noised_trap_n requires vector length multiple of 10, got {n}")

    return float(sum(bimodal_noised_trap_partition(vector[i:i + 10])
                     for i in range(0, n, 10)))


def bimodal_noised_trap_optimum(n_vars: int) -> float:
    """Global optimum fitness value for bimodal_noised_trap_n."""
    return float((n_vars // 10) * 4.0)


def bimodal_noised_trap_population(population: np.ndarray) -> np.ndarray:
    """Vectorised batch evaluation of the noised bimodal trap (``(N, n)`` -> ``(N,)``)."""
    pop = np.asarray(population)
    n = pop.shape[1]
    if n % 10 != 0:
        raise ValueError(f"bimodal_noised_trap_n requires vector length multiple of 10, got {n}")
    if has_c_problems():
        try:
            out = np.empty(pop.shape[0], dtype=np.float64)
            c_problems.c_evaluate_bimodal_noised_trap_population(
                np.ascontiguousarray(pop, dtype=np.int64), out)
            return out
        except Exception:
            pass
    u = pop.reshape(pop.shape[0], n // 10, 10).sum(axis=2).astype(np.int64)
    return _NOISED_BIMODAL_TABLE[u].sum(axis=1)


def create_bimodal_noised_trap_objective_function() -> Callable:
    """
    Create a noised bimodal deceptive trap objective for use with an EDA.

    Returns:
        Objective function accepting 1D vector or 2D population array; it also exposes
        ``evaluate_population`` (batch path used by ``EDA.evaluate_fitness``).
    """
    def objective(population: np.ndarray) -> np.ndarray:
        population = np.asarray(population)
        if population.ndim == 1:
            return np.array([bimodal_noised_trap_n(population)])
        return bimodal_noised_trap_population(population)

    objective.evaluate_population = objective
    return objective
