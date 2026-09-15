"""
OneMax' (OneMax Prime) function for optimization benchmarking.

OneMax' is a slightly modified OneMax problem with a local deceptive optimum
at the all-zeros string.

Definition:
-----------
    OneMax'(x) = 1.5    if all bits in x are 0
               = sum(x) otherwise

Global optimum fitness = n (all ones string, for n >= 2).

References
----------
- Tian-Li Yu, Chi-Hsien Chang, and Ying-ping Chen (2025). "Working Principles of
  Model-Based Genetic Algorithms in PAC Framework: A Theory of Problem Decomposition."
  arXiv:2501.10777. Page 9.
"""

from typing import Callable
import numpy as np


def onemax_prime(vector: np.ndarray) -> float:
    """
    Evaluate the OneMax' function.

    Args:
        vector: Binary solution vector (2D input is flattened).

    Returns:
        1.5 if all bits are 0, else sum(vector).
    """
    if vector.ndim == 2:
        vector = vector.flatten()

    u = int(np.sum(vector))
    if u == 0:
        return 1.5
    return float(u)


def onemax_prime_optimum(n_vars: int) -> float:
    """Global optimum fitness value for OneMax'."""
    return float(n_vars)


def create_onemax_prime_objective_function() -> Callable:
    """
    Create a OneMax' objective function for use with an EDA.

    Returns:
        Objective function accepting 1D vector or 2D population array.
    """
    def objective(population: np.ndarray) -> np.ndarray:
        if population.ndim == 1:
            return np.array([onemax_prime(population)])

        pop_size = population.shape[0]
        u = np.sum(population, axis=1)

        fitness = u.astype(float)
        fitness[u == 0] = 1.5

        return fitness

    return objective
