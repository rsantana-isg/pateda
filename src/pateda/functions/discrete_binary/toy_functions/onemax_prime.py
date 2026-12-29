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

try:
    from pateda._accelerated import has_c_problems, c_problems
except ImportError:
    has_c_problems = lambda: False
    c_problems = None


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

    if has_c_problems():
        v_c = np.ascontiguousarray(vector, dtype=np.int64)
        return float(c_problems.c_evaluate_onemax_prime_single(v_c))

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
        if has_c_problems():
            pop_c = np.ascontiguousarray(population, dtype=np.int64)
            out = np.empty(pop_size, dtype=np.float64)
            c_problems.c_evaluate_onemax_prime_population(pop_c, out)
            return out

        u = np.sum(population, axis=1)
        fitness = u.astype(float)
        fitness[u == 0] = 1.5
        return fitness

    objective.evaluate_population = objective
    return objective
