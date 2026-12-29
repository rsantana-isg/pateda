"""
Concatenated Needle-in-a-Haystack (CNIAH) function for optimization benchmarking.

CNIAH consists of m non-overlapping subproblems of size k. Each subproblem gives
a reward of k if and only if all k bits are 1s, and 0 otherwise.

Definition:
-----------
    niah_k(b_0, ..., b_{k-1}) = k    if sum(b) == k
                             = 0    otherwise

    CNIAH(x) = sum_{i=0}^{m-1} niah_k(x_{ki}, ..., x_{ki+k-1})

Global optimum fitness = n (all ones string).

References
----------
- Tian-Li Yu, Chi-Hsien Chang, and Ying-ping Chen (2025). "Working Principles of
  Model-Based Genetic Algorithms in PAC Framework: A Theory of Problem Decomposition."
  arXiv:2501.10777. Table 1.
"""

from typing import Callable
import numpy as np


def cniah_n(vector: np.ndarray, k: int = 4) -> float:
    """
    Evaluate the Concatenated Needle-in-a-Haystack (CNIAH) function.

    Args:
        vector: Binary solution vector of length n (2D input is flattened).
        k: Block size (default: 4).

    Returns:
        Total fitness across all m = n/k blocks.
    """
    if vector.ndim == 2:
        vector = vector.flatten()

    n = len(vector)
    val = 0.0
    for i in range(0, n, k):
        block = vector[i:i + k]
        if np.sum(block) == k:
            val += float(k)

    return val


def cniah_optimum(n_vars: int, k: int = 4) -> float:
    """Global optimum fitness value for cniah_n."""
    return float(n_vars)


def create_cniah_objective_function(k: int = 4) -> Callable:
    """
    Create a CNIAH objective function for use with an EDA.

    Args:
        k: Block size (default: 4).

    Returns:
        Objective function accepting 1D vector or 2D population array.
    """
    def objective(population: np.ndarray) -> np.ndarray:
        if population.ndim == 1:
            return np.array([cniah_n(population, k)])

        pop_size = population.shape[0]
        fitness = np.zeros(pop_size, dtype=float)

        for i in range(pop_size):
            fitness[i] = cniah_n(population[i], k)

        return fitness

    objective.evaluate_population = objective
    return objective
