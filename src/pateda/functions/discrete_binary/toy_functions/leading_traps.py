"""
LeadingTraps function for optimization benchmarking.

LeadingTraps combines the concepts of LeadingOnes and concatenated deceptive traps:
the genome is split into m non-overlapping blocks of size k. A block contributes its
trap fitness if and only if all preceding blocks are at their global optimum (all 1s).

Definition:
-----------
    f(x) = sum_{i=0}^{m-1} L_i * trap_k(x_{ki}, ..., x_{ki+k-1})

where L_0 = 1, and for i >= 1:
    L_i = 1    if L_{i-1} == 1 and trap_k(block_{i-1}) == k
        = 0    otherwise

Global optimum fitness = n (all ones string).

References
----------
- Tian-Li Yu, Chi-Hsien Chang, and Ying-ping Chen (2025). "Working Principles of
  Model-Based Genetic Algorithms in PAC Framework: A Theory of Problem Decomposition."
  arXiv:2501.10777. Table 1.
"""

from typing import Callable
import numpy as np

from pateda.functions.discrete_binary.toy_functions.trap import trap_partition

try:
    from pateda._accelerated import has_c_problems, c_problems
except ImportError:
    has_c_problems = lambda: False
    c_problems = None


def leading_traps_n(vector: np.ndarray, k: int = 4) -> float:
    """
    Evaluate the LeadingTraps function.

    Args:
        vector: Binary solution vector of length n (2D input is flattened).
        k: Block size (default: 4).

    Returns:
        Total fitness value.
    """
    if vector.ndim == 2:
        vector = vector.flatten()

    if has_c_problems():
        v_c = np.ascontiguousarray(vector, dtype=np.int64)
        return float(c_problems.c_evaluate_leading_traps_single(v_c, int(k)))

    n = len(vector)
    val = 0.0

    for i in range(0, n, k):
        block = vector[i:i + k]
        score = trap_partition(block, k)
        val += score
        # If block is not optimal (score != k), subsequent blocks contribute 0
        if score < k:
            break

    return val


def leading_traps_optimum(n_vars: int, k: int = 4) -> float:
    """Global optimum fitness value for leading_traps_n."""
    return float(n_vars)


def create_leading_traps_objective_function(k: int = 4) -> Callable:
    """
    Create a LeadingTraps objective function for use with an EDA.

    Args:
        k: Block size (default: 4).

    Returns:
        Objective function accepting 1D vector or 2D population array.
    """
    def objective(population: np.ndarray) -> np.ndarray:
        if population.ndim == 1:
            return np.array([leading_traps_n(population, k)])

        pop_size = population.shape[0]
        if has_c_problems():
            pop_c = np.ascontiguousarray(population, dtype=np.int64)
            out = np.empty(pop_size, dtype=np.float64)
            c_problems.c_evaluate_leading_traps_population(pop_c, int(k), out)
            return out

        fitness = np.zeros(pop_size, dtype=float)
        for i in range(pop_size):
            fitness[i] = leading_traps_n(population[i], k)

        return fitness

    objective.evaluate_population = objective
    return objective
