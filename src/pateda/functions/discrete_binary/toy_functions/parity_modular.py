"""
Parity Modular Constraint Problem (MCparity).

The Parity Modular Constraint problem is an adaptation of the Modular Constraint
Problem (Watson, Buckley, and Mills 2011) where module solutions are odd-parity
bit-strings. A problem of size N = m * n is divided into m modules of size n.

Fitness function:
-----------------
    F = sum_{i=0}^{m-1} I(module_i has odd parity)
        + p_weight * sum_{k} ( count(module == type_k) )^2

where:
- I(...) is 1 if the module bitstring has odd parity (odd number of 1s), 0 otherwise.
- type_k represents each distinct odd-parity bitstring pattern of length n.
- p_weight is the between-module weighting parameter (default: 0.0001).

Global optimum fitness = m + p_weight * m^2 (when all m modules have the same odd-parity pattern).

References
----------
- J. R. Caldwell, R. A. Watson, C. Thies, and J. D. Knowles (2018).
  "Deep Optimisation: Solving Combinatorial Optimisation Problems using Deep Neural Networks."
  arXiv:1811.00784. Section 5, Equation 1, Table 2.
"""

from typing import Callable
import numpy as np

try:
    from pateda._accelerated import has_c_problems, c_problems
except ImportError:
    has_c_problems = lambda: False
    c_problems = None


def parity_modular(
    vector: np.ndarray,
    n_modules: int = 4,
    module_size: int = 4,
    p_weight: float = 0.0001,
) -> float:
    """
    Evaluate the Parity Modular Constraint Problem (MCparity).

    Args:
        vector: Binary solution vector of length N = n_modules * module_size (2D input is flattened).
        n_modules: Number of modules m (default: 4).
        module_size: Size of each module n (default: 4).
        p_weight: Weight for between-module fitness (default: 0.0001).

    Returns:
        Total fitness (within-module fitness + between-module fitness).
    """
    if vector.ndim == 2:
        vector = vector.flatten()

    n_expected = n_modules * module_size
    if len(vector) != n_expected:
        raise ValueError(
            f"parity_modular with m={n_modules}, n={module_size} requires length {n_expected}, got {len(vector)}"
        )

    if has_c_problems():
        v_c = np.ascontiguousarray(vector, dtype=np.int64)
        return float(c_problems.c_evaluate_parity_modular_single(v_c, int(n_modules), int(module_size), float(p_weight)))

    within_module = 0.0
    type_counts = {}

    for i in range(n_modules):
        mod_bits = tuple(vector[i * module_size:(i + 1) * module_size])
        ones_count = sum(mod_bits)
        if ones_count % 2 == 1:
            within_module += 1.0
            type_counts[mod_bits] = type_counts.get(mod_bits, 0) + 1

    between_module = sum(count ** 2 for count in type_counts.values()) * p_weight

    return within_module + between_module


def parity_modular_optimum(
    n_modules: int = 4,
    module_size: int = 4,
    p_weight: float = 0.0001,
) -> float:
    """Global optimum fitness value for MCparity."""
    return float(n_modules + p_weight * (n_modules ** 2))


def create_parity_modular_objective_function(
    n_modules: int = 4,
    module_size: int = 4,
    p_weight: float = 0.0001,
) -> Callable:
    """
    Create an MCparity objective function for use with an EDA.

    Args:
        n_modules: Number of modules m (default: 4).
        module_size: Size of each module n (default: 4).
        p_weight: Weight for between-module fitness (default: 0.0001).

    Returns:
        Objective function accepting 1D vector or 2D population array.
    """
    def objective(population: np.ndarray) -> np.ndarray:
        if population.ndim == 1:
            return np.array([parity_modular(population, n_modules, module_size, p_weight)])

        pop_size = population.shape[0]
        if has_c_problems():
            pop_c = np.ascontiguousarray(population, dtype=np.int64)
            out = np.empty(pop_size, dtype=np.float64)
            c_problems.c_evaluate_parity_modular_population(pop_c, int(n_modules), int(module_size), float(p_weight), out)
            return out

        fitness = np.zeros(pop_size, dtype=float)
        for i in range(pop_size):
            fitness[i] = parity_modular(population[i], n_modules, module_size, p_weight)

        return fitness

    objective.evaluate_population = objective
    return objective
