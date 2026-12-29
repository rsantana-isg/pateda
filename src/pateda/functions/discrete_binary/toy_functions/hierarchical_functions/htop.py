"""
Hierarchical Transformation Optimisation Problem (HTOP).

HTOP is a hierarchical benchmark problem with controllable deep structure inspired
by HIFF. It uses a recursive 4-to-2 transformation based on a 4-to-2 encoder:
a block of 4 bits/symbols is transformed into 2 bits if it forms a one-hot string:

    a b c d | t(a,b,c,d) | f(a,b,c,d)
    --------+------------+-----------
    1 0 0 0 |    0 0     |     1
    0 1 0 0 |    0 1     |     1
    0 0 1 0 |    1 0     |     1
    0 0 0 1 |    1 1     |     1
   otherwise|     -      |     0

If a block contains any null symbol '-', it maps to '-' and contributes 0 fitness.
Evaluation proceeds recursively across p levels for a problem of size N = 4^p.

References
----------
- J. R. Caldwell, R. A. Watson, C. Thies, and J. D. Knowles (2018).
  "Deep Optimisation: Solving Combinatorial Optimisation Problems using Deep Neural Networks."
  arXiv:1811.00784. Section 4, Table 1.
"""

from typing import Callable
import numpy as np


# Mapping from 4-bit tuple to (transformed 2-bit tuple, fitness contribution)
_HTOP_TRANSFORM = {
    (1, 0, 0, 0): ((0, 0), 1.0),
    (0, 1, 0, 0): ((0, 1), 1.0),
    (0, 0, 1, 0): ((1, 0), 1.0),
    (0, 0, 0, 1): ((1, 1), 1.0),
}


def htop(vector: np.ndarray, p: int = 2) -> float:
    """
    Evaluate the Hierarchical Transformation Optimisation Problem (HTOP).

    Args:
        vector: Binary solution vector of length N = 4^p (2D input is flattened).
        p: Number of hierarchical levels (default: 2, N = 16).

    Returns:
        Total fitness across all hierarchical levels.
    """
    if vector.ndim == 2:
        vector = vector.flatten()

    n_expected = 4 ** p
    if len(vector) != n_expected:
        raise ValueError(f"HTOP with p={p} requires vector length {n_expected}, got {len(vector)}")

    current_symbols = [int(b) for b in vector]
    total_fitness = 0.0

    for level in range(p):
        next_symbols = []
        n_blocks = len(current_symbols) // 4
        for i in range(n_blocks):
            block = tuple(current_symbols[i * 4:(i + 1) * 4])
            if any(s is None for s in block):
                next_symbols.extend([None, None])
            elif block in _HTOP_TRANSFORM:
                trans_bits, score = _HTOP_TRANSFORM[block]
                total_fitness += score
                next_symbols.extend(trans_bits)
            else:
                next_symbols.extend([None, None])
        current_symbols = next_symbols

    return total_fitness


def htop_optimum(p: int = 2) -> float:
    """
    Global optimum value for HTOP with p levels.

    Sum of 2^(2p - 1 - h) for h = 1...p.
    """
    return float(sum(2 ** (2 * p - 1 - h) for h in range(1, p + 1)))


def create_htop_objective_function(p: int = 2) -> Callable:
    """
    Create an HTOP objective function for use with an EDA.

    Args:
        p: Number of hierarchical levels (N = 4^p).

    Returns:
        Objective function accepting 1D vector or 2D population array.
    """
    def objective(population: np.ndarray) -> np.ndarray:
        if population.ndim == 1:
            return np.array([htop(population, p)])

        pop_size = population.shape[0]
        fitness = np.zeros(pop_size, dtype=float)

        for i in range(pop_size):
            fitness[i] = htop(population[i], p)

        return fitness

    objective.evaluate_population = objective
    return objective
