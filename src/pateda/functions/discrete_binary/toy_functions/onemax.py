"""
OneMax function

Simple test function that sums all bits. Optimal solution is all 1s.
"""

import numpy as np

try:
    from pateda._accelerated import has_c_problems, c_problems
except ImportError:
    has_c_problems = lambda: False
    c_problems = None


def onemax(x: np.ndarray):
    """
    OneMax function: sum of all elements

    This is one of the simplest test functions for binary optimization.
    The optimal solution is all ones.

    Args:
        x: Binary vector (or integer vector) or 2D population array

    Returns:
        Sum of all elements (or array of sums)
    """
    if x.ndim == 2:
        return evaluate_onemax_population(x)

    if has_c_problems():
        x_c = np.ascontiguousarray(x, dtype=np.int64)
        return float(c_problems.c_evaluate_onemax_single(x_c))

    return float(np.sum(x))


def evaluate_onemax_population(population: np.ndarray) -> np.ndarray:
    """Evaluate a population on OneMax in parallel via Cython when available."""
    if has_c_problems():
        pop_c = np.ascontiguousarray(population, dtype=np.int64)
        out = np.empty(population.shape[0], dtype=np.float64)
        c_problems.c_evaluate_onemax_population(pop_c, out)
        return out
    return np.sum(population, axis=1, dtype=float)


onemax.evaluate_population = evaluate_onemax_population
