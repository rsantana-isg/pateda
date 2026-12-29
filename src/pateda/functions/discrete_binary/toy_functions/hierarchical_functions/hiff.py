"""
Hierarchical If-and-only-If (HIFF) function.

HIFF (Watson, Hornby & Pollack, 1998) is a hierarchical benchmark visualised as
a balanced binary tree over the ``n`` variables (``n`` a power of 2).  At every
level the string is split into contiguous blocks whose size doubles (1, 2, 4,
..., n); a block contributes its size to the fitness iff all of its bits are
equal.  Both the all-ones and the all-zeros strings are global optima.

This is a clean, size-unbounded reimplementation of the HIFF that previously
lived in ``additive_decomposable.hiff`` (which was capped at ``n <= 1024``); it
produces identical values and matches the GOMEA benchmark implementation
(``hierarchicalIfAndOnlyIfBBO_t``) exactly (verified exhaustively for
``n in {2,4,8,16}``).

References
----------
- R. A. Watson, G. S. Hornby and J. B. Pollack (1998). "Modeling building-block
  interdependency." PPSN V, LNCS 1498, pp. 97-106.
- A. Bouter, D. Thierens and P. A. N. Bosman (2025). "The Pitfalls and
  Potentials of Adding Gene-invariance to Optimal Mixing." GECCO Companion.
  (HIFF as a hierarchical benchmark; see also Pelikan 2005.)
"""

import numpy as np

try:
    from pateda._accelerated import has_c_problems, c_problems
except ImportError:
    has_c_problems = lambda: False
    c_problems = None


def _is_power_of_two(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def hiff(vector: np.ndarray) -> float:
    """Evaluate the HIFF function on a binary vector (higher is better).

    Blocks of size 1, 2, 4, ..., n are scored; a block contributes its size iff
    all its bits are equal.  Length ``n`` must be a power of two.

    Args:
        vector: Binary solution vector (2D input is flattened).

    Returns:
        HIFF fitness value.  Global optima (all-zeros / all-ones) reach
        ``(log2(n) + 1) * n`` (see :func:`hiff_optimum`).
    """
    if vector.ndim == 2:
        vector = vector.flatten()
    n = len(vector)
    if not _is_power_of_two(n):
        raise ValueError(f"HIFF requires a power-of-two length, got n={n}")

    if has_c_problems():
        v_c = np.ascontiguousarray(vector, dtype=np.int64)
        return float(c_problems.c_evaluate_hiff_single(v_c))

    x = np.asarray(vector, dtype=int)
    total = 0.0
    block = 1
    while block <= n:
        # a block is uniform iff its min == its max
        blocks = x.reshape(n // block, block)
        uniform = (blocks.min(axis=1) == blocks.max(axis=1))
        total += float(uniform.sum()) * block
        block *= 2
    return total


def hiff_optimum(n_vars: int) -> float:
    """Global-optimum fitness of :func:`hiff` for ``n_vars`` (a power of two)."""
    if not _is_power_of_two(n_vars):
        raise ValueError(f"HIFF requires a power-of-two length, got n={n_vars}")
    return float((int(np.log2(n_vars)) + 1) * n_vars)


def create_hiff_objective_function():
    """Create a HIFF objective function for use with an EDA."""
    def objective(population: np.ndarray) -> np.ndarray:
        if population.ndim == 1:
            return np.array([hiff(population)])
        pop_size = population.shape[0]
        if has_c_problems():
            pop_c = np.ascontiguousarray(population, dtype=np.int64)
            out = np.empty(pop_size, dtype=np.float64)
            c_problems.c_evaluate_hiff_population(pop_c, out)
            return out
        return np.array([hiff(population[i]) for i in range(pop_size)])

    objective.evaluate_population = objective
    return objective
