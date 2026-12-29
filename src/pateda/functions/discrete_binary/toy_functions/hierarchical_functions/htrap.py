"""
Hierarchical deceptive trap function (HTrapK).

The genome (length ``n = k^L``) is viewed as a balanced ``k``-ary tree.  At each
level, contiguous groups of ``k`` symbols map upward to a single symbol: all
zeros -> 0, all ones -> 1, anything mixed -> '-' (null).  Every group at every
level contributes an order-``k`` deceptive-trap value, weighted by ``k^h`` with
``h`` the level height (1 at the bottom).  At non-top levels the block optimum
(all ones) and the deceptive attractor (all zeros) score equally, so the trap is
truly hierarchical; the tie is broken only at the top level (weight ``w = 0.9``
on the deceptive branch), making the all-ones string the unique global optimum.

Per-group contribution (GOMEA HTrapK, Eq. 2)::

    g(x, k, h) = 0                            if '-' in x
               = 1                            elif u(x) == k
               = w(h) * (k - u(x) - 1)/(k-1)  otherwise

with ``w(h) = 0.9`` at the top level and ``1`` otherwise, and ``u(x)`` the
number of ones.  This matches the GOMEA C++
``hierarchicalDeceptiveTrapBBO_t`` exactly.

References
----------
- M. Pelikan and D. E. Goldberg (2001). "Escaping hierarchical traps with
  competent genetic algorithms." GECCO.
- M. Pelikan (2005). "Hierarchical Bayesian Optimization Algorithm." Springer.
- A. Bouter, D. Thierens and P. A. N. Bosman (2025). "The Pitfalls and
  Potentials of Adding Gene-invariance to Optimal Mixing." GECCO Companion,
  Eq. 2 (HTrapK).
"""

import numpy as np


def _n_levels(n: int, k: int) -> int:
    """Number of tree levels L with k^L == n (raises if n is not a power of k)."""
    levels, s = 0, n
    while s > 1:
        if s % k != 0:
            raise ValueError(f"HTrap requires n = k^L; n={n} is not a power of k={k}")
        s //= k
        levels += 1
    return levels


def _trap_contrib(u: int, k: int, w: float) -> float:
    """Per-group deceptive contribution (u ones, k symbols, weight w)."""
    if u == k:
        return 1.0
    return w * (k - u - 1) / (k - 1)


def hierarchical_trap(vector: np.ndarray, k: int = 3) -> float:
    """Evaluate the hierarchical deceptive trap (HTrapK) on a binary vector.

    Args:
        vector: Binary solution vector, length ``n = k^L`` (2D input flattened).
        k: Trap/branching size (>= 3; default 3).

    Returns:
        HTrap fitness (higher is better).  The all-ones string is the unique
        global optimum with value ``L * n`` (see :func:`hierarchical_trap_optimum`).
    """
    if vector.ndim == 2:
        vector = vector.flatten()
    if k < 3:
        raise ValueError("hierarchical trap requires a trap size k >= 3")
    n = len(vector)
    _n_levels(n, k)                                  # validates n = k^L

    symbols = [int(b) for b in vector]               # 0, 1, or None ('-')
    result = 0.0
    level_multiplier = float(k)
    n_sym = n
    while n_sym >= k:
        top_level = (n_sym == k)                     # last iteration -> tree root
        w = 0.9 if top_level else 1.0
        level_result = 0.0
        nxt = []
        for i in range(0, n_sym, k):
            block = symbols[i:i + k]
            if any(s is None for s in block):
                nxt.append(None)
                continue                             # '-' present -> contributes 0
            u = sum(block)
            level_result += _trap_contrib(u, k, w)
            nxt.append(1 if u == k else (0 if u == 0 else None))
        result += level_result * level_multiplier
        level_multiplier *= k
        symbols = nxt
        n_sym //= k
    return result


def hierarchical_trap_optimum(n_vars: int, k: int = 3) -> float:
    """Global-optimum fitness of :func:`hierarchical_trap` (all-ones string)."""
    return float(_n_levels(n_vars, k) * n_vars)


def create_hierarchical_trap_objective_function(k: int = 3):
    """Create a hierarchical deceptive-trap objective (HTrapK) for use with an EDA."""
    def objective(population: np.ndarray) -> np.ndarray:
        if population.ndim == 1:
            return np.array([hierarchical_trap(population, k)])
        return np.array([hierarchical_trap(population[i], k)
                         for i in range(population.shape[0])])
    objective.evaluate_population = objective
    return objective
