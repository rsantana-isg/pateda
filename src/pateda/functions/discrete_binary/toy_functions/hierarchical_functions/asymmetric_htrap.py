"""
Asymmetric hierarchical deceptive trap function (AsymHTrapK).

The asymmetric variant of :mod:`~...hierarchical_functions.htrap`: the genome
(length ``n = k^L``) has the same ``k``-ary tree structure, but a block's
optimum is a single 0 in the first position and ones elsewhere (``u == k-1`` with
``x[0] == 0``), and the upward symbol mapping is asymmetric so that the optimum
and the deceptive attractor are no longer complements at any level.

Per-group contribution (GOMEA AsymHTrapK, Eq. 5)::

    g(x, k) = 0                        if '-' in x
            = 1                        elif u(x) == k-1 and x[0] == 0
            = 0.9 * (k - u(x)) / k     otherwise

Upward mapping of a group with block index ``b`` (matching the GOMEA C++
``asymmetricHierarchicalDeceptiveTrapBBO_t``): the optimal block maps to 0 when
``b mod k == 0`` and to 1 otherwise; the all-zeros block maps to 0; everything
else maps to '-'.  Each level is weighted by ``k^h`` (h = height, 1 at bottom).
Because the trap is no longer deceptive for ``k == 3``, ``k >= 4`` is required
(the paper studies AsymHTrap4).

References
----------
- M. Pelikan and D. E. Goldberg (2001). "Escaping hierarchical traps with
  competent genetic algorithms." GECCO. (hierarchical trap structure)
- A. Bouter, D. Thierens and P. A. N. Bosman (2025). "The Pitfalls and
  Potentials of Adding Gene-invariance to Optimal Mixing." GECCO Companion,
  Eq. 5 (AsymHTrapK; introduced in that paper).
"""

import numpy as np

from pateda.functions.discrete_binary.toy_functions.hierarchical_functions.htrap import (
    _n_levels,
)


def asymmetric_hierarchical_trap(vector: np.ndarray, k: int = 4) -> float:
    """Evaluate the asymmetric hierarchical deceptive trap (AsymHTrapK).

    Args:
        vector: Binary solution vector, length ``n = k^L`` (2D input flattened).
        k: Trap/branching size (>= 4; default 4).

    Returns:
        AsymHTrap fitness (higher is better); global optimum value ``L * n``
        (see :func:`asymmetric_hierarchical_trap_optimum`).
    """
    if vector.ndim == 2:
        vector = vector.flatten()
    if k < 4:
        raise ValueError("asymmetric hierarchical trap requires a trap size k >= 4")
    n = len(vector)
    _n_levels(n, k)                                  # validates n = k^L

    symbols = [int(b) for b in vector]
    result = 0.0
    level_multiplier = float(k)
    n_sym = n
    while n_sym >= k:
        level_result = 0.0
        nxt = []
        for bi, i in enumerate(range(0, n_sym, k)):
            block = symbols[i:i + k]
            if any(s is None for s in block):
                nxt.append(None)
                continue
            u = sum(block)
            optimal = (u == k - 1 and block[0] == 0)
            level_result += 1.0 if optimal else 0.9 * (k - u) / k
            # asymmetric upward mapping
            if optimal:
                nxt.append(0 if bi % k == 0 else 1)
            elif u == 0:
                nxt.append(0)
            else:
                nxt.append(None)
        result += level_result * level_multiplier
        level_multiplier *= k
        symbols = nxt
        n_sym //= k
    return result


def asymmetric_hierarchical_trap_optimum(n_vars: int, k: int = 4) -> float:
    """Global-optimum fitness of :func:`asymmetric_hierarchical_trap`."""
    return float(_n_levels(n_vars, k) * n_vars)


def create_asymmetric_hierarchical_trap_objective_function(k: int = 4):
    """Create an asymmetric hierarchical deceptive-trap objective (AsymHTrapK)."""
    def objective(population: np.ndarray) -> np.ndarray:
        if population.ndim == 1:
            return np.array([asymmetric_hierarchical_trap(population, k)])
        return np.array([asymmetric_hierarchical_trap(population[i], k)
                         for i in range(population.shape[0])])
    objective.evaluate_population = objective
    return objective
