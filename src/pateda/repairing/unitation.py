"""
Unitation-based repairing for binary optimization problems.

This module provides constraint repair mechanisms for binary solutions
where the number of ones must be within a specified range.

Author: Roberto Santana (roberto.santana@ehu.es)
Ported to Python: 2025
"""

import numpy as np
from typing import Optional, Sequence, Tuple


def unitation_repairing(
    pop: np.ndarray,
    range_values: Tuple[int, int],
    repairing_params: Optional[dict] = None,
    rng: Optional[np.random.Generator] = None,
    cardinality: Optional[np.ndarray] = None,
    value_probs: Optional[Sequence[np.ndarray]] = None,
) -> np.ndarray:
    """
    Repair binary solutions to ensure the number of ones is within specified bounds.

    For a problem with binary representation, this function modifies the solutions
    to ensure the number of ones is within the minimum and maximum bounds. If a
    solution has too few ones, random zeros are flipped to ones. If it has too
    many ones, random ones are flipped to zeros.

    Parameters
    ----------
    pop : np.ndarray
        Population matrix of shape (n_individuals, n_variables) with binary values.
    range_values : Tuple[int, int]
        Tuple where:
        - range_values[0]: Minimum number of ones allowed
        - range_values[1]: Maximum number of ones allowed
    repairing_params : Optional[dict], default=None
        Not used for this function. Included for API consistency.
    rng : Optional[np.random.Generator], default=None
        Random generator used to pick the flipped variables.  Pass one for
        reproducible repairs; ``None`` uses a fresh unseeded generator.
    cardinality : Optional[np.ndarray], default=None
        Variable cardinalities.  ``None`` or all ``<= 2``: the binary behaviour described
        above.  If some variable has more than two values the constraint is generalised to
        the **number of non-zero entries** (value ``0`` = inactive): too few non-zero entries
        -> random zero entries receive a non-zero value; too many -> random non-zero entries
        are set to ``0``.
    value_probs : Optional[Sequence[np.ndarray]], default=None
        Multi-valued case only: ``value_probs[i]`` are the probabilities of the non-zero values
        ``1..r_i-1`` of variable ``i`` used when an entry must be activated (renormalised;
        default uniform).

    Returns
    -------
    np.ndarray
        Repaired population with the same shape as input.

    Examples
    --------
    >>> import numpy as np
    >>> pop = np.array([[1, 0, 0, 1, 0],
    ...                  [1, 1, 1, 1, 1],
    ...                  [0, 0, 0, 0, 0]])
    >>> range_values = (2, 3)
    >>> repaired = unitation_repairing(pop, range_values)
    >>> # Each solution will have between 2 and 3 ones

    Notes
    -----
    - The function processes each individual in the population independently
    - Random selection is used when multiple variables could be flipped
    - Original version: MATEDA 2.0 (8/26/2008)
    """
    if rng is None:
        rng = np.random.default_rng()
    n_individuals, n_variables = pop.shape
    new_pop = pop.copy()
    if cardinality is not None:
        card_arr = np.asarray(cardinality, dtype=int)
        if card_arr.ndim == 0:
            card_arr = np.full(n_variables, int(card_arr), dtype=int)
        if np.any(card_arr > 2):
            return _nonzero_repairing(new_pop, range_values, rng, card_arr, value_probs)

    for i in range(n_individuals):
        n_ones = np.sum(pop[i, :])
        n_zeros = n_variables - n_ones

        if n_ones < range_values[0]:
            # There are fewer ones than needed
            n_new_ones = range_values[0] - n_ones
            pos_zeros = np.where(pop[i, :] == 0)[0]

            # Randomly select which zeros to flip to ones
            selected_zeros = rng.choice(pos_zeros, size=n_new_ones, replace=False)
            new_pop[i, selected_zeros] = 1

        elif n_ones > range_values[1]:
            # There are more ones than needed
            n_new_zeros = n_ones - range_values[1]
            pos_ones = np.where(pop[i, :] == 1)[0]

            # Randomly select which ones to flip to zeros
            selected_ones = rng.choice(pos_ones, size=n_new_zeros, replace=False)
            new_pop[i, selected_ones] = 0

    return new_pop


def _nonzero_repairing(pop, range_values, rng, cardinality, value_probs):
    """Multi-valued generalisation: keep the number of non-zero entries within the range."""
    n_individuals, n_variables = pop.shape
    can_activate = cardinality >= 2
    if range_values[0] > int(can_activate.sum()):
        raise ValueError(
            f"cannot have {range_values[0]} non-zero entries: only {int(can_activate.sum())} "
            "variables have a non-zero value")
    for i in range(n_individuals):
        row = pop[i]
        nonzero = np.flatnonzero(row != 0)
        n_nz = nonzero.size
        if n_nz < range_values[0]:
            cand = np.flatnonzero((row == 0) & can_activate)
            chosen = rng.choice(cand, size=range_values[0] - n_nz, replace=False)
            for v in chosen:
                r = int(cardinality[v])
                if value_probs is not None and value_probs[v] is not None:
                    w = np.asarray(value_probs[v], dtype=float)[: r - 1]
                    w = w / w.sum() if w.sum() > 0 else np.full(r - 1, 1.0 / (r - 1))
                    row[v] = 1 + int(rng.choice(r - 1, p=w))
                else:
                    row[v] = 1 + int(rng.integers(0, r - 1))
        elif n_nz > range_values[1]:
            chosen = rng.choice(nonzero, size=n_nz - range_values[1], replace=False)
            row[chosen] = 0
    return pop
