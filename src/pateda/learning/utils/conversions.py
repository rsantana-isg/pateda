"""
Utility functions for cardinality conversions

These functions handle conversions between different representations
of discrete variables, equivalent to MATEDA's utility functions.
"""

import numpy as np
from typing import List

from pateda._accelerated import has_c_marginal_prob
from pateda.core.dispatch import ensure_contiguous_int64


def find_acc_card(size: int, card: np.ndarray) -> np.ndarray:
    """
    Calculate accumulated cardinalities for index conversions

    Args:
        size: Number of variables
        card: Cardinalities of variables

    Returns:
        Accumulated cardinalities array
    """
    if size == 0:
        return np.array([], dtype=int)

    if has_c_marginal_prob():
        try:
            from pateda._accelerated import c_marginal_prob
            card_c = ensure_contiguous_int64(np.asarray(card))
            return np.asarray(c_marginal_prob.c_find_acc_card(size, card_c))
        except Exception:
            pass

    acc_card = np.zeros(size, dtype=int)
    acc_card[0] = 1
    for i in range(1, size):
        acc_card[i] = acc_card[i - 1] * card[i - 1]
    return acc_card


def num_convert_card(values: np.ndarray, size: int, acc_card: np.ndarray) -> int:
    """
    Convert variable values to a single index

    Args:
        values: Variable values (size,)
        size: Number of variables
        acc_card: Accumulated cardinalities

    Returns:
        Single index representing the combination
    """
    if has_c_marginal_prob() and size > 0:
        try:
            from pateda._accelerated import c_marginal_prob
            val_c = ensure_contiguous_int64(np.asarray(values))
            acc_c = ensure_contiguous_int64(np.asarray(acc_card))
            return int(c_marginal_prob.c_num_convert_card(val_c, size, acc_c))
        except Exception:
            pass

    return int(np.dot(values, acc_card))


def index_convert_card(index: int, size: int, acc_card: np.ndarray) -> np.ndarray:
    """
    Convert single index to variable values

    Args:
        index: Single index
        size: Number of variables
        acc_card: Accumulated cardinalities

    Returns:
        Variable values array
    """
    values = np.zeros(size, dtype=int)
    remaining = index

    for i in range(size - 1, -1, -1):
        values[i] = remaining // acc_card[i]
        remaining = remaining % acc_card[i]

    return values
