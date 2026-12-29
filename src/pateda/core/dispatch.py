"""
Central fast-path dispatcher and array contiguity validator for accelerated routines.
"""
from typing import Optional
import numpy as np

from pateda._accelerated import (
    has_cython,
    has_c_mutual_info,
    has_c_marginal_prob,
    set_cython_acceleration,
    get_acceleration_status,
)


def ensure_contiguous_int64(arr: np.ndarray) -> np.ndarray:
    """Ensure array is C-contiguous with int64 dtype."""
    if arr.dtype == np.int64 and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=np.int64)


def ensure_contiguous_float64(arr: np.ndarray) -> np.ndarray:
    """Ensure array is C-contiguous with float64 dtype."""
    if arr.dtype == np.float64 and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=np.float64)
