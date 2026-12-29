# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: initializedcheck=False
"""
Accelerated Variable Interaction Detection (VID) kernels via perturbation probing.

Generates perturbation solutions in contiguous memory and computes the non-additivity
delta_ij = |f(x ^ {i,j}) + f(x) - f(x ^ {i}) - f(x ^ {j})| in C with no Python overhead.
"""
from libc.stdint cimport int64_t
from libc.math cimport fabs
cimport numpy as cnp
import numpy as np


def c_generate_perturbations(
    const int64_t[::1] baseline,
    int64_t max_pairs=-1
):
    """
    Generate all perturbation candidates for a given baseline in a contiguous (N, n_vars) array.

    Structure:
    - Row 0: baseline
    - Rows 1 .. n_vars: 1-flips (flipping bit i)
    - Rows (n_vars + 1) ..: 2-flips (flipping bits i and j for i < j)

    Parameters
    ----------
    baseline : 1D int64 array of shape (n_vars,)
    max_pairs : int, maximum number of 2-flips to generate (-1 for all C(n_vars, 2))

    Returns
    -------
    tuple: (batch, n_pairs_generated)
        batch : 2D int64 array of shape (1 + n_vars + n_pairs_generated, n_vars)
        n_pairs_generated : int
    """
    cdef int64_t n_vars = baseline.shape[0]
    cdef int64_t total_possible_pairs = n_vars * (n_vars - 1) // 2
    cdef int64_t n_pairs = total_possible_pairs
    if max_pairs >= 0 and max_pairs < total_possible_pairs:
        n_pairs = max_pairs

    cdef int64_t total_rows = 1 + n_vars + n_pairs
    cdef cnp.ndarray[cnp.int64_t, ndim=2] batch = np.empty((total_rows, n_vars), dtype=np.int64)
    cdef int64_t[:, ::1] batch_view = batch

    cdef int64_t v, i, j, row_idx

    # Row 0: baseline
    for v in range(n_vars):
        batch_view[0, v] = baseline[v]

    # Rows 1 .. n_vars: 1-flips
    for i in range(n_vars):
        row_idx = 1 + i
        for v in range(n_vars):
            batch_view[row_idx, v] = baseline[v]
        batch_view[row_idx, i] = baseline[i] ^ 1

    # Rows (n_vars + 1) ..: 2-flips
    row_idx = 1 + n_vars
    cdef int64_t p_count = 0
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if p_count >= n_pairs:
                break
            for v in range(n_vars):
                batch_view[row_idx, v] = baseline[v]
            batch_view[row_idx, i] = baseline[i] ^ 1
            batch_view[row_idx, j] = baseline[j] ^ 1
            row_idx += 1
            p_count += 1
        if p_count >= n_pairs:
            break

    return batch, n_pairs


def c_update_interaction_matrix(
    const double[::1] scores,
    double[:, ::1] R,
    int64_t n_vars,
    int64_t n_pairs_evaluated
):
    """
    Compute delta_ij for all evaluated pairs from scores and update R in-place:
        delta_ij = |scores[pair] + scores[0] - scores[1+i] - scores[1+j]|
        R[i, j] = max(R[i, j], delta_ij)
        R[j, i] = max(R[j, i], delta_ij)
    """
    cdef double f_base = scores[0]
    cdef double f_i, f_j, f_ij, delta
    cdef int64_t i, j
    cdef int64_t p_idx = 0

    for i in range(n_vars):
        f_i = scores[1 + i]
        for j in range(i + 1, n_vars):
            if p_idx >= n_pairs_evaluated:
                break
            f_j = scores[1 + j]
            f_ij = scores[1 + n_vars + p_idx]
            delta = fabs(f_ij + f_base - f_i - f_j)
            if delta > R[i, j]:
                R[i, j] = delta
                R[j, i] = delta
            p_idx += 1
        if p_idx >= n_pairs_evaluated:
            break
