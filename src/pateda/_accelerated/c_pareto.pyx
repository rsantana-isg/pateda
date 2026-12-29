# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True, language_level=3
"""
Accelerated Pareto dominance, non-dominated sorting, and ranking routines.
Implements O(M*N^2) non-dominated sorting with zero intermediate Python object allocations.
"""
from libc.stdlib cimport malloc, free, qsort
from libc.stdint cimport int64_t, uint8_t
cimport numpy as cnp
import numpy as np

cnp.import_array()


cdef inline int c_dominates(
    const double* a,
    const double* b,
    int m,
    int maximize
) noexcept nogil:
    """
    Check if objective vector a Pareto-dominates objective vector b.
    Early-exits on the first violation.
    """
    cdef int strictly_better = 0
    cdef int i
    if maximize != 0:
        for i in range(m):
            if a[i] < b[i]:
                return 0
            elif a[i] > b[i]:
                strictly_better = 1
    else:
        for i in range(m):
            if a[i] > b[i]:
                return 0
            elif a[i] < b[i]:
                strictly_better = 1
    return strictly_better


def c_pareto_dominates(
    const double[::1] obj1,
    const double[::1] obj2,
    int maximize = 1
) -> bool:
    """
    Check if obj1 dominates obj2.
    """
    cdef int m = obj1.shape[0]
    return bool(c_dominates(&obj1[0], &obj2[0], m, maximize))


def c_find_pareto_mask(
    const double[:, ::1] fitness,
    int maximize = 1
) -> cnp.ndarray:
    """
    Identify non-dominated solutions. Returns uint8 boolean mask of shape (pop_size,).
    """
    cdef:
        int64_t n = fitness.shape[0]
        int m = fitness.shape[1]
        cnp.ndarray[cnp.uint8_t, ndim=1] mask = np.zeros(n, dtype=np.uint8)
        uint8_t* mask_ptr = <uint8_t*>cnp.PyArray_DATA(mask)
        const double* fit_ptr = &fitness[0, 0]
        int64_t i, j, best_idx
        double best_val, v

    if n == 0:
        return mask

    if m == 1:
        # Single objective: find the best index
        best_idx = 0
        best_val = fitness[0, 0]
        for i in range(1, n):
            v = fitness[i, 0]
            if maximize != 0:
                if v > best_val:
                    best_val = v
                    best_idx = i
            else:
                if v < best_val:
                    best_val = v
                    best_idx = i
        mask_ptr[best_idx] = 1
        return mask

    # Multi-objective
    cdef uint8_t* dominated = <uint8_t*>malloc(n * sizeof(uint8_t))
    if dominated == NULL:
        raise MemoryError("Failed to allocate dominated buffer")

    with nogil:
        for i in range(n):
            dominated[i] = 0

        for i in range(n):
            if dominated[i] != 0:
                continue
            for j in range(i + 1, n):
                if dominated[j] != 0:
                    continue
                if c_dominates(fit_ptr + i * m, fit_ptr + j * m, m, maximize) != 0:
                    dominated[j] = 1
                elif c_dominates(fit_ptr + j * m, fit_ptr + i * m, m, maximize) != 0:
                    dominated[i] = 1
                    break

        for i in range(n):
            mask_ptr[i] = 1 if dominated[i] == 0 else 0

    free(dominated)
    return mask


def c_pareto_ranking(
    const double[:, ::1] fitness,
    int maximize = 1
):
    """
    Assign Pareto ranks to solutions via iterative front extraction in O(M*N^2) in pure C.

    Returns
    -------
    ranks : 1D array of shape (pop_size,) with rank of each individual (0 = best front)
    ordered_indices : 1D array of shape (pop_size,) with indices grouped by fronts
    """
    cdef:
        int64_t n = fitness.shape[0]
        int m = fitness.shape[1]
        cnp.ndarray[cnp.int64_t, ndim=1] ranks = np.full(n, -1, dtype=np.int64)
        cnp.ndarray[cnp.int64_t, ndim=1] ordered_indices = np.empty(n, dtype=np.int64)
        int64_t* ranks_ptr = <int64_t*>cnp.PyArray_DATA(ranks)
        int64_t* ordered_ptr = <int64_t*>cnp.PyArray_DATA(ordered_indices)
        const double* fit_ptr = &fitness[0, 0]
        uint8_t* remaining = <uint8_t*>malloc(n * sizeof(uint8_t))
        uint8_t* current_front = <uint8_t*>malloc(n * sizeof(uint8_t))
        int64_t remaining_count = n
        int64_t current_rank = 0
        int64_t out_idx = 0
        int64_t i, j, best_idx
        double best_val, v

    if remaining == NULL or current_front == NULL:
        if remaining != NULL:
            free(remaining)
        if current_front != NULL:
            free(current_front)
        raise MemoryError("Failed to allocate ranking buffers")

    with nogil:
        for i in range(n):
            remaining[i] = 1

        while remaining_count > 0:
            if m == 1:
                # Single objective: pick remaining best
                best_idx = -1
                for i in range(n):
                    if remaining[i] != 0:
                        if best_idx == -1:
                            best_idx = i
                            best_val = fitness[i, 0]
                        else:
                            v = fitness[i, 0]
                            if maximize != 0:
                                if v > best_val:
                                    best_val = v
                                    best_idx = i
                            else:
                                if v < best_val:
                                    best_val = v
                                    best_idx = i
                ranks_ptr[best_idx] = current_rank
                ordered_ptr[out_idx] = best_idx
                out_idx += 1
                remaining[best_idx] = 0
                remaining_count -= 1
                current_rank += 1
                continue

            # Multi-objective: Find non-dominated within remaining set
            for i in range(n):
                current_front[i] = remaining[i]

            for i in range(n):
                if current_front[i] == 0:
                    continue
                for j in range(i + 1, n):
                    if current_front[j] == 0:
                        continue
                    if c_dominates(fit_ptr + i * m, fit_ptr + j * m, m, maximize) != 0:
                        current_front[j] = 0
                    elif c_dominates(fit_ptr + j * m, fit_ptr + i * m, m, maximize) != 0:
                        current_front[i] = 0
                        break

            # Assign ranks and add to ordered_indices in index order
            for i in range(n):
                if current_front[i] != 0:
                    ranks_ptr[i] = current_rank
                    ordered_ptr[out_idx] = i
                    out_idx += 1
                    remaining[i] = 0
                    remaining_count -= 1

            current_rank += 1

    free(remaining)
    free(current_front)

    return ranks, ordered_indices
