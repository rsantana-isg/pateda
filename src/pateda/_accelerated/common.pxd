# cython: language_level=3
cimport numpy as cnp
from libc.stdint cimport int64_t, int32_t

ctypedef cnp.int64_t INT64_t
ctypedef cnp.float64_t FLOAT64_t

cdef inline int64_t c_num_convert_card(
    const int64_t* values,
    int n,
    const int64_t* acc_card
) noexcept nogil:
    """Convert variable values to a single index using accumulated cardinalities."""
    cdef int64_t idx = 0
    cdef int k
    for k in range(n):
        idx += values[k] * acc_card[k]
    return idx

cdef inline void c_find_acc_card(
    int n,
    const int64_t* card,
    int64_t* acc_card
) noexcept nogil:
    """Calculate accumulated cardinalities for index conversions."""
    if n <= 0:
        return
    acc_card[0] = 1
    cdef int i
    for i in range(1, n):
        acc_card[i] = acc_card[i - 1] * card[i - 1]

cdef inline void c_index_convert_card(
    int64_t index,
    int n,
    const int64_t* acc_card,
    int64_t* values
) noexcept nogil:
    """Convert single index back to variable values."""
    cdef int64_t remaining = index
    cdef int i
    for i in range(n - 1, -1, -1):
        values[i] = remaining // acc_card[i]
        remaining = remaining % acc_card[i]
