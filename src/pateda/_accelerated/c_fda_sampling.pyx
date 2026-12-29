# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True, language_level=3
"""
Accelerated Factorized Distribution Algorithm (FDA) sampling routines.
Implements O(N) radix population bucketing and fast Stochastic Universal Sampling (SUS).
"""
from libc.stdlib cimport malloc, calloc, free
from libc.stdint cimport int64_t, uint64_t
cimport numpy as cnp
import numpy as np

cnp.import_array()


cdef struct SplitMix64:
    uint64_t state


cdef inline void sm64_seed(SplitMix64* rng, uint64_t seed) noexcept nogil:
    rng.state = seed if seed != 0 else 0x853c49e6748fea9bULL


cdef inline uint64_t sm64_next(SplitMix64* rng) noexcept nogil:
    rng.state += 0x9e3779b97f4a7c15ULL
    cdef uint64_t z = rng.state
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL
    return z ^ (z >> 31)


cdef inline double sm64_uniform(SplitMix64* rng) noexcept nogil:
    return (sm64_next(rng) >> 11) * (1.0 / 9007199254740992.0)


cdef inline int64_t sm64_bounded(SplitMix64* rng, int64_t bound) noexcept nogil:
    if bound <= 1:
        return 0
    return <int64_t>(sm64_next(rng) % <uint64_t>bound)


cdef inline int64_t _c_convert_index(
    const int64_t* row,
    const int64_t* var_indices,
    const int64_t* acc_card,
    int n
) noexcept nogil:
    cdef int64_t idx = 0
    cdef int k
    for k in range(n):
        idx += row[var_indices[k]] * acc_card[k]
    return idx


cdef inline void _c_compute_acc_card(
    int n,
    const int64_t* card,
    int64_t* acc_card
) noexcept nogil:
    if n <= 0:
        return
    acc_card[0] = 1
    cdef int i
    for i in range(1, n):
        acc_card[i] = acc_card[i - 1] * card[i - 1]


cdef inline void _c_index_to_values(
    int64_t index,
    int n,
    const int64_t* acc_card,
    int64_t* out_values
) noexcept nogil:
    cdef int64_t rem = index
    cdef int i
    for i in range(n - 1, -1, -1):
        out_values[i] = rem // acc_card[i]
        rem = rem % acc_card[i]


cdef inline void c_sus(
    int64_t n_samples,
    const double* cum_probs,
    int64_t n_probs,
    double start_ptr,
    int64_t* out_indices
) noexcept nogil:
    """
    Linear-time Stochastic Universal Sampling (SUS) with monotone pointer walk.
    """
    cdef double step = 1.0 / <double>n_samples
    cdef double ptr = start_ptr
    cdef int64_t i = 0, j = 0

    for i in range(n_samples):
        while j < n_probs - 1 and cum_probs[j] < ptr:
            j += 1
        out_indices[i] = j
        ptr += step


cdef inline void c_shuffle(
    int64_t* arr,
    int64_t n,
    SplitMix64* rng
) noexcept nogil:
    """In-place Fisher-Yates shuffle."""
    cdef int64_t i, j, tmp
    for i in range(n - 1, 0, -1):
        j = sm64_bounded(rng, i + 1)
        tmp = arr[i]
        arr[i] = arr[j]
        arr[j] = tmp


def c_fda_sample(
    int64_t n_samples,
    int64_t n_vars,
    const int64_t[:, ::1] cliques,
    list tables,
    const int64_t[::1] cardinality,
    uint64_t seed = 42
) -> cnp.ndarray:
    """
    Accelerated FDA sampling across all cliques in topological order.

    Parameters
    ----------
    n_samples : Number of solutions to sample
    n_vars : Total number of variables
    cliques : Structure matrix [n_overlap, n_new, overlap_vars..., new_vars...]
    tables : List of numpy probability tables for each clique
    cardinality : 1D array of variable cardinalities
    seed : PRNG seed (uint64)

    Returns
    -------
    new_pop : Sampled population of shape (n_samples, n_vars)
    """
    cdef:
        cnp.ndarray[cnp.int64_t, ndim=2] new_pop = np.full((n_samples, n_vars), -1, dtype=np.int64)
        int64_t[:, ::1] pop_view = new_pop
        Py_ssize_t n_cliques = cliques.shape[0]
        Py_ssize_t c, s, k, v
        int n_overlap, n_new
        int64_t n_overlap_configs, n_new_configs
        int64_t* overlap_vars_ptr = NULL
        int64_t* new_vars_ptr = NULL
        int64_t* overlap_card_ptr = NULL
        int64_t* new_card_ptr = NULL
        int64_t* overlap_acc_ptr = NULL
        int64_t* new_acc_ptr = NULL
        int64_t* var_values_buf = NULL
        double* cum_probs_buf = NULL
        int64_t* sus_indices_buf = NULL
        int64_t* head = NULL
        int64_t* next_arr = NULL
        int64_t* counts = NULL
        int64_t* matching_samples = NULL
        double table_sum, start_ptr
        cnp.ndarray[cnp.float64_t, ndim=1] t1d
        cnp.ndarray[cnp.float64_t, ndim=2] t2d
        const double* t1d_ptr = NULL
        const double* t2d_ptr = NULL
        SplitMix64 rng
        int64_t curr, m_k, cfg

    sm64_seed(&rng, seed)

    sus_indices_buf = <int64_t*>malloc(n_samples * sizeof(int64_t))
    matching_samples = <int64_t*>malloc(n_samples * sizeof(int64_t))

    for c in range(n_cliques):
        n_overlap = <int>cliques[c, 0]
        n_new = <int>cliques[c, 1]

        # Allocate variables buffers
        if n_overlap > 0:
            overlap_vars_ptr = <int64_t*>malloc(n_overlap * sizeof(int64_t))
            overlap_card_ptr = <int64_t*>malloc(n_overlap * sizeof(int64_t))
            overlap_acc_ptr = <int64_t*>malloc(n_overlap * sizeof(int64_t))
            n_overlap_configs = 1
            for k in range(n_overlap):
                overlap_vars_ptr[k] = cliques[c, 2 + k]
                overlap_card_ptr[k] = cardinality[overlap_vars_ptr[k]]
                n_overlap_configs *= overlap_card_ptr[k]
            _c_compute_acc_card(n_overlap, overlap_card_ptr, overlap_acc_ptr)
        else:
            n_overlap_configs = 1

        new_vars_ptr = <int64_t*>malloc(n_new * sizeof(int64_t))
        new_card_ptr = <int64_t*>malloc(n_new * sizeof(int64_t))
        new_acc_ptr = <int64_t*>malloc(n_new * sizeof(int64_t))
        var_values_buf = <int64_t*>malloc(n_new * sizeof(int64_t))
        n_new_configs = 1
        for k in range(n_new):
            new_vars_ptr[k] = cliques[c, 2 + n_overlap + k]
            new_card_ptr[k] = cardinality[new_vars_ptr[k]]
            n_new_configs *= new_card_ptr[k]
        _c_compute_acc_card(n_new, new_card_ptr, new_acc_ptr)

        cum_probs_buf = <double*>malloc(n_new_configs * sizeof(double))

        if n_overlap == 0:
            # Root clique: sample all n_samples from marginal P(new_vars)
            t1d = np.ascontiguousarray(tables[c], dtype=np.float64).reshape(-1)
            t1d_ptr = <const double*>cnp.PyArray_DATA(t1d)

            with nogil:
                # Cumulative probabilities
                table_sum = 0.0
                for k in range(n_new_configs):
                    table_sum += t1d_ptr[k]
                    cum_probs_buf[k] = table_sum
                if table_sum > 0.0:
                    for k in range(n_new_configs):
                        cum_probs_buf[k] /= table_sum
                cum_probs_buf[n_new_configs - 1] = 1.0

                start_ptr = sm64_uniform(&rng) * (1.0 / <double>n_samples)
                c_sus(n_samples, cum_probs_buf, n_new_configs, start_ptr, sus_indices_buf)
                c_shuffle(sus_indices_buf, n_samples, &rng)

                for s in range(n_samples):
                    _c_index_to_values(sus_indices_buf[s], n_new, new_acc_ptr, var_values_buf)
                    for v in range(n_new):
                        pop_view[s, new_vars_ptr[v]] = var_values_buf[v]

        else:
            # Overlapping clique: Radix bucketing O(N)
            t2d = np.ascontiguousarray(tables[c], dtype=np.float64)
            t2d_ptr = <const double*>cnp.PyArray_DATA(t2d)

            head = <int64_t*>malloc(n_overlap_configs * sizeof(int64_t))
            next_arr = <int64_t*>malloc(n_samples * sizeof(int64_t))
            counts = <int64_t*>calloc(n_overlap_configs, sizeof(int64_t))

            with nogil:
                for k in range(n_overlap_configs):
                    head[k] = -1

                # Bucket all individuals into their overlap configuration
                for s in range(n_samples):
                    cfg = _c_convert_index(&pop_view[s, 0], overlap_vars_ptr, overlap_acc_ptr, n_overlap)
                    next_arr[s] = head[cfg]
                    head[cfg] = s
                    counts[cfg] += 1

                # Sample each configuration bucket
                for k in range(n_overlap_configs):
                    m_k = counts[k]
                    if m_k <= 0:
                        continue

                    # Collect matching sample indices in order
                    curr = head[k]
                    for s in range(m_k):
                        matching_samples[s] = curr
                        curr = next_arr[curr]

                    # Normalize and compute cumulative sum of table[k, :]
                    table_sum = 0.0
                    for v in range(n_new_configs):
                        table_sum += t2d_ptr[k * n_new_configs + v]
                        cum_probs_buf[v] = table_sum
                    if table_sum > 0.0:
                        for v in range(n_new_configs):
                            cum_probs_buf[v] /= table_sum
                    cum_probs_buf[n_new_configs - 1] = 1.0

                    start_ptr = sm64_uniform(&rng) * (1.0 / <double>m_k)
                    c_sus(m_k, cum_probs_buf, n_new_configs, start_ptr, sus_indices_buf)
                    c_shuffle(sus_indices_buf, m_k, &rng)

                    for s in range(m_k):
                        curr = matching_samples[s]
                        _c_index_to_values(sus_indices_buf[s], n_new, new_acc_ptr, var_values_buf)
                        for v in range(n_new):
                            pop_view[curr, new_vars_ptr[v]] = var_values_buf[v]

            free(head)
            free(next_arr)
            free(counts)

        if overlap_vars_ptr != NULL:
            free(overlap_vars_ptr)
            free(overlap_card_ptr)
            free(overlap_acc_ptr)
            overlap_vars_ptr = NULL
            overlap_card_ptr = NULL
            overlap_acc_ptr = NULL

        free(new_vars_ptr)
        free(new_card_ptr)
        free(new_acc_ptr)
        free(var_values_buf)
        free(cum_probs_buf)
        new_vars_ptr = NULL
        new_card_ptr = NULL
        new_acc_ptr = NULL
        var_values_buf = NULL
        cum_probs_buf = NULL

    free(sus_indices_buf)
    free(matching_samples)

    return new_pop
