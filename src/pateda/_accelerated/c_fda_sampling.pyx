# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True, language_level=3
"""
Accelerated Factorized Distribution Algorithm (FDA) sampling routines.
Implements O(N) radix population bucketing and fast Stochastic Universal Sampling (SUS).
"""
from libc.stdlib cimport malloc, calloc, free
from libc.stdint cimport int64_t, uint64_t
from libc.math cimport log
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


def c_fda_log_likelihood(
    cnp.ndarray[int64_t, ndim=2] population,
    cnp.ndarray[cnp.float64_t, ndim=2] cliques,
    list tables,
    cnp.ndarray[int64_t, ndim=1] cardinality,
    double min_prob = 1e-10,
):
    """
    Compute exact per-sample log-likelihoods under an FDA clique factorization.

    Matches :meth:`LearnMixtureTrees._exact_likelihood_fda` exactly (including
    ``min_prob`` clamping and 1D/2D table indexing), while avoiding per-sample
    Python loops and cardinality-conversion calls.

    Parameters
    ----------
    population : int64 ndarray, shape (n_samples, n_vars), C-contiguous
    cliques : float64 ndarray, shape (n_cliques, width), C-contiguous
    tables : list of probability arrays (one per clique)
    cardinality : int64 ndarray, shape (n_vars,), C-contiguous
    min_prob : float
        Floor applied to every factor probability before taking ``log``.

    Returns
    -------
    log_likelihoods : float64 ndarray, shape (n_samples,)
    """
    cdef Py_ssize_t n_samples = population.shape[0]
    cdef Py_ssize_t n_vars = population.shape[1]
    cdef Py_ssize_t n_cliques = len(tables)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] log_lik = np.zeros(n_samples, dtype=np.float64)
    if n_samples == 0 or n_cliques == 0:
        return log_lik

    cdef const int64_t[:, :] pop_view = population
    cdef const double[:, :] cliques_view = cliques
    cdef const int64_t[:] card_view = cardinality
    cdef double[:] ll_view = log_lik
    cdef double log_min_prob = log(min_prob)

    cdef Py_ssize_t c, s, v, t_rows, t_cols, t_len
    cdef int n_overlap, n_new
    cdef int64_t ov_var, nw_var, ov_idx, nw_idx, n_new_configs, flat_idx
    cdef double prob, mean_val
    cdef cnp.ndarray t_arr
    cdef const double* t_ptr

    cdef int64_t* ov_vars = NULL
    cdef int64_t* ov_acc = NULL
    cdef int64_t* nw_vars = NULL
    cdef int64_t* nw_acc = NULL

    for c in range(n_cliques):
        n_overlap = <int>cliques_view[c, 0]
        n_new = <int>cliques_view[c, 1]
        if n_new <= 0:
            continue

        t_arr = np.ascontiguousarray(tables[c], dtype=np.float64)
        t_ptr = <const double*>cnp.PyArray_DATA(t_arr)

        # Fast path for tree / chain cliques (n_overlap <= 1, n_new == 1)
        if n_overlap == 0 and n_new == 1:
            nw_var = <int64_t>cliques_view[c, 2]
            if t_arr.ndim == 1:
                t_len = t_arr.shape[0]
                with nogil:
                    for s in range(n_samples):
                        nw_idx = pop_view[s, nw_var]
                        if 0 <= nw_idx < t_len:
                            prob = t_ptr[nw_idx]
                            ll_view[s] += log(prob) if prob > min_prob else log_min_prob
                        else:
                            ll_view[s] += log_min_prob
            else:
                mean_val = float(np.mean(t_arr))
                prob = log(mean_val) if mean_val > min_prob else log_min_prob
                with nogil:
                    for s in range(n_samples):
                        ll_view[s] += prob
            continue

        if n_overlap == 1 and n_new == 1:
            ov_var = <int64_t>cliques_view[c, 2]
            nw_var = <int64_t>cliques_view[c, 3]
            if t_arr.ndim == 2:
                t_rows = t_arr.shape[0]
                t_cols = t_arr.shape[1]
                with nogil:
                    for s in range(n_samples):
                        ov_idx = pop_view[s, ov_var]
                        nw_idx = pop_view[s, nw_var]
                        if 0 <= ov_idx < t_rows and 0 <= nw_idx < t_cols:
                            prob = t_ptr[ov_idx * t_cols + nw_idx]
                            ll_view[s] += log(prob) if prob > min_prob else log_min_prob
                        else:
                            ll_view[s] += log_min_prob
            elif t_arr.ndim == 1:
                t_len = t_arr.shape[0]
                n_new_configs = card_view[nw_var]
                with nogil:
                    for s in range(n_samples):
                        ov_idx = pop_view[s, ov_var]
                        nw_idx = pop_view[s, nw_var]
                        flat_idx = ov_idx * n_new_configs + nw_idx
                        if 0 <= flat_idx < t_len:
                            prob = t_ptr[flat_idx]
                            ll_view[s] += log(prob) if prob > min_prob else log_min_prob
                        else:
                            ll_view[s] += log_min_prob
            else:
                with nogil:
                    for s in range(n_samples):
                        ll_view[s] += log_min_prob
            continue

        # General multi-variable clique path
        nw_vars = <int64_t*>malloc(n_new * sizeof(int64_t))
        nw_acc = <int64_t*>malloc(n_new * sizeof(int64_t))
        if n_overlap > 0:
            ov_vars = <int64_t*>malloc(n_overlap * sizeof(int64_t))
            ov_acc = <int64_t*>malloc(n_overlap * sizeof(int64_t))

        try:
            n_new_configs = 1
            for v in range(n_new):
                nw_vars[v] = <int64_t>cliques_view[c, 2 + n_overlap + v]
                nw_acc[v] = n_new_configs
                n_new_configs *= card_view[nw_vars[v]]

            if n_overlap == 0:
                if t_arr.ndim == 1:
                    t_len = t_arr.shape[0]
                    with nogil:
                        for s in range(n_samples):
                            nw_idx = _c_convert_index(&pop_view[s, 0], nw_vars, nw_acc, n_new)
                            if 0 <= nw_idx < t_len:
                                prob = t_ptr[nw_idx]
                                ll_view[s] += log(prob) if prob > min_prob else log_min_prob
                            else:
                                ll_view[s] += log_min_prob
                else:
                    mean_val = float(np.mean(t_arr))
                    prob = log(mean_val) if mean_val > min_prob else log_min_prob
                    with nogil:
                        for s in range(n_samples):
                            ll_view[s] += prob
            else:
                ov_idx = 1
                for v in range(n_overlap):
                    ov_vars[v] = <int64_t>cliques_view[c, 2 + v]
                    ov_acc[v] = ov_idx
                    ov_idx *= card_view[ov_vars[v]]

                if t_arr.ndim == 2:
                    t_rows = t_arr.shape[0]
                    t_cols = t_arr.shape[1]
                    with nogil:
                        for s in range(n_samples):
                            ov_idx = _c_convert_index(&pop_view[s, 0], ov_vars, ov_acc, n_overlap)
                            nw_idx = _c_convert_index(&pop_view[s, 0], nw_vars, nw_acc, n_new)
                            if 0 <= ov_idx < t_rows and 0 <= nw_idx < t_cols:
                                prob = t_ptr[ov_idx * t_cols + nw_idx]
                                ll_view[s] += log(prob) if prob > min_prob else log_min_prob
                            else:
                                ll_view[s] += log_min_prob
                elif t_arr.ndim == 1:
                    t_len = t_arr.shape[0]
                    with nogil:
                        for s in range(n_samples):
                            ov_idx = _c_convert_index(&pop_view[s, 0], ov_vars, ov_acc, n_overlap)
                            nw_idx = _c_convert_index(&pop_view[s, 0], nw_vars, nw_acc, n_new)
                            flat_idx = ov_idx * n_new_configs + nw_idx
                            if 0 <= flat_idx < t_len:
                                prob = t_ptr[flat_idx]
                                ll_view[s] += log(prob) if prob > min_prob else log_min_prob
                            else:
                                ll_view[s] += log_min_prob
                else:
                    with nogil:
                        for s in range(n_samples):
                            ll_view[s] += log_min_prob
        finally:
            free(nw_vars)
            free(nw_acc)
            nw_vars = NULL
            nw_acc = NULL
            if ov_vars != NULL:
                free(ov_vars)
                free(ov_acc)
                ov_vars = NULL
                ov_acc = NULL

    return log_lik
