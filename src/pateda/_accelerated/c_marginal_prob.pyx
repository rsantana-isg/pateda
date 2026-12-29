# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True, language_level=3
"""
Accelerated marginal probability and Factorized Distribution Algorithm (FDA) parameter learning.
"""
from cython.parallel import prange
from libc.stdlib cimport malloc, calloc, free
from libc.stdint cimport int64_t
cimport numpy as cnp
from pateda._accelerated._threads import resolve_num_threads as _resolve_num_threads
import numpy as np

# Ensure numpy C-API is initialized
cnp.import_array()


cdef inline int64_t _c_convert_index(
    const int64_t* row,
    const int64_t* var_indices,
    const int64_t* acc_card,
    int n
) noexcept nogil:
    """Convert mixed-radix coordinate to flat index."""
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
    """Compute accumulated cardinalities."""
    if n <= 0:
        return
    acc_card[0] = 1
    cdef int i
    for i in range(1, n):
        acc_card[i] = acc_card[i - 1] * card[i - 1]


cdef inline void _c_compute_bivariate_pair(
    const int64_t[:, ::1] population,
    Py_ssize_t n_samples,
    int64_t var_i,
    int64_t var_j,
    int64_t ci,
    int64_t cj,
    double alpha,
    const double[::1] weights,
    int has_weights,
    double* b_ptr
) noexcept nogil:
    """Compute smoothed bivariate marginal distribution for pair (i, j)."""
    cdef:
        int64_t total_cells = ci * cj
        Py_ssize_t s
        int64_t xi, xj
        double w, b_sum, uniform_p

    for s in range(n_samples):
        xi = population[s, var_i]
        xj = population[s, var_j]
        if 0 <= xi < ci and 0 <= xj < cj:
            w = weights[s] if has_weights else 1.0
            b_ptr[xi * cj + xj] += w

    b_sum = 0.0
    for xi in range(total_cells):
        b_ptr[xi] += alpha
        b_sum += b_ptr[xi]

    if b_sum > 0.0:
        for xi in range(total_cells):
            b_ptr[xi] /= b_sum
    else:
        uniform_p = 1.0 / <double>total_cells
        for xi in range(total_cells):
            b_ptr[xi] = uniform_p


def c_learn_fda_parameters(
    const int64_t[:, ::1] cliques,
    const int64_t[:, ::1] population,
    int64_t n_vars,
    const int64_t[::1] cardinality,
    double alpha = 1.0,
    const double[::1] weights = None,
    int has_weights = 0
):
    """
    Accelerated FDA parameter estimation across clique structures.

    Matches MATEDA / PATEDA learn_fda_parameters output exactly.
    """
    cdef:
        Py_ssize_t n_samples = population.shape[0]
        Py_ssize_t n_cliques = cliques.shape[0]
        list tables = []
        Py_ssize_t c, s, i, j
        int n_overlap, n_new
        int64_t n_overlap_configs, n_new_configs
        int64_t overlap_idx, new_idx
        double count_sum, denom, uniform_val, w
        int64_t* overlap_vars_ptr = NULL
        int64_t* new_vars_ptr = NULL
        int64_t* overlap_card_ptr = NULL
        int64_t* new_card_ptr = NULL
        int64_t* overlap_acc_ptr = NULL
        int64_t* new_acc_ptr = NULL
        const int64_t* sample_row = NULL
        cnp.ndarray[cnp.float64_t, ndim=2] table_2d
        cnp.ndarray[cnp.float64_t, ndim=1] table_1d
        double[:, ::1] table_view_2d
        double[::1] table_view_1d

    for c in range(n_cliques):
        n_overlap = <int>cliques[c, 0]
        n_new = <int>cliques[c, 1]

        # Allocate variable index and cardinality buffers
        if n_overlap > 0:
            overlap_vars_ptr = <int64_t*>malloc(n_overlap * sizeof(int64_t))
            overlap_card_ptr = <int64_t*>malloc(n_overlap * sizeof(int64_t))
            overlap_acc_ptr = <int64_t*>malloc(n_overlap * sizeof(int64_t))
            n_overlap_configs = 1
            for i in range(n_overlap):
                overlap_vars_ptr[i] = cliques[c, 2 + i]
                overlap_card_ptr[i] = cardinality[overlap_vars_ptr[i]]
                n_overlap_configs *= overlap_card_ptr[i]
            _c_compute_acc_card(n_overlap, overlap_card_ptr, overlap_acc_ptr)
        else:
            n_overlap_configs = 1

        new_vars_ptr = <int64_t*>malloc(n_new * sizeof(int64_t))
        new_card_ptr = <int64_t*>malloc(n_new * sizeof(int64_t))
        new_acc_ptr = <int64_t*>malloc(n_new * sizeof(int64_t))
        n_new_configs = 1
        for i in range(n_new):
            new_vars_ptr[i] = cliques[c, 2 + n_overlap + i]
            new_card_ptr[i] = cardinality[new_vars_ptr[i]]
            n_new_configs *= new_card_ptr[i]
        _c_compute_acc_card(n_new, new_card_ptr, new_acc_ptr)

        if n_overlap > 0:
            # Conditional table: P(new | overlap) of shape (n_overlap_configs, n_new_configs)
            table_2d = np.zeros((n_overlap_configs, n_new_configs), dtype=np.float64)
            table_view_2d = table_2d

            with nogil:
                # Accumulate counts
                for s in range(n_samples):
                    sample_row = &population[s, 0]
                    overlap_idx = _c_convert_index(sample_row, overlap_vars_ptr, overlap_acc_ptr, n_overlap)
                    new_idx = _c_convert_index(sample_row, new_vars_ptr, new_acc_ptr, n_new)
                    w = weights[s] if has_weights else 1.0
                    table_view_2d[overlap_idx, new_idx] += w

                # Normalize rows with Laplace smoothing
                for i in range(n_overlap_configs):
                    count_sum = 0.0
                    for j in range(n_new_configs):
                        count_sum += table_view_2d[i, j]

                    if count_sum > 0.0 or alpha > 0.0:
                        denom = count_sum + alpha * <double>n_new_configs
                        for j in range(n_new_configs):
                            table_view_2d[i, j] = (table_view_2d[i, j] + alpha) / denom
                    else:
                        uniform_val = 1.0 / <double>n_new_configs
                        for j in range(n_new_configs):
                            table_view_2d[i, j] = uniform_val

            tables.append(table_2d)

            free(overlap_vars_ptr)
            free(overlap_card_ptr)
            free(overlap_acc_ptr)
            overlap_vars_ptr = NULL
            overlap_card_ptr = NULL
            overlap_acc_ptr = NULL

        else:
            # Marginal table: P(new) of shape (n_new_configs,)
            table_1d = np.zeros(n_new_configs, dtype=np.float64)
            table_view_1d = table_1d

            with nogil:
                # Accumulate counts
                for s in range(n_samples):
                    sample_row = &population[s, 0]
                    new_idx = _c_convert_index(sample_row, new_vars_ptr, new_acc_ptr, n_new)
                    w = weights[s] if has_weights else 1.0
                    table_view_1d[new_idx] += w

                # Normalize with Laplace smoothing
                denom = <double>n_samples + alpha * <double>n_new_configs
                for j in range(n_new_configs):
                    table_view_1d[j] = (table_view_1d[j] + alpha) / denom

            tables.append(table_1d)

        free(new_vars_ptr)
        free(new_card_ptr)
        free(new_acc_ptr)
        new_vars_ptr = NULL
        new_card_ptr = NULL
        new_acc_ptr = NULL

    return tables


def c_find_marginal_prob(
    const int64_t[:, ::1] population,
    int64_t n_vars,
    const int64_t[::1] cardinality,
    double alpha = 0.0,
    const double[::1] weights = None,
    int has_weights = 0,
    int num_threads = 0
):
    """
    Accelerated calculation of univariate and bivariate marginal distributions.

    Matches MATEDA / PATEDA find_marginal_prob output exactly.
    """
    cdef:
        Py_ssize_t n_samples = population.shape[0]
        list univ_prob = []
        list biv_prob = []
        Py_ssize_t i, j, s
        int64_t ci, cj, xi
        double total_sum, w, uniform_p
        cnp.ndarray[cnp.float64_t, ndim=1] u_arr
        double[::1] u_view
        cnp.ndarray[cnp.float64_t, ndim=1] b_arr

    # 1. Univariate distributions
    for i in range(n_vars):
        ci = cardinality[i]
        u_arr = np.zeros(ci, dtype=np.float64)
        u_view = u_arr

        with nogil:
            for s in range(n_samples):
                xi = population[s, i]
                if 0 <= xi < ci:
                    w = weights[s] if has_weights else 1.0
                    u_view[xi] += w

            total_sum = 0.0
            for xi in range(ci):
                u_view[xi] += alpha
                total_sum += u_view[xi]

            if total_sum > 0.0:
                for xi in range(ci):
                    u_view[xi] /= total_sum
            else:
                uniform_p = 1.0 / <double>ci
                for xi in range(ci):
                    u_view[xi] = uniform_p

        univ_prob.append(u_arr)

    # 2. Bivariate distributions structure setup
    for i in range(n_vars):
        biv_row = []
        for j in range(n_vars):
            if j <= i:
                biv_row.append(None)
            else:
                ci = cardinality[i]
                cj = cardinality[j]
                b_arr = np.zeros(ci * cj, dtype=np.float64)
                biv_row.append(b_arr)
        biv_prob.append(biv_row)

    # Flatten pair list for OpenMP parallel filling
    cdef:
        int n_pairs = <int>(n_vars * (n_vars - 1) // 2)
        int pair_idx = 0
        int64_t* pair_i = <int64_t*>malloc(n_pairs * sizeof(int64_t))
        int64_t* pair_j = <int64_t*>malloc(n_pairs * sizeof(int64_t))
        double** b_ptrs = <double**>malloc(n_pairs * sizeof(double*))

    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            pair_i[pair_idx] = i
            pair_j[pair_idx] = j
            b_arr = biv_prob[i][j]
            b_ptrs[pair_idx] = <double*>cnp.PyArray_DATA(b_arr)
            pair_idx += 1

    # Parallel computation of bivariate counts: pure nogil via helper!
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for pair_idx in prange(n_pairs, schedule='guided', num_threads=num_threads):
            _c_compute_bivariate_pair(
                population,
                n_samples,
                pair_i[pair_idx],
                pair_j[pair_idx],
                cardinality[pair_i[pair_idx]],
                cardinality[pair_j[pair_idx]],
                alpha,
                weights,
                has_weights,
                b_ptrs[pair_idx]
            )

    free(pair_i)
    free(pair_j)
    free(b_ptrs)

    return univ_prob, biv_prob


def c_compute_clique_table(
    const int64_t[:, ::1] population,
    const int64_t[::1] clique_vars,
    const int64_t[::1] cardinality,
    const double[::1] weights = None,
    int has_weights = 0,
    int prior = 1
) -> cnp.ndarray:
    """
    Accelerated calculation of marginal probability table P(clique_vars).
    """
    cdef:
        Py_ssize_t n_samples = population.shape[0]
        int n_clique_vars = <int>clique_vars.shape[0]
        int64_t n_configs = 1
        int i, k
        Py_ssize_t s
        int64_t table_idx
        double total_weight = 0.0
        double w

    cdef int64_t* clique_vars_ptr = <int64_t*>malloc(n_clique_vars * sizeof(int64_t))
    cdef int64_t* clique_cards_ptr = <int64_t*>malloc(n_clique_vars * sizeof(int64_t))
    cdef int64_t* acc_card_ptr = <int64_t*>malloc(n_clique_vars * sizeof(int64_t))

    for i in range(n_clique_vars):
        clique_vars_ptr[i] = clique_vars[i]
        clique_cards_ptr[i] = cardinality[clique_vars_ptr[i]]
        n_configs *= clique_cards_ptr[i]

    _c_compute_acc_card(n_clique_vars, clique_cards_ptr, acc_card_ptr)

    cdef cnp.ndarray[cnp.float64_t, ndim=1] prob_table = np.zeros(n_configs, dtype=np.float64)
    cdef double[::1] prob_view = prob_table

    with nogil:
        if prior:
            for i in range(n_configs):
                prob_view[i] = 1.0
            total_weight = <double>n_configs

        for s in range(n_samples):
            table_idx = _c_convert_index(&population[s, 0], clique_vars_ptr, acc_card_ptr, n_clique_vars)
            w = weights[s] if has_weights else 1.0
            prob_view[table_idx] += w
            total_weight += w

        if total_weight > 0.0:
            for i in range(n_configs):
                prob_view[i] /= total_weight
        else:
            for i in range(n_configs):
                prob_view[i] = 1.0 / <double>n_configs

    free(clique_vars_ptr)
    free(clique_cards_ptr)
    free(acc_card_ptr)

    return prob_table


def c_compute_conditional_table(
    const int64_t[:, ::1] population,
    const int64_t[::1] overlap_vars,
    const int64_t[::1] new_vars,
    const int64_t[::1] cardinality,
    const double[::1] weights = None,
    int has_weights = 0,
    int prior = 1
) -> cnp.ndarray:
    """
    Accelerated calculation of conditional probability table P(new_vars | overlap_vars).
    """
    cdef:
        Py_ssize_t n_samples = population.shape[0]
        int n_overlap = <int>overlap_vars.shape[0]
        int n_new = <int>new_vars.shape[0]
        int64_t n_overlap_configs = 1
        int64_t n_new_configs = 1
        int i, j
        Py_ssize_t s
        int64_t overlap_idx, new_idx
        double row_sum, w, uniform_val

    cdef int64_t* overlap_vars_ptr = <int64_t*>malloc(n_overlap * sizeof(int64_t))
    cdef int64_t* overlap_cards_ptr = <int64_t*>malloc(n_overlap * sizeof(int64_t))
    cdef int64_t* overlap_acc_ptr = <int64_t*>malloc(n_overlap * sizeof(int64_t))

    for i in range(n_overlap):
        overlap_vars_ptr[i] = overlap_vars[i]
        overlap_cards_ptr[i] = cardinality[overlap_vars_ptr[i]]
        n_overlap_configs *= overlap_cards_ptr[i]
    _c_compute_acc_card(n_overlap, overlap_cards_ptr, overlap_acc_ptr)

    cdef int64_t* new_vars_ptr = <int64_t*>malloc(n_new * sizeof(int64_t))
    cdef int64_t* new_cards_ptr = <int64_t*>malloc(n_new * sizeof(int64_t))
    cdef int64_t* new_acc_ptr = <int64_t*>malloc(n_new * sizeof(int64_t))

    for i in range(n_new):
        new_vars_ptr[i] = new_vars[i]
        new_cards_ptr[i] = cardinality[new_vars_ptr[i]]
        n_new_configs *= new_cards_ptr[i]
    _c_compute_acc_card(n_new, new_cards_ptr, new_acc_ptr)

    cdef cnp.ndarray[cnp.float64_t, ndim=2] prob_table = np.zeros((n_overlap_configs, n_new_configs), dtype=np.float64)
    cdef double[:, ::1] prob_view = prob_table

    with nogil:
        if prior:
            for i in range(n_overlap_configs):
                for j in range(n_new_configs):
                    prob_view[i, j] = 1.0

        for s in range(n_samples):
            overlap_idx = _c_convert_index(&population[s, 0], overlap_vars_ptr, overlap_acc_ptr, n_overlap)
            new_idx = _c_convert_index(&population[s, 0], new_vars_ptr, new_acc_ptr, n_new)
            w = weights[s] if has_weights else 1.0
            prob_view[overlap_idx, new_idx] += w

        for i in range(n_overlap_configs):
            row_sum = 0.0
            for j in range(n_new_configs):
                row_sum += prob_view[i, j]

            if row_sum > 0.0:
                for j in range(n_new_configs):
                    prob_view[i, j] /= row_sum
            else:
                uniform_val = 1.0 / <double>n_new_configs
                for j in range(n_new_configs):
                    prob_view[i, j] = uniform_val

    free(overlap_vars_ptr)
    free(overlap_cards_ptr)
    free(overlap_acc_ptr)
    free(new_vars_ptr)
    free(new_cards_ptr)
    free(new_acc_ptr)

    return prob_table


def c_find_acc_card(int size, const int64_t[::1] card) -> cnp.ndarray:
    """Calculate accumulated cardinalities for index conversions."""
    cdef cnp.ndarray[cnp.int64_t, ndim=1] acc_card = np.zeros(size, dtype=np.int64)
    if size <= 0:
        return acc_card
    cdef int64_t[::1] acc_view = acc_card
    with nogil:
        _c_compute_acc_card(size, &card[0], &acc_view[0])
    return acc_card


def c_num_convert_card(const int64_t[::1] values, int size, const int64_t[::1] acc_card) -> int64_t:
    """Convert variable values to a single index."""
    if size <= 0:
        return 0
    cdef int64_t idx = 0
    cdef int k
    with nogil:
        for k in range(size):
            idx += values[k] * acc_card[k]
    return idx
