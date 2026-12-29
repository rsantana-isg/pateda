# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True, language_level=3
"""
Accelerated Mutual Information calculation routines.
"""
from cython.parallel import prange, parallel
from libc.math cimport log2, log
from libc.stdlib cimport malloc, calloc, free, qsort
cimport openmp
from libc.string cimport memset
from libc.stdint cimport int64_t
cimport numpy as cnp
import numpy as np

# Ensure numpy C-API is initialized
cnp.import_array()

import os as _os


def _resolve_num_threads(int requested):
    """Resolve the OpenMP thread count.

    ``requested > 0`` is honoured verbatim.  With ``requested <= 0`` the
    smallest of ``OMP_NUM_THREADS`` and ``SLURM_CPUS_PER_TASK`` (when set to a
    positive integer) is used, so jobs under SLURM never oversubscribe their
    allocation; otherwise ``omp_get_max_threads()``.
    """
    cdef int nt
    if requested > 0:
        return requested
    caps = []
    for var in ("OMP_NUM_THREADS", "SLURM_CPUS_PER_TASK"):
        raw = _os.environ.get(var, "").split(",")[0].strip()
        if raw.isdigit() and int(raw) > 0:
            caps.append(int(raw))
    if caps:
        return min(caps)
    nt = openmp.omp_get_max_threads()
    return nt if nt > 0 else 1


def c_get_num_threads(int requested=0):
    """Return the thread count the kernels would use for ``num_threads=requested``."""
    return _resolve_num_threads(requested)


cdef inline double compute_c_pairwise_mi(
    const int64_t[:, ::1] population,
    const double[::1] weights,
    Py_ssize_t n_samples,
    Py_ssize_t var_i,
    Py_ssize_t var_j,
    int64_t card_i,
    int64_t card_j
) noexcept nogil:
    """
    Compute mutual information MI(Xi, Xj) in bits using C memoryviews.
    Thread-safe and nogil compatible.
    """
    cdef:
        int64_t total_cells = card_i * card_j
        double small_counts[256]
        double small_marg_i[16]
        double small_marg_j[16]
        double* counts_ptr = NULL
        double* marg_i_ptr = NULL
        double* marg_j_ptr = NULL
        int use_heap = 0
        Py_ssize_t s
        int64_t xi, xj
        double p_joint, pi, pj, mi_val = 0.0
        double eps = 1e-15

    if card_i <= 16 and card_j <= 16 and total_cells <= 256:
        counts_ptr = small_counts
        marg_i_ptr = small_marg_i
        marg_j_ptr = small_marg_j
        memset(small_counts, 0, total_cells * sizeof(double))
        memset(small_marg_i, 0, card_i * sizeof(double))
        memset(small_marg_j, 0, card_j * sizeof(double))
    else:
        use_heap = 1
        counts_ptr = <double*>calloc(total_cells, sizeof(double))
        marg_i_ptr = <double*>calloc(card_i, sizeof(double))
        marg_j_ptr = <double*>calloc(card_j, sizeof(double))
        if counts_ptr == NULL or marg_i_ptr == NULL or marg_j_ptr == NULL:
            if counts_ptr != NULL: free(counts_ptr)
            if marg_i_ptr != NULL: free(marg_i_ptr)
            if marg_j_ptr != NULL: free(marg_j_ptr)
            return 0.0

    # Accumulate joint counts (weighted)
    for s in range(n_samples):
        xi = population[s, var_i]
        xj = population[s, var_j]
        if 0 <= xi < card_i and 0 <= xj < card_j:
            counts_ptr[xi * card_j + xj] += weights[s]

    # Compute marginals
    for xi in range(card_i):
        for xj in range(card_j):
            p_joint = counts_ptr[xi * card_j + xj]
            marg_i_ptr[xi] += p_joint
            marg_j_ptr[xj] += p_joint

    # Compute mutual information
    for xi in range(card_i):
        pi = marg_i_ptr[xi]
        if pi <= eps:
            continue
        for xj in range(card_j):
            pj = marg_j_ptr[xj]
            if pj <= eps:
                continue
            p_joint = counts_ptr[xi * card_j + xj]
            if p_joint > eps:
                mi_val += p_joint * log2(p_joint / (pi * pj))

    if use_heap:
        free(counts_ptr)
        free(marg_i_ptr)
        free(marg_j_ptr)

    return mi_val


def c_compute_pairwise_mi(
    const int64_t[:, ::1] population,
    Py_ssize_t var_i,
    Py_ssize_t var_j,
    int64_t card_i,
    int64_t card_j,
    const double[::1] weights
) -> float:
    """
    Python wrapper for single-pair Cython mutual information.
    """
    cdef Py_ssize_t n_samples = population.shape[0]
    cdef double mi_val
    with nogil:
        mi_val = compute_c_pairwise_mi(
            population, weights, n_samples, var_i, var_j, card_i, card_j
        )
    return mi_val


def c_compute_mutual_information_matrix(
    const int64_t[:, ::1] population,
    const int64_t[::1] cardinality,
    const double[::1] weights,
    int num_threads=0
) -> cnp.ndarray:
    """
    Compute full pairwise mutual information matrix using OpenMP parallelization.

    Parameters
    ----------
    population : 2D int64 contiguous memoryview of shape (n_samples, n_vars)
    cardinality : 1D int64 contiguous memoryview of shape (n_vars,)
    weights : 1D float64 contiguous memoryview of shape (n_samples,) (normalized)
    num_threads : int, optional (0: min of OMP_NUM_THREADS / SLURM_CPUS_PER_TASK, else all)

    Returns
    -------
    mi_matrix : 2D float64 numpy array of shape (n_vars, n_vars), symmetric with zero diagonal.
    """
    cdef:
        Py_ssize_t n_samples = population.shape[0]
        Py_ssize_t n_vars = population.shape[1]
        cnp.ndarray[cnp.float64_t, ndim=2] mi_matrix = np.zeros((n_vars, n_vars), dtype=np.float64)
        double[:, ::1] mi_view = mi_matrix
        Py_ssize_t i, j
        int64_t ci, cj
        double mi_val

    if n_vars < 2:
        return mi_matrix

    num_threads = _resolve_num_threads(num_threads)

    with nogil:
        # Each thread owns row i exclusively for columns j > i (no write conflicts)
        for i in prange(n_vars - 1, schedule='guided', num_threads=num_threads):
            ci = cardinality[i]
            for j in range(i + 1, n_vars):
                cj = cardinality[j]
                mi_val = compute_c_pairwise_mi(
                    population, weights, n_samples, i, j, ci, cj
                )
                mi_view[i, j] = mi_val

    # Symmetrize in-place
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            mi_view[j, i] = mi_view[i, j]

    return mi_matrix


# ---------------------------------------------------------------------------
# Smoothed / normalised mutual information (used by Tree-EDA, Tree-EDA_r)
# ---------------------------------------------------------------------------
# The routines above compute the *raw, unsmoothed* MI in bits and are what
# MN-FDA, MN-FDAG, MOA, ... use; they are NOT modified.  The function below is
# an additional entry point with Laplace smoothing (``alpha`` pseudo-count per
# cell, as in ``find_marginal_prob``) and optional symmetric-uncertainty
# normalisation 2*I/(H_i+H_j).  With alpha=0 and normalize=False it returns the
# same quantity as c_compute_mutual_information_matrix (up to count-scale
# weights).  Cells that were not observed are not enumerated: for large
# cardinalities the pair is processed sparsely (sort of the m observed codes)
# and the unobserved cells, which only carry the smoothing mass, are added in
# closed form, so the cost per pair is O(m log m) instead of O(card_i*card_j).

cdef struct _Cell:
    int64_t code
    double w


cdef int _cmp_cell(const void* a, const void* b) noexcept nogil:
    cdef int64_t ca = (<const _Cell*>a).code
    cdef int64_t cb = (<const _Cell*>b).code
    if ca < cb:
        return -1
    if ca > cb:
        return 1
    return 0


cdef double _pair_smoothed_mi(
    const int64_t[:, ::1] population,
    const double[::1] weights,
    Py_ssize_t n_samples,
    Py_ssize_t vi,
    Py_ssize_t vj,
    int64_t ci,
    int64_t cj,
    double alpha,
    double W,
    const double* pi_ptr,
    const double* pj_ptr,
    double Li,
    double Lj,
    _Cell* cells,
    double* dense,
    int64_t dense_cap
) noexcept nogil:
    """Smoothed MI (nats) of one pair. See module comment above."""
    cdef:
        Py_ssize_t s, g
        int64_t xi, xj, a, b, code, nobs = 0
        double Z = W + alpha * <double>ci * <double>cj
        double p, prod, mi = 0.0, pa = 0.0, cnt
        int64_t ncell = ci * cj

    if Z <= 0.0:
        return 0.0

    if ncell <= dense_cap:
        for a in range(ncell):
            dense[a] = 0.0
        for s in range(n_samples):
            xi = population[s, vi]
            xj = population[s, vj]
            if 0 <= xi < ci and 0 <= xj < cj:
                dense[xi * cj + xj] += weights[s]
        for a in range(ci):
            for b in range(cj):
                p = (dense[a * cj + b] + alpha) / Z
                prod = pi_ptr[a] * pj_ptr[b]
                if p > 0.0 and prod > 0.0:
                    mi += p * log(p / prod)
        return mi

    for s in range(n_samples):
        xi = population[s, vi]
        xj = population[s, vj]
        if 0 <= xi < ci and 0 <= xj < cj:
            cells[nobs].code = xi * cj + xj
            cells[nobs].w = weights[s]
            nobs += 1
    qsort(cells, <size_t>nobs, sizeof(_Cell), _cmp_cell)

    if alpha > 0.0:
        pa = alpha / Z
    g = 0
    while g < nobs:
        code = cells[g].code
        cnt = 0.0
        while g < nobs and cells[g].code == code:
            cnt += cells[g].w
            g += 1
        a = code // cj
        b = code % cj
        p = (cnt + alpha) / Z
        prod = pi_ptr[a] * pj_ptr[b]
        if p > 0.0 and prod > 0.0:
            mi += p * log(p / prod)
        if alpha > 0.0 and prod > 0.0:
            mi -= pa * (log(pa) - log(prod))
    if alpha > 0.0:
        # all cells carry at least the smoothing mass pa (closed form)
        mi += pa * (<double>ci * <double>cj * log(pa) - <double>cj * Li - <double>ci * Lj)
    return mi


def c_compute_smoothed_mi_matrix(
    const int64_t[:, ::1] population,
    const int64_t[::1] cardinality,
    const double[::1] weights,
    double alpha,
    bint normalize,
    const unsigned char[:, ::1] pair_mask,
    bint has_mask,
    int num_threads=0
) -> cnp.ndarray:
    """
    Pairwise MI with optional Laplace smoothing and normalisation (OpenMP).

    Parameters
    ----------
    population : (m, n) int64, C-contiguous
    cardinality : (n,) int64
    weights : (m,) float64, **count-scale** weights (all ones = raw counts)
    alpha : Laplace pseudo-count added to every cell (and to the univariate
        counts), exactly as ``find_marginal_prob(alpha=...)``. 0 = no smoothing.
    normalize : if True return symmetric uncertainty 2*I/(H_i+H_j) in [0, 1]
        (unit free); otherwise MI in bits.
    pair_mask : (n, n) uint8; only pairs i<j with pair_mask[i, j] != 0 are
        evaluated when has_mask is True (others stay 0).
    """
    cdef:
        Py_ssize_t m = population.shape[0]
        Py_ssize_t n = population.shape[1]
        Py_ssize_t i, j, s
        int64_t a, c
        double W = 0.0, tot, p, mi_nats, denom, val
        cnp.ndarray[cnp.float64_t, ndim=2] out = np.zeros((n, n), dtype=np.float64)
        double[:, ::1] out_v = out
        int64_t[::1] off = np.zeros(n + 1, dtype=np.int64)
        double[::1] H = np.zeros(n, dtype=np.float64)
        double[::1] L = np.zeros(n, dtype=np.float64)
        double[::1] univ
        int nt = num_threads
        _Cell* cells
        double* dense
        int64_t dense_cap = 4096
        double LN2 = 0.6931471805599453

    if n < 2:
        return out
    for s in range(m):
        W += weights[s]
    for i in range(n):
        off[i + 1] = off[i] + cardinality[i]
    univ = np.zeros(off[n], dtype=np.float64)

    # smoothed univariate marginals, entropies, sum of log-probabilities
    with nogil:
        for i in range(n):
            c = cardinality[i]
            for s in range(m):
                a = population[s, i]
                if 0 <= a < c:
                    univ[off[i] + a] += weights[s]
            tot = 0.0
            for a in range(c):
                univ[off[i] + a] += alpha
                tot += univ[off[i] + a]
            for a in range(c):
                if tot > 0.0:
                    p = univ[off[i] + a] / tot
                else:
                    p = 1.0 / <double>c
                univ[off[i] + a] = p
                if p > 0.0:
                    H[i] -= p * log(p)
                    L[i] += log(p)

    nt = _resolve_num_threads(nt)

    with nogil, parallel(num_threads=nt):
        cells = <_Cell*>malloc((m if m > 0 else 1) * sizeof(_Cell))
        dense = <double*>malloc(dense_cap * sizeof(double))
        for i in prange(n - 1, schedule='guided'):
            for j in range(i + 1, n):
                if has_mask and pair_mask[i, j] == 0:
                    continue
                mi_nats = _pair_smoothed_mi(
                    population, weights, m, i, j,
                    cardinality[i], cardinality[j], alpha, W,
                    &univ[off[i]], &univ[off[j]], L[i], L[j],
                    cells, dense, dense_cap
                )
                if normalize:
                    denom = H[i] + H[j]
                    if denom > 0.0:
                        val = 2.0 * mi_nats / denom
                        if val < 0.0:
                            val = 0.0
                        elif val > 1.0:
                            val = 1.0
                    else:
                        val = 0.0
                else:
                    val = mi_nats / LN2
                out_v[i, j] = val
        free(cells)
        free(dense)

    for i in range(n):
        for j in range(i + 1, n):
            out_v[j, i] = out_v[i, j]
    return out
