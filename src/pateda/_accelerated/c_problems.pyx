# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: initializedcheck=False
"""
Accelerated objective function evaluation kernels and delta-evaluations.

Implements high-performance evaluation for:
1. Unconstrained Binary Quadratic Programming (UBQP) - full population and delta-evaluations
2. Ising Model (Spin Glass) - full population and delta-evaluations
3. NK-Landscape - bitwise table lookup and OpenMP population evaluation
"""

from cython.parallel import prange
cimport cython
cimport numpy as cnp
from pateda._accelerated._threads import resolve_num_threads as _resolve_num_threads
import numpy as np
from libc.stdint cimport int64_t, int32_t, uint8_t, int8_t
from libc.stdlib cimport malloc, calloc, free


# ===========================================================================
# 1. UBQP (Unconstrained Binary Quadratic Programming)
# ===========================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_ubqp_ind(
    const int64_t* sol,
    const int64_t* edge_i,
    const int64_t* edge_j,
    const double* weights,
    int64_t n_edges
) noexcept nogil:
    cdef double val = 0.0
    cdef int64_t e, u, v
    for e in range(n_edges):
        u = edge_i[e]
        v = edge_j[e]
        if sol[u] != 0 and sol[v] != 0:
            val += (<double>sol[u]) * (<double>sol[v]) * weights[e]
    return val


@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_ubqp_single(
    const int64_t[::1] sol,
    const int64_t[::1] edge_i,
    const int64_t[::1] edge_j,
    const double[::1] weights
):
    """Evaluate a single solution on a UBQP objective."""
    cdef int64_t n_edges = edge_i.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_ubqp_ind(&sol[0], &edge_i[0], &edge_j[0], &weights[0], n_edges)
    return val


@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_ubqp_population(
    const int64_t[:, ::1] pop,
    const int64_t[::1] edge_i,
    const int64_t[::1] edge_j,
    const double[::1] weights,
    double[:] out,
    int num_threads=0
):
    """Evaluate a population of solutions on a single UBQP objective in parallel."""
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_edges = edge_i.shape[0]
    cdef int64_t s

    num_threads = _resolve_num_threads(num_threads)

    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_ubqp_ind(&pop[s, 0], &edge_i[0], &edge_j[0], &weights[0], n_edges)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_ubqp_delta_single(
    const int64_t* x,
    int64_t k,
    double diag_k,
    const int64_t* adj_offsets,
    const int64_t* adj_degrees,
    const int64_t* adj_neighbors,
    const double* adj_weights
) noexcept nogil:
    """Compute Delta f for flipping bit k in O(deg(k)) operations."""
    cdef int64_t off = adj_offsets[k]
    cdef int64_t deg = adj_degrees[k]
    cdef double sum_neigh = 0.0
    cdef int64_t idx, neigh

    for idx in range(deg):
        neigh = adj_neighbors[off + idx]
        if x[neigh] != 0:
            sum_neigh += adj_weights[off + idx]

    cdef double delta_xk = 1.0 - 2.0 * (<double>x[k])
    return delta_xk * (diag_k + sum_neigh)


@cython.boundscheck(False)
@cython.wraparound(False)
def c_ubqp_delta(
    const int64_t[::1] x,
    int64_t k,
    double diag_k,
    const int64_t[::1] adj_offsets,
    const int64_t[::1] adj_degrees,
    const int64_t[::1] adj_neighbors,
    const double[::1] adj_weights
):
    """Compute Delta f for flipping bit k in O(deg(k)) time."""
    cdef double delta
    with nogil:
        delta = _c_ubqp_delta_single(
            &x[0],
            k,
            diag_k,
            &adj_offsets[0],
            &adj_degrees[0],
            &adj_neighbors[0],
            &adj_weights[0]
        )
    return delta


@cython.boundscheck(False)
@cython.wraparound(False)
def c_ubqp_all_1flip_deltas(
    const int64_t[::1] x,
    const double[::1] diag,
    const int64_t[::1] adj_offsets,
    const int64_t[::1] adj_degrees,
    const int64_t[::1] adj_neighbors,
    const double[::1] adj_weights,
    double[:] out_deltas
):
    """Compute Delta f for all 1-bit flips in total time O(|E|)."""
    cdef int64_t n = x.shape[0]
    cdef int64_t k

    with nogil:
        for k in range(n):
            out_deltas[k] = _c_ubqp_delta_single(
                &x[0],
                k,
                diag[k],
                &adj_offsets[0],
                &adj_degrees[0],
                &adj_neighbors[0],
                &adj_weights[0]
            )


# ===========================================================================
# 2. Ising Model (Spin Glass)
# ===========================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_ising_ind(
    const int64_t* ind,
    const int64_t* edge_i,
    const int64_t* edge_j,
    const double* weights,
    int64_t n_edges
) noexcept nogil:
    cdef double r = 0.0
    cdef int64_t e, u, v
    for e in range(n_edges):
        u = edge_i[e]
        v = edge_j[e]
        if ind[u] == ind[v]:
            r += weights[e]
        else:
            r -= weights[e]
    return -r


@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_ising_single(
    const int64_t[::1] ind,
    const int64_t[::1] edge_i,
    const int64_t[::1] edge_j,
    const double[::1] weights
):
    """Evaluate a single individual on an Ising model."""
    cdef int64_t n_edges = edge_i.shape[0]
    cdef double score
    with nogil:
        score = _c_eval_ising_ind(&ind[0], &edge_i[0], &edge_j[0], &weights[0], n_edges)
    return score


@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_ising_population(
    const int64_t[:, ::1] pop,
    const int64_t[::1] edge_i,
    const int64_t[::1] edge_j,
    const double[::1] weights,
    double[:] out,
    int num_threads=0
):
    """Evaluate a population of individuals on an Ising model in parallel."""
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_edges = edge_i.shape[0]
    cdef int64_t s

    num_threads = _resolve_num_threads(num_threads)

    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_ising_ind(&pop[s, 0], &edge_i[0], &edge_j[0], &weights[0], n_edges)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_ising_delta_single(
    const int64_t* ind,
    int64_t k,
    const int64_t* adj_offsets,
    const int64_t* adj_degrees,
    const int64_t* adj_neighbors,
    const double* adj_weights
) noexcept nogil:
    """Compute Delta f for flipping spin k in O(deg(k)) time."""
    cdef int64_t off = adj_offsets[k]
    cdef int64_t deg = adj_degrees[k]
    cdef double delta = 0.0
    cdef int64_t idx, neigh
    cdef int64_t spin_k = ind[k]

    for idx in range(deg):
        neigh = adj_neighbors[off + idx]
        if spin_k == ind[neigh]:
            delta += 2.0 * adj_weights[off + idx]
        else:
            delta -= 2.0 * adj_weights[off + idx]

    return delta


@cython.boundscheck(False)
@cython.wraparound(False)
def c_ising_delta(
    const int64_t[::1] ind,
    int64_t k,
    const int64_t[::1] adj_offsets,
    const int64_t[::1] adj_degrees,
    const int64_t[::1] adj_neighbors,
    const double[::1] adj_weights
):
    """Compute Delta f for flipping spin k in O(deg(k)) time."""
    cdef double delta
    with nogil:
        delta = _c_ising_delta_single(
            &ind[0],
            k,
            &adj_offsets[0],
            &adj_degrees[0],
            &adj_neighbors[0],
            &adj_weights[0]
        )
    return delta


# ===========================================================================
# 3. NK-Landscape
# ===========================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_nk_ind(
    const int64_t* sol,
    const int64_t* factor_flat,
    const int64_t* factor_offsets,
    const int64_t* factor_lengths,
    const double* tables_flat,
    const int64_t* table_offsets,
    const int64_t* cardinality,
    int64_t n_factors
) noexcept nogil:
    cdef double total = 0.0
    cdef int64_t i, j, f_len, f_off, t_off, idx, mult, var_idx, val
    for i in range(n_factors):
        f_len = factor_lengths[i]
        f_off = factor_offsets[i]
        t_off = table_offsets[i]
        idx = 0
        mult = 1
        for j in range(f_len - 1, -1, -1):
            var_idx = factor_flat[f_off + j]
            val = sol[var_idx]
            idx += val * mult
            mult *= cardinality[var_idx]
        total += tables_flat[t_off + idx]
    return total


@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_nk_single(
    const int64_t[::1] sol,
    const int64_t[::1] factor_flat,
    const int64_t[::1] factor_offsets,
    const int64_t[::1] factor_lengths,
    const double[::1] tables_flat,
    const int64_t[::1] table_offsets,
    const int64_t[::1] cardinality
):
    """Evaluate a single solution on an NK-landscape."""
    cdef int64_t n_factors = factor_offsets.shape[0]
    cdef double total
    with nogil:
        total = _c_eval_nk_ind(
            &sol[0],
            &factor_flat[0],
            &factor_offsets[0],
            &factor_lengths[0],
            &tables_flat[0],
            &table_offsets[0],
            &cardinality[0],
            n_factors
        )
    return total


@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_nk_population(
    const int64_t[:, ::1] pop,
    const int64_t[::1] factor_flat,
    const int64_t[::1] factor_offsets,
    const int64_t[::1] factor_lengths,
    const double[::1] tables_flat,
    const int64_t[::1] table_offsets,
    const int64_t[::1] cardinality,
    double[:] out,
    int num_threads=0
):
    """Evaluate a population of solutions on an NK-landscape in parallel."""
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_factors = factor_offsets.shape[0]
    cdef int64_t s

    num_threads = _resolve_num_threads(num_threads)

    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_nk_ind(
                &pop[s, 0],
                &factor_flat[0],
                &factor_offsets[0],
                &factor_lengths[0],
                &tables_flat[0],
                &table_offsets[0],
                &cardinality[0],
                n_factors
            )


# ===========================================================================
# 4. Deceptive3 Toy Function
# ===========================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_deceptive3_ind(
    const int64_t* sol,
    int64_t n_vars
) noexcept nogil:
    cdef double total = 0.0
    cdef int64_t i, s
    for i in range(0, n_vars, 3):
        s = sol[i] + sol[i + 1] + sol[i + 2]
        if s == 3:
            total += 1.0
        elif s == 1:
            total += 0.8
        elif s == 2:
            total += 0.0
        else:
            total += 0.9
    return total


@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_deceptive3_single(const int64_t[::1] sol):
    """Evaluate a single solution on deceptive3."""
    cdef int64_t n_vars = sol.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_deceptive3_ind(&sol[0], n_vars)
    return val


@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_deceptive3_population(
    const int64_t[:, ::1] pop,
    double[:] out,
    int num_threads=0
):
    """Evaluate a population on deceptive3 in parallel using OpenMP."""
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_vars = pop.shape[1]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_deceptive3_ind(&pop[s, 0], n_vars)


# ===========================================================================
# 5. Trap Function Family (trap_n, step_trap_n, bimodal_trap_n, asymmetric_trap_n)
# ===========================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_trap_n_ind(const int64_t* sol, int64_t n_vars, int64_t n_trap) noexcept nogil:
    cdef double total = 0.0
    cdef int64_t i = 0, j, u
    while i < n_vars:
        u = 0
        for j in range(n_trap):
            u += sol[i + j]
        if u == n_trap:
            total += <double>n_trap
        else:
            total += <double>(n_trap - 1 - u)
        i += n_trap
    return total

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_trap_n_single(const int64_t[::1] sol, int64_t n_trap):
    cdef int64_t n_vars = sol.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_trap_n_ind(&sol[0], n_vars, n_trap)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_trap_n_population(const int64_t[:, ::1] pop, int64_t n_trap, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_vars = pop.shape[1]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_trap_n_ind(&pop[s, 0], n_vars, n_trap)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_step_trap_ind(const int64_t* sol, int64_t n_vars, int64_t k, int64_t s_plateau) noexcept nogil:
    cdef double total = 0.0
    cdef int64_t i = 0, j, u, trap, offset
    while i < n_vars:
        u = 0
        for j in range(k):
            u += sol[i + j]
        if u == k:
            trap = k
        else:
            trap = k - 1 - u
        offset = (k - s_plateau) % s_plateau
        total += <double>((offset + trap) // s_plateau)
        i += k
    return total

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_step_trap_single(const int64_t[::1] sol, int64_t k, int64_t s_plateau):
    cdef int64_t n_vars = sol.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_step_trap_ind(&sol[0], n_vars, k, s_plateau)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_step_trap_population(const int64_t[:, ::1] pop, int64_t k, int64_t s_plateau, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_vars = pop.shape[1]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_step_trap_ind(&pop[s, 0], n_vars, k, s_plateau)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_bimodal_trap_ind(const int64_t* sol, int64_t n_vars, int64_t k) noexcept nogil:
    cdef double total = 0.0
    cdef int64_t i = 0, j, u, diff
    while i < n_vars:
        u = 0
        for j in range(k):
            u += sol[i + j]
        if u == 0 or u == k:
            total += <double>k
        else:
            diff = 2 * u - k
            if diff < 0:
                diff = -diff
            total += <double>(k - diff - 2)
        i += k
    return total

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_bimodal_trap_single(const int64_t[::1] sol, int64_t k):
    cdef int64_t n_vars = sol.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_bimodal_trap_ind(&sol[0], n_vars, k)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_bimodal_trap_population(const int64_t[:, ::1] pop, int64_t k, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_vars = pop.shape[1]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_bimodal_trap_ind(&pop[s, 0], n_vars, k)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_asym_trap_ind(const int64_t* sol, int64_t n_vars, int64_t k) noexcept nogil:
    cdef double total = 0.0
    cdef int64_t i = 0, j, u
    while i < n_vars:
        u = 0
        for j in range(k):
            u += sol[i + j]
        if u == k - 1 and sol[i] == 0:
            total += <double>k
        else:
            total += (<double>k) * (<double>(k - u)) / (<double>(k + 1))
        i += k
    return total

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_asym_trap_single(const int64_t[::1] sol, int64_t k):
    cdef int64_t n_vars = sol.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_asym_trap_ind(&sol[0], n_vars, k)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_asym_trap_population(const int64_t[:, ::1] pop, int64_t k, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_vars = pop.shape[1]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_asym_trap_ind(&pop[s, 0], n_vars, k)


# ===========================================================================
# 6. OneMax and OneMax Prime
# ===========================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_onemax_ind(const int64_t* sol, int64_t n_vars) noexcept nogil:
    cdef int64_t total = 0
    cdef int64_t i
    for i in range(n_vars):
        total += sol[i]
    return <double>total

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_onemax_single(const int64_t[::1] sol):
    cdef int64_t n_vars = sol.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_onemax_ind(&sol[0], n_vars)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_onemax_population(const int64_t[:, ::1] pop, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_vars = pop.shape[1]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_onemax_ind(&pop[s, 0], n_vars)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_onemax_prime_ind(const int64_t* sol, int64_t n_vars) noexcept nogil:
    cdef int64_t total = 0
    cdef int64_t i
    for i in range(n_vars):
        total += sol[i]
    if total == 0:
        return 1.5
    return <double>total

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_onemax_prime_single(const int64_t[::1] sol):
    cdef int64_t n_vars = sol.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_onemax_prime_ind(&sol[0], n_vars)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_onemax_prime_population(const int64_t[:, ::1] pop, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_vars = pop.shape[1]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_onemax_prime_ind(&pop[s, 0], n_vars)


# ===========================================================================
# 7. Peaks Family (Four Peaks, Six Peaks, Continuous Peaks)
# ===========================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_four_peaks_ind(const int64_t* sol, int64_t n_vars, int64_t t, double reward) noexcept nogil:
    cdef int64_t h1 = 0, t0 = 0, i
    for i in range(n_vars):
        if sol[i] == 1:
            h1 += 1
        else:
            break
    for i in range(n_vars - 1, -1, -1):
        if sol[i] == 0:
            t0 += 1
        else:
            break
    cdef double bonus = reward if (h1 > t and t0 > t) else 0.0
    cdef double base = <double>(h1 if h1 > t0 else t0)
    return base + bonus

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_four_peaks_single(const int64_t[::1] sol, int64_t t, double reward=100.0):
    cdef int64_t n_vars = sol.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_four_peaks_ind(&sol[0], n_vars, t, reward)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_four_peaks_population(const int64_t[:, ::1] pop, int64_t t, double reward, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_vars = pop.shape[1]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_four_peaks_ind(&pop[s, 0], n_vars, t, reward)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_six_peaks_ind(const int64_t* sol, int64_t n_vars, int64_t t, double reward) noexcept nogil:
    if n_vars == 0:
        return 0.0
    cdef int64_t x0 = sol[0]
    cdef int64_t not_x0 = 1 - x0
    cdef int64_t h_x0 = 0, t_not = 0, i
    for i in range(n_vars):
        if sol[i] == x0:
            h_x0 += 1
        else:
            break
    for i in range(n_vars - 1, -1, -1):
        if sol[i] == not_x0:
            t_not += 1
        else:
            break
    cdef double bonus = reward if (h_x0 > t and t_not > t) else 0.0
    cdef double base = <double>(h_x0 if h_x0 > t_not else t_not)
    return base + bonus

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_six_peaks_single(const int64_t[::1] sol, int64_t t, double reward=100.0):
    cdef int64_t n_vars = sol.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_six_peaks_ind(&sol[0], n_vars, t, reward)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_six_peaks_population(const int64_t[:, ::1] pop, int64_t t, double reward, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_vars = pop.shape[1]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_six_peaks_ind(&pop[s, 0], n_vars, t, reward)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_continuous_peaks_ind(const int64_t* sol, int64_t n_vars, int64_t t, double reward) noexcept nogil:
    cdef int64_t r0 = 0, r1 = 0, cur0 = 0, cur1 = 0, i, b
    for i in range(n_vars):
        b = sol[i]
        if b == 0:
            cur0 += 1
            if cur0 > r0:
                r0 = cur0
            cur1 = 0
        else:
            cur1 += 1
            if cur1 > r1:
                r1 = cur1
            cur0 = 0
    cdef double bonus = reward if (r0 > t and r1 > t) else 0.0
    cdef double base = <double>(r0 if r0 > r1 else r1)
    return base + bonus

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_continuous_peaks_single(const int64_t[::1] sol, int64_t t, double reward=100.0):
    cdef int64_t n_vars = sol.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_continuous_peaks_ind(&sol[0], n_vars, t, reward)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_continuous_peaks_population(const int64_t[:, ::1] pop, int64_t t, double reward, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_vars = pop.shape[1]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_continuous_peaks_ind(&pop[s, 0], n_vars, t, reward)


# ===========================================================================
# 8. Hierarchical Functions (HIFF)
# ===========================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_hiff_ind(const int64_t* sol, int64_t n_vars) noexcept nogil:
    cdef double total = 0.0
    cdef int64_t block = 1, n_blocks, b, j, first_val, uniform
    while block <= n_vars:
        n_blocks = n_vars // block
        for b in range(n_blocks):
            first_val = sol[b * block]
            uniform = 1
            for j in range(1, block):
                if sol[b * block + j] != first_val:
                    uniform = 0
                    break
            if uniform == 1:
                total += <double>block
        block *= 2
    return total

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_hiff_single(const int64_t[::1] sol):
    cdef int64_t n_vars = sol.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_hiff_ind(&sol[0], n_vars)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_hiff_population(const int64_t[:, ::1] pop, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_vars = pop.shape[1]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_hiff_ind(&pop[s, 0], n_vars)


# ===========================================================================
# 8b. Noised bimodal deceptive trap (blocks of 10) and ContiguousBlock
# ===========================================================================

cdef double[11] _NOISED_BIMODAL_TABLE = [4.0, 0.0, 2.0, 1.0, 3.0, 2.0, 3.0, 1.0, 2.0, 0.0, 4.0]


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_bimodal_noised_trap_ind(const int64_t* sol, int64_t n_vars) noexcept nogil:
    cdef double total = 0.0
    cdef int64_t i, j, u
    for i in range(0, n_vars - 9, 10):
        u = 0
        for j in range(10):
            u += sol[i + j]
        total += _NOISED_BIMODAL_TABLE[u]
    return total


@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_bimodal_noised_trap_population(const int64_t[:, ::1] pop, double[:] out, int num_threads=0):
    """Noised bimodal deceptive trap (blocks of 10, values 0/1 only) for a population."""
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_vars = pop.shape[1]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_bimodal_noised_trap_ind(&pop[s, 0], n_vars)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_contiguous_block_ind(const int64_t* sol, int64_t n_vars) noexcept nogil:
    cdef int64_t best = 0, cur = 0, i
    for i in range(n_vars):
        if sol[i] == 1:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return <double>best


@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_contiguous_block_population(const int64_t[:, ::1] pop, double[:] out, int num_threads=0):
    """Longest run of ones for every row of ``pop``."""
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_vars = pop.shape[1]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_contiguous_block_ind(&pop[s, 0], n_vars)


# ===========================================================================
# 9. LeadingTraps, Checkerboard, Plateau, HardJump, ParityModular
# ===========================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_leading_traps_ind(const int64_t* sol, int64_t n_vars, int64_t k) noexcept nogil:
    cdef double total = 0.0
    cdef int64_t i = 0, j, u
    while i < n_vars:
        u = 0
        for j in range(k):
            u += sol[i + j]
        if u == k:
            total += <double>k
        else:
            total += <double>(k - 1 - u)
            break
        i += k
    return total

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_leading_traps_single(const int64_t[::1] sol, int64_t k):
    cdef int64_t n_vars = sol.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_leading_traps_ind(&sol[0], n_vars, k)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_leading_traps_population(const int64_t[:, ::1] pop, int64_t k, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_vars = pop.shape[1]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_leading_traps_ind(&pop[s, 0], n_vars, k)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_checkerboard_ind(const int64_t* sol, int64_t n) noexcept nogil:
    cdef double fitness = 0.0
    cdef int64_t i, j, val
    for i in range(1, n - 1):
        for j in range(1, n - 1):
            val = sol[i * n + j]
            if sol[(i - 1) * n + j] != val:
                fitness += 1.0
            if sol[(i + 1) * n + j] != val:
                fitness += 1.0
            if sol[i * n + (j - 1)] != val:
                fitness += 1.0
            if sol[i * n + (j + 1)] != val:
                fitness += 1.0
    return fitness

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_checkerboard_single(const int64_t[::1] sol, int64_t n):
    cdef double val
    with nogil:
        val = _c_eval_checkerboard_ind(&sol[0], n)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_checkerboard_population(const int64_t[:, ::1] pop, int64_t n, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_checkerboard_ind(&pop[s, 0], n)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_plateau_ind(const int64_t* sol, int64_t n_vars) noexcept nogil:
    cdef double fitness = 0.0
    cdef int64_t i = 0
    while i < n_vars:
        if sol[i] + sol[i + 1] + sol[i + 2] == 3:
            fitness += 1.0
        i += 3
    return fitness

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_plateau_single(const int64_t[::1] sol):
    cdef int64_t n_vars = sol.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_plateau_ind(&sol[0], n_vars)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_plateau_population(const int64_t[:, ::1] pop, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_vars = pop.shape[1]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_plateau_ind(&pop[s, 0], n_vars)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_hard_jump_ind(const int64_t* sol, int64_t n_vars, int64_t m, double delta) noexcept nogil:
    cdef int64_t u = 0, i
    for i in range(n_vars):
        u += sol[i]
    if u == n_vars:
        return 1.0
    elif u == m:
        return delta
    return 0.0

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_hard_jump_single(const int64_t[::1] sol, int64_t m, double delta):
    cdef int64_t n_vars = sol.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_hard_jump_ind(&sol[0], n_vars, m, delta)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_hard_jump_population(const int64_t[:, ::1] pop, int64_t m, double delta, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_vars = pop.shape[1]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_hard_jump_ind(&pop[s, 0], n_vars, m, delta)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_parity_modular_ind(
    const int64_t* sol,
    int64_t n_modules,
    int64_t module_size,
    double p_weight
) noexcept nogil:
    cdef double within_module = 0.0
    cdef int64_t i, j, u, pat
    cdef int64_t* patterns = <int64_t*>malloc(n_modules * sizeof(int64_t))
    cdef int8_t* is_odd = <int8_t*>malloc(n_modules * sizeof(int8_t))
    if patterns == NULL or is_odd == NULL:
        if patterns != NULL: free(patterns)
        if is_odd != NULL: free(is_odd)
        return 0.0

    for i in range(n_modules):
        u = 0
        pat = 0
        for j in range(module_size):
            if sol[i * module_size + j] != 0:
                u += 1
                pat |= (<int64_t>1 << j)
        if (u % 2) != 0:
            within_module += 1.0
            is_odd[i] = 1
        else:
            is_odd[i] = 0
        patterns[i] = pat

    cdef double between_module = 0.0
    cdef int64_t k
    for i in range(n_modules):
        if is_odd[i] != 0:
            for k in range(n_modules):
                if is_odd[k] != 0 and patterns[i] == patterns[k]:
                    between_module += 1.0

    free(patterns)
    free(is_odd)
    return within_module + p_weight * between_module

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_parity_modular_single(const int64_t[::1] sol, int64_t n_modules, int64_t module_size, double p_weight):
    cdef double val
    with nogil:
        val = _c_eval_parity_modular_ind(&sol[0], n_modules, module_size, p_weight)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_parity_modular_population(const int64_t[:, ::1] pop, int64_t n_modules, int64_t module_size, double p_weight, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_parity_modular_ind(&pop[s, 0], n_modules, module_size, p_weight)


# ===========================================================================
# 10. Equal Products, Max Cut, Max Clique, Max Independent Set, Dominating Set, SAT, Overlapped Chains
# ===========================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_equal_products_ind(const int64_t* sol, const double* numbers, int64_t n_vars) noexcept nogil:
    cdef double prod_sel = 1.0
    cdef double prod_unsel = 1.0
    cdef int64_t i
    for i in range(n_vars):
        if sol[i] != 0:
            prod_sel *= numbers[i]
        else:
            prod_unsel *= numbers[i]
    cdef double diff = prod_sel - prod_unsel
    return diff if diff >= 0.0 else -diff

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_equal_products_single(const int64_t[::1] sol, const double[::1] numbers):
    cdef int64_t n_vars = sol.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_equal_products_ind(&sol[0], &numbers[0], n_vars)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_equal_products_population(const int64_t[:, ::1] pop, const double[::1] numbers, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_vars = pop.shape[1]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_equal_products_ind(&pop[s, 0], &numbers[0], n_vars)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_max_cut_ind(
    const int64_t* sol,
    const int64_t* edge_i,
    const int64_t* edge_j,
    const double* weights,
    int64_t n_edges
) noexcept nogil:
    cdef double cut = 0.0
    cdef int64_t e, u, v
    for e in range(n_edges):
        u = edge_i[e]
        v = edge_j[e]
        if sol[u] != sol[v]:
            cut += weights[e]
    return cut

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_max_cut_single(const int64_t[::1] sol, const int64_t[::1] edge_i, const int64_t[::1] edge_j, const double[::1] weights):
    cdef int64_t n_edges = edge_i.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_max_cut_ind(&sol[0], &edge_i[0], &edge_j[0], &weights[0], n_edges)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_max_cut_population(const int64_t[:, ::1] pop, const int64_t[::1] edge_i, const int64_t[::1] edge_j, const double[::1] weights, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_edges = edge_i.shape[0]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_max_cut_ind(&pop[s, 0], &edge_i[0], &edge_j[0], &weights[0], n_edges)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_max_clique_ind(
    const int64_t* sol,
    const int64_t* edge_i,
    const int64_t* edge_j,
    int64_t n_edges,
    int64_t n_nodes,
    double penalty
) noexcept nogil:
    cdef int64_t size = 0, i, e, u, v, connected = 0, total_pairs, violations
    for i in range(n_nodes):
        if sol[i] != 0:
            size += 1
    if size <= 1:
        return <double>size
    for e in range(n_edges):
        u = edge_i[e]
        v = edge_j[e]
        if sol[u] != 0 and sol[v] != 0:
            connected += 1
    total_pairs = size * (size - 1) // 2
    violations = total_pairs - connected
    return <double>size - penalty * (<double>violations)

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_max_clique_single(const int64_t[::1] sol, const int64_t[::1] edge_i, const int64_t[::1] edge_j, int64_t n_nodes, double penalty):
    cdef int64_t n_edges = edge_i.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_max_clique_ind(&sol[0], &edge_i[0], &edge_j[0], n_edges, n_nodes, penalty)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_max_clique_population(const int64_t[:, ::1] pop, const int64_t[::1] edge_i, const int64_t[::1] edge_j, int64_t n_nodes, double penalty, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_edges = edge_i.shape[0]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_max_clique_ind(&pop[s, 0], &edge_i[0], &edge_j[0], n_edges, n_nodes, penalty)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_max_independent_set_ind(
    const int64_t* sol,
    const int64_t* edge_i,
    const int64_t* edge_j,
    int64_t n_edges,
    int64_t n_nodes,
    double penalty
) noexcept nogil:
    cdef int64_t size = 0, i, e, u, v, violations = 0
    for i in range(n_nodes):
        if sol[i] != 0:
            size += 1
    if size <= 1:
        return <double>size
    for e in range(n_edges):
        u = edge_i[e]
        v = edge_j[e]
        if sol[u] != 0 and sol[v] != 0:
            violations += 1
    return <double>size - penalty * (<double>violations)

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_max_independent_set_single(const int64_t[::1] sol, const int64_t[::1] edge_i, const int64_t[::1] edge_j, int64_t n_nodes, double penalty):
    cdef int64_t n_edges = edge_i.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_max_independent_set_ind(&sol[0], &edge_i[0], &edge_j[0], n_edges, n_nodes, penalty)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_max_independent_set_population(const int64_t[:, ::1] pop, const int64_t[::1] edge_i, const int64_t[::1] edge_j, int64_t n_nodes, double penalty, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_edges = edge_i.shape[0]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_max_independent_set_ind(&pop[s, 0], &edge_i[0], &edge_j[0], n_edges, n_nodes, penalty)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_dominating_set_ind(
    const int64_t* sol,
    const int64_t* adj_offsets,
    const int64_t* adj_degrees,
    const int64_t* adj_neighbors,
    int64_t n_nodes,
    double penalty
) noexcept nogil:
    cdef int64_t size = 0, undominated = 0, i, idx, off, deg, neigh, dom
    for i in range(n_nodes):
        if sol[i] != 0:
            size += 1
        else:
            dom = 0
            off = adj_offsets[i]
            deg = adj_degrees[i]
            for idx in range(deg):
                neigh = adj_neighbors[off + idx]
                if sol[neigh] != 0:
                    dom = 1
                    break
            if dom == 0:
                undominated += 1
    return <double>(n_nodes - size) - penalty * (<double>undominated)

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_dominating_set_single(const int64_t[::1] sol, const int64_t[::1] adj_offsets, const int64_t[::1] adj_degrees, const int64_t[::1] adj_neighbors, int64_t n_nodes, double penalty):
    cdef double val
    with nogil:
        val = _c_eval_dominating_set_ind(&sol[0], &adj_offsets[0], &adj_degrees[0], &adj_neighbors[0], n_nodes, penalty)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_dominating_set_population(const int64_t[:, ::1] pop, const int64_t[::1] adj_offsets, const int64_t[::1] adj_degrees, const int64_t[::1] adj_neighbors, int64_t n_nodes, double penalty, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_dominating_set_ind(&pop[s, 0], &adj_offsets[0], &adj_degrees[0], &adj_neighbors[0], n_nodes, penalty)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_graph_coloring_ind(
    const int64_t* sol,
    const int64_t* edge_i,
    const int64_t* edge_j,
    int64_t n_edges,
    int64_t n_nodes,
    int64_t max_colors,
    double penalty
) noexcept nogil:
    cdef int64_t conflicts = 0, e, i, u, v, unique_colors = 0, c
    for e in range(n_edges):
        u = edge_i[e]
        v = edge_j[e]
        if sol[u] == sol[v]:
            conflicts += 1

    cdef uint8_t* visited = <uint8_t*>calloc(max_colors + 1, sizeof(uint8_t))
    if visited == NULL:
        return 0.0
    for i in range(n_nodes):
        c = sol[i]
        if c >= 0 and c <= max_colors:
            if visited[c] == 0:
                visited[c] = 1
                unique_colors += 1
    free(visited)
    return <double>(n_nodes - unique_colors) - penalty * (<double>conflicts)

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_graph_coloring_single(const int64_t[::1] sol, const int64_t[::1] edge_i, const int64_t[::1] edge_j, int64_t n_nodes, int64_t max_colors, double penalty):
    cdef int64_t n_edges = edge_i.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_graph_coloring_ind(&sol[0], &edge_i[0], &edge_j[0], n_edges, n_nodes, max_colors, penalty)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_graph_coloring_population(const int64_t[:, ::1] pop, const int64_t[::1] edge_i, const int64_t[::1] edge_j, int64_t n_nodes, int64_t max_colors, double penalty, double[:] out, int num_threads=0):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_edges = edge_i.shape[0]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_graph_coloring_ind(&pop[s, 0], &edge_i[0], &edge_j[0], n_edges, n_nodes, max_colors, penalty)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_sat_ind(
    const int64_t* sol,
    const int64_t* v1,
    const int64_t* v2,
    const int64_t* v3,
    const int64_t* n1,
    const int64_t* n2,
    const int64_t* n3,
    int64_t n_clauses
) noexcept nogil:
    cdef int64_t satisfied = 0, c
    cdef int64_t lit1, lit2, lit3
    for c in range(n_clauses):
        lit1 = sol[v1[c]] if n1[c] == 1 else (1 - sol[v1[c]])
        lit2 = sol[v2[c]] if n2[c] == 1 else (1 - sol[v2[c]])
        lit3 = sol[v3[c]] if n3[c] == 1 else (1 - sol[v3[c]])
        if lit1 != 0 or lit2 != 0 or lit3 != 0:
            satisfied += 1
    return <double>satisfied

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_sat_single(
    const int64_t[::1] sol,
    const int64_t[::1] v1,
    const int64_t[::1] v2,
    const int64_t[::1] v3,
    const int64_t[::1] n1,
    const int64_t[::1] n2,
    const int64_t[::1] n3
):
    cdef int64_t n_clauses = v1.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_sat_ind(&sol[0], &v1[0], &v2[0], &v3[0], &n1[0], &n2[0], &n3[0], n_clauses)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_sat_population(
    const int64_t[:, ::1] pop,
    const int64_t[::1] v1,
    const int64_t[::1] v2,
    const int64_t[::1] v3,
    const int64_t[::1] n1,
    const int64_t[::1] n2,
    const int64_t[::1] n3,
    double[:] out,
    int num_threads=0
):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_clauses = v1.shape[0]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_sat_ind(&pop[s, 0], &v1[0], &v2[0], &v3[0], &n1[0], &n2[0], &n3[0], n_clauses)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_eval_overlapped_chains_ind(
    const int64_t* sol,
    const int64_t* chain_vars,
    const int64_t* targets,
    const int64_t* chain_offsets,
    const int64_t* chain_lengths,
    int64_t n_chains
) noexcept nogil:
    cdef double total = 0.0
    cdef int64_t c, j, off, length, m
    for c in range(n_chains):
        off = chain_offsets[c]
        length = chain_lengths[c]
        m = length
        for j in range(length):
            if sol[chain_vars[off + j]] != targets[off + j]:
                m = j
                break
        total += <double>m
    return total

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_overlapped_chains_single(
    const int64_t[::1] sol,
    const int64_t[::1] chain_vars,
    const int64_t[::1] targets,
    const int64_t[::1] chain_offsets,
    const int64_t[::1] chain_lengths
):
    cdef int64_t n_chains = chain_offsets.shape[0]
    cdef double val
    with nogil:
        val = _c_eval_overlapped_chains_ind(&sol[0], &chain_vars[0], &targets[0], &chain_offsets[0], &chain_lengths[0], n_chains)
    return val

@cython.boundscheck(False)
@cython.wraparound(False)
def c_evaluate_overlapped_chains_population(
    const int64_t[:, ::1] pop,
    const int64_t[::1] chain_vars,
    const int64_t[::1] targets,
    const int64_t[::1] chain_offsets,
    const int64_t[::1] chain_lengths,
    double[:] out,
    int num_threads=0
):
    cdef int64_t N = pop.shape[0]
    cdef int64_t n_chains = chain_offsets.shape[0]
    cdef int64_t s
    num_threads = _resolve_num_threads(num_threads)
    with nogil:
        for s in prange(N, num_threads=num_threads, schedule='static'):
            out[s] = _c_eval_overlapped_chains_ind(&pop[s, 0], &chain_vars[0], &targets[0], &chain_offsets[0], &chain_lengths[0], n_chains)

