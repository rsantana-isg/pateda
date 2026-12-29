# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True, language_level=3
"""
Accelerated Tournament Selection routines.
Simulates batch tournaments with and without replacement in a single C pass.
"""
from libc.stdlib cimport malloc, free
from libc.stdint cimport int64_t, uint64_t
cimport cython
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


cdef inline int64_t sm64_bounded(SplitMix64* rng, int64_t bound) noexcept nogil:
    if bound <= 1:
        return 0
    return <int64_t>(sm64_next(rng) % <uint64_t>bound)


def c_tournament_select(
    const double[::1] fitness,
    int64_t n_select,
    int tournament_size,
    int replacement,
    uint64_t seed = 42
) -> cnp.ndarray:
    """
    Accelerated batch tournament selection in pure C.

    Parameters
    ----------
    fitness : 1D array of scalar fitness values (higher is better)
    n_select : Number of individuals to select
    tournament_size : Number of participants per tournament
    replacement : 1 for with replacement, 0 for without replacement
    seed : PRNG seed (uint64)

    Returns
    -------
    selected_indices : 1D int64 array of selected winner indices
    """
    cdef:
        int64_t pop_size = fitness.shape[0]
        int k_tourn = tournament_size if tournament_size <= pop_size else <int>pop_size
        int64_t actual_select = n_select if (replacement != 0 or n_select <= pop_size) else pop_size
        cnp.ndarray[cnp.int64_t, ndim=1] selected = np.empty(actual_select, dtype=np.int64)
        int64_t* sel_ptr = <int64_t*>cnp.PyArray_DATA(selected)
        const double* fit_ptr = &fitness[0]
        SplitMix64 rng
        int64_t* available = NULL
        int64_t* cand_buf = NULL
        int64_t* pos_buf = NULL
        int64_t t, k, j, cand, pos, best_cand, best_pos, winner, rem
        double best_fit, cur_fit
        int duplicate

    if pop_size <= 0 or actual_select <= 0:
        return np.empty(0, dtype=np.int64)

    sm64_seed(&rng, seed)

    cand_buf = <int64_t*>malloc(k_tourn * sizeof(int64_t))
    pos_buf = <int64_t*>malloc(k_tourn * sizeof(int64_t))
    if cand_buf == NULL or pos_buf == NULL:
        if cand_buf != NULL:
            free(cand_buf)
        if pos_buf != NULL:
            free(pos_buf)
        raise MemoryError("Failed to allocate tournament participant buffers")

    if replacement != 0:
        with nogil:
            for t in range(actual_select):
                # Sample k_tourn distinct participants
                for k in range(k_tourn):
                    while 1:
                        cand = sm64_bounded(&rng, pop_size)
                        duplicate = 0
                        for j in range(k):
                            if cand_buf[j] == cand:
                                duplicate = 1
                                break
                        if duplicate == 0:
                            cand_buf[k] = cand
                            break

                # Determine best fitness
                best_cand = cand_buf[0]
                best_fit = fit_ptr[best_cand]
                for k in range(1, k_tourn):
                    cur_fit = fit_ptr[cand_buf[k]]
                    if cur_fit > best_fit:
                        best_fit = cur_fit
                        best_cand = cand_buf[k]

                sel_ptr[t] = best_cand

    else:
        available = <int64_t*>malloc(pop_size * sizeof(int64_t))
        if available == NULL:
            free(cand_buf)
            free(pos_buf)
            raise MemoryError("Failed to allocate available indices buffer")

        with nogil:
            for t in range(pop_size):
                available[t] = t
            rem = pop_size

            for t in range(actual_select):
                if rem <= k_tourn:
                    # All remaining participate
                    best_pos = 0
                    best_fit = fit_ptr[available[0]]
                    for k in range(1, rem):
                        cur_fit = fit_ptr[available[k]]
                        if cur_fit > best_fit:
                            best_fit = cur_fit
                            best_pos = k
                    winner = available[best_pos]
                    sel_ptr[t] = winner
                    available[best_pos] = available[rem - 1]
                    rem -= 1
                else:
                    # Pick k_tourn distinct positions in [0, rem - 1]
                    for k in range(k_tourn):
                        while 1:
                            pos = sm64_bounded(&rng, rem)
                            duplicate = 0
                            for j in range(k):
                                if pos_buf[j] == pos:
                                    duplicate = 1
                                    break
                            if duplicate == 0:
                                pos_buf[k] = pos
                                break

                    best_pos = pos_buf[0]
                    best_fit = fit_ptr[available[best_pos]]
                    for k in range(1, k_tourn):
                        cur_fit = fit_ptr[available[pos_buf[k]]]
                        if cur_fit > best_fit:
                            best_fit = cur_fit
                            best_pos = pos_buf[k]

                    winner = available[best_pos]
                    sel_ptr[t] = winner
                    available[best_pos] = available[rem - 1]
                    rem -= 1

        free(available)

    free(cand_buf)
    free(pos_buf)

    return selected


@cython.boundscheck(False)
@cython.wraparound(False)
def c_truncation_select(const double[::1] fitness, int64_t n_select):
    """
    Fast truncation selection returning indices of the top n_select individuals.
    """
    cdef int64_t pop_size = fitness.shape[0]
    cdef int64_t k = max(<int64_t>1, min(n_select, pop_size))
    cdef cnp.ndarray fit_arr = np.asarray(fitness, dtype=np.float64)

    if k >= pop_size:
        return np.argsort(fit_arr)[::-1].astype(np.int64)

    # O(N + K log K) partial sort via partition
    cdef cnp.ndarray[cnp.int64_t, ndim=1] part = np.argpartition(fit_arr, pop_size - k)
    cdef cnp.ndarray[cnp.int64_t, ndim=1] top_part = part[pop_size - k:]
    cdef cnp.ndarray[cnp.int64_t, ndim=1] order = np.argsort(fit_arr[top_part])[::-1]
    return top_part[order]


@cython.boundscheck(False)
@cython.wraparound(False)
def c_restricted_tournament_replace(
    int64_t[:, ::1] pop,
    double[::1] fit,
    const int64_t[:, ::1] new_pop,
    const double[::1] new_fit,
    int window_size,
    uint64_t seed = 42
):
    """
    Accelerated Restricted Tournament Replacement (RTR).
    For each offspring in new_pop:
      1. Samples window_size distinct candidate indices from pop without replacement.
      2. Finds the candidate with minimum Hamming distance.
      3. Replaces it if new_fit[i] > fit[candidate].

    Returns the number of offspring that replaced a population member (the exact
    acceptance count; ``count / len(new_pop)`` is the acceptance rate).
    """
    cdef:
        int64_t n_pop = pop.shape[0]
        int64_t n_vars = pop.shape[1]
        int64_t n_new = new_pop.shape[0]
        int w = window_size if window_size <= n_pop else <int>n_pop
        SplitMix64 rng
        int64_t* cand_buf
        int64_t* pick_buf
        int64_t* pool
        int64_t* pop_ptr
        const int64_t* new_ptr
        double* fit_ptr
        const double* new_fit_ptr
        const int64_t* new_row
        const int64_t* cand_row
        int64_t* best_row
        int64_t i, k, j, v, cand, best_cand, d, min_d, pick_idx, tmp
        int64_t n_accepted = 0

    if n_pop <= 0 or n_new <= 0 or w <= 0:
        return 0

    cand_buf = <int64_t*>malloc(w * sizeof(int64_t))
    pick_buf = <int64_t*>malloc(w * sizeof(int64_t))
    pool = <int64_t*>malloc(n_pop * sizeof(int64_t))
    pop_ptr = &pop[0, 0]
    new_ptr = &new_pop[0, 0]
    fit_ptr = &fit[0]
    new_fit_ptr = &new_fit[0]

    if cand_buf == NULL or pick_buf == NULL or pool == NULL:
        if cand_buf != NULL:
            free(cand_buf)
        if pick_buf != NULL:
            free(pick_buf)
        if pool != NULL:
            free(pool)
        raise MemoryError("Failed to allocate RTR buffers")

    sm64_seed(&rng, seed)

    with nogil:
        for j in range(n_pop):
            pool[j] = j

        for i in range(n_new):
            new_row = new_ptr + i * n_vars

            # Partial Fisher-Yates shuffle to sample w distinct candidates
            for k in range(w):
                pick_idx = k + sm64_bounded(&rng, n_pop - k)
                cand = pool[pick_idx]
                pool[pick_idx] = pool[k]
                pool[k] = cand
                cand_buf[k] = cand
                pick_buf[k] = pick_idx

            # Find candidate with minimum Hamming distance
            best_cand = cand_buf[0]
            cand_row = pop_ptr + best_cand * n_vars
            min_d = 0
            for v in range(n_vars):
                min_d += (cand_row[v] != new_row[v])

            for k in range(1, w):
                cand = cand_buf[k]
                cand_row = pop_ptr + cand * n_vars
                d = 0
                for v in range(n_vars):
                    d += (cand_row[v] != new_row[v])
                if d < min_d:
                    min_d = d
                    best_cand = cand

            # Replace if strictly fitter
            if new_fit_ptr[i] > fit_ptr[best_cand]:
                best_row = pop_ptr + best_cand * n_vars
                for v in range(n_vars):
                    best_row[v] = new_row[v]
                fit_ptr[best_cand] = new_fit_ptr[i]
                n_accepted += 1

            # Exact O(w) reverse undo to restore pool
            for k in range(w - 1, -1, -1):
                pick_idx = pick_buf[k]
                tmp = pool[k]
                pool[k] = pool[pick_idx]
                pool[pick_idx] = tmp

    free(cand_buf)
    free(pick_buf)
    free(pool)
    return n_accepted


