# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: initializedcheck=False
"""
Accelerated local search optimization operators with in-place mutation and rollback.

Implements:
1. c_discrete_greedy_search: In-place candidate perturbation with O(1) rollback
2. c_best_improvement_descent: Steepest ascent with in-place mutation and zero allocations
3. c_first_improvement_descent: First improvement descent with in-place rollback
4. c_ubqp_1flip_local_search: Pure C delta-evaluation local search for UBQP
"""

cimport cython
cimport numpy as cnp
import numpy as np
from libc.stdint cimport int64_t, uint64_t
from libc.stdlib cimport malloc, free


# Fast SplitMix64 PRNG for in-loop randomized candidate generation
cdef inline uint64_t _splitmix64(uint64_t* state) noexcept nogil:
    state[0] += 0x9e3779b97f4a7c15ULL
    cdef uint64_t z = state[0]
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL
    return z ^ (z >> 31)

cdef inline int64_t _rand_int(uint64_t* state, int64_t low, int64_t high) noexcept nogil:
    if high <= low:
        return low
    cdef uint64_t r = _splitmix64(state)
    return low + <int64_t>(r % <uint64_t>(high - low))

cdef inline double _rand_double(uint64_t* state) noexcept nogil:
    return <double>(_splitmix64(state) >> 11) * (1.0 / 9007199254740992.0)


# ===========================================================================
# 1. Discrete Greedy Search with In-Place Mutation & Rollback
# ===========================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
def c_discrete_greedy_search(
    cnp.ndarray population,
    cnp.ndarray fitness,
    object fitness_func,
    cnp.ndarray cardinality,
    int64_t trials=100,
    int64_t num_flips=1,
    double tolerance=0.0,
    object seed=None
):
    """
    Greedy local search on a discrete population with in-place candidate mutation and rollback.

    Eliminates all temporary array copying per trial.
    """
    cdef int64_t n_individuals = population.shape[0]
    cdef int64_t n_vars = population.shape[1]

    cdef cnp.ndarray new_pop = np.ascontiguousarray(population, dtype=np.int64).copy()
    cdef cnp.ndarray new_fitness = np.ascontiguousarray(fitness, dtype=np.float64).copy()
    cdef const int64_t[::1] card_view = np.ascontiguousarray(cardinality, dtype=np.int64)

    cdef int64_t[:, ::1] pop_view = new_pop
    cdef double[::1] fit_view = new_fitness

    # Reusable 1D candidate array passed to fitness_func (single allocation)
    cdef cnp.ndarray x_cand = np.empty(n_vars, dtype=np.int64)
    cdef int64_t[::1] x_view = x_cand

    # Buffers for flipped variables and old values
    cdef int64_t* flip_indices = <int64_t*>malloc(n_vars * sizeof(int64_t))
    cdef int64_t* old_values = <int64_t*>malloc(n_vars * sizeof(int64_t))
    cdef int64_t* perm = <int64_t*>malloc(n_vars * sizeof(int64_t))

    if flip_indices == NULL or old_values == NULL or perm == NULL:
        if flip_indices != NULL: free(flip_indices)
        if old_values != NULL: free(old_values)
        if perm != NULL: free(perm)
        raise MemoryError("Failed to allocate local search buffers")

    cdef uint64_t prng_state
    if seed is not None:
        prng_state = <uint64_t>seed + 0x12345678ULL
    else:
        prng_state = <uint64_t>np.random.randint(1, 2**31)

    cdef int64_t actual_flips = min(num_flips, n_vars)
    cdef int64_t max_no_improvement = min(trials // 10, <int64_t>20)
    if max_no_improvement < 1:
        max_no_improvement = 1

    cdef int64_t i, t, p, j, var, new_val, old_val, no_improvement_count, card_v
    cdef double best_fitness, cand_fitness
    cdef int is_improvement

    try:
        for i in range(n_individuals):
            # Copy individual into candidate buffer
            for j in range(n_vars):
                x_view[j] = pop_view[i, j]
            best_fitness = fit_view[i]
            no_improvement_count = 0

            for t in range(trials):
                # Partial Fisher-Yates shuffle to pick actual_flips distinct indices
                for j in range(n_vars):
                    perm[j] = j
                for p in range(actual_flips):
                    j = _rand_int(&prng_state, p, n_vars)
                    var = perm[j]
                    perm[j] = perm[p]
                    perm[p] = var
                    flip_indices[p] = var
                    old_values[p] = x_view[var]

                    # Assign random value different from current if cardinality > 1
                    card_v = card_view[var]
                    if card_v > 1:
                        new_val = _rand_int(&prng_state, 0, card_v)
                        while new_val == old_values[p] and _rand_double(&prng_state) < 0.7:
                            new_val = _rand_int(&prng_state, 0, card_v)
                        x_view[var] = new_val

                # Evaluate candidate directly on x_cand (no copy)
                cand_fitness = float(fitness_func(x_cand))

                # Accept or Rollback
                if (cand_fitness - best_fitness) > -tolerance:
                    # Accepted
                    if cand_fitness > best_fitness:
                        no_improvement_count = 0
                    else:
                        no_improvement_count += 1
                    best_fitness = cand_fitness
                else:
                    # Rejected -> Rollback in-place O(actual_flips)
                    for p in range(actual_flips):
                        x_view[flip_indices[p]] = old_values[p]
                    no_improvement_count += 1

                if no_improvement_count >= max_no_improvement:
                    break

            # Write optimized individual and fitness back
            for j in range(n_vars):
                pop_view[i, j] = x_view[j]
            fit_view[i] = best_fitness

    finally:
        free(flip_indices)
        free(old_values)
        free(perm)

    return new_pop, new_fitness


# ===========================================================================
# 2. Budgeted Descent Kernels with In-Place Mutation & Rollback
# ===========================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
def c_best_improvement_descent(
    cnp.ndarray x,
    double fx,
    object evaluator,
    cnp.ndarray cardinality,
    object rng
):
    """
    Steepest ascent single-change descent with in-place mutation and rollback.

    Evaluates every 1-change neighbor with zero array allocations during neighborhood scan.
    """
    cdef cnp.ndarray best_x = np.ascontiguousarray(x, dtype=np.int64).copy()
    cdef cnp.ndarray cand_x = best_x.copy()
    cdef int64_t[::1] best_view = best_x
    cdef int64_t[::1] cand_view = cand_x
    cdef const int64_t[::1] card_view = np.ascontiguousarray(cardinality, dtype=np.int64)

    cdef double best_f = float(fx)
    cdef int64_t n = best_view.shape[0]
    cdef int64_t move_var, move_val, var, val, old_val, card
    cdef double move_f, f
    cdef object perm

    while not evaluator.exhausted:
        move_var = -1
        move_val = -1
        move_f = best_f
        perm = rng.permutation(n)

        for var_obj in perm:
            var = <int64_t>var_obj
            card = card_view[var]
            old_val = cand_view[var]

            for val in range(card):
                if val == old_val:
                    continue
                if evaluator.exhausted:
                    break

                # Mutate in-place
                cand_view[var] = val
                f = float(evaluator(cand_x))
                # Rollback in-place
                cand_view[var] = old_val

                if f > move_f:
                    move_f = f
                    move_var = var
                    move_val = val

            if evaluator.exhausted:
                break

        if move_var >= 0 and move_f > best_f:
            best_view[move_var] = move_val
            cand_view[move_var] = move_val
            best_f = move_f
        else:
            break  # Local optimum reached

    return best_x, best_f


@cython.boundscheck(False)
@cython.wraparound(False)
def c_first_improvement_descent(
    cnp.ndarray x,
    double fx,
    object evaluator,
    cnp.ndarray cardinality,
    object rng
):
    """
    First improvement single-change descent with in-place mutation and rollback.
    """
    cdef cnp.ndarray best_x = np.ascontiguousarray(x, dtype=np.int64).copy()
    cdef cnp.ndarray cand_x = best_x.copy()
    cdef int64_t[::1] best_view = best_x
    cdef int64_t[::1] cand_view = cand_x
    cdef const int64_t[::1] card_view = np.ascontiguousarray(cardinality, dtype=np.int64)

    cdef double best_f = float(fx)
    cdef int64_t n = best_view.shape[0]
    cdef int64_t var, val, old_val
    cdef double f
    cdef int improved

    # Build move list once per solution or per step
    while not evaluator.exhausted:
        moves = [
            (var_idx, val_idx)
            for var_idx in range(n)
            for val_idx in range(card_view[var_idx])
            if val_idx != best_view[var_idx]
        ]
        if not moves:
            break

        order = rng.permutation(len(moves))
        improved = 0

        for idx_obj in order:
            if evaluator.exhausted:
                break
            idx = <int64_t>idx_obj
            var, val = moves[idx]
            old_val = cand_view[var]

            # Mutate in-place
            cand_view[var] = val
            f = float(evaluator(cand_x))

            if f > best_f:
                # Accept improvement!
                best_view[var] = val
                best_f = f
                improved = 1
                break
            else:
                # Rollback in-place!
                cand_view[var] = old_val

        if not improved:
            break

    return best_x, best_f


# ===========================================================================
# 3. Pure C UBQP Local Search via Delta-Evaluations
# ===========================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _c_ubqp_delta_step(
    const int64_t* x,
    int64_t k,
    double diag_k,
    const int64_t* adj_offsets,
    const int64_t* adj_degrees,
    const int64_t* adj_neighbors,
    const double* adj_weights
) noexcept nogil:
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
def c_ubqp_1flip_local_search(
    const int64_t[::1] x_init,
    double f_init,
    const double[::1] diag,
    const int64_t[::1] adj_offsets,
    const int64_t[::1] adj_degrees,
    const int64_t[::1] adj_neighbors,
    const double[::1] adj_weights,
    int64_t max_evals=10000,
    int first_improvement=0
):
    """
    Full local search on a UBQP instance executed in C using O(deg(k)) delta evaluations.

    Returns:
        (best_x, best_f, n_evals)
    """
    cdef int64_t n = x_init.shape[0]
    cdef cnp.ndarray best_x = np.empty(n, dtype=np.int64)
    cdef int64_t[::1] x = best_x

    cdef int64_t i, k, best_k, n_evals = 0
    cdef double f = f_init, delta, best_delta
    cdef int improved

    for i in range(n):
        x[i] = x_init[i]

    with nogil:
        while n_evals < max_evals:
            improved = 0
            best_delta = 0.0
            best_k = -1

            for k in range(n):
                if n_evals >= max_evals:
                    break
                n_evals += 1
                delta = _c_ubqp_delta_step(
                    &x[0],
                    k,
                    diag[k],
                    &adj_offsets[0],
                    &adj_degrees[0],
                    &adj_neighbors[0],
                    &adj_weights[0]
                )

                if first_improvement:
                    if delta > 0.0:
                        x[k] = 1 - x[k]
                        f += delta
                        improved = 1
                        break
                else:
                    if delta > best_delta:
                        best_delta = delta
                        best_k = k

            if not first_improvement:
                if best_k >= 0 and best_delta > 0.0:
                    x[best_k] = 1 - x[best_k]
                    f += best_delta
                    improved = 1

            if not improved:
                break

    return best_x, f, n_evals


@cython.boundscheck(False)
@cython.wraparound(False)
def c_stochastic_hill_climber(
    cnp.ndarray x,
    double fx,
    object evaluator,
    cnp.ndarray cardinality,
    object rng
):
    """
    Accelerated Random-Mutation Hill Climbing (RMHC) with in-place mutation and rollback.
    """
    cdef cnp.ndarray best_x = np.ascontiguousarray(x, dtype=np.int64).copy()
    cdef int64_t[::1] best_view = best_x
    cdef const int64_t[::1] card_view = np.ascontiguousarray(cardinality, dtype=np.int64)

    cdef double best_f = float(fx)
    cdef int64_t n = best_view.shape[0]
    cdef int64_t var, card, old_val, new_val, offset
    cdef double f

    while not evaluator.exhausted:
        var = int(rng.integers(0, n))
        card = card_view[var]
        if card > 1:
            offset = int(rng.integers(1, card))
            old_val = best_view[var]
            new_val = (old_val + offset) % card

            # Mutate in-place
            best_view[var] = new_val
            f = float(evaluator(best_x))

            if f >= best_f:
                # Accept non-worsening move
                best_f = f
            else:
                # Rollback in-place
                best_view[var] = old_val

    return best_x, best_f
