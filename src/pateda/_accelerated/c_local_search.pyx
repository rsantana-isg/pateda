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
5. c_fused_descent: whole best-/first-improvement descent or RMHC run inside C for the
   compiled objectives (UBQP, Ising, NK, deceptive3, MAX-SAT): no Python callback per neighbor
"""

cimport cython
cimport numpy as cnp
import numpy as np
from libc.math cimport INFINITY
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


# ===========================================================================
# 5. Fused local search + compiled objectives (no Python callback per neighbor)
# ===========================================================================

DEF KIND_UBQP = 0
DEF KIND_ISING = 1
DEF KIND_NK = 2
DEF KIND_DECEPTIVE3 = 3
DEF KIND_SAT = 4

cdef struct ObjSpec:
    int kind
    int64_t n_vars
    const int64_t* i0
    const int64_t* i1
    const int64_t* i2
    const int64_t* i3
    const int64_t* i4
    const int64_t* i5
    const double* d0
    int64_t m0


cdef inline double _fused_eval(const ObjSpec* s, const int64_t* x) noexcept nogil:
    """Full evaluation of the compiled objective ``s`` at ``x`` (same formulas as c_problems)."""
    cdef double val = 0.0
    cdef int64_t e, u, v, i, j, f_len, f_off, t_off, idx, mult, var_idx, sm, satisfied, lit1, lit2, lit3
    if s.kind == KIND_UBQP:
        for e in range(s.m0):
            u = s.i0[e]
            v = s.i1[e]
            if x[u] != 0 and x[v] != 0:
                val += (<double>x[u]) * (<double>x[v]) * s.d0[e]
        return val
    elif s.kind == KIND_ISING:
        for e in range(s.m0):
            u = s.i0[e]
            v = s.i1[e]
            if x[u] == x[v]:
                val += s.d0[e]
            else:
                val -= s.d0[e]
        return -val
    elif s.kind == KIND_NK:
        for i in range(s.m0):
            f_len = s.i2[i]
            f_off = s.i1[i]
            t_off = s.i3[i]
            idx = 0
            mult = 1
            for j in range(f_len - 1, -1, -1):
                var_idx = s.i0[f_off + j]
                idx += x[var_idx] * mult
                mult *= s.i4[var_idx]
            val += s.d0[t_off + idx]
        return val
    elif s.kind == KIND_DECEPTIVE3:
        for i in range(0, s.n_vars, 3):
            sm = x[i] + x[i + 1] + x[i + 2]
            if sm == 3:
                val += 1.0
            elif sm == 1:
                val += 0.8
            elif sm == 2:
                val += 0.0
            else:
                val += 0.9
        return val
    else:  # KIND_SAT: i0..i5 = v1, v2, v3, n1, n2, n3
        satisfied = 0
        for e in range(s.m0):
            lit1 = x[s.i0[e]] if s.i3[e] == 1 else (1 - x[s.i0[e]])
            lit2 = x[s.i1[e]] if s.i4[e] == 1 else (1 - x[s.i1[e]])
            lit3 = x[s.i2[e]] if s.i5[e] == 1 else (1 - x[s.i2[e]])
            if lit1 != 0 or lit2 != 0 or lit3 != 0:
                satisfied += 1
        return <double>satisfied


_FUSED_KINDS = {"ubqp": 0, "ising": 1, "nk": 2, "deceptive3": 3, "sat": 4}


def c_fused_descent(
    int kind,
    tuple arrays,
    cnp.ndarray x,
    double fx,
    cnp.ndarray cardinality,
    int64_t budget_eval,
    int64_t budget_tracker,
    int mode,
    uint64_t seed
):
    """Whole local-search run inside C.

    ``kind``: 0 UBQP, 1 Ising, 2 NK, 3 deceptive3, 4 MAX-SAT; ``arrays`` holds the arrays of the
    compiled objective (UBQP/Ising: ``edge_i, edge_j, weights``; NK: ``factor_flat, factor_offsets,
    factor_lengths, tables_flat, table_offsets, cardinality``; deceptive3: ``()``; SAT:
    ``v1, v2, v3, n1, n2, n3``).  ``mode``: 0 best-improvement (steepest), 1 first-improvement,
    2 random-mutation hill climbing.  ``budget_eval`` is the per-solution budget (the search
    stops quietly when it is spent), ``budget_tracker`` the global one (when it is spent at an
    evaluation attempt the result code is 2 and the caller must raise ``BudgetExhausted``).

    Returns ``(x, f, used, code, seen_x, seen_f, seen_eval)``: the final solution and fitness, the
    evaluations consumed, the result code, and the best point *evaluated* (not necessarily
    accepted) with the 1-based evaluation index at which it was seen (``seen_f = -inf`` if none).
    """
    cdef cnp.ndarray best_x = np.ascontiguousarray(x, dtype=np.int64).copy()
    cdef cnp.ndarray cand_x = best_x.copy()
    cdef cnp.ndarray seen_x = best_x.copy()
    cdef int64_t[::1] bv = best_x
    cdef int64_t[::1] cv = cand_x
    cdef int64_t[::1] sv = seen_x
    cdef const int64_t[::1] card = np.ascontiguousarray(cardinality, dtype=np.int64)
    cdef int64_t n = bv.shape[0]
    if card.shape[0] != n:
        raise ValueError(f"cardinality length ({card.shape[0]}) != x length ({n})")
    if mode not in (0, 1, 2):
        raise ValueError(f"unknown fused descent mode {mode}")

    # keep the arrays alive and take raw views
    cdef ObjSpec spec
    cdef const int64_t[::1] a0, a1, a2, a3, a4, a5
    cdef const double[::1] dd
    cdef int64_t idx_chk
    spec.kind = kind
    spec.n_vars = n
    spec.i0 = spec.i1 = spec.i2 = spec.i3 = spec.i4 = spec.i5 = NULL
    spec.d0 = NULL
    spec.m0 = 0
    if kind == KIND_UBQP or kind == KIND_ISING:
        a0 = np.ascontiguousarray(arrays[0], dtype=np.int64)
        a1 = np.ascontiguousarray(arrays[1], dtype=np.int64)
        dd = np.ascontiguousarray(arrays[2], dtype=np.float64)
        spec.m0 = a0.shape[0]
        if a1.shape[0] != spec.m0 or dd.shape[0] != spec.m0:
            raise ValueError("mismatched edge array lengths in fused spec")
        if spec.m0 > 0:
            for idx_chk in range(spec.m0):
                if a0[idx_chk] < 0 or a0[idx_chk] >= n or a1[idx_chk] < 0 or a1[idx_chk] >= n:
                    raise ValueError("edge variable index out of bounds for x")
            spec.i0 = &a0[0]; spec.i1 = &a1[0]; spec.d0 = &dd[0]
    elif kind == KIND_NK:
        a0 = np.ascontiguousarray(arrays[0], dtype=np.int64)    # factor_flat
        a1 = np.ascontiguousarray(arrays[1], dtype=np.int64)    # factor_offsets
        a2 = np.ascontiguousarray(arrays[2], dtype=np.int64)    # factor_lengths
        dd = np.ascontiguousarray(arrays[3], dtype=np.float64)  # tables_flat
        a3 = np.ascontiguousarray(arrays[4], dtype=np.int64)    # table_offsets
        a4 = np.ascontiguousarray(arrays[5], dtype=np.int64)    # cardinality
        spec.m0 = a1.shape[0]
        if a2.shape[0] != spec.m0 or a3.shape[0] != spec.m0 or a4.shape[0] < n:
            raise ValueError("mismatched NK array lengths in fused spec")
        for idx_chk in range(n):
            if card[idx_chk] > a4[idx_chk]:
                raise ValueError("search cardinality exceeds NK landscape cardinality")
        for idx_chk in range(a0.shape[0]):
            if a0[idx_chk] < 0 or a0[idx_chk] >= n:
                raise ValueError("NK factor variable index out of bounds for x")
        if spec.m0 > 0:
            spec.i0 = &a0[0] if a0.shape[0] > 0 else NULL
            spec.i1 = &a1[0]; spec.i2 = &a2[0]; spec.i3 = &a3[0]
            spec.i4 = &a4[0] if a4.shape[0] > 0 else NULL
            spec.d0 = &dd[0] if dd.shape[0] > 0 else NULL
    elif kind == KIND_SAT:
        a0 = np.ascontiguousarray(arrays[0], dtype=np.int64)
        a1 = np.ascontiguousarray(arrays[1], dtype=np.int64)
        a2 = np.ascontiguousarray(arrays[2], dtype=np.int64)
        a3 = np.ascontiguousarray(arrays[3], dtype=np.int64)
        a4 = np.ascontiguousarray(arrays[4], dtype=np.int64)
        a5 = np.ascontiguousarray(arrays[5], dtype=np.int64)
        spec.m0 = a0.shape[0]
        if (a1.shape[0] != spec.m0 or a2.shape[0] != spec.m0 or a3.shape[0] != spec.m0
                or a4.shape[0] != spec.m0 or a5.shape[0] != spec.m0):
            raise ValueError("mismatched SAT clause array lengths in fused spec")
        if spec.m0 > 0:
            for idx_chk in range(spec.m0):
                if (a0[idx_chk] < 0 or a0[idx_chk] >= n or a1[idx_chk] < 0 or a1[idx_chk] >= n
                        or a2[idx_chk] < 0 or a2[idx_chk] >= n):
                    raise ValueError("SAT clause variable index out of bounds for x")
            spec.i0 = &a0[0]; spec.i1 = &a1[0]; spec.i2 = &a2[0]
            spec.i3 = &a3[0]; spec.i4 = &a4[0]; spec.i5 = &a5[0]
    elif kind == KIND_DECEPTIVE3:
        if n % 3 != 0:
            raise ValueError(f"Deceptive3 requires vector length to be multiple of 3, got {n}")
    else:
        raise ValueError("unknown fused objective kind")

    cdef int64_t* perm = <int64_t*>malloc((n + 1) * sizeof(int64_t))
    cdef int64_t max_moves = 0
    cdef int64_t vv
    for vv in range(n):
        max_moves += card[vv] - 1 if card[vv] > 1 else 0
    cdef int64_t* mv_var = <int64_t*>malloc((max_moves + 1) * sizeof(int64_t))
    cdef int64_t* mv_val = <int64_t*>malloc((max_moves + 1) * sizeof(int64_t))
    cdef int64_t* mv_ord = <int64_t*>malloc((max_moves + 1) * sizeof(int64_t))
    if perm == NULL or mv_var == NULL or mv_val == NULL or mv_ord == NULL:
        if perm != NULL: free(perm)
        if mv_var != NULL: free(mv_var)
        if mv_val != NULL: free(mv_val)
        if mv_ord != NULL: free(mv_ord)
        raise MemoryError("fused descent buffers")

    cdef uint64_t rng = seed
    cdef double best_f = fx
    cdef double move_f, f
    cdef double seen_f = -INFINITY
    cdef int64_t seen_eval = 0
    cdef int64_t used = 0
    cdef int64_t left_e = budget_eval
    cdef int64_t left_t = budget_tracker
    cdef int code = 0
    cdef int64_t i, j, k, var, val, old_val, move_var, move_val, n_moves, tmp, mi
    cdef int improved, stop

    with nogil:
        if mode == 0:                                    # ---- steepest ascent (DHC)
            while left_e > 0 and code == 0:
                for i in range(n):
                    perm[i] = i
                for i in range(n - 1, 0, -1):
                    j = _rand_int(&rng, 0, i + 1)
                    tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp
                move_var = -1
                move_val = -1
                move_f = best_f
                stop = 0
                for k in range(n):
                    var = perm[k]
                    old_val = cv[var]
                    for val in range(card[var]):
                        if val == old_val:
                            continue
                        if left_e <= 0:
                            stop = 1
                            break
                        if left_t <= 0:
                            code = 2
                            stop = 1
                            break
                        cv[var] = val
                        f = _fused_eval(&spec, &cv[0])
                        cv[var] = old_val
                        used += 1
                        left_e -= 1
                        left_t -= 1
                        if seen_eval == 0 or f > seen_f:
                            seen_f = f
                            seen_eval = used
                            for mi in range(n):
                                sv[mi] = cv[mi]
                            sv[var] = val
                        if f > move_f:
                            move_f = f
                            move_var = var
                            move_val = val
                    if stop:
                        break
                if move_var >= 0 and move_f > best_f:
                    bv[move_var] = move_val
                    cv[move_var] = move_val
                    best_f = move_f
                else:
                    break
        elif mode == 1:                                  # ---- first improvement (FIHC)
            while left_e > 0 and code == 0:
                n_moves = 0
                for var in range(n):
                    for val in range(card[var]):
                        if val != bv[var]:
                            mv_var[n_moves] = var
                            mv_val[n_moves] = val
                            n_moves += 1
                if n_moves == 0:
                    break
                for i in range(n_moves):
                    mv_ord[i] = i
                for i in range(n_moves - 1, 0, -1):
                    j = _rand_int(&rng, 0, i + 1)
                    tmp = mv_ord[i]; mv_ord[i] = mv_ord[j]; mv_ord[j] = tmp
                improved = 0
                for i in range(n_moves):
                    if left_e <= 0:
                        break
                    if left_t <= 0:
                        code = 2
                        break
                    var = mv_var[mv_ord[i]]
                    val = mv_val[mv_ord[i]]
                    old_val = cv[var]
                    cv[var] = val
                    f = _fused_eval(&spec, &cv[0])
                    used += 1
                    left_e -= 1
                    left_t -= 1
                    if seen_eval == 0 or f > seen_f:
                        seen_f = f
                        seen_eval = used
                        for mi in range(n):
                            sv[mi] = cv[mi]
                    if f > best_f:
                        bv[var] = val
                        best_f = f
                        improved = 1
                        break
                    cv[var] = old_val
                if not improved:
                    break
        else:                                            # ---- random-mutation hill climbing
            n_moves = 0
            for var in range(n):
                if card[var] > 1:
                    n_moves += 1
            while left_e > 0 and code == 0 and n_moves > 0:
                if left_t <= 0:
                    code = 2
                    break
                var = _rand_int(&rng, 0, n)
                if card[var] > 1:
                    old_val = bv[var]
                    val = (old_val + _rand_int(&rng, 1, card[var])) % card[var]
                    bv[var] = val
                    f = _fused_eval(&spec, &bv[0])
                    used += 1
                    left_e -= 1
                    left_t -= 1
                    if seen_eval == 0 or f > seen_f:
                        seen_f = f
                        seen_eval = used
                        for mi in range(n):
                            sv[mi] = bv[mi]
                    if f >= best_f:
                        best_f = f
                    else:
                        bv[var] = old_val

    free(perm)
    free(mv_var)
    free(mv_val)
    free(mv_ord)
    return best_x, best_f, used, code, seen_x, seen_f, seen_eval
