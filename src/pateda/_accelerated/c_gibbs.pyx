# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True, language_level=3
"""
Accelerated Gibbs sampling routines for Markov Network and MOA models.
Supports systematic scans, randomized sweeps, and chromatic block sampling with OpenMP multi-threading.
"""
from libc.stdlib cimport malloc, free
from libc.stdint cimport int64_t, uint64_t
from libc.math cimport log, exp
from cython.parallel import prange
cimport numpy as cnp
from pateda._accelerated._threads import resolve_num_threads as _resolve_num_threads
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


cdef inline void c_shuffle(
    int64_t* arr,
    int64_t n,
    SplitMix64* rng
) noexcept nogil:
    cdef int64_t i, j, tmp
    for i in range(n - 1, 0, -1):
        j = sm64_bounded(rng, i + 1)
        tmp = arr[i]
        arr[i] = arr[j]
        arr[j] = tmp


cdef struct VarModel:
    int64_t n_nb
    int64_t* nb
    int64_t* acc_nb
    int64_t card
    int64_t n_configs
    const double* table
    int is_1d


cdef void _c_gibbs_sample_chain(
    int64_t s,
    int64_t* pop_row,
    int64_t n_vars,
    int64_t n_iterations,
    int64_t max_card,
    const VarModel* models,
    double temperature,
    int order_mode,
    const int64_t* sweep_orders,
    int64_t n_colors,
    const int64_t* color_offsets,
    const int64_t* color_vars,
    uint64_t seed
) noexcept nogil:
    """Run one independent Gibbs MCMC chain across all iterations in pure C."""
    cdef SplitMix64 rng
    sm64_seed(&rng, seed)

    cdef double* cdf_buf = <double*>malloc(max_card * sizeof(double))
    if cdf_buf == NULL:
        return

    cdef int64_t i, it, c, k, v, card_v, n_nb, chosen, x
    cdef int64_t idx
    cdef const double* row_ptr
    cdef double sum_w, cum, u, w, inv_T
    cdef const int64_t* it_order

    if temperature != 1.0:
        inv_T = 1.0 / temperature

    for it in range(n_iterations):
        if order_mode == 2:
            # Chromatic sweep
            for c in range(n_colors):
                for k in range(color_offsets[c], color_offsets[c + 1]):
                    v = color_vars[k]
                    card_v = models[v].card
                    n_nb = models[v].n_nb

                    if n_nb == 0 or models[v].is_1d != 0:
                        row_ptr = models[v].table
                    else:
                        idx = 0
                        for i in range(n_nb):
                            idx += pop_row[models[v].nb[i]] * models[v].acc_nb[i]
                        row_ptr = models[v].table + idx * card_v

                    if temperature != 1.0:
                        sum_w = 0.0
                        for x in range(card_v):
                            w = row_ptr[x]
                            if w > 1e-15:
                                w = exp(log(w) * inv_T)
                            else:
                                w = 0.0
                            cdf_buf[x] = w
                            sum_w += w
                        if sum_w > 0.0:
                            cum = 0.0
                            for x in range(card_v):
                                cum += cdf_buf[x] / sum_w
                                cdf_buf[x] = cum
                        else:
                            for x in range(card_v):
                                cdf_buf[x] = <double>(x + 1) / <double>card_v
                        cdf_buf[card_v - 1] = 1.0
                    else:
                        sum_w = 0.0
                        for x in range(card_v):
                            sum_w += row_ptr[x]
                            cdf_buf[x] = sum_w
                        if sum_w > 0.0:
                            for x in range(card_v):
                                cdf_buf[x] /= sum_w
                        else:
                            for x in range(card_v):
                                cdf_buf[x] = <double>(x + 1) / <double>card_v
                        cdf_buf[card_v - 1] = 1.0

                    u = sm64_uniform(&rng)
                    chosen = 0
                    while chosen < card_v - 1 and cdf_buf[chosen] < u:
                        chosen += 1
                    pop_row[v] = chosen

        else:
            # Sweep order from precomputed sweep_orders
            it_order = sweep_orders + it * n_vars
            for i in range(n_vars):
                v = it_order[i]
                card_v = models[v].card
                n_nb = models[v].n_nb

                if n_nb == 0 or models[v].is_1d != 0:
                    row_ptr = models[v].table
                else:
                    idx = 0
                    for k in range(n_nb):
                        idx += pop_row[models[v].nb[k]] * models[v].acc_nb[k]
                    row_ptr = models[v].table + idx * card_v

                if temperature != 1.0:
                    sum_w = 0.0
                    for x in range(card_v):
                        w = row_ptr[x]
                        if w > 1e-15:
                            w = exp(log(w) * inv_T)
                        else:
                            w = 0.0
                        cdf_buf[x] = w
                        sum_w += w
                    if sum_w > 0.0:
                        cum = 0.0
                        for x in range(card_v):
                            cum += cdf_buf[x] / sum_w
                            cdf_buf[x] = cum
                    else:
                        for x in range(card_v):
                            cdf_buf[x] = <double>(x + 1) / <double>card_v
                    cdf_buf[card_v - 1] = 1.0
                else:
                    sum_w = 0.0
                    for x in range(card_v):
                        sum_w += row_ptr[x]
                        cdf_buf[x] = sum_w
                    if sum_w > 0.0:
                        for x in range(card_v):
                            cdf_buf[x] /= sum_w
                    else:
                        for x in range(card_v):
                            cdf_buf[x] = <double>(x + 1) / <double>card_v
                    cdf_buf[card_v - 1] = 1.0

                u = sm64_uniform(&rng)
                chosen = 0
                while chosen < card_v - 1 and cdf_buf[chosen] < u:
                    chosen += 1
                pop_row[v] = chosen

    free(cdf_buf)


def c_gibbs_sample(
    int64_t[:, ::1] initial_pop,
    int64_t n_vars,
    int64_t n_iterations,
    list neighbors_list,
    list tables,
    const int64_t[::1] cardinality,
    double temperature = 1.0,
    int order_mode = 1,
    const int64_t[:, ::1] sweep_orders = None,
    list color_classes = None,
    uint64_t seed = 42,
    int num_threads = 0
) -> cnp.ndarray:
    """
    Accelerated Gibbs sampler for Markov networks across all chains in parallel.

    Parameters
    ----------
    initial_pop : 2D array of initial population configurations (n_samples, n_vars)
    n_vars : Total number of variables
    n_iterations : Number of Gibbs iterations per chain
    neighbors_list : List of neighbor arrays for each variable
    tables : List of conditional/marginal probability tables
    cardinality : 1D array of variable cardinalities
    temperature : Boltzmann sampling temperature (1.0 = standard)
    order_mode : 0 = sequential, 1 = random permutation per iteration, 2 = chromatic
    sweep_orders : 2D array of shape (n_iterations, n_vars) indicating sweep variable order
    color_classes : List of color index arrays (for chromatic mode)
    seed : PRNG seed (uint64)
    num_threads : Number of OpenMP threads (0 = auto)

    Returns
    -------
    pop : Sampled population array of shape (n_samples, n_vars)
    """
    cdef:
        Py_ssize_t n_samples = initial_pop.shape[0]
        cnp.ndarray[cnp.int64_t, ndim=2] pop = np.ascontiguousarray(initial_pop, dtype=np.int64).copy()
        int64_t[:, ::1] pop_view = pop
        VarModel* models = <VarModel*>malloc(n_vars * sizeof(VarModel))
        int64_t max_card = 0
        int64_t v, k, nb_card_k
        int64_t n_colors = 0
        int64_t* color_offsets = NULL
        int64_t* color_vars = NULL
        int64_t* fallback_orders = NULL
        const int64_t* sweep_orders_ptr = NULL
        list contig_tables = []
        object tbl_arr
        cnp.ndarray[cnp.int64_t, ndim=1] nb_arr

        int64_t total_cv = 0
        int64_t curr_off = 0
        VarModel* models_ptr
        const int64_t* color_offsets_ptr
        const int64_t* color_vars_ptr
        Py_ssize_t s

    if models == NULL:
        raise MemoryError("Failed to allocate models array")

    # Determine max_card
    for v in range(n_vars):
        if cardinality[v] > max_card:
            max_card = cardinality[v]

    # Pre-pack models metadata
    for v in range(n_vars):
        models[v].card = cardinality[v]
        nb_arr = np.ascontiguousarray(neighbors_list[v], dtype=np.int64)
        models[v].n_nb = nb_arr.shape[0]

        if models[v].n_nb > 0:
            models[v].nb = <int64_t*>malloc(models[v].n_nb * sizeof(int64_t))
            models[v].acc_nb = <int64_t*>malloc(models[v].n_nb * sizeof(int64_t))
            models[v].n_configs = 1

            for k in range(models[v].n_nb):
                models[v].nb[k] = nb_arr[k]
                nb_card_k = cardinality[nb_arr[k]]
                if k == 0:
                    models[v].acc_nb[k] = 1
                else:
                    models[v].acc_nb[k] = models[v].acc_nb[k - 1] * cardinality[nb_arr[k - 1]]
                models[v].n_configs *= nb_card_k
        else:
            models[v].nb = NULL
            models[v].acc_nb = NULL
            models[v].n_configs = 1

        tbl_arr = np.ascontiguousarray(tables[v], dtype=np.float64)
        contig_tables.append(tbl_arr)
        models[v].table = <const double*>cnp.PyArray_DATA(tbl_arr)
        models[v].is_1d = 1 if tbl_arr.ndim == 1 else 0

    # Prepare chromatic structures if required
    if order_mode == 2 and color_classes is not None and len(color_classes) > 0:
        n_colors = len(color_classes)
        color_offsets = <int64_t*>malloc((n_colors + 1) * sizeof(int64_t))
        total_cv = 0
        for c in range(n_colors):
            total_cv += len(color_classes[c])
        color_vars = <int64_t*>malloc(total_cv * sizeof(int64_t))

        curr_off = 0
        for c in range(n_colors):
            color_offsets[c] = curr_off
            cls_arr = np.ascontiguousarray(color_classes[c], dtype=np.int64)
            for k in range(len(cls_arr)):
                color_vars[curr_off + k] = cls_arr[k]
            curr_off += len(cls_arr)
        color_offsets[n_colors] = curr_off

    # Setup sweep orders
    if order_mode != 2:
        if sweep_orders is not None and sweep_orders.shape[0] >= n_iterations and sweep_orders.shape[1] == n_vars:
            sweep_orders_ptr = &sweep_orders[0, 0]
        else:
            fallback_orders = <int64_t*>malloc(n_iterations * n_vars * sizeof(int64_t))
            for k in range(n_iterations):
                for v in range(n_vars):
                    fallback_orders[k * n_vars + v] = v
            sweep_orders_ptr = fallback_orders

    models_ptr = models
    color_offsets_ptr = color_offsets
    color_vars_ptr = color_vars

    try:
        num_threads = _resolve_num_threads(num_threads)
        with nogil:
            for s in prange(n_samples, schedule='static', num_threads=num_threads):
                _c_gibbs_sample_chain(
                    s,
                    &pop_view[s, 0],
                    n_vars,
                    n_iterations,
                    max_card,
                    models_ptr,
                    temperature,
                    order_mode,
                    sweep_orders_ptr,
                    n_colors,
                    color_offsets_ptr,
                    color_vars_ptr,
                    seed + <uint64_t>s * 0x9e3779b97f4a7c15ULL
                )
    finally:
        for v in range(n_vars):
            if models[v].nb != NULL:
                free(models[v].nb)
            if models[v].acc_nb != NULL:
                free(models[v].acc_nb)
        free(models)
        if color_offsets != NULL:
            free(color_offsets)
        if color_vars != NULL:
            free(color_vars)
        if fallback_orders != NULL:
            free(fallback_orders)

    return pop


# ===========================================================================
# Kikuchi (region-graph) Gibbs sampler: one independent chain per sample
# ===========================================================================

cdef void _kikuchi_chain(
    int64_t* x,
    int64_t n,
    const int64_t* card,
    int64_t max_card,
    const int64_t* reg_off,
    const int64_t* reg_vars,
    const int64_t* reg_acc,
    const int64_t* tab_off,
    const double* log_tab,
    const double* counting,
    const int64_t* vr_off,
    const int64_t* vr_region,
    const int64_t* vr_pos,
    int64_t n_iters,
    bint random_order,
    uint64_t seed
) noexcept nogil:
    cdef int64_t it, a, i, v, k, j, kk, pos, base, off, reg, pick
    cdef double mx, tot, u, acc_p
    cdef SplitMix64 rng
    cdef int64_t* order = <int64_t*>malloc(n * sizeof(int64_t))
    cdef double* logits = <double*>malloc(max_card * sizeof(double))
    if order == NULL or logits == NULL:
        if order != NULL:
            free(order)
        if logits != NULL:
            free(logits)
        return
    sm64_seed(&rng, seed)
    for i in range(n):
        order[i] = i
    for it in range(n_iters):
        if random_order:
            c_shuffle(order, n, &rng)
        for a in range(n):
            i = order[a]
            k = card[i]
            for v in range(k):
                logits[v] = 0.0
            for j in range(vr_off[i], vr_off[i + 1]):
                reg = vr_region[j]
                pos = vr_pos[j]
                off = reg_off[reg]
                base = 0                                   # config index with X_i = 0
                for kk in range(reg_off[reg + 1] - off):
                    if kk != pos:
                        base += x[reg_vars[off + kk]] * reg_acc[off + kk]
                for v in range(k):
                    logits[v] += counting[reg] * log_tab[tab_off[reg] + base + v * reg_acc[off + pos]]
            mx = logits[0]
            for v in range(1, k):
                if logits[v] > mx:
                    mx = logits[v]
            tot = 0.0
            for v in range(k):
                logits[v] = exp(logits[v] - mx)
                tot = tot + logits[v]
            u = sm64_uniform(&rng) * tot
            acc_p = 0.0
            pick = k - 1
            for v in range(k):
                acc_p = acc_p + logits[v]
                if u < acc_p:
                    pick = v
                    break
            x[i] = pick
    free(order)
    free(logits)


def c_kikuchi_gibbs(
    int64_t[:, ::1] pop,
    const int64_t[::1] card,
    const int64_t[::1] reg_off,        # (n_regions + 1) offsets into reg_vars / reg_acc
    const int64_t[::1] reg_vars,       # flattened region variable lists
    const int64_t[::1] reg_acc,        # flattened accumulated cardinalities of every region
    const int64_t[::1] tab_off,        # (n_regions + 1) offsets into log_tab
    const double[::1] log_tab,         # flattened log(table + tiny) of every region
    const double[::1] counting,        # counting numbers c_R
    const int64_t[::1] vr_off,         # (n_vars + 1) offsets into vr_region / vr_pos
    const int64_t[::1] vr_region,      # regions containing each variable
    const int64_t[::1] vr_pos,         # position of the variable inside each of those regions
    int64_t n_iters,
    bint random_order,
    uint64_t seed,
    int num_threads=0
):
    """Gibbs sweeps on a Kikuchi approximation, in place on ``pop`` (``m`` chains, ``n`` variables).

    Every chain is independent (its own SplitMix64 stream and, with ``random_order``, its own
    visiting order per sweep).  The full conditional of ``X_i`` is
    ``softmax_v( sum_{R containing i} c_R * log p_R(x_R with x_i = v) )`` (Santana 2005, Eq. 15),
    evaluated in log space exactly as ``SampleKikuchi``.  Threads: OpenMP over chains.
    """
    cdef int64_t m = pop.shape[0]
    cdef int64_t n = pop.shape[1]
    cdef int64_t s, i
    if card.shape[0] < n:
        raise ValueError(f"cardinality length ({card.shape[0]}) < n_vars ({n})")
    if vr_off.shape[0] < n + 1:
        raise ValueError(f"vr_off length ({vr_off.shape[0]}) < n_vars + 1 ({n + 1})")
    if reg_off.shape[0] != tab_off.shape[0]:
        raise ValueError("reg_off and tab_off must have the same length")
    cdef int64_t max_card = 1
    for i in range(n):
        if card[i] > max_card:
            max_card = card[i]
    num_threads = _resolve_num_threads(num_threads)
    if m == 0 or n == 0 or n_iters <= 0:
        return
    cdef const int64_t* reg_off_p = &reg_off[0] if reg_off.shape[0] > 0 else NULL
    cdef const int64_t* reg_vars_p = &reg_vars[0] if reg_vars.shape[0] > 0 else NULL
    cdef const int64_t* reg_acc_p = &reg_acc[0] if reg_acc.shape[0] > 0 else NULL
    cdef const int64_t* tab_off_p = &tab_off[0] if tab_off.shape[0] > 0 else NULL
    cdef const double* log_tab_p = &log_tab[0] if log_tab.shape[0] > 0 else NULL
    cdef const double* counting_p = &counting[0] if counting.shape[0] > 0 else NULL
    cdef const int64_t* vr_region_p = &vr_region[0] if vr_region.shape[0] > 0 else NULL
    cdef const int64_t* vr_pos_p = &vr_pos[0] if vr_pos.shape[0] > 0 else NULL
    with nogil:
        for s in prange(m, schedule='static', num_threads=num_threads):
            _kikuchi_chain(&pop[s, 0], n, &card[0], max_card, reg_off_p, reg_vars_p, reg_acc_p,
                           tab_off_p, log_tab_p, counting_p, &vr_off[0], vr_region_p, vr_pos_p,
                           n_iters, random_order, seed + 0x9e3779b97f4a7c15ULL * <uint64_t>(s + 1))
