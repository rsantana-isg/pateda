# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: initializedcheck=False
"""
Accelerated k-tree scaffold building and Chow-Liu maximum spanning tree learning.
"""

from itertools import combinations
cimport cython
cimport numpy as cnp
import numpy as np
from libc.stdint cimport int64_t
from libc.stdlib cimport malloc, free


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline void _insertion_sort(int64_t* arr, int64_t n) noexcept nogil:
    cdef int64_t i, j, key
    for i in range(1, n):
        key = arr[i]
        j = i - 1
        while j >= 0 and arr[j] > key:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key


@cython.boundscheck(False)
@cython.wraparound(False)
def c_build_mi_ktree(const double[:, ::1] mi, int64_t k_in):
    """
    Cython acceleration of build_mi_ktree.

    Builds an MI-guided k-tree scaffold: introduces variables high-MI-degree
    first, and attaches each new variable to the existing k-clique with which
    it shares the most mutual information.

    Parameters
    ----------
    mi : 2D float64 array of pairwise mutual information (n, n)
    k_in : Treewidth / clique size parameter

    Returns
    -------
    ktree : 2D int64 adjacency matrix (n, n)
    order : 1D int64 array of introduction order
    candidate_parents : dict mapping int -> list of parent indices
    """
    cdef int64_t n = mi.shape[0]
    cdef int64_t k = max(<int64_t>1, min(k_in, n - 1))

    # Compute row sums (excluding diagonal)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] row_sums = np.zeros(n, dtype=np.float64)
    cdef double[::1] row_sums_view = row_sums
    cdef int64_t i, j, a, b, u, x, p, q, pos, c_idx
    cdef double s

    with nogil:
        for i in range(n):
            s = 0.0
            for j in range(n):
                if i != j:
                    s += mi[i, j]
            row_sums_view[i] = s

    # Sort descending by MI degree
    cdef cnp.ndarray[cnp.int64_t, ndim=1] order = np.argsort(row_sums)[::-1].astype(np.int64)
    cdef const int64_t[::1] order_view = order

    cdef cnp.ndarray[cnp.int64_t, ndim=2] ktree = np.zeros((n, n), dtype=np.int64)
    cdef int64_t[:, ::1] ktree_view = ktree

    cdef dict candidate_parents = {int(v): [] for v in range(n)}
    cdef int64_t n_init = min(k + 1, n)
    cdef list init = [int(order_view[j]) for j in range(n_init)]

    for a in range(n_init):
        for b in range(a):
            ktree_view[init[a], init[b]] = 1
            ktree_view[init[b], init[a]] = 1
        candidate_parents[init[a]] = init[:a]

    cdef list init_cliques = []
    if n_init >= k and k > 0:
        init_cliques = [tuple(sorted(c)) for c in combinations(init, k)]

    cdef int64_t num_init_cliques = len(init_cliques)
    cdef int64_t max_total_cliques = num_init_cliques + (n - n_init + 2) * k + 10
    cdef int64_t* cliques_buf = <int64_t*>malloc(max_total_cliques * k * sizeof(int64_t))
    if cliques_buf == NULL:
        raise MemoryError("Failed to allocate k-tree cliques buffer")

    cdef int64_t num_cliques = 0
    cdef tuple c_tup
    for c_idx in range(num_init_cliques):
        c_tup = init_cliques[c_idx]
        for p in range(k):
            cliques_buf[num_cliques * k + p] = <int64_t>c_tup[p]
        num_cliques += 1

    cdef double best_w, w
    cdef int64_t best_c_idx
    cdef const int64_t* c_ptr
    cdef int64_t* new_c
    cdef list parents

    try:
        for j in range(n_init, n):
            u = order_view[j]
            if num_cliques > 0:
                best_w = -1e300
                best_c_idx = 0
                with nogil:
                    for c_idx in range(num_cliques):
                        w = 0.0
                        c_ptr = &cliques_buf[c_idx * k]
                        for p in range(k):
                            w += mi[u, c_ptr[p]]
                        if w > best_w:
                            best_w = w
                            best_c_idx = c_idx

                parents = [cliques_buf[best_c_idx * k + p] for p in range(k)]
            else:
                parents = init[:k]

            candidate_parents[int(u)] = parents

            # Update ktree adjacency
            for p in range(len(parents)):
                x = parents[p]
                ktree_view[u, x] = 1
                ktree_view[x, u] = 1

            # Form k new cliques by replacing each element of parents with u
            if num_cliques > 0:
                for p in range(k):
                    new_c = &cliques_buf[num_cliques * k]
                    pos = 0
                    for q in range(k):
                        if q != p:
                            new_c[pos] = parents[q]
                            pos += 1
                    new_c[k - 1] = u
                    _insertion_sort(new_c, k)
                    num_cliques += 1

    finally:
        free(cliques_buf)

    return ktree, order, candidate_parents


@cython.boundscheck(False)
@cython.wraparound(False)
def c_create_tree_structure(
    const double[:, ::1] mi_matrix,
    const int64_t[::1] shuffle,
    double mi_threshold
):
    """
    Accelerated Prim's Chow-Liu maximum spanning tree structure learning.

    Parameters
    ----------
    mi_matrix : 2D float64 array of symmetric mutual information values
    shuffle : 1D int64 array permutation to break ties fairly
    mi_threshold : Minimum mutual information threshold for edges

    Returns
    -------
    cliques : 2D int64 array of shape (n_vars, 4)
    """
    cdef int64_t n_vars = mi_matrix.shape[0]
    cdef cnp.ndarray[cnp.int64_t, ndim=2] cliques = np.zeros((n_vars, 4), dtype=np.int64)
    cdef int64_t[:, ::1] cliques_view = cliques

    cdef cnp.ndarray[cnp.int64_t, ndim=1] tree = np.arange(n_vars, dtype=np.int64)
    cdef int64_t[::1] tree_view = tree

    cdef cnp.ndarray[cnp.int64_t, ndim=1] order_idx = np.empty(n_vars, dtype=np.int64)
    cdef int64_t[::1] order_idx_view = order_idx

    cdef int64_t i, j, root = 0
    cdef double max_val, mi_val
    cdef int64_t max_son_idx, max_father_idx, pos, t
    # O(n^2) Prim.  Same result (including tie-breaking) as the former O(n^3)
    # scan over (shuffled child, shuffled parent) pairs with strict ">":
    #  * child: first node in shuffle order with the best connection to the tree,
    #  * parent: among equal connections, the one earliest in shuffle order.
    cdef cnp.ndarray[cnp.int64_t, ndim=1] rank_arr = np.empty(n_vars, dtype=np.int64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] best_val_arr = np.empty(n_vars, dtype=np.float64)
    cdef cnp.ndarray[cnp.int64_t, ndim=1] best_par_arr = np.empty(n_vars, dtype=np.int64)
    cdef int64_t[::1] rank = rank_arr
    cdef double[::1] best_val = best_val_arr
    cdef int64_t[::1] best_par = best_par_arr
    cdef double neg_inf = -1e300

    # Find root with maximum MI
    max_val = -1e300
    with nogil:
        for i in range(n_vars):
            for j in range(n_vars):
                if mi_matrix[i, j] > max_val:
                    max_val = mi_matrix[i, j]
                    root = i

        for i in range(n_vars):
            rank[shuffle[i]] = i

        cliques_view[:, 1] = 1
        cliques_view[root, 0] = 0
        cliques_view[root, 1] = 1
        cliques_view[root, 2] = root
        cliques_view[root, 3] = 0
        tree_view[root] = -1
        order_idx_view[0] = root

        for j in range(n_vars):
            best_val[j] = mi_matrix[j, root]
            best_par[j] = root
        best_val[root] = neg_inf

        for i in range(n_vars - 1):
            max_val = -1e301
            max_son_idx = -1
            for pos in range(n_vars):
                j = shuffle[pos]
                if best_val[j] > max_val:
                    max_val = best_val[j]
                    max_son_idx = j
            max_father_idx = best_par[max_son_idx]

            order_idx_view[i + 1] = max_son_idx

            if max_val > mi_threshold:
                cliques_view[max_son_idx, 0] = 1
                cliques_view[max_son_idx, 1] = 1
                cliques_view[max_son_idx, 2] = max_father_idx
                cliques_view[max_son_idx, 3] = max_son_idx
                tree_view[max_son_idx] = max_father_idx
            else:
                cliques_view[max_son_idx, 0] = 0
                cliques_view[max_son_idx, 1] = 1
                cliques_view[max_son_idx, 2] = max_son_idx
                cliques_view[max_son_idx, 3] = 0
                tree_view[max_son_idx] = -1

            t = max_son_idx
            best_val[t] = neg_inf          # now in the tree
            for j in range(n_vars):
                if best_val[j] <= neg_inf:
                    continue              # already in the tree (includes t)
                mi_val = mi_matrix[j, t]
                if mi_val > best_val[j] or (mi_val == best_val[j] and rank[t] < rank[best_par[j]]):
                    best_val[j] = mi_val
                    best_par[j] = t

    return cliques[order_idx, :]
