"""Knowledge-extraction extensions (Phase 2 / roadmap §7).

* :func:`edge_weight_matrix` -- weighted interaction networks from a population: pairwise
  mutual information, Kendall's ``|tau|``, or CPD strength (conditional mutual information of a
  child with one parent given its other parents, for a given DAG).
* :func:`directed_modularity`, :func:`newman_spectral_communities` -- directed modularity and
  spectral community detection of Leicht & Newman (2008).
* :func:`clique_percolation_communities` -- overlapping communities (Palla et al., 2005).
* :func:`tail_dependence_matrix`, :func:`vine_tail_dependence` -- empirical and parametric
  copula tail-dependence summaries.
* :func:`select_edges_to_show`, :func:`extract_substructures`, :func:`view_pc_struct`,
  :func:`plot_pc_struct` -- the MATEDA-2.0 ``ViewPCStruct`` parallel-coordinate view of the
  generations at which the most frequent edges are learned.

References
----------
E. A. Leicht and M. E. J. Newman.  Community structure in directed networks.  Phys. Rev. Lett.
100, 118703, 2008.
G. Palla, I. Derenyi, I. Farkas, T. Vicsek.  Uncovering the overlapping community structure of
complex networks in nature and society.  Nature 435:814-818, 2005.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Weighted interaction networks
# --------------------------------------------------------------------------- #
def _entropy_bits(counts: np.ndarray) -> float:
    c = counts[counts > 0].astype(float)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def _joint_labels(cols: np.ndarray) -> np.ndarray:
    """Integer label of every row of ``cols`` (n_samples, k); k == 0 gives a single label."""
    if cols.shape[1] == 0:
        return np.zeros(cols.shape[0], dtype=np.int64)
    return np.unique(cols, axis=0, return_inverse=True)[1].ravel().astype(np.int64)


def _cond_mi_bits(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Plug-in conditional mutual information I(X; Y | Z) in bits (``z``: (n, k) conditioning columns)."""
    zl = _joint_labels(z)

    def H(*labels):
        lab = np.zeros(x.shape[0], dtype=np.int64)
        for l in labels:
            lab = lab * (int(l.max()) + 1) + l
        return _entropy_bits(np.bincount(np.unique(lab, return_inverse=True)[1]))
    xl = np.unique(x, return_inverse=True)[1].ravel()
    yl = np.unique(y, return_inverse=True)[1].ravel()
    return max(0.0, H(xl, zl) + H(yl, zl) - H(xl, yl, zl) - H(zl))


def edge_weight_matrix(population: np.ndarray, method: str = "mi",
                       adjacency: Optional[np.ndarray] = None) -> np.ndarray:
    """Weighted interaction matrix of a (discrete or continuous) population.

    Parameters
    ----------
    population : (m, n) array
    method : {"mi", "kendall", "cpd"}
        ``"mi"``: pairwise mutual information in bits (symmetric, discrete data);
        ``"kendall"``: ``|tau|`` of Kendall (symmetric, works for continuous data);
        ``"cpd"``: strength of every arc ``p -> c`` of ``adjacency`` as the conditional mutual
        information ``I(c; p | other parents of c)`` in bits (asymmetric, needs ``adjacency``
        with ``adjacency[p, c] = 1``).
    """
    X = np.asarray(population)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("population must be 2-D with at least 2 rows")
    m, n = X.shape
    W = np.zeros((n, n))
    if method == "mi":
        for i in range(n):
            for j in range(i + 1, n):
                W[i, j] = W[j, i] = _cond_mi_bits(X[:, i], X[:, j], np.zeros((m, 0)))
    elif method == "kendall":
        from scipy.stats import kendalltau
        for i in range(n):
            for j in range(i + 1, n):
                t = kendalltau(X[:, i], X[:, j])[0]
                W[i, j] = W[j, i] = 0.0 if not np.isfinite(t) else abs(float(t))
    elif method == "cpd":
        if adjacency is None:
            raise ValueError("method='cpd' needs the DAG adjacency")
        A = np.asarray(adjacency)
        if A.shape != (n, n):
            raise ValueError("adjacency must be (n, n)")
        for c in range(n):
            parents = np.flatnonzero(A[:, c])
            for p in parents:
                others = [q for q in parents if q != p]
                W[p, c] = _cond_mi_bits(X[:, c], X[:, p], X[:, others])
    else:
        raise ValueError("method must be 'mi', 'kendall' or 'cpd'")
    return W


# --------------------------------------------------------------------------- #
# Directed modularity (Leicht & Newman 2008)
# --------------------------------------------------------------------------- #
def _modularity_matrix(A: np.ndarray) -> Tuple[np.ndarray, float]:
    A = np.asarray(A, dtype=float)
    m = A.sum()
    if m == 0:
        return np.zeros_like(A), 0.0
    k_out, k_in = A.sum(axis=1), A.sum(axis=0)
    return A - np.outer(k_out, k_in) / m, m


def directed_modularity(adjacency: np.ndarray, labels: Sequence[int]) -> float:
    """``Q = (1/m) sum_ij [A_ij - k_i^out k_j^in / m] delta(c_i, c_j)`` (weights allowed)."""
    B, m = _modularity_matrix(adjacency)
    lab = np.asarray(labels)
    if lab.shape[0] != B.shape[0]:
        raise ValueError("one label per node is required")
    if m == 0:
        return 0.0
    same = lab[:, None] == lab[None, :]
    return float((B * same).sum() / m)


def _refine_by_vertex_moves(S: np.ndarray, labels: np.ndarray, m: float, tol: float,
                            allow_new: bool) -> np.ndarray:
    """Greedy vertex moving (Newman 2006 fine-tuning): move single nodes to the community that
    increases ``Q`` most until no move helps.  ``S = B + B^T``; the gain of moving ``i`` from
    ``a`` to ``c`` in directed modularity ``Q = (1/m) sum B_ij delta(c_i, c_j)`` is
    ``(sum_{j in c} S_ij - sum_{j in a, j != i} S_ij) / m``."""
    labels = labels.copy()
    n = labels.size
    for _ in range(50 * n):
        improved = False
        for i in range(n):
            comms = np.unique(labels)
            a = labels[i]
            sums = {int(c): float(S[i, (labels == c) & (np.arange(n) != i)].sum()) for c in comms}
            stay = sums[int(a)]
            best_c, best_gain = int(a), 0.0
            for c, v in sums.items():
                gain = (v - stay) / m
                if c != a and gain > best_gain + tol:
                    best_c, best_gain = c, gain
            if allow_new and (0.0 - stay) / m > best_gain + tol:
                best_c, best_gain = int(labels.max()) + 1, (0.0 - stay) / m
            if best_c != a:
                labels[i] = best_c
                improved = True
        if not improved:
            break
    return np.unique(labels, return_inverse=True)[1]


def newman_spectral_communities(adjacency: np.ndarray, tol: float = 1e-9,
                                max_communities: Optional[int] = None,
                                refine: bool = True) -> Tuple[np.ndarray, float]:
    """Recursive spectral bisection that maximises the directed modularity.

    Each group is split by the signs of the leading eigenvector of ``B^(g) + B^(g)^T``
    (``B^(g)`` the generalised modularity matrix of the group) while the split increases ``Q``.
    With ``refine=True`` (default) a greedy vertex-moving pass then fine-tunes the partition,
    which the spectral bisection alone does not guarantee to optimise (not applied when
    ``max_communities`` is given, to respect the cap).  Returns ``(labels, Q)``.
    """
    A = np.asarray(adjacency, dtype=float)
    n = A.shape[0]
    B, m = _modularity_matrix(A)
    labels = np.zeros(n, dtype=int)
    if m == 0 or n < 2:
        return labels, 0.0
    queue = [np.arange(n)]
    n_comm = 1
    finished: List[np.ndarray] = []
    while queue:
        g = queue.pop()
        if g.size < 2 or (max_communities is not None and n_comm >= max_communities):
            finished.append(g)
            continue
        Bg = B[np.ix_(g, g)]
        S = (Bg + Bg.T).copy()
        S[np.diag_indices_from(S)] -= S.sum(axis=1)                 # symmetrised generalised modularity matrix
        w, v = np.linalg.eigh(S)
        if w[-1] <= tol:
            finished.append(g)
            continue
        s = np.where(v[:, -1] >= 0, 1.0, -1.0)
        if np.all(s == s[0]):
            finished.append(g)
            continue
        dq = float(s @ S @ s) / (4.0 * m)
        if dq <= tol:
            finished.append(g)
            continue
        queue += [g[s > 0], g[s < 0]]
        n_comm += 1
    for lab, g in enumerate(finished):
        labels[g] = lab
    if refine and max_communities is None and len(finished) > 1:
        labels = _refine_by_vertex_moves(B + B.T, labels, m, tol, allow_new=False)
    return labels, directed_modularity(A, labels)


# --------------------------------------------------------------------------- #
# Overlapping communities
# --------------------------------------------------------------------------- #
def clique_percolation_communities(adjacency: np.ndarray, k: int = 3) -> List[frozenset]:
    """Overlapping communities by clique percolation (Palla et al. 2005): unions of
    ``k``-cliques that share ``k - 1`` nodes.  The graph is treated as undirected."""
    import networkx as nx
    if k < 2:
        raise ValueError("k must be >= 2")
    A = (np.asarray(adjacency) != 0)
    A = A | A.T
    np.fill_diagonal(A, False)
    G = nx.from_numpy_array(A.astype(int))
    return sorted((frozenset(int(v) for v in c) for c in nx.algorithms.community.k_clique_communities(G, k)),
                  key=lambda s: (-len(s), sorted(s)))


# --------------------------------------------------------------------------- #
# Copula tail dependence
# --------------------------------------------------------------------------- #
def _pseudo_obs(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    n = x.shape[0]
    return np.column_stack([rankdata(x[:, j], method="average") / (n + 1.0) for j in range(x.shape[1])])


def tail_dependence_matrix(population: np.ndarray, q: float = 0.1) -> Dict[str, np.ndarray]:
    """Empirical lower / upper tail-dependence coefficients at level ``q``.

    ``lambda_L(q) = P(U <= q, V <= q) / q`` and ``lambda_U(q) = P(U > 1-q, V > 1-q) / q`` from the
    rank-transformed sample (the limit ``q -> 0`` is the tail-dependence coefficient; a moderate
    ``q`` trades bias for variance).  Returns ``{"lower": (n, n), "upper": (n, n)}``.
    """
    if not 0.0 < q < 0.5:
        raise ValueError("q must be in (0, 0.5)")
    X = np.asarray(population, dtype=float)
    if X.ndim != 2 or X.shape[0] < 10:
        raise ValueError("need a 2-D sample with at least 10 rows")
    U = _pseudo_obs(X)
    lo, hi = U <= q, U > 1.0 - q
    n = X.shape[1]
    lower = (lo.T.astype(float) @ lo.astype(float)) / (X.shape[0] * q)
    upper = (hi.T.astype(float) @ hi.astype(float)) / (X.shape[0] * q)
    np.fill_diagonal(lower, 1.0)
    np.fill_diagonal(upper, 1.0)
    return {"lower": np.clip(lower, 0, 1), "upper": np.clip(upper, 0, 1)}


def _pair_tail_dependence(family: str, theta: float, rotation: int) -> Tuple[float, float]:
    """Parametric ``(lambda_L, lambda_U)`` of a rotation-0/180 pair copula."""
    lo = up = 0.0
    if family == "clayton" and theta > 0:
        lo = 2.0 ** (-1.0 / theta)
    elif family == "gumbel" and theta >= 1:
        up = 2.0 - 2.0 ** (1.0 / theta)
    if rotation == 180:                                  # survival copula swaps the tails
        lo, up = up, lo
    return float(lo), float(up)


def vine_tail_dependence(model: Any, tree: int = 0) -> List[Dict[str, Any]]:
    """Parametric tail-dependence of the pair copulas of one tree of a NumPy C-vine.

    ``tree=0`` couples the root with every other variable *unconditionally*, hence its
    coefficients are the interpretable pairwise ones; deeper trees are conditional.  Gaussian and
    Frank copulas are tail independent.  Models fitted with ``pyvinecopulib`` are not supported
    here: use :func:`tail_dependence_matrix` on a sample drawn from them.
    """
    from pateda.learning.numpy_vine import NumpyVinecop
    params = getattr(model, "parameters", model)
    if isinstance(params, dict):
        vine = params.get("vine_model", params.get("vine"))
    else:
        vine = params
    if not isinstance(vine, NumpyVinecop):
        raise NotImplementedError("vine_tail_dependence supports NumpyVinecop models; for other vines "
                                  "use tail_dependence_matrix on a sample")
    if not 0 <= tree < len(vine.pairs):
        raise ValueError(f"tree must be in [0, {len(vine.pairs) - 1}]")
    root = vine.order[tree]
    truncated = vine.trunc_level is not None and tree >= vine.trunc_level
    out = []
    for var, pc in vine.pairs[tree].items():
        if truncated:
            out.append({"root": int(root), "variable": int(var), "family": "indep",
                        "lower": 0.0, "upper": 0.0})
        else:
            lo, up = _pair_tail_dependence(pc.family, pc.theta, pc.rotation)
            out.append({"root": int(root), "variable": int(var), "family": pc.family,
                        "lower": lo, "upper": up})
    return sorted(out, key=lambda d: d["variable"])


# --------------------------------------------------------------------------- #
# ViewPCStruct: parallel coordinates of edge-learning generations
# --------------------------------------------------------------------------- #
def _as_adjacency(obj) -> np.ndarray:
    from pateda.knowledge_extraction.network_measures import model_to_adjacency
    a = np.asarray(obj)
    if a.ndim == 2 and a.shape[0] == a.shape[1]:
        return (a != 0).astype(int)
    return model_to_adjacency(obj)[0]


def _edge_set(adj: np.ndarray, directed: bool) -> set:
    A = (adj != 0)
    if not directed:
        A = np.triu(A | A.T, 1)
    else:
        A = A.copy()
        np.fill_diagonal(A, False)
    return {(int(i), int(j)) for i, j in zip(*np.nonzero(A))}


def select_edges_to_show(run_structures: Sequence[Sequence[Any]], min_count: int = 1,
                         directed: bool = False) -> List[Tuple[int, int]]:
    """Edges appearing in at least ``min_count`` of the learned structures (all runs and
    generations), sorted by decreasing frequency (MATEDA ``SelectEdgesToShow``)."""
    counts: Dict[Tuple[int, int], int] = {}
    for run in run_structures:
        for st in run:
            for e in _edge_set(_as_adjacency(st), directed):
                counts[e] = counts.get(e, 0) + 1
    return [e for e, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if c >= min_count]


def extract_substructures(run_structures: Sequence[Sequence[Any]], edges: Sequence[Tuple[int, int]],
                          min_edges: int = 1, directed: bool = False) -> Dict[str, np.ndarray]:
    """Per-structure vectors over ``edges`` holding the generation at which the edge is present
    (NaN if absent); structures with fewer than ``min_edges`` of the edges are dropped
    (MATEDA ``ExtractSubstructures``)."""
    canon_edges = [
        (min(int(u), int(v)), max(int(u), int(v))) if not directed else (int(u), int(v))
        for u, v in edges
    ]
    index = {e: k for k, e in enumerate(canon_edges)}
    rows, gens, runs = [], [], []
    for r, run in enumerate(run_structures):
        for g, st in enumerate(run):
            present = [e for e in _edge_set(_as_adjacency(st), directed) if e in index]
            if len(present) >= max(1, min_edges):
                v = np.full(len(edges), np.nan)
                for e in present:
                    v[index[e]] = g
                rows.append(v); gens.append(g); runs.append(r)
    return {"vectors": np.array(rows).reshape(len(rows), len(edges)),
            "generations": np.array(gens, dtype=int), "runs": np.array(runs, dtype=int)}


def view_pc_struct(run_structures: Sequence[Sequence[Any]], min_count: int = 2, min_edges: int = 1,
                   ordering: str = "none", distance: str = "correlation", directed: bool = False,
                   edges: Optional[Sequence[Tuple[int, int]]] = None, seed: int = 0) -> Dict[str, Any]:
    """Data of the ``ViewPCStruct`` parallel-coordinate visualisation.

    Parameters
    ----------
    run_structures : list (runs) of lists (generations) of adjacency matrices or pateda models
    min_count : edges must appear in at least this many structures to be shown (ignored if ``edges``)
    min_edges : structures need at least this many of the selected edges to be shown
    ordering : ``"none"`` | ``"random"`` | ``"cluster"`` (hierarchical clustering of the edges by
        their appearance pattern, with ``distance`` any ``scipy.spatial.distance.pdist`` metric)
    edges : explicit edge list overriding the frequency-based selection

    Returns a dict with the ordered ``edges``, the matrix ``vectors`` (structures x edges, the
    generation at which each edge appears, NaN otherwise), ``generations``, ``runs`` and ``order``.
    """
    sel = list(edges) if edges is not None else select_edges_to_show(run_structures, min_count, directed)
    if not sel:
        raise ValueError("no edges were selected; reduce min_count")
    sub = extract_substructures(run_structures, sel, min_edges, directed)
    vec = sub["vectors"]
    k = len(sel)
    order = np.arange(k)
    if ordering == "random":
        order = np.random.default_rng(seed).permutation(k)
    elif ordering == "cluster" and k > 2 and vec.shape[0] > 1:
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import pdist
        pres = (~np.isnan(vec)).astype(float).T
        d = np.nan_to_num(pdist(pres, metric=distance), nan=1.0)
        order = leaves_list(linkage(d, method="average"))
    elif ordering not in ("none", "random", "cluster"):
        raise ValueError("ordering must be 'none', 'random' or 'cluster'")
    return {"edges": [sel[i] for i in order], "vectors": vec[:, order], "generations": sub["generations"],
            "runs": sub["runs"], "order": order}


def plot_pc_struct(result: Dict[str, Any], ax=None, fontsize: int = 18, save_path: Optional[str] = None,
                   cmap: str = "viridis"):
    """Parallel-coordinate plot of :func:`view_pc_struct`: x = edges, y = generation at which an
    edge was learned; a line joins the edges present in the same structure.  No title (put it in
    the caption)."""
    import matplotlib.pyplot as plt
    vec = result["vectors"]
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(max(6, 0.5 * vec.shape[1] + 3), 5))
    else:
        fig = ax.figure
    colors = plt.get_cmap(cmap)(np.linspace(0, 1, max(vec.shape[0], 2)))
    x = np.arange(vec.shape[1])
    for r in range(vec.shape[0]):
        ok = ~np.isnan(vec[r])
        ax.plot(x[ok], vec[r, ok], "-o", color=colors[r], alpha=0.5, lw=1.2, ms=4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i}-{j}" for i, j in result["edges"]], rotation=90, fontsize=fontsize - 4)
    ax.set_xlabel("edge", fontsize=fontsize)
    ax.set_ylabel("generation", fontsize=fontsize)
    ax.tick_params(axis="y", labelsize=fontsize - 2)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig, ax
