"""Candidate Filtering and Screening for Junction-Tree Scaffold Learning.

This module implements post-selection screening procedures for bounded-treewidth
junction-tree (JT) scaffolds. In standard JT-scaffold learning (e.g. build_mi_ktree),
each variable is forced to connect to k parents or an entire k-clique, causing severe
false-positive edge inflation when the true problem interactions are sparse or modular
(e.g., k=8 on Trap-5, where true cliques have size 5).

The screening methods implemented here evaluate the top-k dependent variables of each
variable x_i (ordered by pairwise MI) and filter out spurious cross-block connections:

1. Random Null-Model Screening (screen_candidates_random):
   - z_{i, 1} (highest MI) is unconditionally retained.
   - For each subsequent candidate z_{i, l} (l >= 2), compares the average group MI of
     C_{l-1} U {z_{i, l}} against r randomly sampled variables from outside the top-k set.
   - z_{i, l} is retained iff its group MI is strictly at the top of the comparison.

2. Statistical G-Test Screening (screen_candidates_gtest):
   - Tests pairwise dependence against the Bonferroni-corrected independence threshold
     theta_G = chi^2_{1, 1 - alpha / C(n, 2)} / (2 * N_eff * ln 2).
   - z_{i, 1} is unconditionally retained; subsequent candidates must exceed theta_G.

3. Minimum-Linkage / Clique-Cohesion Screening (screen_candidates_minlink):
   - Tests candidate cohesion with the whole group using min_{p in C} MI(p, cand)
     against r randomly sampled outside variables.
   - Strongly rejects spurious variables that correlate with x_i but have near-zero
     interaction with other members of the modular block.

Adjacency graphs can be assembled under mutual reciprocity (AND-rule) or union (OR-rule).
"""

from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from scipy import stats


def screen_candidates_random(
    mi: np.ndarray,
    k: int = 8,
    r: int = 4,
    rng: Optional[np.random.Generator] = None,
    l_start: int = 2,
) -> Dict[int, List[int]]:
    """Screen candidate dependent variables using average group MI against random null model.

    Parameters
    ----------
    mi : 2D float array (n, n)
        Pairwise mutual information matrix.
    k : int, default=8
        Number of top MI candidate variables to consider for each variable.
    r : int, default=4
        Number of random non-top-k candidate variables sampled for comparison.
    rng : np.random.Generator, optional
        Random number generator.
    l_start : int, default=2
        1-based index at which screening begins (l_start=2 means z_{i,1} is kept,
        z_{i,2}..z_{i,k} are screened).

    Returns
    -------
    dependent_dict : dict {int: list of int}
        Filtered dependent variables for each variable index i.
    """
    mat = np.asarray(mi, dtype=float).copy()
    np.fill_diagonal(mat, 0.0)
    n = mat.shape[0]
    k_eff = max(1, min(int(k), n - 1))
    r_eff = max(0, min(int(r), n - 1 - k_eff)) if n > k_eff + 1 and int(r) > 0 else 0

    if rng is None:
        rng = np.random.default_rng()

    dependent_dict: Dict[int, List[int]] = {}

    for i in range(n):
        # Sort all variables by MI with x_i descending
        order = np.argsort(mat[i])[::-1]
        top_k = [int(v) for v in order if v != i][:k_eff]

        if not top_k:
            dependent_dict[i] = []
            continue

        top_k_set = set(top_k)
        top_k_set.add(i)
        outside_vars = [v for v in range(n) if v not in top_k_set]

        # z_{i, 1} is unconditionally retained
        kept = [top_k[0]]
        # If l_start > 2, keep variables prior to l_start without filtering
        if l_start > 2:
            kept.extend(top_k[1 : l_start - 1])

        # Track base sum of pairwise MI in cluster C
        # Note: sum over all pairs in C U {v} = sum(pairs in C) + sum_{p in C} MI(p, v)
        # Average is sum / C(size, 2). Since base sum and denominator are identical
        # for candidate and all random alternatives, ranking average group MI is
        # strictly equivalent to ranking sum_{p in C} MI(p, v).
        for l_idx in range(len(kept), len(top_k)):
            cand = top_k[l_idx]
            current_group = [i] + kept

            # MI sum with current group
            cand_group_sum = float(np.sum(mat[cand, current_group]))

            if outside_vars and r_eff > 0:
                sample_size = min(r_eff, len(outside_vars))
                sampled_outside = rng.choice(outside_vars, size=sample_size, replace=False)
                outside_sums = [float(np.sum(mat[out_v, current_group])) for out_v in sampled_outside]
                max_outside = max(outside_sums)

                # Keep iff candidate group MI strictly exceeds all random alternatives
                if cand_group_sum > max_outside:
                    kept.append(cand)
            else:
                # If no outside variables available, retain candidate
                kept.append(cand)

        dependent_dict[i] = kept

    return dependent_dict


def screen_candidates_gtest(
    mi: np.ndarray,
    k: int = 8,
    neff: Optional[float] = None,
    alpha: float = 0.01,
    l_start: int = 2,
) -> Dict[int, List[int]]:
    """Screen candidate dependent variables using Bonferroni-corrected G-test threshold.

    Parameters
    ----------
    mi : 2D float array (n, n)
        Pairwise mutual information matrix.
    k : int, default=8
        Number of top MI candidate variables to consider for each variable.
    neff : float, optional
        Effective sample size. If None, defaults to 100.0.
    alpha : float, default=0.01
        Significance level before Bonferroni correction over n*(n-1)/2 pairs.
    l_start : int, default=2
        1-based index at which screening begins (z_{i,1} is unconditionally kept).

    Returns
    -------
    dependent_dict : dict {int: list of int}
        Filtered dependent variables for each variable index i.
    """
    mat = np.asarray(mi, dtype=float).copy()
    np.fill_diagonal(mat, 0.0)
    n = mat.shape[0]
    k_eff = max(1, min(int(k), n - 1))

    n_pairs = n * (n - 1) // 2
    alpha_bonf = float(alpha) / max(1, n_pairs)
    crit_val = stats.chi2.ppf(1.0 - alpha_bonf, df=1)
    n_sample = float(neff) if neff is not None and neff > 0 else 100.0
    th_gtest = crit_val / (2.0 * n_sample * np.log(2.0))

    dependent_dict: Dict[int, List[int]] = {}

    for i in range(n):
        order = np.argsort(mat[i])[::-1]
        top_k = [int(v) for v in order if v != i][:k_eff]

        if not top_k:
            dependent_dict[i] = []
            continue

        kept = [top_k[0]]
        if l_start > 2:
            kept.extend(top_k[1 : l_start - 1])

        for l_idx in range(len(kept), len(top_k)):
            cand = top_k[l_idx]
            if mat[i, cand] >= th_gtest:
                kept.append(cand)

        dependent_dict[i] = kept

    return dependent_dict


def screen_candidates_minlink(
    mi: np.ndarray,
    k: int = 8,
    r: int = 4,
    rng: Optional[np.random.Generator] = None,
    l_start: int = 2,
) -> Dict[int, List[int]]:
    """Screen candidates using minimum group linkage (clique cohesion) against random null model.

    Evaluates min_{p in C} MI(p, cand) against r randomly sampled variables from outside top-k.
    This guarantees that a candidate must be strongly coupled to ALL members of the modular
    clique, rejecting spurious cross-block variables that only correlate with x_i.

    Parameters
    ----------
    mi : 2D float array (n, n)
        Pairwise mutual information matrix.
    k : int, default=8
        Number of top MI candidate variables to consider for each variable.
    r : int, default=4
        Number of random non-top-k candidate variables sampled for comparison.
    rng : np.random.Generator, optional
        Random number generator.
    l_start : int, default=2
        1-based index at which screening begins.

    Returns
    -------
    dependent_dict : dict {int: list of int}
        Filtered dependent variables for each variable index i.
    """
    mat = np.asarray(mi, dtype=float).copy()
    np.fill_diagonal(mat, 0.0)
    n = mat.shape[0]
    k_eff = max(1, min(int(k), n - 1))
    r_eff = max(0, min(int(r), n - 1 - k_eff)) if n > k_eff + 1 and int(r) > 0 else 0

    if rng is None:
        rng = np.random.default_rng()

    dependent_dict: Dict[int, List[int]] = {}

    for i in range(n):
        order = np.argsort(mat[i])[::-1]
        top_k = [int(v) for v in order if v != i][:k_eff]

        if not top_k:
            dependent_dict[i] = []
            continue

        top_k_set = set(top_k)
        top_k_set.add(i)
        outside_vars = [v for v in range(n) if v not in top_k_set]

        kept = [top_k[0]]
        if l_start > 2:
            kept.extend(top_k[1 : l_start - 1])

        for l_idx in range(len(kept), len(top_k)):
            cand = top_k[l_idx]
            current_group = [i] + kept

            # Minimum linkage with current group
            cand_min_mi = float(np.min(mat[cand, current_group]))

            if outside_vars and r_eff > 0:
                sample_size = min(r_eff, len(outside_vars))
                sampled_outside = rng.choice(outside_vars, size=sample_size, replace=False)
                outside_mins = [float(np.min(mat[out_v, current_group])) for out_v in sampled_outside]
                max_outside = max(outside_mins)

                if cand_min_mi > max_outside:
                    kept.append(cand)
            else:
                kept.append(cand)

        dependent_dict[i] = kept

    return dependent_dict


def build_screened_scaffold(
    dependent_dict: Dict[int, List[int]],
    n: Optional[int] = None,
    rule: str = "and",
) -> np.ndarray:
    """Build symmetric undirected adjacency matrix from filtered dependent variable sets.

    Parameters
    ----------
    dependent_dict : dict {int: list of int}
        Filtered dependent variables for each node.
    n : int, optional
        Total number of variables (inferred from dependent_dict if None).
    rule : str, default="and"
        "and": mutual reciprocity (edge iff j in S_i and i in S_j).
        "or": union (edge iff j in S_i or i in S_j).

    Returns
    -------
    adj : 2D int array (n, n)
        Symmetric adjacency matrix.
    """
    if n is None:
        n = max(max(dependent_dict.keys(), default=-1) + 1,
                max((max(v, default=-1) for v in dependent_dict.values()), default=-1) + 1)
    
    adj = np.zeros((n, n), dtype=int)
    dep_sets = {i: set(dependent_dict.get(i, [])) for i in range(n)}

    if rule.lower() == "and":
        for i in range(n):
            for j in dep_sets[i]:
                if i in dep_sets.get(j, set()):
                    adj[i, j] = adj[j, i] = 1
    elif rule.lower() == "or":
        for i in range(n):
            for j in dep_sets[i]:
                adj[i, j] = adj[j, i] = 1
    else:
        raise ValueError(f"Unknown rule '{rule}'. Must be 'and' or 'or'.")

    np.fill_diagonal(adj, 0)
    return adj


def build_jt_screened_scaffold(
    mi: np.ndarray,
    k: int = 8,
    method: str = "random",
    rule: str = "and",
    r: int = 4,
    neff: Optional[float] = None,
    alpha: float = 0.01,
    rng: Optional[np.random.Generator] = None,
    l_start: int = 2,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, List[int]]]:
    """Learn a screened junction-tree scaffold from mutual information matrix.

    Parameters
    ----------
    mi : 2D float array (n, n)
        Mutual information matrix.
    k : int, default=8
        Number of top MI candidates to evaluate.
    method : str, default="random"
        Screening method: "random", "gtest", or "minlink".
    rule : str, default="and"
        Symmetrization rule: "and" (mutual reciprocity) or "or" (union).
    r : int, default=4
        Number of random comparison variables (for "random" and "minlink").
    neff : float, optional
        Effective sample size (for "gtest").
    alpha : float, default=0.01
        Significance level (for "gtest").
    rng : np.random.Generator, optional
        RNG instance.
    l_start : int, default=2
        Starting index for screening.

    Returns
    -------
    adj : 2D int array (n, n)
        Screened scaffold adjacency matrix.
    order : 1D int array (n,)
        Topological introduction order (hubs first).
    candidate_parents : dict {int: list of int}
        Candidate parent list for each node.
    """
    mat = np.asarray(mi, dtype=float).copy()
    np.fill_diagonal(mat, 0.0)
    n = mat.shape[0]

    method_lower = method.lower()
    if method_lower in ("random", "null"):
        dep = screen_candidates_random(mat, k=k, r=r, rng=rng, l_start=l_start)
    elif method_lower in ("gtest", "g_test"):
        dep = screen_candidates_gtest(mat, k=k, neff=neff, alpha=alpha, l_start=l_start)
    elif method_lower in ("minlink", "min_link", "cohesion"):
        dep = screen_candidates_minlink(mat, k=k, r=r, rng=rng, l_start=l_start)
    else:
        raise ValueError(f"Unknown screening method '{method}'. Choose 'random', 'gtest', or 'minlink'.")

    adj = build_screened_scaffold(dep, n=n, rule=rule)
    order = np.argsort(mat.sum(axis=1))[::-1].astype(int)

    # Candidate parents for each node u are its neighbors among earlier introduced nodes
    pos = {int(v): i for i, v in enumerate(order)}
    candidate_parents = {}
    for u in range(n):
        candidate_parents[u] = [int(v) for v in np.where(adj[u] > 0)[0] if pos[v] < pos[u]]

    return adj, order, candidate_parents


# ---------------------------------------------------------------------------
# Screened scaffolds: the two integration forms of Sec. 5.2 of
# docs/trap5_jt_screening_study.pdf
#   * "graph": the AND/OR screened graph is the scaffold (Direct Scaffold Graph)
#   * "ktree": a k-tree skeleton whose new nodes only take their screened partners
#              as parents (Screened k-Tree Scaffolding)
# ---------------------------------------------------------------------------

SCREEN_METHODS = ("random", "gtest", "minlink", "ap_softmax", "ap_margin", "ap_knn")
SCREEN_FORMS = ("graph", "ktree")


def kish_neff(weights: Optional[np.ndarray], n_samples: int) -> float:
    """Kish effective sample size 1 / sum(p^2) of a normalised weight vector."""
    if weights is None:
        return float(n_samples)
    p = np.asarray(weights, dtype=float).ravel()
    s = float(p.sum())
    if s <= 0:
        return float(n_samples)
    p = p / s
    return float(1.0 / np.sum(p * p))


def screened_dependents(
    mi: np.ndarray,
    k: int,
    method: str,
    r: int = 4,
    neff: Optional[float] = None,
    alpha: float = 0.01,
    rng: Optional[np.random.Generator] = None,
    l_start: int = 2,
) -> Dict[int, List[int]]:
    """Dispatch to one of the three screeners ("random", "gtest", "minlink")."""
    m = method.lower()
    if m in ("random", "null", "rand"):
        return screen_candidates_random(mi, k=k, r=r, rng=rng, l_start=l_start)
    if m in ("gtest", "g_test"):
        return screen_candidates_gtest(mi, k=k, neff=neff, alpha=alpha, l_start=l_start)
    if m in ("minlink", "min_link", "cohesion"):
        return screen_candidates_minlink(mi, k=k, r=r, rng=rng, l_start=l_start)
    if m in ("ap_softmax", "ap_margin", "ap_knn"):
        # Overlapping Affinity Propagation candidate extractors (learning/overlapping_ap.py):
        # the MI matrix is the AP similarity; k_max = k, so the AND graph has degree <= k.
        from pateda.learning import overlapping_ap as oap
        fn = {"ap_softmax": oap.overlapping_ap_fuzzy_softmax,
              "ap_margin": oap.overlapping_ap_margin,
              "ap_knn": oap.overlapping_ap_exemplar_knn}[m]
        mat = np.asarray(mi, dtype=float).copy()
        np.fill_diagonal(mat, 0.0)
        cands, _ = fn(mat, k_max=int(k), random_state=rng)
        return {int(i): [int(v) for v in vs] for i, vs in cands.items()}
    raise ValueError(f"Unknown screening method '{method}'. Choose from {SCREEN_METHODS}.")


def max_cardinality_order(adj: np.ndarray, mi: np.ndarray) -> np.ndarray:
    """Max-cardinality-search order of an undirected graph.

    Each step picks the unvisited vertex with most visited neighbours (ties: largest
    MI mass towards the visited set, then largest MI degree).  On a chordal graph this
    is a perfect elimination order reversed, so the earlier neighbours of every vertex
    form a clique and no fill-in is needed.  Components are started at the vertex with
    the largest screened degree / MI degree, so disconnected blocks are contiguous.
    """
    adj = (np.asarray(adj) != 0)
    n = adj.shape[0]
    deg_mi = np.asarray(mi, dtype=float).sum(axis=1)
    visited = np.zeros(n, dtype=bool)
    cnt = np.zeros(n, dtype=int)
    mass = np.zeros(n, dtype=float)
    order: List[int] = []
    for _ in range(n):
        cand = np.where(~visited)[0]
        if order:
            key = [(cnt[v], mass[v], deg_mi[v]) for v in cand]
        else:
            key = [(int(adj[v].sum()), 0.0, deg_mi[v]) for v in cand]
        u = int(cand[max(range(len(cand)), key=lambda i: key[i])])
        visited[u] = True
        order.append(u)
        nb = adj[u] & ~visited
        cnt[nb] += 1
        mass += np.where(~visited, np.asarray(mi, dtype=float)[u], 0.0)
    return np.asarray(order, dtype=int)


def _parents_from_order(adj: np.ndarray, order: np.ndarray) -> Dict[int, List[int]]:
    pos = np.empty(len(order), dtype=int)
    pos[order] = np.arange(len(order))
    return {int(u): [int(v) for v in np.where(adj[u] > 0)[0] if pos[v] < pos[u]]
            for u in range(adj.shape[0])}


def dag_treewidth(candidate_parents: Dict[int, List[int]], order: np.ndarray) -> int:
    """Treewidth witnessed by eliminating the moral graph in reverse ``order``."""
    n = len(order)
    nb = {v: set() for v in range(n)}
    for v, pa in candidate_parents.items():
        for p in pa:
            nb[v].add(p)
            nb[p].add(v)
        for a in pa:                                   # moralisation
            nb[a].update(x for x in pa if x != a)
    pos = np.empty(n, dtype=int)
    pos[np.asarray(order, dtype=int)] = np.arange(n)
    width = 0
    for v in sorted(range(n), key=lambda x: -pos[x]):
        earlier = [u for u in nb[v] if pos[u] < pos[v]]
        width = max(width, len(earlier))
        for a in earlier:
            nb[a].update(x for x in earlier if x != a)
        for u in nb:
            nb[u].discard(v)
    return width


def build_screened_ktree(
    mi: np.ndarray,
    k: int,
    adj_screened: np.ndarray,
    order: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, List[int]]]:
    """Screened k-tree scaffold (Sec. 5.2, "Screened k-Tree Scaffolding").

    A k-tree skeleton is grown in ``order`` (max-cardinality order of the screened
    graph by default).  Each new node ``u`` attaches to the existing k-clique holding
    the most screened partners of ``u`` (ties: largest MI to them), but only those
    partners become its parents; the rest of the clique is bookkeeping.  The model
    graph is therefore a subgraph of a k-tree and has treewidth <= k, while nodes with
    fewer than k screened partners are not forced into spurious edges.

    Returns ``(model_adj, order, candidate_parents)``; ``model_adj`` holds only the
    screened parent edges.
    """
    mat = np.asarray(mi, dtype=float).copy()
    np.fill_diagonal(mat, 0.0)
    S = (np.asarray(adj_screened) != 0)
    n = mat.shape[0]
    k = max(1, min(int(k), n - 1))
    if order is None:
        order = max_cardinality_order(S, mat)
    order = np.asarray(order, dtype=int)

    model = np.zeros((n, n), dtype=int)
    cand: Dict[int, List[int]] = {int(v): [] for v in range(n)}
    n_init = min(k + 1, n)
    init = [int(order[j]) for j in range(n_init)]
    for a in range(n_init):                            # first k+1 nodes: complete skeleton
        pa = [v for v in init[:a] if S[init[a], v]]
        cand[init[a]] = pa
        for v in pa:
            model[init[a], v] = model[v, init[a]] = 1

    cliques = ([tuple(sorted(c)) for c in combinations(init, k)] if n_init >= k else [])
    for j in range(n_init, n):
        u = int(order[j])
        part = S[u]
        best, best_key = None, (-1, -np.inf)
        for c in cliques:
            cl = list(c)
            sel = [v for v in cl if part[v]]
            key = (len(sel), float(mat[u, sel].sum()) if sel else 0.0)
            if key > best_key:
                best, best_key = c, key
        parents_full = list(best) if best is not None else init[:k]
        pa = [v for v in parents_full if part[v]]
        cand[u] = pa
        for v in pa:
            model[u, v] = model[v, u] = 1
        for x in parents_full:
            nc = tuple(sorted((set(parents_full) - {x}) | {u}))
            if len(nc) == k:
                cliques.append(nc)
    return model, order, cand


def build_screened_scaffold_form(
    mi: np.ndarray,
    k: int = 8,
    method: str = "random",
    form: str = "graph",
    rule: str = "and",
    r: int = 4,
    neff: Optional[float] = None,
    alpha: float = 0.01,
    rng: Optional[np.random.Generator] = None,
    l_start: int = 2,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, List[int]], Dict[str, Any]]:
    """Screened scaffold in either integration form.

    ``form="graph"``: the screened (AND/OR) graph is the scaffold.  Parents of a node are
    its screened neighbours that precede it in a max-cardinality order.  If the resulting
    DAG's treewidth exceeds ``k`` (screened graph far from chordal) the builder falls
    back to the ``"ktree"`` form for this call (``info["fallback"] = True``).

    ``form="ktree"``: :func:`build_screened_ktree`.

    Returns ``(adj, order, candidate_parents, info)`` where ``adj`` is the symmetric
    adjacency of the model edges.
    """
    form = form.lower()
    if form not in SCREEN_FORMS:
        raise ValueError(f"Unknown scaffold form '{form}'. Choose from {SCREEN_FORMS}.")
    mat = np.asarray(mi, dtype=float).copy()
    np.fill_diagonal(mat, 0.0)
    n = mat.shape[0]
    dep = screened_dependents(mat, k=k, method=method, r=r, neff=neff, alpha=alpha,
                              rng=rng, l_start=l_start)
    S = build_screened_scaffold(dep, n=n, rule=rule)
    order = max_cardinality_order(S, mat)
    info: Dict[str, Any] = {"n_screened_edges": int(S.sum() // 2), "fallback": False}

    if form == "graph":
        cand = _parents_from_order(S, order)
        tw = dag_treewidth(cand, order)
        info["treewidth"] = tw
        if tw <= int(k):
            return S.astype(int), order, cand, info
        info["fallback"] = True
    model, order, cand = build_screened_ktree(mat, k, S, order)
    info["treewidth"] = dag_treewidth(cand, order)
    return model, order, cand, info
