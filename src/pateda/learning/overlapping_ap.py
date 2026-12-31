"""
Overlapping Affinity Propagation Algorithms for Structure Learning in EDAs.

This module implements overlapping extensions of Affinity Propagation (AP)
specifically designed for identifying overlapping clusters and extracting
candidate dependent variables in Estimation of Distribution Algorithms (EDAs).

In standard Aff_EDA (Santana, Larrañaga, Lozano, 2010), AP learns a Marginal
Product Model (MPM) by partitioning variables into disjoint clusters. On
overlapping epistatic landscapes (e.g., Overlapping Trap-5), disjoint partitioning
imposes a severe recall penalty by severing dependencies of shared boundary variables.

Three algorithms are implemented here:

1. Algorithm 1: Softmax-Fuzzy Affinity Propagation (overlapping_ap_fuzzy_softmax)
   - Based on Ding et al. (2010) and Geweniger et al. (2009).
   - Computes soft posterior membership probabilities over converged exemplars
     via a softmax transformation on net affinities u_{ik} = a(i, k) + r(i, k).
   - Variables are admitted to all clusters exceeding an adaptive threshold.

2. Algorithm 2: Net-Affinity Margin Extraction (overlapping_ap_margin)
   - Based on Wang & Gao (2010) (OAP algorithm).
   - Evaluates the decision margin Delta(i, k) = max_m u_{im} - u_{ik} between
     the winning exemplar and competing alternatives.
   - Variables with small relative margins are admitted to multiple clusters.

3. Algorithm 3: Exemplar-Centric Proximity Ranking (overlapping_ap_exemplar_knn)
   - Uses AP solely to discover the fundamental cluster exemplars / prototypes.
   - Computes exemplar profile dot products to modulate pairwise mutual information:
     S(i, j) = I(X_i; X_j) * (alpha + (1 - alpha) * <w_i, w_j>).
   - Directly selects top-k candidate dependencies per variable.
"""

from typing import Any, Dict, List, Optional, Set, Tuple, Union
import numpy as np


def run_affinity_propagation(
    S: np.ndarray,
    preference: Optional[Union[float, np.ndarray]] = None,
    damping: float = 0.5,
    max_iter: int = 200,
    convergence_iter: int = 15,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run vectorized Affinity Propagation and return full message arrays.

    Parameters
    ----------
    S : 2D float array (n, n)
        Similarity / affinity matrix (e.g. pairwise mutual information).
    preference : float or 1D float array, optional
        Exemplar preference values on the diagonal. Default is median of S.
    damping : float, default=0.5
        Damping factor in [0.5, 1.0).
    max_iter : int, default=200
        Maximum number of message-passing iterations.
    convergence_iter : int, default=15
        Number of iterations without exemplar change to declare convergence.
    random_state : int or np.random.Generator, optional
        RNG for tie-breaking noise.

    Returns
    -------
    exemplars : 1D int array
        Indices of identified exemplar variables.
    A : 2D float array (n, n)
        Converged availability matrix.
    R : 2D float array (n, n)
        Converged responsibility matrix.
    U : 2D float array (n, K)
        Net affinity matrix U = A[:, exemplars] + R[:, exemplars].
    """
    mat = np.asarray(S, dtype=float).copy()
    n = mat.shape[0]

    if preference is None:
        preference = float(np.median(mat))
    if np.isscalar(preference):
        np.fill_diagonal(mat, float(preference))
    else:
        np.fill_diagonal(mat, np.asarray(preference, dtype=float))

    if isinstance(random_state, np.random.Generator):
        rng = random_state
    else:
        rng = np.random.default_rng(random_state)

    # Break ties with tiny noise
    mat += 1e-12 * rng.standard_normal((n, n))

    A = np.zeros((n, n), dtype=float)
    R = np.zeros((n, n), dtype=float)
    tmp = np.zeros((n, n), dtype=float)
    ind = np.arange(n)
    e = np.zeros((n, convergence_iter), dtype=bool)

    E = np.zeros(n, dtype=bool)
    for it in range(max_iter):
        # Responsibilities update: R = S - max_{k' != k} (A + S)
        np.add(A, mat, tmp)
        I = np.argmax(tmp, axis=1)
        Y = tmp[ind, I]
        tmp[ind, I] = -np.inf
        Y2 = np.max(tmp, axis=1)

        np.subtract(mat, Y[:, None], tmp)
        tmp[ind, I] = mat[ind, I] - Y2

        tmp *= (1.0 - damping)
        R = R * damping + tmp

        # Availabilities update: A = min(0, r(k, k) + sum_{i' not in {i, k}} max(0, r(i', k)))
        np.maximum(R, 0, out=tmp)
        np.fill_diagonal(tmp, np.diag(R))
        tmp -= np.sum(tmp, axis=0)
        dA = np.diag(tmp).copy()
        tmp.clip(0, np.inf, tmp)
        np.fill_diagonal(tmp, dA)

        tmp *= (1.0 - damping)
        A = A * damping - tmp

        # Convergence check
        E = (np.diag(A) + np.diag(R)) > 0
        e[:, it % convergence_iter] = E
        if it >= convergence_iter:
            se = np.sum(e, axis=1)
            unconverged = np.sum((se == convergence_iter) + (se == 0)) != n
            if not unconverged and np.sum(E) > 0:
                break

    exemplars = np.flatnonzero(E)
    if len(exemplars) == 0:
        # Fallback to variable with max diagonal
        exemplars = np.array([int(np.argmax(np.diag(A) + np.diag(R)))])

    U = A[:, exemplars] + R[:, exemplars]
    return exemplars, A, R, U


def overlapping_ap_fuzzy_softmax(
    S: np.ndarray,
    k_max: int = 8,
    tau_scale: float = 1.0,
    theta_factor: float = 1.5,
    preference: Optional[Union[float, np.ndarray]] = None,
    damping: float = 0.5,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> Tuple[Dict[int, List[int]], Dict[str, Any]]:
    """Algorithm 1: Softmax-Fuzzy Affinity Propagation for Overlapping Candidate Extraction.

    Computes soft posterior membership probabilities over converged exemplars
    using a softmax temperature transformation on net affinities U = A + R.
    Variables are assigned to multiple clusters whose posterior probability
    exceeds an adaptive threshold theta = 1 / (theta_factor * K).

    Parameters
    ----------
    S : 2D float array (n, n)
        Similarity / mutual information matrix.
    k_max : int, default=8
        Maximum number of candidate dependent variables per variable.
    tau_scale : float, default=1.0
        Multiplier for the softmax temperature tau = tau_scale * std(U).
    theta_factor : float, default=1.5
        Factor defining membership threshold theta = 1.0 / (theta_factor * K).
    preference : float or array, optional
        Preference parameter on the diagonal of S.
    damping : float, default=0.5
        AP damping factor.
    random_state : int or Generator, optional
        Random seed.

    Returns
    -------
    candidates : dict {int: list of int}
        Candidate dependent variables for each variable index i (length <= k_max).
    info : dict
        Auxiliary diagnostic info (exemplars, membership matrix P, cluster assignments).
    """
    exemplars, A, R, U = run_affinity_propagation(
        S, preference=preference, damping=damping, random_state=random_state
    )
    n = S.shape[0]
    K = len(exemplars)

    # Adaptive temperature tau
    std_u = np.std(U, axis=1, keepdims=True)
    tau = np.maximum(1e-4, tau_scale * std_u)

    # Softmax probabilities over exemplars: P(i, k)
    max_u = np.max(U, axis=1, keepdims=True)
    exp_u = np.exp((U - max_u) / tau)
    P = exp_u / np.sum(exp_u, axis=1, keepdims=True)

    # Membership threshold: every variable always belongs to its argmax exemplar
    # plus any exemplar with P(i, k) >= theta
    theta = 1.0 / max(1.0, theta_factor * K)
    best_k = np.argmax(U, axis=1)

    clusters: Dict[int, List[int]] = {k: [] for k in range(K)}
    var_clusters: List[List[int]] = [[] for _ in range(n)]

    for i in range(n):
        # Always assign to primary exemplar
        clusters[best_k[i]].append(i)
        var_clusters[i].append(best_k[i])
        for k in range(K):
            if k != best_k[i] and P[i, k] >= theta:
                clusters[k].append(i)
                var_clusters[i].append(k)

    # Extract candidate dependencies capped at k_max
    candidates: Dict[int, List[int]] = {}
    for i in range(n):
        pool: Set[int] = set()
        for k in var_clusters[i]:
            pool.update(clusters[k])
        pool.discard(i)

        # Rank candidates by pairwise similarity S[i, v]
        ranked = sorted(list(pool), key=lambda v: S[i, v], reverse=True)[:k_max]
        candidates[i] = ranked

    info = {
        "exemplars": exemplars,
        "n_clusters": K,
        "membership_matrix": P,
        "clusters": clusters,
        "var_clusters": var_clusters,
    }
    return candidates, info


def overlapping_ap_margin(
    S: np.ndarray,
    k_max: int = 8,
    delta_ratio: float = 0.75,
    preference: Optional[Union[float, np.ndarray]] = None,
    damping: float = 0.5,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> Tuple[Dict[int, List[int]], Dict[str, Any]]:
    """Algorithm 2: Net-Affinity Margin Extraction (Wang & Gao OAP Variant).

    Evaluates the decision margin Delta(i, k) = max_m u_{im} - u_{ik} between
    the primary exemplar and competing alternatives. Secondary exemplars
    within an adaptive margin Delta(i, k) <= delta_ratio * std(U_i) are admitted,
    allowing boundary variables to participate in multiple modules.

    Parameters
    ----------
    S : 2D float array (n, n)
        Similarity / mutual information matrix.
    k_max : int, default=8
        Maximum number of candidate dependent variables per variable.
    delta_ratio : float, default=0.75
        Tolerance ratio for margin: admitted if margin <= delta_ratio * std(U_i).
    preference : float or array, optional
        Preference parameter on the diagonal of S.
    damping : float, default=0.5
        AP damping factor.
    random_state : int or Generator, optional
        Random seed.

    Returns
    -------
    candidates : dict {int: list of int}
        Candidate dependent variables for each variable index i (length <= k_max).
    info : dict
        Auxiliary diagnostic info (exemplars, margins, clusters).
    """
    exemplars, A, R, U = run_affinity_propagation(
        S, preference=preference, damping=damping, random_state=random_state
    )
    n = S.shape[0]
    K = len(exemplars)

    best_val = np.max(U, axis=1, keepdims=True)
    best_k = np.argmax(U, axis=1)
    margins = best_val - U  # shape (n, K), non-negative

    scale = np.maximum(1e-6, np.std(U, axis=1, keepdims=True))
    thresholds = delta_ratio * scale

    clusters: Dict[int, List[int]] = {k: [] for k in range(K)}
    var_clusters: List[List[int]] = [[] for _ in range(n)]

    for i in range(n):
        # Primary exemplar
        clusters[best_k[i]].append(i)
        var_clusters[i].append(best_k[i])
        for k in range(K):
            if k != best_k[i] and margins[i, k] <= thresholds[i, 0]:
                clusters[k].append(i)
                var_clusters[i].append(k)

    candidates: Dict[int, List[int]] = {}
    for i in range(n):
        pool: Set[int] = set()
        for k in var_clusters[i]:
            pool.update(clusters[k])
        pool.discard(i)

        ranked = sorted(list(pool), key=lambda v: S[i, v], reverse=True)[:k_max]
        candidates[i] = ranked

    info = {
        "exemplars": exemplars,
        "n_clusters": K,
        "margins": margins,
        "clusters": clusters,
        "var_clusters": var_clusters,
    }
    return candidates, info


def overlapping_ap_exemplar_knn(
    S: np.ndarray,
    k_max: int = 8,
    alpha: float = 0.2,
    tau_scale: float = 1.0,
    preference: Optional[Union[float, np.ndarray]] = None,
    damping: float = 0.5,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> Tuple[Dict[int, List[int]], Dict[str, Any]]:
    """Algorithm 3: Exemplar-Centric Proximity Ranking for Overlapping Dependencies.

    Uses AP to identify natural cluster exemplars. For each variable, computes
    its soft exemplar profile w_i in Delta^{K-1}. The interaction score between
    variables X_i and X_j is modulated by their shared exemplar profile overlap:
        Score(i, j) = S(i, j) * [alpha + (1 - alpha) * <w_i, w_j>].
    Candidate dependencies are directly selected from the top-k highest scores.

    Parameters
    ----------
    S : 2D float array (n, n)
        Similarity / mutual information matrix.
    k_max : int, default=8
        Maximum number of candidate dependent variables per variable.
    alpha : float, default=0.2
        Baseline weight (in [0, 1]) for raw similarity S(i, j).
    tau_scale : float, default=1.0
        Softmax temperature scale for exemplar profiles.
    preference : float or array, optional
        Preference parameter on the diagonal of S.
    damping : float, default=0.5
        AP damping factor.
    random_state : int or Generator, optional
        Random seed.

    Returns
    -------
    candidates : dict {int: list of int}
        Candidate dependent variables for each variable index i (length <= k_max).
    info : dict
        Auxiliary diagnostic info (exemplars, profile_matrix W, score_matrix).
    """
    exemplars, A, R, U = run_affinity_propagation(
        S, preference=preference, damping=damping, random_state=random_state
    )
    n = S.shape[0]

    # Compute exemplar profiles W (n x K)
    std_u = np.std(U, axis=1, keepdims=True)
    tau = np.maximum(1e-4, tau_scale * std_u)
    max_u = np.max(U, axis=1, keepdims=True)
    exp_u = np.exp((U - max_u) / tau)
    W = exp_u / np.sum(exp_u, axis=1, keepdims=True)

    # Shared exemplar overlap matrix: <w_i, w_j>
    profile_similarity = W @ W.T

    # Modulated dependency score
    score = S * (alpha + (1.0 - alpha) * profile_similarity)
    np.fill_diagonal(score, 0.0)

    candidates: Dict[int, List[int]] = {}
    for i in range(n):
        order = np.argsort(score[i])[::-1]
        top_k = [int(v) for v in order if v != i and score[i, v] > 0][:k_max]
        candidates[i] = top_k

    info = {
        "exemplars": exemplars,
        "n_clusters": len(exemplars),
        "profile_matrix": W,
        "score_matrix": score,
    }
    return candidates, info


def build_candidate_graph(
    candidates: Dict[int, List[int]], n: int, rule: str = "and"
) -> np.ndarray:
    """Build an undirected adjacency graph from candidate dependencies.

    Parameters
    ----------
    candidates : dict {int: list of int}
        Candidate dependent variables per variable.
    n : int
        Number of variables.
    rule : str, default="and"
        Symmetrization rule: "and" (mutual reciprocity) or "or" (union).

    Returns
    -------
    adj : 2D int array (n, n)
        Undirected binary adjacency matrix.
    """
    cand_sets = {i: set(candidates.get(i, [])) for i in range(n)}
    adj = np.zeros((n, n), dtype=int)
    rule_lower = rule.lower()

    if rule_lower == "and":
        for i in range(n):
            for j in range(i + 1, n):
                if j in cand_sets[i] and i in cand_sets[j]:
                    adj[i, j] = adj[j, i] = 1
    elif rule_lower == "or":
        for i in range(n):
            for j in range(i + 1, n):
                if j in cand_sets[i] or i in cand_sets[j]:
                    adj[i, j] = adj[j, i] = 1
    else:
        raise ValueError(f"Unknown rule '{rule}'. Must be 'and' or 'or'.")

    return adj


# ---------------------------------------------------------------------------
# Overlapping clusters -> junction forest (running-intersection property)
# ---------------------------------------------------------------------------

def has_running_intersection(structure: np.ndarray) -> bool:
    """Check that a FactorizedModel ``structure`` (rows ``[n_overlap, n_new, overlap...,
    new...]``) is a junction forest: every row's separator is contained in ONE earlier
    clique, every row introduces at least one new variable, and no variable is
    introduced twice.  This is the running-intersection property in sequential form."""
    cliques: List[Set[int]] = []
    seen: Set[int] = set()
    for row in np.asarray(structure, dtype=int):
        n_ov, n_new = int(row[0]), int(row[1])
        ov = set(int(v) for v in row[2:2 + n_ov])
        new = set(int(v) for v in row[2 + n_ov:2 + n_ov + n_new])
        if not new or (new & seen) or not ov <= seen:
            return False
        if ov and not any(ov <= c for c in cliques):
            return False
        cliques.append(ov | new)
        seen |= new
    return True


def _trim_cluster(cluster: Set[int], mi: np.ndarray, max_size: int) -> Set[int]:
    """Drop the members with the weakest total MI to the rest until |cluster| <= max_size."""
    c = sorted(cluster)
    while len(c) > max_size:
        sub = mi[np.ix_(c, c)]
        c.pop(int(np.argmin(sub.sum(axis=1))))
    return set(c)


def _drop_subsets(clusters: List[Set[int]]) -> List[Set[int]]:
    uniq = []
    for c in sorted({frozenset(c) for c in clusters if c}, key=lambda x: (-len(x), sorted(x))):
        if not any(c <= u for u in uniq):
            uniq.append(c)
    return [set(c) for c in uniq]


def clusters_to_junction_forest(
    clusters: List[Union[Set[int], List[int]]],
    mi_matrix: np.ndarray,
    max_clique_size: int,
    n_vars: Optional[int] = None,
) -> np.ndarray:
    """Turn (possibly overlapping) variable clusters into a valid junction forest.

    1. every cluster is trimmed to ``max_clique_size`` (weakest-MI members dropped) and
       subset clusters removed; uncovered variables become singleton clusters;
    2. clusters are linked by a **maximum-weight spanning forest** of the
       cluster-intersection graph (weight ``|Ci & Cj|``, ties by MI mass of the
       intersection);
    3. the running-intersection property is **enforced**: for each variable the
       clusters containing it must form a connected subtree, otherwise the variable
       is removed from the clusters outside its strongest connected component (this
       keeps the treewidth <= ``max_clique_size - 1``); steps 1-3 repeat to a fixed
       point;
    4. the forest is emitted as a ``FactorizedModel`` structure (rows
       ``[n_overlap, n_new, overlap..., new...]``) valid for ``SampleFDA`` /
       ``SampleFDAWithMPC``.

    Returns an int array of shape ``(n_cliques, 2 + max_clique_size)`` (zero padded);
    ``has_running_intersection(structure)`` is True by construction.
    """
    import networkx as nx
    if int(max_clique_size) < 1:
        raise ValueError(f"max_clique_size must be >= 1, got {max_clique_size}")
    mi = np.array(mi_matrix, dtype=float, copy=True)
    np.fill_diagonal(mi, 0.0)
    n = mi.shape[0] if n_vars is None else int(n_vars)
    cl = [_trim_cluster(set(int(v) for v in c), mi, max_clique_size) for c in clusters if len(c)]
    covered = set().union(*cl) if cl else set()
    cl += [{v} for v in range(n) if v not in covered]

    while True:
        cl = _drop_subsets(cl)
        m = len(cl)
        G = nx.Graph()
        G.add_nodes_from(range(m))
        for a in range(m):
            for b in range(a + 1, m):
                inter = cl[a] & cl[b]
                if inter:
                    idx = sorted(inter)
                    G.add_edge(a, b, weight=len(inter) + 1e-6 * float(mi[np.ix_(idx, idx)].sum()))
        forest = nx.maximum_spanning_tree(G, weight="weight")
        changed = False
        for v in range(n):
            holders = [i for i in range(m) if v in cl[i]]
            if len(holders) <= 1:
                continue
            sub = forest.subgraph(holders)
            comps = list(nx.connected_components(sub))
            if len(comps) <= 1:
                continue

            def strength(comp):
                members = set().union(*[cl[i] for i in comp]) - {v}
                return (len(comp), float(mi[v, sorted(members)].sum()) if members else 0.0)
            keep = max(comps, key=strength)
            for comp in comps:
                if comp is keep:
                    continue
                for i in comp:
                    cl[i].discard(v)
            changed = True
        cl = [c for c in cl if c]
        if not changed:
            break

    # emit rows in DFS order of each tree (separator = intersection with the parent)
    m = len(cl)
    G = nx.Graph()
    G.add_nodes_from(range(m))
    for a in range(m):
        for b in range(a + 1, m):
            inter = cl[a] & cl[b]
            if inter:
                idx = sorted(inter)
                G.add_edge(a, b, weight=len(inter) + 1e-6 * float(mi[np.ix_(idx, idx)].sum()))
    forest = nx.maximum_spanning_tree(G, weight="weight")
    rows = []
    sampled: Set[int] = set()
    for comp in sorted(nx.connected_components(forest), key=lambda c: -max(len(cl[i]) for i in c)):
        root = max(comp, key=lambda i: (len(cl[i]), -i))
        parent = {root: None}
        for u, w in nx.dfs_edges(forest, root):
            parent[w] = u
        for u in nx.dfs_preorder_nodes(forest, root):
            c = cl[u]
            new = sorted(c - sampled)
            ov = sorted((c & cl[parent[u]]) & sampled) if parent[u] is not None else []
            if not new:
                continue
            rows.append((ov, new))
            sampled |= set(new)
    width = max(2 + len(o) + len(nw) for o, nw in rows) if rows else 2
    out = np.zeros((len(rows), width), dtype=int)
    for i, (o, nw) in enumerate(rows):
        out[i, 0], out[i, 1] = len(o), len(nw)
        out[i, 2:2 + len(o)] = o
        out[i, 2 + len(o):2 + len(o) + len(nw)] = nw
    return out
