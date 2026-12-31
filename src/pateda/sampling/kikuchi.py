"""Gibbs sampling from a Kikuchi approximation (MN-EDA sampling step).

Implements §5 of

    R. Santana, "Estimation of Distribution Algorithms with Kikuchi
    Approximations", Evolutionary Computation 13(1):67-97, 2005.
    (docs/papers_for_PROBLEMS/Kikuchi/LastKikuchiLast.pdf)

The Kikuchi approximation ``k(x) = prod_R p(x_R)**c_R`` (Eq. 3) is **not** a
normalized probability distribution and its partition function is intractable, so
the paper samples from the normalized ``p~(x) = k(x)/Z`` with the **Gibbs sampler**,
exploiting the local Markov property that ``k`` satisfies (Theorem 4): each variable
is independent of the rest given its closure. The Gibbs full conditional (Theorem 3,
Eq. 15) depends only on the regions that contain ``X_i``:

    k(x_i | x_{-i})  proportional to  prod_{R : i in R} p(x_R) ** c_R ,

normalized over the domain of ``X_i``. Because the counting numbers ``c_R`` can be
negative, this is computed in log space and turned into probabilities by a softmax.

This is therefore an **approximate sampler** (MCMC): it draws from ``p~(x)`` in the
limit of long chains, not exactly. The implementation reuses the MOA fast-Gibbs
lesson (Problem P8): all ``n_samples`` chains are advanced **in parallel** with
numpy, one variable at a time. See ``docs/kikuchi_implementation_notes.md``.
"""

from typing import Any, Optional

import numpy as np

from pateda.core.components import SamplingMethod
from pateda.core.models import Model, MarkovNetworkModel
from pateda.learning.utils.conversions import find_acc_card

try:
    from pateda._accelerated import has_c_gibbs, c_gibbs
except ImportError:                                         # pragma: no cover
    has_c_gibbs = lambda: False
    c_gibbs = None

_TINY = 1e-12


def _flatten_regions(model: MarkovNetworkModel, cardinality: np.ndarray):
    """Flat arrays for the compiled Gibbs kernel (``c_gibbs.c_kikuchi_gibbs``): region variable
    lists and accumulated cardinalities, ``log(table + tiny)``, counting numbers and, per
    variable, the regions containing it with the variable's position inside each."""
    cardinality = np.asarray(cardinality, dtype=np.int64)
    regions = [np.asarray(r, dtype=np.int64) for r in model.structure]
    tables = model.parameters
    counts = model.metadata["counting_numbers"]
    regions_of_var = model.metadata["regions_of_var"]
    n_vars = len(regions_of_var)
    reg_off, tab_off = [0], [0]
    reg_vars, reg_acc, log_tab = [], [], []
    for r, rv in enumerate(regions):
        reg_vars.append(rv)
        reg_acc.append(np.asarray(find_acc_card(len(rv), cardinality[rv]), dtype=np.int64))
        t = np.log(np.asarray(tables[r], dtype=float).ravel(order="F") + _TINY)
        log_tab.append(t)
        reg_off.append(reg_off[-1] + len(rv))
        tab_off.append(tab_off[-1] + len(t))
    vr_off, vr_region, vr_pos = [0], [], []
    for i in range(n_vars):
        for r in regions_of_var[i]:
            vr_region.append(int(r))
            vr_pos.append(int(np.where(regions[r] == i)[0][0]))
        vr_off.append(len(vr_region))
    cat = lambda xs, dt: np.ascontiguousarray(np.concatenate(xs) if xs else np.zeros(0), dtype=dt)
    return (np.ascontiguousarray(cardinality), np.asarray(reg_off, dtype=np.int64), cat(reg_vars, np.int64),
            cat(reg_acc, np.int64), np.asarray(tab_off, dtype=np.int64), cat(log_tab, np.float64),
            np.ascontiguousarray([float(c) for c in counts], dtype=np.float64),
            np.asarray(vr_off, dtype=np.int64), np.asarray(vr_region, dtype=np.int64),
            np.asarray(vr_pos, dtype=np.int64))


def _region_index_tables(model: MarkovNetworkModel, cardinality: np.ndarray):
    """Precompute, per variable ``i``, the list of regions containing ``i`` with the
    data needed to evaluate the Gibbs conditional: (region_vars, acc, table, c_R,
    position_of_i_in_region)."""
    cardinality = np.asarray(cardinality, dtype=int)
    regions = model.structure
    tables = model.parameters
    counts = model.metadata["counting_numbers"]
    regions_of_var = model.metadata["regions_of_var"]
    n_vars = len(regions_of_var)

    per_var = [[] for _ in range(n_vars)]
    acc_cache = [find_acc_card(len(np.asarray(regions[r])),
                               cardinality[np.asarray(regions[r], dtype=int)])
                 for r in range(len(regions))]
    for i in range(n_vars):
        for r in regions_of_var[i]:
            rv = np.asarray(regions[r], dtype=int)
            pos = int(np.where(rv == i)[0][0])
            per_var[i].append((rv, acc_cache[r], np.asarray(tables[r], float),
                               int(counts[r]), pos))
    return per_var


def kikuchi_logscore(model: MarkovNetworkModel, X: np.ndarray,
                     cardinality: Optional[np.ndarray] = None) -> np.ndarray:
    """Log of the (unnormalized) Kikuchi value ``log k(x) = sum_R c_R log p(x_R)``
    for each row of ``X`` (paper Eq. 3). Used as the component "likelihood" in the
    mixture-of-Kikuchi EM E-step (which, per the mixtures paper, uses the raw
    Kikuchi values)."""
    X = np.asarray(X, dtype=int)
    if cardinality is None:
        cardinality = np.asarray(model.metadata["cardinality"], dtype=int)
    regions = model.structure
    tables = model.parameters
    counts = model.metadata["counting_numbers"]
    out = np.zeros(X.shape[0], dtype=float)
    for r in range(len(regions)):
        rv = np.asarray(regions[r], dtype=int)
        acc = find_acc_card(len(rv), np.asarray(cardinality)[rv])
        idx = (X[:, rv] @ acc).astype(int)
        out += int(counts[r]) * np.log(np.asarray(tables[r], float)[idx] + _TINY)
    return out


class SampleKikuchi(SamplingMethod):
    """Gibbs sampler for a Kikuchi approximation (MN-EDA), vectorized over chains.

    Parameters
    ----------
    n_samples : int
        Number of individuals to generate.
    n_iterations : int, optional
        Total Gibbs sweeps per chain. If ``None`` use ``IT * n_vars * ln(n_vars)``
        (the MOA schedule; ``Cy`` cycles of ``n`` updates in the paper).
    IT : int
        Iteration factor for the auto schedule.
    random_order : bool
        Random (paper ``VS=0``) vs fixed (``VS=1``) visitation scheme.
    use_c : bool
        **Opt-in** (default ``False``).  Run the chains in the compiled kernel
        (``c_gibbs.c_kikuchi_gibbs``) when available: every chain is advanced independently, with
        its own visiting order and random stream, entirely in C (OpenMP over chains).  The NumPy
        path advances all chains together with one shared visiting order per sweep.  Both sample
        the same limiting distribution, but their random streams differ, so the compiled path is
        not the default: ``kikuchi_hybrid.gibbs_sweeps`` and the seeded Kikuchi algorithms
        (``MNEDA``, the mixtures) are documented to reproduce the NumPy stream exactly.
    """

    def __init__(self, n_samples: int, n_iterations: Optional[int] = None,
                 IT: int = 4, random_order: bool = True, use_c: bool = False,
                 exact_if_chordal: bool = False):
        self.n_samples = int(n_samples)
        self.n_iterations = n_iterations
        self.IT = int(IT)
        self.random_order = bool(random_order)
        self.use_c = bool(use_c)
        self.exact_if_chordal = bool(exact_if_chordal)

    @staticmethod
    def _vectorized_choice(probs, rng):
        cdf = np.cumsum(probs, axis=1)
        cdf[:, -1] = 1.0
        r = rng.random((probs.shape[0], 1))
        return (r < cdf).argmax(axis=1)

    def sample(self, n_vars: int, model: Model, cardinality: np.ndarray,
               aux_pop: Optional[np.ndarray] = None,
               aux_fitness: Optional[np.ndarray] = None,
               rng: Optional[np.random.Generator] = None, **params: Any) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()
        if not isinstance(model, MarkovNetworkModel):
            raise TypeError("SampleKikuchi requires a MarkovNetworkModel (MN-EDA).")
        cardinality = np.asarray(cardinality, dtype=int)
        m = int(params.get("n_samples", self.n_samples))
        if self.n_iterations is None:
            n_iters = max(1, int(self.IT * n_vars * np.log(max(2, n_vars))))
        else:
            n_iters = int(self.n_iterations)

        if self.exact_if_chordal and params.get("init_pop") is None:
            plan = _chordal_plan(model, cardinality)
            if plan is not None:
                return _sample_chordal(plan, model, m, n_vars, cardinality, rng)

        init_pop = params.get("init_pop")
        if init_pop is not None:
            # chains start from the given solutions (e.g. the current population) instead of random ones
            pop = np.array(init_pop, dtype=int, copy=True)
            if pop.ndim != 2 or pop.shape[1] != n_vars:
                raise ValueError(
                    f"init_pop must have shape (m, {n_vars}), got {pop.shape}"
                )
            if pop.size > 0 and (np.any(pop < 0) or np.any(pop >= cardinality[None, :])):
                raise ValueError("init_pop contains values outside [0, cardinality)")
            m = pop.shape[0]
        else:
            # Initial state (paper In=0: random).
            pop = np.empty((m, n_vars), dtype=int)
            for j in range(n_vars):
                pop[:, j] = rng.integers(0, int(cardinality[j]), size=m)

        if self.use_c and has_c_gibbs() and hasattr(c_gibbs, "c_kikuchi_gibbs"):
            pop = np.ascontiguousarray(pop, dtype=np.int64)
            c_gibbs.c_kikuchi_gibbs(pop, *_flatten_regions(model, cardinality), int(n_iters),
                                    bool(self.random_order), int(rng.integers(1, 2 ** 62)))
            return pop

        per_var = _region_index_tables(model, cardinality)

        for _ in range(n_iters):
            order = (rng.permutation(n_vars) if self.random_order
                     else np.arange(n_vars))
            for i in order:
                k_i = int(cardinality[i])
                # logits[:, v] = sum_{R ni i} c_R * log p(x_R with x_i = v)
                logits = np.zeros((m, k_i), dtype=float)
                for rv, acc, table, c_R, pos in per_var[i]:
                    cfg = pop[:, rv]                      # (m, |R|), current config
                    base = cfg @ acc - cfg[:, pos] * acc[pos]      # index with i=0
                    # index for each candidate value v of X_i (m, k_i)
                    idx_all = base[:, None] + np.arange(k_i)[None, :] * acc[pos]
                    logits += c_R * np.log(table[idx_all] + _TINY)
                logits -= logits.max(axis=1, keepdims=True)         # softmax (stable)
                probs = np.exp(logits)
                probs /= probs.sum(axis=1, keepdims=True)
                pop[:, i] = self._vectorized_choice(probs, rng)
        return pop


# --------------------------------------------------------------------------- #
# Exact sampling when the region decomposition is chordal (junction tree)
# --------------------------------------------------------------------------- #
def _chordal_plan(model: MarkovNetworkModel, cardinality: np.ndarray):
    """Calibrated junction-tree sampling plan, or None when not chordal.

    Caches only structural index maps (keyed on regions + cardinalities); table
    values and counting numbers are re-read on every ``sample()`` call.
    """
    meta = model.metadata
    regions = [tuple(int(v) for v in np.asarray(r)) for r in model.structure]
    card_arr = np.asarray(cardinality, dtype=int)
    fingerprint = (tuple(regions), tuple(int(c) for c in card_arr))
    cached = meta.get("_chordal_plan")
    if cached is not None and cached[0] == fingerprint:
        return cached[1]
    from pateda.learning.mnkikuchi import is_chordal_decomposition
    import networkx as nx
    n_vars = len(card_arr)
    plan = None
    if regions and is_chordal_decomposition(regions, n_vars):
        sets = [frozenset(r) for r in regions]
        keep = [i for i, r in enumerate(sets) if not any(r < t for t in sets)]
        # Assign every region (maximal or sub-region) to one containing maximal clique
        assigned: dict = {u: [] for u in keep}
        for r_idx, r_set in enumerate(sets):
            for u in keep:
                if r_set <= sets[u]:
                    assigned[u].append(r_idx)
                    break
        # Clique tree = maximum-weight spanning forest of the intersection graph
        G = nx.Graph()
        G.add_nodes_from(keep)
        for a in range(len(keep)):
            for b in range(a + 1, len(keep)):
                w = len(sets[keep[a]] & sets[keep[b]])
                if w > 0:
                    G.add_edge(keep[a], keep[b], weight=w)
        forest = nx.maximum_spanning_tree(G)
        # Precompute per-clique config grids and region->clique index mappings
        clique_info = {}
        for u in keep:
            r = regions[u]
            card_r = card_arr[np.asarray(r, dtype=int)]
            n_cfg = int(np.prod(card_r))
            acc_u = find_acc_card(len(r), card_r)
            pos_u = {v: i for i, v in enumerate(r)}
            # Decode all configurations of clique u (shape (n_cfg, |r|))
            cfg_u = np.zeros((n_cfg, len(r)), dtype=np.int64)
            for j in range(len(r)):
                cfg_u[:, j] = (np.arange(n_cfg) // acc_u[j]) % card_r[j]
            reg_maps = []
            for r_idx in assigned[u]:
                sub_r = regions[r_idx]
                sub_acc = find_acc_card(len(sub_r), card_arr[np.asarray(sub_r, dtype=int)])
                sub_cols = [pos_u[v] for v in sub_r]
                idx_map = cfg_u[:, sub_cols] @ sub_acc
                reg_maps.append((r_idx, idx_map))
            clique_info[u] = (r, card_r, acc_u, pos_u, cfg_u, n_cfg, reg_maps)

        plan = []
        done_vars: set = set()
        for comp in nx.connected_components(forest):
            root = min(comp)
            parent_of = {root: None}
            bfs_order = list(nx.dfs_preorder_nodes(forest, root))
            for u in bfs_order:
                for nb in forest.neighbors(u):
                    if nb not in parent_of:
                        parent_of[nb] = u
            for u in bfs_order:
                r, card_r, acc_u, pos_u, cfg_u, n_cfg, reg_maps = clique_info[u]
                par = parent_of[u]
                sep = tuple(v for v in r if v in done_vars)
                new = tuple(v for v in r if v not in done_vars)
                # Separator index maps for upward message passing (child u -> parent par)
                if par is not None and sep:
                    sep_cards = card_arr[np.asarray(sep, dtype=int)]
                    sep_acc_msg = find_acc_card(len(sep), sep_cards)
                    n_sep_cfg = int(np.prod(sep_cards))
                    u_sep_idx = cfg_u[:, [pos_u[v] for v in sep]] @ sep_acc_msg
                    _, _, _, pos_p, cfg_p, _, _ = clique_info[par]
                    p_sep_idx = cfg_p[:, [pos_p[v] for v in sep]] @ sep_acc_msg
                else:
                    n_sep_cfg = 0
                    u_sep_idx = None
                    p_sep_idx = None
                # Sampling index maps (for downward ancestral sampling of new given sep)
                if new:
                    new_cards = [int(card_arr[v]) for v in new]
                    cfg_new = np.zeros((int(np.prod(new_cards)), len(new)), dtype=np.int64)
                    for j in range(len(new)):
                        rep = int(np.prod(new_cards[:j])) if j else 1
                        cfg_new[:, j] = (np.arange(cfg_new.shape[0]) // rep) % new_cards[j]
                    offsets = cfg_new @ np.array([acc_u[pos_u[v]] for v in new], dtype=np.int64)
                else:
                    cfg_new = None
                    offsets = None
                plan.append((
                    u, par, n_cfg, reg_maps, n_sep_cfg, u_sep_idx, p_sep_idx,
                    np.array(sep, dtype=int), np.array(new, dtype=int),
                    np.array([acc_u[pos_u[v]] for v in sep], dtype=np.int64),
                    offsets, cfg_new,
                ))
                done_vars |= set(new)
    meta["_chordal_plan"] = (fingerprint, plan)
    return plan


def _sample_chordal(plan, model: MarkovNetworkModel, m: int, n_vars: int,
                    cardinality: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Exact ancestral sampling from the calibrated Kikuchi junction tree (O(m * n))."""
    counts = model.metadata.get("counting_numbers")
    # 1. Build unnormalized clique potentials psi_u(x_{C_u}) = prod_{R -> u} (p_R + _TINY)^{c_R}
    psi: dict = {}
    for u, _par, n_cfg, reg_maps, *_ in plan:
        log_p = np.zeros(n_cfg, dtype=float)
        for r_idx, idx_map in reg_maps:
            c_r = float(counts[r_idx]) if counts is not None else 1.0
            if c_r == 0.0:
                continue
            tab = np.asarray(model.parameters[r_idx], dtype=float).ravel(order="F")
            if not np.all(np.isfinite(tab)) or np.any(tab < 0):
                raise ValueError("Kikuchi region table contains negative or non-finite values")
            log_p += c_r * np.log(tab[idx_map] + _TINY)
        log_p -= log_p.max()
        psi[u] = np.exp(log_p)

    # 2. Upward sum-product pass (leaves -> roots) so root/parent potentials carry exact Kikuchi marginals
    for u, par, _n_cfg, _reg_maps, n_sep_cfg, u_sep_idx, p_sep_idx, *_ in reversed(plan):
        if par is not None and n_sep_cfg > 0:
            msg = np.bincount(u_sep_idx, weights=psi[u], minlength=n_sep_cfg)
            msum = float(msg.sum())
            if msum > 0.0:
                msg /= msum
            else:
                msg = np.full(n_sep_cfg, 1.0 / n_sep_cfg)
            psi[par] = psi[par] * msg[p_sep_idx]
            psum = float(psi[par].sum())
            if psum > 0.0:
                psi[par] /= psum

    # 3. Downward ancestral sampling (roots -> leaves)
    pop = np.zeros((m, n_vars), dtype=int)
    for u, _par, _n_cfg, _reg_maps, _n_sep, _u_sep, _p_sep, sep, new, sep_acc, offsets, cfg_new in plan:
        if len(new) == 0:
            continue
        table = psi[u]
        base = (pop[:, sep] @ sep_acc) if len(sep) else np.zeros(m, dtype=np.int64)
        probs = table[base[:, None] + offsets[None, :]]
        tot = probs.sum(axis=1, keepdims=True)
        bad = (tot[:, 0] <= 0)
        if bad.any():
            probs[bad] = 1.0
            tot = probs.sum(axis=1, keepdims=True)
        cdf = np.cumsum(probs / tot, axis=1)
        top = cdf[:, -1]
        r = np.minimum(rng.random(m) * top, np.nextafter(top, 0.0))
        pick = (r[:, None] < cdf).argmax(axis=1)
        pop[:, new] = cfg_new[pick]
    return pop
