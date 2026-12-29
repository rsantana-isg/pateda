"""MPC machinery for the JTS family: shared bridge, aligned MPC rows, multi-MPC.

``JTSBridge`` is a plain mutable object shared by the sampler wrapper, the
replacement wrapper and the learner of one EDA.  It lets the learner see the
previous generation's MPC row and its fitness without touching ``core/eda.py``
and without any extra fitness evaluation.

``SampleJTSWithMPC`` generalises :class:`~pateda.sampling.bounded_bn_mpc.SampleBNWithMPC`:
``m`` model-derived "global" rows occupy rows ``0..m-1`` of the offspring, and
(``align=True``) the remaining rows ``j >= m`` derive from ``aux_pop[j]`` so that a
parent-offspring replacement pairs every offspring with its real parent.  With
``m=1, kind='single', align=False`` it reproduces ``SampleBNWithMPC`` exactly.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from pateda.core.components import SamplingMethod
from pateda.sampling.bounded_bn_mpc import _bn_family_factors, mpc_from_bn


@dataclass
class JTSBridge:
    """State shared between the components of one JTS EDA (see module docstring)."""

    mpc_solution: Optional[np.ndarray] = None
    mpc_fitness: Optional[float] = None
    n_mpc: int = 0
    full_idx: Optional[np.ndarray] = None
    k_used: Optional[int] = None
    rho_used: Optional[float] = None
    trace: List[Dict[str, Any]] = field(default_factory=list)
    learn_trace: List[Dict[str, Any]] = field(default_factory=list)
    n_mpc_calls: int = 0
    generation: int = 0
    best_so_far: Optional[float] = None
    stagnant: int = 0
    improved: bool = False
    mpc_row: Optional[int] = None       # row holding the MPC (worst-slot rule), else None
    n_mpc_in_pop: int = 0               # generations where the MPC was already in the population
    n_mpc_inserted: int = 0
    model_ref: Any = None               # model that produced the current offspring (BHC variants)
    sel_pop: Optional[np.ndarray] = None # selected population from the latest learn() step
    bhc_rec: Optional[Dict[str, Any]] = None    # per-generation BHC statistics, merged into the trace
    split: Any = None                   # OperatorSplit of the adaptive full / partial / BHC split (OSPLIT variants)
    op_alloc: Any = None                # (n_full, n_partial, n_bhc) of the current generation

    def reset(self) -> None:
        self.mpc_solution = None
        self.mpc_fitness = None
        self.n_mpc = 0
        self.full_idx = None
        self.k_used = None
        self.rho_used = None
        self.trace = []
        self.learn_trace = []
        self.n_mpc_calls = 0
        self.generation = 0
        self.best_so_far = None
        self.stagnant = 0
        self.improved = False
        self.mpc_row = None
        self.n_mpc_in_pop = 0
        self.n_mpc_inserted = 0
        self.model_ref = None
        self.sel_pop = None
        self.bhc_rec = None


class _ConstrainedBNMPC:
    """Exact MPC of a bounded-treewidth BN under evidence / value exclusions.

    Constraints are imposed by (almost) zeroing entries of the family tables
    before one junction-tree max-product, so each call costs one exact MPC.
    """

    def __init__(self, n_vars, model, cardinality):
        self.n_vars = n_vars
        self.card = np.asarray(cardinality)
        self.cliques, self.tables = _bn_family_factors(n_vars, model, self.card)
        order = (model.metadata.get("order")
                 if isinstance(getattr(model, "metadata", None), dict) else None)
        self.elim = (list(order)[::-1]
                     if order is not None and len(order) == n_vars else None)
        self.family = [list(c) for c in self.cliques]
        self._var_factors = {v: [] for v in range(n_vars)}
        for ci, c in enumerate(self.cliques):
            for a, v in enumerate(c):
                self._var_factors[v].append((ci, a))

    def solve(self, fixed=None, forbid=None):
        """MPC with ``fixed = {var: value}`` clamped and ``forbid = {var: value}``
        excluded.  Returns ``(x, log_p)``."""
        from pateda.inference.max_product_mpc import (
            max_product_mpc_cliques, MPCIntractable)
        tables = list(self.tables)
        touched = {}

        def _get(ci):
            if ci not in touched:
                touched[ci] = np.array(tables[ci], dtype=float, copy=True).reshape(
                    [int(self.card[u]) for u in self.cliques[ci]])
            return touched[ci]

        for var, val in (fixed or {}).items():
            for ci, a in self._var_factors[var]:
                T = _get(ci)
                sl = [slice(None)] * T.ndim
                for other in range(int(self.card[var])):
                    if other != val:
                        sl[a] = other
                        T[tuple(sl)] = 1e-300
        for var, val in (forbid or {}).items():
            for ci, a in self._var_factors[var]:
                T = _get(ci)
                sl = [slice(None)] * T.ndim
                sl[a] = val
                T[tuple(sl)] = 1e-300
        for ci, T in touched.items():
            tables[ci] = T
        try:
            return max_product_mpc_cliques(
                self.cliques, tables, self.card, elimination_order=self.elim)
        except MPCIntractable:
            return max_product_mpc_cliques(
                self.cliques, tables, self.card, order_method="min_fill")


def kbest_bn(n_vars, model, cardinality, m, rng=None, n_part=None):
    """Top-``m`` configurations of a bounded-treewidth BN (Nilsson/Lawler partitioning).

    Every constrained MAP is an exact junction-tree max-product, so with
    ``n_part=None`` the result is the exact top-``m``.  ``n_part`` limits the
    number of partition positions explored per refinement (random subset), which
    makes it approximate but ``O(n_part * m)`` max-products instead of ``O(n * m)``.
    """
    import heapq
    rng = rng if rng is not None else np.random.default_rng()
    eng = _ConstrainedBNMPC(n_vars, model, cardinality)
    card = np.asarray(cardinality)
    order = list(range(n_vars))
    x1, lp1 = eng.solve()
    out = [x1]
    seen = {tuple(x1.tolist())}
    heap: list = []
    counter = 0

    def push(ref, start):
        nonlocal counter
        positions = list(range(start, n_vars))
        if n_part is not None and len(positions) > n_part:
            positions = sorted(rng.choice(positions, size=n_part, replace=False).tolist())
        for pos in positions:
            v = order[pos]
            fixed = {order[j]: int(ref[order[j]]) for j in range(pos)}
            best = None
            for alt in range(int(card[v])):
                if alt == int(ref[v]):
                    continue
                f2 = dict(fixed)
                f2[v] = alt
                x, lp = eng.solve(fixed=f2)
                if best is None or lp > best[1]:
                    best = (x, lp)
            if best is not None:
                heapq.heappush(heap, (-best[1], counter, best[0].tolist(), pos))
                counter += 1

    push(x1, 0)
    while len(out) < m and heap:
        neg, _, cand, pos = heapq.heappop(heap)
        key = tuple(cand)
        if key in seen:
            continue
        seen.add(key)
        c = np.asarray(cand, dtype=int)
        out.append(c)
        push(c, pos)
    return np.asarray(out, dtype=int)


def clamped_mpcs(n_vars, model, cardinality, m, parents, rng, max_tries=None):
    """The MPC plus up to ``m-1`` distinct conditional MPCs, each with one random
    family ``{Pa(v), v}`` clamped to the values it takes in a random row of
    ``parents``."""
    eng = _ConstrainedBNMPC(n_vars, model, cardinality)
    x1, _ = eng.solve()
    out = [x1]
    seen = {tuple(x1.tolist())}
    tries = 0
    max_tries = max_tries if max_tries is not None else 3 * max(m - 1, 0)
    parents = np.asarray(parents)
    while len(out) < m and tries < max_tries:
        tries += 1
        v = int(rng.integers(n_vars))
        row = parents[int(rng.integers(len(parents)))]
        fixed = {u: int(row[u]) for u in eng.family[v]}
        x, _ = eng.solve(fixed=fixed)
        key = tuple(x.tolist())
        if key not in seen:
            seen.add(key)
            out.append(x)
    return np.asarray(out, dtype=int)


class SampleJTSWithMPC(SamplingMethod):
    """Model-derived global rows (MPC / multi-MPC) + rows from a base sampler.

    Parameters
    ----------
    base_sampler : SamplingMethod
        Produces the non-MPC rows (``n_samples - m`` of them).
    m : int
        Number of global rows (>=1).
    kind : {'single', 'kmpc', 'clamp'}
        ``single``: the exact MPC only (``m`` is forced to 1).  ``kmpc``: the m
        most probable configurations.  ``clamp``: the MPC plus m-1 conditional
        MPCs, each with one random family clamped to a random good parent.
    align : bool
        If True the base sampler receives ``aux_pop[m:]`` so offspring ``j`` is
        derived from parent ``j`` (correct pairing for parent-offspring
        replacement).  If False it receives the whole ``aux_pop`` (legacy
        behaviour of ``SampleBNWithMPC``: offspring ``j+1`` derives from parent ``j``).
    n_part : int or None
        ``kmpc`` only: partition positions explored per refinement.
    """

    def __init__(self, base_sampler, n_samples, m=1, kind="single", align=True,
                 bridge: Optional[JTSBridge] = None, mpc_order="min_degree",
                 n_part=None, parent_ratio=0.5):
        if kind not in ("single", "kmpc", "clamp"):
            raise ValueError(f"unknown MPC kind {kind!r}")
        self.base = base_sampler
        self.n_samples = int(n_samples)
        self.m = 1 if kind == "single" else max(1, int(m))
        self.kind = kind
        self.align = bool(align)
        self.bridge = bridge
        self.mpc_order = mpc_order
        self.n_part = n_part
        self.parent_ratio = float(parent_ratio)

    def _global_rows(self, n_vars, model, card, aux_pop, aux_fitness, rng):
        if self.m == 1:
            return mpc_from_bn(n_vars, model, card, self.mpc_order).reshape(1, n_vars)
        if self.kind == "kmpc":
            return kbest_bn(n_vars, model, card, self.m, rng=rng, n_part=self.n_part)
        pool = np.asarray(aux_pop)
        if aux_fitness is not None:
            f = np.ravel(np.asarray(aux_fitness, dtype=float)[:, 0]
                         if np.ndim(aux_fitness) == 2 else aux_fitness)
            top = np.argsort(-f, kind="stable")[: max(1, int(len(f) * self.parent_ratio))]
            pool = pool[top]
        return clamped_mpcs(n_vars, model, card, self.m, pool, rng)

    def sample(self, n_vars, model, cardinality, aux_pop=None, aux_fitness=None,
               rng=None, **params):
        if rng is None:
            rng = np.random.default_rng()
        n = int(params.get("n_samples", self.n_samples))
        card = np.asarray(cardinality)
        rows = self._global_rows(n_vars, model, card, aux_pop, aux_fitness, rng)[:n]
        m_eff = rows.shape[0]
        if self.bridge is not None:
            self.bridge.mpc_solution = rows[0].copy()
            self.bridge.n_mpc = m_eff
            self.bridge.n_mpc_calls += 1
        if n <= m_eff:
            return rows.astype(int)
        sub = {k: v for k, v in params.items() if k != "n_samples"}
        if self.align and aux_pop is not None:
            aux_b = np.asarray(aux_pop)[m_eff:]
            fit_b = None if aux_fitness is None else np.asarray(aux_fitness)[m_eff:]
        else:
            aux_b, fit_b = aux_pop, aux_fitness
        rest = self.base.sample(n_vars, model, card, aux_pop=aux_b, aux_fitness=fit_b,
                                rng=rng, n_samples=n - m_eff, **sub)
        if self.bridge is not None and self.bridge.full_idx is not None:
            self.bridge.full_idx = np.asarray(self.bridge.full_idx) + m_eff
        return np.vstack([rows.astype(int), np.asarray(rest).astype(int)])


class SampleBNWithMultiMPC(SampleJTSWithMPC):
    """Alias with ``kind='kmpc'`` default for the multi-MPC proposal."""

    def __init__(self, base_sampler, n_samples, m=3, kind="kmpc", **kw):
        super().__init__(base_sampler, n_samples, m=m, kind=kind, **kw)


class SampleMPCWorstSlot(SamplingMethod):
    """Base sampler + the exact MPC, evaluated only if new, in the worst slot.

    1. ``base_sampler`` produces one offspring per population row (row ``i`` derived
       from parent ``i``, as parent-offspring replacement requires).
    2. The model's exact MPC is computed.  If it is already a member of the population
       it is discarded (its known fitness is still published for the learner).
    3. Otherwise the offspring of the worst-fitness slot is *replaced* by the MPC (no
       further mutation).  Parent-offspring replacement then keeps the MPC only if it
       beats that worst solution.  The number of evaluations per generation is thus
       exactly ``n_samples``.

    The bridge receives ``mpc_solution``, ``mpc_row`` (``None`` if discarded) and, when
    discarded, ``mpc_fitness``; ``BridgeReplacement`` fills ``mpc_fitness`` for an
    inserted MPC after evaluation.
    """

    def __init__(self, base_sampler, n_samples, bridge: Optional[JTSBridge] = None,
                 mpc_order="min_degree"):
        self.base = base_sampler
        self.n_samples = int(n_samples)
        self.bridge = bridge
        self.mpc_order = mpc_order

    def sample(self, n_vars, model, cardinality, aux_pop=None, aux_fitness=None,
               rng=None, **params):
        if rng is None:
            rng = np.random.default_rng()
        card = np.asarray(cardinality)
        rows = np.asarray(self.base.sample(
            n_vars, model, card, aux_pop=aux_pop, aux_fitness=aux_fitness, rng=rng,
            **params)).astype(int)
        mpc = np.asarray(mpc_from_bn(n_vars, model, card, self.mpc_order)).astype(int)
        b = self.bridge
        if b is not None:
            b.mpc_solution = mpc.copy()
            b.n_mpc = 0
            b.n_mpc_calls += 1
            b.mpc_row = None
        if aux_pop is None or aux_fitness is None:
            return rows
        pop = np.asarray(aux_pop)
        f = np.asarray(aux_fitness, dtype=float)
        f = f.mean(axis=1) if f.ndim == 2 else f.reshape(-1)
        present = np.where((pop == mpc).all(axis=1))[0]
        if present.size:
            if b is not None:
                b.mpc_fitness = float(f[present[0]])
                b.n_mpc_in_pop += 1
            return rows
        w = int(np.argmin(f))
        if w < rows.shape[0]:
            rows[w] = mpc
            if b is not None:
                b.mpc_row = w
                b.n_mpc_inserted += 1
        return rows


class SampleSubsetParents(SamplingMethod):
    """Generate ``m < pop`` offspring: the parents of the partial rows are ``m`` distinct
    population members drawn uniformly at random.

    Wraps a sampler built for ``m`` rows (typically ``SampleJTSWithMPC`` around the hybrid
    sampler).  It also publishes the model that produced the offspring in
    ``bridge.model_ref`` so that the BHC stage can use it after evaluation.
    """

    def __init__(self, base_sampler, m: int, bridge: Optional[JTSBridge] = None,
                 parents: str = "rand"):
        if parents != "rand":
            raise ValueError("only uniformly random parents ('rand') are implemented")
        self.base = base_sampler
        self.m = int(m)
        self.bridge = bridge
        self.parents = parents

    def sample(self, n_vars, model, cardinality, aux_pop=None, aux_fitness=None,
               rng=None, **params):
        if rng is None:
            rng = np.random.default_rng()
        if self.bridge is not None:
            self.bridge.model_ref = model
        params = {k: v for k, v in params.items() if k != "n_samples"}
        if aux_pop is None:
            return self.base.sample(n_vars, model, cardinality, aux_pop=None, aux_fitness=None,
                                    rng=rng, n_samples=self.m, **params)
        pop = np.asarray(aux_pop)
        idx = rng.choice(pop.shape[0], size=min(self.m, pop.shape[0]), replace=False)
        fit = None if aux_fitness is None else np.asarray(aux_fitness)[idx]
        return self.base.sample(n_vars, model, cardinality, aux_pop=pop[idx], aux_fitness=fit,
                                rng=rng, n_samples=self.m, **params)
