"""
Data-free contact-graph Markov random field problem.

Energy model::

    E(x) = sum_i h_i(x_i) + sum_{(i,j) in G} J_ij(x_i, x_j)

with user-supplied unary tables ``h_i`` (length ``r_i``) and pairwise tables
``J_ij`` (shape ``r_i x r_j``) on the edges of a contact graph ``G``.  This is the
common form of residue-contact protein energies (e.g. Miyazawa-Jernigan-type
potentials on a contact map) and of side-chain placement (rotamer) energies.

No biological data is bundled: pateda only provides the container, a vectorised
evaluator and synthetic instance generators.  See ``examples/10_benchmark_problems``
for how to load contact potentials or rotamer tables from external packages.

pateda maximises fitness, so :meth:`ContactGraphMRFProblem.evaluate` returns
``-E(x)`` (``minimize=True`` returns ``E``).  :attr:`interaction_matrix` is the
symmetric 0/1 matrix with unit diagonal expected by ``TreeEDAR``, ``MNFDAR``,
``MNFDAGR`` and ``IntFDA``.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


class ContactGraphMRFProblem:
    """Pairwise MRF energy on a contact graph with per-variable cardinalities.

    Parameters
    ----------
    cardinality : sequence of int
        Number of states ``r_i`` of every variable.
    unary : sequence of array-like, optional
        ``unary[i]`` has length ``r_i``.  ``None`` means zero unary terms.
    pairwise : dict ``{(i, j): array (r_i, r_j)}``
        Pairwise energy tables for the edges of the contact graph (``i != j``).
        An edge given as ``(j, i)`` with ``j > i`` is transposed to ``(i, j)``;
        giving both orientations of the same edge is an error.
    """

    def __init__(self, cardinality: Sequence[int],
                 unary: Optional[Sequence[Optional[np.ndarray]]] = None,
                 pairwise: Optional[Dict[Tuple[int, int], np.ndarray]] = None):
        card = np.asarray(cardinality, dtype=np.int64)
        if card.ndim != 1 or card.size == 0 or np.any(card < 1):
            raise ValueError("cardinality must be a non-empty 1-D sequence of integers >= 1")
        self.cardinality = card
        self.n_vars = int(card.size)

        # ---- unary terms (flat, with offsets) --------------------------------
        self._u_off = np.concatenate([[0], np.cumsum(card)]).astype(np.int64)
        flat_u = np.zeros(int(self._u_off[-1]), dtype=float)
        if unary is not None:
            if len(unary) != self.n_vars:
                raise ValueError("unary must have one entry per variable")
            for i, h in enumerate(unary):
                if h is None:
                    continue
                h = np.asarray(h, dtype=float)
                if h.shape != (int(card[i]),):
                    raise ValueError(f"unary[{i}] must have shape ({int(card[i])},), got {h.shape}")
                flat_u[self._u_off[i]:self._u_off[i + 1]] = h
        self._unary_flat = flat_u

        # ---- pairwise terms ---------------------------------------------------
        edges: Dict[Tuple[int, int], np.ndarray] = {}
        for (a, b), tab in (pairwise or {}).items():
            a, b = int(a), int(b)
            if a == b:
                raise ValueError(f"self-loop ({a}, {b}) is not allowed (use unary terms)")
            if not (0 <= a < self.n_vars and 0 <= b < self.n_vars):
                raise ValueError(f"edge ({a}, {b}) out of range for n_vars={self.n_vars}")
            tab = np.asarray(tab, dtype=float)
            if a > b:
                a, b, tab = b, a, tab.T
            if tab.shape != (int(card[a]), int(card[b])):
                raise ValueError(
                    f"pairwise[({a}, {b})] must have shape ({int(card[a])}, {int(card[b])}), got {tab.shape}"
                )
            if (a, b) in edges:
                raise ValueError(f"edge ({a}, {b}) given twice")
            edges[(a, b)] = tab
        for tab in list(edges.values()) + [self._unary_flat]:
            if not np.all(np.isfinite(tab)):
                raise ValueError("energy tables must be finite")

        self.edges: List[Tuple[int, int]] = sorted(edges)
        self.edge_i = np.array([e[0] for e in self.edges], dtype=np.int64)
        self.edge_j = np.array([e[1] for e in self.edges], dtype=np.int64)
        self._tables = [edges[e] for e in self.edges]
        sizes = np.array([t.size for t in self._tables], dtype=np.int64)
        self._p_off = np.concatenate([[0], np.cumsum(sizes)])[:-1].astype(np.int64) if len(sizes) else np.empty(0, np.int64)
        self._pair_flat = (np.concatenate([t.ravel() for t in self._tables])
                           if self._tables else np.empty(0, dtype=float))
        self._edge_rj = card[self.edge_j] if len(self.edges) else np.empty(0, dtype=np.int64)

    # ------------------------------------------------------------------ API
    @property
    def n_edges(self) -> int:
        return len(self.edges)

    @property
    def interaction_matrix(self) -> np.ndarray:
        """Symmetric 0/1 matrix with unit diagonal (contact graph + identity)."""
        m = np.eye(self.n_vars, dtype=int)
        if self.n_edges:
            m[self.edge_i, self.edge_j] = 1
            m[self.edge_j, self.edge_i] = 1
        return m

    def _check(self, pop: np.ndarray) -> np.ndarray:
        pop = np.asarray(pop)
        if pop.ndim == 1:
            pop = pop[None, :]
        if pop.ndim != 2 or pop.shape[1] != self.n_vars:
            raise ValueError(f"expected shape (m, {self.n_vars}), got {pop.shape}")
        pop = pop.astype(np.int64, copy=False)
        if pop.size and (pop.min() < 0 or np.any(pop >= self.cardinality[None, :])):
            raise ValueError("population contains values outside [0, cardinality)")
        return pop

    def energy(self, pop: np.ndarray) -> np.ndarray:
        """Energy ``E(x)`` of every row of ``pop`` (vectorised, any cardinalities)."""
        pop = self._check(pop)
        e = self._unary_flat[self._u_off[:-1][None, :] + pop].sum(axis=1)
        if self.n_edges:
            idx = (self._p_off[None, :]
                   + pop[:, self.edge_i] * self._edge_rj[None, :]
                   + pop[:, self.edge_j])
            e = e + self._pair_flat[idx].sum(axis=1)
        return e

    def evaluate(self, pop: np.ndarray, minimize: bool = False) -> np.ndarray:
        """Fitness ``-E(x)`` (maximised by pateda); ``minimize=True`` returns ``E(x)``."""
        e = self.energy(pop)
        return e if minimize else -e

    evaluate_population = evaluate

    def __call__(self, x: np.ndarray) -> float:
        """Single-solution fitness ``-E(x)``."""
        return float(self.evaluate(np.asarray(x)[None, :])[0])

    def exhaustive_minimum(self, max_states: int = 2_000_000) -> Tuple[np.ndarray, float]:
        """Exact ground state by enumeration (small instances only, for tests)."""
        total = int(np.prod(self.cardinality.astype(object)))
        if total > max_states:
            raise ValueError(f"search space has {total} states (> max_states={max_states})")
        grids = np.indices(tuple(int(c) for c in self.cardinality)).reshape(self.n_vars, -1).T
        e = self.energy(grids)
        k = int(np.argmin(e))
        return grids[k].copy(), float(e[k])

    # ------------------------------------------------------- constructors
    @classmethod
    def from_contact_potentials(cls, contacts: Iterable[Tuple[int, int]], potential: np.ndarray,
                                residues: Sequence[int], cardinality: Optional[int] = None,
                                unary: Optional[np.ndarray] = None) -> "ContactGraphMRFProblem":
        """Build an instance from a contact map and a user-supplied residue-pair potential.

        ``potential[a, b]`` is the contact energy of residue types ``a`` and ``b`` (e.g. a
        20x20 Miyazawa-Jernigan matrix loaded from an external package) and variable ``k`` is the
        residue type placed at contact-graph node ``k``.  ``residues`` is only used to size the
        variables when ``cardinality`` is not given (``len(residues)`` nodes, ``potential.shape[0]``
        types each).
        """
        potential = np.asarray(potential, dtype=float)
        if potential.ndim != 2 or potential.shape[0] != potential.shape[1]:
            raise ValueError("potential must be a square matrix")
        r = int(cardinality) if cardinality is not None else potential.shape[0]
        if r != potential.shape[0]:
            raise ValueError("cardinality must equal potential.shape[0]")
        n = len(residues)
        pair = {}
        for (a, b) in contacts:
            a, b = int(a), int(b)
            if a == b:
                continue
            key = (min(a, b), max(a, b))
            if key in pair:
                continue
            pair[key] = potential if a < b else potential.T
        if unary is None:
            uu = None
        else:
            u_arr = np.asarray(unary, dtype=float)
            uu = [u_arr[i] for i in range(n)] if u_arr.ndim == 2 and u_arr.shape[0] == n else [u_arr] * n
        return cls([r] * n, uu, pair)

    @classmethod
    def random_instance(cls, n_vars: int, cardinality, edge_prob: float = 0.2,
                        scale: float = 1.0, seed: Optional[int] = None) -> "ContactGraphMRFProblem":
        """Synthetic Erdos-Renyi contact graph with Gaussian energy tables."""
        rng = np.random.default_rng(seed)
        card = (np.full(n_vars, int(cardinality)) if np.isscalar(cardinality)
                else np.asarray(cardinality, dtype=int))
        if card.shape != (n_vars,):
            raise ValueError(f"cardinality must have length {n_vars}, got {card.shape}")
        unary = [rng.normal(0, scale, int(c)) for c in card]
        pair = {}
        for i in range(n_vars):
            for j in range(i + 1, n_vars):
                if rng.random() < edge_prob:
                    pair[(i, j)] = rng.normal(0, scale, (int(card[i]), int(card[j])))
        return cls(card, unary, pair)

    @classmethod
    def lattice_instance(cls, side: int, cardinality, scale: float = 1.0,
                         seed: Optional[int] = None, periodic: bool = False) -> "ContactGraphMRFProblem":
        """Synthetic ``side x side`` grid contact graph with Gaussian energy tables."""
        rng = np.random.default_rng(seed)
        n = side * side
        card = (np.full(n, int(cardinality)) if np.isscalar(cardinality)
                else np.asarray(cardinality, dtype=int))
        if card.shape != (n,):
            raise ValueError(f"cardinality must have length {n}, got {card.shape}")
        unary = [rng.normal(0, scale, int(c)) for c in card]
        pair = {}
        for r in range(side):
            for c in range(side):
                a = r * side + c
                nbrs = []
                if c + 1 < side or (periodic and side > 2):
                    nbrs.append(r * side + (c + 1) % side)
                if r + 1 < side or (periodic and side > 2):
                    nbrs.append(((r + 1) % side) * side + c)
                for b in nbrs:
                    key = (min(a, b), max(a, b))
                    if key not in pair and a != b:
                        pair[key] = rng.normal(0, scale, (int(card[key[0]]), int(card[key[1]])))
        return cls(card, unary, pair)


def create_contact_graph_mrf_objective_function(problem: ContactGraphMRFProblem):
    """Return ``f(x) -> -E(x)`` (pateda maximises) with batch support via ``f.evaluate_population``."""
    def f(x):
        x = np.asarray(x)
        out = problem.evaluate(x)
        return float(out[0]) if x.ndim == 1 else out
    f.evaluate_population = problem.evaluate
    f.problem = problem
    return f
