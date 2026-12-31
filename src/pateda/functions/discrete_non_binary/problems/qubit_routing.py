"""
Problem E -- qubit routing / layout synthesis as a discrete-EDA problem
(``docs/QAS_EDA_suitability_analysis_extended.md``).

Given a logical circuit made of two-qubit gates and a hardware **coupling graph**,
choose an initial placement of the logical qubits on physical qubits and a sequence
of SWAPs along coupling edges so that every two-qubit gate acts on adjacent physical
qubits, using as few SWAPs (extra CNOTs) or as little depth as possible.

The problem is purely combinatorial: no quantum simulator or statevector is needed.

Encoding (``cardinality`` is a vector)
--------------------------------------
``x = [layout_0, ..., layout_{L-1}, slot_0, ..., slot_{S-1}]``

* ``layout_q in {0..P-1}``  proposed physical qubit of logical qubit ``q``.  A
  proposal already taken is repaired to the next free physical qubit (cyclically),
  so every vector decodes to a valid injective placement.
* ``slot_s in {0..E}``      ``0`` = no operation, ``e > 0`` = SWAP along coupling
  edge ``e-1``.

Decoding executes the circuit **greedily in dependency order**: whenever the two
qubits of a front-layer gate are adjacent the gate is executed (at no cost); then the
slots are applied in order, each SWAP followed by another greedy flush.  Slots after
the last gate has been executed are ignored.  Hence every executed gate is legal by
construction; :func:`validate_route` re-checks a decoded route independently.

Fitness (maximised) is ``-(cost + penalty * n_unexecuted_gates)`` with ``cost`` either
the number of extra CNOTs (``3 * n_swaps``, ``metric="cnot"``/``"swaps"``) or the
schedule depth (``metric="depth"``; a SWAP takes three layers).  The penalty exceeds
any feasible cost, so every complete routing beats every incomplete one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SWAP_COST = 3     # a SWAP decomposes into three CNOTs


# --------------------------------------------------------------------------- #
# Coupling graphs
# --------------------------------------------------------------------------- #
def _norm_edges(edges: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out = sorted({(min(int(a), int(b)), max(int(a), int(b))) for a, b in edges if int(a) != int(b)})
    return out


def line_graph(n: int) -> List[Tuple[int, int]]:
    """Linear nearest-neighbour chain (e.g. an 8-qubit line)."""
    return [(i, i + 1) for i in range(n - 1)]


def ring_graph(n: int) -> List[Tuple[int, int]]:
    """Ring of ``n`` qubits (e.g. an 8-qubit octagon)."""
    return _norm_edges([(i, (i + 1) % n) for i in range(n)])


def grid_graph(rows: int, cols: int) -> List[Tuple[int, int]]:
    """``rows x cols`` square lattice (row-major numbering)."""
    e = []
    for r in range(rows):
        for c in range(cols):
            a = r * cols + c
            if c + 1 < cols:
                e.append((a, a + 1))
            if r + 1 < rows:
                e.append((a, a + cols))
    return _norm_edges(e)


def heavy_hex_graph(m: int = 1, n: int = 2) -> List[Tuple[int, int]]:
    """Heavy-hex lattice (the topology family of IBM Falcon/Heron devices): an ``m x n``
    hexagonal lattice with one extra qubit on every edge.  Needs ``networkx``."""
    import networkx as nx
    H = nx.hexagonal_lattice_graph(m, n)
    ids = {v: i for i, v in enumerate(sorted(H.nodes))}
    nxt = len(ids)
    e = []
    for a, b in H.edges:
        e += [(ids[a], nxt), (nxt, ids[b])]
        nxt += 1
    return _norm_edges(e)


# Small fixed devices.  The edge lists are the undirected coupling maps as commonly
# published in the layout-synthesis literature (Qiskit/SABRE/Zulehner et al.); verify them
# against the vendor documentation before using them in a publication.
COUPLING_GRAPHS: Dict[str, List[Tuple[int, int]]] = {
    # five-qubit "bowtie" shared by IBM QX2 and QX4 (directions ignored)
    "bowtie5": _norm_edges([(0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4)]),
    "ibmqx2": _norm_edges([(0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4)]),
    "ibmqx4": _norm_edges([(1, 0), (2, 0), (2, 1), (3, 2), (3, 4), (2, 4)]),
    # IBM QX5, 16 qubits (2 x 8 ladder-like)
    "ibmqx5": _norm_edges([(1, 0), (1, 2), (2, 3), (3, 14), (3, 4), (5, 4), (6, 5), (6, 11),
                           (6, 7), (7, 10), (8, 7), (9, 8), (9, 10), (11, 10), (12, 5),
                           (12, 11), (12, 13), (13, 4), (13, 14), (15, 0), (15, 2), (15, 14)]),
    # IBM Q20 Tokyo, 20 qubits (5 x 4 grid with diagonal links)
    "ibmq20_tokyo": _norm_edges([
        (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (1, 6), (1, 7), (2, 6), (2, 7), (3, 8), (3, 9),
        (4, 8), (4, 9), (5, 6), (6, 7), (7, 8), (8, 9), (5, 10), (5, 11), (6, 10), (6, 11),
        (7, 12), (7, 13), (8, 12), (8, 13), (9, 14), (10, 11), (11, 12), (12, 13), (13, 14),
        (10, 15), (11, 16), (11, 17), (12, 16), (12, 17), (13, 18), (13, 19), (14, 18),
        (14, 19), (15, 16), (16, 17), (17, 18), (18, 19)]),
    "line8": line_graph(8),          # Berkeley-style 8-qubit line
    "ring8": ring_graph(8),          # Rigetti Agave-style 8-qubit octagon
}


def coupling_graph(name: str, *args) -> List[Tuple[int, int]]:
    """Coupling edge list by name: a key of :data:`COUPLING_GRAPHS`, or ``line``/``ring``/
    ``grid``/``heavy_hex`` followed by their size arguments (``coupling_graph("grid", 3, 3)``)."""
    key = name.lower()
    if key in COUPLING_GRAPHS and not args:
        return list(COUPLING_GRAPHS[key])
    gens = {"line": line_graph, "ring": ring_graph, "grid": grid_graph, "heavy_hex": heavy_hex_graph}
    if key in gens:
        return gens[key](*args)
    raise ValueError(f"unknown coupling graph {name!r}; known: {sorted(COUPLING_GRAPHS)} + {sorted(gens)}")


# --------------------------------------------------------------------------- #
# Logical circuits
# --------------------------------------------------------------------------- #
def random_cx_circuit(n_logical: int, n_gates: int, seed: Optional[int] = None) -> List[Tuple[int, int]]:
    """Random two-qubit gate list on ``n_logical`` qubits."""
    if n_logical < 2:
        raise ValueError("need at least 2 logical qubits")
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_gates):
        a, b = rng.choice(n_logical, size=2, replace=False)
        out.append((int(a), int(b)))
    return out


def qft_like_circuit(n_logical: int) -> List[Tuple[int, int]]:
    """All-to-all pattern of a QFT (one two-qubit gate per qubit pair, in QFT order)."""
    return [(j, i) for i in range(n_logical) for j in range(i + 1, n_logical)]


def ghz_circuit(n_logical: int) -> List[Tuple[int, int]]:
    """CNOT ladder of a GHZ preparation (easy: routable with zero SWAPs on a line)."""
    return [(i, i + 1) for i in range(n_logical - 1)]


# --------------------------------------------------------------------------- #
# Problem
# --------------------------------------------------------------------------- #
@dataclass
class RoutedCircuit:
    """Decoded solution: the physical schedule and its statistics."""
    initial_layout: List[int]                       # physical qubit of each logical qubit
    ops: List[Tuple]                                # ("gate", k, pa, pb) | ("swap", pa, pb)
    n_swaps: int
    depth: int
    n_unexecuted: int
    gate_order: List[int] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return self.n_unexecuted == 0

    @property
    def extra_cnots(self) -> int:
        return SWAP_COST * self.n_swaps


class QubitRoutingProblem:
    """Route a two-qubit-gate circuit on a coupling graph (see module docstring)."""

    def __init__(self, circuit: Sequence[Tuple[int, int]], edges: Sequence[Tuple[int, int]],
                 n_physical: Optional[int] = None, n_slots: Optional[int] = None,
                 metric: str = "cnot", penalty: Optional[float] = None):
        self.circuit = [(int(a), int(b)) for a, b in circuit]
        for a, b in self.circuit:
            if a == b or a < 0 or b < 0:
                raise ValueError(f"invalid two-qubit gate ({a}, {b})")
        self.edges = _norm_edges(edges)
        if not self.edges:
            raise ValueError("the coupling graph has no edges")
        self.n_physical = int(n_physical) if n_physical is not None else 1 + max(max(e) for e in self.edges)
        if any(max(e) >= self.n_physical for e in self.edges):
            raise ValueError("coupling edge refers to a qubit >= n_physical")
        self.n_logical = 1 + max((max(g) for g in self.circuit), default=1)
        if self.n_logical > self.n_physical:
            raise ValueError(f"circuit needs {self.n_logical} qubits but the device has {self.n_physical}")
        if metric not in ("cnot", "swaps", "depth"):
            raise ValueError("metric must be 'cnot', 'swaps' or 'depth'")
        self.metric = metric
        self.n_gates = len(self.circuit)
        self.n_slots = int(n_slots) if n_slots is not None else max(4, 2 * self.n_gates)
        self.n_edges = len(self.edges)

        adj = np.zeros((self.n_physical, self.n_physical), dtype=bool)
        for a, b in self.edges:
            adj[a, b] = adj[b, a] = True
        self.adjacency = adj
        self._nbrs = [np.flatnonzero(adj[p]).tolist() for p in range(self.n_physical)]

        # dependency DAG: gate k depends on the previous gate touching each of its qubits
        last: Dict[int, int] = {}
        self._succ: List[List[int]] = [[] for _ in range(self.n_gates)]
        self._indeg0 = np.zeros(self.n_gates, dtype=np.int64)
        for k, (a, b) in enumerate(self.circuit):
            preds = {last[q] for q in (a, b) if q in last}
            self._indeg0[k] = len(preds)
            for p in preds:
                self._succ[p].append(k)
            last[a] = last[b] = k

        self.cardinality = np.array([self.n_physical] * self.n_logical
                                    + [self.n_edges + 1] * self.n_slots, dtype=int)
        self.n_vars = int(self.cardinality.size)
        max_cost = (SWAP_COST * self.n_slots if metric != "depth"
                    else self.n_gates + SWAP_COST * self.n_slots)
        self.penalty = float(penalty) if penalty is not None else float(max_cost + 1)
        self.dist = self._all_pairs()

    # -- helpers -----------------------------------------------------------------
    def _all_pairs(self) -> np.ndarray:
        P = self.n_physical
        d = np.full((P, P), np.inf)
        for s in range(P):
            d[s, s] = 0
            frontier = [s]
            while frontier:
                nxt = []
                for u in frontier:
                    for v in self._nbrs[u]:
                        if np.isinf(d[s, v]):
                            d[s, v] = d[s, u] + 1
                            nxt.append(v)
                frontier = nxt
        return d

    @property
    def interaction_matrix(self) -> np.ndarray:
        """Layout genes interact with every slot; slots interact with neighbouring slots."""
        n, L = self.n_vars, self.n_logical
        m = np.eye(n, dtype=int)
        m[:L, :L] = 1
        m[:L, L:] = 1
        m[L:, :L] = 1
        for s in range(L, n - 1):
            m[s, s + 1] = m[s + 1, s] = 1
        return m

    def decode_layout(self, x: np.ndarray) -> List[int]:
        used = set()
        layout = []
        P = self.n_physical
        for q in range(self.n_logical):
            g = int(x[q]) % P
            while g in used:
                g = (g + 1) % P
            used.add(g)
            layout.append(g)
        return layout

    def decode(self, x: np.ndarray, record: bool = True) -> RoutedCircuit:
        x = np.asarray(x).ravel()
        if x.size != self.n_vars:
            raise ValueError(f"expected {self.n_vars} variables, got {x.size}")
        if np.any(x < 0) or np.any(x >= self.cardinality):
            raise ValueError("solution contains values outside [0, cardinality)")
        layout = self.decode_layout(x)
        l2p = list(layout)
        p2l = [-1] * self.n_physical
        for q, p in enumerate(l2p):
            p2l[p] = q
        indeg = self._indeg0.copy()
        ready = [k for k in range(self.n_gates) if indeg[k] == 0]
        time = [0] * self.n_physical
        ops: List[Tuple] = []
        order: List[int] = []
        executed = 0
        adj = self.adjacency

        def flush():
            nonlocal executed, ready
            progress = True
            while progress and ready:
                progress = False
                rest = []
                for k in ready:
                    a, b = self.circuit[k]
                    pa, pb = l2p[a], l2p[b]
                    if adj[pa, pb]:
                        t = max(time[pa], time[pb]) + 1
                        time[pa] = time[pb] = t
                        if record:
                            ops.append(("gate", k, pa, pb))
                            order.append(k)
                        executed += 1
                        for s in self._succ[k]:
                            indeg[s] -= 1
                            if indeg[s] == 0:
                                rest.append(s)
                        progress = True
                    else:
                        rest.append(k)
                ready = sorted(rest)

        flush()
        n_swaps = 0
        for s in range(self.n_logical, self.n_vars):
            if executed == self.n_gates:
                break
            e = int(x[s])
            if e == 0:
                continue
            pa, pb = self.edges[e - 1]
            la, lb = p2l[pa], p2l[pb]
            p2l[pa], p2l[pb] = lb, la
            if la >= 0:
                l2p[la] = pb
            if lb >= 0:
                l2p[lb] = pa
            t = max(time[pa], time[pb]) + SWAP_COST
            time[pa] = time[pb] = t
            n_swaps += 1
            if record:
                ops.append(("swap", pa, pb))
            flush()
        return RoutedCircuit(layout, ops, n_swaps, max(time) if time else 0,
                             self.n_gates - executed, order)

    def cost(self, route: RoutedCircuit) -> float:
        return float(route.depth) if self.metric == "depth" else float(SWAP_COST * route.n_swaps)

    def evaluate(self, pop: np.ndarray) -> np.ndarray:
        pop = np.asarray(pop)
        if pop.ndim == 1:
            pop = pop[None, :]
        out = np.empty(pop.shape[0])
        for i in range(pop.shape[0]):
            r = self.decode(pop[i], record=False)
            out[i] = -(self.cost(r) + self.penalty * r.n_unexecuted)
        return out

    evaluate_population = evaluate

    def __call__(self, x: np.ndarray) -> float:
        return float(self.evaluate(np.asarray(x)[None, :])[0])

    # -- references ----------------------------------------------------------------
    def random_solution(self, rng: np.random.Generator) -> np.ndarray:
        return np.array([rng.integers(0, c) for c in self.cardinality], dtype=int)

    def random_routing_cost(self, n_samples: int = 200, seed: Optional[int] = None) -> float:
        """Mean fitness of uniformly random solutions (the baseline an EDA has to beat)."""
        rng = np.random.default_rng(seed)
        pop = np.array([self.random_solution(rng) for _ in range(n_samples)])
        return float(self.evaluate(pop).mean())

    def greedy_shortest_path_cost(self) -> int:
        """Extra CNOTs of a simple reference router: identity placement, and for every
        non-adjacent front gate swap the first qubit along a shortest path.  Not optimal;
        only a sanity reference."""
        l2p = list(range(self.n_logical))
        p2l = list(range(self.n_logical)) + [-1] * (self.n_physical - self.n_logical)
        n_swaps = 0
        for a, b in self.circuit:
            while not self.adjacency[l2p[a], l2p[b]]:
                pa, pb = l2p[a], l2p[b]
                if not np.isfinite(self.dist[pa, pb]) or not self._nbrs[pa]:
                    raise ValueError(
                        f"Coupling graph is disconnected between physical qubits {pa} and {pb}"
                    )
                nxt = min(self._nbrs[pa], key=lambda v: self.dist[v, pb])
                la, lb = p2l[pa], p2l[nxt]
                p2l[pa], p2l[nxt] = lb, la
                l2p[a] = nxt
                if lb >= 0:
                    l2p[lb] = pa
                n_swaps += 1
        return SWAP_COST * n_swaps


def validate_route(problem: QubitRoutingProblem, route: RoutedCircuit) -> Tuple[bool, str]:
    """Independently verify a decoded route.

    Checks that the initial layout is injective; every SWAP and every executed two-qubit gate
    uses a coupling edge; the physical qubits of each executed gate hold exactly its logical
    qubits at that moment; gates respect the per-qubit order of the original circuit and are
    executed at most once; and (for a complete route) every gate is executed.
    """
    P = problem.n_physical
    layout = route.initial_layout
    if len(layout) != problem.n_logical or len(set(layout)) != len(layout) \
            or any(not (0 <= p < P) for p in layout):
        return False, "initial layout is not an injective placement"
    p2l = [-1] * P
    for q, p in enumerate(layout):
        p2l[p] = q
    edge_set = set(problem.edges)
    done = [False] * problem.n_gates
    next_on_qubit = {q: [] for q in range(problem.n_logical)}
    for k, (a, b) in enumerate(problem.circuit):
        next_on_qubit[a].append(k)
        next_on_qubit[b].append(k)
    cursor = {q: 0 for q in range(problem.n_logical)}
    n_swaps_seen = 0
    for op in route.ops:
        if op[0] == "swap":
            _, pa, pb = op
            if (min(pa, pb), max(pa, pb)) not in edge_set:
                return False, f"SWAP on non-edge ({pa}, {pb})"
            p2l[pa], p2l[pb] = p2l[pb], p2l[pa]
            n_swaps_seen += 1
        elif op[0] == "gate":
            _, k, pa, pb = op
            if done[k]:
                return False, f"gate {k} executed twice"
            if (min(pa, pb), max(pa, pb)) not in edge_set:
                return False, f"gate {k} on non-adjacent physical qubits ({pa}, {pb})"
            a, b = problem.circuit[k]
            if (p2l[pa], p2l[pb]) != (a, b):
                return False, f"gate {k} acts on logical qubits {p2l[pa]},{p2l[pb]} instead of {a},{b}"
            for q in (a, b):
                if next_on_qubit[q][cursor[q]] != k:
                    return False, f"gate {k} violates the program order on logical qubit {q}"
                cursor[q] += 1
            done[k] = True
        else:
            return False, f"unknown operation {op[0]!r}"
    if n_swaps_seen != route.n_swaps:
        return False, f"route.n_swaps ({route.n_swaps}) != swap ops ({n_swaps_seen})"
    n_done = sum(done)
    if n_done + route.n_unexecuted != problem.n_gates:
        return False, "executed + unexecuted gates do not add up"
    return True, "ok" if route.complete else f"valid but incomplete ({route.n_unexecuted} gates left)"


def create_qubit_routing_objective_function(problem: QubitRoutingProblem):
    """Return ``f(x)`` (fitness, maximised) with ``f.evaluate_population`` for batches."""
    def f(x):
        x = np.asarray(x)
        out = problem.evaluate(x)
        return float(out[0]) if x.ndim == 1 else out
    f.evaluate_population = problem.evaluate
    f.problem = problem
    return f
