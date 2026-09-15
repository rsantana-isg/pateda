"""
Spatial / brickwork encoding for unitary compilation, with a minimum-DEPTH
objective (companion to the sequence encoding in ``circuit_synthesis.py``).

Motivation
----------
The sequence encoding (one gate per variable) yields a minimum-GATE-COUNT
objective for free.  This spatial encoding instead makes **depth** and the
**logical->physical placement** explicit search dimensions, and yields a
minimum-DEPTH objective for free.  A solution is:

* a **placement** of the ``K`` logical qubits onto the ``K`` qubits of a fixed
  connected physical patch, and
* for each of ``L`` **layers**, a single-qubit gate on each qubit plus an
  **entangler layer** (a matching of two-qubit gates).

Constraint handling (the two structural constraints -- placement injectivity and
per-layer edge matching -- are enforced **by construction**, so no repair or
penalty and no biased fixed-order conflict resolution are needed):

* **Placement injectivity** via a random-key / argsort decode: the ``K``
  placement variables are ranked into a permutation, so *every* genotype maps to
  a valid injective placement.
* **Per-layer matching** via **edge-colouring**: the patch edges are pre-coloured
  into ``chi'`` matchings; each layer selects one colour, so its active
  two-qubit gates are a matching *by definition* (colour ``0`` = no entangler).
  Within a layer the canonical hardware-efficient order is used (single-qubit
  gates, then the entangler) -- a physical convention, not an arbitrary
  tie-break.

For users who prefer the free-edge encoding, :func:`repair_placement` and
:func:`repair_matching` provide the pateda repair-after-sampling alternative
(low-bias, randomised order).

No qiskit dependency.  Little-endian convention matches qiskit (verified).
"""

from dataclasses import dataclass
from itertools import permutations
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from pateda.functions.discrete_non_binary.problems.circuit_synthesis import (
    embed_gate, gate_fidelity, SINGLE_QUBIT_GATE_SETS, CZ, CX, I2)

_TWO_QUBIT = {"CZ": CZ, "CX": CX}


# --------------------------------------------------------------------------- #
# Edge colouring (partition patch edges into matchings)
# --------------------------------------------------------------------------- #
def edge_colouring(edges: Sequence[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
    """Greedy proper edge colouring -> list of colour classes (each a matching)."""
    colours: List[List[Tuple[int, int]]] = []
    used: List[set] = []                       # qubits used by each colour class
    for (a, b) in [(int(u), int(v)) for u, v in edges]:
        placed = False
        for c in range(len(colours)):
            if a not in used[c] and b not in used[c]:
                colours[c].append((a, b)); used[c].update((a, b)); placed = True
                break
        if not placed:
            colours.append([(a, b)]); used.append({a, b})
    return colours


# --------------------------------------------------------------------------- #
# Qubit-permutation of an operator (for the placement)
# --------------------------------------------------------------------------- #
def permute_operator_qubits(U: np.ndarray, perm: Sequence[int]) -> np.ndarray:
    """Relabel qubits of a ``2^K`` operator: new qubit ``p`` <- old qubit ``perm[p]``.

    e.g. ``permute_operator_qubits(CNOT(0,1), [1,0]) == CNOT(1,0)``.
    """
    K = len(perm)
    dim = 1 << K
    idx = np.empty(dim, dtype=int)
    for n in range(dim):
        o = 0
        for p in range(K):
            if (n >> p) & 1:
                o |= (1 << perm[p])
        idx[n] = o
    return U[np.ix_(idx, idx)]


def placement_permutation(placement_vars: Sequence[int]) -> Tuple[int, ...]:
    """Decode ``K`` placement variables into a permutation via argsort (random key).

    A *discrete* random key: the selectors are integers (not continuous), sorted
    with ties broken by index.  Always injective, but the genotype->permutation
    map is degenerate/index-biased on ties (many genotypes -> same permutation).
    Prefer :func:`insertion_vector_to_permutation` (bijective, no ties).
    """
    v = np.asarray(placement_vars)
    order = np.lexsort((np.arange(len(v)), v))   # stable sort by value then index
    return tuple(int(i) for i in order)


def insertion_vector_to_permutation(code: Sequence[int]) -> Tuple[int, ...]:
    """Decode a v-insertion (insertion-vector) code into a permutation.

    A **bijective, discrete, mixed-cardinality** permutation representation:
    position ``i`` has domain ``{0, ..., i}`` (cardinality ``i+1``), so the ``K``
    variables index the ``K!`` permutations one-to-one -- no ties, no repair, no
    continuous keys.  This is a dependency-free reimplementation of
    ``perm_pateda.representations.InsertionVectorRepresentation.decode``
    (= ``argsort`` of a left-Lehmer decode), verified identical for ``K<=8``.
    """
    code = np.asarray(code, dtype=int)
    n = len(code)
    perm = code.copy()
    for i in range(1, n):                         # left-Lehmer decode
        perm[:i] += (code[i] <= perm[:i]).astype(int)
    return tuple(int(i) for i in np.argsort(perm))


def insertion_vector_cardinalities(K: int) -> List[int]:
    """Per-position cardinalities of the v-insertion code: ``[1, 2, ..., K]``."""
    return [i + 1 for i in range(K)]


# --------------------------------------------------------------------------- #
# Problem
# --------------------------------------------------------------------------- #
@dataclass
class _Layout:
    """Where each block of variables lives in the flat genotype."""
    K: int
    L: int
    s: int                # number of single-qubit gate types
    n_colours: int        # chi'
    placement: slice
    layers: List[Tuple[slice, int]]   # per layer: (node-gate slice, colour var index)
    length: int


class BrickworkSynthesisProblem:
    """Spatial/brickwork unitary-compilation instance with a min-depth objective.

    Genotype (flat integer vector, length ``K + L*(K+1)``):
      * ``K`` placement variables, cardinality ``K`` (decoded to a permutation);
      * per layer: ``K`` node-gate variables (cardinality ``s+1``: identity + ``s``
        single-qubit gates) and ``1`` colour variable (cardinality ``chi'+1``:
        no-entangler + one of ``chi'`` matchings).

    ``cardinalities`` gives the per-variable cardinality vector for the EDA
    (mixed cardinality).
    """

    def __init__(self, target: np.ndarray, edges: Sequence[Tuple[int, int]],
                 n_layers: int, single_gate_set: Union[str, Dict[str, np.ndarray]] = "clifford_t",
                 two_qubit_gate: str = "CZ", placement_encoding: str = "vinsertion",
                 name: str = ""):
        self.target = np.asarray(target, dtype=complex)
        d = self.target.shape[0]
        self.K = int(round(np.log2(d)))
        if (1 << self.K) != d:
            raise ValueError("target dimension must be a power of two")
        self.L = int(n_layers)
        self.edges = [(int(a), int(b)) for a, b in edges]
        self.colours = edge_colouring(self.edges)
        self.n_colours = len(self.colours)
        sgs = (SINGLE_QUBIT_GATE_SETS[single_gate_set]
               if isinstance(single_gate_set, str) else dict(single_gate_set))
        self.single_names = list(sgs)
        self.s = len(sgs)
        self.two_qubit_gate = two_qubit_gate
        self.name = name

        # precompute embedded matrices
        self._node_mats = [[embed_gate(sgs[nm], [q], self.K) for nm in self.single_names]
                           for q in range(self.K)]   # [qubit][gate_idx]
        tq = _TWO_QUBIT[two_qubit_gate]
        self._colour_mats = []                        # entangler unitary per colour
        for cls in self.colours:
            M = np.eye(1 << self.K, dtype=complex)
            for (a, b) in cls:
                M = embed_gate(tq, [a, b], self.K) @ M
            self._colour_mats.append(M)

        # placement encoding: v-insertion (bijective, discrete, mixed-cardinality
        # [1..K]) by default, or the discrete argsort random-key (cardinality K).
        if placement_encoding == "vinsertion":
            self._place_decode = insertion_vector_to_permutation
            place_card = insertion_vector_cardinalities(self.K)
        elif placement_encoding == "argsort":
            self._place_decode = placement_permutation
            place_card = [self.K] * self.K
        else:
            raise ValueError("placement_encoding must be 'vinsertion' or 'argsort'")
        self.placement_encoding = placement_encoding

        # variable layout + cardinalities
        card = list(place_card)                       # placement
        layers = []
        idx = self.K
        for _ in range(self.L):
            node_slice = slice(idx, idx + self.K)
            card += [self.s + 1] * self.K             # node gates (0=identity)
            idx += self.K
            colour_var = idx
            card.append(self.n_colours + 1)           # colour (0=no entangler)
            idx += 1
            layers.append((node_slice, colour_var))
        self.layout = _Layout(self.K, self.L, self.s, self.n_colours,
                              slice(0, self.K), layers, idx)
        self.cardinalities = np.array(card, dtype=int)
        self.n_variables = len(card)

    # -- decode ----------------------------------------------------------
    def _layer_unitary(self, x: np.ndarray, node_slice: slice, colour_var: int) -> np.ndarray:
        single = np.eye(1 << self.K, dtype=complex)
        for q, val in enumerate(x[node_slice]):
            val = int(val)
            if val > 0:                               # 0 = identity
                single = self._node_mats[q][val - 1] @ single
        c = int(x[colour_var])
        ent = self._colour_mats[c - 1] if c > 0 else np.eye(1 << self.K, dtype=complex)
        return ent @ single                           # 1q layer then entangler

    def _permuted_target(self, x: np.ndarray) -> np.ndarray:
        return permute_operator_qubits(self.target, self._place_decode(x[self.layout.placement]))

    def prefix_fidelities(self, x: Sequence[int]) -> np.ndarray:
        """Fidelity of the depth-l circuit for l = 1..L (min-depth prefix scan)."""
        x = np.asarray(x).ravel()
        Uperm = self._permuted_target(x)
        Udag = Uperm.conj().T
        d = Uperm.shape[0]
        out = np.empty(self.L, dtype=float)
        V = np.eye(d, dtype=complex)
        for l, (node_slice, colour_var) in enumerate(self.layout.layers):
            V = self._layer_unitary(x, node_slice, colour_var) @ V
            out[l] = abs(np.trace(Udag @ V)) ** 2 / (d * d)
        return out

    def best_prefix(self, x: Sequence[int]) -> Tuple[float, int]:
        """(best fidelity over depths 1..L, shallowest depth achieving it)."""
        f = self.prefix_fidelities(x)
        l = int(np.argmax(f))
        return float(f[l]), l + 1

    def best_depth(self, x: Sequence[int]) -> int:
        return self.best_prefix(x)[1]

    def min_error_fitness(self, x: Sequence[int]) -> float:
        """Prefix-maximum fidelity in [0, 1] (default objective; minimises depth)."""
        return self.best_prefix(x)[0]

    def matrix(self, x: Sequence[int]) -> np.ndarray:
        """Full depth-L synthesised unitary (before placement permutation)."""
        x = np.asarray(x).ravel()
        V = np.eye(1 << self.K, dtype=complex)
        for node_slice, colour_var in self.layout.layers:
            V = self._layer_unitary(x, node_slice, colour_var) @ V
        return V

    def decode_to_layers(self, x: Sequence[int], truncate_to_best: bool = True) -> List[dict]:
        """Human-readable per-layer gate description up to the best depth."""
        x = np.asarray(x).ravel()
        perm = self._place_decode(x[self.layout.placement])
        L = self.best_depth(x) if truncate_to_best else self.L
        out = [{"placement_patch<-logical": list(perm)}]
        for l in range(L):
            node_slice, colour_var = self.layout.layers[l]
            gates = [f"{self.single_names[int(v)-1]}[q{q}]"
                     for q, v in enumerate(x[node_slice]) if int(v) > 0]
            c = int(x[colour_var])
            ent = ([f"{self.two_qubit_gate}{list(e)}" for e in self.colours[c - 1]]
                   if c > 0 else [])
            out.append({"layer": l + 1, "1q": gates, "entangler": ent})
        return out


def create_brickwork_objective_function(
        problem: BrickworkSynthesisProblem, objective: str = "min_depth",
) -> Callable[[np.ndarray], np.ndarray]:
    """Population-aware objective (maximise).  ``"min_depth"`` (default) = best
    fidelity over depths <= L; ``"full"`` = depth-L fidelity only."""
    if objective == "min_depth":
        def score(x):
            return problem.min_error_fitness(x)
    elif objective == "full":
        def score(x):
            return gate_fidelity(problem.matrix(x), problem._permuted_target(np.asarray(x).ravel()))
    else:
        raise ValueError("objective must be 'min_depth' or 'full'")

    def obj(pop: np.ndarray) -> np.ndarray:
        pop = np.asarray(pop)
        if pop.ndim == 1:
            return score(pop)
        return np.array([score(pop[i]) for i in range(pop.shape[0])])
    return obj


def make_brickwork_problem(target: np.ndarray, edges: Sequence[Tuple[int, int]],
                           n_layers: int, single_gate_set: str = "clifford_t",
                           two_qubit_gate: str = "CZ",
                           placement_encoding: str = "vinsertion",
                           name: str = "") -> BrickworkSynthesisProblem:
    """Build a brickwork compilation instance for ``target`` on a ``K``-qubit patch
    with induced ``edges`` and ``n_layers`` layers.  ``placement_encoding`` is
    ``"vinsertion"`` (default; bijective, mixed cardinality) or ``"argsort"``."""
    return BrickworkSynthesisProblem(target, edges, n_layers, single_gate_set,
                                     two_qubit_gate, placement_encoding, name=name)


# --------------------------------------------------------------------------- #
# Repair operators (the pateda repair-after-sampling alternative) -- low bias
# --------------------------------------------------------------------------- #
def repair_placement(selectors: Sequence[int], pool_size: int,
                     rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Repair K selectors into DISTINCT physical-qubit indices (randomised order).

    Randomising the processing order avoids the systematic positional bias of a
    fixed-order greedy repair.  Returns a length-K array of distinct values in
    ``[0, pool_size)``.
    """
    rng = rng or np.random.default_rng()
    sel = [int(v) % pool_size for v in selectors]
    used, out = set(), [None] * len(sel)
    for i in rng.permutation(len(sel)):
        v = sel[i]
        if v in used:
            free = [u for u in range(pool_size) if u not in used]
            v = int(rng.choice(free))
        used.add(v); out[i] = v
    return np.array(out, dtype=int)


def repair_matching(active_edges: Sequence[Tuple[int, int]],
                    rng: Optional[np.random.Generator] = None) -> List[Tuple[int, int]]:
    """Repair a set of active edges into a MATCHING (randomised greedy, low bias)."""
    rng = rng or np.random.default_rng()
    edges = [tuple(map(int, e)) for e in active_edges]
    used, keep = set(), []
    for i in rng.permutation(len(edges)):
        a, b = edges[i]
        if a not in used and b not in used:
            used.update((a, b)); keep.append((a, b))
    return keep
