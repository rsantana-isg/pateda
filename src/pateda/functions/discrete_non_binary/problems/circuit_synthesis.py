"""
Unitary compilation / circuit synthesis as a discrete-EDA problem (Problem A of
``docs/QAS_EDA_suitability_analysis.md``).

This is the direct multi-qubit generalization of the braid problem
(:mod:`pateda.functions.discrete_non_binary.problems.braid`): a target unitary
``U`` on ``q`` qubits is approximated by an ordered product of ``n`` gates drawn
from a **discrete, connectivity-restricted gate library**.  A solution is an
integer vector of length ``n`` with cardinality ``|library|``; each entry selects
a gate *and* the qubit(s) it acts on (single-qubit gate on a qubit, or a
two-qubit gate on an allowed coupling edge), so the alphabet encodes both gate
type and placement.  Decoding multiplies the corresponding embedded unitaries;
the objective is the global-phase-invariant gate fidelity to ``U``.

Key differences from braid, matching real compilation:

* **Connectivity is given.**  Two-qubit gates appear in the alphabet only on the
  physical coupling ``edges`` supplied by the caller.  Restricting the alphabet
  to the hardware graph is exactly what forces the synthesis to *route* through
  the available couplers, i.e.\\ it bakes in the logical->physical assignment for
  the chosen physical patch.
* **Full U(1) phase quotient.**  General unitaries are equivalent up to any
  global phase, so the objective uses the trace fidelity
  ``F = |Tr(U^dag V)|^2 / d^2`` (``d = 2^q``), which quotients the whole U(1)
  phase, rather than braid's Z2 (``±``) quotient.
* **Minimum-length synthesis for free.**  As in braid, the default objective is
  the *prefix-minimum error* (equivalently prefix-maximum fidelity): the
  sequence is scored on its best truncation, and
  :meth:`CircuitSynthesisProblem.best_prefix_length` returns the shortest
  sub-circuit realising it -- i.e.\\ the gate-count-minimised compiled circuit.

No qiskit dependency; the calling script may use qiskit to build instances
(target unitaries, Heron coupling map) and to compare against qiskit's
transpiler.  The little-endian tensor convention matches qiskit exactly
(verified against ``qiskit.quantum_info.Operator``).

References
----------
- S. Ashhab, F. Yoshihara, M. Tsuji, M. Sato, K. Semba (2024). "Quantum circuit
  synthesis via a random combinatorial search." Phys. Rev. A 109, 052605.
- Vu Tuan Hai et al. (2024). "Multi-target quantum compilation algorithm."
  Mach. Learn.: Sci. Technol. 5, 045057. (fidelity ``|Tr(U V^dag)|^2/d^2``)
- V. P. Soloviev et al. (2024). "Trainability maximization using EDAs for QAS."
  arXiv:2407.20091. (grid encoding; univariate EDA for QAS)
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

# --------------------------------------------------------------------------- #
# Elementary gate matrices (little-endian: a gate's qubit 0 is the LSB).
# --------------------------------------------------------------------------- #
_ISQ2 = 1.0 / np.sqrt(2.0)
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = _ISQ2 * np.array([[1, 1], [1, -1]], dtype=complex)
S = np.diag([1, 1j]).astype(complex)
SDG = np.diag([1, -1j]).astype(complex)
T = np.diag([1, np.exp(1j * np.pi / 4)]).astype(complex)
TDG = np.diag([1, np.exp(-1j * np.pi / 4)]).astype(complex)
SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)   # sqrt(X)
SXDG = SX.conj().T
# Two-qubit gates in the little-endian convention (qubit 0 = LSB = control for CX)
CX = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)
CZ = np.diag([1, 1, 1, -1]).astype(complex)

# Named single-qubit gate sets.  ``clifford_t`` is a discrete universal set
# (with CX/CZ); ``clifford`` is not universal (useful for stabilizer targets);
# ``heron_sx`` mimics the Heron native single-qubit gates with a discretised
# Rz (multiples of pi/4) instead of a continuous Rz.
SINGLE_QUBIT_GATE_SETS: Dict[str, Dict[str, np.ndarray]] = {
    "clifford_t": {"H": H, "S": S, "Sdg": SDG, "T": T, "Tdg": TDG},
    "clifford": {"H": H, "S": S, "Sdg": SDG, "X": X},
    "heron_sx": {"SX": SX, "SXdg": SXDG, "X": X,
                 **{f"Rz{k}": np.diag([1, np.exp(1j * k * np.pi / 4)]).astype(complex)
                    for k in (1, 2, 3, 4)}},
    "pauli_h_t": {"H": H, "T": T, "Tdg": TDG, "X": X},
}
TWO_QUBIT_GATES: Dict[str, np.ndarray] = {"CX": CX, "CZ": CZ}


# --------------------------------------------------------------------------- #
# Embedding a small gate into the full 2^q Hilbert space (qiskit little-endian).
# --------------------------------------------------------------------------- #
def embed_gate(gate: np.ndarray, targets: Sequence[int], n_qubits: int) -> np.ndarray:
    """Embed a ``2^k x 2^k`` gate acting on ``targets`` into ``n_qubits`` qubits.

    ``targets[j]`` is the physical qubit that the gate's own qubit ``j`` maps to
    (``targets[0]`` = gate LSB), matching ``QuantumCircuit.append(gate, targets)``
    in qiskit's little-endian ordering.  Returns the full ``2^q x 2^q`` unitary.
    """
    G = np.asarray(gate, dtype=complex)
    k = len(targets)
    if G.shape != (1 << k, 1 << k):
        raise ValueError(f"gate shape {G.shape} does not match {k} target qubits")
    dim = 1 << n_qubits
    full = np.zeros((dim, dim), dtype=complex)
    for x in range(dim):
        sub = 0
        for j in range(k):
            sub |= ((x >> targets[j]) & 1) << j
        for subp in range(1 << k):
            amp = G[subp, sub]
            if amp == 0:
                continue
            xp = x
            for j in range(k):
                bit = (subp >> j) & 1
                xp = (xp & ~(1 << targets[j])) | (bit << targets[j])
            full[xp, x] += amp
    return full


@dataclass
class GateSpec:
    """One alphabet symbol: a named gate on specific qubits + its full matrix."""
    name: str                 # e.g. "H", "CX"
    targets: Tuple[int, ...]  # physical qubits it acts on (() for identity)
    matrix: np.ndarray        # 2^q x 2^q embedded unitary

    def label(self) -> str:
        return f"{self.name}{list(self.targets)}" if self.targets else self.name


def make_gate_alphabet(
    n_qubits: int,
    single_gate_set: Union[str, Dict[str, np.ndarray]] = "clifford_t",
    two_qubit_gate: str = "CX",
    edges: Optional[Sequence[Tuple[int, int]]] = None,
    directed: bool = True,
    include_identity: bool = False,
) -> List[GateSpec]:
    """Build the connectivity-restricted discrete gate alphabet.

    Args:
        n_qubits: number of (physical) qubits of the synthesised circuit.
        single_gate_set: name in :data:`SINGLE_QUBIT_GATE_SETS` or a
            ``{name: 2x2 matrix}`` dict.
        two_qubit_gate: name in :data:`TWO_QUBIT_GATES` (``"CX"`` or ``"CZ"``).
        edges: allowed coupling edges ``(a, b)``; ``None`` -> all-to-all.  For an
            asymmetric gate (CX) and ``directed=True`` each undirected edge gives
            two symbols (both control/target orientations); a symmetric gate (CZ)
            gives one.
        directed: add both orientations of each edge for an asymmetric gate.
        include_identity: add a no-op symbol (useful for variable circuit length).

    Returns:
        The list of :class:`GateSpec` symbols; its length is the cardinality.
    """
    sgs = (SINGLE_QUBIT_GATE_SETS[single_gate_set]
           if isinstance(single_gate_set, str) else dict(single_gate_set))
    if two_qubit_gate not in TWO_QUBIT_GATES:
        raise ValueError(f"two_qubit_gate must be one of {sorted(TWO_QUBIT_GATES)}")
    tq = TWO_QUBIT_GATES[two_qubit_gate]
    symmetric = two_qubit_gate == "CZ"

    if edges is None:
        edges = [(a, b) for a in range(n_qubits) for b in range(n_qubits) if a < b]
    edges = [(int(a), int(b)) for a, b in edges]

    alphabet: List[GateSpec] = []
    for name, g in sgs.items():
        for q in range(n_qubits):
            alphabet.append(GateSpec(name, (q,), embed_gate(g, [q], n_qubits)))
    seen = set()
    for a, b in edges:
        pairs = [(a, b)] if symmetric else ([(a, b)] if not directed else [(a, b), (b, a)])
        for (c, d) in pairs:
            key = (two_qubit_gate, min(c, d), max(c, d)) if symmetric else (two_qubit_gate, c, d)
            if key in seen:
                continue
            seen.add(key)
            alphabet.append(GateSpec(two_qubit_gate, (c, d), embed_gate(tq, [c, d], n_qubits)))
    if include_identity:
        alphabet.append(GateSpec("I", (), np.eye(1 << n_qubits, dtype=complex)))
    return alphabet


# --------------------------------------------------------------------------- #
# Fidelity + prefix scan
# --------------------------------------------------------------------------- #
def gate_fidelity(V: np.ndarray, U: np.ndarray) -> float:
    """Global-phase-invariant gate fidelity ``|Tr(U^dag V)|^2 / d^2`` in [0, 1]."""
    d = U.shape[0]
    return float(abs(np.trace(U.conj().T @ V)) ** 2 / (d * d))


# --------------------------------------------------------------------------- #
# Partial specification / don't-care structure
# --------------------------------------------------------------------------- #
@dataclass
class CareSpec:
    """Partial specification (don't-care structure) of a target unitary ``U``.

    A *care* set restricts which part of ``U`` the circuit must reproduce;
    everything else is a don't-care.  Exactly one of ``inputs`` or ``mask`` is
    used:

    * ``inputs`` -- array of shape ``(K, d)`` whose rows are the care input
      states ``|psi_k>``.  The circuit only has to match ``U|psi_k>`` on those
      inputs; the remaining columns of ``U`` are free.  A full basis (``K=d``)
      recovers ordinary unitary compilation; a single input ``|0..0>`` is state
      preparation; an orthonormal subspace basis is an isometry / encoder; a
      subset of computational-basis states with some qubits fixed models
      ancilla-in-known-state don't-cares.
    * ``mask`` -- a ``(d, d)`` 0/1 array selecting the entries of ``U`` that are
      specified (masked / partial matrix specification, e.g. reversible-logic
      embeddings whose unspecified outputs are free).

    ``per_output_phase`` (inputs mode only): if ``True`` each care output may
    carry its own phase (a relative-phase don't-care); the score is the mean
    per-output state fidelity.  If ``False`` (default) a single global phase is
    shared across all care inputs (the coherent care-subspace fidelity, which
    for a full basis equals :func:`gate_fidelity`).
    """
    inputs: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None
    per_output_phase: bool = False
    label: str = ""

    def __post_init__(self):
        if (self.inputs is None) == (self.mask is None):
            raise ValueError("CareSpec needs exactly one of `inputs` or `mask`")
        if self.inputs is not None:
            self.inputs = np.atleast_2d(np.asarray(self.inputs, dtype=complex))
        else:
            self.mask = np.asarray(self.mask)


def care_from_states(states: Sequence[np.ndarray], per_output_phase: bool = False,
                     label: str = "") -> CareSpec:
    """Care from a list/array of input state-vectors ``|psi_k>`` (rows of ``inputs``)."""
    arr = np.atleast_2d(np.asarray(states, dtype=complex))
    return CareSpec(inputs=arr, per_output_phase=per_output_phase,
                    label=label or f"states{arr.shape[0]}")


def basis_care(n_qubits: int, fixed: Optional[Dict[int, int]] = None,
               per_output_phase: bool = False) -> CareSpec:
    """Care over computational-basis inputs, optionally with some qubits fixed.

    ``fixed`` maps a (little-endian) qubit index to its required bit value; the
    care inputs are all basis states consistent with it -- e.g. ``fixed={2: 0}``
    keeps only inputs with qubit 2 in ``|0>`` (an ancilla-in-known-state
    don't-care).  ``fixed=None`` gives the full basis, i.e. ordinary compilation.
    """
    d = 1 << n_qubits
    rows = []
    for idx in range(d):
        if fixed and any(((idx >> qb) & 1) != int(val) for qb, val in fixed.items()):
            continue
        v = np.zeros(d, dtype=complex)
        v[idx] = 1.0
        rows.append(v)
    return CareSpec(inputs=np.array(rows, dtype=complex),
                    per_output_phase=per_output_phase,
                    label=f"basis_fixed_{fixed}" if fixed else "basis_full")


def state_prep_care(n_qubits: int) -> CareSpec:
    """Care = the single input ``|0..0>`` (state-preparation don't-care: only the
    first column of ``U`` matters)."""
    v = np.zeros(1 << n_qubits, dtype=complex)
    v[0] = 1.0
    return CareSpec(inputs=v.reshape(1, -1), label="state_prep")


def _care_score(target_out: np.ndarray, circ_out: np.ndarray,
                per_output_phase: bool) -> float:
    """Care fidelity from precomputed outputs, each of shape ``(d, K)`` (column
    ``k`` = output on care input ``k``)."""
    if per_output_phase:
        num = np.abs(np.sum(np.conj(target_out) * circ_out, axis=0)) ** 2
        den = (np.sum(np.abs(target_out) ** 2, axis=0)
               * np.sum(np.abs(circ_out) ** 2, axis=0))
        f = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        return float(np.mean(f))
    c = np.vdot(target_out, circ_out)                       # sum_k <U psi_k | V psi_k>
    den = float((np.abs(target_out) ** 2).sum() * (np.abs(circ_out) ** 2).sum())
    return float(abs(c) ** 2 / den) if den > 0 else 0.0


def partial_fidelity(V: np.ndarray, U: np.ndarray,
                     care: Optional[CareSpec]) -> float:
    """Care-restricted, global-phase-invariant fidelity of ``V`` to ``U`` in [0, 1].

    With ``care=None`` this is exactly :func:`gate_fidelity`.  With a full-basis
    :func:`basis_care` it also equals :func:`gate_fidelity`; smaller care sets
    only relax the match (``partial_fidelity >= gate_fidelity`` is *not*
    guaranteed pointwise, but the set of perfect solutions grows).
    """
    if care is None:
        return gate_fidelity(V, U)
    V = np.asarray(V, dtype=complex)
    U = np.asarray(U, dtype=complex)
    if care.mask is not None:
        M = care.mask
        A = M * U
        B = M * V
        num = abs(np.vdot(A, B)) ** 2
        den = float((np.abs(A) ** 2).sum() * (np.abs(B) ** 2).sum())
        return float(num / den) if den > 0 else 0.0
    Psi = care.inputs.T                                     # (d, K)
    return _care_score(U @ Psi, V @ Psi, care.per_output_phase)


class CircuitSynthesisProblem:
    """A discrete unitary-compilation instance (multi-qubit generalization of braid).

    Attributes
    ----------
    alphabet : list of GateSpec        the discrete gate library (cardinality = len)
    target : 2^q x 2^q complex ndarray the unitary to compile
    n_layers : int                     number of gates in the product (variables)
    cardinality : int                  len(alphabet)
    n_qubits : int
    """

    def __init__(self, alphabet: List[GateSpec], target: np.ndarray, n_layers: int,
                 n_qubits: int, name: str = "",
                 care: Optional[CareSpec] = None):
        self.alphabet = alphabet
        self._mats = [gs.matrix for gs in alphabet]
        self.target = np.asarray(target, dtype=complex)
        self.n_layers = int(n_layers)
        self.n_matrices = int(n_layers)          # braid-compatible alias
        self.cardinality = len(alphabet)
        self.n_qubits = int(n_qubits)
        self.name = name
        self.care = None
        self._care_inputs = None
        self._care_outputs = None
        self.set_care(care)

    # -- partial specification / don't-cares -----------------------------
    def set_care(self, care: Optional[CareSpec]) -> "CircuitSynthesisProblem":
        """Attach (or clear with ``None``) a :class:`CareSpec`.  For ``inputs``
        care the target outputs ``U|psi_k>`` are precomputed once."""
        self.care = care
        if care is not None and care.inputs is not None:
            self._care_inputs = care.inputs
            self._care_outputs = self.target @ care.inputs.T      # (d, K)
        else:
            self._care_inputs = None
            self._care_outputs = None
        return self

    def _evolve_inputs(self, x: np.ndarray) -> np.ndarray:
        """Apply the circuit ``x`` to the care inputs, returning ``V|psi_k>`` as
        columns of a ``(d, K)`` array (cheaper than forming ``V`` when ``K < d``)."""
        Psi = self._care_inputs.T.astype(complex).copy()          # (d, K)
        for i in x:
            Psi = self._mats[int(i)] @ Psi
        return Psi

    def care_prefix_fidelities(self, x: Sequence[int]) -> np.ndarray:
        """Care fidelity of every circuit prefix (falls back to
        :meth:`prefix_fidelities` when no care spec is attached)."""
        if self.care is None:
            return self.prefix_fidelities(x)
        x = np.asarray(x).ravel()
        out = np.empty(len(x), dtype=float)
        if self.care.mask is not None:
            V = None
            for i in range(len(x)):
                g = self._mats[int(x[i])]
                V = g if V is None else g @ V
                out[i] = partial_fidelity(V, self.target, self.care)
            return out
        Psi = self._care_inputs.T.astype(complex).copy()          # (d, K)
        pop = self.care.per_output_phase
        for i in range(len(x)):
            Psi = self._mats[int(x[i])] @ Psi
            out[i] = _care_score(self._care_outputs, Psi, pop)
        return out

    def care_fidelity(self, x: Sequence[int]) -> float:
        """Care-restricted fidelity of the full circuit (``gate_fidelity`` if no care)."""
        if self.care is None:
            return self.fidelity(x)
        if self.care.mask is not None:
            return partial_fidelity(self.matrix(x), self.target, self.care)
        Vout = self._evolve_inputs(np.asarray(x).ravel())
        return _care_score(self._care_outputs, Vout, self.care.per_output_phase)

    def best_care_prefix(self, x: Sequence[int]) -> Tuple[float, int]:
        """(best care fidelity over all prefixes, shortest prefix realising it)."""
        f = self.care_prefix_fidelities(x)
        i = int(np.argmax(f))
        return float(f[i]), i + 1

    def best_care_prefix_length(self, x: Sequence[int]) -> int:
        return self.best_care_prefix(x)[1]

    def min_error_care_fitness(self, x: Sequence[int]) -> float:
        """Prefix-maximum care fidelity (minimum-gate circuit under the don't-cares)."""
        return self.best_care_prefix(x)[0]

    # -- decoding --------------------------------------------------------
    # Circuit order: ``x = (x_0, ..., x_{n-1})`` is applied left-to-right, so the
    # unitary is the product with the *last-applied* gate on the left,
    # ``V = g_{n-1} @ ... @ g_1 @ g_0`` -- matching qiskit's ``Operator`` and
    # making ``x[:L]`` a genuine circuit prefix.
    def matrix(self, x: Sequence[int]) -> np.ndarray:
        """Synthesised unitary of the circuit ``x`` (applied left-to-right)."""
        x = np.asarray(x).ravel()
        V = self._mats[int(x[0])]
        for i in range(1, len(x)):
            V = self._mats[int(x[i])] @ V
        return V

    def prefix_fidelities(self, x: Sequence[int]) -> np.ndarray:
        """Gate fidelity of every circuit prefix (first 1..n gates applied)."""
        x = np.asarray(x).ravel()
        d = self.target.shape[0]
        Udag = self.target.conj().T
        out = np.empty(len(x), dtype=float)
        V = None
        for i in range(len(x)):
            g = self._mats[int(x[i])]
            V = g if V is None else g @ V
            out[i] = abs(np.trace(Udag @ V)) ** 2 / (d * d)
        return out

    def fidelity(self, x: Sequence[int]) -> float:
        """Gate fidelity of the full product to the target."""
        return gate_fidelity(self.matrix(x), self.target)

    def best_prefix(self, x: Sequence[int]) -> Tuple[float, int]:
        """(best fidelity over all prefixes, shortest prefix length realising it)."""
        f = self.prefix_fidelities(x)
        i = int(np.argmax(f))              # argmax -> first (shortest) maximiser
        return float(f[i]), i + 1

    def best_prefix_length(self, x: Sequence[int]) -> int:
        """A-posteriori: shortest sub-circuit ``x[:L]`` realising the best fidelity."""
        return self.best_prefix(x)[1]

    def error(self, x: Sequence[int]) -> float:
        """Infidelity of the full product (``1 - fidelity``)."""
        return 1.0 - self.fidelity(x)

    def min_error_fitness(self, x: Sequence[int]) -> float:
        """Prefix-maximum fidelity in [0, 1] (the default objective; 1 = perfect)."""
        return self.best_prefix(x)[0]

    def decode_to_gatelist(self, x: Sequence[int],
                           truncate_to_best: bool = True) -> List[GateSpec]:
        """Decode a solution into the list of (gate, qubits) actually used.

        With ``truncate_to_best`` the list is cut at ``best_care_prefix_length`` when a
        care subspace is configured, otherwise at ``best_prefix_length``.
        """
        x = np.asarray(x).ravel()
        if truncate_to_best:
            L = (self.best_care_prefix_length(x) if getattr(self, "care", None) is not None
                 else self.best_prefix_length(x))
        else:
            L = len(x)
        return [self.alphabet[int(x[i])] for i in range(L)]


# --------------------------------------------------------------------------- #
# Objective factory (EDA-facing; population aware)
# --------------------------------------------------------------------------- #
def create_circuit_synthesis_objective_function(
        problem: CircuitSynthesisProblem, objective: str = "min_error",
) -> Callable[[np.ndarray], np.ndarray]:
    """Create a population-aware objective (to be **maximised**) for an EDA.

    ``objective="min_error"`` (default) returns the prefix-maximum fidelity (the
    sequence's best truncation; recovers the minimum-gate circuit via
    :meth:`CircuitSynthesisProblem.best_prefix_length`).  ``objective="full"``
    scores only the whole-length product's fidelity.
    """
    if objective == "min_error":
        score = problem.min_error_fitness
    elif objective == "full":
        score = problem.fidelity
    else:
        raise ValueError(f"objective must be 'min_error' or 'full', got {objective!r}")

    def obj(population: np.ndarray) -> np.ndarray:
        population = np.asarray(population)
        if population.ndim == 1:
            return score(population)
        return np.array([score(population[i]) for i in range(population.shape[0])])
    return obj


def create_care_objective_function(
        problem: CircuitSynthesisProblem, objective: str = "min_error",
) -> Callable[[np.ndarray], np.ndarray]:
    """Population-aware **care-restricted** objective (to be maximised).

    Scores the circuit only on the problem's :class:`CareSpec` (partial
    specification / don't-cares) instead of the full unitary.
    ``objective="min_error"`` returns the prefix-maximum care fidelity (the
    minimum-gate circuit under the don't-cares); ``objective="full"`` scores the
    whole-length circuit's care fidelity.  Requires ``problem.care is not None``.
    """
    if problem.care is None:
        raise ValueError("problem has no CareSpec; attach one via set_care(...) "
                         "or the `care` argument of make_circuit_synthesis_problem")
    if objective == "min_error":
        score = problem.min_error_care_fitness
    elif objective == "full":
        score = problem.care_fidelity
    else:
        raise ValueError(f"objective must be 'min_error' or 'full', got {objective!r}")

    def obj(population: np.ndarray) -> np.ndarray:
        population = np.asarray(population)
        if population.ndim == 1:
            return score(population)
        return np.array([score(population[i]) for i in range(population.shape[0])])
    return obj


# --------------------------------------------------------------------------- #
# Problem-size / sizing helpers (for the "estimate n_vars & cardinality" step)
# --------------------------------------------------------------------------- #
def alphabet_cardinality(n_qubits: int, n_single_types: int, n_edges: int,
                         directed: bool = True, symmetric_two_qubit: bool = False,
                         include_identity: bool = False) -> int:
    """Alphabet size ``= n_single_types * n_qubits + (#two-qubit placements)``.

    ``n_edges`` counts undirected coupling edges; an asymmetric gate with
    ``directed`` uses ``2*n_edges`` placements, a symmetric one uses ``n_edges``.
    """
    two = n_edges if (symmetric_two_qubit or not directed) else 2 * n_edges
    return n_single_types * n_qubits + two + (1 if include_identity else 0)


def estimate_problem_size(n_qubits: int, n_layers: int, n_single_types: int,
                          n_edges: int, **kw) -> Dict[str, Union[int, float]]:
    """Return ``{cardinality, n_variables, log10_search_space}`` for a circuit of
    ``n_layers`` gates over a device with ``n_qubits`` qubits and ``n_edges``
    coupling edges.  ``n_variables == n_layers`` (one integer per gate slot)."""
    card = alphabet_cardinality(n_qubits, n_single_types, n_edges, **kw)
    return {"cardinality": card, "n_variables": int(n_layers),
            "log10_search_space": float(n_layers * np.log10(card)) if card > 0 else 0.0}


# --------------------------------------------------------------------------- #
# Named target unitaries
# --------------------------------------------------------------------------- #
def _qft(n: int) -> np.ndarray:
    N = 1 << n
    w = np.exp(2j * np.pi / N)
    F = np.array([[w ** (j * k) for k in range(N)] for j in range(N)], dtype=complex) / np.sqrt(N)
    return F


def _toffoli() -> np.ndarray:
    # controls = qubits 0,1 (bits 0,1); target = qubit 2 (bit 2).  Both controls
    # set => bits0,1=1 => base index 3; flipping target toggles bit2: 3 <-> 7.
    M = np.eye(8, dtype=complex)
    M[[3, 7], :] = M[[7, 3], :]
    return M


NAMED_TARGET_QUBITS = {"H": 1, "T": 1, "S": 1, "X": 1, "Y": 1, "Z": 1,
                       "CX": 2, "CZ": 2, "SWAP": 2, "iSWAP": 2, "QFT2": 2, "B": 2,
                       "Toffoli": 3, "Fredkin": 3, "QFT3": 3, "CCZ": 3, "Peres": 3}


def named_target(name: str, seed: Optional[int] = None) -> Tuple[np.ndarray, int]:
    """Return ``(matrix, n_qubits)`` for a named target unitary.

    Names: single-qubit ``H,T,S,X,Y,Z``; two-qubit ``CX,CZ,SWAP,iSWAP,QFT2``;
    three-qubit ``Toffoli,Fredkin,QFT3``; and ``RANDq<k>`` for a Haar-random
    ``k``-qubit unitary (seeded, e.g. ``RANDq2``).
    """
    key = name
    simple = {"H": H, "T": T, "S": S, "X": X, "Y": Y, "Z": Z, "CX": CX, "CZ": CZ,
              "SWAP": np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], complex),
              "iSWAP": np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], complex)}
    if key in simple:
        return simple[key], NAMED_TARGET_QUBITS[key]
    if key == "QFT2":
        return _qft(2), 2
    if key == "QFT3":
        return _qft(3), 3
    if key == "Toffoli":
        return _toffoli(), 3
    if key == "Fredkin":
        # control = qubit 0 (bit0); swap qubits 1,2.  control set & qubits differ:
        # (bit1,bit2)=(1,0)->idx 3, (0,1)->idx 5, so swap 3 <-> 5.
        M = np.eye(8, dtype=complex); M[[3, 5], :] = M[[5, 3], :]; return M, 3
    ext = _extended_named_target(key)
    if ext is not None:
        return ext
    m = key.lower().replace("randq", "") if key.lower().startswith("randq") else None
    if m is not None and m.isdigit():
        q = int(m)
        return haar_unitary(1 << q, seed), q
    raise ValueError(
        f"unknown target {name!r}; known: {sorted(NAMED_TARGET_QUBITS)} + MCX<k>/MCZ<k>/RANDq<k>"
    )


# --------------------------------------------------------------------------- #
# Extended target catalog: Berkeley B gate, multi-controlled gates, Peres, and
# state-preparation targets (W, Dicke, valence-bond).  Little-endian qubits.
# --------------------------------------------------------------------------- #
def berkeley_b_gate() -> np.ndarray:
    """Berkeley B gate ``exp(i (pi/4 XX + pi/8 YY))`` (Zhang et al., PRL 93, 020502):
    any two-qubit unitary needs at most two B gates (plus single-qubit gates)."""
    c1, s1 = np.cos(np.pi / 8), np.sin(np.pi / 8)
    c3, s3 = np.cos(3 * np.pi / 8), np.sin(3 * np.pi / 8)
    return np.array([[c1, 0, 0, 1j * s1],
                     [0, c3, 1j * s3, 0],
                     [0, 1j * s3, c3, 0],
                     [1j * s1, 0, 0, c1]], dtype=complex)


def multi_controlled_gate(n_qubits: int, kind: str = "X") -> np.ndarray:
    """Multi-controlled X or Z on ``n_qubits`` qubits: controls are qubits ``0..n-2`` and the
    target is qubit ``n-1`` (``MCX3`` is the Toffoli, ``MCZ3`` is CCZ)."""
    if n_qubits < 2:
        raise ValueError("a multi-controlled gate needs at least 2 qubits")
    d = 1 << n_qubits
    last = d - 1
    M = np.eye(d, dtype=complex)
    if kind.upper() == "X":
        a, b = last >> 1, last      # all controls set, target toggled
        M[[a, b], :] = M[[b, a], :]
    elif kind.upper() == "Z":
        M[last, last] = -1.0
    else:
        raise ValueError("kind must be 'X' or 'Z'")
    return M


def _peres() -> np.ndarray:
    """Peres gate (a, b, c) -> (a, a xor b, ab xor c): Toffoli followed by CNOT(a -> b)."""
    cx_ab = embed_gate(CX, [0, 1], 3)
    return cx_ab @ _toffoli()


def w_state(n_qubits: int) -> np.ndarray:
    """``|W_n> = (1/sqrt(n)) sum_k |0..1_k..0>`` (uniform over Hamming weight 1)."""
    return dicke_state(n_qubits, 1)


def dicke_state(n_qubits: int, k: int) -> np.ndarray:
    """Dicke state ``|D^n_k>``: uniform superposition of all basis states of Hamming weight ``k``."""
    if not 0 <= k <= n_qubits:
        raise ValueError("need 0 <= k <= n_qubits")
    idx = np.arange(1 << n_qubits)
    weights = np.array([bin(int(i)).count("1") for i in idx])
    v = (weights == k).astype(complex)
    return v / np.linalg.norm(v)


def vbs_state(n_qubits: int) -> np.ndarray:
    """Dimerised valence-bond (singlet) state: singlets ``(|01> - |10>)/sqrt(2)`` on qubit pairs
    ``(0,1), (2,3), ...`` (``n_qubits`` even)."""
    if n_qubits <= 0 or n_qubits % 2:
        raise ValueError("vbs_state needs a positive even number of qubits")
    singlet = np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / np.sqrt(2)
    v = np.array([1.0 + 0j])
    for _ in range(n_qubits // 2):
        v = np.kron(singlet, v)             # later pairs occupy the more significant bits
    return v


def state_preparation_unitary(state: np.ndarray) -> np.ndarray:
    """A unitary whose first column is ``state``, i.e. ``U|0..0> = state`` (QR completion)."""
    psi = np.asarray(state, dtype=complex).ravel()
    nrm = np.linalg.norm(psi)
    if nrm == 0:
        raise ValueError("state must be non-zero")
    psi = psi / nrm
    M = np.eye(psi.size, dtype=complex)
    M[:, 0] = psi
    Q, R = np.linalg.qr(M)
    Q = Q * R[0, 0]          # |R00| = 1: restores Q[:, 0] == psi exactly (QR fixes it up to R00)
    return Q


def named_state(name: str) -> Tuple[np.ndarray, int]:
    """``(state_vector, n_qubits)`` for ``W<n>``, ``Dicke<n>_<k>`` or ``VBS<n>`` (e.g. ``W4``)."""
    low = name.lower()
    try:
        if low.startswith("dicke"):
            n, k = low[5:].split("_")
            return dicke_state(int(n), int(k)), int(n)
        if low.startswith("vbs"):
            return vbs_state(int(low[3:])), int(low[3:])
        if low.startswith("w") and low[1:].isdigit():
            return w_state(int(low[1:])), int(low[1:])
    except ValueError as exc:
        raise ValueError(f"bad state name {name!r}: {exc}") from None
    raise ValueError(f"unknown state {name!r}; use W<n>, Dicke<n>_<k> or VBS<n>")


def make_state_preparation_problem(state, n_layers: int, **kwargs) -> CircuitSynthesisProblem:
    """Synthesis problem preparing ``state`` from ``|0..0>`` (only the first column of ``U``
    is a care entry; see :func:`state_prep_care`).  ``state`` is a vector or a name from
    :func:`named_state`."""
    if isinstance(state, str):
        vec, q = named_state(state)
        kwargs.setdefault("name", f"{state}_n{n_layers}")
    else:
        vec = np.asarray(state, dtype=complex).ravel()
        q = int(round(np.log2(vec.size)))
        if (1 << q) != vec.size:
            raise ValueError("state length must be a power of two")
    target = state_preparation_unitary(vec)
    return make_circuit_synthesis_problem(target, n_layers, n_qubits=q,
                                          care=state_prep_care(q), **kwargs)


def _extended_named_target(key: str):
    low = key.lower()
    if key in ("B", "Berkeley", "BERKELEY"):
        return berkeley_b_gate(), 2
    if key == "CCZ":
        return multi_controlled_gate(3, "Z"), 3
    if key == "Peres":
        return _peres(), 3
    for pref, kind in (("mcx", "X"), ("mcz", "Z")):
        if low.startswith(pref) and low[3:].isdigit():
            q = int(low[3:])
            return multi_controlled_gate(q, kind), q
    return None


def haar_unitary(dim: int, seed: Optional[int] = None) -> np.ndarray:
    """Haar-random unitary of size ``dim`` (QR of a complex Ginibre matrix)."""
    rng = np.random.default_rng(seed)
    Zc = (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))) / np.sqrt(2)
    Q, R = np.linalg.qr(Zc)
    return Q @ np.diag(np.diag(R) / np.abs(np.diag(R)))


# --------------------------------------------------------------------------- #
# Instance construction / reading (Ising / braid-style interface)
# --------------------------------------------------------------------------- #
def make_circuit_synthesis_problem(
    target: np.ndarray, n_layers: int, n_qubits: Optional[int] = None,
    single_gate_set: Union[str, Dict[str, np.ndarray]] = "clifford_t",
    two_qubit_gate: str = "CX", edges: Optional[Sequence[Tuple[int, int]]] = None,
    directed: bool = True, include_identity: bool = False, name: str = "",
    care: Optional[CareSpec] = None,
) -> CircuitSynthesisProblem:
    """Build a :class:`CircuitSynthesisProblem` to compile ``target`` with an
    ``n_layers``-gate circuit over the given discrete, connectivity-restricted
    gate library.  ``n_qubits`` defaults to ``log2(dim(target))``.  Pass ``care``
    (a :class:`CareSpec`) to restrict the objective to a partial specification /
    don't-care structure (see :func:`create_care_objective_function`)."""
    target = np.asarray(target, dtype=complex)
    d = target.shape[0]
    q = int(round(np.log2(d))) if n_qubits is None else int(n_qubits)
    if (1 << q) != target.shape[0]:
        raise ValueError(f"target dim {d} is not 2^q for the given n_qubits {q}")
    alphabet = make_gate_alphabet(q, single_gate_set, two_qubit_gate, edges,
                                  directed=directed, include_identity=include_identity)
    return CircuitSynthesisProblem(alphabet, target, n_layers, q, name=name, care=care)


def load_circuit_synthesis_instance(
    instance_name: str, n_layers: int,
    single_gate_set: str = "clifford_t", two_qubit_gate: str = "CX",
    edges: Optional[Sequence[Tuple[int, int]]] = None, seed: Optional[int] = None,
) -> Tuple[CircuitSynthesisProblem, Union[float, str]]:
    """Load a named-target compilation instance, mirroring
    ``load_ising_benchmark_instance``: returns ``(problem, optimal_fitness)``.

    ``optimal_fitness`` is the best *achievable* fidelity, which is ``1.0`` only
    when the target is exactly representable by the discrete gate set at some
    length (unknown in general -> ``"Unknown"``; use the qiskit reference or the
    best-found value).  Fitness is bounded above by 1.
    """
    target, q = named_target(instance_name, seed=seed)
    prob = make_circuit_synthesis_problem(
        target, n_layers, n_qubits=q, single_gate_set=single_gate_set,
        two_qubit_gate=two_qubit_gate, edges=edges,
        name=f"{instance_name}_n{n_layers}")
    return prob, "Unknown"
