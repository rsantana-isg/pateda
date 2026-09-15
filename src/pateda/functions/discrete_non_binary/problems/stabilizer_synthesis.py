"""
Problem B -- Clifford / stabilizer circuit design as a discrete-EDA problem
(``docs/QAS_EDA_suitability_analysis.md``).

Find a **Clifford** circuit (gate set ``{H, S, S+, X, CX/CZ}`` -- discrete, NO
continuous parameters) that realises a target:

* a **stabilizer state** (QEC codewords, GHZ, Bell, ...): objective = state
  fidelity ``|<psi_target | V | 0...0>|^2`` -- the "does this encoder prepare the
  code state" task; or
* a **Clifford unitary** (CX, CZ, SWAP, ...): objective = gate fidelity
  ``|Tr(U^dag V)|^2 / d^2``.

Because there are no continuous parameters, the objective is a pure function of
the integer genotype and is exact.  For state targets it is evaluated by a cheap
**state-vector** sweep (``O(2^n)`` per gate) rather than a matrix product.  The
default objective is the prefix-minimum (best truncation), which recovers the
minimum-gate encoder for free.

Scalability note: for many qubits the exact evaluation can use the
Gottesman--Knill **stabilizer formalism** (``O(n^2)`` per gate) instead of dense
simulation; dense simulation is used here and is ample for the small QEC codes
(e.g. the ``[[4,2,2]]`` code, ``n=4``).

References
----------
- D. Gottesman (1998). "The Heisenberg representation of quantum computers."
  (stabilizer formalism / Gottesman--Knill.)
- Wang, Usman, Parampalli, Hollenberg, Myers (2023). "Automated Quantum Circuit
  Design With Nested MCTS." IEEE TQE 4. ([[4,2,2]] encoder / error detection.)
"""

from typing import Callable, List, Optional, Sequence, Tuple, Union
import numpy as np

from pateda.functions.discrete_non_binary.problems.circuit_synthesis import (
    make_gate_alphabet, gate_fidelity, GateSpec)

# Clifford single-qubit set (generates the single-qubit Clifford group with CX/CZ)
CLIFFORD_SINGLE = "clifford"    # {H, S, Sdg, X} in SINGLE_QUBIT_GATE_SETS


# --------------------------------------------------------------------------- #
# Named stabilizer targets
# --------------------------------------------------------------------------- #
def _ket(index: int, n: int) -> np.ndarray:
    v = np.zeros(1 << n, dtype=complex)
    v[index] = 1.0
    return v


def named_stabilizer_target(name: str) -> Tuple[np.ndarray, int, str]:
    """Return ``(target, n_qubits, kind)`` for a named Clifford/stabilizer target.

    Kind ``"state"`` targets (fidelity to a prepared state):
      ``Bell`` (2q); ``GHZ<n>`` e.g. ``GHZ3`` (n q); ``Plus<n>`` (|+>^n);
      ``code422`` = the ``[[4,2,2]]`` logical ``|00>_L`` codeword (4q).
    Kind ``"unitary"`` targets (gate fidelity):
      ``CX``, ``CZ``, ``SWAP`` (2q).
    """
    from pateda.functions.discrete_non_binary.problems.circuit_synthesis import (
        CX, CZ)
    key = name
    if key == "Bell":
        return (_ket(0, 2) + _ket(3, 2)) / np.sqrt(2), 2, "state"
    if key.startswith("GHZ"):
        n = int(key[3:])
        return (_ket(0, n) + _ket((1 << n) - 1, n)) / np.sqrt(2), n, "state"
    if key.startswith("Plus"):
        n = int(key[4:])
        return np.ones(1 << n, dtype=complex) / np.sqrt(1 << n), n, "state"
    if key == "code422":                        # [[4,2,2]] logical |00>_L
        return (_ket(0, 4) + _ket(15, 4)) / np.sqrt(2), 4, "state"
    uni = {"CX": (CX, 2), "CZ": (CZ, 2),
           "SWAP": (np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], complex), 2)}
    if key in uni:
        M, q = uni[key]
        return M, q, "unitary"
    raise ValueError(f"unknown stabilizer target {name!r}")


# --------------------------------------------------------------------------- #
# Problem
# --------------------------------------------------------------------------- #
class StabilizerSynthesisProblem:
    """Clifford circuit that realises a target stabilizer state or Clifford unitary.

    Solution = length-``n`` integer vector over the Clifford alphabet (cardinality
    = ``len(alphabet)``).  Circuit order (gate ``x[0]`` applied first).
    """

    def __init__(self, alphabet: List[GateSpec], target: np.ndarray,
                 target_kind: str, n_qubits: int, name: str = ""):
        self.alphabet = alphabet
        self._mats = [gs.matrix for gs in alphabet]
        self.target = np.asarray(target, dtype=complex)
        self.target_kind = target_kind
        self.n_qubits = int(n_qubits)
        self.n_matrices = None                  # set by factory
        self.cardinality = len(alphabet)
        self.name = name

    # -- decoding --------------------------------------------------------
    def prefix_fidelities(self, x: Sequence[int]) -> np.ndarray:
        """Fidelity of every circuit prefix (first 1..n gates)."""
        x = np.asarray(x).ravel()
        out = np.empty(len(x), dtype=float)
        if self.target_kind == "state":
            psi = _ket(0, self.n_qubits)        # |0...0>
            tgt = self.target.conj()
            for i in range(len(x)):
                psi = self._mats[int(x[i])] @ psi
                out[i] = abs(tgt @ psi) ** 2
        else:                                   # unitary
            d = self.target.shape[0]
            Udag = self.target.conj().T
            V = None
            for i in range(len(x)):
                g = self._mats[int(x[i])]
                V = g if V is None else g @ V
                out[i] = abs(np.trace(Udag @ V)) ** 2 / (d * d)
        return out

    def fidelity(self, x: Sequence[int]) -> float:
        return float(self.prefix_fidelities(x)[-1])

    def best_prefix(self, x: Sequence[int]) -> Tuple[float, int]:
        f = self.prefix_fidelities(x)
        i = int(np.argmax(f))
        return float(f[i]), i + 1

    def best_prefix_length(self, x: Sequence[int]) -> int:
        return self.best_prefix(x)[1]

    def min_error_fitness(self, x: Sequence[int]) -> float:
        return self.best_prefix(x)[0]

    def decode_to_gatelist(self, x: Sequence[int], truncate_to_best: bool = True) -> List[GateSpec]:
        x = np.asarray(x).ravel()
        L = self.best_prefix_length(x) if truncate_to_best else len(x)
        return [self.alphabet[int(x[i])] for i in range(L)]


def make_stabilizer_synthesis_problem(
    target: Union[str, np.ndarray], n_layers: int, target_kind: Optional[str] = None,
    n_qubits: Optional[int] = None, two_qubit_gate: str = "CX",
    edges: Optional[Sequence[Tuple[int, int]]] = None, name: str = "",
) -> StabilizerSynthesisProblem:
    """Build a Clifford stabilizer-synthesis instance.

    ``target`` may be a named target (str -> :func:`named_stabilizer_target`) or a
    matrix (kind ``"unitary"``) / vector (kind ``"state"``); give ``target_kind``
    and ``n_qubits`` when passing an array.
    """
    if isinstance(target, str):
        target, n_qubits, target_kind = named_stabilizer_target(target)
    target = np.asarray(target, dtype=complex)
    if n_qubits is None:
        n_qubits = int(round(np.log2(target.shape[0])))
    if target_kind is None:
        target_kind = "state" if target.ndim == 1 else "unitary"
    alphabet = make_gate_alphabet(n_qubits, CLIFFORD_SINGLE, two_qubit_gate, edges,
                                  directed=True, include_identity=False)
    prob = StabilizerSynthesisProblem(alphabet, target, target_kind, n_qubits,
                                      name=name or f"stab_{target_kind}_n{n_layers}")
    prob.n_matrices = int(n_layers)
    return prob


def create_stabilizer_objective_function(
        problem: StabilizerSynthesisProblem, objective: str = "min_error",
) -> Callable[[np.ndarray], np.ndarray]:
    """Population-aware objective (maximise): ``"min_error"`` = best prefix
    fidelity (minimum-gate encoder); ``"full"`` = full-circuit fidelity."""
    score = problem.min_error_fitness if objective == "min_error" else problem.fidelity

    def obj(pop: np.ndarray) -> np.ndarray:
        pop = np.asarray(pop)
        if pop.ndim == 1:
            return score(pop)
        return np.array([score(pop[i]) for i in range(pop.shape[0])])
    return obj
