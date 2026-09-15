"""
Problem F -- circuit reduction / transpilation to a restricted gate set as a
discrete-EDA problem (``docs/QAS_EDA_suitability_analysis.md``).

Given a target unitary ``U`` and a **restricted (native) gate set**, find a
circuit over that set that (i) equals ``U`` and (ii) uses as few gates as
possible.  The two goals are combined into a single objective with the
**exact-unitary preservation encoded as a penalty**, so the EDA simultaneously
reduces the gate count and drives the circuit to the exact target:

    fitness(x) = reduction_reward(x)  -  lambda * infidelity(x)          (maximise)
               = (1 - n_real_gates(x)/n)  -  lambda * (1 - fidelity(V(x), U))

where the alphabet includes an explicit **identity / no-op** symbol, so a slot
may be empty; ``n_real_gates`` is the number of non-identity slots and
``fidelity`` is the phase-invariant gate fidelity ``|Tr(U^dag V)|^2/d^2``.  With
``lambda`` large, exact preservation dominates and, among circuits that reproduce
``U``, the shortest is preferred -- i.e. Problem A with a length reward and the
unitary-equality constraint turned into a penalty.

This module wraps the sequence-encoding ``CircuitSynthesisProblem`` (restricted
alphabet + identity) from ``circuit_synthesis``.  No qiskit dependency.

Partial specification / don't-cares: passing a ``CareSpec`` (see
``circuit_synthesis``) makes the exactness penalty use the **care fidelity**
instead of the full-unitary fidelity, so the reduction only has to preserve the
specified part of ``U`` (e.g. the ``|0..0>`` column for state preparation).  Use
:meth:`CircuitReductionProblem.care_fitness` /
:func:`create_care_reduction_objective_function`; gates that touch only
don't-care outputs (dead gates) can then be dropped for a shorter circuit.
"""

from typing import Callable, Optional, Sequence, Tuple, Union
import numpy as np

from pateda.functions.discrete_non_binary.problems.circuit_synthesis import (
    make_circuit_synthesis_problem, CircuitSynthesisProblem, gate_fidelity,
    CareSpec)


class CircuitReductionProblem:
    """Reduce ``target`` to a short circuit over a restricted gate set.

    Wraps a :class:`CircuitSynthesisProblem` whose alphabet is the restricted gate
    set plus a no-op; the last alphabet symbol is the identity.  ``penalty`` is
    the ``lambda`` weight of the exact-unitary-preservation penalty.
    """

    def __init__(self, synth: CircuitSynthesisProblem, penalty: float = 2.0,
                 name: str = ""):
        self.synth = synth
        self.penalty = float(penalty)
        self.n_layers = synth.n_layers
        self.n_matrices = synth.n_layers
        self.cardinality = synth.cardinality
        self.n_qubits = synth.n_qubits
        self.target = synth.target
        self.name = name or synth.name
        # the identity symbol is the last one (make_gate_alphabet appends it)
        self._identity_idx = next(
            (i for i, g in enumerate(synth.alphabet) if len(g.targets) == 0), None)

    def n_real_gates(self, x: Sequence[int]) -> int:
        """Number of non-identity gates in the circuit."""
        x = np.asarray(x).ravel()
        if self._identity_idx is None:
            return int(len(x))
        return int(np.sum(x != self._identity_idx))

    def fidelity(self, x: Sequence[int]) -> float:
        """Phase-invariant gate fidelity of the (whole) circuit to ``U``."""
        return gate_fidelity(self.synth.matrix(x), self.target)

    def care_fidelity(self, x: Sequence[int]) -> float:
        """Care-restricted fidelity of the whole circuit (equals :meth:`fidelity`
        when no :class:`CareSpec` is attached to the wrapped synthesis problem)."""
        return self.synth.care_fidelity(x)

    def reduction_reward(self, x: Sequence[int]) -> float:
        return 1.0 - self.n_real_gates(x) / max(1, self.n_layers)

    def fitness(self, x: Sequence[int]) -> float:
        """Combined objective (maximise): reduction reward minus penalty*infidelity."""
        return self.reduction_reward(x) - self.penalty * (1.0 - self.fidelity(x))

    def care_fitness(self, x: Sequence[int]) -> float:
        """Combined objective with the exactness penalty computed on the
        **care fidelity** (reduce modulo the don't-cares):

            fitness(x) = (1 - n_real/n) - lambda * (1 - care_fidelity(x)).

        The circuit is only required to reproduce ``U`` on the specified part
        (e.g. the ``|0..0>`` column for state preparation), so any gate that
        affects only don't-care outputs can be dropped -- a strictly more
        aggressive reduction than :meth:`fitness`."""
        return self.reduction_reward(x) - self.penalty * (1.0 - self.care_fidelity(x))

    def decode(self, x: Sequence[int]) -> dict:
        """Report the reduced circuit: fidelity, gate count, and the gate list.

        When the wrapped problem has a :class:`CareSpec`, also report the
        care-restricted fidelity and exactness."""
        x = np.asarray(x).ravel()
        gates = [g.label() for i in x if len((g := self.synth.alphabet[int(i)]).targets) > 0]
        info = dict(fidelity=self.fidelity(x), n_gates=self.n_real_gates(x),
                    n_2q=sum(1 for g in gates if g.count(",") == 1),
                    circuit=gates, exact=bool(self.fidelity(x) > 1 - 1e-6))
        if self.synth.care is not None:
            cf = self.care_fidelity(x)
            info.update(care_fidelity=cf, care_exact=bool(cf > 1 - 1e-6))
        return info


def make_circuit_reduction_problem(
    target: np.ndarray, n_layers: int, n_qubits: Optional[int] = None,
    restricted_single_set: str = "heron_sx", two_qubit_gate: str = "CZ",
    edges: Optional[Sequence[Tuple[int, int]]] = None, penalty: float = 2.0,
    name: str = "", care: Optional[CareSpec] = None,
) -> CircuitReductionProblem:
    """Build a reduction instance: reduce ``target`` to ``restricted_single_set``
    + ``two_qubit_gate`` (a no-op is added so slots can be empty).  Pass ``care``
    (a :class:`CareSpec`) to reduce *modulo* a partial specification / don't-care
    structure -- use with :func:`create_care_reduction_objective_function`."""
    synth = make_circuit_synthesis_problem(
        target, n_layers, n_qubits=n_qubits, single_gate_set=restricted_single_set,
        two_qubit_gate=two_qubit_gate, edges=edges, include_identity=True, name=name,
        care=care)
    return CircuitReductionProblem(synth, penalty=penalty, name=name)


def create_circuit_reduction_objective_function(
        problem: CircuitReductionProblem) -> Callable[[np.ndarray], np.ndarray]:
    """Population-aware combined objective (maximise) for the reduction problem
    (exact-unitary-preservation penalty)."""
    def obj(pop: np.ndarray) -> np.ndarray:
        pop = np.asarray(pop)
        if pop.ndim == 1:
            return problem.fitness(pop)
        return np.array([problem.fitness(pop[i]) for i in range(pop.shape[0])])
    return obj


def create_care_reduction_objective_function(
        problem: CircuitReductionProblem) -> Callable[[np.ndarray], np.ndarray]:
    """Population-aware combined objective (maximise) whose exactness penalty is
    computed on the **care fidelity** instead of the full-unitary fidelity
    (:meth:`CircuitReductionProblem.care_fitness`).  Requires the wrapped problem
    to carry a :class:`CareSpec`; this is the don't-care-aware counterpart of
    :func:`create_circuit_reduction_objective_function`."""
    if problem.synth.care is None:
        raise ValueError("problem has no CareSpec; pass `care=...` to "
                         "make_circuit_reduction_problem")

    def obj(pop: np.ndarray) -> np.ndarray:
        pop = np.asarray(pop)
        if pop.ndim == 1:
            return problem.care_fitness(pop)
        return np.array([problem.care_fitness(pop[i]) for i in range(pop.shape[0])])
    return obj
