"""Tests for the care-restricted (partial-specification / don't-care) objective
of the quantum circuit-design problems A and F."""
import numpy as np
import pytest

from pateda.functions.discrete_non_binary.problems import (
    named_target, gate_fidelity, partial_fidelity, basis_care, state_prep_care,
    make_circuit_synthesis_problem, create_care_objective_function,
    make_circuit_reduction_problem, create_care_reduction_objective_function,
    create_circuit_reduction_objective_function, CareSpec)
from pateda.functions.discrete_non_binary.problems.circuit_synthesis import haar_unitary


@pytest.mark.parametrize("q", [1, 2, 3])
def test_full_basis_care_equals_gate_fidelity(q):
    """A full computational basis is a no-op relaxation: partial == gate fidelity."""
    U = haar_unitary(1 << q, seed=q)
    V = haar_unitary(1 << q, seed=q + 100)
    full = basis_care(q)
    assert partial_fidelity(V, U, full) == pytest.approx(gate_fidelity(V, U), abs=1e-12)
    assert partial_fidelity(U, U, full) == pytest.approx(1.0, abs=1e-12)


def test_state_prep_care_is_first_column_state_fidelity():
    H, _ = named_target("H")
    sp = state_prep_care(1)
    assert partial_fidelity(H, H, sp) == pytest.approx(1.0, abs=1e-12)
    # <H0|I|0> = <+|0> = 1/sqrt2  ->  fidelity 1/2
    assert partial_fidelity(np.eye(2, dtype=complex), H, sp) == pytest.approx(0.5, abs=1e-12)


def test_dont_care_grows_the_solution_set():
    """Identity is care-exact for CZ prepared from |00> though gate fidelity < 1."""
    CZ, _ = named_target("CZ")
    I4 = np.eye(4, dtype=complex)
    assert gate_fidelity(I4, CZ) < 1 - 1e-6
    assert partial_fidelity(I4, CZ, state_prep_care(2)) == pytest.approx(1.0, abs=1e-12)


def test_mask_care():
    U2 = named_target("CX")[0]
    I4 = np.eye(4, dtype=complex)
    full_mask = CareSpec(mask=np.ones((4, 4)))
    assert partial_fidelity(I4, U2, full_mask) == pytest.approx(gate_fidelity(I4, U2), abs=1e-12)
    col0 = np.zeros((4, 4)); col0[:, 0] = 1        # first-column-only specification
    assert partial_fidelity(I4, U2, CareSpec(mask=col0)) == pytest.approx(1.0, abs=1e-12)


def test_problem_A_care_objective_consistency():
    H, _ = named_target("H")
    sp = state_prep_care(1)
    prob = make_circuit_synthesis_problem(H, n_layers=6, single_gate_set="heron_sx",
                                          two_qubit_gate="CZ", care=sp)
    x = np.random.default_rng(0).integers(0, prob.cardinality, size=prob.n_matrices)
    assert prob.care_fidelity(x) == pytest.approx(
        partial_fidelity(prob.matrix(x), H, sp), abs=1e-10)
    pf = prob.care_prefix_fidelities(x)
    assert pf[-1] == pytest.approx(prob.care_fidelity(x), abs=1e-10)
    obj = create_care_objective_function(prob, objective="min_error")
    assert float(obj(x)) == pytest.approx(pf.max(), abs=1e-10)


def test_problem_F_care_fitness_shortens_reduction():
    CZ, _ = named_target("CZ")
    sp2 = state_prep_care(2)
    red = make_circuit_reduction_problem(CZ, n_layers=8, restricted_single_set="heron_sx",
                                         two_qubit_gate="CZ", penalty=2.0, care=sp2)
    empty = np.full(red.n_layers, red._identity_idx)
    assert red.care_fidelity(empty) == pytest.approx(1.0, abs=1e-12)
    assert red.fidelity(empty) < 1 - 1e-6
    assert red.care_fitness(empty) == pytest.approx(1.0, abs=1e-12)        # reward 1, no penalty
    assert red.fitness(empty) < red.care_fitness(empty) - 1e-6            # exact objective penalised
    care_obj = create_care_reduction_objective_function(red)
    exact_obj = create_circuit_reduction_objective_function(red)
    pop = np.vstack([empty,
                     np.random.default_rng(1).integers(0, red.cardinality, size=(3, red.n_layers))])
    co, eo = care_obj(pop), exact_obj(pop)
    assert int(np.argmax(co)) == 0                                       # empty circuit wins
    assert np.all(co >= eo - 1e-9)                                       # relaxation
    d = red.decode(empty)
    assert d["care_fidelity"] == pytest.approx(1.0) and d["care_exact"]


def test_care_objective_requires_care_spec():
    H, _ = named_target("H")
    prob = make_circuit_synthesis_problem(H, n_layers=4, single_gate_set="heron_sx")
    with pytest.raises(ValueError):
        create_care_objective_function(prob)
    red = make_circuit_reduction_problem(named_target("CZ")[0], n_layers=4)
    with pytest.raises(ValueError):
        create_care_reduction_objective_function(red)
