"""Phase 2 benchmark problems: toy functions, ContactGraphMRFProblem, qubit routing, circuit targets."""
import numpy as np
import pytest

from pateda.functions.continuous.toy_functions import (
    levy, zakharov, sum_of_powers, dixon_price, dixon_price_optimum, styblinski_tang,
    STYBLINSKI_TANG_ARGMIN, STYBLINSKI_TANG_MIN_PER_DIM, get_function,
)
from pateda.functions.discrete_non_binary.problems import (
    ContactGraphMRFProblem, QubitRoutingProblem, validate_route, coupling_graph,
    COUPLING_GRAPHS, random_cx_circuit, ghz_circuit, qft_like_circuit,
    create_qubit_routing_objective_function, create_contact_graph_mrf_objective_function,
)


# ----------------------------------------------------------------- toy functions
@pytest.mark.parametrize("n", [1, 2, 5, 30])
def test_toy_functions_hit_known_optima(n):
    assert abs(float(levy(np.ones(n)))) < 1e-12
    assert abs(float(zakharov(np.zeros(n)))) < 1e-12
    assert abs(float(sum_of_powers(np.zeros(n)))) < 1e-12
    assert abs(float(dixon_price(dixon_price_optimum(n)))) < 1e-12
    xstar = np.full(n, STYBLINSKI_TANG_ARGMIN)
    assert abs(float(styblinski_tang(xstar)) - STYBLINSKI_TANG_MIN_PER_DIM * n) < 1e-9


def test_toy_functions_are_minima_not_saddles():
    rng = np.random.default_rng(0)
    for fn, xs in [(sum_of_powers, np.zeros(4)), (dixon_price, dixon_price_optimum(4)),
                   (styblinski_tang, np.full(4, STYBLINSKI_TANG_ARGMIN))]:
        f0 = float(fn(xs))
        for _ in range(200):
            assert float(fn(xs + 1e-3 * rng.normal(size=4))) >= f0 - 1e-12


def test_toy_functions_batch_equals_single_and_registered():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, size=(7, 6))
    for name in ("sum_of_powers", "dixon_price", "styblinski_tang"):
        fn = get_function(name)
        batch = fn(X)
        assert batch.shape == (7,)
        assert np.allclose(batch, [float(fn(r)) for r in X])


def test_dixon_price_matches_definition():
    x = np.array([0.3, -1.2, 0.7])
    ref = (x[0] - 1) ** 2 + sum((i + 1) * (2 * x[i] ** 2 - x[i - 1]) ** 2 for i in (1, 2))
    assert float(dixon_price(x)) == pytest.approx(ref)


# ------------------------------------------------------------ ContactGraphMRFProblem
def _naive_energy(p, x):
    e = sum(p._unary_flat[p._u_off[i] + x[i]] for i in range(p.n_vars))
    for (i, j), tab in zip(p.edges, p._tables):
        e += tab[x[i], x[j]]
    return e


def test_mrf_energy_matches_naive_on_mixed_cardinalities():
    p = ContactGraphMRFProblem.random_instance(7, [2, 3, 4, 2, 5, 3, 2], edge_prob=0.5, seed=4)
    rng = np.random.default_rng(0)
    pop = np.array([[rng.integers(0, c) for c in p.cardinality] for _ in range(50)])
    assert np.allclose(p.energy(pop), [_naive_energy(p, r) for r in pop])
    assert np.allclose(p.evaluate(pop), -p.energy(pop))
    assert np.allclose(p.evaluate(pop, minimize=True), p.energy(pop))


def test_mrf_exact_tiny_instance():
    h = [np.array([0.0, 1.0]), np.array([2.0, 0.0])]
    J = {(0, 1): np.array([[0.5, -3.0], [1.0, 0.0]])}
    p = ContactGraphMRFProblem([2, 2], h, J)
    # E(x0,x1) = h0[x0] + h1[x1] + J[x0,x1]
    assert np.allclose(p.energy(np.array([[0, 0], [0, 1], [1, 0], [1, 1]])),
                       [0 + 2 + 0.5, 0 + 0 - 3.0, 1 + 2 + 1.0, 1 + 0 + 0.0])
    x, e = p.exhaustive_minimum()
    assert e == pytest.approx(-3.0) and list(x) == [0, 1]


def test_mrf_edge_orientation_is_transposed_and_interaction_matrix():
    J = np.arange(6.0).reshape(2, 3)
    p = ContactGraphMRFProblem([3, 2], None, {(1, 0): J})
    assert p.edges == [(0, 1)]
    assert p.energy(np.array([[2, 1]]))[0] == J[1, 2]
    m = p.interaction_matrix
    assert (m == m.T).all() and m[0, 1] == 1 and (np.diag(m) == 1).all()


def test_mrf_interaction_matrix_of_lattice():
    p = ContactGraphMRFProblem.lattice_instance(3, 3, seed=0)
    m = p.interaction_matrix
    assert p.n_edges == 12 and (m.sum() - 9) == 24


def test_mrf_input_validation():
    with pytest.raises(ValueError):
        ContactGraphMRFProblem([2, 2], None, {(0, 1): np.zeros((3, 2))})
    with pytest.raises(ValueError):
        ContactGraphMRFProblem([2, 2], None, {(0, 0): np.zeros((2, 2))})
    with pytest.raises(ValueError):
        ContactGraphMRFProblem([2, 2], None, {(0, 1): np.zeros((2, 2)), (1, 0): np.zeros((2, 2))})
    with pytest.raises(ValueError):
        ContactGraphMRFProblem([2, 2], None, {(0, 1): np.full((2, 2), np.nan)})
    p = ContactGraphMRFProblem([2, 2], None, {})
    with pytest.raises(ValueError):
        p.energy(np.array([[0, 2]]))


def test_mrf_from_contact_potentials_uses_external_matrix():
    pot = np.array([[0.0, -1.0, 0.5], [-1.0, 0.0, 2.0], [0.5, 2.0, 0.0]])
    p = ContactGraphMRFProblem.from_contact_potentials([(0, 1), (1, 2), (2, 1)], pot, residues=range(3))
    assert p.n_edges == 2
    assert p.energy(np.array([[0, 1, 2]]))[0] == pytest.approx(pot[0, 1] + pot[1, 2])


def test_mrf_no_biological_data_is_bundled():
    import pateda.functions.discrete_non_binary.problems.contact_graph_mrf as m
    src = open(m.__file__).read().lower()
    assert "np.load" not in src and "open(" not in src


def test_mrf_solved_by_treeeda_and_intfda():
    from pateda.algorithms.discrete import TreeEDAR, IntFDA
    p = ContactGraphMRFProblem.random_instance(10, [2, 3, 2, 4, 3, 2, 3, 2, 4, 3], 0.2, seed=2)
    f = create_contact_graph_mrf_objective_function(p)
    _, e_opt = p.exhaustive_minimum()
    rng = np.random.default_rng(0)
    rand_best = max(f(np.array([rng.integers(0, c) for c in p.cardinality])) for _ in range(300))
    for cls in (TreeEDAR, IntFDA):
        kw = dict(n_vars=p.n_vars, cardinality=p.cardinality, fitness_func=f, pop_size=200,
                  n_gen=25, random_seed=1)
        if cls is TreeEDAR:
            kw["interaction_matrix"] = p.interaction_matrix
        st, _ = cls(**kw).run()
        assert st.best_fitness_overall >= rand_best - 1e-9
        assert st.best_fitness_overall <= -e_opt + 1e-9      # cannot exceed the exact optimum


# ----------------------------------------------------------------- qubit routing
def test_coupling_graphs_are_connected_and_symmetric_edges_unique():
    import networkx as nx
    for name, edges in COUPLING_GRAPHS.items():
        G = nx.Graph(edges)
        assert nx.is_connected(G), name
        assert all(a < b for a, b in edges) and len(set(edges)) == len(edges)
    assert len(COUPLING_GRAPHS["bowtie5"]) == 6
    assert nx.is_connected(nx.Graph(coupling_graph("heavy_hex", 1, 2)))
    assert max(dict(nx.Graph(coupling_graph("heavy_hex", 2, 2)).degree).values()) <= 3


def test_routing_ghz_on_line_needs_no_swaps():
    pr = QubitRoutingProblem(ghz_circuit(6), coupling_graph("line", 6))
    x = np.zeros(pr.n_vars, dtype=int)
    x[:6] = np.arange(6)                                  # identity placement
    r = pr.decode(x)
    assert r.complete and r.n_swaps == 0
    assert validate_route(pr, r)[0]
    assert pr.evaluate(x[None, :])[0] == 0.0


def test_routing_single_swap_example():
    # gates (0,1),(0,2) on a line 0-1-2 with identity layout: (0,2) needs one swap
    pr = QubitRoutingProblem([(0, 1), (0, 2)], [(0, 1), (1, 2)], n_slots=2)
    x = np.array([0, 1, 2, 1, 0])           # swap edge 0 = (0,1) after layout
    r = pr.decode(x)
    assert r.complete and r.n_swaps == 1 and r.extra_cnots == 3
    assert validate_route(pr, r)[0]
    f = pr.evaluate(x[None, :])[0]
    assert f == -3.0


def test_routing_incomplete_is_penalised_below_every_complete_solution():
    pr = QubitRoutingProblem(qft_like_circuit(4), coupling_graph("line", 4))
    rng = np.random.default_rng(0)
    pop = np.array([pr.random_solution(rng) for _ in range(300)])
    fit = pr.evaluate(pop)
    routes = [pr.decode(x) for x in pop]
    complete = [f for f, r in zip(fit, routes) if r.complete]
    incomplete = [f for f, r in zip(fit, routes) if not r.complete]
    assert incomplete, "need incomplete samples for this test"
    if complete:
        assert max(incomplete) < min(complete)


def test_routing_random_routes_are_always_legal():
    pr = QubitRoutingProblem(random_cx_circuit(7, 20, seed=5), coupling_graph("grid", 3, 3),
                             n_physical=9)
    rng = np.random.default_rng(1)
    for _ in range(100):
        r = pr.decode(pr.random_solution(rng))
        ok, msg = validate_route(pr, r)
        assert ok, msg


def test_validate_route_detects_tampering():
    pr = QubitRoutingProblem([(0, 2), (0, 1)], [(0, 1), (1, 2)], n_slots=3)
    x = np.array([0, 1, 2, 1, 0, 0])
    r = pr.decode(x)
    assert r.complete and validate_route(pr, r)[0]
    from copy import deepcopy
    bad = deepcopy(r)
    bad.ops = [op for op in bad.ops if op[0] != "swap"]                  # drop the SWAP
    assert not validate_route(pr, bad)[0]
    bad2 = deepcopy(r)
    bad2.ops = [("swap", 0, 2)] + r.ops                                  # non-edge swap
    assert not validate_route(pr, bad2)[0]
    bad3 = deepcopy(r)
    bad3.ops = list(reversed([op for op in r.ops if op[0] == "gate"])) + [op for op in r.ops if op[0] == "swap"]
    assert not validate_route(pr, bad3)[0]


def test_routing_depth_metric_counts_swap_as_three_layers():
    pr = QubitRoutingProblem([(0, 1), (0, 2)], [(0, 1), (1, 2)], n_slots=2, metric="depth")
    x = np.array([0, 1, 2, 1, 0])
    r = pr.decode(x)
    assert r.depth == 1 + 3 + 1
    assert pr.evaluate(x[None, :])[0] == -5.0


def test_routing_rejects_bad_input():
    with pytest.raises(ValueError):
        QubitRoutingProblem([(0, 3)], [(0, 1), (1, 2)])           # needs 4 qubits, device has 3
    with pytest.raises(ValueError):
        QubitRoutingProblem([(0, 0)], [(0, 1)])
    pr = QubitRoutingProblem([(0, 1)], [(0, 1)], n_slots=1)
    with pytest.raises(ValueError):
        pr.decode(np.array([0, 1, 5]))


def test_routing_eda_beats_random_routing():
    from pateda.algorithms.discrete import UMDA, TreeEDA
    pr = QubitRoutingProblem(random_cx_circuit(6, 14, seed=3), coupling_graph("line", 6))
    f = create_qubit_routing_objective_function(pr)
    rand = pr.random_routing_cost(300, seed=0)
    for cls in (UMDA, TreeEDA):
        st, _ = cls(n_vars=pr.n_vars, cardinality=pr.cardinality, fitness_func=f,
                    pop_size=300, n_gen=40, selection_ratio=0.5, random_seed=0).run()
        best = st.best_fitness_overall
        assert best > rand
        route = pr.decode(st.best_individual)
        assert route.complete and validate_route(pr, route)[0]


# ------------------------------------------------------------- circuit targets
def test_extended_targets_are_unitary_and_correct():
    from pateda.functions.discrete_non_binary.problems import circuit_synthesis as cs
    from scipy.linalg import expm
    X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]])
    B = expm(1j * (np.pi / 4 * np.kron(X, X) + np.pi / 8 * np.kron(Y, Y)))
    assert np.allclose(cs.named_target("B")[0], B)
    for name in ("B", "CCZ", "Peres", "MCX4", "MCZ4", "MCX2"):
        U, q = cs.named_target(name)
        assert np.allclose(U @ U.conj().T, np.eye(1 << q)), name
    assert np.allclose(cs.named_target("MCX3")[0], cs.named_target("Toffoli")[0])
    ccz = cs.named_target("CCZ")[0]
    assert np.allclose(np.diag(ccz), [1, 1, 1, 1, 1, 1, 1, -1])
    peres = cs.named_target("Peres")[0]
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                v = np.zeros(8); v[a | (b << 1) | (c << 2)] = 1
                out = np.argmax(abs(peres @ v))
                assert out == (a | ((a ^ b) << 1) | (((a & b) ^ c) << 2))


def test_b_gate_products_stay_unitary():
    from pateda.functions.discrete_non_binary.problems import circuit_synthesis as cs
    Bm = cs.berkeley_b_gate()
    assert np.allclose((Bm @ Bm) @ (Bm @ Bm).conj().T, np.eye(4))


@pytest.mark.parametrize("name,expect_q", [("W3", 3), ("W4", 4), ("Dicke4_2", 4), ("VBS4", 4), ("Dicke5_1", 5)])
def test_state_targets(name, expect_q):
    from pateda.functions.discrete_non_binary.problems import circuit_synthesis as cs
    v, q = cs.named_state(name)
    assert q == expect_q and np.linalg.norm(v) == pytest.approx(1.0)
    U = cs.state_preparation_unitary(v)
    assert np.allclose(U[:, 0], v) and np.allclose(U @ U.conj().T, np.eye(1 << q))


def test_w_dicke_vbs_definitions():
    from pateda.functions.discrete_non_binary.problems import circuit_synthesis as cs
    w = cs.w_state(3)
    assert np.allclose(np.abs(w[[1, 2, 4]]), 1 / np.sqrt(3)) and np.allclose(w[[0, 3, 5, 6, 7]], 0)
    d = cs.dicke_state(4, 2)
    assert np.count_nonzero(d) == 6
    v = cs.vbs_state(4)
    assert np.count_nonzero(v) == 4
    with pytest.raises(ValueError):
        cs.vbs_state(3)
    with pytest.raises(ValueError):
        cs.named_state("Foo3")


def test_state_preparation_problem_uses_care_fitness():
    from pateda.functions.discrete_non_binary.problems import circuit_synthesis as cs
    prob = cs.make_state_preparation_problem("W3", n_layers=6)
    assert prob.care is not None and prob.n_qubits == 3
    x = np.zeros(6, dtype=int)
    val = cs.create_care_objective_function(prob)(x)
    assert 0.0 <= val <= 1.0


def test_benchmark_regression_fixes():
    from pateda.functions.continuous.toy_functions.benchmarks import dixon_price_optimum
    from pateda.functions.discrete_non_binary.problems import (
        QubitRoutingProblem,
        ContactGraphMRFProblem,
        berkeley_b_gate,
        w_state,
        vbs_state,
        make_state_preparation_problem,
    )

    # dixon_price_optimum does not overflow at high n
    x_star = dixon_price_optimum(1500)
    assert x_star.shape == (1500,) and np.all(np.isfinite(x_star))

    # Disconnected coupling graph raises ValueError instead of looping forever
    from pateda.functions.discrete_non_binary.problems.qubit_routing import RoutedCircuit, validate_route
    disc = QubitRoutingProblem(circuit=[(0, 2)], edges=[(0, 1), (2, 3)], n_physical=4)
    with pytest.raises(ValueError, match="disconnected"):
        disc.greedy_shortest_path_cost()
    # validate_route checks n_swaps consistency and ordered (control, target) endpoints
    bad_swaps = RoutedCircuit(initial_layout=[0, 1, 2], ops=[], n_swaps=1, depth=0, n_unexecuted=1, gate_order=[])
    ok, _ = validate_route(disc, bad_swaps)
    assert not ok
    conn = QubitRoutingProblem(circuit=[(0, 1)], edges=[(0, 1)], n_physical=2)
    swapped_gate = RoutedCircuit(initial_layout=[0, 1], ops=[("gate", 0, 1, 0)], n_swaps=0, depth=1, n_unexecuted=0, gate_order=[0])
    ok2, _ = validate_route(conn, swapped_gate)
    assert not ok2

    # ContactGraphMRFProblem transposes reversed contacts (a > b) and accepts 2D unary
    pot = np.array([[0.0, 5.0], [1.0, 0.0]])                    # asymmetric: (x_1=0, x_0=1) -> pot[0, 1] == 5
    unary = np.array([[0.5, 0.0], [0.0, 0.5]])
    mrf = ContactGraphMRFProblem.from_contact_potentials(
        contacts=[(1, 0)], potential=pot, residues=[0, 1], unary=unary
    )
    assert float(mrf.energy(np.array([1, 0]))[0]) == pytest.approx(5.0)
    assert float(mrf.energy(np.array([0, 1]))[0]) == pytest.approx(1.0 + 0.5 + 0.5)

    # Exports and vbs_state(0) validation
    assert berkeley_b_gate().shape == (4, 4) and w_state(3).shape == (8,)
    assert make_state_preparation_problem("W3", n_layers=4).care is not None
    with pytest.raises(ValueError):
        vbs_state(0)
