"""
Equivalence tests for newly accelerated objective functions and combinatorial benchmarks.

Validates Guarantee 1:
Every accelerated function produces mathematical equivalence (atol <= 1e-11)
against the pure-Python reference implementation for both single solution
evaluations and population evaluations.
"""

import pytest
import numpy as np

from pateda._accelerated import (
    has_c_problems,
    set_cython_acceleration,
)
from pateda.functions.discrete_binary.toy_functions.deceptive import (
    deceptive3,
    evaluate_deceptive3_population,
)
from pateda.functions.discrete_binary.toy_functions.trap import (
    trap_n,
    step_trap_n,
    bimodal_trap_n,
    asymmetric_trap_n,
    create_trap_objective_function,
    create_step_trap_objective_function,
    create_bimodal_trap_objective_function,
    create_asymmetric_trap_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.onemax import (
    onemax,
    evaluate_onemax_population,
)
from pateda.functions.discrete_binary.toy_functions.onemax_prime import (
    onemax_prime,
    create_onemax_prime_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.four_peaks import (
    four_peaks,
    create_four_peaks_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.six_peaks import (
    six_peaks,
    create_six_peaks_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.continuous_peaks import (
    continuous_peaks,
    create_continuous_peaks_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.hierarchical_functions.hiff import (
    hiff,
    create_hiff_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.leading_traps import (
    leading_traps_n,
    create_leading_traps_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.checkerboard import (
    checkerboard,
    create_checkerboard_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.plateau import (
    plateau,
    create_plateau_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.hard_jump import (
    hard_jump,
    create_hard_jump_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.parity_modular import (
    parity_modular,
    create_parity_modular_objective_function,
)
from pateda.functions.discrete_binary.problems.equal_products import (
    EqualProductsInstance,
    eval_equal_products,
    create_equal_products_objective_function,
)
from pateda.functions.discrete_binary.problems.max_cut import (
    MaxCutInstance,
    eval_max_cut,
    create_max_cut_objective_function,
)
from pateda.functions.discrete_binary.problems.max_clique import (
    MaxCliqueInstance,
    eval_max_clique,
    create_max_clique_objective_function,
)
from pateda.functions.discrete_binary.problems.max_independent_set import (
    MaxIndependentSetInstance,
    eval_max_independent_set,
    create_max_independent_set_objective_function,
)
from pateda.functions.discrete_binary.problems.dominating_set import (
    DominatingSetInstance,
    eval_dominating_set,
    create_dominating_set_objective_function,
)
from pateda.functions.discrete_binary.problems.sat import (
    SATInstance,
    evaluate_sat,
)
from pateda.functions.discrete_binary.problems.overlapped_chains import (
    generate_random_overlapped_chains,
    overlapped_chains,
    create_overlapped_chains_objective_function,
)
from pateda.functions.discrete_non_binary.problems.graph_coloring import (
    GraphColoringInstance,
    eval_graph_coloring,
    create_graph_coloring_objective_function,
)


@pytest.mark.skipif(not has_c_problems(), reason="c_problems extension unavailable")
class TestToyFunctionsEquivalence:
    """Mathematical equivalence tests for toy benchmark functions."""

    def test_deceptive3_equivalence(self):
        rng = np.random.default_rng(42)
        pop = rng.integers(0, 2, size=(30, 21), dtype=int)

        set_cython_acceleration(False)
        py_single = [deceptive3(ind) for ind in pop]
        py_pop = evaluate_deceptive3_population(pop)

        set_cython_acceleration(True)
        cy_single = [deceptive3(ind) for ind in pop]
        cy_pop = evaluate_deceptive3_population(pop)

        np.testing.assert_allclose(cy_single, py_single, atol=1e-11)
        np.testing.assert_allclose(cy_pop, py_pop, atol=1e-11)
        np.testing.assert_allclose(cy_pop, cy_single, atol=1e-11)

    @pytest.mark.parametrize("n_trap", [3, 4, 5, 7])
    def test_trap_n_equivalence(self, n_trap):
        rng = np.random.default_rng(100)
        pop = rng.integers(0, 2, size=(25, n_trap * 4), dtype=int)
        obj_func = create_trap_objective_function(n_trap=n_trap)

        set_cython_acceleration(False)
        py_single = [trap_n(ind, n_trap) for ind in pop]
        py_pop = obj_func(pop)

        set_cython_acceleration(True)
        cy_single = [trap_n(ind, n_trap) for ind in pop]
        cy_pop = obj_func(pop)

        np.testing.assert_allclose(cy_single, py_single, atol=1e-11)
        np.testing.assert_allclose(cy_pop, py_pop, atol=1e-11)
        np.testing.assert_allclose(cy_pop, cy_single, atol=1e-11)

    @pytest.mark.parametrize("k,s", [(4, 2), (6, 2), (7, 3)])
    def test_step_trap_n_equivalence(self, k, s):
        rng = np.random.default_rng(101)
        pop = rng.integers(0, 2, size=(25, k * 3), dtype=int)
        obj_func = create_step_trap_objective_function(k=k, s=s)

        set_cython_acceleration(False)
        py_single = [step_trap_n(ind, k=k, s=s) for ind in pop]
        py_pop = obj_func(pop)

        set_cython_acceleration(True)
        cy_single = [step_trap_n(ind, k=k, s=s) for ind in pop]
        cy_pop = obj_func(pop)

        np.testing.assert_allclose(cy_single, py_single, atol=1e-11)
        np.testing.assert_allclose(cy_pop, py_pop, atol=1e-11)

    @pytest.mark.parametrize("k", [4, 6, 8])
    def test_bimodal_trap_n_equivalence(self, k):
        rng = np.random.default_rng(102)
        pop = rng.integers(0, 2, size=(25, k * 3), dtype=int)
        obj_func = create_bimodal_trap_objective_function(k=k)

        set_cython_acceleration(False)
        py_single = [bimodal_trap_n(ind, k=k) for ind in pop]
        py_pop = obj_func(pop)

        set_cython_acceleration(True)
        cy_single = [bimodal_trap_n(ind, k=k) for ind in pop]
        cy_pop = obj_func(pop)

        np.testing.assert_allclose(cy_single, py_single, atol=1e-11)
        np.testing.assert_allclose(cy_pop, py_pop, atol=1e-11)

    @pytest.mark.parametrize("k", [4, 5, 7])
    def test_asymmetric_trap_n_equivalence(self, k):
        rng = np.random.default_rng(103)
        pop = rng.integers(0, 2, size=(25, k * 3), dtype=int)
        obj_func = create_asymmetric_trap_objective_function(k=k)

        set_cython_acceleration(False)
        py_single = [asymmetric_trap_n(ind, k=k) for ind in pop]
        py_pop = obj_func(pop)

        set_cython_acceleration(True)
        cy_single = [asymmetric_trap_n(ind, k=k) for ind in pop]
        cy_pop = obj_func(pop)

        np.testing.assert_allclose(cy_single, py_single, atol=1e-11)
        np.testing.assert_allclose(cy_pop, py_pop, atol=1e-11)

    def test_onemax_and_onemax_prime_equivalence(self):
        rng = np.random.default_rng(104)
        pop = rng.integers(0, 2, size=(30, 20), dtype=int)
        # Ensure at least one all-zeros row to test the deceptive attractor in onemax_prime
        pop[0] = 0
        pop[1] = 1

        prime_obj = create_onemax_prime_objective_function()

        set_cython_acceleration(False)
        py_om_single = [onemax(ind) for ind in pop]
        py_om_pop = evaluate_onemax_population(pop)
        py_omp_single = [onemax_prime(ind) for ind in pop]
        py_omp_pop = prime_obj(pop)

        set_cython_acceleration(True)
        cy_om_single = [onemax(ind) for ind in pop]
        cy_om_pop = evaluate_onemax_population(pop)
        cy_omp_single = [onemax_prime(ind) for ind in pop]
        cy_omp_pop = prime_obj(pop)

        np.testing.assert_allclose(cy_om_single, py_om_single, atol=1e-11)
        np.testing.assert_allclose(cy_om_pop, py_om_pop, atol=1e-11)
        np.testing.assert_allclose(cy_omp_single, py_omp_single, atol=1e-11)
        np.testing.assert_allclose(cy_omp_pop, py_omp_pop, atol=1e-11)

    @pytest.mark.parametrize("t", [2, 5, 8])
    def test_peaks_family_equivalence(self, t):
        rng = np.random.default_rng(105)
        pop = rng.integers(0, 2, size=(25, 24), dtype=int)

        four_obj = create_four_peaks_objective_function(t=t)
        six_obj = create_six_peaks_objective_function(t=t)
        cont_obj = create_continuous_peaks_objective_function(t=t)

        set_cython_acceleration(False)
        py_four_single = [four_peaks(ind, t) for ind in pop]
        py_four_pop = four_obj(pop)
        py_six_single = [six_peaks(ind, t) for ind in pop]
        py_six_pop = six_obj(pop)
        py_cont_single = [continuous_peaks(ind, t) for ind in pop]
        py_cont_pop = cont_obj(pop)

        set_cython_acceleration(True)
        cy_four_single = [four_peaks(ind, t) for ind in pop]
        cy_four_pop = four_obj(pop)
        cy_six_single = [six_peaks(ind, t) for ind in pop]
        cy_six_pop = six_obj(pop)
        cy_cont_single = [continuous_peaks(ind, t) for ind in pop]
        cy_cont_pop = cont_obj(pop)

        np.testing.assert_allclose(cy_four_single, py_four_single, atol=1e-11)
        np.testing.assert_allclose(cy_four_pop, py_four_pop, atol=1e-11)
        np.testing.assert_allclose(cy_six_single, py_six_single, atol=1e-11)
        np.testing.assert_allclose(cy_six_pop, py_six_pop, atol=1e-11)
        np.testing.assert_allclose(cy_cont_single, py_cont_single, atol=1e-11)
        np.testing.assert_allclose(cy_cont_pop, py_cont_pop, atol=1e-11)

    @pytest.mark.parametrize("n_vars", [8, 16, 32])
    def test_hiff_equivalence(self, n_vars):
        rng = np.random.default_rng(106)
        pop = rng.integers(0, 2, size=(20, n_vars), dtype=int)
        pop[0] = 0
        pop[1] = 1

        hiff_obj = create_hiff_objective_function()

        set_cython_acceleration(False)
        py_single = [hiff(ind) for ind in pop]
        py_pop = hiff_obj(pop)

        set_cython_acceleration(True)
        cy_single = [hiff(ind) for ind in pop]
        cy_pop = hiff_obj(pop)

        np.testing.assert_allclose(cy_single, py_single, atol=1e-11)
        np.testing.assert_allclose(cy_pop, py_pop, atol=1e-11)

    @pytest.mark.parametrize("k", [3, 4, 5])
    def test_leading_traps_equivalence(self, k):
        rng = np.random.default_rng(107)
        pop = rng.integers(0, 2, size=(20, k * 4), dtype=int)
        obj = create_leading_traps_objective_function(k=k)

        set_cython_acceleration(False)
        py_single = [leading_traps_n(ind, k) for ind in pop]
        py_pop = obj(pop)

        set_cython_acceleration(True)
        cy_single = [leading_traps_n(ind, k) for ind in pop]
        cy_pop = obj(pop)

        np.testing.assert_allclose(cy_single, py_single, atol=1e-11)
        np.testing.assert_allclose(cy_pop, py_pop, atol=1e-11)

    def test_checkerboard_plateau_hardjump_parity_equivalence(self):
        rng = np.random.default_rng(108)

        # Checkerboard (5x5 = 25 vars)
        pop_cb = rng.integers(0, 2, size=(15, 25), dtype=int)
        cb_obj = create_checkerboard_objective_function(n=5)

        set_cython_acceleration(False)
        py_cb_single = [checkerboard(ind, n=5) for ind in pop_cb]
        py_cb_pop = cb_obj(pop_cb)

        set_cython_acceleration(True)
        cy_cb_single = [checkerboard(ind, n=5) for ind in pop_cb]
        cy_cb_pop = cb_obj(pop_cb)

        np.testing.assert_allclose(cy_cb_single, py_cb_single, atol=1e-11)
        np.testing.assert_allclose(cy_cb_pop, py_cb_pop, atol=1e-11)

        # Plateau (18 vars = 6 blocks of 3)
        pop_pl = rng.integers(0, 2, size=(15, 18), dtype=int)
        pl_obj = create_plateau_objective_function()

        set_cython_acceleration(False)
        py_pl_single = [plateau(ind) for ind in pop_pl]
        py_pl_pop = pl_obj(pop_pl)

        set_cython_acceleration(True)
        cy_pl_single = [plateau(ind) for ind in pop_pl]
        cy_pl_pop = pl_obj(pop_pl)

        np.testing.assert_allclose(cy_pl_single, py_pl_single, atol=1e-11)
        np.testing.assert_allclose(cy_pl_pop, py_pl_pop, atol=1e-11)

        # HardJump (20 vars, m=10, delta=0.5)
        pop_hj = rng.integers(0, 2, size=(15, 20), dtype=int)
        hj_obj = create_hard_jump_objective_function(m=10, delta=0.5)

        set_cython_acceleration(False)
        py_hj_single = [hard_jump(ind, m=10, delta=0.5) for ind in pop_hj]
        py_hj_pop = hj_obj(pop_hj)

        set_cython_acceleration(True)
        cy_hj_single = [hard_jump(ind, m=10, delta=0.5) for ind in pop_hj]
        cy_hj_pop = hj_obj(pop_hj)

        np.testing.assert_allclose(cy_hj_single, py_hj_single, atol=1e-11)
        np.testing.assert_allclose(cy_hj_pop, py_hj_pop, atol=1e-11)

        # Parity Modular (4 modules of size 4)
        pop_pm = rng.integers(0, 2, size=(15, 16), dtype=int)
        pm_obj = create_parity_modular_objective_function(n_modules=4, module_size=4)

        set_cython_acceleration(False)
        py_pm_single = [parity_modular(ind, 4, 4) for ind in pop_pm]
        py_pm_pop = pm_obj(pop_pm)

        set_cython_acceleration(True)
        cy_pm_single = [parity_modular(ind, 4, 4) for ind in pop_pm]
        cy_pm_pop = pm_obj(pop_pm)

        np.testing.assert_allclose(cy_pm_single, py_pm_single, atol=1e-11)
        np.testing.assert_allclose(cy_pm_pop, py_pm_pop, atol=1e-11)


@pytest.mark.skipif(not has_c_problems(), reason="c_problems extension unavailable")
class TestCombinatorialProblemsEquivalence:
    """Mathematical equivalence tests for graph and combinatorial problem benchmarks."""

    def test_equal_products_equivalence(self):
        rng = np.random.default_rng(200)
        numbers = rng.uniform(0.1, 4.0, size=30)
        inst = EqualProductsInstance(numbers)
        pop = rng.integers(0, 2, size=(20, 30), dtype=int)
        obj = create_equal_products_objective_function(inst)

        set_cython_acceleration(False)
        py_single = [eval_equal_products(ind, inst) for ind in pop]
        py_pop = obj(pop)

        set_cython_acceleration(True)
        cy_single = [eval_equal_products(ind, inst) for ind in pop]
        cy_pop = obj(pop)

        np.testing.assert_allclose(cy_single, py_single, atol=1e-11)
        np.testing.assert_allclose(cy_pop, py_pop, atol=1e-11)

    def test_max_cut_equivalence(self):
        rng = np.random.default_rng(201)
        n_nodes = 25
        # Symmetric random weights and adjacency
        w = rng.uniform(0.5, 5.0, size=(n_nodes, n_nodes))
        w = (w + w.T) / 2.0
        np.fill_diagonal(w, 0.0)
        adj = (w > 2.5)

        inst = MaxCutInstance(n_nodes, adj, w)
        pop = rng.integers(0, 2, size=(20, n_nodes), dtype=int)
        obj = create_max_cut_objective_function(inst)

        set_cython_acceleration(False)
        py_single = [eval_max_cut(ind, inst) for ind in pop]
        py_pop = obj(pop)

        set_cython_acceleration(True)
        cy_single = [eval_max_cut(ind, inst) for ind in pop]
        cy_pop = obj(pop)

        np.testing.assert_allclose(cy_single, py_single, atol=1e-11)
        np.testing.assert_allclose(cy_pop, py_pop, atol=1e-11)

    def test_max_clique_and_independent_set_equivalence(self):
        rng = np.random.default_rng(202)
        n_nodes = 20
        adj = rng.integers(0, 2, size=(n_nodes, n_nodes))
        adj = np.triu(adj, k=1)
        adj = adj + adj.T

        clique_inst = MaxCliqueInstance(n_nodes, adj)
        mis_inst = MaxIndependentSetInstance(n_nodes, adj)

        pop = rng.integers(0, 2, size=(20, n_nodes), dtype=int)
        clique_obj = create_max_clique_objective_function(clique_inst)
        mis_obj = create_max_independent_set_objective_function(mis_inst)

        set_cython_acceleration(False)
        py_clique_single = [eval_max_clique(ind, clique_inst) for ind in pop]
        py_clique_pop = clique_obj(pop)
        py_mis_single = [eval_max_independent_set(ind, mis_inst) for ind in pop]
        py_mis_pop = mis_obj(pop)

        set_cython_acceleration(True)
        cy_clique_single = [eval_max_clique(ind, clique_inst) for ind in pop]
        cy_clique_pop = clique_obj(pop)
        cy_mis_single = [eval_max_independent_set(ind, mis_inst) for ind in pop]
        cy_mis_pop = mis_obj(pop)

        np.testing.assert_allclose(cy_clique_single, py_clique_single, atol=1e-11)
        np.testing.assert_allclose(cy_clique_pop, py_clique_pop, atol=1e-11)
        np.testing.assert_allclose(cy_mis_single, py_mis_single, atol=1e-11)
        np.testing.assert_allclose(cy_mis_pop, py_mis_pop, atol=1e-11)

    def test_dominating_set_equivalence(self):
        rng = np.random.default_rng(203)
        n_nodes = 18
        adj = rng.integers(0, 2, size=(n_nodes, n_nodes))
        adj = np.triu(adj, k=1)
        adj = adj + adj.T

        dom_inst = DominatingSetInstance(n_nodes, adj)
        pop = rng.integers(0, 2, size=(20, n_nodes), dtype=int)
        dom_obj = create_dominating_set_objective_function(dom_inst)

        set_cython_acceleration(False)
        py_single = [eval_dominating_set(ind, dom_inst) for ind in pop]
        py_pop = dom_obj(pop)

        set_cython_acceleration(True)
        cy_single = [eval_dominating_set(ind, dom_inst) for ind in pop]
        cy_pop = dom_obj(pop)

        np.testing.assert_allclose(cy_single, py_single, atol=1e-11)
        np.testing.assert_allclose(cy_pop, py_pop, atol=1e-11)

    def test_sat_equivalence(self):
        rng = np.random.default_rng(204)
        n_vars = 20
        sat_inst = SATInstance()
        sat_inst.n_vars = n_vars

        # Create two formulas (multi-objective SAT)
        for _ in range(2):
            clauses = []
            for _ in range(40):
                v = rng.choice(n_vars, size=3, replace=False) + 1  # 1-based
                negs = rng.integers(0, 2, size=3)
                clauses.append((int(v[0]), int(v[1]), int(v[2]), int(negs[0]), int(negs[1]), int(negs[2])))
            sat_inst.add_formula(clauses)

        pop = rng.integers(0, 2, size=(20, n_vars), dtype=int)

        set_cython_acceleration(False)
        py_single = [sat_inst.evaluate(ind) for ind in pop]
        py_pop = sat_inst.evaluate(pop)

        set_cython_acceleration(True)
        cy_single = [sat_inst.evaluate(ind) for ind in pop]
        cy_pop = sat_inst.evaluate(pop)

        np.testing.assert_allclose(cy_single, py_single, atol=1e-11)
        np.testing.assert_allclose(cy_pop, py_pop, atol=1e-11)

    def test_overlapped_chains_equivalence(self):
        n_vars = 30
        chains, targets = generate_random_overlapped_chains(n_vars=n_vars, n_chains=10, chain_length=8, seed=42)
        obj = create_overlapped_chains_objective_function(chains, targets)

        rng = np.random.default_rng(205)
        pop = rng.integers(0, 2, size=(20, n_vars), dtype=int)

        set_cython_acceleration(False)
        py_single = [overlapped_chains(ind, chains, targets) for ind in pop]
        py_pop = obj(pop)

        set_cython_acceleration(True)
        cy_single = [overlapped_chains(ind, chains, targets) for ind in pop]
        cy_pop = obj(pop)

        np.testing.assert_allclose(cy_single, py_single, atol=1e-11)
        np.testing.assert_allclose(cy_pop, py_pop, atol=1e-11)

    def test_graph_coloring_equivalence(self):
        rng = np.random.default_rng(206)
        n_nodes = 15
        adj = rng.integers(0, 2, size=(n_nodes, n_nodes))
        adj = np.triu(adj, k=1)
        adj = adj + adj.T

        gc_inst = GraphColoringInstance(n_nodes, adj)
        # Discrete color values in [0..4]
        pop = rng.integers(0, 5, size=(20, n_nodes), dtype=int)
        gc_obj = create_graph_coloring_objective_function(gc_inst)

        set_cython_acceleration(False)
        py_single = [eval_graph_coloring(ind, gc_inst) for ind in pop]
        py_pop = gc_obj(pop)

        set_cython_acceleration(True)
        cy_single = [eval_graph_coloring(ind, gc_inst) for ind in pop]
        cy_pop = gc_obj(pop)

        np.testing.assert_allclose(cy_single, py_single, atol=1e-11)
        np.testing.assert_allclose(cy_pop, py_pop, atol=1e-11)
