"""Unit tests for the 15 JT Scaffold adaptive variants."""

import pytest
import numpy as np

from scripts.p3_benchmark_problems import get_p3_problem
from pateda import (
    JT_Scaffold_Direct,
    JT_Scaffold_Sparse_GTest,
    JT_Scaffold_AccumBP,
    JT_Scaffold_AccumBP_GTest,
    JT_Scaffold_NMI,
    JT_Scaffold_NMI_GTest,
    JT_Scaffold_LT,
    JT_Scaffold_FLT,
    JT_Scaffold_Active_Probe,
    JT_Scaffold_Active_Probe_Dyn,
    JT_Scaffold_AccumBP_Probe,
    JT_Scaffold_Diag_Clean,
    JT_Scaffold_Epoch,
    JT_Scaffold_MPC_Feedback,
    JT_Scaffold_MPC_Probe,
    JT_Scaffold_AccumNMI_GTest,
    JT_Scaffold_MPC_Clique_GOM,
    JT_Scaffold_MPC_Diagnosed_AccumBP,
    JT_Scaffold_Omnibus,
)
from pateda.learning.bounded_bn import treewidth_via_order
from pateda.learning.scaffold_variants import (
    compute_nmi_matrix,
    compute_entropy_vector,
    g_test_independence,
    build_linkage_tree_ktree,
    ActiveProbeTracker,
)

ALL_15_VARIANTS = [
    ("jt_scaffold_direct", JT_Scaffold_Direct),
    ("jt_scaffold_sparse_gtest", JT_Scaffold_Sparse_GTest),
    ("jt_scaffold_accumbp", JT_Scaffold_AccumBP),
    ("jt_scaffold_accumbp_gtest", JT_Scaffold_AccumBP_GTest),
    ("jt_scaffold_nmi", JT_Scaffold_NMI),
    ("jt_scaffold_nmi_gtest", JT_Scaffold_NMI_GTest),
    ("jt_scaffold_lt", JT_Scaffold_LT),
    ("jt_scaffold_flt", JT_Scaffold_FLT),
    ("jt_scaffold_active_probe", JT_Scaffold_Active_Probe),
    ("jt_scaffold_active_probe_dyn", JT_Scaffold_Active_Probe_Dyn),
    ("jt_scaffold_accumbp_probe", JT_Scaffold_AccumBP_Probe),
    ("jt_scaffold_diag_clean", JT_Scaffold_Diag_Clean),
    ("jt_scaffold_epoch", JT_Scaffold_Epoch),
    ("jt_scaffold_mpc_feedback", JT_Scaffold_MPC_Feedback),
    ("jt_scaffold_mpc_probe", JT_Scaffold_MPC_Probe),
    ("jt_scaffold_accumnmi_gtest", JT_Scaffold_AccumNMI_GTest),
    ("jt_scaffold_mpc_clique_gom", JT_Scaffold_MPC_Clique_GOM),
    ("jt_scaffold_mpc_diagnosed_accumbp", JT_Scaffold_MPC_Diagnosed_AccumBP),
    ("jt_scaffold_omnibus", JT_Scaffold_Omnibus),
]


def test_entropy_and_nmi_computation():
    # 2 variables perfectly correlated, 1 independent
    rng = np.random.default_rng(42)
    pop = rng.integers(0, 2, size=(100, 3))
    pop[:, 1] = pop[:, 0]  # var 0 and 1 are identical
    card = np.array([2, 2, 2])

    H = compute_entropy_vector(pop, card)
    assert len(H) == 3
    assert H[0] > 0.5
    assert np.isclose(H[0], H[1])

    nmi, mi = compute_nmi_matrix(pop, card)
    assert np.isclose(nmi[0, 1], 1.0, atol=1e-5)
    assert nmi[0, 2] < 0.2  # essentially zero (finite sample noise)


def test_g_test_independence():
    # Large MI -> low p-value (reject independence)
    g_stat, p_val = g_test_independence(mi=0.5, n_eff=100, card_i=2, card_j=2)
    assert g_stat > 60.0
    assert p_val < 1e-10

    # Near-zero MI -> high p-value (independent)
    g_stat_indep, p_val_indep = g_test_independence(mi=0.001, n_eff=50, card_i=2, card_j=2)
    assert g_stat_indep < 1.0
    assert p_val_indep > 0.3


def test_linkage_tree_ktree_construction():
    # Synthetic similarity matrix with two clear 3-variable clusters: {0,1,2} and {3,4,5}
    n = 6
    sim = np.zeros((n, n))
    for i in range(3):
        for j in range(3):
            if i != j:
                sim[i, j] = 0.9
    for i in range(3, 6):
        for j in range(3, 6):
            if i != j:
                sim[i, j] = 0.9

    ktree, order, candidate_parents = build_linkage_tree_ktree(sim, k=2)
    assert ktree.shape == (n, n)
    assert len(order) == n
    assert len(candidate_parents) == n


@pytest.mark.external


def test_active_probe_tracker():
    prob = get_p3_problem("Ising", 16)
    tracker = ActiveProbeTracker(prob.eval_fn, n_vars=16, eval_budget=50)

    # In 2D Ising, adjacent spins (0, 1) interact; distant spins (0, 15) do NOT interact
    tracker.set_baseline(np.zeros(16, dtype=int))
    delta_adj = tracker.probe_pair(0, 1)
    delta_dist = tracker.probe_pair(0, 15)

    assert delta_adj > 0.0  # epistatic non-linearity detected!
    assert np.isclose(delta_dist, 0.0, atol=1e-10)  # distant spins: delta == 0
    assert tracker.eval_count > 0
    assert tracker.eval_count <= 50


@pytest.mark.parametrize("name,cls", ALL_15_VARIANTS)
def test_all_15_variants_run_and_bound_treewidth(name, cls):
    """Verify each of the 15 variants runs for 3 generations on Trap5 (n=10)
    and strictly respects the treewidth bound k."""
    prob = get_p3_problem("Trap5", 10)
    k = 3
    eda = cls(
        n_vars=10,
        cardinality=2,
        fitness_func=prob.eval_fn,
        pop_size=20,
        n_gen=3,
        k=k,
        random_seed=42,
        replacement="parent_offspring",
        partial_sampling=1,
        clique_selection="inverse_entropy",
        forbid_current=True,
        mpc=True,
    )

    stats, cache = eda.run(verbose=False)
    assert stats.best_fitness_overall > 0.0
    assert eda.n_evaluations > 0

    # Inspect the learned model structure
    last_model = eda._eda.components.learning.model if hasattr(eda._eda.components.learning, "model") else None
    # If not on learner attribute, check that the last generation produced a valid BN model
    # and verify treewidth
    learner = eda._eda.components.learning
    if hasattr(learner, "_last_structure") and learner._last_structure is not None:
        adj = learner._last_structure
        order = learner._last_order
        tw = treewidth_via_order(adj, order)
        assert tw <= k, f"Treewidth {tw} exceeded bound {k} for {name}!"


def test_dynamic_gtest_cliques():
    from pateda.learning.bounded_bn import build_dynamic_coupling_scaffold
    from pateda import JT_Scaffold_Direct, JT_Scaffold_Sparse_GTest

    np.random.seed(42)
    mi = np.zeros((10, 10))
    # Two tight clusters: 0-4 and 5-9
    mi[0:5, 0:5] = 0.5
    mi[5:10, 5:10] = 0.5
    np.fill_diagonal(mi, 0.0)

    ktree, order, candidate_parents = build_dynamic_coupling_scaffold(
        mi, k=4, criterion="gtest", n_eff=200, alpha=0.01
    )
    assert ktree.shape == (10, 10)
    assert len(order) == 10
    assert len(candidate_parents) == 10

    # Test end-to-end run with dynamic G-test cliques
    eda = JT_Scaffold_Direct(
        n_vars=10,
        cardinality=2,
        fitness_func=lambda x: float(np.sum(x)),
        pop_size=50,
        n_gen=3,
        k=4,
        dynamic_cliques=True,
        dynamic_criterion="gtest",
        dynamic_alpha=0.01,
        dynamic_linkage="average",
    )
    stats, _ = eda.run(verbose=False)
    assert stats.best_fitness_overall > 0.0

    eda_adapt = JT_Scaffold_Sparse_GTest(
        n_vars=10,
        cardinality=2,
        fitness_func=lambda x: float(np.sum(x)),
        pop_size=50,
        n_gen=3,
        k=4,
        dynamic_cliques=True,
        dynamic_criterion="gtest",
        dynamic_alpha=0.01,
        dynamic_linkage="average",
    )
    stats2, _ = eda_adapt.run(verbose=False)
    assert stats2.best_fitness_overall > 0.0

