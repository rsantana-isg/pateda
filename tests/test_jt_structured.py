"""
Tests for Structured JT-family EDAs using an a priori problem interaction matrix.

Covers:
1. Interaction matrix correctness across the 5 P3 benchmark problems:
   - Trap5: block diagonal with 5-bit blocks
   - StepTrap7: block diagonal with 7-bit blocks
   - HIFF: 2 blocks of size n/2 (highest sub-level of the hierarchy)
   - Ising: toroidal 2D lattice grid adjacency (+ self-loops)
   - MAX3SAT: clause co-occurrence > 1 (+ self-loops)
2. Mutual information masking:
   - Non-interacting pairs (R[i, j] == 0) receive exactly 0.0 mutual information.
3. Model structure guarantees:
   - Bounded BN and Scaffold direct learners produce DAGs with zero edges
     between non-interacting variables (adj[i, j] == 0 whenever R[i, j] == 0).
4. Algorithm execution:
   - All 11 JT structured variants instantiate and run with partial sampling
     and the interaction matrix without error.
"""

import os
import sys
import numpy as np
import pytest

pytest.importorskip("bayes_nets")

from scripts.p3_benchmark_problems import (
    create_trap5_problem,
    create_step_trap7_problem,
    create_hiff_problem,
    create_ising_problem,
    create_max3sat_problem,
)
from pateda.learning.utils.mutual_information import compute_mutual_information_matrix
from pateda.learning.bounded_bn import bounded_bn_learn, LearnBoundedBN, LearnScaffoldDirect
from pateda.algorithms.discrete import (
    JT_EBNA_K2, JT_EBNA_BIC, JT_BOA, JT_LFDA, JT_SARTRE,
    JT_A1_dt, JT_A2_dg, JT_A3_fast, JT_A4_mdl, JT_A5_ndg,
    JT_scaffold_direct,
)
from scripts.run_jt_partial_structured_p3 import run_jt_partial_structured_experiment


# --------------------------------------------------------------------------- #
# 1. Interaction matrix definitions
# --------------------------------------------------------------------------- #
def test_trap5_interaction_matrix():
    prob = create_trap5_problem(length=20)
    R = prob.interaction_matrix
    assert R.shape == (20, 20)
    for i in range(20):
        for j in range(20):
            expected = 1 if (i // 5 == j // 5) else 0
            assert R[i, j] == expected, f"Mismatch at ({i}, {j})"


def test_step_trap7_interaction_matrix():
    prob = create_step_trap7_problem(length=21)
    R = prob.interaction_matrix
    assert R.shape == (21, 21)
    for i in range(21):
        for j in range(21):
            expected = 1 if (i // 7 == j // 7) else 0
            assert R[i, j] == expected, f"Mismatch at ({i}, {j})"


def test_hiff_interaction_matrix():
    prob = create_hiff_problem(length=16)
    R = prob.interaction_matrix
    assert R.shape == (16, 16)
    for i in range(16):
        for j in range(16):
            expected = 1 if ((i < 8 and j < 8) or (i >= 8 and j >= 8)) else 0
            assert R[i, j] == expected, f"Mismatch at ({i}, {j})"


@pytest.mark.external


def test_ising_interaction_matrix():
    prob = create_ising_problem(length=16, seed=0)
    R = prob.interaction_matrix
    assert R.shape == (16, 16)
    # In a 4x4 toroidal grid, every node has 4 distinct neighbors plus itself = 5 ones
    row_sums = np.sum(R, axis=1)
    assert np.all(row_sums == 5)
    # Symmetric
    assert np.array_equal(R, R.T)
    # Diagonal is 1
    assert np.all(np.diag(R) == 1)


def test_max3sat_interaction_matrix():
    prob = create_max3sat_problem(length=20, seed=10001)
    R = prob.interaction_matrix
    assert R.shape == (20, 20)
    # Symmetric
    assert np.array_equal(R, R.T)
    # Diagonal is 1
    assert np.all(np.diag(R) == 1)
    # Off-diagonal values must be binary 0 or 1
    assert set(np.unique(R)).issubset({0, 1})


# --------------------------------------------------------------------------- #
# 2. Mutual information masking
# --------------------------------------------------------------------------- #
def test_mutual_information_masked_by_r():
    rng = np.random.default_rng(42)
    # Create strongly correlated data across 10 variables
    base = rng.integers(0, 2, size=(200, 1))
    data = np.tile(base, (1, 10))
    card = np.full(10, 2)

    # R defines two separate blocks of size 5: [0..4] and [5..9]
    R = np.zeros((10, 10), dtype=int)
    R[0:5, 0:5] = 1
    R[5:10, 5:10] = 1

    mi = compute_mutual_information_matrix(data, card, interaction_matrix=R)
    assert mi.shape == (10, 10)
    # Off-diagonal within block should be positive
    for i in range(5):
        for j in range(5):
            if i != j:
                assert mi[i, j] > 0.0, f"Expected positive MI at ({i}, {j})"
    for i in range(5, 10):
        for j in range(5, 10):
            if i != j:
                assert mi[i, j] > 0.0, f"Expected positive MI at ({i}, {j})"
    # Across blocks, MI must be exactly 0.0
    assert np.all(mi[0:5, 5:10] == 0.0)
    assert np.all(mi[5:10, 0:5] == 0.0)


# --------------------------------------------------------------------------- #
# 3. Model structure guarantees
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method", ["k2", "bic", "dt", "dg", "scaffold"])
def test_structured_learning_no_cross_block_edges(method):
    rng = np.random.default_rng(123)
    n = 20
    # Two blocks of 10
    R = np.zeros((n, n), dtype=int)
    R[0:10, 0:10] = 1
    R[10:20, 10:20] = 1

    # Correlated data
    base1 = rng.integers(0, 2, size=(200, 1))
    base2 = rng.integers(0, 2, size=(200, 1))
    data1 = (base1 + rng.integers(0, 2, size=(200, 10))) % 2
    data2 = (base2 + rng.integers(0, 2, size=(200, 10))) % 2
    data = np.concatenate([data1, data2], axis=1).astype(int)
    card = np.full(n, 2)

    if method == "scaffold":
        learner = LearnScaffoldDirect(k=6, interaction_matrix=R)
        model = learner.learn(0, n, card, data, None)
        adj = model.structure
    else:
        learner = LearnBoundedBN(method=method, k=6, interaction_matrix=R)
        model = learner.learn(0, n, card, data, None)
        adj = model.structure

    # Cross block edges must be strictly 0
    cross_edges_1 = np.sum(adj[0:10, 10:20])
    cross_edges_2 = np.sum(adj[10:20, 0:10])
    assert cross_edges_1 == 0, f"{method}: found cross edges from block 0 to 1"
    assert cross_edges_2 == 0, f"{method}: found cross edges from block 1 to 0"


# --------------------------------------------------------------------------- #
# 4. All 11 JT structured algorithms run on Trap5
# --------------------------------------------------------------------------- #
ALL_JT_VARIANTS = [
    "jt_ebna_k2", "jt_ebna_bic", "jt_boa", "jt_lfda", "jt_sartre",
    "jt_a1_dt", "jt_a2_dg", "jt_a3_fast", "jt_a4_mdl", "jt_a5_ndg",
    "jt_scaffold_direct",
]

@pytest.mark.parametrize("algo", ALL_JT_VARIANTS)
def test_all_jt_structured_variants_run(algo):
    prob = create_trap5_problem(length=20)
    result = run_jt_partial_structured_experiment(
        algorithm=algo,
        problem=prob,
        seed=42,
        eval_limit=1000,
        pop_size=50,
        n_gen=3,
        clique_size=4,
        n_cliques=1,
        mpc=True,
        weighting="proportional",
        use_fihc=False,
    )
    assert "best_fitness" in result
    assert "evaluations" in result
    assert result["evaluations"] > 0
    assert result["structured"] is True
    assert result["n_interacting_pairs"] > 0


# --------------------------------------------------------------------------- #
# 5. VID Acceleration & JT_VID Algorithm Tests
# --------------------------------------------------------------------------- #
def _has_c_vid():
    from pateda._accelerated import has_c_variable_interaction
    return has_c_variable_interaction()


_needs_c_vid = pytest.mark.skipif(
    not _has_c_vid(), reason="compiled c_variable_interaction not available (pure-Python run)"
)


@_needs_c_vid
def test_c_variable_interaction_acceleration_available():
    from pateda._accelerated import has_c_variable_interaction, get_acceleration_status
    assert has_c_variable_interaction() is True
    status = get_acceleration_status()
    assert status["modules"]["c_variable_interaction"] is True


@_needs_c_vid
def test_vid_acceleration_numerical_equivalence():
    from pateda._accelerated.c_variable_interaction import (
        c_generate_perturbations,
        c_update_interaction_matrix,
    )
    from pateda.learning.variable_interaction import detect_variable_interactions

    prob = create_trap5_problem(length=20)
    rng1 = np.random.default_rng(999)
    res_acc = detect_variable_interactions(prob.eval_fn, 20, rng=rng1)

    # Replicate manually using C routines
    rng2 = np.random.default_rng(999)
    baseline = rng2.integers(0, 2, size=20).astype(np.int64)
    batch, n_pairs = c_generate_perturbations(baseline)
    scores = prob.eval_fn(batch)
    R_c = np.zeros((20, 20), dtype=float)
    c_update_interaction_matrix(scores, R_c, 20, n_pairs)

    assert np.allclose(res_acc["R"], R_c)
    assert res_acc["eval_count"] == 1 + 20 + (20 * 19 // 2)


@pytest.mark.parametrize("algo", ["jt_vid", "jt_dsmga", "jt_probe", "jt_dsm"])
def test_jt_vid_experiment_runs(algo):
    from scripts.run_jt_partial_structured_p3 import run_jt_vid_experiment

    prob = create_trap5_problem(length=20)
    res = run_jt_vid_experiment(
        algorithm=algo,
        problem=prob,
        seed=1,
        eval_limit=1000,
        pop_size=50,
        clique_size=4,
        n_cliques=1,
        mpc=True,
        weighting="proportional",
        use_fihc=False,
    )
    assert res["solver"] == algo
    assert res["vid_learned"] is True
    assert res["vid_evaluations"] == 211
    assert res["evaluations"] == 1000
    assert "best_fitness" in res
    assert len(res["runs_detail"]) > 0


def test_jt_vid_scaffold_no_cross_block_edges_large_k():
    from pateda.learning.variable_interaction import detect_variable_interactions
    from pateda.learning.bounded_bn import build_mi_ktree

    prob = create_trap5_problem(length=20)
    vid = detect_variable_interactions(prob.eval_fn, 20, rng=np.random.default_rng(1))
    ktree, order, candidate_parents = build_mi_ktree(vid["R"], k=8)

    # Filtered by interaction adjacency
    adj = np.zeros((20, 20), dtype=int)
    for v in range(20):
        for pa in candidate_parents[v]:
            if vid["adjacency"][pa, v] != 0:
                adj[pa, v] = 1

    # Verify zero cross-block edges on Trap5
    for i in range(20):
        for j in range(20):
            if adj[i, j]:
                assert (i // 5 == j // 5), f"Unexpected cross-block edge ({i} -> {j})"


def test_jt_vid_population_padding():
    from scripts.run_jt_partial_structured_p3 import run_jt_vid_experiment

    prob = create_trap5_problem(length=20)
    # n=20 probe yields 211 solutions; test doubling when ps=500 > 211
    res = run_jt_vid_experiment(
        algorithm="jt_vid",
        problem=prob,
        seed=1,
        eval_limit=1500,
        pop_size=500,
        clique_size=4,
        n_cliques=1,
    )
    assert res["runs_detail"][0]["pop_size"] == 500
    assert res["evaluations"] <= 1500

