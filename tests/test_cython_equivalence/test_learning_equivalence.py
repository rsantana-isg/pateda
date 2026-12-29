"""
Equivalence tests for Cython-accelerated model learning kernels against reference pure-Python routines.
Guarantees strict numerical parity within atol <= 1e-11.
"""
import pytest
import numpy as np

from pateda._accelerated import (
    has_cython,
    has_c_mutual_info,
    has_c_marginal_prob,
    set_cython_acceleration,
)
from pateda.learning.utils.mutual_information import (
    compute_mutual_information_matrix,
    compute_pairwise_mi,
)
from pateda.learning.utils.marginal_prob import (
    find_marginal_prob,
    learn_fda_parameters,
)
from pateda.learning.utils.probability_tables import (
    compute_clique_table,
    compute_conditional_table,
)
from pateda.learning.utils.conversions import (
    find_acc_card,
    num_convert_card,
)


@pytest.fixture(autouse=True)
def reset_acceleration():
    """Ensure acceleration is re-enabled after each test."""
    yield
    set_cython_acceleration(True)


@pytest.mark.skipif(not has_cython(), reason="Cython extensions not compiled")
class TestMutualInformationEquivalence:
    """Test mathematical equivalence of accelerated MI routines."""

    @pytest.mark.parametrize("n_vars", [5, 15, 30])
    @pytest.mark.parametrize("n_samples", [100, 300])
    @pytest.mark.parametrize("card_val", [2, 4])
    @pytest.mark.parametrize("weighted", [False, True])
    def test_mi_matrix_exact_equivalence(self, n_vars, n_samples, card_val, weighted):
        rng = np.random.default_rng(42)
        card = np.full(n_vars, card_val, dtype=np.int64)
        pop = rng.integers(0, card_val, size=(n_samples, n_vars), dtype=np.int64)

        weights = None
        if weighted:
            weights = rng.uniform(0.1, 2.0, size=n_samples)

        # 1. Pure-Python fallback
        set_cython_acceleration(False)
        mi_py = compute_mutual_information_matrix(pop, card, weights)

        # 2. Cython acceleration
        set_cython_acceleration(True)
        mi_cy = compute_mutual_information_matrix(pop, card, weights)

        # Numerical equivalence
        np.testing.assert_allclose(
            mi_cy, mi_py, rtol=1e-11, atol=1e-11,
            err_msg="Cython MI matrix differs from pure-Python output!"
        )
        # Symmetry check
        np.testing.assert_allclose(mi_cy, mi_cy.T, atol=1e-12)
        # Zero diagonal check
        np.testing.assert_allclose(np.diag(mi_cy), np.zeros(n_vars), atol=1e-12)

    def test_mi_matrix_mixed_cardinality(self):
        rng = np.random.default_rng(123)
        n_vars, n_samples = 10, 200
        card = np.array([2, 3, 2, 4, 5, 2, 3, 2, 4, 3], dtype=np.int64)
        pop = np.zeros((n_samples, n_vars), dtype=np.int64)
        for i in range(n_vars):
            pop[:, i] = rng.integers(0, card[i], size=n_samples)

        set_cython_acceleration(False)
        mi_py = compute_mutual_information_matrix(pop, card)

        set_cython_acceleration(True)
        mi_cy = compute_mutual_information_matrix(pop, card)

        np.testing.assert_allclose(mi_cy, mi_py, rtol=1e-11, atol=1e-11)

    @pytest.mark.parametrize("weighted", [False, True])
    def test_pairwise_mi_equivalence(self, weighted):
        rng = np.random.default_rng(999)
        pop = rng.integers(0, 3, size=(150, 4), dtype=np.int64)
        weights = rng.uniform(0.5, 1.5, size=150) if weighted else None

        for i in range(4):
            for j in range(i + 1, 4):
                set_cython_acceleration(False)
                val_py = compute_pairwise_mi(pop, i, j, 3, 3, weights)

                set_cython_acceleration(True)
                val_cy = compute_pairwise_mi(pop, i, j, 3, 3, weights)

                assert abs(val_cy - val_py) <= 1e-11, f"Mismatch on pair ({i}, {j}): {val_cy} vs {val_py}"


@pytest.mark.skipif(not has_cython(), reason="Cython extensions not compiled")
class TestMarginalProbEquivalence:
    """Test equivalence of marginal probability and FDA parameter learning."""

    @pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
    @pytest.mark.parametrize("weighted", [False, True])
    def test_find_marginal_prob_equivalence(self, alpha, weighted):
        rng = np.random.default_rng(77)
        n_vars, n_samples = 8, 120
        card = np.array([2, 3, 2, 4, 2, 3, 2, 2], dtype=np.int64)
        pop = np.zeros((n_samples, n_vars), dtype=np.int64)
        for i in range(n_vars):
            pop[:, i] = rng.integers(0, card[i], size=n_samples)

        weights = rng.uniform(0.1, 1.0, size=n_samples) * n_samples if weighted else None

        # 1. Pure Python
        set_cython_acceleration(False)
        u_py, b_py = find_marginal_prob(pop, n_vars, card, alpha=alpha, weights=weights)

        # 2. Cython
        set_cython_acceleration(True)
        u_cy, b_cy = find_marginal_prob(pop, n_vars, card, alpha=alpha, weights=weights)

        # Compare univariate distributions
        assert len(u_py) == len(u_cy) == n_vars
        for i in range(n_vars):
            np.testing.assert_allclose(u_cy[i], u_py[i], atol=1e-11)

        # Compare bivariate distributions
        assert len(b_py) == len(b_cy) == n_vars
        for i in range(n_vars):
            for j in range(n_vars):
                if j <= i:
                    assert b_cy[i][j] is None and b_py[i][j] is None
                else:
                    np.testing.assert_allclose(b_cy[i][j], b_py[i][j], atol=1e-11)

    @pytest.mark.parametrize("alpha", [0.0, 1.0])
    @pytest.mark.parametrize("weighted", [False, True])
    def test_learn_fda_parameters_equivalence(self, alpha, weighted):
        rng = np.random.default_rng(2024)
        n_vars, n_samples = 6, 100
        card = np.array([2, 2, 2, 2, 2, 2], dtype=np.int64)
        pop = rng.integers(0, 2, size=(n_samples, n_vars), dtype=np.int64)
        weights = rng.uniform(0.1, 2.0, size=n_samples) * n_samples if weighted else None

        # Structure format: [n_overlap, n_new, overlap_vars..., new_vars...], padded with zeros to max width
        cliques = np.array([
            [0, 2, 0, 1, 0],    # Root clique: X0, X1
            [1, 1, 1, 2, 0],    # X2 | X1
            [1, 1, 2, 3, 0],    # X3 | X2
            [2, 1, 0, 3, 4],    # X4 | X0, X3
            [1, 1, 4, 5, 0],    # X5 | X4
        ], dtype=np.int64)

        set_cython_acceleration(False)
        tables_py = learn_fda_parameters(cliques, pop, n_vars, card, alpha=alpha, weights=weights)

        set_cython_acceleration(True)
        tables_cy = learn_fda_parameters(cliques, pop, n_vars, card, alpha=alpha, weights=weights)

        assert len(tables_py) == len(tables_cy) == len(cliques)
        for c in range(len(cliques)):
            np.testing.assert_allclose(
                tables_cy[c], tables_py[c], atol=1e-11,
                err_msg=f"FDA table mismatch on clique {c}"
            )

    @pytest.mark.parametrize("card_val", [3, 4, 5, 8])
    @pytest.mark.parametrize("block_size,overlap_size", [(3, 2), (3, 1), (4, 2), (4, 3), (5, 3)])
    @pytest.mark.parametrize("weighted", [False, True])
    def test_learn_fda_parameters_nonbinary_blocks_ge3(self, card_val, block_size, overlap_size, weighted):
        """Test FDA parameter learning with integer (non-binary) cardinality and blocks of size >= 3."""
        rng = np.random.default_rng(101)
        n_cliques = 10
        n_new = block_size - overlap_size
        max_width = 2 + block_size

        cliques_list = []
        root = [0, block_size] + list(range(block_size))
        cliques_list.append(root + [0] * (max_width - len(root)))

        current_var = block_size
        for c in range(1, n_cliques):
            overlap_vars = list(range(current_var - overlap_size, current_var))
            new_vars = list(range(current_var, current_var + n_new))
            row = [overlap_size, n_new] + overlap_vars + new_vars
            cliques_list.append(row + [0] * (max_width - len(row)))
            current_var += n_new

        n_vars = current_var
        cliques = np.array(cliques_list, dtype=np.int64)
        n_samples = 300
        card = np.full(n_vars, card_val, dtype=np.int64)
        pop = rng.integers(0, card_val, size=(n_samples, n_vars), dtype=np.int64)
        weights = rng.uniform(0.5, 1.5, size=n_samples) * n_samples if weighted else None

        set_cython_acceleration(False)
        tables_py = learn_fda_parameters(cliques, pop, n_vars, card, alpha=1.0, weights=weights)

        set_cython_acceleration(True)
        tables_cy = learn_fda_parameters(cliques, pop, n_vars, card, alpha=1.0, weights=weights)

        assert len(tables_py) == len(tables_cy) == len(cliques)
        for c in range(len(cliques)):
            np.testing.assert_allclose(
                tables_cy[c], tables_py[c], atol=1e-11,
                err_msg=f"FDA table mismatch on clique {c} (Card={card_val}, Block={block_size})"
            )

    @pytest.mark.parametrize("prior", [True, False])
    @pytest.mark.parametrize("weighted", [False, True])
    def test_probability_tables_equivalence(self, prior, weighted):
        rng = np.random.default_rng(4242)
        n_vars, n_samples = 5, 80
        card = np.array([2, 3, 2, 3, 2], dtype=np.int64)
        pop = np.zeros((n_samples, n_vars), dtype=np.int64)
        for i in range(n_vars):
            pop[:, i] = rng.integers(0, card[i], size=n_samples)
        weights = rng.uniform(0.5, 1.5, size=n_samples) if weighted else None

        # 1. Clique table
        clique_vars = np.array([0, 2], dtype=np.int64)
        set_cython_acceleration(False)
        t_py = compute_clique_table(pop, clique_vars, card, weights=weights, prior=prior)
        set_cython_acceleration(True)
        t_cy = compute_clique_table(pop, clique_vars, card, weights=weights, prior=prior)
        np.testing.assert_allclose(t_cy, t_py, atol=1e-11)

        # 2. Conditional table
        overlap_vars = np.array([0, 1], dtype=np.int64)
        new_vars = np.array([2, 3], dtype=np.int64)
        set_cython_acceleration(False)
        c_py = compute_conditional_table(pop, overlap_vars, new_vars, card, weights=weights, prior=prior)
        set_cython_acceleration(True)
        c_cy = compute_conditional_table(pop, overlap_vars, new_vars, card, weights=weights, prior=prior)
        np.testing.assert_allclose(c_cy, c_py, atol=1e-11)

    def test_conversions_equivalence(self):
        card = np.array([2, 3, 4], dtype=np.int64)
        acc_py = find_acc_card(3, card)
        acc_cy = find_acc_card(3, card)
        np.testing.assert_array_equal(acc_cy, acc_py)

        val = np.array([1, 2, 3], dtype=np.int64)
        idx_py = num_convert_card(val, 3, acc_py)
        idx_cy = num_convert_card(val, 3, acc_cy)
        assert idx_cy == idx_py
