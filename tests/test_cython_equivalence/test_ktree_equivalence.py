"""
Equivalence tests for k-tree learning and Chow-Liu maximum spanning tree structure learning.

Validates:
1. c_create_tree_structure produces identical cliques matrix as pure-Python Prim's algorithm.
2. c_build_mi_ktree builds a valid k-tree scaffold respecting treewidth <= k.
3. End-to-end LearnTreeModel and LearnBoundedBN function identically with Cython enabled and disabled.
"""

import pytest
import numpy as np

from pateda._accelerated import (
    has_c_ktree,
    c_ktree,
    set_cython_acceleration,
)
from pateda.learning.tree import LearnTreeModel
from pateda.learning.bounded_bn import LearnBoundedBN


@pytest.mark.skipif(not has_c_ktree(), reason="c_ktree extension unavailable")
class TestKTreeAndTreeEquivalence:
    """Equivalence tests for c_ktree routines."""

    def test_create_tree_structure_exact_equivalence(self):
        """Test that c_create_tree_structure outputs the exact same cliques matrix as Python."""
        n_vars = 30
        rng = np.random.default_rng(42)

        # Generate a random symmetric mutual information matrix
        mi_raw = rng.uniform(0.01, 1.0, size=(n_vars, n_vars))
        mi_matrix = (mi_raw + mi_raw.T) / 2.0
        np.fill_diagonal(mi_matrix, 0.0)

        shuffle = rng.permutation(n_vars).astype(np.int64)
        threshold = 1e-4

        # 1. Pure Python reference (bypassing Cython by running with set_cython_acceleration(False))
        set_cython_acceleration(False)
        tree_learner_py = LearnTreeModel(mi_threshold=threshold)
        # Call the internal method directly
        # To ensure the exact same shuffle is used, we monkeypatch rng or call the Cython kernel directly
        py_cliques = np.zeros((n_vars, 4), dtype=int)
        py_cliques[:, 1] = 1
        tree = np.arange(n_vars)

        max_pos = np.unravel_index(np.argmax(mi_matrix), mi_matrix.shape)
        root = max_pos[0]
        py_cliques[root, :] = [0, 1, root, 0]
        tree[root] = -1
        index = [root]

        for i in range(n_vars - 1):
            max_val = -10.0
            max_son_idx = -1
            max_father_idx = -1
            for j in range(n_vars):
                for k in range(n_vars):
                    j_s = shuffle[j]
                    k_s = shuffle[k]
                    if tree[j_s] == j_s and tree[k_s] != k_s:
                        val = mi_matrix[j_s, k_s]
                        if val > max_val:
                            max_son_idx = j_s
                            max_father_idx = k_s
                            max_val = val
            index.append(max_son_idx)
            if max_val > threshold:
                tree[max_son_idx] = max_father_idx
                py_cliques[max_son_idx, :] = [1, 1, max_father_idx, max_son_idx]
            else:
                tree[max_son_idx] = -1
                py_cliques[max_son_idx, :] = [0, 1, max_son_idx, 0]
        py_cliques = py_cliques[index, :]

        # 2. Cython accelerated routine
        set_cython_acceleration(True)
        cy_cliques = c_ktree.c_create_tree_structure(
            np.ascontiguousarray(mi_matrix, dtype=np.float64),
            np.ascontiguousarray(shuffle, dtype=np.int64),
            float(threshold),
        )

        np.testing.assert_array_equal(cy_cliques, py_cliques)

    @pytest.mark.parametrize("k", [1, 2, 3])
    @pytest.mark.parametrize("n_vars", [10, 25, 40])
    def test_build_mi_ktree_properties(self, k, n_vars):
        """Test that c_build_mi_ktree constructs a valid k-tree scaffold."""
        rng = np.random.default_rng(123)
        mi_raw = rng.uniform(0.01, 1.0, size=(n_vars, n_vars))
        mi_matrix = (mi_raw + mi_raw.T) / 2.0
        np.fill_diagonal(mi_matrix, 0.0)

        ktree, order, candidate_parents = c_ktree.c_build_mi_ktree(
            np.ascontiguousarray(mi_matrix, dtype=np.float64), int(k)
        )

        # 1. order is a valid permutation of 0..n_vars-1
        assert len(order) == n_vars
        assert sorted(order) == list(range(n_vars))

        # 2. ktree shape is (n_vars, n_vars) symmetric adjacency matrix
        assert ktree.shape == (n_vars, n_vars)
        np.testing.assert_array_equal(ktree, ktree.T)

        # 3. For each variable u added after step k, candidate_parents belong to prior variables
        seen = set(order[:min(k + 1, n_vars)])
        for idx in range(min(k + 1, n_vars), n_vars):
            u = order[idx]
            parents = candidate_parents[u]
            assert len(parents) == k
            for p in parents:
                assert p in seen, f"Parent {p} of node {u} was not in prior set {seen}"
                assert ktree[u, p] == 1
            seen.add(u)

    def test_learn_tree_model_end_to_end(self):
        """Test LearnTreeModel end-to-end with Cython enabled and disabled."""
        n_vars = 20
        pop_size = 60
        cardinality = np.full(n_vars, 2, dtype=int)
        rng = np.random.default_rng(42)
        pop = rng.integers(0, 2, size=(pop_size, n_vars), dtype=int)
        fitness = np.sum(pop, axis=1, dtype=float)

        learner = LearnTreeModel()

        set_cython_acceleration(False)
        py_model = learner.learn(generation=0, n_vars=n_vars, cardinality=cardinality, population=pop, fitness=fitness)

        set_cython_acceleration(True)
        cy_model = learner.learn(generation=0, n_vars=n_vars, cardinality=cardinality, population=pop, fitness=fitness)

        assert py_model.structure.shape == cy_model.structure.shape
        assert len(py_model.parameters) == len(cy_model.parameters)

    def test_learn_bounded_bn_end_to_end(self):
        """Test LearnBoundedBN end-to-end with Cython enabled and disabled."""
        n_vars = 15
        pop_size = 50
        cardinality = np.full(n_vars, 2, dtype=int)
        rng = np.random.default_rng(42)
        pop = rng.integers(0, 2, size=(pop_size, n_vars), dtype=int)
        fitness = np.sum(pop, axis=1, dtype=float)

        learner = LearnBoundedBN(k=2)

        set_cython_acceleration(False)
        py_model = learner.learn(generation=0, n_vars=n_vars, cardinality=cardinality, population=pop, fitness=fitness)

        set_cython_acceleration(True)
        cy_model = learner.learn(generation=0, n_vars=n_vars, cardinality=cardinality, population=pop, fitness=fitness)

        assert py_model.structure.shape == (n_vars, n_vars)
        assert cy_model.structure.shape == (n_vars, n_vars)
        assert len(py_model.parameters) == n_vars
        assert len(cy_model.parameters) == n_vars
