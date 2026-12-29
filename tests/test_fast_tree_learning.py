"""Equivalence/validity tests for the vectorised tree learners (fast_mi)."""
import numpy as np
import pytest

from pateda._accelerated import has_c_ktree
from pateda.learning.tree import LearnTreeModel
from pateda.learning.tree_r import LearnTreeModelR
from pateda.learning.utils.fast_mi import normalized_mi_matrix, max_spanning_tree_cliques
from pateda.learning.utils.marginal_prob import find_marginal_prob


def _ref_mi(pop, card, alpha, w):
    n = pop.shape[1]
    u, b = find_marginal_prob(pop, n, card, alpha=alpha, weights=w)
    return LearnTreeModel(alpha=alpha, fast_mi=False)._compute_mutual_information_matrix(pop, n, card, u, b)


def _pop(rng, m, card):
    return np.stack([rng.integers(0, c, m) for c in card], 1)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("kind", ["binary", "mixed"])
@pytest.mark.parametrize("weighted", [False, True])
def test_mi_matches_reference(alpha, kind, weighted):
    rng = np.random.default_rng(0)
    n = 14
    card = np.full(n, 2) if kind == "binary" else rng.integers(2, 9, n)
    pop = _pop(rng, 60, card)
    pop[:, 1] = pop[:, 0] % card[1]            # induce dependence
    w = rng.uniform(0.2, 2.0, 60) if weighted else None
    np.testing.assert_allclose(normalized_mi_matrix(pop, card, alpha, w), _ref_mi(pop, card, alpha, w), atol=1e-10)


def _weight(mi, cl):
    return sum(mi[r[2], r[3]] for r in cl if r[0] == 1)


def test_prim_is_maximum_spanning_tree_and_valid():
    rng = np.random.default_rng(1)
    n = 40
    A = rng.uniform(0, 1, (n, n)); mi = np.triu(A, 1); mi = mi + mi.T
    cl = max_spanning_tree_cliques(mi, 1e-4, rng.permutation(n))
    seen = set()
    for r in cl:                                  # parents precede children
        if r[0] == 1:
            assert r[2] in seen
            seen.add(r[3])
        else:
            seen.add(r[2])
    assert len(seen) == n
    from scipy.sparse.csgraph import minimum_spanning_tree
    ref = -minimum_spanning_tree(-(mi + 1e-9)).sum() + 1e-9 * (n - 1)
    assert abs(_weight(mi, cl) - ref) < 1e-6


def test_tree_r_respects_interaction_matrix():
    rng = np.random.default_rng(2)
    n = 30
    card = rng.integers(2, 6, n)
    pop = _pop(rng, 80, card)
    R = np.triu((rng.uniform(size=(n, n)) < 0.1).astype(int), 1); R = R + R.T
    m = LearnTreeModelR(R).learn(0, n, card, pop, np.zeros(80)).structure
    for r in m:
        if r[0] == 1:
            assert R[r[2], r[3]] == 1
    ref = LearnTreeModelR(R, fast_mi=False).learn(0, n, card, pop, np.zeros(80))
    new = LearnTreeModelR(R).learn(0, n, card, pop, np.zeros(80))
    np.testing.assert_allclose(new.metadata["mi_matrix"], ref.metadata["mi_matrix"], atol=1e-10)


def test_high_cardinality_runs_without_dense_tables():
    rng = np.random.default_rng(3)
    n, c = 60, 500                                # dense tables would be ~ 3.5 GB
    card = np.full(n, c)
    pop = _pop(rng, 100, card)
    m = LearnTreeModel().learn(0, n, card, pop, np.zeros(100))
    assert m.structure.shape == (n, 4)


def test_compiled_numpy_and_default_mi_paths_agree(monkeypatch):
    """Compiled routine == numpy fallback; default (alpha=0) call is unchanged."""
    from pateda.learning.utils import mutual_information as mi_mod
    rng = np.random.default_rng(5)
    card = rng.integers(2, 40, 15)
    pop = _pop(rng, 70, card)
    w = rng.uniform(0.5, 2.0, 70)
    for alpha in (0.0, 1.0):
        for norm in (True, False):
            if alpha == 0.0 and not norm:
                continue
            c = mi_mod.compute_mutual_information_matrix(pop, card, weights=w, alpha=alpha, normalize=norm)
            monkeypatch.setattr(mi_mod, "has_c_mutual_info", lambda: False)
            py = mi_mod.compute_mutual_information_matrix(pop, card, weights=w, alpha=alpha, normalize=norm)
            monkeypatch.undo()
            np.testing.assert_allclose(c, py, atol=1e-10)
    # default signature/behaviour (used by MN-FDA, MN-FDAG, MOA, ...): raw bits, weights normalised
    d = mi_mod.compute_mutual_information_matrix(pop, card, weights=w)
    ref = mi_mod.compute_mutual_information_matrix(pop, card, weights=w, alpha=0.0, normalize=False)
    np.testing.assert_array_equal(d, ref)


def _legacy_cliques(mi, shuffle, thr):
    """Reference O(n^3) loop (the original implementation, verbatim semantics)."""
    n = mi.shape[0]
    cliques = np.zeros((n, 4), dtype=int); cliques[:, 1] = 1
    tree = np.arange(n)
    root = np.unravel_index(np.argmax(mi), mi.shape)[0]
    cliques[root, :] = [0, 1, root, 0]; tree[root] = -1; index = [root]
    for _ in range(n - 1):
        mv, ms, mf = -10.0, -1, -1
        for j in range(n):
            for k in range(n):
                js, ks = shuffle[j], shuffle[k]
                if tree[js] == js and tree[ks] != ks and mi[js, ks] > mv:
                    ms, mf, mv = js, ks, mi[js, ks]
        index.append(ms)
        if mv > thr:
            tree[ms] = mf; cliques[ms, :] = [1, 1, mf, ms]
        else:
            tree[ms] = -1; cliques[ms, :] = [0, 1, ms, 0]
    return cliques[index, :]


@pytest.mark.skipif(not has_c_ktree(), reason="compiled c_ktree not available (pure-Python run)")
@pytest.mark.parametrize("levels", [None, 4])          # 4 levels => many exact ties
def test_prim_implementations_identical_to_reference(levels):
    from pateda._accelerated import c_ktree
    rng = np.random.default_rng(11)
    for n in (2, 3, 9, 25):
        for _ in range(8):
            A = rng.uniform(0, 1, (n, n))
            if levels:
                A = np.floor(A * levels) / levels
            mi = np.triu(A, 1); mi = mi + mi.T
            sh = rng.permutation(n)
            ref = _legacy_cliques(mi, sh, 1e-4)
            np.testing.assert_array_equal(max_spanning_tree_cliques(mi, 1e-4, sh), ref)
            np.testing.assert_array_equal(
                c_ktree.c_create_tree_structure(np.ascontiguousarray(mi), sh.astype(np.int64), 1e-4), ref)
