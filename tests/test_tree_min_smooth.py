"""Configurable min_smooth in the tree learners (roadmap 4.1.3)."""
import numpy as np

from pateda.algorithms.discrete import TreeEDA, TreeEDAR
from pateda.learning.tree import LearnTreeModel
from pateda.learning.tree_r import LearnTreeModelR


def _pop():
    rng = np.random.default_rng(0)
    p = rng.integers(0, 2, (40, 6))
    p[:, 1] = p[:, 0]
    return p


def _tables(learner):
    return learner.learn(0, 6, np.full(6, 2), _pop(), None).parameters


def test_default_is_backward_compatible():
    for a, b in zip(_tables(LearnTreeModel(alpha=0.01)),
                    _tables(LearnTreeModel(alpha=0.01, min_smooth=1.0))):
        np.testing.assert_array_equal(a, b)


def test_min_smooth_zero_follows_alpha():
    t1 = _tables(LearnTreeModel(alpha=0.01))                 # smoothing floor 1.0
    t0 = _tables(LearnTreeModel(alpha=0.01, min_smooth=0.0))  # smoothing 0.01
    assert any(not np.allclose(a, b) for a, b in zip(t1, t0))
    # almost deterministic child -> less smoothing gives a more extreme table
    assert max(np.max(t) for t in t0) > max(np.max(t) for t in t1)


def test_tree_r_and_wrappers_accept_min_smooth():
    R = np.ones((6, 6), dtype=int)
    t1 = _tables(LearnTreeModelR(R, alpha=0.01))
    t0 = _tables(LearnTreeModelR(R, alpha=0.01, min_smooth=0.0))
    assert any(not np.allclose(a, b) for a, b in zip(t1, t0))
    f = lambda x: float(np.sum(x))
    TreeEDA(6, 2, f, pop_size=20, n_gen=2, alpha=0.01, min_smooth=0.0, random_seed=1).run()
    TreeEDAR(6, 2, f, pop_size=20, n_gen=2, alpha=0.01, min_smooth=0.0, random_seed=1).run()
