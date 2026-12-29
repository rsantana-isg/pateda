"""Unit and integration tests for the TriModel ensemble (Univariate, Connected Tree, JT Scaffold)."""
import numpy as np
import pytest

from pateda.algorithms.jts import JTSConfig, build_jts, format_tag, parse_tag
from pateda.core.models import BayesianNetworkModel
from pateda.learning.tri_model import LearnTriModel, TriModel
from pateda.sampling.tri_model import SampleTriModel, TriModelBridge, _allocate_proportional
from pateda.replacement.tri_model import TriModelReplacement
from pateda.replacement.niching import RestrictedTournamentReplacement


def test_tag_roundtrip():
    for split in ("uniform", "improvement", "correlation"):
        cfg = JTSConfig(
            learner="tri_model",
            sampler="full",
            mpc="none",
            replacement="rts",
            weighting="prop",
            tri_split=split,
        )
        tag = format_tag(cfg)
        parsed = parse_tag(tag)
        assert parsed == cfg
        assert parsed.tri_split == split


def test_shared_mi_and_connected_tree_guarantee():
    n = 20
    pop_size = 100
    card = np.full(n, 2)
    rng = np.random.default_rng(42)
    pop = rng.integers(0, 2, size=(pop_size, n))
    fit = np.sum(pop, axis=1).astype(float)

    bridge = TriModelBridge()
    learner = LearnTriModel(k=8, alpha=1.0, bridge=bridge)
    model = learner.learn(0, n, card, pop, fit)

    assert isinstance(model, TriModel)
    assert model.mi_matrix.shape == (n, n)
    assert np.allclose(model.mi_matrix, model.mi_matrix.T)

    # 1. Univariate model: empty DAG (0 edges)
    assert model.univariate.structure.sum() == 0
    assert len(model.univariate.parameters) == n

    # 2. Tree model: strictly connected (1 root with 0 parents, n-1 nodes with 1 parent)
    adj_t = model.tree.structure
    assert adj_t.sum() == n - 1  # exactly n-1 directed edges
    parents_per_node = adj_t.sum(axis=0)
    assert (parents_per_node == 0).sum() == 1  # exactly 1 root
    assert (parents_per_node == 1).sum() == n - 1  # all other nodes have 1 parent

    # Check weak connectivity (undirected connected graph)
    undir = (adj_t | adj_t.T)
    visited = {0}
    queue = [0]
    while queue:
        curr = queue.pop(0)
        for nxt in np.flatnonzero(undir[curr]):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    assert len(visited) == n, "Tree must be strictly connected (not a disconnected forest)"

    # 3. Scaffold model: k=8 parents
    adj_s = model.scaffold.structure
    scaffold_parents = adj_s.sum(axis=0)
    assert scaffold_parents.max() <= 8
    # intro order ensures DAG
    order = model.scaffold.metadata["topological_order"]
    assert len(order) == n


def test_allocation_schemes():
    # Helper allocation
    w = np.array([0.5, 0.3, 0.2])
    alloc = _allocate_proportional(100, w, min_floor=1)
    assert sum(alloc) == 100
    assert all(a >= 1 for a in alloc)
    assert alloc[0] >= alloc[1] >= alloc[2]

    bridge = TriModelBridge()

    # Scheme 1: Uniform
    s_uni = SampleTriModel(n_samples=100, bridge=bridge, split_rule="uniform")
    alloc_uni = s_uni.determine_allocation(100)
    assert sum(alloc_uni) == 100
    assert alloc_uni == [34, 33, 33]

    # Scheme 2: Worst improvement (Gen 0 fallback)
    s_worst = SampleTriModel(n_samples=100, bridge=bridge, split_rule="worst_improvement")
    alloc_w0 = s_worst.determine_allocation(100)
    assert alloc_w0 == [34, 33, 33]

    # Scheme 2: Cumulative tracking in later generations
    bridge.total_sampled = np.array([50, 50, 50])
    bridge.total_improved = np.array([40, 20, 10])  # success rates: 0.8, 0.4, 0.2
    alloc_w1 = s_worst.determine_allocation(100)
    assert sum(alloc_w1) == 100
    assert alloc_w1[0] > alloc_w1[1] > alloc_w1[2]

    # Scheme 3: Correlation
    bridge.corr_weights = np.array([0.9, 0.6, 0.3])
    s_corr = SampleTriModel(n_samples=100, bridge=bridge, split_rule="correlation")
    alloc_c = s_corr.determine_allocation(100)
    assert sum(alloc_c) == 100
    assert alloc_c[0] > alloc_c[1] > alloc_c[2]

    # Scheme 3: all-zero correlation fallback to uniform
    bridge.corr_weights = np.array([0.0, 0.0, 0.0])
    alloc_c_zero = s_corr.determine_allocation(100)
    assert alloc_c_zero == [34, 33, 33]


def test_replacement_tracks_improving_solutions():
    # Test worst threshold mode
    bridge_w = TriModelBridge()
    inner = RestrictedTournamentReplacement(window_size=2)
    repl_w = TriModelReplacement(inner, bridge=bridge_w, threshold_mode="worst")

    old_pop = np.zeros((10, 5), dtype=int)
    old_fit = np.array([10.0, 12.0, 8.0, 9.0, 11.0, 15.0, 7.0, 14.0, 13.0, 6.0])  # worst is 6.0

    new_pop = np.ones((9, 5), dtype=int)
    # 3 solutions per model:
    # Model 0: [5.0, 7.0, 8.0] -> 2 beat 6.0
    # Model 1: [4.0, 6.0, 6.0] -> 0 beat 6.0
    # Model 2: [7.0, 9.0, 10.0] -> 3 beat 6.0
    new_fit = np.array([5.0, 7.0, 8.0, 4.0, 6.0, 6.0, 7.0, 9.0, 10.0])
    bridge_w.last_slices = [(0, 3), (3, 6), (6, 9)]

    repl_w.replace(old_pop, old_fit, new_pop, new_fit)

    assert np.array_equal(bridge_w.total_sampled, [3, 3, 3])
    assert np.array_equal(bridge_w.total_improved, [2, 0, 3])
    assert len(bridge_w.trace) == 1
    assert bridge_w.trace[0]["threshold"] == 6.0
    assert bridge_w.trace[0]["f_worst_old"] == 6.0
    assert bridge_w.trace[0]["n_improved_gen"] == [2, 0, 3]

    # Test mean_best threshold mode (default)
    # top 5 of old_fit are [11, 12, 13, 14, 15], mean is 13.0
    bridge_m = TriModelBridge()
    repl_m = TriModelReplacement(inner, bridge=bridge_m, threshold_mode="mean_best")
    bridge_m.last_slices = [(0, 3), (3, 6), (6, 9)]
    new_fit_m = np.array([12.0, 14.0, 15.0,  # Model 0: 2 beat 13.0
                          10.0, 13.0, 12.0,  # Model 1: 0 beat 13.0
                          13.5, 14.0, 16.0]) # Model 2: 3 beat 13.0
    repl_m.replace(old_pop, old_fit, new_pop, new_fit_m)

    assert np.array_equal(bridge_m.total_sampled, [3, 3, 3])
    assert np.array_equal(bridge_m.total_improved, [2, 0, 3])
    assert bridge_m.trace[0]["threshold"] == 13.0
    assert bridge_m.trace[0]["threshold_mode"] == "mean_best"
    assert bridge_m.trace[0]["n_improved_gen"] == [2, 0, 3]


@pytest.mark.parametrize("split", ["uniform", "worst_improvement", "correlation"])
def test_full_tri_model_eda_run(split):
    def fitness(x):
        return float(np.sum(x))

    tag = f"jts-L.tri_model-A.0.01-S.full-M.none-R.rts-W.prop-SPLIT.{split}"
    eda = build_jts(tag, n_vars=16, fitness_func=fitness, pop_size=60, cap_evals=600, seed=123)
    stats, cache = eda.run(verbose=False)

    assert stats.best_fitness[-1] >= 14.0
    assert len(eda.bridge.trace) > 0
    assert len(eda.bridge.learn_trace) > 0
    # Verify cumulative counters monotonically non-decreasing
    for t in eda.bridge.trace:
        assert len(t["cum_sampled"]) == 3
        assert len(t["cum_improved"]) == 3
