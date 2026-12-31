"""Phase 2 §7.2: weighted networks, directed modularity, clique percolation, tail dependence, ViewPCStruct."""
import numpy as np
import pytest

from pateda.knowledge_extraction import (
    edge_weight_matrix, directed_modularity, newman_spectral_communities,
    clique_percolation_communities, tail_dependence_matrix, vine_tail_dependence,
    select_edges_to_show, extract_substructures, view_pc_struct, plot_pc_struct,
)


# ------------------------------------------------------------- weighted networks
def _chain_data(m=30000, seed=0):
    rng = np.random.default_rng(seed)
    x0 = rng.integers(0, 2, m)
    x1 = np.where(rng.random(m) < 0.9, x0, 1 - x0)          # strong dependence x0 -> x1
    x2 = rng.integers(0, 2, m)                              # independent
    x3 = np.where(rng.random(m) < 0.6, x1, rng.integers(0, 2, m))   # weaker x1 -> x3
    return np.column_stack([x0, x1, x2, x3])


def test_mi_weights_match_closed_form_and_ordering():
    X = _chain_data()
    W = edge_weight_matrix(X, "mi")
    assert np.allclose(W, W.T) and np.allclose(np.diag(W), 0)
    p = 0.9
    expected = 1 + p * np.log2(p) + (1 - p) * np.log2(1 - p)          # binary symmetric channel
    assert W[0, 1] == pytest.approx(expected, abs=0.015)
    assert W[0, 1] > W[1, 3] > W[0, 2]
    assert W[0, 2] < 0.01


def test_kendall_weights_continuous():
    rng = np.random.default_rng(1)
    z = rng.normal(size=2000)
    X = np.column_stack([z, z + 0.3 * rng.normal(size=2000), rng.normal(size=2000), np.exp(z)])
    W = edge_weight_matrix(X, "kendall")
    assert W[0, 3] == pytest.approx(1.0)                      # monotone transform: |tau| = 1
    assert W[0, 1] > 0.6 and W[0, 2] < 0.05
    assert np.all((W >= 0) & (W <= 1))


def test_cpd_strength_is_conditional_mi_given_other_parents():
    rng = np.random.default_rng(2)
    m = 6000
    a, b = rng.integers(0, 2, m), rng.integers(0, 2, m)
    c = a ^ b                                                 # XOR: each parent alone is uninformative
    X = np.column_stack([a, b, c])
    adj = np.zeros((3, 3), dtype=int)
    adj[0, 2] = adj[1, 2] = 1
    W = edge_weight_matrix(X, "cpd", adj)
    assert W[0, 2] == pytest.approx(1.0, abs=0.02) and W[1, 2] == pytest.approx(1.0, abs=0.02)
    Wmi = edge_weight_matrix(X, "mi")
    assert Wmi[0, 2] < 0.01                                   # marginal MI misses the interaction
    assert W[2, 0] == 0
    with pytest.raises(ValueError):
        edge_weight_matrix(X, "cpd")
    with pytest.raises(ValueError):
        edge_weight_matrix(X, "foo")


# ------------------------------------------------------------- directed modularity
def _two_directed_blocks(k=5):
    n = 2 * k
    A = np.zeros((n, n))
    for blk in (range(0, k), range(k, n)):
        for i in blk:
            for j in blk:
                if i != j:
                    A[i, j] = 1
    A[0, k] = 1                                               # one weak bridge
    return A


def test_directed_modularity_matches_definition_and_extremes():
    A = _two_directed_blocks()
    good = np.array([0] * 5 + [1] * 5)
    q_good = directed_modularity(A, good)
    m = A.sum()
    ko, ki = A.sum(1), A.sum(0)
    ref = sum((A[i, j] - ko[i] * ki[j] / m) for i in range(10) for j in range(10) if good[i] == good[j]) / m
    assert q_good == pytest.approx(ref)
    assert q_good > 0.4
    assert directed_modularity(A, np.zeros(10, dtype=int)) == pytest.approx(0.0, abs=1e-12)
    assert directed_modularity(A, np.arange(10)) < q_good


def test_newman_spectral_recovers_blocks():
    A = _two_directed_blocks()
    labels, q = newman_spectral_communities(A)
    assert len(set(labels[:5])) == 1 and len(set(labels[5:])) == 1 and labels[0] != labels[5]
    assert q == pytest.approx(directed_modularity(A, labels))
    assert q >= directed_modularity(A, np.array([0] * 5 + [1] * 5)) - 1e-12


def test_newman_spectral_no_structure_gives_one_community_and_handles_empty():
    labels, q = newman_spectral_communities(np.zeros((4, 4)))
    assert set(labels) == {0} and q == 0.0
    ring = np.roll(np.eye(6), 1, axis=1)
    labels, q = newman_spectral_communities(ring)
    assert len(labels) == 6 and q >= -1e-12


def test_newman_spectral_three_blocks_and_cap():
    n, k = 12, 4
    A = np.zeros((n, n))
    for b in range(3):
        idx = range(b * k, (b + 1) * k)
        for i in idx:
            for j in idx:
                if i != j:
                    A[i, j] = 1
    A[3, 4] = A[7, 8] = 1
    labels, q = newman_spectral_communities(A)
    assert len(set(labels)) == 3 and len(set(labels[:4])) == len(set(labels[4:8])) == len(set(labels[8:])) == 1
    assert q == pytest.approx(directed_modularity(A, np.repeat([0, 1, 2], 4)))
    # refinement can only help: Q(refine) >= Q(plain bisection)
    assert q >= newman_spectral_communities(A, refine=False)[1] - 1e-12
    assert len(set(newman_spectral_communities(A, max_communities=2)[0])) <= 2


# ------------------------------------------------------------- clique percolation
def test_clique_percolation_overlapping_communities():
    n = 7
    A = np.zeros((n, n), dtype=int)
    for clique in ([0, 1, 2, 3], [3, 4, 5, 6]):               # two 4-cliques sharing node 3
        for i in clique:
            for j in clique:
                if i != j:
                    A[i, j] = 1
    comms = clique_percolation_communities(A, k=3)
    assert set(comms) == {frozenset({0, 1, 2, 3}), frozenset({3, 4, 5, 6})}
    assert 3 in comms[0] and 3 in comms[1]                    # node 3 belongs to both (overlap)
    assert clique_percolation_communities(A, k=4) == comms
    assert clique_percolation_communities(A, k=5) == []
    with pytest.raises(ValueError):
        clique_percolation_communities(A, k=1)


# ------------------------------------------------------------- tail dependence
def test_empirical_tail_dependence_for_clayton_gumbel_gaussian():
    from pateda.learning.numpy_vine import PairCopula
    rng = np.random.default_rng(0)
    m = 40000
    v = rng.random(m); w = rng.random(m)

    def sample(pc):
        u = pc.hinv(w, v)
        return np.column_stack([u, v])
    cl = tail_dependence_matrix(sample(PairCopula("clayton", 2.0)), q=0.02)
    assert cl["lower"][0, 1] == pytest.approx(2 ** (-1 / 2.0), abs=0.08) and cl["upper"][0, 1] < 0.2
    gu = tail_dependence_matrix(sample(PairCopula("gumbel", 2.0)), q=0.02)
    assert gu["upper"][0, 1] == pytest.approx(2 - 2 ** (1 / 2.0), abs=0.08) and gu["lower"][0, 1] < 0.25
    ga = tail_dependence_matrix(sample(PairCopula("gaussian", 0.5)), q=0.02)
    assert ga["lower"][0, 1] < 0.35 and ga["upper"][0, 1] < 0.35
    assert np.allclose(np.diag(cl["lower"]), 1.0)
    with pytest.raises(ValueError):
        tail_dependence_matrix(np.zeros((5, 2)))
    with pytest.raises(ValueError):
        tail_dependence_matrix(np.random.rand(50, 2), q=0.6)


def test_vine_parametric_tail_dependence_from_fitted_numpy_vine():
    from pateda.learning.numpy_vine import NumpyVinecop, PairCopula
    vine = NumpyVinecop([0, 1, 2], [
        {1: PairCopula("clayton", 3.0), 2: PairCopula("gumbel", 1.5, 180)},
        {2: PairCopula("gaussian", 0.3)},
    ])
    t0 = vine_tail_dependence(vine, tree=0)
    by = {d["variable"]: d for d in t0}
    assert by[1]["lower"] == pytest.approx(2 ** (-1 / 3.0)) and by[1]["upper"] == 0.0
    g = 2 - 2 ** (1 / 1.5)
    assert by[2]["lower"] == pytest.approx(g) and by[2]["upper"] == 0.0     # 180-rotated Gumbel: lower tail
    assert vine_tail_dependence({"vine": vine}, tree=1)[0]["lower"] == 0.0
    with pytest.raises(ValueError):
        vine_tail_dependence(vine, tree=5)
    with pytest.raises(NotImplementedError):
        vine_tail_dependence(object())


# ------------------------------------------------------------- ViewPCStruct
def _runs():
    def adj(edges, n=6):
        a = np.zeros((n, n), dtype=int)
        for i, j in edges:
            a[i, j] = a[j, i] = 1
        return a
    run1 = [adj([(0, 1)]), adj([(0, 1), (2, 3)]), adj([(0, 1), (2, 3), (4, 5)])]
    run2 = [adj([(2, 3)]), adj([(0, 1), (2, 3)]), adj([(0, 1), (4, 5)])]
    return [run1, run2]


def test_select_edges_by_frequency():
    runs = _runs()
    assert select_edges_to_show(runs, 1)[:2] in ([(0, 1), (2, 3)], [(2, 3), (0, 1)])
    freq = {e: sum(((np.asarray(s)[e] != 0)) for r in runs for s in r) for e in [(0, 1), (2, 3), (4, 5)]}
    assert set(select_edges_to_show(runs, 4)) == {e for e, c in freq.items() if c >= 4}
    assert select_edges_to_show(runs, 99) == []


def test_extract_substructures_generation_vectors_and_min_edges():
    runs = _runs()
    edges = [(0, 1), (2, 3), (4, 5)]
    sub = extract_substructures(runs, edges, min_edges=2)
    v = sub["vectors"]
    # structures with >= 2 of the edges: run0 gen1, run0 gen2, run1 gen1, run1 gen2
    assert v.shape == (4, 3)
    assert np.array_equal(sub["runs"], [0, 0, 1, 1]) and np.array_equal(sub["generations"], [1, 2, 1, 2])
    assert np.array_equal(v[0], [1, 1, np.nan], equal_nan=True)
    assert np.array_equal(v[1], [2, 2, 2])
    assert np.array_equal(v[3], [2, np.nan, 2], equal_nan=True)


def test_view_pc_struct_orderings_and_errors():
    runs = _runs()
    base = view_pc_struct(runs, min_count=2, min_edges=1)
    assert base["vectors"].shape[1] == len(base["edges"]) == 3
    rnd = view_pc_struct(runs, min_count=2, ordering="random", seed=1)
    assert sorted(rnd["edges"]) == sorted(base["edges"])
    cl = view_pc_struct(runs, min_count=2, ordering="cluster")
    assert sorted(cl["edges"]) == sorted(base["edges"]) and sorted(cl["order"]) == [0, 1, 2]
    explicit = view_pc_struct(runs, edges=[(4, 5), (0, 1)])
    assert explicit["edges"] == [(4, 5), (0, 1)]
    with pytest.raises(ValueError):
        view_pc_struct(runs, min_count=99)
    with pytest.raises(ValueError):
        view_pc_struct(runs, ordering="bogus")


def test_view_pc_struct_plots_without_title_and_saves(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    A = np.zeros((4, 4), dtype=int); A[0, 1] = A[1, 0] = 1
    runs = [[A, A], [A]]
    res = view_pc_struct(runs, min_count=1)
    out = tmp_path / "pc.pdf"
    fig, ax = plot_pc_struct(res, save_path=str(out))
    assert out.exists() and out.stat().st_size > 0
    assert ax.get_title() == ""                               # figures carry no title
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_knowledge_extraction_regression_fixes(monkeypatch):
    from pateda.learning.vine_copula import learn_vine_copula_cvine
    from pateda.knowledge_extraction.network_extensions import (
        newman_spectral_communities,
        vine_tail_dependence,
        extract_substructures,
    )

    # vine_tail_dependence accepts real learn_vine_copula_cvine dict and respects trunc_level
    monkeypatch.setenv("PATEDA_VINE_BACKEND", "numpy")
    rng = np.random.default_rng(0)
    pop = rng.normal(size=(100, 4))
    bounds = np.array([[-4.0] * 4, [4.0] * 4])
    res = learn_vine_copula_cvine(pop, bounds, {"truncation_level": 1})
    assert len(vine_tail_dependence(res, tree=0)) == 3
    # Truncated deeper tree reports independent pairs with zero tail dependence
    if len(res["vine_model"].pairs) > 1:
        t1 = vine_tail_dependence(res, tree=1)
        assert all(d["family"] == "indep" and d["lower"] == 0.0 and d["upper"] == 0.0 for d in t1)
    else:
        with pytest.raises(ValueError):
            vine_tail_dependence(res, tree=1)

    # newman_spectral_communities is invariant to edge reversal on a 3-block directed graph
    A = np.zeros((9, 9), dtype=float)
    for b in range(3):
        sl = slice(3 * b, 3 * b + 3)
        A[sl, sl] = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    A[2, 3] = 0.2
    A[5, 6] = 0.2
    _, q_fwd = newman_spectral_communities(A)
    _, q_rev = newman_spectral_communities(A.T)
    assert q_fwd == pytest.approx(q_rev, abs=1e-9)

    # extract_substructures matches reversed undirected edges (j, i)
    adj = np.zeros((4, 4), dtype=int)
    adj[0, 1] = adj[1, 0] = 1
    sub = extract_substructures([[adj]], edges=[(1, 0)], min_edges=1)
    assert sub["vectors"].shape == (1, 1) and sub["vectors"][0, 0] == 0.0
