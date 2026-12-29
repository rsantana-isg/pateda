"""Screened JT scaffolds (docs/trap5_jt_screening_study.pdf, Sec. 5.2): 3 screeners x 2 forms."""
import itertools
import numpy as np
import pytest

from pateda.learning.jt_screening import (
    build_screened_scaffold_form, build_screened_ktree, dag_treewidth, kish_neff,
    max_cardinality_order)
from pateda.learning.scaffold_variants import LearnScaffoldAdaptive
from pateda.learning.utils.mutual_information import compute_mutual_information_matrix
from pateda.seeding import LocalSearchArchiveInit

METHODS = ["random", "gtest", "minlink"]
FORMS = ["graph", "ktree"]


def _trap(u):
    return 5.0 if u == 5 else 4.0 - u


def _problem(B=6, overlap=False):
    n = 4 * B + 1 if overlap else 5 * B
    blocks = [np.arange(4 * b, 4 * b + 5) if overlap else np.arange(5 * b, 5 * b + 5)
              for b in range(B)]
    f = lambda x: sum(_trap(x[b].sum()) for b in blocks)
    edges = {tuple(sorted(e)) for b in blocks for e in itertools.combinations(b, 2)}
    return n, f, edges


def _data(n, f, m=40, seed=0):
    data = LocalSearchArchiveInit().seed(n, 2 * n * m, np.full(n, 2),
                                         rng=np.random.default_rng(seed), fitness_func=f)
    fit = np.array([f(x) for x in data])
    w = np.exp((fit - fit.mean()) / fit.std())
    w /= w.sum()
    return data, fit, w


def _f1(adj, edges):
    got = {(i, j) for i in range(len(adj)) for j in range(i + 1, len(adj)) if adj[i, j] or adj[j, i]}
    tp = len(got & edges)
    p, r = tp / max(1, len(got)), tp / len(edges)
    return 2 * p * r / max(1e-9, p + r), p


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("method", METHODS)
def test_scaffold_bounds_and_beats_plain_ktree(method, form, overlap):
    from pateda.learning.bounded_bn import build_mi_ktree
    n, f, edges = _problem(overlap=overlap)
    data, _, w = _data(n, f)
    mi = compute_mutual_information_matrix(data, np.full(n, 2), w)
    adj, order, cand, info = build_screened_scaffold_form(
        mi, 8, method, form, neff=kish_neff(w, len(data)), rng=np.random.default_rng(1))
    assert sorted(order) == list(range(n))
    assert dag_treewidth(cand, order) <= 8
    pos = {int(v): i for i, v in enumerate(order)}
    assert all(pos[p] < pos[v] for v, ps in cand.items() for p in ps)      # parents precede
    f1, prec = _f1(adj, edges)
    f1_base, prec_base = _f1(build_mi_ktree(mi, 8)[0], edges)
    assert prec > prec_base and f1 > f1_base


def test_ktree_form_keeps_treewidth_even_for_dense_screened_graph():
    rng = np.random.default_rng(0)
    n, k = 30, 4
    S = (rng.random((n, n)) < 0.4).astype(int)
    S = np.triu(S, 1)
    S = S + S.T
    mi = rng.random((n, n))
    mi = (mi + mi.T) / 2
    model, order, cand = build_screened_ktree(mi, k, S)
    assert dag_treewidth(cand, order) <= k
    assert all(len(v) <= k for v in cand.values())
    assert np.all(model <= S)                                    # only screened edges


def test_mcs_order_is_perfect_for_disjoint_cliques():
    n, f, edges = _problem(B=4)
    S = np.zeros((n, n), dtype=int)
    for i, j in edges:
        S[i, j] = S[j, i] = 1
    order = max_cardinality_order(S, S.astype(float))
    cand = {u: [int(v) for v in np.where(S[u])[0] if list(order).index(v) < list(order).index(u)]
            for u in range(n)}
    assert dag_treewidth(cand, order) == 4


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("method", METHODS)
def test_learner_produces_samplable_model(method, form):
    from pateda.sampling.bayesian_network import SampleBayesianNetwork
    n, f, _ = _problem(B=4)
    data, fit, w = _data(n, f, m=10)
    learner = LearnScaffoldAdaptive(k=8, mode="direct", screening=method, screen_form=form,
                                    screen_seed=3)
    model = learner.learn(0, n, np.full(n, 2), data, fit[:, None], p=w)
    assert learner.last_screen_info["treewidth"] <= 8
    pop = SampleBayesianNetwork(n_samples=50).sample(n, model, np.full(n, 2),
                                                     rng=np.random.default_rng(0))
    assert pop.shape == (50, n)


def test_bad_options_rejected():
    with pytest.raises(ValueError):
        LearnScaffoldAdaptive(screening="nope")
    with pytest.raises(ValueError):
        LearnScaffoldAdaptive(screening="random", screen_form="tree")


def test_jt_classes_and_jts_registry_run_on_trap5():
    from pateda.algorithms import (
        JT_Screened_Random_Graph, JT_Screened_GTest_Graph, JT_Screened_MinLink_Graph,
        JT_Screened_Random_KTree, JT_Screened_GTest_KTree, JT_Screened_MinLink_KTree)
    from pateda.algorithms.jts import build_jts
    n, f, _ = _problem(B=4)
    for cls in (JT_Screened_Random_Graph, JT_Screened_GTest_Graph, JT_Screened_MinLink_Graph,
                JT_Screened_Random_KTree, JT_Screened_GTest_KTree, JT_Screened_MinLink_KTree):
        a = cls(n, 2, f, pop_size=100, n_gen=3, random_seed=1)
        a._eda.run(verbose=False)
        assert a._eda.n_evaluations > 0
    for name in ("scr_rand_graph", "scr_gtest_graph", "scr_minlink_graph",
                 "scr_rand_ktree", "scr_gtest_ktree", "scr_minlink_ktree"):
        eda = build_jts(f"jts-L.{name}", n, f, pop_size=100, n_gen=3, seed=1)
        eda._eda.run(verbose=False)
        assert eda.learner.last_screen_info["treewidth"] <= 8


def test_scaffold_direct_dynamic_gtest_uses_kish_neff():
    """n_eff must be Kish 1/sum(p^2) (sw sums to 1; sw.sum() made the threshold huge)."""
    from pateda.learning.bounded_bn import LearnScaffoldDirect
    n, f, _ = _problem(B=4)
    data, fit, w = _data(n, f, m=40)
    model = LearnScaffoldDirect(k=5, dynamic_cliques=True, dynamic_criterion="gtest").learn(
        0, n, np.full(n, 2), data, fit[:, None], p=w)
    assert model.structure.sum() > 0           # was 0 edges with n_eff ~ 1


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("method", METHODS)
def test_restricted_greedy_fit_stays_inside_scaffold(method, form):
    from pateda.learning.jt_screening import build_screened_scaffold_form
    n, f, edges = _problem(B=4)
    data, fit, w = _data(n, f, m=30)
    learner = LearnScaffoldAdaptive(k=8, mode="direct", screening=method, screen_form=form,
                                    screen_seed=3, fit_method="bic")
    model = learner.learn(0, n, np.full(n, 2), data, fit[:, None], p=w)
    adj = model.structure
    sym = (adj | adj.T) > 0
    scaffold = learner._last_ktree > 0
    assert not np.any(sym & ~scaffold)          # learned edges ⊆ screened scaffold
    assert adj.sum() > 0
    order = list(model.metadata["order"])
    cand = {v: list(np.where(adj[:, v])[0]) for v in range(n)}
    assert dag_treewidth(cand, np.asarray(order)) <= 8
    f1, _ = _f1(adj, edges)
    assert f1 > 0.3


def test_registry_has_fit_flavour_and_runs():
    from pateda.algorithms.jts import build_jts
    n, f, _ = _problem(B=4)
    eda = build_jts("jts-L.scr_minlink_graph_bic", n, f, pop_size=100, n_gen=2, seed=1)
    eda._eda.run(verbose=False)
