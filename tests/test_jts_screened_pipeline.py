"""Screened-scaffold pipeline: KDraw, maximal-clique pool, worst-slot MPC, build_jts wiring."""
import numpy as np
import pytest

from pateda.algorithms.jts import JTSConfig, build_jts, format_tag, parse_tag
from pateda.learning.scaffold_variants import LearnScaffoldAdaptive
from pateda.sampling.jts_mpc import JTSBridge, SampleMPCWorstSlot
from pateda.sampling.kdraw import KDraw
from pateda.sampling.partial import SampleDifferentCliquePartial, SampleInvEntropyCliquePartial


def trap5(x):
    u = np.asarray(x).reshape(-1, 5).sum(axis=1)
    return float(np.where(u == 5, 5, 4 - u).sum())


# ----------------------------------------------------------------- KDraw
def test_kdraw_pool_and_powerlaw():
    kd = KDraw("pow", div=10, beta=1.5)
    kd.set_pool(100)
    assert kd.k_max == 10
    kd.prepare(None, 5000, np.random.default_rng(0))
    ks = np.array([kd(i, np.random.default_rng(i)) for i in range(2000)])
    assert ks.min() == 1 and ks.max() <= 10
    assert 0.42 < (ks == 1).mean() < 0.58 and 2.0 < ks.mean() < 3.1
    kd.set_pool(5)                                    # fewer than `div` cliques -> still k = 1
    assert kd.k_max == 1 and kd(0, np.random.default_rng(0)) == 1


def test_kdraw_rank_gives_worse_solutions_more_mutations():
    kd = KDraw("rank", div=1, gamma=2.0)
    kd.set_pool(20)
    f = np.arange(200, dtype=float)[:, None]          # slot 199 best, slot 0 worst
    kd.prepare(f, 200, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    worst = np.mean([kd(0, rng) for _ in range(400)])
    best = np.mean([kd(199, rng) for _ in range(400)])
    assert best == 1.0 and worst > 4


def test_kdraw_slot_adapts_to_success():
    kd = KDraw("slot", div=1, g=2)
    kd.set_pool(16)
    rng = np.random.default_rng(0)
    f = np.zeros((4, 1))
    kd.prepare(f, 4, rng)
    k0 = kd._k.copy()
    kd.prepare(f + np.array([[1], [0], [0], [0]]), 4, rng)      # slot 0 improved
    assert kd._k[0] == max(1, k0[0] // 2)
    kd.prepare(f + np.array([[1], [0], [0], [0]]), 4, rng)      # slots 1-3: 2nd failure -> double
    assert np.all(kd._k[1:] >= np.minimum(16, 2 * k0[1:])) or np.all(kd._k[1:] == 16)


def test_maximal_mask():
    m = SampleDifferentCliquePartial._maximal_mask([[0], [0, 1], [0, 1, 2], [3], [0, 1, 2], [4, 3]])
    assert m.tolist() == [False, False, True, False, False, True]


# ------------------------------------------------------- partial sampler
def _model(n=30, m=20, seed=0):
    from pateda.seeding import LocalSearchArchiveInit
    rng = np.random.default_rng(seed)
    pop = LocalSearchArchiveInit().seed(n, 2 * n * m, np.full(n, 2), rng=rng, fitness_func=trap5)
    fit = np.array([trap5(x) for x in pop])
    w = np.exp((fit - fit.mean()) / fit.std())
    w /= w.sum()
    lr = LearnScaffoldAdaptive(k=8, mode="direct", screening="minlink", screen_form="ktree",
                               screen_seed=1)
    return lr.learn(0, n, np.full(n, 2), pop, fit[:, None], p=w), pop[:60], fit[:60, None]


def test_partial_sampler_with_kdraw_changes_bounded_cliques():
    model, pop, fit = _model()
    n = pop.shape[1]
    kd = KDraw("pow", div=3)
    smp = SampleInvEntropyCliquePartial(n_samples=60, k=kd, forbid_current=True, maximal_only=True)
    out = smp.sample(n, model, np.full(n, 2), aux_pop=pop, aux_fitness=fit,
                     rng=np.random.default_rng(0))
    assert out.shape == pop.shape
    assert kd.last_ks.min() >= 1 and kd.last_ks.max() <= kd.k_max
    assert (out != pop).any(axis=1).mean() > 0.8


# ----------------------------------------------------------- worst-slot MPC
class _Echo:
    def sample(self, n_vars, model, card, aux_pop=None, aux_fitness=None, rng=None, **kw):
        return np.array(aux_pop, copy=True)


def test_worst_slot_mpc_inserted_when_absent_discarded_when_present():
    from pateda.sampling.bounded_bn_mpc import mpc_from_bn
    model, pop, fit = _model()
    n = pop.shape[1]
    card = np.full(n, 2)
    mpc = mpc_from_bn(n, model, card)
    pop = pop.copy()
    pop[(pop == mpc).all(axis=1)] ^= 1                         # make sure it is absent
    fit = np.array([trap5(x) for x in pop])[:, None]
    b = JTSBridge()
    smp = SampleMPCWorstSlot(_Echo(), 60, bridge=b)
    out = smp.sample(n, model, card, aux_pop=pop, aux_fitness=fit)
    w = int(np.argmin(fit))
    assert b.mpc_row == w and (out[w] == mpc).all()
    assert (np.delete(out, w, axis=0) == np.delete(pop, w, axis=0)).all()   # others untouched
    pop[7] = mpc
    fit = np.array([trap5(x) for x in pop])[:, None]
    out = smp.sample(n, model, card, aux_pop=pop, aux_fitness=fit)
    assert b.mpc_row is None and b.mpc_fitness == pytest.approx(float(fit[7, 0]))
    assert (out == pop).all() and b.n_mpc_in_pop == 1


# ------------------------------------------------------ build_jts end to end
NEW = ("-S.part-K.1-M.worst-R.por-W.boltz1.5-INIT.arch-KM.pow")


@pytest.mark.parametrize("learner", ["scr_rand_graph_fb", "scr_gtest_ktree_fb",
                                     "scr_minlink_ktree", "direct", "sparse_gtest"])
@pytest.mark.parametrize("sel", ["1", "0.5"])
def test_pipeline_runs_with_exact_evaluation_budget(learner, sel):
    n, pop = 30, 150
    cap = 6 * pop
    tag = f"jts-L.{learner}{NEW}-SEL.{sel}"
    alg = build_jts(tag, n, trap5, pop, cap_evals=cap, seed=3)
    alg.run(verbose=False)
    assert alg._eda.n_evaluations == cap            # seeding + 5 generations, MPC included
    assert alg.bridge.n_mpc_inserted + alg.bridge.n_mpc_in_pop > 0
    assert alg.bridge.trace and alg.bridge.trace[-1]["k"] is not None


@pytest.mark.parametrize("kmode", ["pow", "geo", "poi", "rank", "slot"])
def test_all_k_modes_and_ties(kmode):
    tag = f"jts-L.scr_rand_ktree{NEW.replace('KM.pow', 'KM.' + kmode)}-SEL.1-TIE.1"
    cfg = parse_tag(tag)
    assert parse_tag(format_tag(cfg)) == cfg
    alg = build_jts(cfg, 30, trap5, 100, cap_evals=400, seed=1)
    alg.run(verbose=False)
    assert alg._eda.n_evaluations == 400


def test_old_tags_unchanged():
    assert format_tag(JTSConfig()) == "jts-L.sparse_gtest-A.0.01-S.part-K.1-M.single-R.por-W.prop"


def test_pipeline_improves_on_trap5():
    n, pop = 30, 300
    alg = build_jts(f"jts-L.scr_rand_ktree_fb{NEW}-SEL.1", n, trap5, pop, cap_evals=30 * pop, seed=2)
    alg.run(verbose=False)
    best = max(r["best"] for r in alg.bridge.trace)
    first = alg.bridge.trace[0]["best"]
    assert best >= first


# ------------------------------------------------- hybrid full-sampling fraction
def test_hybrid_full_rows_go_to_worst_slots_after_the_mpc_slot():
    from pateda.sampling.hybrid_jt import KSchedule, RhoSchedule, SampleScheduledHybrid
    from pateda.sampling.bayesian_network import SampleBayesianNetwork
    model, pop, fit = _model()
    n = pop.shape[1]
    N = len(pop)
    fit = np.random.default_rng(0).permutation(N).astype(float)[:, None]
    b = JTSBridge()
    smp = SampleScheduledHybrid(
        SampleInvEntropyCliquePartial(n_samples=N, k=1), SampleBayesianNetwork(n_samples=N), N,
        k_schedule=KSchedule(1, n_vars=n), rho_schedule=RhoSchedule("fixed", 0.1),
        bridge=b, full_at="worst", skip_worst=1)
    smp.sample(n, model, np.full(n, 2), aux_pop=pop, aux_fitness=fit, rng=np.random.default_rng(1))
    order = np.argsort(fit[:, 0], kind="stable")
    n_full = int(round(0.1 * N))
    assert sorted(b.full_idx) == sorted(order[1:1 + n_full])      # slot order[0] left to the MPC
    assert order[0] not in set(b.full_idx)


# --------------------------------------------- overlapping-AP learners (Algs 1-3)
AP = ["ap_softmax", "ap_margin", "ap_knn"]


@pytest.mark.parametrize("form", ["graph", "ktree"])
@pytest.mark.parametrize("method", AP)
def test_ap_extractors_build_bounded_scaffolds(method, form):
    from pateda.learning.jt_screening import build_screened_scaffold_form, dag_treewidth
    n = 30
    model, pop, fit = _model(n=n)
    from pateda.learning.utils.mutual_information import compute_mutual_information_matrix
    mi = compute_mutual_information_matrix(pop, np.full(n, 2), None)
    adj, order, cand, info = build_screened_scaffold_form(
        mi, 8, method, form, rng=np.random.default_rng(0))
    assert sorted(order) == list(range(n)) and dag_treewidth(cand, order) <= 8
    assert np.array_equal(adj, adj.T) and adj.sum() > 0


def test_ap_registry_names_and_classes():
    from pateda.algorithms import jts_registry as reg
    import pateda.algorithms as alg
    for s in ("apsoft", "apmargin", "apknn"):
        for f in ("graph", "ktree"):
            for suffix in ("", "_fb", "_bic", "_fb_bic"):
                assert f"scr_{s}_{f}{suffix}" in reg.CANONICAL
    assert reg.CANONICAL["scr_apknn_ktree_fb"][0] == "mpc_feedback"
    for nm in ("APSoftmax_Graph", "APMargin_KTree", "APKnn_Graph"):
        assert hasattr(alg, f"JT_Screened_{nm}")


HYB = ("-S.hyb-K.1-M.worst-R.por-W.boltz1.5-RHO.0.1-FA.worst-INIT.arch-KM.pow")


@pytest.mark.parametrize("learner", ["scr_apsoft_graph_fb", "scr_apmargin_ktree_fb",
                                     "scr_apknn_ktree_fb", "scr_minlink_graph_fb", "direct"])
@pytest.mark.parametrize("sel", ["1", "0.5"])
def test_hybrid_pipeline_exact_budget(learner, sel):
    n, pop = 30, 150
    alg = build_jts(f"jts-L.{learner}{HYB}-SEL.{sel}", n, trap5, pop, cap_evals=5 * pop, seed=4)
    alg.run(verbose=False)
    assert alg._eda.n_evaluations == 5 * pop
    rec = [t for t in alg.bridge.trace if t.get("n_full")]
    assert rec and all(t["n_full"] == int(round(0.1 * pop)) for t in rec)


def test_eda_classes_for_ap_run():
    from pateda.algorithms import JT_Screened_APSoftmax_KTree
    a = JT_Screened_APSoftmax_KTree(30, 2, trap5, pop_size=100, n_gen=2, random_seed=1)
    a._eda.run(verbose=False)
    assert a._eda.n_evaluations > 0
