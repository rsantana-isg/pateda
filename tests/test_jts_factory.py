"""Tag grammar, factory axes, determinism and legacy-equivalence tests for the JTS family."""
import itertools
import numpy as np
import pytest

from pateda.algorithms.jts import JTSConfig, build_jts, format_tag, parse_tag
from pateda.algorithms.jts_registry import CANONICAL, resolve_learner


def onemax(x):
    return float(np.sum(x))


def deceptive(x):
    x = np.asarray(x)
    u = x.reshape(-1, 4).sum(axis=1)
    return float(np.sum(np.where(u == 4, 5, 3 - u)))


def _run(tag, n=16, pop=64, n_gen=6, seed=3, f=deceptive, cap=None):
    kw = dict(cap_evals=cap) if cap else dict(n_gen=n_gen)
    e = build_jts(tag, n, f, pop, seed=seed, **kw)
    st, _ = e.run()
    return e, st


def test_tag_roundtrip_defaults_and_axes():
    assert parse_tag(format_tag(JTSConfig())) == JTSConfig()
    assert format_tag(JTSConfig()) == "jts-L.sparse_gtest-A.0.01-S.part-K.1-M.single-R.por-W.prop"
    cfgs = [
        JTSConfig(sampler="full", mpc="none", replacement="trunc", weighting="uniform"),
        JTSConfig(sampler="hyb", rho=0.25, k_blocks="2", rho_sched="stagn", rho_g=5,
                  rho_min=0.05, rho_decay=0.5, hyb_repl="trunc"),
        JTSConfig(k_blocks="auto16", mpc="m5kmpc", replacement="rts", weighting="boltz3"),
        JTSConfig(k_blocks="adaptive", mpc="m3clamp", weighting="boltz1.5", tw_k=5,
                  restart="conv", order_prior=2, floor=2, g_alpha=0.2, align=0,
                  ascent=0.05, learner="diag_clean", sel=0.3, forbid=0, cs="entropy",
                  k_g=3, n_part=0),
        JTSConfig(sampler="full", k_blocks="3"),
    ]
    for c in cfgs:
        assert parse_tag(format_tag(c)) == c, format_tag(c)
    for L, A, S in itertools.product([k for k in CANONICAL if k not in ("kikuchi", "tri_model")], (0.01, 0.05, 1.0), ("full", "part", "hyb")):  # kikuchi and tri_model: own constraints, see test_jts_kikuchi and test_tri_model_stage1
        c = JTSConfig(learner=L, g_alpha=A, sampler=S)
        assert parse_tag(format_tag(c)) == c


@pytest.mark.parametrize("bad", ["x-L.direct", "jts-Q.1", "jts-L.nope", "jts-S.foo",
                                 "jts-M.m3foo", "jts-W.bolt1", "jts-K.zero", "jts-L"])
def test_tag_rejects_bad(bad):
    with pytest.raises(ValueError):
        parse_tag(bad)


def test_resolve_alias_warns():
    with pytest.warns(UserWarning):
        assert resolve_learner("jt_scaffold_direct") == "direct"
    with pytest.raises(ValueError):
        resolve_learner("zzz")


AXES = [
    "jts-L.direct-S.full-M.none-R.trunc-W.uniform",
    "jts-L.nmi_gtest-S.part-K.2-M.single-R.por-W.prop",
    "jts-L.accumbp_gtest-S.part-K.auto16-M.single-R.rts-W.boltz1",
    "jts-L.accumnmi_gtest-S.hyb-RHO.0.5-K.adaptive-M.m3clamp-R.por-W.prop",
    "jts-L.sparse_gtest-S.hyb-RHO.1-RS.stagn-HR.trunc-M.m3kmpc-R.por-W.prop",
    "jts-L.diag_clean-S.part-M.single-R.por-W.prop-ASC.0.1",
    "jts-L.rand-S.part-M.single-R.por-W.prop",
    "jts-L.fb_direct-S.part-M.single-R.por-W.prop",
    "jts-L.fb_sparse_gtest-S.full-M.single-R.trunc-W.prop",
    "jts-L.probe_mpc-S.part-M.single-R.por-W.prop",
    "jts-L.sparse_gtest-S.part-M.single-R.por-W.prop-RST.conv-T.4-FL.2-OP.2-A.0.2",
]


@pytest.mark.parametrize("tag", AXES)
def test_every_axis_runs_under_cap(tag):
    cap = 64 * 4
    e, st = _run(tag, cap=cap)
    assert 0 < e.n_evaluations <= cap
    assert st.best_fitness_overall is not None
    assert e.bridge.generation >= 1 or e.n_evaluations <= 64


@pytest.mark.parametrize("tag", AXES[:8])
def test_determinism(tag):
    e1, s1 = _run(tag, seed=11)
    e2, s2 = _run(tag, seed=11)
    assert s1.best_fitness == s2.best_fitness
    assert e1.n_evaluations == e2.n_evaluations


def test_align_false_reproduces_legacy_S1():
    from pateda import JT_Scaffold_Sparse_GTest
    n, pop, G = 16, 64, 8
    legacy = JT_Scaffold_Sparse_GTest(
        n_vars=n, cardinality=2, fitness_func=deceptive, pop_size=pop, n_gen=G,
        selection_ratio=0.5, random_seed=5, partial_sampling=1, mpc=True,
        replacement="parent_offspring", selection_weighting="proportional",
        clique_selection="inverse_entropy", forbid_current=True)
    s_leg, _ = legacy.run()
    e = build_jts("jts-L.sparse_gtest-S.part-K.1-M.single-R.por-W.prop-AL.0", n,
                  deceptive, pop, seed=5, n_gen=G)
    s_new, _ = e.run()
    assert s_leg.best_fitness == s_new.best_fitness
    assert s_leg.mean_fitness == s_new.mean_fitness


def test_legacy_S0_reproduced():
    from pateda import JT_Scaffold_Sparse_GTest
    n, pop, G = 16, 64, 8
    legacy = JT_Scaffold_Sparse_GTest(n_vars=n, cardinality=2, fitness_func=deceptive,
                                      pop_size=pop, n_gen=G, selection_ratio=0.5,
                                      random_seed=2)
    s_leg, _ = legacy.run()
    e = build_jts("jts-L.sparse_gtest-S.full-M.none-R.trunc-W.uniform", n, deceptive,
                  pop, seed=2, n_gen=G)
    s_new, _ = e.run()
    assert s_leg.best_fitness == s_new.best_fitness
    assert s_leg.mean_fitness == s_new.mean_fitness


def test_rho_zero_equals_partial_and_rho_one_equals_full():
    n, pop, G = 16, 64, 8
    base = "-L.sparse_gtest-M.single-R.por-W.prop"
    _, a = _run("jts-S.part" + base + "-AL.0", n=n, pop=pop, n_gen=G, seed=4)
    _, b = _run("jts-S.hyb-RHO.0" + base + "-AL.0", n=n, pop=pop, n_gen=G, seed=4)
    assert a.best_fitness == b.best_fitness and a.mean_fitness == b.mean_fitness
    _, c = _run("jts-S.full" + base, n=n, pop=pop, n_gen=G, seed=4)
    _, d = _run("jts-S.hyb-RHO.1" + base, n=n, pop=pop, n_gen=G, seed=4)
    assert c.best_fitness == d.best_fitness and c.mean_fitness == d.mean_fitness


def test_stop_args_validated():
    with pytest.raises(ValueError):
        build_jts("jts", 8, onemax, 16)
    with pytest.raises(ValueError):
        build_jts("jts", 8, onemax, 16, cap_evals=100, n_gen=5)


def test_feedback_receives_mpc_values():
    e, _ = _run("jts-L.fb_direct-S.part-M.single-R.por-W.prop", n_gen=6)
    assert np.isfinite(e.learner._last_mpc_fit)
    assert e.bridge.mpc_fitness is not None
    assert len(e.bridge.learn_trace) >= 5
