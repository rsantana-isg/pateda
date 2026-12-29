"""Accumulate-then-freeze schedule (axes ACC / FIX of the JTS tag) and the E11/E12 launcher."""
import importlib.util
import os
import sys

import numpy as np
import pytest

import pateda.learning.scaffold_variants as sv
from pateda.algorithms.jts import JTSConfig, build_jts, format_tag, parse_tag
from pateda.learning.scaffold_variants import LearnScaffoldAdaptive
from pateda.learning.mnfda_scaling import compute_bivariate_probs

N_VARS = 30
CARD = np.full(N_VARS, 2)


def trap5(x):
    u = np.asarray(x).reshape(-1, 5).sum(axis=1)
    return float(np.where(u == 5, 5, 4 - u).sum())


def _pop(seed, m=300):
    rng = np.random.default_rng(seed)
    base = (rng.random((m, N_VARS)) < 0.5).astype(int)
    blk = rng.random((m, N_VARS // 5)) < (0.2 + 0.1 * (seed % 5))
    for b in range(N_VARS // 5):
        base[blk[:, b], 5 * b:5 * b + 5] = 0
    w = rng.random(m) + 0.1
    return base, w / w.sum()


def test_tag_axes_roundtrip_and_old_tags_unchanged():
    t = "jts-L.scr_rand_ktree-A.0.01-S.hyb-K.1-M.worst-R.por-W.boltz1.5-RHO.0.5-SEL.1-INIT.arch-KM.pow-FA.worst-ACC.0.8-FIX.5"
    c = parse_tag(t)
    assert c.acc == 0.8 and c.fix_at == 5 and c.rho == 0.5
    assert parse_tag(format_tag(c)) == c
    assert format_tag(JTSConfig()) == "jts-L.sparse_gtest-A.0.01-S.part-K.1-M.single-R.por-W.prop"
    with pytest.raises(ValueError):
        JTSConfig(acc=1.0)
    with pytest.raises(ValueError):
        LearnScaffoldAdaptive(accum_alpha=1.0)


@pytest.mark.parametrize("screening", ["random", "gtest", "ap_knn", None])
def test_probabilities_accumulate_in_generations_2_to_5_then_structure_is_frozen(screening, monkeypatch):
    calls = []
    real = sv.compute_bivariate_probs

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(sv, "compute_bivariate_probs", counting)
    kw = dict(k=8, mode="direct", accum_alpha=0.8, fix_after=5)
    if screening:
        kw.update(screening=screening, screen_form="ktree", screen_seed=0)
    lr = LearnScaffoldAdaptive(**kw)
    acc = None
    structs = []
    cpd5 = None
    for g in range(9):
        data, w = _pop(g)
        cur = real(data, CARD, w)
        model = lr.learn(g, N_VARS, CARD, data, np.arange(len(data), dtype=float)[:, None], p=w)
        if g < 5:
            acc = cur if acc is None else 0.8 * acc + 0.2 * cur            # the required recursion
            np.testing.assert_allclose(lr._bp_global, acc, rtol=1e-9, atol=1e-12)
        else:
            np.testing.assert_allclose(lr._bp_global, acc, rtol=1e-9, atol=1e-12)   # untouched after generation 5
        structs.append(np.array(model.structure))
        if g == 4:
            cpd5 = [np.array(model.parameters[v]["cpd"]) for v in range(N_VARS)]
        if g == 5:
            assert any(cpd5[v].shape != np.array(model.parameters[v]["cpd"]).shape
                       or not np.allclose(cpd5[v], model.parameters[v]["cpd"]) for v in range(N_VARS))   # CPDs re-learned
    assert len(calls) == 5                                                 # no bivariate probabilities from generation 6 on
    for g in range(5, 9):
        assert np.array_equal(structs[g], structs[4])                      # structure of generation 5 kept
    assert not all(np.array_equal(structs[g], structs[0]) for g in range(1, 5))   # and it did change before


def test_accum_flag_is_equivalent_to_the_existing_accumbp_mode():
    a = LearnScaffoldAdaptive(k=8, mode="direct", accum_alpha=0.8)
    b = LearnScaffoldAdaptive(k=8, mode="accumbp", ema_alpha=0.8)
    for g in range(4):
        data, w = _pop(g)
        a.learn(g, N_VARS, CARD, data, np.zeros((len(data), 1)), p=w)
        b.learn(g, N_VARS, CARD, data, np.zeros((len(data), 1)), p=w)
        np.testing.assert_allclose(a._bp_global, b._bp_global)


def test_defaults_do_not_accumulate_or_freeze():
    lr = LearnScaffoldAdaptive(k=8, mode="direct")
    s = []
    for g in range(7):
        data, w = _pop(g)
        s.append(np.array(lr.learn(g, N_VARS, CARD, data, np.zeros((len(data), 1)), p=w).structure))
    assert lr._bp_global is None
    assert not all(np.array_equal(s[6], x) for x in s[:6])


@pytest.mark.parametrize("learner", ["scr_rand_ktree", "scr_gtest_graph", "scr_apmargin_ktree", "direct", "sparse_gtest"])
@pytest.mark.parametrize("sel", ["1", "0.5"])
def test_pipeline_budget_full_fraction_and_freeze(learner, sel):
    n, pop = 30, 100
    tag = (f"jts-L.{learner}-S.hyb-K.1-M.worst-R.por-W.boltz1.5-RHO.0.5-SEL.{sel}-INIT.arch-KM.pow-FA.worst-ACC.0.8-FIX.5")
    alg = build_jts(tag, n, trap5, pop, cap_evals=11 * pop, seed=2)
    alg.run(verbose=False)
    assert alg._eda.n_evaluations == 11 * pop                              # seeding + 10 generations, MPC included
    full = [t["n_full"] for t in alg.bridge.trace if t.get("n_full")]
    assert full and all(f == 50 for f in full)                             # 50% full rows
    reused = [bool(r["reused"]) for r in alg.bridge.learn_trace]
    assert reused[:5] == [False] * 5 and all(reused[5:])                   # structure learned 5 times, then fixed


def test_launcher_e11_e12():
    spec = importlib.util.spec_from_file_location(
        "acc_launcher", os.path.join(os.path.dirname(__file__), "..", "slurm", "launch_pbo_jts_accum_experiments.py"))
    old = sys.argv
    sys.argv = ["x"]
    try:
        A = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(A)
        a = A.L.parse_args()
        counts = {}
        tags = set()
        for e in ("E11", "E12"):
            a.exp = e
            jobs, out = A.L.build_jobs(a)
            counts[e] = len(jobs)
            tags |= {j["tag"] for j in jobs}
    finally:
        sys.argv = old
    assert counts == {"E11": 4200, "E12": 510}
    for t in tags:
        c = parse_tag(t)
        assert c.acc == 0.8 and c.fix_at == 5 and "_fb" not in c.learner
        assert c.rho in (0.5, 0.0, 0.05, 0.2)
