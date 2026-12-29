"""Screening / model-learning factorial on top of rtr+hyb50w (launcher E15)."""
import importlib.util
import os
import subprocess
import sys

import numpy as np
import pytest

from pateda.algorithms.jts import build_jts, parse_tag
from pateda.replacement.niching import RestrictedTournamentReplacement
from pateda.seeding import LocalSearchArchiveInit, RandomInit

_HERE = os.path.dirname(__file__)
_LAUNCHER = os.path.join(_HERE, "..", "slurm", "launch_pbo_s2_screening_experiments.py")
_S1_LAUNCHER = os.path.join(_HERE, "..", "slurm", "launch_pbo_s1_variants_experiments.py")
_ENV = ("S2_LEARNERS", "S2_INCLUDE_ANCHOR", "S2_INIT", "S2_ACC", "S2_BLOCKS")


def _load(path, name, env=None):
    old_env = {k: os.environ.get(k) for k in _ENV}
    for k in _ENV:
        os.environ.pop(k, None)
    os.environ.update(env or {})
    old_argv = sys.argv
    sys.argv = ["x"]
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        A = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(A)
        return A
    finally:
        sys.argv = old_argv
        for k, v in old_env.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def _jobs(env=None):
    old_env = {k: os.environ.get(k) for k in _ENV}
    for k in _ENV:
        os.environ.pop(k, None)
    os.environ.update(env or {})
    old_argv = sys.argv
    sys.argv = ["x"]
    try:
        spec = importlib.util.spec_from_file_location("s2_jobs", _LAUNCHER)
        A = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(A)
        a = A.L.parse_args()
        a.exp = "E15"
        jobs, out = A.L.build_jobs(a)
        return A, jobs
    finally:
        sys.argv = old_argv
        for k, v in old_env.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def trap5(x):
    u = np.asarray(x).reshape(-1, 5).sum(axis=1)
    return float(np.where(u == 5, 5, 4 - u).sum())


@pytest.fixture(scope="module")
def default():
    return _jobs()


def test_default_is_core_plus_controls_4800_jobs(default):
    A, jobs = default
    assert len(jobs) == 4800
    assert len({j["tag"] for j in jobs}) == 32
    assert {j["fid"] for j in jobs} == set(range(1, 26)) and {j["dim"] for j in jobs} == {16, 64, 100}
    assert {j["pop"] // j["dim"] for j in jobs} == {10, 50} and {j["seed"] for j in jobs} == {1}
    assert all(j["cap"] == 101 * j["pop"] for j in jobs)
    assert len({(j["tag"], j["fid"], j["dim"], j["pop"]) for j in jobs}) == 4800


@pytest.mark.parametrize("env, n_jobs, n_cfg", [({"S2_LEARNERS": "core"}, 3600, 24), ({"S2_LEARNERS": "comprehensive"}, 8400, 56),
                                                ({"S2_INCLUDE_ANCHOR": "1"}, 5400, 36), ({"S2_BLOCKS": "1,6"}, 9600, 32),
                                                ({"S2_INIT": "rand", "S2_ACC": "none"}, 1200, 8)])
def test_learner_sets_and_options(env, n_jobs, n_cfg):
    A, jobs = _jobs(env)
    assert len(jobs) == n_jobs and len({j["tag"] for j in jobs}) == n_cfg


def test_bad_options_are_rejected():
    for env in ({"S2_LEARNERS": "nope"}, {"S2_INIT": "rand,zzz"}, {"S2_ACC": "maybe"}):
        with pytest.raises(SystemExit):
            _jobs(env)


def test_only_learner_init_and_probabilities_vary(default):
    A, jobs = default
    cfgs = [parse_tag(t) for t in {j["tag"] for j in jobs}]
    fixed = dict(replacement="rts", sampler="hyb", rho=0.5, full_at="worst", weighting="prop", sel=0.5, mpc="single", align=0,
                 k_blocks="1", kmode="fixed", ties=0, cs="inv", forbid=1, tw_k=8, fix_at=0, rho_sched="fixed")
    for c in cfgs:
        for k, v in fixed.items():
            assert getattr(c, k) == v, (k, getattr(c, k))
        assert "_fb" not in c.learner and c.learner != "probe_mpc"
        assert c.init in ("rand", "arch") and c.acc in (0.0, 0.8)
    learners = {c.learner for c in cfgs}
    assert learners == set(A.LEARNER_SETS["core_controls"])
    for l in learners:                                     # every learner appears with all four init x probabilities cells
        assert {(c.init, c.acc) for c in cfgs if c.learner == l} == {("rand", 0.0), ("rand", 0.8), ("arch", 0.0), ("arch", 0.8)}


def test_anchor_tags_are_exactly_the_s1_study_tags():
    A, _ = _jobs({"S2_INCLUDE_ANCHOR": "1"})
    S1 = _load(_S1_LAUNCHER, "s1_for_s2")
    expect = {"rand": {"none": "rtr+hyb50w", "acc": "rtr+hyb50w+acc"}, "arch": {"none": "rtr+hyb50w+arch", "acc": "rtr+hyb50w+arch+acc"}}
    for init in ("rand", "arch"):
        for prob in ("none", "acc"):
            assert A.config_tag("probe_mpc", init, prob) == S1.variant_tag(expect[init][prob])    # reusable as they are


@pytest.mark.parametrize("learner, screening, form", [("scr_rand_graph", "random", "graph"), ("scr_gtest_ktree", "gtest", "ktree"),
                                                      ("scr_minlink_ktree", "minlink", "ktree"), ("scr_apknn_graph", "ap_knn", "graph"),
                                                      ("direct", None, None), ("sparse_gtest", None, None)])
@pytest.mark.parametrize("init, prob", [("rand", "none"), ("arch", "acc")])
def test_components_of_a_configuration(default, learner, screening, form, init, prob):
    A, _ = default
    alg = build_jts(A.config_tag(learner, init, prob), 30, trap5, 100, cap_evals=500, seed=1)
    c = alg._eda.components
    assert isinstance(c.replacement.inner, RestrictedTournamentReplacement) and c.replacement.inner.window_size == 5
    assert c.sampling.base.full_at == "worst" and c.selection.ratio == 0.5 and alg._eda.selection_weighting == "proportional"
    assert isinstance(c.seeding, LocalSearchArchiveInit if init == "arch" else RandomInit)
    lr = c.learning
    assert lr.accum_alpha == (0.8 if prob == "acc" else 0.0) and lr.fix_after == 0
    assert lr.screening == screening
    if screening:
        assert lr.screen_form == form and lr.mode == "direct"
    assert "mpc_feedback" not in lr.mode


def test_all_56_comprehensive_configurations_build_and_respect_the_cap():
    A, jobs = _jobs({"S2_LEARNERS": "comprehensive"})
    tags = sorted({j["tag"] for j in jobs})
    assert len(tags) == 56
    n, pop, gens = 20, 60, 4
    for t in tags:
        alg = build_jts(t, n, trap5, pop, cap_evals=gens * pop, seed=1)
        alg.run(verbose=False)
        assert gens * pop - pop < alg._eda.n_evaluations <= gens * pop, t


def test_script_prints_4800_sbatch_lines_into_its_own_output_root():
    env = {k: v for k, v in os.environ.items() if k not in _ENV}
    r = subprocess.run([sys.executable, _LAUNCHER, "--no-skip-existing"], capture_output=True, text=True, env=env, timeout=300)
    lines = [l for l in r.stdout.splitlines() if l.startswith("sbatch")]
    assert r.returncode == 0 and len(lines) == 4800
    assert all(l.split()[-1] == os.path.join("results", "pbo_jts_s2_screening") for l in lines)
    assert all("slurm/slurm_pbo_jts.sh" in l for l in lines)
    seed, n_runs, tag, fid, dim, pop, cap, inst, out = lines[0].split()[4:]
    assert (seed, n_runs, inst) == ("1", "5", "1") and int(cap) == 101 * int(pop)
