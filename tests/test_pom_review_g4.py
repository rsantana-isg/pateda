"""Regression tests for the G4 review of P12 (count-profile scan) and P13 (frontier agent)."""
import math

import numpy as np
import pytest

from pateda.pom import build_pom, make_problem
from pateda.pom.problems import Problem

ioh = pytest.importorskip("ioh")


def _profile_problem(n, g, centre, name="profile"):
    centre = np.asarray(centre, dtype=int)

    def f(x):
        return float(g(int(np.sum(np.asarray(x) != centre))))

    opt = max(g(d) for d in range(n + 1))
    return Problem(name, n, f, float(opt), set(), None)


def _lo_problem(n, centre, active=None, scale=1.0, offset=0.0, name="lo"):
    centre = np.asarray(centre, dtype=int)
    idx = list(range(n)) if active is None else list(active)

    def f(x):
        x = np.asarray(x)
        c = 0
        for i in idx:
            if x[i] == centre[i]:
                c += 1
            else:
                break
        return scale * c + offset

    return Problem(name, n, f, scale * len(idx) + offset, set(), None)


def _no_double_evaluation(o):
    st = o.store
    keys = {st.key(st.X[i]) for i in range(st.m)}
    assert len(keys) == st.m
    assert len(st.ledger.ops) == st.m
    assert st.m <= st.cap


# ----------------------------------------------------------------------------- P12
@pytest.mark.parametrize("fid", [1, 8, 9, 10])
@pytest.mark.parametrize("inst", [1, 2, 3])
def test_p12_real_pbo_within_3n(fid, inst):
    n = 24
    name = f"pbo{fid}" + (f"i{inst}" if inst > 1 else "")
    for seed in (1, 2, 3):
        p = make_problem(name, n, seed)
        o = build_pom("pom-ALG.p12", p, 6 * n, seed)
        r = o.run()
        assert r["success"], (name, seed)
        assert r["first_hit"] <= 3 * n, (name, seed, r["first_hit"])
        assert r["completed_profile"] is True or r["success"]
        _no_double_evaluation(o)


def test_p12_scans_wrong_bits_first():
    # g strictly decreasing in the distance: the class with the larger single-flip effect is scanned first, so the
    # optimum is hit after n + 1 + d0 evaluations (the old code scanned the opposite class first and never hit it)
    n = 20
    s = np.zeros(n, dtype=int)
    p = _profile_problem(n, lambda d: -d, s)
    for seed in range(5):
        o = build_pom("pom-ALG.p12", p, 4 * n, seed)
        r = o.run()
        assert r["success"]
        d0 = int(np.sum(o.x0 != s))
        assert r["first_hit"] <= n + 1 + d0 + 1
        assert o.hypothesis_ok


def test_p12_rugged_profile_needs_second_path():
    # hidden centre away from 0, profile with a deceptive slope at the baseline: both orders must be available
    n = 21
    rng = np.random.default_rng(0)
    s = rng.integers(0, 2, n)
    g = lambda d: [7, 0, 3, 9, 1, 2, 8, 4, 6, 5, 2, 1, 0, 3, 2, 1, 5, 2, 1, 0, 2, 3][d] + (10 if d == 0 else 0)
    p = _profile_problem(n, g, s)
    for seed in range(8):
        o = build_pom("pom-ALG.p12", p, 4 * n, seed)
        r = o.run()
        assert r["success"], seed
        assert r["first_hit"] <= 3 * n
        _no_double_evaluation(o)


def test_p12_partition_helper():
    p = _profile_problem(10, lambda d: -d, np.zeros(10, dtype=int))
    o = build_pom("pom-ALG.p12", p, 100, 1)
    o.start()
    assert o._partition_variables(np.zeros(10)) is False
    delta = np.array([1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0])
    assert o._partition_variables(delta) is True
    assert all(delta[i] == 1.0 for i in o.C1) and all(delta[i] == -1.0 for i in o.C2)
    assert o.hypothesis_ok
    delta[0] = 0.3  # a third effect value: the g(distance) hypothesis is violated
    o._partition_variables(delta)
    assert not o.hypothesis_ok


def test_p12_redraws_neutral_baseline():
    # constant around the baseline: single class -> new baseline instead of an arbitrary split
    n = 16
    s = np.zeros(n, dtype=int)

    def g(d):
        return 5.0 if d in (6, 7, 8, 9, 10) else float(-d)

    p = _profile_problem(n, g, s)
    for seed in range(6):
        o = build_pom("pom-ALG.p12", p, 6 * n, seed)
        r = o.run()
        assert r["success"], seed
        _no_double_evaluation(o)


def test_p12_refutes_non_profile_function():
    n = 12
    w = np.arange(1, n + 1)
    p = Problem("weighted", n, lambda x: float(np.dot(w, x)), float(w.sum()), set(), None)
    o = build_pom("pom-ALG.p12", p, 10 * n, 3)
    r = o.run()
    assert r["n_evals"] <= 10 * n
    assert o.hypothesis_ok is False
    _no_double_evaluation(o)


# ----------------------------------------------------------------------------- P13
@pytest.mark.parametrize("fid", [2, 11, 12])
@pytest.mark.parametrize("inst", [1, 2, 3])
def test_p13_real_pbo_prefix_family(fid, inst):
    n = 32
    name = f"pbo{fid}" + (f"i{inst}" if inst > 1 else "")
    for seed in (1, 2, 3):
        p = make_problem(name, n, seed)
        o = build_pom("pom-ALG.p13", p, 8 * n, seed)
        r = o.run()
        assert r["success"], (name, seed)
        assert r["first_hit"] <= 2 * n * math.log2(n), (name, seed, r["first_hit"])
        assert o.hypothesis_ok or r["success"]
        _no_double_evaluation(o)


@pytest.mark.parametrize("fid", [16, 17])
@pytest.mark.parametrize("inst", [1, 2, 3])
def test_p13_non_monotone_ruggedness_equality_mode(fid, inst):
    # f16/f17 remap the LeadingOnes value non-monotonically: sign mode is contradicted, equality mode must take over
    n = 32
    name = f"pbo{fid}" + (f"i{inst}" if inst > 1 else "")
    for seed in (1, 2, 3):
        p = make_problem(name, n, seed)
        o = build_pom("pom-ALG.p13", p, 10 * n, seed)
        r = o.run()
        assert r["success"], (name, seed)
        assert r["first_hit"] <= 6 * n, (name, seed, r["first_hit"])
        assert o.mode == "eq" and o.mode_switches == 1
        _no_double_evaluation(o)


def test_p13_equality_mode_toy_remap_with_dummies():
    n = 30
    rng = np.random.default_rng(11)
    s = rng.integers(0, 2, n)
    active = sorted(rng.choice(n, 20, replace=False).tolist())
    perm = rng.permutation(len(active) + 1)  # arbitrary injective value remap
    base = _lo_problem(n, s, active)
    p = Problem("lo_remap", n, lambda x: float(perm[int(base.fitness(x))]), float(perm[len(active)]), set(), None)
    for seed in range(5):
        o = build_pom("pom-ALG.p13", p, 20 * n, seed)
        r = o.run()
        assert r["success"], seed
        assert r["first_hit"] <= 12 * n
        _no_double_evaluation(o)


def test_p13_hidden_centre_and_dummies_toy():
    # bits must be flipped to a hidden target (not "set to 1"), 40% dummies, affine rescaled fitness
    n = 40
    rng = np.random.default_rng(5)
    s = rng.integers(0, 2, n)
    active = sorted(rng.choice(n, 24, replace=False).tolist())
    p = _lo_problem(n, s, active, scale=3.7, offset=-11.0)
    for seed in range(5):
        o = build_pom("pom-ALG.p13", p, 8 * n, seed)
        r = o.run()
        assert r["success"], seed
        assert r["first_hit"] <= 2 * len(active) * math.log2(n) + n
        _no_double_evaluation(o)


def test_p13_cost_scales_n_log_n():
    hits = {}
    for n in (32, 128):
        v = []
        for seed in range(4):
            rng = np.random.default_rng(seed)
            p = _lo_problem(n, rng.integers(0, 2, n))
            o = build_pom("pom-ALG.p13", p, 10 * n, seed)
            r = o.run()
            assert r["success"]
            v.append(r["first_hit"])
        hits[n] = float(np.median(v))
    # n log n scaling: ratio 128*7 / 32*5 = 5.6; a quadratic algorithm would give 16
    assert hits[128] / hits[32] < 8.0


def test_p13_refutes_on_other_function_without_error():
    n = 20
    p = make_problem("onemax", n, 1)
    o = build_pom("pom-ALG.p13", p, 6 * n, 2)
    r = o.run()
    assert r["n_evals"] <= 6 * n
    _no_double_evaluation(o)


@pytest.mark.parametrize("fid", [14, 15])
def test_p13_epistasis_and_plateau_layers_are_refuted_not_looped(fid):
    # documented limitation: LO + epistasis (f14) / plateau ruggedness (f15) break both group-testing modes; the agent
    # must flag the hypothesis as refuted, degrade to single flips and respect the cap
    n = 32
    p = make_problem(f"pbo{fid}", n, 1)
    o = build_pom("pom-ALG.p13", p, 5 * n, 1)
    r = o.run()
    assert o.hypothesis_ok is False
    assert r["n_evals"] <= 5 * n
    _no_double_evaluation(o)
