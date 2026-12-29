"""Regression tests of the G1 review (POM sketches P2-P5)."""
import numpy as np
import pytest

from pateda.pom.factory import build_pom
from pateda.pom.model import POMModel
from pateda.pom.p2 import P2
from pateda.pom.problems import Problem

PAIRS = [(3, 17), (5, 6), (20, 30)]


def _xor_pairs_problem(n=32):
    def f(x):
        x = np.asarray(x)
        return float(x.sum() + sum(7 * (x[a] ^ x[b]) for a, b in PAIRS))
    return Problem("xorpairs", n, f, 1e9, set(PAIRS))


@pytest.mark.parametrize("seed", range(4))
def test_p3_bisection_localizes_every_partner(seed):
    """Groups of <=3 used to probe only their first member: partners were silently lost."""
    o = build_pom("pom-ALG.p3", _xor_pairs_problem(), 3000, seed)
    o.start()
    assert len(o.bisection_queue) == len(PAIRS)
    m0 = o.store.m
    guard = 0
    while o.bisection_queue and guard < 500:
        o.bisect_step()
        guard += 1
    found = {(i, j) for i, j, _ in o.store.edges()}
    assert found == set(PAIRS)
    assert o.store.m - m0 <= 40          # O(m log n), not O(n^2)


def test_p3_no_duplicate_evaluations():
    p = _xor_pairs_problem()
    o = build_pom("pom-ALG.p3", p, 400, 1)
    r = o.run()
    st = o.store
    keys = {st.key(st.X[i]) for i in range(st.m)}
    assert len(keys) == st.m == r["n_evals"] <= 400


def test_p4_additive_gain_sign_follows_incumbent():
    """With no edges the predicted gain is the star delta, whose sign reverses on bits that
    the incumbent has already flipped with respect to x0."""
    rng = np.random.default_rng(0)
    w = rng.uniform(1.0, 2.0, 24)

    def f(x):
        return float(np.dot(w, x))
    p = Problem("additive", 24, f, float(w.sum()))
    o = build_pom("pom-ALG.p4", p, 200, 5)
    o.start()
    for _ in range(4):
        o.step()
    inc, x0, st = o.store.incumbent, o.x0, o.store
    assert (inc != x0).sum() >= 2
    unseen = [i for i in range(24) if not st.contains(np.where(np.arange(24) == i, 1 - inc, inc))]
    assert unseen
    true_gain = {i: w[i] * (1 - 2 * inc[i]) for i in unseen}
    order = [int(i) for i in o.predicted_neighbour_order() if int(i) in unseen]
    assert true_gain[order[0]] == max(true_gain.values())


def test_p4_deceptive_pairs_are_enumerated_beyond_adjacent_ones():
    """After MPC leaps are exhausted the pair probe must keep producing unseen points."""
    p = Problem("flat", 6, lambda x: 0.0, 1.0)
    o = build_pom("pom-ALG.p4", p, 40, 2)
    r = o.run()
    assert r["n_evals"] == 40
    assert r["deceptive_probes"] >= 6


def test_p2_ucb_model_is_exploratory_and_normalized():
    X = np.array([[0], [0], [0], [0], [1], [1], [1], [1], [1]])
    m = POMModel.fit(1, [], X, np.ones(len(X)), 6, 1.0)
    p0 = {}
    for c in (0.0, 1.0, 5.0):
        u = P2._ucb_model(m, c)
        t = np.asarray(u.fdm.parameters[0])
        np.testing.assert_allclose(t.sum(axis=1), 1.0)
        p0[c] = t[0, 0]
    base = m.counts[0] / m.counts[0].sum(axis=1, keepdims=True)
    assert p0[0.0] == pytest.approx(base[0, 0])
    assert p0[1.0] > p0[0.0]              # rarer state (x=0) gains probability
    assert p0[5.0] > p0[1.0]
    assert P2._ucb_model(m, 5.0).mpc()[0] == 0 and m.mpc()[0] == 1


def test_p2_ucb_run_respects_budget():
    p = _xor_pairs_problem()
    o = build_pom("pom-ALG.p2-BM.ucb", p, 150, 3)
    r = o.run()
    assert r["n_evals"] <= 150 and r["ucb_evals"] > 0
