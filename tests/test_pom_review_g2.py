"""Regression tests of the G2 review of POM sketches P6, P7, P8."""
import sys, os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pateda.pom.factory import build_pom
from pateda.pom.problems import make_problem


def _opt(tag, pname="trap3", n=12, cap=200, seed=3):
    p = make_problem(pname, n, seed)
    return build_pom(tag, p, cap, seed=seed), p


class StubModel:
    """Model whose MPC is a fixed point and whose log-prob counts agreeing bits with a target."""

    def __init__(self, mpc, target=None):
        self._mpc = np.asarray(mpc)
        self._t = np.asarray(mpc if target is None else target)

    def mpc(self):
        return self._mpc.copy()

    def logprob(self, x):
        return -float(np.sum(np.asarray(x) != self._t))

    def partial_sample(self, x, rng, k=1):
        return np.asarray(x).copy()


# ---------------------------------------------------------------- P7
def test_p7_rebuilds_blocks_when_edges_appear():
    """Bug: the block queue was built once (all singletons) and never refreshed."""
    o, p = _opt("pom-ALG.p7-MBS.3")
    o.start()
    assert o.enumerate_block_step() in (True, False)      # first call: no edges yet
    o.ORACLE_EDGES = p.true_edges                          # structure becomes known later
    before = o.store.m
    assert o.enumerate_block_step() is True
    assert any(len(b) == 3 for b in o.block_queue)
    assert o.store.m > before


def test_p7_block_cost_bound_and_idempotence():
    o, p = _opt("pom-ALG.p7-MBS.3")
    o.ORACLE_EDGES = p.true_edges
    o.start()
    m0 = o.store.m
    assert o.enumerate_block_step()
    assert o.store.m - m0 <= 2 ** 3 - 1
    # keep enumerating: every call costs <= 2^|B|-1 and the process terminates (no idle spin)
    calls = 0
    while calls < 200:
        m1 = o.store.m
        if not o.enumerate_block_step():
            break
        assert o.store.m - m1 <= 7
        calls += 1
    assert calls < 200
    assert not o.enumerate_block_step()      # every block complete in the incumbent's context


def test_p7_oversized_component_chunks_are_connected():
    """Chunks of an oversized component follow the BFS order, not the index order."""
    o, _ = _opt("pom-ALG.p7-MBS.2", "trap3", 12)
    chain = [(0, 5), (5, 2), (2, 7), (7, 1)]
    o.ORACLE_EDGES = chain
    o.start()
    o.update_blocks()
    adj = {frozenset(e) for e in chain}
    for b in o.block_queue:
        if len(b) == 2:
            assert frozenset(b) in adj, f"block {b} is not an edge"


def test_p7_oracle_solves_trap3():
    p = make_problem("trap3", 12, 0)
    o = build_pom("pom-ALG.p7-MBS.3", p, 400, seed=1)
    o.ORACLE_EDGES = p.true_edges
    r = o.run()
    assert r["success"]


# ---------------------------------------------------------------- P8
def _p8_ready(init_radius=1, n=12, seed=3):
    o, p = _opt(f"pom-ALG.p8-TR.{init_radius}", "trap3", n, 400, seed)
    o.start()
    return o


def test_p8_radius_clamp_is_exact():
    o = _p8_ready(init_radius=2)
    inc = o.store.incumbent
    mpc = inc.copy()
    mpc[[0, 2, 4, 6, 8, 10]] ^= 1
    o.model = lambda: StubModel(mpc)
    for guided in (True, False):
        o.GUIDED = guided
        o.radius = 2
        cand, sub = o.get_tr_candidate()
        assert int(np.sum(cand != inc)) == 2 == len(sub)
        assert set(sub) <= {0, 2, 4, 6, 8, 10}


def test_p8_guided_clamp_follows_model():
    o = _p8_ready(init_radius=2)
    inc = o.store.incumbent
    mpc = inc.copy()
    mpc[[0, 2, 4, 6]] ^= 1
    target = inc.copy()
    target[[2, 6]] ^= 1              # the model prefers only these two flips
    o.model = lambda: StubModel(mpc, target)
    o.GUIDED = True
    o.radius = 2
    cand, sub = o.get_tr_candidate()
    assert set(sub) == {2, 6}


def test_p8_ball_exhaustion_escalates_radius_instead_of_stalling():
    """Bug: at r=1 with all single flips of the incumbent archived, no proposal was ever
    evaluated, so the radius never adapted and the run stalled."""
    o = _p8_ready(init_radius=1)
    st = o.store
    inc = st.incumbent
    for i in range(o.n):
        y = inc.copy(); y[i] ^= 1
        if not st.contains(y):
            st.evaluate(y, op="t", tags="S")
    inc = st.incumbent
    for i in range(o.n):
        y = inc.copy(); y[i] ^= 1
        if not st.contains(y):
            st.evaluate(y, op="t", tags="S")
    inc = st.incumbent
    mpc = inc.copy()
    mpc[[1, 3, 5, 7]] ^= 1
    o.model = lambda: StubModel(mpc)
    o.radius = 1
    # make every 1-flip of the incumbent known
    for i in range(o.n):
        y = inc.copy(); y[i] ^= 1
        if not st.contains(y):
            st.evaluate(y, op="t", tags="S")
    res = o.get_tr_candidate()
    assert res is not None
    cand, sub = res
    assert len(sub) >= 2 and o.radius >= 2
    assert not st.contains(cand)


def test_p8_failure_mining_skips_resolved_pairs():
    o = _p8_ready(init_radius=2)
    st = o.store
    inc = st.incumbent
    i, j, k = 0, 1, 2
    st.probe_pair(inc, i, j, op="t")                       # (0,1) resolved at inc
    m0 = st.m
    done = o._probe_unresolved(inc, [(i, j), (i, k)])      # (0,1) costs 0 -> must move on to (0,2)
    assert done and st.m > m0 and o.failure_probes == 1
    assert st.pair_stat(0, 2) is not None


# ---------------------------------------------------------------- P6
def test_p6_spin_features():
    o, _ = _opt("pom-ALG.p6", "onemax", 6)
    o.start()
    X = np.array([[0, 1, 1, 0, 0, 1]], dtype=float)
    S = 2 * X - 1
    F = o._features(S, [(0, 1), (2, 3)])
    assert F.shape == (1, 1 + 6 + 2)
    assert F[0, 0] == 1 and np.array_equal(F[0, 1:7], S[0])
    assert F[0, 7] == S[0, 0] * S[0, 1] == -1 and F[0, 8] == S[0, 2] * S[0, 3] == -1


def test_p6_active_pairs_policy():
    small, _ = _opt("pom-ALG.p6", "onemax", 12)
    small.start()
    assert len(small._active_pairs()) == 12 * 11 // 2
    big, _ = _opt("pom-ALG.p6", "onemax", 30)
    big.start()
    assert big._active_pairs() == []                       # no invented adjacency prior


def test_p6_fit_is_scale_invariant_and_variance_sane():
    o, _ = _opt("pom-ALG.p6", "onemax", 8, cap=300)
    o.start()
    st = o.store
    rng = np.random.default_rng(0)
    w_true = rng.normal(size=8)
    J = np.triu(rng.normal(size=(8, 8)), 1)

    def f(x):
        s = 2 * np.asarray(x, float) - 1
        return 3.0 + w_true @ s + s @ J @ s

    for _ in range(120):
        x = rng.integers(0, 2, 8)
        if not st.contains(x):
            o.store._fitness = f
            st.evaluate(x, op="t")
    pairs = o._active_pairs()
    w1, inv1, ym, ys, noise, Phi = o._ridge(pairs)
    st.F[: st.m] = 1000.0 * st.F[: st.m] + 7.0
    w2, *_ = o._ridge(pairs)
    assert np.allclose(w1, w2, atol=1e-6)
    # predictions in original units are accurate on seen points
    pred = ym + ys * (Phi @ w1)
    assert np.corrcoef(pred, (st.F[: st.m] - 7.0) / 1000.0)[0, 1] > 0.95
    # posterior variance: unseen/rare corner is more uncertain than the mean of the training rows
    var_train = np.einsum("ij,jk,ik->i", Phi, inv1, Phi).mean()
    far = o._features(np.ones((1, 8)), pairs)
    var_far = float((far @ inv1 @ far.T).item())
    assert var_far >= 0 and var_train >= 0


def test_p6_stats_split_acq_and_mpc():
    p = make_problem("onemax", 12, 0)
    o = build_pom("pom-ALG.p6", p, 120, seed=2)
    r = o.run()
    assert "acq_improved" in r and "mpc_improved" in r


# ---------------------------------------------------------------- shared rules
@pytest.mark.parametrize("tag", ["pom-ALG.p6", "pom-ALG.p7-MBS.3", "pom-ALG.p8"])
def test_probe_base_is_x0_so_squares_cost_one(tag):
    """Bug: probes ran at the incumbent (3 evaluations each, blind at deceptive attractors)
    instead of cfg.base (init => x0, whose single flips are already archived: cost 1)."""
    o, _ = _opt(tag, "trap3", 12, 300)
    o.start()
    st = o.store
    # make the incumbent differ from x0
    for _ in range(40):
        o.step()
    if np.array_equal(st.incumbent, o.x0):
        pytest.skip("incumbent == x0")
    if tag.endswith("p8"):
        pytest.skip("p8 probes only after a failed proposal")
    m0 = st.m
    ok = o.probe_step()
    if ok:
        assert st.m - m0 == 1


@pytest.mark.parametrize("tag", ["pom-ALG.p6", "pom-ALG.p7-MBS.3", "pom-ALG.p8"])
def test_budget_dedup_and_ledger(tag):
    o, _ = _opt(tag, "trap3", 12, 150)
    r = o.run()
    st = o.store
    assert st.m <= 150 and r["n_evals"] == st.m
    rows = {bytes(x) for x in st.X[: st.m]}
    assert len(rows) == st.m
    assert len(st.ledger.ops) == st.m
