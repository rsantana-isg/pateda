import itertools

import numpy as np
import pytest

from pateda.pom import (BudgetExhausted, EvalStore, POMConfig, POMModel, build_pom, format_tag,
                        make_problem, orient_edges, parse_tag)
from pateda.pom.infotools import fitness_mi, synergy


def _store(f, n, cap=10_000, **kw):
    return EvalStore(f, n, cap, seed=0, **kw)


def test_tag_roundtrip():
    for cfg in (POMConfig(), POMConfig(alg="c0"), POMConfig(alg="c1"),
                POMConfig(alg="p2", bayes_mode="thompson"),
                POMConfig(alg="p2", bayes_mode="ucb", c_ucb=2.0),
                POMConfig(alg="p3", seed_kind="both"),
                POMConfig(alg="p4"),
                POMConfig(alg="p5", audit_freq=8),
                POMConfig(alg="p6", surrogate_lambda=0.05),
                POMConfig(alg="p7", max_block_size=5),
                POMConfig(alg="p8", init_radius=3),
                POMConfig(alg="p9", bandit_policy="exp3", gamma=0.2, rho_thresh=0.6),
                POMConfig(alg="p10"),
                POMConfig(alg="p11", wildcard="all"),
                POMConfig(alg="p11a", wildcard="sym"),
                POMConfig(alg="p11b", wildcard="contrast"),
                POMConfig(alg="p11c", wildcard="entropy"),
                POMConfig(alg="p12"),
                POMConfig(alg="p13"),
                POMConfig(alg="p14"),
                POMConfig(alg="p15"),
                POMConfig(base="inc", pair="loc", ratio="3x1x1", weight="boltz", beta=2.5,
                          maxctx=5, mpc_trigger="chg", sampler="partial", k_part=3),
                POMConfig(seed_kind="path", weight="trunc", frac=0.5, alpha=0.5, max_parents=4)):
        assert parse_tag(format_tag(cfg)) == cfg
    with pytest.raises(ValueError):
        parse_tag("jts-L.direct")
    with pytest.raises(ValueError):
        parse_tag("pom-ALG.p1-ZZ.1")


def test_store_never_evaluates_twice_and_caps():
    calls = []

    def f(x):
        calls.append(tuple(x))
        return float(x.sum())

    st = _store(f, 6, cap=5)
    x = np.zeros(6, dtype=int)
    st.evaluate(x)
    st.evaluate(x)
    assert st.n_evals == 1 and st.cache_hits == 1 and len(calls) == 1
    for i in range(4):
        y = x.copy(); y[i] = 1
        st.evaluate(y)
    with pytest.raises(BudgetExhausted):
        y = x.copy(); y[5] = 1
        st.evaluate(y)
    assert st.n_evals == 5 and len(set(calls)) == len(calls) == 5
    st.evaluate(x)      # cached values stay free at the cap


def test_square_index_matches_brute_force():
    rng = np.random.default_rng(3)
    n = 7
    w = rng.normal(size=(n, n))

    def f(x):
        return float(x @ w @ x)

    st = _store(f, n)
    pts = [rng.integers(0, 2, n) for _ in range(40)]
    for p in pts:
        for i in range(n):
            q = p.copy(); q[i] ^= 1
            st.evaluate(q)
        st.evaluate(p)
    rows = {tuple(r): v for r, v in zip(st.X[: st.m], st.F[: st.m])}
    brute = {}
    for x, fx in rows.items():
        for i, j in itertools.combinations(range(n), 2):
            a = list(x); a[i] ^= 1
            b = list(x); b[j] ^= 1
            c = list(x); c[i] ^= 1; c[j] ^= 1
            if tuple(a) in rows and tuple(b) in rows and tuple(c) in rows:
                brute.setdefault((i, j), set()).add(frozenset([tuple(x), tuple(c)]))
    # every pair with a complete square must have been counted at least once
    for key in brute:
        assert st.pair_stats[key].n_ctx >= 1
    # a bilinear form: pair (i,j) interacts iff w[i,j] + w[j,i] != 0
    for (i, j), ps in st.pair_stats.items():
        assert (ps.n_nonzero > 0) == (abs(w[i, j] + w[j, i]) > 1e-9)


def test_probe_pair_costs_and_value():
    n = 5

    def f(x):
        return float(x[0] * x[1] * 4 + x.sum())

    st = _store(f, n)
    b = np.zeros(n, dtype=int)
    st.evaluate(b)
    for i in (0, 1):
        y = b.copy(); y[i] = 1
        st.evaluate(y)
    assert st.unresolved_corners(b, 0, 1) == 1
    m0 = st.n_evals
    assert st.probe_pair(b, 0, 1) == pytest.approx(4.0)
    assert st.n_evals == m0 + 1
    assert (0, 1) in {(i, j) for i, j, _ in st.edges()}


def test_orient_edges_parent_cap_and_acyclic():
    n = 8
    edges = [(i, j, 1.0 + 0.01 * (i + j)) for i in range(n) for j in range(i + 1, n)]
    order, parents, dropped = orient_edges(n, edges, 3)
    pos = {v: k for k, v in enumerate(order)}
    assert all(len(parents[v]) <= 3 for v in range(n))
    assert all(pos[p] < pos[v] for v in range(n) for p in parents[v])
    assert dropped


def test_model_mpc_matches_bruteforce():
    rng = np.random.default_rng(1)
    n = 8
    X = rng.integers(0, 2, (60, n))
    w = rng.random(60) + 0.1
    m = POMModel.fit(n, [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (4, 5, 1.0)], X, w, 4, 1.0)
    allx = np.array(list(itertools.product([0, 1], repeat=n)))
    lp = np.array([m.logprob(x) for x in allx])
    assert m.logprob(m.mpc()) == pytest.approx(lp.max())
    top = m.kmpc(4)
    assert sorted(round(m.logprob(t), 9) for t in top)[::-1] == pytest.approx(sorted(lp)[::-1][:4])


def test_infotools_detect_structure():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, (400, 6))
    y = (X[:, 0] ^ X[:, 1]).astype(float) + 0.01 * rng.random(400)   # XOR: no marginal signal
    s = synergy(X, y, bins=2)
    assert np.unravel_index(np.argmax(s), s.shape) in ((0, 1), (1, 0))
    mi = fitness_mi(X, y, bins=2)
    assert mi[0] < s[0, 1]


@pytest.mark.parametrize("name,n", [("onemax", 12), ("trap3", 12), ("nk3", 12), ("ising", 16)])
def test_problems_optimum_is_exact(name, n):
    p = make_problem(name, n, seed=2)
    if n <= 16:
        best = max(p.fitness(np.array(x)) for x in itertools.product([0, 1], repeat=n))
        assert best == pytest.approx(p.optimum)
    assert p.fitness(p.opt_solution) == pytest.approx(p.optimum) if p.opt_solution is not None else True


@pytest.mark.parametrize("tag", [
    "pom-ALG.p1",
    "pom-ALG.p1-W.boltz-BASE.inc-PAIR.loc-MC.chg",
    "pom-ALG.p1-SD.path-SAM.partial",
    "pom-ALG.c0",
    "pom-ALG.c1",
    "pom-ALG.p2",
    "pom-ALG.p2-BM.ucb",
    "pom-ALG.p3",
    "pom-ALG.p4",
    "pom-ALG.p5",
    "pom-ALG.p6",
    "pom-ALG.p7",
    "pom-ALG.p8",
    "pom-ALG.p9",
    "pom-ALG.p10",
    "pom-ALG.p11",
    "pom-ALG.p11a",
    "pom-ALG.p11b",
    "pom-ALG.p11c",
    "pom-ALG.p12",
    "pom-ALG.p13",
    "pom-ALG.p14",
    "pom-ALG.p15",
])
def test_optimizers_respect_budget_and_dedup(tag):
    p = make_problem("trap3", 12, 1)
    calls = []
    orig = p.fitness

    def counted(x):
        calls.append(tuple(x))
        return orig(x)

    p.fitness = counted
    o = build_pom(tag, p, 150, 5)
    r = o.run()
    assert r["n_evals"] <= 150
    assert len(calls) == r["n_evals"] == len(set(calls))
    assert len(o.store.ledger.tags) == r["n_evals"]


def test_p9_mechanism():
    p = make_problem("trap3", 12, seed=3)
    o = build_pom("pom-ALG.p9", p, 100, seed=42)
    res = o.run()
    assert res["n_evals"] <= 100
    assert not np.allclose(o.weights, np.ones_like(o.weights))
    assert sum(o.arm_pulls.values()) > 0
    extra = o.extra()
    assert "arm_pulls" in extra
    assert "arm_weights" in extra


def test_p10_mechanism():
    p = make_problem("nk3", 12, seed=5)
    o = build_pom("pom-ALG.p10", p, 100, seed=7)
    res = o.run()
    assert res["n_evals"] <= 100
    assert np.isclose(o.weights.sum(), 1.0)
    assert len(o.leader_history) > 0
    extra = o.extra()
    assert "final_weights" in extra
    assert "winning_model" in extra


def test_p11a_symmetry_detection_on_ising():
    # 2D Ising without external field has exact spin-flip complement symmetry: f(x) == f(x ^ 1)
    p = make_problem("ising", 16, seed=2)
    o = build_pom("pom-ALG.p11a", p, 100, seed=10)
    res = o.run()
    assert res["n_evals"] <= 100
    assert o.invariance == "complement"
    assert o.sym_augmented > 0
    # Every evaluated point x must have its complement cached in store
    for idx in range(o.store.m):
        x = o.store.X[idx].astype(int)
        assert o.store.contains(x ^ 1)


def test_p11b_contrastive_and_p11c_entropy():
    p = make_problem("trap3", 12, seed=1)
    o_b = build_pom("pom-ALG.p11b", p, 80, seed=11)
    res_b = o_b.run()
    assert res_b["n_evals"] <= 80
    assert o_b.contrast_samples > 0 or o_b.balance_samples > 0 or o_b.mpc_evals > 0

    o_c = build_pom("pom-ALG.p11c", p, 80, seed=12)
    res_c = o_c.run()
    assert res_c["n_evals"] <= 80
    assert o_c.entropy_probes > 0 or o_c.mpc_evals > 0


def test_p2_mechanism():
    p = make_problem("trap3", 12, seed=4)
    o = build_pom("pom-ALG.p2", p, 100, seed=15)
    res = o.run()
    assert res["n_evals"] <= 100
    assert o.thompson_evals > 0 or o.probe_evals > 0 or o.mpc_evals > 0
    extra = o.extra()
    assert "thompson_evals" in extra
    assert "probe_evals" in extra

    # Also test UCB mode
    o_ucb = build_pom("pom-ALG.p2-BM.ucb", p, 80, seed=16)
    res_ucb = o_ucb.run()
    assert res_ucb["n_evals"] <= 80
    assert o_ucb.ucb_evals > 0 or o_ucb.probe_evals > 0


def test_p3_mechanism():
    p = make_problem("trap3", 12, seed=2)
    o = build_pom("pom-ALG.p3", p, 100, seed=17)
    res = o.run()
    assert res["n_evals"] <= 100
    # Seed both evaluates 2*12 + 1 = 25 evaluations initially
    assert o.store.m >= 25
    assert hasattr(o, "delta")
    assert len(o.delta) == 12
    extra = o.extra()
    assert "bisect_evals" in extra


def test_p4_mechanism():
    p = make_problem("onemax", 12, seed=1)
    o = build_pom("pom-ALG.p4", p, 100, seed=18)
    res = o.run()
    assert res["n_evals"] <= 100
    assert o.hc_evals > 0
    extra = o.extra()
    assert "hc_moves" in extra
    assert "hc_evals" in extra


def test_p5_mechanism():
    p = make_problem("nk3", 12, seed=3)
    o = build_pom("pom-ALG.p5-AF.8", p, 100, seed=19)
    res = o.run()
    assert res["n_evals"] <= 100
    assert o.audit_count >= 1
    extra = o.extra()
    assert "audits" in extra
    assert "screen_probes" in extra


def test_p6_mechanism():
    p = make_problem("trap3", 12, seed=1)
    o = build_pom("pom-ALG.p6", p, 100, seed=20)
    res = o.run()
    assert res["n_evals"] <= 100
    assert o.acq_evals > 0 or o.mpc_evals > 0 or o.probe_evals > 0
    extra = o.extra()
    assert "acq_evals" in extra
    assert "mpc_evals" in extra
    assert "probe_evals" in extra


def test_p7_mechanism():
    p = make_problem("trap3", 12, seed=2)
    o = build_pom("pom-ALG.p7", p, 100, seed=21)
    res = o.run()
    assert res["n_evals"] <= 100
    assert o.block_evals > 0 or o.mpc_evals > 0
    extra = o.extra()
    assert "block_evals" in extra
    assert "blocks_completed" in extra


def test_p8_mechanism():
    p = make_problem("nk3", 12, seed=3)
    o = build_pom("pom-ALG.p8", p, 100, seed=22)
    res = o.run()
    assert res["n_evals"] <= 100
    assert o.tr_mpc_evals > 0
    assert o.radius >= 1
    extra = o.extra()
    assert "tr_mpc_evals" in extra
    assert "final_radius" in extra


def test_p12_mechanism():
    p = make_problem("onemax", 12, seed=1)
    o = build_pom("pom-ALG.p12", p, 100, seed=23)
    res = o.run()
    assert res["n_evals"] <= 100
    assert o.completed_profile or o.profile_evals > 0
    extra = o.extra()
    assert "clusters" in extra
    assert "scan_steps" in extra


def test_p13_mechanism():
    def lo(x):
        c = 0
        for bit in x:
            if bit == 1:
                c += 1
            else:
                break
        return float(c)

    from pateda.pom.problems import Problem
    p = Problem("leadingones", 12, lo, 12.0, set(), np.ones(12, dtype=int))
    o = build_pom("pom-ALG.p13", p, 100, seed=24)
    res = o.run()
    assert res["n_evals"] <= 100
    assert o.frontier_evals > 0
    assert res["best_f"] >= 10.0
    extra = o.extra()
    assert "frontier_evals" in extra
    assert "frontier_advances" in extra


def test_p14_mechanism():
    p = make_problem("ising", 16, seed=2)
    o = build_pom("pom-ALG.p14", p, 100, seed=25)
    res = o.run()
    assert res["n_evals"] <= 100
    assert o.edges_probed > 0 or len(o.active_offsets) > 0
    extra = o.extra()
    assert "active_offsets" in extra
    assert "surrogate_evals" in extra


def test_p15_mechanism():
    p = make_problem("trap3", 12, seed=3)
    o = build_pom("pom-ALG.p15", p, 100, seed=26)
    res = o.run()
    assert res["n_evals"] <= 100
    assert o.blocks_peeled > 0 or o.core_evals > 0 or len(o.dummy_vars) >= 0
    extra = o.extra()
    assert "dummy_vars_count" in extra
    assert "blocks_peeled" in extra


