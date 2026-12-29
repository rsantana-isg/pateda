"""Tests of the antipodal committee family R1-R11 (docs/POM_antipodal_model_family.md)."""
import numpy as np
import pytest

from pateda.inference.clique_moves import clique_deltas
from pateda.pom import build_pom, make_problem
from pateda.pom.config import POMConfig, format_tag, parse_tag
from pateda.pom.model import POMModel
from pateda.pom.r1 import R8, R9, R11, apply_cliques, independent_cliques
from pateda.pom.store import PairStat

TAGS = [f"pom-ALG.r{i}-W.prop" for i in range(1, 12)]


def _model(n=10, seed=0, edges=((0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (4, 5, 1.0), (5, 6, 1.0), (7, 8, 1.0))):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, (150, n))
    w = rng.random(150) + 0.1
    return POMModel.fit(n, list(edges), X, w, 4, 1.0), X


def test_logprob_batch_matches_logprob():
    m, X = _model()
    assert np.allclose(m.logprob_batch(X), [m.logprob(x) for x in X])


def test_independent_cliques_gains_add_exactly():
    for seed in range(6):
        m, X = _model(seed=seed)
        x = X[0]
        cd = clique_deltas(m.fdm, x, m.card, scope="all", selection="delta")
        plan = [(vs, np.array(cd.best[c][0]).reshape(-1), float(cd.delta[0, c]))
                for c, vs in enumerate(cd.variables) if np.isfinite(cd.delta[0, c]) and cd.delta[0, c] > 1e-9]
        ind = independent_cliques(m, plan, 8)
        if len(ind) < 2:
            continue
        y = apply_cliques(x, ind)
        assert abs(m.logprob(y) - m.logprob(x) - sum(d for _, _, d in ind)) < 1e-9
        # a non-independent pair is excluded: no two chosen cliques share a factor
        fams = [set([m.order[r]] + m.parents[m.order[r]]) for r in range(m.n)]
        for a in range(len(ind)):
            for b in range(a + 1, len(ind)):
                assert not any(set(ind[a][0]) & f and set(ind[b][0]) & f for f in fams)
        return
    pytest.fail("no seed produced two independent cliques")


def test_config_roundtrip_new_keys():
    cfg = POMConfig(alg="r3", refresh=7, committee=3, model_kind="sp", ktree_k=3, lam_unc=1.5, n_pool=20)
    assert parse_tag(format_tag(cfg)) == cfg
    with pytest.raises(ValueError):
        POMConfig(alg="r1", model_kind="jt")


@pytest.mark.parametrize("tag", TAGS)
def test_r_sketches_respect_budget_and_dedup(tag):
    p = make_problem("trap3", 12, 1)
    calls = []
    orig = p.fitness

    def counted(x):
        calls.append(tuple(x))
        return orig(x)

    p.fitness = counted
    o = build_pom(tag, p, 150, 3)
    r = o.run()
    assert r["n_evals"] <= 150
    assert len(calls) == r["n_evals"] == len(set(calls))
    assert len(o.store.ledger.tags) == r["n_evals"]


def test_antipodal_start_spends_2_n_plus_1_and_is_balanced():
    n = 14
    p = make_problem("onemax", n, 1)
    o = build_pom("pom-ALG.r1-W.prop", p, 10 * n, 2)
    o.store.target = None
    o.start()
    st = o.store
    assert st.m == 2 * (n + 1)
    X = st.X[: st.m].astype(int)
    assert np.array_equal(X[0] + X[1], np.ones(n, dtype=int))          # z = 1 - x
    dx, dz = (X != X[0]).sum(axis=1), (X != X[1]).sum(axis=1)
    assert np.all(np.minimum(dx, dz) <= 1)                              # stars of x and of z
    assert np.sum(dx == 1) == n and np.sum(dz == 1) == n
    assert abs(X.mean(axis=0) - 0.5).max() < 0.1                        # balanced marginals
    assert set(st.ledger.tags[: st.m]) <= {"S", "SX"}


def test_committee_bounded_and_contains_current_model():
    p = make_problem("trap3", 15, 1)
    o = build_pom("pom-ALG.r1-W.prop-MM.3-RF.5", p, 300, 4)
    o.store.target = None
    o.run()
    assert len(o.committee()) <= 3
    assert o.cur in o.committee()
    assert len(o.pool) <= 4 * 3 + 1
    assert o.cnt["refresh"] >= 10


def test_r1_mutations_increase_model_probability():
    p = make_problem("trap3", 15, 1)
    o = build_pom("pom-ALG.r1-W.prop", p, 200, 4)
    o.run()
    mem = o.cur
    rows = np.arange(0, o.store.m, 7)
    for row, plan in zip(rows, o.plan_rows(mem, rows)):
        x = o.store.X[row].astype(int)
        for cands in [o.mutants(mem, None, int(row), plan, 3)] if plan else []:
            for y, cl in cands:
                assert mem.model.logprob(y) > mem.model.logprob(x) - 1e-9


def test_r5_mutates_only_stable_cliques():
    p = make_problem("trap3", 15, 1)
    o = build_pom("pom-ALG.r5-W.prop", p, 250, 4)
    o.run()
    rows = np.arange(o.store.m)[::5]
    for plan in o.plan_rows(o.cur, rows):
        for vs, _, _ in plan:
            for v in vs:
                for q in o.cur.model.parents[v]:
                    assert o.stability(v, q) >= o.STAB


def test_r4_gate_skips_or_evaluates_every_refresh():
    p = make_problem("trap3", 15, 1)
    o = build_pom("pom-ALG.r4-W.prop", p, 250, 4)
    r = o.run()
    assert r["mpc_evals"] + r["mpc_skipped"] >= r["refreshes"] - 1


def test_r7_group_test_budget_is_logarithmic():
    p = make_problem("trap3", 30, 1)
    o = build_pom("pom-ALG.r7-W.prop", p, 300, 4)
    r = o.run()
    assert r["group_evals"] > 0
    assert r["group_evals"] <= r["n_evals"] - 2 * 31


def test_r3_and_r2_screen_more_candidates_than_they_evaluate():
    p = make_problem("trap3", 21, 1)
    for tag in ("pom-ALG.r2-W.prop", "pom-ALG.r3-W.prop"):
        o = build_pom(tag, p, 250, 4)
        r = o.run()
        assert r["screened"] > 3 * (r["n_evals"] - 2 * 22) * 0.3


def test_r8_probes_are_certain_and_blocks_are_completed():
    p = make_problem("trap3", 30, 1)
    o = build_pom("pom-ALG.r8-W.prop", p, 600, 4)
    r = o.run()
    assert r["probe_evals"] > 0 and r["block_evals"] > 0
    assert r["edge_precision"] == 1.0                      # certain edges are never spurious
    o2 = build_pom("pom-ALG.r8-W.prop", p, 600, 4)
    o2.store.target = None
    o2.start()
    o2.refresh()
    inc = o2.store.incumbent
    cells = o2._cells([0, 1, 2], inc)
    assert len(cells) == 7 and all(c[3:].tolist() == inc[3:].tolist() for c in cells)
    o2._enumerate(cells)
    assert not o2._cells([0, 1, 2], inc)                   # the whole subcube is now known


def test_r8_null_pair_is_dropped_from_the_structure():
    p = make_problem("trap3", 15, 1)
    o = build_pom("pom-ALG.r8-W.prop", p, 300, 4)
    o.start()
    o.store.pair_stats[(0, 1)] = PairStat(n_ctx=3, n_nonzero=0)
    o.store.pair_stats[(2, 3)] = PairStat(n_ctx=2, n_nonzero=0)
    assert not o.edge_ok(0, 1) and o.edge_ok(2, 3) and o.edge_ok(4, 5)
    o.refresh()
    par = o.cur.model.parents
    assert 1 not in par[0] and 0 not in par[1]


def _planted(kind, seed=0, m=300, n=12):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, (m, n))
    f = 2.0 * (X[:, 0] ^ X[:, 1]) + 0.3 * rng.random(m) if kind == "pair" else rng.random(m)
    p = make_problem("onemax", n, 1)
    o = build_pom("pom-ALG.r9-W.prop", p, 2 * m, 4)
    o.store.target = None
    o.store.X[:m], o.store.F[:m], o.store.m = X, f, m
    o.excluded = set()
    return o


def test_r9_accepts_a_planted_pair_and_rejects_noise():
    o = _planted("pair")
    X, w = o.archive()
    E = o.accepted_edges(X, w)
    assert (0, 1) in E and max(E, key=E.get) == (0, 1)
    assert o.edge_gains(X, w).shape == (o.SPLITS, 12 * 11 // 2)
    hits = 0
    for seed in range(6):
        on = _planted("noise", seed)
        Xn, wn = on.archive()
        hits += len(on.accepted_edges(Xn, wn))
    assert hits <= 3                                        # false positives are rare on pure noise


def test_r10_antipode_queue_and_excluded_rows():
    p = make_problem("trap3", 15, 1)
    o = build_pom("pom-ALG.r10-W.prop", p, 400, 4)
    o.store.target = None
    o.start()
    o.refresh()
    o.rho_hist = [(o.store.m, 0.0)] * 3
    o.cnt["refresh"] = 20
    o.post_refresh()
    assert len(o.anti_queue) == 1 + 15 // 2
    assert np.array_equal(o.anti_queue[0], 1 - o.store.incumbent)
    m0 = o.store.m
    while o.anti_queue:
        o.step()
    assert o.store.m - m0 >= 7 and o.cnt["anti_evals"] == o.store.m - m0
    assert set(range(m0, o.store.m)) <= o.excluded
    assert not o.struct_mask(o.store.m)[m0:].any()
    assert set(o.store.ledger.ops[m0:o.store.m]) == {"anti"}


def test_r11_combines_r9_structure_with_r8_loop():
    assert R11.build_members is R9.build_members and R11.step is R8.step
