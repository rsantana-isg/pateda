"""Tests of the block engine (BX key) and the xor-recoded problems (docs/POM_trap5_blocks.md)."""
import numpy as np
import pytest

from pateda.pom import build_pom, make_problem
from pateda.pom.blocks import BlockEngine, BXMixin
from pateda.pom.config import POMConfig, format_tag, parse_tag
from pateda.pom.factory import REGISTRY
from pateda.pom.store import EvalStore

TAGS = [f"pom-ALG.{a}-BX.1" for a in REGISTRY if a not in ("c0", "c1")] + ["pom-ALG.c0-BX.1", "pom-ALG.c1-BX.1"]


def test_config_roundtrip_bx_keys():
    cfg = POMConfig(alg="r1", weight="prop", bx=1, bx_share=0.3)
    assert parse_tag(format_tag(cfg)) == cfg
    assert "BX.1" in format_tag(cfg) and "BX" not in format_tag(POMConfig(alg="r1"))
    with pytest.raises(ValueError):
        POMConfig(alg="r1", bx=3)
    with pytest.raises(ValueError):
        POMConfig(alg="r1", bx_share=1.5)


def test_xor_recoding_keeps_the_landscape():
    p, q = make_problem("trap5", 20, 3), make_problem("trap5~x", 20, 3)
    assert q.fitness(q.opt_solution) == pytest.approx(q.optimum) == pytest.approx(p.optimum)
    assert q.true_edges == p.true_edges and not np.array_equal(q.opt_solution, p.opt_solution)
    r = make_problem("trap5~x~p", 20, 3)
    assert r.fitness(r.opt_solution) == pytest.approx(r.optimum)


def test_certify_group_marks_all_pairs():
    st = EvalStore(lambda x: float(x.sum()), 8, 10)
    st.certify_group([1, 4, 6], 2.0)
    assert sorted((i, j) for i, j, _ in st.edges()) == [(1, 4), (1, 6), (4, 6)]


def test_deviation_is_zero_for_additive_and_positive_for_a_full_block():
    class Dummy:
        pass
    p = make_problem("trap5", 10, 1)
    for f, expect_pos in ((lambda x: float(x.sum()), False), (p.fitness, True)):
        o = Dummy()
        o.store = EvalStore(f, 10, 500, seed=1)
        o.rng, o.n = o.store.rng, 10
        e = BlockEngine(o)
        x = np.zeros(10, dtype=int)
        fx = o.store.evaluate(x)
        for i in range(10):
            y = x.copy()
            y[i] ^= 1
            e.delta[i] = e._ev(y) - fx
        assert (e._dev(x, fx, [0, 1, 2, 3, 4]) > 1e-9) == expect_pos
        assert abs(e._dev(x, fx, [0, 1, 2])) < 1e-9


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_engine_solves_trap5_and_certifies_the_blocks(seed):
    p = make_problem("trap5~x~p", 20, seed)
    o = build_pom("pom-ALG.c0-BX.1", p, 3000, seed)
    r = o.run()
    assert r["success"] and r["n_evals"] <= 3000
    assert r["edge_precision"] == 1.0 and r["edge_recall"] >= 0.5
    assert all(2 <= len(g) <= 5 for g in o.engine.groups) and r["bx_gains"] >= 1


@pytest.mark.parametrize("name,n", [("dtrap5", 20), ("trap5~x~p", 40)])
def test_mode2_does_not_assume_the_complement(name, n):
    p = make_problem(name, n, 1)
    o = build_pom("pom-ALG.c0-BX.2", p, 150 * n, 1)
    r = o.run()
    assert r["success"] and r["n_evals"] <= 150 * n


def test_mode1_complement_fails_where_the_optimum_is_not_the_antipode():
    p = make_problem("dtrap5", 40, 1)
    assert not build_pom("pom-ALG.c0-BX.1", p, 3000, 1).run()["success"]


def test_patterns_mode2_enumerates_other_settings_of_a_small_group():
    p = make_problem("trap5", 20, 1)
    o = build_pom("pom-ALG.c0-BX.2", p, 200, 1)
    o.start()
    x = o.store.incumbent
    pats = o.engine._patterns(x, np.arange(3))
    codes = {tuple(int(v) for v in q) for q in pats}
    assert len(pats) == len(codes) == 7 and tuple(int(v) for v in x[:3]) not in codes


def test_share_decays_when_the_engine_does_not_pay_off():
    p = make_problem("onemax", 30, 1)
    o = build_pom("pom-ALG.c1-BX.1", p, 400, 1)
    o.start()
    o.engine.evals = 1000
    o.engine.last_gain_eval = 0
    assert o.bx_share() == BXMixin.BX_FLOOR


@pytest.mark.parametrize("tag", TAGS)
def test_bx_sketches_respect_budget_and_dedup(tag):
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
