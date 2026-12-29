"""Blocked hill climbing on the regions of a Kikuchi approximation (MN-EDA + BHC)."""
import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from pateda.algorithms.jts import build_jts, format_tag, parse_tag  # noqa: E402
from pateda.learning.mnkikuchi import LearnKikuchi  # noqa: E402
from pateda.local_optimization.kikuchi_bhc import KikuchiBHC, kikuchi_log_prob  # noqa: E402
from pateda.local_optimization.model_bhc import allocate_budget  # noqa: E402
from pateda.replacement.jts_replacement import BHCReplacement  # noqa: E402
from pateda.sampling.jts_mpc import JTSBridge  # noqa: E402
from pateda.sampling.kikuchi import kikuchi_logscore  # noqa: E402
from pateda.sampling.partial import SampleDifferentCliquePartial  # noqa: E402
from pateda.stop_conditions.max_evaluations import BudgetExhausted  # noqa: E402

TAG = "jts-L.kikuchi-A.0.01-S.hyb-K.1-M.none-R.rts-W.prop-RHO.0.5-AL.0-FA.worst"


def block_data(n_rows, blocks, rng, noise=0.1):
    cols = []
    for b in blocks:
        base = rng.integers(0, 2, n_rows)
        for _ in range(b):
            cols.append(np.where(rng.random(n_rows) < noise, 1 - base, base))
    return np.column_stack(cols).astype(int)


def model_of(data, **kw):
    n = data.shape[1]
    return LearnKikuchi(**kw).learn(0, n, np.full(n, 2), data, np.zeros(len(data)))


def prepared(data, regions="all", sel="inv", **kw):
    m = model_of(data, **kw)
    return m, KikuchiBHC(clique_selection=sel, regions=regions).prepare(data, m, np.full(data.shape[1], 2))


def test_move_changes_one_region_to_a_different_configuration():
    rng = np.random.default_rng(1)
    data = block_data(500, [3, 4, 3], rng)
    m, k = prepared(data, alpha=0.75)
    regs = [set(map(int, r)) for r in m.structure]
    x = data[0]
    for _ in range(300):
        cand, j = k.propose(x, rng)
        diff = set(np.flatnonzero(cand != x))
        assert diff and diff <= regs[j]                                  # something changed, only inside the chosen region
        cv = k._cv[j]
        assert (cand[cv] != x[cv]).any()
    assert len(k.pool) == len(regs)                                      # all regions are offered


def test_region_choice_follows_inverse_entropy_and_configuration_follows_the_marginal():
    rng = np.random.default_rng(2)
    a = rng.integers(0, 2, 6000)
    A1 = np.where(rng.random(6000) < 0.02, 1 - a, a)                      # block A: almost deterministic
    B = rng.integers(0, 2, (6000, 2))                                     # block B: uniform
    data = np.column_stack([a, A1, B])
    m, k = prepared(data, alpha=1e-6, neigh=3) if False else prepared(data, alpha=1e-6, max_neighbors=3)
    regs = [tuple(map(int, r)) for r in m.structure]
    probs = [np.asarray(t) / np.sum(t) for t in m.parameters]
    w = SampleDifferentCliquePartial._compute_clique_selection_probs([np.array(r) for r in regs], probs, np.full(4, 2), "inv_entropy")
    assert np.allclose(k._clique_weights, w[k.pool] / w[k.pool].sum())
    i01 = regs.index((0, 1))
    x = np.zeros(4, dtype=int)
    cnt = np.zeros(len(regs))
    new01 = []
    for _ in range(20000):
        cand, j = k.propose(x, rng)
        cnt[j] += 1
        if j == i01:
            new01.append(int(cand[:2] @ np.array([1, 2])))
    assert abs(cnt[i01] / 20000 - w[i01]) < 0.02                         # inverse-entropy selection frequency
    freq = np.bincount(new01, minlength=4)[1:] / len(new01)
    assert np.abs(freq - probs[i01][1:] / probs[i01][1:].sum()).max() < 0.02   # draws from p(x_R), current (00) excluded


def test_maximal_option_and_uniform_selection():
    rng = np.random.default_rng(3)
    data = block_data(600, [4, 4, 4], rng)
    m, k = prepared(data, regions="max", sel="uniform", alpha=0.75)
    regs = [set(map(int, r)) for r in m.structure]
    maxi = [i for i, r in enumerate(regs) if not any(r < o for o in regs)]
    assert sorted(k.pool) == sorted(maxi) and k._clique_weights is None
    for _ in range(200):
        _, j = k.propose(data[0], rng)
        assert j in maxi


def test_climb_strict_acceptance_exact_budget_and_cap():
    rng = np.random.default_rng(4)
    data = block_data(400, [5, 5], rng)
    m, k = prepared(data, alpha=0.75)
    x = np.zeros(10, dtype=int)
    f = lambda c: float(np.sum(c))
    xb, fb, used, acc = k.climb(x, f(x), 40, lambda c: np.array([f(c)]), rng)
    assert used == 40 and fb >= f(x) and fb == f(xb) and 0 <= acc <= 40 and (x == 0).all()   # x itself not modified
    calls = []

    def capped(c):
        calls.append(1)
        if len(calls) > 7:
            raise BudgetExhausted(len(calls))
        return np.array([f(c)])
    _, _, used, _ = k.climb(x, 0.0, 40, capped, rng)
    assert used == 7 and k.exhausted
    # neutral moves: constant fitness accepts every move only with allow_equal
    flat = lambda c: np.array([1.0])
    assert k.climb(x, 1.0, 20, flat, rng)[3] == 0
    k.allow_equal = True
    assert k.climb(x, 1.0, 20, flat, rng)[3] == 20


def test_budget_rules_use_the_kikuchi_log_value():
    rng = np.random.default_rng(5)
    data = block_data(300, [3, 3, 3], rng)
    m = model_of(data, alpha=0.75)
    card = np.full(9, 2)
    X = rng.integers(0, 2, (12, 9))
    lp = kikuchi_log_prob(m, X, card)
    assert np.allclose(lp, kikuchi_logscore(m, X, card))
    b = JTSBridge()
    b.model_ref = m
    rep = BHCReplacement(inner=None, bridge=b, cardinality=card, share="prob", climber=KikuchiBHC())
    F = rng.random(12)
    bud = rep._budgets(X, F, 60, np.random.default_rng(0))
    assert bud.sum() == 60
    assert np.array_equal(bud, allocate_budget("prob", 60, F, logp=lp, rng=np.random.default_rng(0)))


def test_config_validation():
    c = parse_tag(TAG + "-BHC.B-BS.fit-TIE.1")
    assert (c.bhc, c.bshare, c.ties) == ("B", "fit", 1) and parse_tag(format_tag(c)) == c
    for bad in ("-BHC.A-BS.hd", "-BHC.A-BS.ihd"):
        with pytest.raises(ValueError):
            parse_tag(TAG + bad)


@pytest.mark.parametrize("extra", ["-BHC.A-BS.fit", "-BHC.B-BS.prob-TIE.1", "-BHC.B-BS.rd", "-BHC.A-BS.uni-KIR.max", "-BHC.A-BS.ifit-KIS.gtest"])
def test_generation_composition_cap_and_reproducibility(extra):
    out = []
    for _ in range(2):
        calls = []

        def f(x):
            calls.append(1)
            return float(np.sum(x))
        a = build_jts(TAG + extra, 16, f, 160, cap_evals=160 * 8, seed=3)
        a.run(verbose=False)
        assert len(calls) <= 160 * 8
        for t in a.bridge.trace:
            assert t["bhc_budget"] + t["n_new"] == 160 and t["n_new"] == 32      # 20% sampled + 80% BHC = pop evaluations
            assert t["bhc_used"] <= t["bhc_budget"]
        out.append((len(calls), [t["best"] for t in a.bridge.trace]))
    assert out[0] == out[1]
    assert out[0][0] == 160 * 8                                                  # whole budget spent (Method B falls back to the best offspring)
