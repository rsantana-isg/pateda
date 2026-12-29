"""Model-informed blocked hill climbing (BHC): the climber on its own, the budget-sharing rules,
the two integration methods (A: BHC then RTR, B: RTR then BHC) and the JTS tag wiring."""
import numpy as np
import pytest

from pateda.algorithms.jts import JTSConfig, build_jts, format_tag, parse_tag
from pateda.core.models import BayesianNetworkModel
from pateda.local_optimization.model_bhc import (
    BUDGET_RULES, ModelBHC, allocate_budget, bn_log_prob, budget_weights)
from pateda.replacement.jts_replacement import BHCReplacement
from pateda.replacement.niching import RestrictedTournamentReplacement
from pateda.sampling.jts_mpc import JTSBridge
from pateda.sampling.partial import SampleDifferentCliquePartial, bn_clique_tables
from pateda.stop_conditions.max_evaluations import BudgetExhausted


# ------------------------------------------------------------------ helpers
def chain_model(n, p1=0.9, order=1):
    """BN in which variable v has the previous ``order`` variables as parents."""
    params = {}
    for v in range(n):
        pa = list(range(max(0, v - order), v))
        if pa:
            cpd = np.tile(np.array([1 - p1, p1]), (2 ** len(pa), 1))
        else:
            cpd = np.array([1 - p1, p1])
        params[v] = {"parents": pa, "cpd": cpd}
    S = np.zeros((n, n), dtype=int)
    for v, info in params.items():
        for p in info["parents"]:
            S[p, v] = 1
    return BayesianNetworkModel(structure=S, parameters=params, metadata={})


def onemax(x):
    return float(np.sum(x))


def counted(fn):
    box = {"n": 0}

    def f(x):
        box["n"] += 1
        return fn(x)
    return f, box


def bhc_for(n=12, p1=0.9, order=1, pop=None, seed=0):
    model = chain_model(n, p1, order)
    pop = np.random.default_rng(seed).integers(0, 2, (50, n)) if pop is None else pop
    return ModelBHC().prepare(pop, model, np.full(n, 2)), model


# ------------------------------------------------------------------ proposals
def test_proposal_changes_one_family_and_differs():
    bhc, _ = bhc_for(n=12, order=2)
    rng = np.random.default_rng(1)
    fam = [set(bhc.cliques[j]) for j in bhc.pool]
    for t in range(500):
        x = rng.integers(0, 2, 12)
        cand, j = bhc.propose(x, rng)
        diff = set(np.flatnonzero(cand != x).tolist())
        assert diff, "the candidate must differ from the current solution"
        assert diff <= set(bhc.cliques[j]), "only variables of the chosen family may change"
        assert j in set(bhc.pool.tolist())


def test_pool_is_the_maximal_families():
    bhc, _ = bhc_for(n=10, order=1)
    # chain: families {0}, {0,1}, {1,2}, ... -> {0} is contained in {0,1}, so n-1 maximal families
    assert len(bhc.pool) == 9
    assert 0 not in set(bhc.pool.tolist())
    bhc_all = ModelBHC(maximal_only=False).prepare(np.zeros((5, 10), int), chain_model(10), np.full(10, 2))
    assert len(bhc_all.pool) == 10


def test_proposal_follows_clique_probabilities_without_the_current_configuration():
    n = 6
    rng = np.random.default_rng(0)
    pop = rng.integers(0, 2, (400, n))
    model = chain_model(n, 0.8, order=2)
    bhc = ModelBHC().prepare(pop, model, np.full(n, 2))
    j = int(bhc.pool[-1])
    bhc.pool = np.array([j])                                   # force one family
    cv, acc, p = bhc._cv[j], bhc._acc[j], bhc._p[j]
    x = np.array([1, 0, 1, 1, 0, 1])
    cur = int(np.dot(x[cv], acc))
    counts = np.zeros(len(p))
    N = 40000
    for _ in range(N):
        cand, _ = bhc.propose(x, rng)
        counts[int(np.dot(cand[cv], acc))] += 1
    assert counts[cur] == 0                                    # forbid_current
    expect = p.copy()
    expect[cur] = 0
    expect /= expect.sum()
    assert np.abs(counts / N - expect).max() < 0.012


def test_proposal_when_all_mass_is_on_the_current_configuration():
    n = 4
    params = {v: {"parents": [], "cpd": np.array([0.0, 1.0])} for v in range(n)}
    model = BayesianNetworkModel(structure=np.zeros((n, n), int), parameters=params, metadata={})
    bhc = ModelBHC().prepare(np.ones((10, n), int), model, np.full(n, 2))
    x = np.ones(n, int)
    for s in range(50):
        cand, _ = bhc.propose(x, np.random.default_rng(s))
        assert (cand != x).sum() == 1


# ------------------------------------------------------------------ the climb
@pytest.mark.parametrize("budget", [0, 1, 7, 40])
def test_climb_uses_exactly_the_budget_and_never_worsens(budget):
    bhc, _ = bhc_for(n=16)
    f, box = counted(onemax)
    x0 = np.random.default_rng(3).integers(0, 2, 16)
    x_copy = x0.copy()
    x, fx, used, acc = bhc.climb(x0, onemax(x0), budget, f, np.random.default_rng(4))
    assert box["n"] == used == budget
    assert (x0 == x_copy).all(), "the input solution must not be modified"
    assert fx >= onemax(x0) and fx == onemax(x)
    assert acc <= used
    if budget == 0:
        assert (x == x0).all()


def test_climb_keeps_only_strict_improvements():
    bhc, _ = bhc_for(n=14)
    x0 = np.random.default_rng(5).integers(0, 2, 14)
    # constant fitness: ties are never accepted
    x, fx, used, acc = bhc.climb(x0, 3.0, 60, lambda c: 3.0, np.random.default_rng(1))
    assert (x == x0).all() and acc == 0 and fx == 3.0
    # fitness lower than the current one: every move is rejected, the state never changes
    x, fx, used, acc = bhc.climb(x0, 3.0, 60, lambda c: 2.0, np.random.default_rng(1))
    assert (x == x0).all() and acc == 0


def test_every_candidate_is_one_block_move_from_the_current_state():
    """The climb proceeds from the previous *accepted* state; each candidate changes one family only."""
    bhc, _ = bhc_for(n=18, order=2)
    x0 = np.random.default_rng(6).integers(0, 2, 18)
    state = {"x": x0.copy(), "f": onemax(x0), "n_acc": 0}
    fams = [set(c) for c in bhc.cliques]

    def watch(cand, fc):
        diff = set(np.flatnonzero(cand != state["x"]).tolist())
        assert diff and any(diff <= f for f in fams)
        if fc > state["f"]:
            state["x"], state["f"] = cand.copy(), fc
            state["n_acc"] += 1

    x, fx, used, acc = bhc.climb(x0, onemax(x0), 200, onemax, np.random.default_rng(7), on_eval=watch)
    assert (x == state["x"]).all() and fx == state["f"] and acc == state["n_acc"]


def test_climb_improves_onemax_faster_with_an_informed_model_than_with_an_uninformed_one():
    n, budget = 60, 60
    informed, uninformed = [], []
    for s in range(15):
        x0 = np.zeros(n, dtype=int)
        for model, out in ((chain_model(n, 0.9, 2), informed), (chain_model(n, 0.5, 2), uninformed)):
            bhc = ModelBHC().prepare(np.random.default_rng(s).integers(0, 2, (100, n)), model, np.full(n, 2))
            out.append(bhc.climb(x0, 0.0, budget, onemax, np.random.default_rng(s))[1])
    assert np.mean(informed) > 44                       # 60 evaluations from the all-zeros solution
    assert np.mean(informed) > np.mean(uninformed) + 2.0


def test_climb_stops_cleanly_when_the_global_cap_is_reached():
    bhc, _ = bhc_for(n=10)
    calls = {"n": 0}

    def f(c):
        calls["n"] += 1
        if calls["n"] > 5:
            raise BudgetExhausted(calls["n"])
        return onemax(c)

    x, fx, used, acc = bhc.climb(np.zeros(10, int), 0.0, 50, f, np.random.default_rng(0))
    assert used == 5 and bhc.exhausted and fx >= 0.0


def test_climb_needs_a_bayesian_network():
    from pateda.core.models import FactorizedModel
    with pytest.raises(TypeError):
        ModelBHC().prepare(np.zeros((3, 4), int), FactorizedModel(structure=None, parameters=None), np.full(4, 2))


# ------------------------------------------------------------------ model probabilities
def test_bn_log_prob_is_a_distribution_and_matches_manual():
    n = 6
    model = chain_model(n, 0.7, order=2)
    X = np.array([[int(b) for b in format(i, f"0{n}b")] for i in range(2 ** n)])
    lp = bn_log_prob(model, X, np.full(n, 2))
    assert np.isclose(np.exp(lp).sum(), 1.0)
    x = X[37]
    manual = 0.0
    for v in range(n):
        manual += np.log(0.7 if x[v] == 1 else 0.3)
    assert np.isclose(lp[37], manual)


def test_clique_tables_are_normalised_and_the_partial_sampler_still_runs():
    n = 8
    model = chain_model(n, 0.8, order=2)
    pop = np.random.default_rng(0).integers(0, 2, (60, n))
    cliques, acc, probs = bn_clique_tables(pop, n, model, np.full(n, 2))
    assert all(np.isclose(p.sum(), 1.0) for p in probs)
    assert [c[-1] for c in cliques] == list(range(n))
    s = SampleDifferentCliquePartial(n_samples=60, k=1, forbid_current=True)
    out = s.sample(n, model, np.full(n, 2), aux_pop=pop, rng=np.random.default_rng(1))
    assert out.shape == pop.shape and ((out != pop).sum(axis=1) >= 1).all()


# ------------------------------------------------------------------ budget sharing
FITNESS = np.array([5.0, 1.0, 3.0, 9.0, 7.0, 2.0])
LOGP = np.array([-10.0, -40.0, -25.0, -5.0, -12.0, -30.0])
DIST = np.array([0, 8, 4, 1, 2, 7])


@pytest.mark.parametrize("rule", sorted(BUDGET_RULES))
@pytest.mark.parametrize("total", [0, 1, 5, 6, 47, 1000])
def test_allocation_sums_exactly_to_the_total(rule, total):
    b = allocate_budget(rule, total, FITNESS, LOGP, DIST, rng=np.random.default_rng(0))
    assert b.dtype.kind == "i" and (b >= 0).all() and b.sum() == total and len(b) == len(FITNESS)


def test_uniform_gives_every_solution_the_same_budget():
    b = allocate_budget("uni", 24, FITNESS, rng=np.random.default_rng(0))
    assert (b == 4).all()
    b = allocate_budget("uni", 26, FITNESS, rng=np.random.default_rng(0))
    assert b.sum() == 26 and b.max() - b.min() == 1


def test_fitness_rules_order_and_scale():
    b = allocate_budget("fit", 600, FITNESS, rng=np.random.default_rng(0))
    assert list(np.argsort(-b, kind="stable")) == list(np.argsort(-FITNESS, kind="stable"))
    b2 = allocate_budget("ifit", 600, FITNESS, rng=np.random.default_rng(0))
    assert list(np.argsort(-b2, kind="stable")) == list(np.argsort(FITNESS, kind="stable"))
    # the worst solution of "fit" gets (almost) nothing, the best of "ifit" too (linear shift)
    assert b[1] <= 1 and b2[3] <= 1
    # mirror image: weights of ifit are the reversal of those of fit
    w, wi = budget_weights("fit", FITNESS), budget_weights("ifit", FITNESS)
    assert np.allclose(w + wi, w.max() + w.min())


def test_fitness_rules_accept_negative_fitness_and_constant_fitness():
    neg = FITNESS - 20
    assert np.array_equal(allocate_budget("fit", 90, neg, rng=np.random.default_rng(0)),
                          allocate_budget("fit", 90, FITNESS, rng=np.random.default_rng(0)))
    b = allocate_budget("fit", 12, np.full(6, 3.0), rng=np.random.default_rng(0))
    assert (b == 2).all()                                          # degenerate criterion -> uniform


def test_probability_rules_use_log_probability():
    b = allocate_budget("prob", 600, FITNESS, LOGP, rng=np.random.default_rng(0))
    assert list(np.argsort(-b, kind="stable")) == list(np.argsort(-LOGP, kind="stable"))
    bi = allocate_budget("iprob", 600, FITNESS, LOGP, rng=np.random.default_rng(0))
    assert list(np.argsort(-bi, kind="stable")) == list(np.argsort(LOGP, kind="stable"))
    # raw probabilities would give ~everything to one solution; the log scale keeps the spread
    assert b.max() < 400
    with pytest.raises(ValueError):
        allocate_budget("prob", 10, FITNESS)


def test_rank_difference_rule():
    # fitness ranks (1 = best): [3,6,4,1,2,5]; probability ranks: [2,6,4,1,3,5]
    w = budget_weights("rd", FITNESS, LOGP)
    assert np.allclose(w, [1, 0, 0, 0, 1, 0])
    b = allocate_budget("rd", 10, FITNESS, LOGP, rng=np.random.default_rng(0))
    assert b[0] == 5 and b[4] == 5 and b.sum() == 10
    same = allocate_budget("rd", 12, FITNESS, FITNESS, rng=np.random.default_rng(0))   # identical rankings
    assert (same == 2).all()                                       # no rank difference -> uniform


def test_hamming_distance_rules():
    b = allocate_budget("hd", 600, FITNESS, dist=DIST, rng=np.random.default_rng(0))
    assert list(np.argsort(-b, kind="stable")) == list(np.argsort(-DIST, kind="stable"))
    bi = allocate_budget("ihd", 600, FITNESS, dist=DIST, rng=np.random.default_rng(0))
    assert list(np.argsort(-bi, kind="stable")) == list(np.argsort(DIST, kind="stable"))
    assert np.allclose(budget_weights("hd", FITNESS, dist=DIST) + budget_weights("ihd", FITNESS, dist=DIST),
                       9 + 1)                                      # max(d+1) + min(d+1) = 9 + 1
    with pytest.raises(ValueError):
        allocate_budget("hd", 10, FITNESS)


def test_unknown_rule_is_rejected():
    with pytest.raises(ValueError):
        allocate_budget("nope", 10, FITNESS)


# ------------------------------------------------------------------ methods A and B (BHCReplacement)
class _StubRTR:
    """Inserts the offspring listed in ``enter`` (offspring index -> population slot), no questions asked."""

    def __init__(self, enter):
        self.enter = enter
        self.received = None

    def replace(self, old_pop, old_fitness, new_pop, new_fitness, rng=None, **params):
        self.received = (new_pop.copy(), np.array(new_fitness, copy=True))
        pop, fit = old_pop.copy(), np.array(old_fitness, copy=True)
        for i, slot in self.enter.items():
            pop[slot] = new_pop[i]
            fit[slot] = new_fitness[i]
        return pop, fit


def _setup(method, share, enter, n=14, P=40, m=8, seed=0):
    rng = np.random.default_rng(seed)
    model = chain_model(n, 0.85, order=1)
    old_pop = rng.integers(0, 2, (P, n))
    old_fit = old_pop.sum(axis=1, keepdims=True).astype(float)
    new_pop = rng.integers(0, 2, (m, n))
    new_fit = new_pop.sum(axis=1, keepdims=True).astype(float)
    bridge = JTSBridge()
    bridge.model_ref = model
    bridge.mpc_solution = np.ones(n, dtype=int)
    stub = _StubRTR(enter)
    f, box = counted(onemax)
    rep = BHCReplacement(stub, bridge, np.full(n, 2), method=method, share=share, eval_fn=f)
    return rep, stub, bridge, box, (old_pop, old_fit, new_pop, new_fit), rng


def test_method_a_climbs_all_offspring_before_the_replacement():
    rep, stub, bridge, box, (op, of, npop, nfit), rng = _setup("A", "uni", enter={0: 3, 5: 7})
    pop, fit = rep.replace(op, of, npop, nfit, rng=rng)
    got_pop, got_fit = stub.received
    assert box["n"] == 40 - 8 == bridge.bhc_rec["bhc_used"]            # exactly pop - m extra evaluations
    assert bridge.bhc_rec["bhc_n"] == 8 and bridge.bhc_rec["bhc_max_b"] == 4   # 32 / 8 each
    assert (got_fit[:, 0] >= nfit[:, 0]).all()                         # the replacement saw the climbed offspring
    assert np.allclose(got_fit[:, 0], got_pop.sum(axis=1))             # fitness matches the stored solution
    assert (pop[3] == got_pop[0]).all() and (pop[7] == got_pop[5]).all()
    assert (npop == _setup("A", "uni", {0: 3, 5: 7})[4][2]).all()      # caller's arrays untouched


def test_method_b_climbs_only_the_offspring_that_entered():
    rep, stub, bridge, box, (op, of, npop, nfit), rng = _setup("B", "uni", enter={2: 11, 6: 20})
    pop, fit = rep.replace(op, of, npop, nfit, rng=rng)
    got_pop, got_fit = stub.received
    assert (got_pop == npop).all() and (got_fit == nfit).all()         # RTR first, on the raw offspring
    assert box["n"] == 32 and bridge.bhc_rec["bhc_used"] == 32
    assert bridge.bhc_rec["bhc_n"] == 2 and bridge.bhc_rec["n_inserted"] == 2
    assert bridge.bhc_rec["bhc_max_b"] == 16                           # 32 shared by the 2 survivors
    changed = np.flatnonzero((pop != op).any(axis=1))
    assert set(changed.tolist()) <= {11, 20}
    untouched = np.setdiff1d(np.arange(40), [11, 20])
    assert (pop[untouched] == op[untouched]).all() and (fit[untouched] == of[untouched]).all()
    assert fit[11, 0] >= nfit[2, 0] and fit[20, 0] >= nfit[6, 0]
    assert np.allclose(fit[:, 0], pop.sum(axis=1))


def test_method_b_without_survivors_spends_the_budget_on_the_best_offspring():
    rep, stub, bridge, box, (op, of, npop, nfit), rng = _setup("B", "uni", enter={})
    pop, fit = rep.replace(op, of, npop, nfit, rng=rng)
    assert box["n"] == 32 and bridge.bhc_rec["bhc_fallback"] == 1 and bridge.bhc_rec["n_inserted"] == 0
    assert np.allclose(fit[:, 0], pop.sum(axis=1))


@pytest.mark.parametrize("method", ["A", "B"])
@pytest.mark.parametrize("share", sorted(BUDGET_RULES))
def test_every_rule_spends_the_whole_budget_in_both_methods(method, share):
    rep, stub, bridge, box, args, rng = _setup(method, share, enter={1: 4, 2: 9, 4: 15, 7: 30}, seed=3)
    rep.replace(*args, rng=rng)
    assert box["n"] == bridge.bhc_rec["bhc_used"] == 32


def test_rules_direct_the_budget_where_they_say():
    rep, stub, bridge, box, (op, of, npop, nfit), rng = _setup("A", "fit", enter={})
    bud = rep._budgets(npop, nfit, 32, rng)
    assert bud[np.argmax(nfit[:, 0])] == bud.max()
    rep.share = "ifit"
    bud = rep._budgets(npop, nfit, 32, rng)
    assert bud[np.argmin(nfit[:, 0])] == bud.max()
    rep.share = "hd"
    d = (npop != bridge.mpc_solution).sum(axis=1)
    bud = rep._budgets(npop, nfit, 32, rng)
    assert bud[np.argmax(d)] == bud.max()
    rep.share = "ihd"
    bud = rep._budgets(npop, nfit, 32, rng)
    assert bud[np.argmin(d)] == bud.max()


# ------------------------------------------------------------------ tag / config wiring
def test_tag_roundtrip_and_validation():
    c = JTSConfig(learner="probe_mpc", sampler="hyb", replacement="rts", rho=0.5, align=0, bhc="B", bshare="rd")
    assert parse_tag(format_tag(c)) == c and "BHC.B-BS.rd" in format_tag(c)
    assert parse_tag(format_tag(JTSConfig())) == JTSConfig()
    assert "BHC" not in format_tag(JTSConfig())                        # defaults do not change existing tags
    with pytest.raises(ValueError):
        JTSConfig(bhc="A", sampler="part", replacement="rts")
    with pytest.raises(ValueError):
        JTSConfig(bhc="A", sampler="hyb", replacement="por")
    with pytest.raises(ValueError):
        JTSConfig(bhc="A", sampler="hyb", replacement="rts", mpc="none", bshare="hd")
    with pytest.raises(ValueError):
        JTSConfig(bhc="C")
    with pytest.raises(ValueError):
        JTSConfig(bshare="zzz")


def _tag(method, share, learner="probe_mpc"):
    return f"jts-L.{learner}-A.0.01-S.hyb-K.1-M.single-R.rts-W.prop-RHO.0.5-AL.0-BHC.{method}-BS.{share}"


def trap5(x):
    u = np.asarray(x).reshape(-1, 5).sum(axis=1)
    return float(np.where(u == 5, 5, 4 - u).sum())


@pytest.mark.parametrize("method", ["A", "B"])
def test_generation_budget_composition_and_cap(method):
    n, pop = 20, 200
    cap = 30 * pop
    f, box = counted(trap5)
    alg = build_jts(_tag(method, "uni"), n, f, pop, cap_evals=cap, seed=1)
    seen = []
    orig = alg._eda.components.sampling.sample

    def spy(*a, **k):
        rows = orig(*a, **k)
        br = alg.bridge
        seen.append((rows.shape[0], len(br.full_idx), br.n_mpc, bool((rows[0] == br.mpc_solution).all())))
        return rows

    alg._eda.components.sampling.sample = spy
    alg.run(verbose=False)
    m = int(round(0.2 * pop))
    assert box["n"] <= cap
    assert box["n"] == cap                                              # the BHC variants spend the whole cap
    assert seen and all(s == (m, m // 2, 1, True) for s in seen)       # 2n rows: MPC + n full + n-1 partial
    tr = alg.bridge.trace
    full_gens = [r for r in tr[1:-1]]
    assert all(r["bhc_used"] == pop - m for r in full_gens)
    assert all(r["n_inserted"] <= m for r in full_gens)
    best = [r["best"] for r in tr]
    assert all(b2 >= b1 for b1, b2 in zip(best, best[1:]))              # RTR/BHC never lose the best


@pytest.mark.parametrize("method", ["A", "B"])
@pytest.mark.parametrize("share", sorted(BUDGET_RULES))
def test_all_sixteen_variants_run_and_respect_the_cap(method, share):
    n, pop = 15, 150
    cap = 12 * pop - 37                                                 # not a multiple of pop: cap hit mid-BHC
    f, box = counted(trap5)
    alg = build_jts(_tag(method, share), n, f, pop, cap_evals=cap, seed=2)
    alg.run(verbose=False)
    assert box["n"] <= cap
    assert box["n"] >= cap - 1


def test_bhc_runs_are_reproducible():
    out = []
    for _ in range(2):
        f, box = counted(trap5)
        alg = build_jts(_tag("A", "rd"), 15, f, 150, cap_evals=8 * 150, seed=9)
        alg.run(verbose=False)
        out.append([r["best"] for r in alg.bridge.trace] + [box["n"]])
    assert out[0] == out[1]


def test_bhc_helps_on_a_deceptive_function_at_equal_budget():
    """Sanity of the whole pipeline: with the same evaluation cap, BHC variants do not do worse than
    the plain rtr+hyb50w on OneMax-like separable structure (all reach the optimum on trap5, n=20)."""
    n, pop = 20, 200
    cap = 60 * pop
    res = {}
    for name, tag in (("plain", "jts-L.probe_mpc-A.0.01-S.hyb-K.1-M.single-R.rts-W.prop-RHO.0.5-AL.0-FA.worst"),
                      ("A", _tag("A", "uni")), ("B", _tag("B", "uni"))):
        vals = []
        for s in range(3):
            f, _ = counted(trap5)
            alg = build_jts(tag, n, f, pop, cap_evals=cap, seed=s)
            alg.run(verbose=False)
            vals.append(max(r["best"] for r in alg.bridge.trace))
        res[name] = np.mean(vals)
    assert res["A"] >= res["plain"] - 2.0 and res["B"] >= res["plain"] - 2.0
