"""POMRouter (Phase 1b, §4.5): signature -> class -> specialist plan, shared evidence."""
import numpy as np
import pytest

from pateda.pom import (PLANS, POMRouter, build_pom, classify_signature, make_problem,
                        parse_tag, format_tag)
from pateda.pom.problems import Problem
from pateda.pom.router import PRIMARY_CAP_MULT, SharedFitness
from pateda.pom.store import BudgetExhausted


def leading_ones(n):
    def f(x):
        z = np.flatnonzero(np.asarray(x) == 0)
        return float(n if len(z) == 0 else z[0])
    return Problem("leadingones", n, f, float(n), set(), np.ones(n, dtype=int))


def run(problem, seed=1, mult=60, tag="pom-ALG.router"):
    return build_pom(tag, problem, mult * problem.n, seed).run()


# --------------------------------------------------------------------------- #
# rules and plans
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("sig,cls", [
    ({"neutral_flip": 0.95, "dead_frac": 0.95}, "D"),
    ({"neutral_flip": 0.0, "dead_frac": 0.0, "sq_nz_random": 1.0, "star_alphabet": 2}, "B"),
    ({"neutral_flip": 0.0, "dead_frac": 0.0, "sq_nz_random": 1.0, "star_alphabet": 50}, "G"),
    ({"neutral_flip": 0.0, "dead_frac": 0.0, "sq_nz_random": 0.0, "r2_additive": 1.0}, "A"),
    ({"neutral_flip": 0.4, "dead_frac": 0.4, "sq_nz_random": 0.05, "r2_additive": 0.05, "compl_invariant": 1.0}, "E1"),
    ({"neutral_flip": 0.0, "dead_frac": 0.0, "sq_nz_random": 0.05, "r2_additive": 0.3, "compl_invariant": 0.0, "distinct_ratio": 1.0}, "E2"),
    ({"neutral_flip": 0.0, "dead_frac": 0.0, "sq_nz_random": 0.05, "r2_additive": 0.7, "compl_invariant": 0.0, "distinct_ratio": 0.2}, "F"),
    ({"neutral_flip": 0.0, "dead_frac": 0.0, "sq_nz_random": 0.05, "r2_additive": 0.2, "compl_invariant": 0.0, "distinct_ratio": 0.2}, "C"),
])
def test_rule_list_matches_the_documented_classifier(sig, cls):
    assert classify_signature(sig) == cls


def test_every_class_has_a_registered_plan_of_known_specialists():
    from pateda.pom.factory import REGISTRY
    assert set(PLANS) == {"A", "B", "C", "D", "E1", "E2", "F", "G"}
    for plan in PLANS.values():
        assert 1 <= len(plan) <= 2 and all(a in REGISTRY for a in plan)
    assert set(PRIMARY_CAP_MULT) <= set(REGISTRY)


def test_rule_list_agrees_with_the_script_classifier():
    """The router's rules must stay identical to scripts/classify_pbo_signatures.classify."""
    import importlib.util, pathlib
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "classify_pbo_signatures.py"
    spec = importlib.util.spec_from_file_location("classify_pbo_signatures", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(0)
    from types import SimpleNamespace
    for _ in range(300):
        s = {"neutral_flip": rng.choice([0, .05, .5, .9]), "dead_frac": rng.choice([0, .5, .9]),
             "sq_nz_random": rng.choice([0, .1, .5, 1]), "star_alphabet": rng.choice([2, 3, 10]),
             "r2_additive": rng.choice([0, .3, .6, 1.0]), "compl_invariant": rng.choice([0, .5, 1]),
             "distinct_ratio": rng.choice([.1, .5, .95])}
        assert classify_signature(s) == mod.classify(SimpleNamespace(**s))


# --------------------------------------------------------------------------- #
# shared fitness
# --------------------------------------------------------------------------- #
def test_shared_fitness_serves_known_points_free_and_enforces_limits():
    calls = []
    sf = SharedFitness(lambda x: calls.append(1) or float(np.sum(x)), limit=3)
    a, b, c = np.array([1, 0]), np.array([0, 1]), np.array([1, 1])
    sf(a); sf(a); sf(b)
    assert sf.calls == 2 and len(calls) == 2
    sf.stage_limit = 2                                       # the current stage is exhausted ...
    assert sf(a) == 1.0                                      # ... but known points stay free
    with pytest.raises(BudgetExhausted):
        sf(c)
    sf.stage_limit = 3
    sf(c)
    with pytest.raises(BudgetExhausted):
        sf(np.array([0, 0]))
    assert sf.calls == 3 and sf.best_f == 2.0 and sf.first_hit == 3


# --------------------------------------------------------------------------- #
# routing (acceptance: OneMax, LeadingOnes, Trap-5, Ising reach the expected specialist)
# --------------------------------------------------------------------------- #
def test_onemax_routes_to_c1_and_reuses_the_signature_star():
    n = 40
    r = run(make_problem("onemax", n))
    assert r["class"] == "A" and r["plan"] == ["c1"] and r["success"]
    assert r["n_evals"] <= n + 65 + 6          # the specialist's star came free from the signature


def test_leadingones_routes_to_p13():
    r = run(leading_ones(40))
    assert r["class"] == "D" and r["plan"][0] == "p13" and r["success"] and r["winner"] == "p13"


def test_ising_routes_to_p14():
    r = run(make_problem("ising", 36))
    assert r["class"] == "E1" and r["plan"][0] == "p14" and r["success"]


@pytest.mark.parametrize("seed", [2, 3])
def test_trap5_routes_to_the_block_specialists_with_q5_as_second_choice(seed):
    r = run(make_problem("trap5", 30), seed=seed)
    assert r["class"] == "C" and r["plan"] == ["p15", "q5"]
    assert [x["alg"] for x in r["routed"]][:2] == ["p15", "q5"]      # P15 fails fast, Q5 gets the rest
    assert r["routed"][0]["budget"] <= PRIMARY_CAP_MULT["p15"] * 30


def test_trap3_is_solved_by_the_first_block_specialist():
    r = run(make_problem("trap3", 30), seed=1)
    assert r["class"] == "C" and r["success"] and r["winner"] == "p15" and len(r["routed"]) == 1


# --------------------------------------------------------------------------- #
# accounting / grammar
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name,n", [("trap5", 30), ("nk3", 30), ("onemax", 30)])
def test_budget_and_accounting(name, n):
    p = make_problem(name, n)
    cap = 20 * n
    r = build_pom("pom-ALG.router", p, cap, 5).run()
    assert r["n_evals"] <= cap
    sig = r["signature"].get("evals", 0)
    assert r["n_evals"] >= sig
    assert sum(x["calls"] for x in r["routed"]) + sig == r["n_evals"]
    assert r["best_f"] <= p.optimum + 1e-9


def test_tiny_budget_skips_detection():
    p = make_problem("onemax", 40)
    r = build_pom("pom-ALG.router", p, 3 * 40, 1).run()          # < 4n: no signature
    assert r["class"] == "unrouted" and r["plan"] == ["c1"] and r["signature"] == {}
    assert r["n_evals"] <= 120


def test_first_specialist_share_is_configurable():
    p = make_problem("trap5", 30)
    r_lo = run(p, seed=2, tag="pom-ALG.router-RS.0.1")
    assert r_lo["routed"][0]["budget"] <= int(0.1 * 60 * 30)
    cfg = parse_tag("pom-ALG.router-RS.0.4-RMM.6")
    assert cfg.route_share == 0.4 and cfg.route_min_mult == 6.0
    assert parse_tag(format_tag(cfg)) == cfg
    for bad in ("pom-ALG.router-RS.0", "pom-ALG.router-RS.1.5",
                "pom-ALG.router-RS.nan", "pom-ALG.router-RMM.nan",
                "pom-ALG.router-RMM.inf", "pom-ALG.router-RMM.-1"):
        with pytest.raises(ValueError):
            parse_tag(bad)


def test_nk3_distinct_ratio_not_diluted_and_routes_to_e2():
    """Continuous-valued NK landscapes at n=30 must not have distinct_ratio diluted by
    duplicate complement evaluations, so class E2 is reachable."""
    p = make_problem("nk3", 30)
    o = build_pom("pom-ALG.router", p, 20 * 30, 1)
    sig = o.compute_signature()
    assert sig["distinct_ratio"] >= 0.9
    assert classify_signature(sig) == "E2"


def test_deterministic_for_a_fixed_seed():
    p = make_problem("trap3", 30)
    a, b = run(p, seed=7), run(p, seed=7)
    assert (a["class"], a["n_evals"], a["best_f"], a["winner"]) == (b["class"], b["n_evals"], b["best_f"], b["winner"])
