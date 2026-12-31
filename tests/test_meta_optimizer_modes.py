"""M1 (objective modes) and M2 (evaluation budget, multi-problem) of PATEDA_CHANGE_REQUESTS.md."""
import time

import numpy as np
import pytest

from pateda import EDA
from pateda.pipelines import meta_optimizer as mo
from pateda.pipelines.grammar import build_components, parse_derivation
from pateda.pipelines.meta_optimizer import (
    MetaProblem, PipelineIndividual, PipelineMetaOptimizer, resolve_objectives,
)

UMDA = ["RandomInit", "Truncation", "LearnUMDA", "SampleFDA", "Elitist", "MaxGenerations"]


def onemax(x):
    return float(np.sum(x))


def trap4(x):
    u = np.asarray(x).reshape(-1, 4).sum(1)
    return float(np.where(u == 4, 4, 3 - u).sum())


def _prob(n=12, **kw):
    return MetaProblem(fitness=onemax, n_vars=n, cardinality=np.full(n, 2), optimum=float(n), **kw)


def _legacy_reference(spec, prob, pop, gens, n_seeds):
    """The pre-M1 worker body: fixed generations, quality = mean best/optimum."""
    qs = []
    for s in range(n_seeds):
        comps = build_components(spec, pop, gens)
        eda = EDA(pop_size=pop, n_vars=prob.n_vars, fitness_func=prob.fitness,
                  cardinality=prob.cardinality, components=comps, random_seed=1000 + s)
        stats, _ = eda.run(verbose=False)
        qs.append(float(stats.best_fitness_overall) / prob.optimum)
    return float(np.mean(qs))


def test_legacy_mode_reproduces_old_quality():
    spec = parse_derivation(UMDA)
    opt = PipelineMetaOptimizer(_prob(), inner_pop=40, inner_gen=6, n_eval_seeds=3, seed=0)
    q, t, ok, metrics = mo._evaluate_spec_worker(opt._payload(spec))
    assert ok and q == _legacy_reference(spec, opt.problem, 40, 6, 3) and t > 0
    assert opt.objectives == ("quality", "time")
    assert opt.cache_evaluations is False and opt.stop_at_optimum is False


def test_objective_resolution():
    assert resolve_objectives("legacy") == ("quality", "time")
    assert resolve_objectives("evals_given_success") == ("evals",)
    assert resolve_objectives(("quality", "evals", "time")) == ("quality", "evals", "time")
    for bad in ("nope", ("quality", "speed"), ()):
        with pytest.raises(ValueError):
            resolve_objectives(bad)
    p = MetaProblem(fitness=onemax, n_vars=8, cardinality=np.full(8, 2))      # no optimum
    with pytest.raises(ValueError):
        PipelineMetaOptimizer(p, objectives="success")


def test_budget_mode_metrics():
    spec = parse_derivation(UMDA)
    opt = PipelineMetaOptimizer(_prob(12), inner_pop=60, inner_gen=200, n_eval_seeds=5,
                                budget=1500, seed=0)
    assert opt.cache_evaluations and opt.stop_at_optimum
    q, t, ok, m = mo._evaluate_spec_worker(opt._payload(spec))
    assert ok and m["n_evals"] <= 1500
    assert 0.0 <= m["success"] <= 1.0 and m["success"] > 0          # onemax is easy
    assert np.isfinite(m["evals"]) and 12 <= m["evals"] <= 1500
    assert m["duplicate_fraction"] >= 0.0
    assert m["success_per_problem"] == [m["success"]]


def test_evals_are_unique_evaluations_to_the_optimum():
    spec = parse_derivation(UMDA)
    prob = _prob(10)
    seen = []

    def f(x):
        seen.append(x.tobytes())
        return onemax(x)

    prob.fitness = f
    opt = PipelineMetaOptimizer(prob, inner_pop=60, inner_gen=100, n_eval_seeds=1,
                                budget=2000, seed=0)
    _, _, ok, m = mo._evaluate_spec_worker(opt._payload(spec))
    assert ok and m["success"] == 1.0
    # one seed: every evaluation reached f once (unique) and the optimum came at index evals
    assert len(seen) == len(set(seen))
    assert m["evals"] <= len(seen)


def test_stops_at_optimum_and_budget_is_hard_cap():
    spec = parse_derivation(UMDA)
    hard = MetaProblem(fitness=trap4, n_vars=40, cardinality=np.full(40, 2), optimum=40.0 * 1.0)
    opt = PipelineMetaOptimizer(hard, inner_pop=50, inner_gen=500, n_eval_seeds=2,
                                budget=400, seed=0)
    _, _, ok, m = mo._evaluate_spec_worker(opt._payload(spec))
    assert ok and m["n_evals"] <= 400
    assert m["success"] == 0.0 and m["evals"] == float("inf")      # trap-4 n=40: not solved


def test_multi_problem_aggregation_and_weights():
    spec = parse_derivation(UMDA)
    easy = _prob(8, weight=1.0, budget=800)
    hard = _prob(16, weight=3.0, budget=800)
    opt = PipelineMetaOptimizer([easy, hard], inner_pop=40, inner_gen=60, n_eval_seeds=2, seed=0)
    q, _, ok, m = mo._evaluate_spec_worker(opt._payload(spec))
    solo = []
    for p in (easy, hard):
        o = PipelineMetaOptimizer(p, inner_pop=40, inner_gen=60, n_eval_seeds=2, seed=0)
        solo.append(mo._evaluate_spec_worker(o._payload(spec))[3])
    assert ok and len(m["success_per_problem"]) == 2
    assert q == pytest.approx((solo[0]["quality"] * 1 + solo[1]["quality"] * 3) / 4)
    assert m["success"] == pytest.approx((solo[0]["success"] * 1 + solo[1]["success"] * 3) / 4)
    assert m["n_evals"] <= 800


def _ind(**metrics):
    q = metrics.pop("quality", 0.0)
    t = metrics.pop("time", 1.0)
    return PipelineIndividual(spec=None, quality=q, runtime=t, feasible=True, metrics=metrics)


def test_dominance_for_success_and_evals():
    opt = PipelineMetaOptimizer(_prob(), objectives="success_evals")
    a = _ind(success=1.0, evals=100.0)
    b = _ind(success=1.0, evals=300.0)
    c = _ind(success=0.5, evals=50.0)
    assert opt._dominates(a, b) and not opt._dominates(b, a)
    assert not opt._dominates(a, c) and not opt._dominates(c, a)   # trade-off
    dead = PipelineIndividual(spec=None, feasible=False)
    assert opt._dominates(a, dead) and not opt._dominates(dead, a)


def test_three_objective_sort_and_crowding():
    opt = PipelineMetaOptimizer(_prob(), objectives=("quality", "evals", "time"))
    pop = [_ind(quality=1.0, evals=300.0, time=2.0), _ind(quality=0.9, evals=100.0, time=2.0),
           _ind(quality=0.8, evals=400.0, time=3.0),           # dominated by the first
           _ind(quality=0.95, evals=200.0, time=0.5)]
    fronts = opt._non_dominated_sort(pop)
    assert set(fronts[0]) == {0, 1, 3} and 2 not in fronts[0]
    opt._crowding(pop, fronts[0])
    assert all(np.isfinite(pop[i].crowd) or pop[i].crowd == np.inf for i in fronts[0])


def test_single_objective_evals_given_success():
    opt = PipelineMetaOptimizer(_prob(), objectives="evals_given_success")
    a, b = _ind(evals=100.0), _ind(evals=250.0)
    nosol = _ind(evals=float("inf"))
    assert opt._dominates(a, b) and opt._dominates(a, nosol) and not opt._dominates(nosol, a)


def test_optimize_end_to_end_with_budget_and_three_objectives():
    opt = PipelineMetaOptimizer(
        [_prob(8), _prob(10)], inner_pop=30, inner_gen=40, n_eval_seeds=1, meta_pop=5,
        meta_gens=1, budget=600, objectives=("quality", "evals", "time"), seed=3)
    res = opt.optimize(verbose=False)
    assert res.objectives == ("quality", "evals", "time")
    assert res.pareto_front and all(i.feasible for i in res.pareto_front)
    assert all({"success", "evals", "n_evals"} <= set(i.metrics) for i in res.pareto_front)
    assert res.best_by("success").metrics["success"] >= 0.0


def test_theta_distinguishes_cached_pipelines():
    opt = PipelineMetaOptimizer(_prob(), inner_pop=30, inner_gen=3, seed=0)
    a = PipelineIndividual(parse_derivation(UMDA))
    b = PipelineIndividual(parse_derivation(UMDA, {"selection_ratio": 0.6}))
    assert a.signature() != b.signature()
    opt._evaluate_many([a, b])
    assert len(opt._cache) == 2


def test_parallel_evaluation_returns_metrics():
    prob = _prob(8)
    opt = PipelineMetaOptimizer(prob, inner_pop=30, inner_gen=20, budget=500, meta_pop=4,
                                meta_gens=0, n_jobs=2, objectives="success_evals", seed=1,
                                eval_timeout=120)
    res = opt.optimize(verbose=False)
    assert res.evaluated and any(i.metrics for i in res.evaluated)


def test_nan_costs_do_not_dominate_and_feasible_inf_beats_infeasible():
    opt = PipelineMetaOptimizer(_prob(), objectives=("quality", "time"))
    good = _ind(quality=0.8, time=1.0)
    nan_fast = _ind(quality=float("nan"), time=0.1)
    nan_slow = _ind(quality=float("nan"), time=1.0)
    assert np.isposinf(nan_fast.costs(opt.objectives)[0])
    assert not opt._dominates(nan_fast, good)
    assert opt._dominates(good, nan_slow) and not opt._dominates(nan_slow, good)

    opt_e = PipelineMetaOptimizer(_prob(), objectives="evals_given_success")
    feas_inf = _ind(evals=float("inf"))
    infeas = PipelineIndividual(spec=None, feasible=False)
    assert opt_e._dominates(feas_inf, infeas) and not opt_e._dominates(infeas, feas_inf)


def test_negative_optimum_weights_validation_and_stop_at_optimum_without_budget():
    neg_prob = MetaProblem(fitness=lambda x: -float(np.sum(x)) - 10.0, n_vars=6,
                           cardinality=np.full(6, 2), optimum=-10.0)
    opt = PipelineMetaOptimizer(neg_prob, inner_pop=20, inner_gen=4, seed=0, stop_at_optimum=True)
    spec = parse_derivation(UMDA)
    q, _, ok, m = mo._evaluate_spec_worker(opt._payload(spec))
    assert ok and q <= 1.0 + 1e-12                            # optimum gives 1.0, worse < 1.0

    # Zero / negative weights rejected
    with pytest.raises(ValueError):
        PipelineMetaOptimizer([_prob(6, weight=0.0)], seed=0)
    with pytest.raises(ValueError):
        PipelineMetaOptimizer([_prob(6, weight=-1.0), _prob(6, weight=2.0)], seed=0)

    # Multi-problem evals requires all positive-weight problems to succeed
    agg = mo._aggregate([[{"quality": 1.0, "time": 0.1, "success": True, "evals": 50.0, "n_evals": 50, "dup": 0.0}],
                         [{"quality": 0.5, "time": 0.1, "success": False, "evals": None, "n_evals": 100, "dup": 0.0}]],
                        [1.0, 1.0])
    assert agg["evals"] == float("inf")


def test_crowding_zero_span_and_inf_and_signature_includes_seeding():
    opt = PipelineMetaOptimizer(_prob(), objectives=("quality", "evals"))
    # All tied on quality=1.0, mixed finite/inf on evals
    pop = [_ind(quality=1.0, evals=100.0), _ind(quality=1.0, evals=200.0),
           _ind(quality=1.0, evals=float("inf"))]
    opt._crowding(pop, [0, 1, 2])
    assert pop[0].crowd == np.inf and pop[1].crowd == np.inf
    assert pop[2].crowd == 0.0                                # +inf cost does not get crowd=inf

    # Pure tie across all objectives gives 0.0 crowding (no list-order bias)
    tied = [_ind(quality=1.0, evals=100.0) for _ in range(4)]
    opt._crowding(tied, [0, 1, 2, 3])
    assert all(i.crowd == 0.0 for i in tied)

    # Signature distinguishes ArchiveInit from RandomInit
    import pateda.pipelines.vocabulary  # noqa: F401
    a = PipelineIndividual(parse_derivation(["RandomInit"] + UMDA[1:]))
    b = PipelineIndividual(parse_derivation(["ArchiveInit"] + UMDA[1:]))
    assert a.signature() != b.signature()
