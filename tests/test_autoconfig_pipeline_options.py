"""M7: PipelineAutoConfigurator options and the theta-schema Bayesian refinement."""
import numpy as np
import pytest

from pateda.autoconfig import BayesianAutoConfigurator, PipelineAutoConfigurator
from pateda.pipelines import MetaProblem, PipelineMetaOptimizer
from pateda.pipelines.grammar import parse_derivation

N = 10


def onemax(x):
    return float(np.sum(x))


def _prob():
    return MetaProblem(fitness=onemax, n_vars=N, cardinality=np.full(N, 2), optimum=float(N))


def test_space_from_spec_follows_the_schema():
    spec = parse_derivation(["RandomInit", "Truncation", "LearnEBNA", "SampleBN", "Elitist",
                             "MaxGenerations"])
    space = BayesianAutoConfigurator.space_from_spec(spec)
    assert space["selection_ratio"] == ("float", 0.05, 0.9)
    assert space["max_parents"] == ("int", 1, 8)
    assert space["laplace_alpha"][0] == "log"
    assert "pop_size" not in space and "ls_fraction" not in space
    assert "pop_size" in BayesianAutoConfigurator.space_from_spec(spec, include_global=True)
    assert set(BayesianAutoConfigurator.space_from_spec(spec, names=["max_parents"])) == {"max_parents"}


def test_categorical_parameters_become_choices():
    spec = parse_derivation(["RandomInit", "Truncation", "LearnJT_LT", "SampleJTPartial", "Elitist",
                             "MaxGenerations"])
    space = BayesianAutoConfigurator.space_from_spec(spec)
    assert space["jt_clique_sel"] == ("choice", ["inv", "entropy", "uniform"])


def test_bayesian_refinement_improves_a_known_response():
    spec = parse_derivation(["RandomInit", "Truncation", "LearnUMDA", "SampleFDA", "Elitist",
                             "MaxGenerations"])
    # synthetic response peaked at selection_ratio = 0.6, independent of any EDA run
    cfg = BayesianAutoConfigurator.from_pipeline_spec(
        spec, lambda sp: -abs(sp.resolved_theta()["selection_ratio"] - 0.6),
        names=["selection_ratio"], seed=0)
    cfg.configure(n_init=5, n_iter=12, seed=0)
    out = cfg.refined_spec()
    assert abs(out.resolved_theta()["selection_ratio"] - 0.6) < 0.1
    assert out.learner == spec.learner


def test_pipeline_configurator_forwards_the_evaluation_options(tmp_path):
    log = tmp_path / "a.jsonl"
    cfg = PipelineAutoConfigurator(_prob(), budget=500, objectives="success_evals", racing=True,
                                   vocabulary="base", log_path=str(log), meta_pop=4, meta_gens=1,
                                   inner_pop=30, inner_gen=30, n_eval_seeds=2, seed=1)
    cfg.configure()
    opt = cfg._optimizer
    assert opt.budget == 500 and opt.objectives == ("success", "evals") and opt.racing
    rep = cfg.report()
    assert rep["objectives"] == ["success", "evals"] and "success" in rep["best_by_metric"]
    assert rep["best_pipeline"] and log.exists()


def test_refine_returns_a_spec_and_keeps_the_refiner():
    cfg = PipelineAutoConfigurator(_prob(), budget=400, objectives="success_evals", meta_pop=4,
                                   meta_gens=1, inner_pop=30, inner_gen=20, n_eval_seeds=1, seed=2)
    cfg.configure()
    # restrict to a pipeline that has parameters: refine the best-quality one
    spec = cfg.refine(metric="quality", n_init=3, n_iter=2, seed=0)
    assert spec.learner and cfg.refiner is not None
    assert len(cfg.refiner.history) == 5


def test_space_from_spec_log_int_and_refine_does_not_revert_default_theta():
    spec = parse_derivation(["RandomInit", "Truncation", "LearnEBNA", "SampleBN", "Elitist",
                             "MaxGenerations"], {"max_parents": 6})
    space = BayesianAutoConfigurator.space_from_spec(spec, include_global=True)
    assert space["pop_size"][0] == "log_int"
    bo = BayesianAutoConfigurator(space, lambda c: float(c["pop_size"]), seed=0)
    bo.configure(n_init=3, n_iter=0, seed=0)
    assert isinstance(bo.step()["pop_size"], int)
    with pytest.raises(RuntimeError):
        bo.refined_spec()

    # Verify theta_objective evaluates default values cleanly instead of merging back best.theta
    opt = PipelineMetaOptimizer(_prob(), inner_pop=20, inner_gen=4, seed=0)
    seen_max_parents = []
    orig_eval = opt._evaluate_many

    def spy_eval(inds):
        for ind in inds:
            seen_max_parents.append(ind.spec.resolved_theta()["max_parents"])
            ind.feasible, ind.quality, ind.runtime = True, 1.0, 0.1
            ind.metrics = {"quality": 1.0, "time": 0.1}

    opt._evaluate_many = spy_eval
    theta_obj = opt.theta_objective(spec, "quality")
    # Passing a PipelineSpec with max_parents reset to default (3 -> omitted from sp.theta)
    default_sp = spec.with_theta(max_parents=3)
    assert "max_parents" not in default_sp.theta
    theta_obj(default_sp)
    assert seen_max_parents[-1] == 3
    opt._evaluate_many = orig_eval


def test_report_handles_empty_pareto_and_infinite_evals():
    from pateda.pipelines.meta_optimizer import MetaResult, PipelineIndividual
    cfg = PipelineAutoConfigurator(_prob())
    spec = parse_derivation(["RandomInit", "Truncation", "LearnUMDA", "SampleFDA", "Elitist",
                             "MaxGenerations"])
    cfg._result = MetaResult(pareto_front=[], evaluated=[], objectives=("quality", "time"))
    rep = cfg.report()
    assert rep["best_pipeline"] is None and rep["best_by_metric"] == {}
    with pytest.raises(RuntimeError):
        cfg.step()

    ind = PipelineIndividual(spec, quality=0.5, runtime=0.1, feasible=True,
                             metrics={"quality": 0.5, "time": 0.1, "success": 0.0, "evals": float("inf")})
    cfg._result = MetaResult(pareto_front=[ind], evaluated=[ind], objectives=("success", "evals"))
    rep2 = cfg.report()
    assert "evals" not in rep2["best_by_metric"] and "success" in rep2["best_by_metric"]
