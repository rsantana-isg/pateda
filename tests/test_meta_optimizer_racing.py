"""M4 (racing, JSONL log, resume) and M5 (staged mode, 3 objectives) of the change requests."""
import json

import numpy as np
import pytest

from pateda.pipelines import MetaProblem, PipelineMetaOptimizer, PipelineSpec
from pateda.pipelines import meta_optimizer as mo
from pateda.pipelines.grammar import parse_derivation

UMDA = ["RandomInit", "Truncation", "LearnUMDA", "SampleFDA", "Elitist", "MaxGenerations"]
TREE = ["RandomInit", "Truncation", "LearnTreeModel", "SampleFDA", "Elitist", "MaxGenerations"]


def onemax(x):
    return float(np.sum(x))


def _prob(n=10):
    return MetaProblem(fitness=onemax, n_vars=n, cardinality=np.full(n, 2), optimum=float(n),
                       name=f"onemax{n}")


def _opt(**kw):
    base = dict(inner_pop=30, inner_gen=40, n_eval_seeds=4, budget=600, seed=0, meta_pop=6,
                meta_gens=1)
    base.update(kw)
    return PipelineMetaOptimizer(_prob(), **base)


def _inds(*terms):
    return [mo.PipelineIndividual(parse_derivation(t)) for t in terms]


def test_rung_schedule():
    assert _opt(racing=False)._rung_schedule() == [4]
    assert _opt(racing=True)._rung_schedule() == [1, 2, 4]
    assert _opt(racing=True, n_eval_seeds=8, racing_eta=3)._rung_schedule() == [1, 3, 8]
    assert _opt(racing=True, n_eval_seeds=1)._rung_schedule() == [1]


def test_racing_spends_fewer_seeds_on_losers_and_full_seeds_on_winner():
    pop = _inds(UMDA, TREE, ["RandomInit", "Truncation", "LearnMIMIC", "SampleFDA", "Elitist",
                             "MaxGenerations"],
                ["RandomInit", "Truncation", "LearnPBIL", "SampleFDA", "Elitist", "MaxGenerations"])
    opt = _opt(racing=True, objectives="success_evals")
    opt._evaluate_many(pop)
    seeds = sorted(i.metrics["n_seeds"] for i in pop if i.feasible)
    assert seeds[-1] == 4 and seeds[0] < 4                  # someone was eliminated early
    full = _opt(racing=False, objectives="success_evals")
    pop2 = _inds(UMDA, TREE)
    full._evaluate_many(pop2)
    assert all(i.metrics["n_seeds"] == 4 for i in pop2)


def test_racing_merged_runs_equal_a_direct_evaluation():
    spec = parse_derivation(UMDA)
    a = _opt(racing=True)
    ind = mo.PipelineIndividual(spec)
    a._evaluate_many([ind, mo.PipelineIndividual(parse_derivation(TREE))])
    if ind.metrics["n_seeds"] == 4:                          # survivor: rungs merged = one pass
        b = _opt(racing=False)
        ref = mo.PipelineIndividual(spec)
        b._evaluate_many([ref])
        assert ind.quality == pytest.approx(ref.quality)
        assert ind.metrics["success"] == ref.metrics["success"]
        assert ind.metrics["evals"] == ref.metrics["evals"]


def test_log_records_every_pipeline_with_theta_time_and_worker(tmp_path):
    log = tmp_path / "meta.jsonl"
    opt = _opt(log_path=str(log), objectives="success_evals")
    ind = mo.PipelineIndividual(parse_derivation(UMDA, {"selection_ratio": 0.5}))
    opt._evaluate_many([ind])
    rec = json.loads(log.read_text().splitlines()[0])
    assert PipelineSpec.from_dict(rec["spec"]) == ind.spec
    assert rec["theta"] == {"selection_ratio": 0.5} and rec["feasible"]
    assert rec["wall_time"] > 0 and isinstance(rec["worker"], int)
    assert set(rec["objectives"]) == {"quality", "success", "evals", "time"}
    assert "runs" not in rec["metrics"] and rec["config"] == opt._config_hash()


def test_resume_reloads_the_cache_and_skips_reevaluation(tmp_path):
    log = tmp_path / "meta.jsonl"
    first = _opt(log_path=str(log))
    ind = mo.PipelineIndividual(parse_derivation(UMDA))
    first._evaluate_many([ind])
    again = _opt(log_path=str(log), resume=True)
    assert len(again._cache) == 1
    ind2 = mo.PipelineIndividual(parse_derivation(UMDA))
    again._evaluate_many([ind2])
    assert (ind2.quality, ind2.runtime) == (ind.quality, ind.runtime)
    assert len(log.read_text().splitlines()) == 1             # nothing re-run, nothing re-logged
    other = _opt(log_path=str(log), resume=True, budget=700)    # different config -> no reuse
    assert len(other._cache) == 0


def test_staged_search_runs_two_stages_and_restores_objectives():
    opt = _opt(staged=True, objectives="evals_given_success", meta_gens=2, stage1_frac=0.5,
               n_eval_seeds=2)
    res = opt.optimize(verbose=False)
    assert opt.objectives == ("evals",) and res.objectives == ("evals",)
    assert len(res.history) == 2 and res.pareto_front
    with pytest.raises(ValueError):
        PipelineMetaOptimizer(MetaProblem(fitness=onemax, n_vars=6, cardinality=np.full(6, 2)),
                              staged=True)


def test_three_objective_search_end_to_end():
    opt = _opt(objectives=("quality", "evals", "time"), meta_gens=1, n_eval_seeds=1)
    res = opt.optimize(verbose=False)
    assert res.pareto_front
    qs = [i.quality for i in res.pareto_front]
    assert len(res.pareto_front) >= 1 and max(qs) <= 1.0


def test_resume_populates_evaluated_and_pareto_and_handles_rung_failures(tmp_path):
    log = tmp_path / "resume.jsonl"
    opt1 = _opt(log_path=str(log), meta_pop=3, meta_gens=0, n_eval_seeds=1, seed=0)
    res1 = opt1.optimize(verbose=False)
    assert res1.pareto_front

    opt2 = _opt(log_path=str(log), resume=True, meta_pop=3, meta_gens=0, n_eval_seeds=1, seed=0)
    res2 = opt2.optimize(verbose=False)
    assert len(res2.evaluated) >= len(res1.evaluated)
    assert res2.pareto_front and res2.best_quality.quality == pytest.approx(res1.best_quality.quality)

    # Rung 1 failure supersedes rung 0 success on reload
    log2 = tmp_path / "fail_rung.jsonl"
    opt_r = _opt(log_path=str(log2), racing=True, n_eval_seeds=4)
    ind = mo.PipelineIndividual(parse_derivation(UMDA))
    ind.feasible, ind.quality, ind.runtime = True, 1.0, 0.1
    ind.metrics = {"quality": 1.0, "time": 0.1, "success": 1.0, "evals": 100.0, "n_seeds": 1, "wall_time": 0.1}
    opt_r._log(ind, 0)
    ind.feasible, ind.quality, ind.runtime = False, float("-inf"), float("inf")
    ind.metrics = {"n_seeds": 2, "wall_time": 0.3}
    opt_r._log(ind, 1)
    with open(log2, "a") as fh:
        fh.write('{"config": "' + opt_r._config_hash() + '", "spec": ' + json.dumps(ind.spec.to_dict()) + '}\n')
    reloaded = _opt(log_path=str(log2), racing=True, resume=True, n_eval_seeds=4)
    assert reloaded._cache[ind.signature()][2] is False

    # Partial racing entry is ignored when resuming with racing=False
    log3 = tmp_path / "partial.jsonl"
    opt_p = _opt(log_path=str(log3), racing=True, n_eval_seeds=4)
    ind_p = mo.PipelineIndividual(parse_derivation(UMDA))
    ind_p.feasible, ind_p.quality, ind_p.runtime = True, 1.0, 0.1
    ind_p.metrics = {"quality": 1.0, "time": 0.1, "success": 1.0, "evals": 80.0, "n_seeds": 1}
    opt_p._log(ind_p, 0)
    reloaded_full = _opt(log_path=str(log3), racing=False, resume=True, n_eval_seeds=4)
    assert ind_p.signature() not in reloaded_full._cache


def test_racing_full_seed_dominates_partial_seed_and_three_tuple_worker():
    opt = _opt(racing=True, n_eval_seeds=4, objectives="evals_given_success")
    full_w = mo.PipelineIndividual(parse_derivation(UMDA), quality=1.0, runtime=0.2, feasible=True,
                                   metrics={"evals": 160.0, "n_seeds": 4})
    elim_b = mo.PipelineIndividual(parse_derivation(TREE), quality=1.0, runtime=0.1, feasible=True,
                                   metrics={"evals": 110.0, "n_seeds": 1})
    assert opt._dominates(full_w, elim_b) and not opt._dominates(elim_b, full_w)
    res = mo.MetaResult(pareto_front=[full_w], evaluated=[elim_b, full_w], objectives=("evals",))
    assert res.best_by("evals") is full_w

    # 3-tuple worker compatibility in _evaluate_many
    opt3 = _opt(racing=False, n_eval_seeds=1)
    opt3._run_payloads = lambda payloads: [(0.9, 0.05, True) for _ in payloads]
    i3 = mo.PipelineIndividual(parse_derivation(UMDA))
    opt3._evaluate_many([i3])
    assert i3.feasible and i3.quality == 0.9 and i3.runtime == 0.05

    # Config hash distinguishes different cardinalities
    p_bin = _prob(6)
    p_tern = MetaProblem(fitness=onemax, n_vars=6, cardinality=np.full(6, 3), optimum=6.0, name="onemax6")
    assert PipelineMetaOptimizer(p_bin)._config_hash() != PipelineMetaOptimizer(p_tern)._config_hash()

    # Staged validation
    with pytest.raises(ValueError):
        _opt(staged=True, stage1_frac=1.5)
    with pytest.raises(ValueError):
        _opt(staged=True, stage_margin=-0.1)
