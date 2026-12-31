"""M6: analysis utilities for a pipeline meta-search."""
import json

import numpy as np
import pytest

from pateda.pipelines import (
    MetaProblem, PipelineIndividual, PipelineMetaOptimizer, leave_one_out_ablation,
    parameter_importance, terminal_cooccurrence, terminal_enrichment,
)
from pateda.pipelines.analysis import pipelines_of
from pateda.pipelines.grammar import parse_derivation

HEAD = ["RandomInit", "Truncation"]


def _synthetic(n=60, seed=0):
    """Pipelines whose quality is driven by the learner (LearnBMDA good) and by the
    selection ratio; everything else is noise."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        good = rng.random() < 0.5
        learner = "LearnBMDA" if good else "LearnUMDA"
        ratio = float(rng.uniform(0.1, 0.8))
        spec = parse_derivation(HEAD + [learner, "SampleFDA", "Elitist", "MaxGenerations"],
                                {"selection_ratio": ratio})
        ind = PipelineIndividual(spec, feasible=True)
        ind.quality = (0.6 if good else 0.2) + 0.3 * ratio + 0.02 * rng.normal()
        ind.runtime = 1.0
        out.append(ind)
    return out


def test_enrichment_finds_the_driving_terminal():
    rows = terminal_enrichment(_synthetic(), "quality", top_frac=0.25, n_perm=500)
    top = rows[0]
    assert top["terminal"] in ("LearnBMDA", "LearnUMDA")
    bmda = next(r for r in rows if r["terminal"] == "LearnBMDA")
    assert bmda["log_odds"] > 1.0 and bmda["p_value"] < 0.01
    assert all(r["terminal"] != "Elitist" for r in rows)              # in every pipeline: no contrast


def test_enrichment_respects_metric_direction():
    inds = _synthetic()
    for i in inds:
        i.metrics = {"evals": 100.0 if i.spec.learner == "LearnBMDA" else 900.0}
    rows = terminal_enrichment(inds, "evals", top_frac=0.25, n_perm=300)
    assert next(r for r in rows if r["terminal"] == "LearnBMDA")["log_odds"] > 1.0   # fewer evals = better


def test_cooccurrence_lift():
    inds = _synthetic(80)
    res = terminal_cooccurrence(inds, "quality", top_frac=0.3)
    names = res["terminals"]
    a, b = names.index("LearnBMDA"), names.index("SampleFDA")
    assert res["count"][a, a] == res["count"][a, b] > 0
    assert res["lift"][a, b] == pytest.approx(1.0)                     # SampleFDA is in all
    assert res["count"].shape == (len(names), len(names))


def test_parameter_importance_ranks_the_selection_ratio():
    rows = parameter_importance(_synthetic(80), "quality", n_trees=60)
    assert rows[0]["parameter"] == "selection_ratio"
    assert rows[0]["fanova"] > 0.5 and rows[0]["rf_importance"] > 0.5


def test_pipelines_of_reads_a_log(tmp_path):
    prob = MetaProblem(fitness=lambda x: float(np.sum(x)), n_vars=8, cardinality=np.full(8, 2),
                       optimum=8.0, name="om8")
    log = tmp_path / "log.jsonl"
    opt = PipelineMetaOptimizer(prob, inner_pop=30, inner_gen=3, meta_pop=4, meta_gens=1,
                                seed=1, log_path=str(log))
    res = opt.optimize(verbose=False)
    got = pipelines_of(str(log))
    assert len(got) == len(res.evaluated)
    assert all(g.metrics.get("success") is not None for g in got if g.feasible)


def test_leave_one_out_ablation_rows():
    prob = MetaProblem(fitness=lambda x: float(np.sum(x)), n_vars=10, cardinality=np.full(10, 2),
                       optimum=10.0)
    opt = PipelineMetaOptimizer(prob, inner_pop=30, inner_gen=15, n_eval_seeds=2, budget=400,
                                objectives="success_evals", seed=0)
    spec = parse_derivation(HEAD + ["LearnUMDA", "SampleFDA", "Elitist", "DHC", "RandomReset",
                                    "MaxGenerations"], {"selection_ratio": 0.5, "ls_budget": 50})
    rows = leave_one_out_ablation(opt, spec)
    comps = [r["component"] for r in rows]
    assert set(comps) == {"local_opt=DHC", "mutation=RandomReset", "theta:selection_ratio=0.5",
                          "theta:ls_budget=50"}
    for r in rows:
        assert "delta_success" in r and "delta_evals" in r
        assert np.isfinite(r["delta_success"]) or not r["feasible"]


def test_parameter_importance_fanova_bounded_and_ignores_unvaried_params():
    inds = []
    for k in range(50):
        is_ebna = k < 5
        learner = "LearnEBNA" if is_ebna else "LearnUMDA"
        sampler = "SampleBN" if is_ebna else "SampleFDA"
        spec = parse_derivation(HEAD + [learner, sampler, "Elitist", "MaxGenerations"])
        ind = PipelineIndividual(spec, feasible=True, quality=0.9 if is_ebna else 0.1, runtime=1.0)
        inds.append(ind)
    rows = parameter_importance(inds, "quality", n_trees=40)
    assert all(0.0 <= r["fanova"] <= 1.0 for r in rows)
    assert all(r["fanova"] == 0.0 and r["rf_importance"] == 0.0 for r in rows)


def test_pipelines_of_skips_blank_and_truncated_lines_and_ablation_disables_racing(tmp_path):
    log = tmp_path / "dirty.jsonl"
    prob = MetaProblem(fitness=lambda x: float(np.sum(x)), n_vars=8, cardinality=np.full(8, 2),
                       optimum=8.0, name="om8")
    opt = PipelineMetaOptimizer(prob, inner_pop=25, inner_gen=15, n_eval_seeds=4, budget=400,
                                racing=True, objectives="success_evals", seed=0, log_path=str(log))
    spec = parse_derivation(HEAD + ["LearnUMDA", "SampleFDA", "Elitist", "DHC", "MaxGenerations"],
                            {"selection_ratio": 0.5})
    rows = leave_one_out_ablation(opt, spec)
    assert opt.racing is True                                 # racing flag restored
    assert len(rows) == 2
    assert all(i.metrics.get("n_seeds") == 4 for i in opt._all.values() if i.feasible)

    with open(log, "a") as fh:
        fh.write("\n   \n{truncated_json\n")
    got = pipelines_of(str(log))
    assert len(got) == len(opt._all)

    with pytest.raises(ValueError):
        leave_one_out_ablation(opt, spec, metrics=["bogus"])
    with pytest.raises(ValueError):
        terminal_enrichment(_synthetic(), top_frac=0.0)
    with pytest.raises(ValueError):
        terminal_enrichment(_synthetic(), n_perm=-1)
