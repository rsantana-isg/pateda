"""G2 (parameterised terminals) and G3 (spec serialisation) of PATEDA_CHANGE_REQUESTS.md."""
import json

import numpy as np
import pytest

from pateda.pipelines import (
    TERMINALS, PipelineSpec, ParamSpec, build_pipeline, build_components,
    parse_derivation, sample_derivation, terminals_to_candidate, as_spec,
)

N = 16
CARD = np.full(N, 2)
BASE = ["RandomInit", "Truncation", "LearnEBNA", "SampleBN", "Elitist", "MaxGenerations"]


def onemax(x):
    return float(np.sum(x))


def _run(spec, seed=5, pop=40, gens=6):
    eda, sp = build_pipeline(spec, N, onemax, CARD, pop_size=pop, n_gen=gens, random_seed=seed)
    stats, _ = eda.run(verbose=False)
    return list(stats.best_fitness), eda, sp


def test_every_random_derivation_round_trips():
    rng = np.random.default_rng(0)
    for _ in range(80):
        sp = parse_derivation(sample_derivation(rng))
        assert PipelineSpec.from_dict(sp.to_dict()) == sp
        assert PipelineSpec.from_string(sp.to_string()) == sp


def test_round_trip_with_theta_and_json():
    sp = parse_derivation(BASE, {"selection_ratio": 0.5, "max_parents": 4, "pop_size": 60})
    assert PipelineSpec.from_dict(json.loads(json.dumps(sp.to_dict()))) == sp
    assert PipelineSpec.from_string(sp.to_string()) == sp
    assert sp.to_string() == ("RandomInit Truncation LearnEBNA SampleBN Elitist MaxGenerations "
                              "max_parents=4 pop_size=60 selection_ratio=0.5")


def test_rebuilt_pipeline_reproduces_the_run():
    sp = parse_derivation(BASE, {"selection_ratio": 0.5, "max_parents": 4})
    ref, _, _ = _run(sp)
    assert _run(sp.to_string())[0] == ref
    assert _run(sp.to_dict())[0] == ref


def test_theta_reaches_the_components():
    sp = parse_derivation(["RandomInit", "Tournament", "LearnBOA", "SampleBN", "Elitist",
                           "MaxGenerations"], {"tournament_size": 5, "max_parents": 2})
    comps = build_components(sp, 30, 5)
    assert comps.selection.tournament_size == 5
    assert comps.learning.max_parents == 2
    sp2 = parse_derivation(["RandomInit", "Truncation", "LearnUMDA", "SampleFDA", "Elitist",
                            "DHC", "RandomReset", "MaxGenerations"],
                           {"ls_fraction": 0.5, "ls_budget": 100, "mutation_prob": 0.2,
                            "laplace_alpha": 0.5, "selection_ratio": 0.6})
    c2 = build_components(sp2, 30, 5)
    assert c2.local_opt.subset_fraction == 0.5
    assert c2.mutation.mutation_prob == 0.2
    assert c2.selection.ratio == 0.6


def test_empty_theta_reproduces_historical_defaults():
    comps = build_components(parse_derivation(BASE), 30, 5)
    assert comps.selection.ratio == 0.3 and comps.learning.max_parents == 3
    rtr = parse_derivation(["RandomInit", "Truncation", "LearnUMDA", "SampleFDA", "Generational",
                            "DHC", "MaxGenerations"])
    c = build_components(rtr, 30, 5)
    assert c.local_opt.subset_fraction == 0.2


def test_theta_is_normalised():
    sp = parse_derivation(BASE, {"selection_ratio": 0.3,       # == default -> dropped
                                 "ls_fraction": 0.9,           # inactive here -> dropped
                                 "max_parents": 99})           # clipped to the range
    assert sp.theta == {"max_parents": 8}
    with pytest.raises(ValueError):
        parse_derivation(BASE, {"max_parentz": 3})             # typo guard
    with pytest.raises(ValueError):
        PipelineSpec.from_string("RandomInit Truncation LearnEBNA SampleBN Elitist "
                                 "MaxGenerations bogus=1")


def test_pop_size_and_n_gen_override():
    sp = parse_derivation(BASE, {"pop_size": 24, "n_gen": 3})
    eda, _ = build_pipeline(sp, N, onemax, CARD, pop_size=100, n_gen=50, random_seed=1)
    assert eda.pop_size == 24 and eda.components.stop_condition.max_gen == 3


def test_schema_exposes_active_parameters():
    sp = parse_derivation(BASE)
    names = {p.name for p in sp.param_schema()}
    assert {"pop_size", "n_gen", "selection_ratio", "max_parents", "laplace_alpha"} <= names
    assert "ls_fraction" not in names
    assert sp.resolved_theta()["selection_ratio"] == 0.3
    p = TERMINALS["Truncation"].params[0]
    assert isinstance(p, ParamSpec) and p.low < p.default < p.high
    assert 0.05 <= p.sample(np.random.default_rng(0)) <= 0.9


def test_candidate_record():
    c = terminals_to_candidate(BASE, {"max_parents": 5})
    assert c["id"] == as_spec(BASE).with_theta(max_parents=5).to_string()
    assert c["terminals"] == BASE and c["theta"] == {"max_parents": 5}
    assert c["resolved_theta"]["max_parents"] == 5
    json.dumps(c)                                              # serialisable


def test_max_evaluations_terminal_builds():
    sp = parse_derivation(["RandomInit", "Truncation", "LearnUMDA", "SampleFDA", "Elitist",
                           "MaxEvaluations"], {"max_evaluations": 123})
    assert build_components(sp, 20, 5).stop_condition.max_evaluations == 123


def test_resolved_theta_and_reset_global_to_none_round_trip():
    sp = parse_derivation(BASE, {"pop_size": 50, "max_parents": 4})
    reset = sp.with_theta(pop_size=None)
    assert "pop_size" not in reset.theta and reset.theta == {"max_parents": 4}
    assert reset.terminals == reset.active_terminals()
    rebuilt = parse_derivation(BASE, reset.resolved_theta())
    assert rebuilt == reset


def test_from_dict_and_as_spec_validation_and_int_sampling_uniformity():
    bad_d = parse_derivation(BASE).to_dict()
    bad_d["learner"] = "NoSuchLearner"
    bad_d["theta"] = {"selection_ratio": 0.5}
    with pytest.raises(ValueError):
        PipelineSpec.from_dict(bad_d)
    bad_ops = parse_derivation(BASE).to_dict()
    bad_ops["operators"] = "ArchiveLearning"
    with pytest.raises(ValueError):
        PipelineSpec.from_dict(bad_ops)
    with pytest.raises(ValueError):
        as_spec(["RandomInit", "Truncation"])

    p = ParamSpec("k", "int", 1, 3, False, 2)
    rng = np.random.default_rng(0)
    draws = [p.sample(rng) for _ in range(3000)]
    counts = {v: draws.count(v) for v in (1, 2, 3)}
    assert all(850 < c < 1150 for c in counts.values())


def test_discrete_sa_is_budgeted_fast_and_deterministic():
    import time
    sp = parse_derivation(
        ["RandomInit", "Truncation", "LearnUMDA", "SampleFDA", "Generational",
         "DiscreteSA", "MaxGenerations"],
        {"ls_fraction": 0.2, "ls_budget": 200},
    )
    comps = build_components(sp, 40, 3)
    assert comps.local_opt.subset_fraction == pytest.approx(0.2)
    assert comps.local_opt.evaluation_budget == 200
    t0 = time.perf_counter()
    b1, _, _ = _run(sp, seed=7, pop=40, gens=3)
    dt = time.perf_counter() - t0
    b2, _, _ = _run(sp, seed=7, pop=40, gens=3)
    assert dt < 2.0                                            # was ~40s before budgeting/optimisation
    assert b1 == b2                                            # accepts_rng -> deterministic
