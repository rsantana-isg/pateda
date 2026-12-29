"""EDA.from_config and pateda-bench (roadmap 2.4)."""
import json

import numpy as np
import pytest

from pateda import EDA
from pateda.algorithms.continuous import GaussianUMDA
from pateda.algorithms.discrete import CUMDA, EBNA, UMDA, TreeEDA
from pateda.cli import main
from pateda.config import (ConfigError, algorithm_registry, build_algorithm, dump_config,
                           load_config, validate_config)
from pateda.functions import onemax
from pateda.functions.continuous import CONTINUOUS_FUNCTIONS

N = 16


def _same(a, b):
    sa, sb = a[0], b[0]
    assert sa.best_fitness == sb.best_fitness
    assert sa.mean_fitness == sb.mean_fitness
    np.testing.assert_array_equal(sa.best_individual, sb.best_individual)


def _neg(f):
    return lambda x: -float(f(x))


CASES = [
    ("UMDA", UMDA, {"pop_size": 60, "n_gen": 8, "random_seed": 4},
     {"name": "onemax", "n_vars": N, "cardinality": 2}, lambda: onemax),
    ("TreeEDA", TreeEDA, {"pop_size": 60, "n_gen": 8, "alpha": 0.5, "random_seed": 4},
     {"name": "deceptive3", "n_vars": N - 1, "cardinality": 2}, None),
    ("EBNA", EBNA, {"pop_size": 60, "n_gen": 5, "max_parents": 2, "random_seed": 4},
     {"name": "onemax", "n_vars": 12, "cardinality": 2}, lambda: onemax),
    ("CUMDA", CUMDA, {"pop_size": 60, "n_gen": 8, "n_ones": 5, "method": "choice", "random_seed": 4},
     {"name": "onemax", "n_vars": N, "cardinality": 2}, lambda: onemax),
]


@pytest.mark.parametrize("name,cls,params,problem,fit", CASES, ids=[c[0] for c in CASES])
def test_algorithm_roundtrip_is_bit_identical(name, cls, params, problem, fit):
    from pateda.functions import get_function
    fitness = get_function(problem["name"])
    cfg = {"schema_version": 1, "problem": problem, "algorithm": {"name": name, "params": params}}
    cfg = json.loads(dump_config(cfg))                       # through JSON text
    direct = cls(n_vars=problem["n_vars"], cardinality=2, fitness_func=fitness, **params).run()
    via = EDA.from_config(cfg).run()
    _same(direct, via)
    assert EDA.from_config(cfg).config == cfg


def test_gaussian_roundtrip_with_minimisation_sense():
    params = {"pop_size": 60, "n_gen": 8, "random_seed": 4}
    cfg = {"problem": {"name": "sphere", "n_vars": 5, "bounds": [-5.0, 5.0]},
           "algorithm": {"name": "GaussianUMDA", "params": params}}
    direct = GaussianUMDA(n_vars=5, bounds=(-5.0, 5.0),
                          fitness_func=_neg(CONTINUOUS_FUNCTIONS["sphere"]), **params).run()
    _same(direct, EDA.from_config(cfg).run())


def test_component_pipeline_equals_hand_built_eda():
    from pateda.core.components import EDAComponents
    from pateda.learning.umda import LearnUMDA
    from pateda.replacement import ElitistReplacement
    from pateda.sampling.fda import SampleFDA
    from pateda.seeding import RandomInit
    from pateda.selection import TruncationSelection
    from pateda.stop_conditions import MaxGenerations
    comps = EDAComponents(seeding=RandomInit(), selection=TruncationSelection(ratio=0.5),
                          learning=LearnUMDA(alpha=1.0), sampling=SampleFDA(n_samples=60),
                          replacement=ElitistReplacement(n_elite=1),
                          stop_condition=MaxGenerations(8))
    direct = EDA(60, N, onemax, np.full(N, 2), comps, random_seed=7).run()
    cfg = json.loads(dump_config({
        "problem": {"name": "onemax", "n_vars": N, "cardinality": 2},
        "eda": {"pop_size": 60, "random_seed": 7, "components": {
            "seeding": "RandomInit",
            "selection": {"class": "TruncationSelection", "params": {"ratio": 0.5}},
            "learning": {"class": "LearnUMDA", "params": {"alpha": 1.0}},
            "sampling": {"class": "SampleFDA", "params": {"n_samples": 60}},
            "replacement": {"class": "ElitistReplacement", "params": {"n_elite": 1}},
            "stop_condition": {"class": "MaxGenerations", "params": {"max_gen": 8}}}}}))
    _same(direct, EDA.from_config(cfg).run())


def test_fitness_func_callable_and_numpy_roundtrip(tmp_path):
    cfg = {"fitness_func": onemax, "n_vars": N, "cardinality": 2,
           "algorithm": {"name": "UMDA", "params": {"pop_size": 30, "n_gen": 3, "random_seed": 1}}}
    assert EDA.from_config(cfg).run()[0].best_fitness_overall >= N // 2
    p = tmp_path / "c.json"
    dump_config({"a": np.arange(3), "b": np.float64(1.5)}, str(p))
    assert load_config(str(p)) == {"a": [0, 1, 2], "b": 1.5}


@pytest.mark.parametrize("bad,msg", [
    ({"problem": {"name": "onemax", "n_vars": 5}, "algorithm": {"name": "Nope"}}, "unknown algorithm"),
    ({"problem": {"name": "onemax", "n_vars": 5}}, "exactly one"),
    ({"schema_version": 2, "problem": {"name": "onemax", "n_vars": 5},
      "algorithm": {"name": "UMDA"}}, "schema_version"),
    ({"problem": {"name": "onemax", "n_vars": 5}, "eda": {"components": {}}}, "required"),
    ({"problem": {"name": "onemax", "n_vars": 5},
      "eda": {"components": {"bogus": "X"}}}, "unknown component kinds"),
    ({"algorithm": {"name": "UMDA"}}, "problem"),
])
def test_validation_errors(bad, msg):
    with pytest.raises(ConfigError, match=msg):
        validate_config(bad)


def test_class_and_dotted_path_restrictions():
    cfg = {"problem": {"name": "onemax", "n_vars": 5, "cardinality": 2},
           "eda": {"components": {
               "seeding": "RandomInit", "selection": "TruncationSelection",
               "learning": {"class": "os:system"}, "sampling": "SampleFDA",
               "stop_condition": {"class": "MaxGenerations", "params": {"max_gen": 2}}}}}
    with pytest.raises(ConfigError, match="restricted to the pateda namespace"):
        EDA.from_config(cfg)
    cfg["eda"]["components"]["learning"] = {"class": "LearnNothing"}
    with pytest.raises(ConfigError, match="unknown learning class"):
        EDA.from_config(cfg)


def test_registry_covers_the_published_classes():
    reg = algorithm_registry()
    for n in ("UMDA", "TreeEDA", "EBNA", "CUMDA", "GaussianUMDA", "MNFDA", "BOA"):
        assert n in reg


# ------------------------------------------------------------------ CLI
def test_cli_list_example_validate(tmp_path, capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "UMDA" in out and "onemax" in out and "LearnUMDA" in out
    assert main(["example", "umda"]) == 0
    assert json.loads(capsys.readouterr().out)["algorithm"]["name"] == "UMDA"
    assert main(["example", "components"]) == 0
    cfg = json.loads(capsys.readouterr().out)
    p = tmp_path / "ex.json"
    p.write_text(json.dumps(cfg))
    assert main(["validate", str(p)]) == 0
    p.write_text(json.dumps({"problem": {"name": "onemax", "n_vars": 3}}))
    assert main(["validate", str(p)]) == 1


def test_cli_run_writes_log_skips_existing_and_overrides_seed(tmp_path, capsys):
    cfg = {"problem": {"name": "onemax", "n_vars": 20, "cardinality": 2},
           "algorithm": {"name": "UMDA", "params": {"pop_size": 40, "n_gen": 6, "random_seed": 999}}}
    c = tmp_path / "c.json"
    c.write_text(json.dumps(cfg))
    out = tmp_path / "o.json"
    assert main(["5", str(c), str(out)]) == 0
    text = capsys.readouterr().out
    assert "Seed:" in text and "Population Size:  40" in text and "new best" in text
    log = json.loads(out.read_text())
    assert log["seed"] == 5 and log["config"]["algorithm"]["params"]["random_seed"] == 5
    assert len(log["best_fitness_by_generation"]) == 7 and log["n_evaluations"] == 40 * 7
    direct = UMDA(n_vars=20, cardinality=2, fitness_func=onemax, pop_size=40, n_gen=6,
                  random_seed=5).run()[0]
    assert log["best_fitness"] == direct.best_fitness_overall
    mtime = out.stat().st_mtime_ns
    assert main(["5", str(c), str(out)]) == 0 and out.stat().st_mtime_ns == mtime
    assert "skipping" in capsys.readouterr().out


def test_cli_minimisation_reports_objective_in_original_sense(tmp_path):
    cfg = {"problem": {"name": "sphere", "n_vars": 4, "bounds": [-5.0, 5.0]},
           "algorithm": {"name": "GaussianUMDA", "params": {"pop_size": 40, "n_gen": 6}}}
    c, o = tmp_path / "c.json", tmp_path / "o.json"
    c.write_text(json.dumps(cfg))
    assert main(["1", str(c), str(o)]) == 0
    log = json.loads(o.read_text())
    assert log["sense"] == "min" and log["best_objective"] == pytest.approx(-log["best_fitness"])
    assert log["best_objective"] >= 0


def test_cli_help_and_bad_usage(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0 and "pateda-bench" in capsys.readouterr().out
    assert main([]) == 2
    with pytest.raises(SystemExit):
        main(["notaseed", "x.json"])


@pytest.mark.parametrize("make", [
    lambda: TreeEDA(n_vars=15, cardinality=2, fitness_func=onemax, pop_size=60, n_gen=8, random_seed=4),
    lambda: __import__("pateda.algorithms.discrete", fromlist=["x"]).TreeEDAR(
        n_vars=15, cardinality=2, fitness_func=onemax, pop_size=60, n_gen=8, random_seed=4),
    lambda: __import__("pateda.algorithms.discrete", fromlist=["x"]).IntFDA(
        n_vars=15, cardinality=8, fitness_func=onemax, pop_size=60, n_gen=8, random_seed=4),
], ids=["TreeEDA", "TreeEDAR", "IntFDA"])
def test_tree_learners_reproducible_for_fixed_seed(make):
    """Regression: tie-breaking used the global numpy RNG, so TreeEDA ignored random_seed."""
    a, b = make().run()[0], make().run()[0]
    assert a.mean_fitness == b.mean_fitness and a.best_fitness == b.best_fitness
