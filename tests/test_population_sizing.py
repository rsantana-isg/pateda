"""Population sizing driver (roadmap 6.4): protocol mechanics + CI smoke on OneMax / Trap-5."""
import json

import numpy as np
import pytest

from pateda.algorithms.discrete import FDA, UMDA
from pateda.benchmarks import (RunResult, config_run_fn, eda_run_fn,
                               find_optimal_population_size)
from pateda.functions import onemax


def _fake(threshold):
    """success iff pop_size >= threshold (deterministic) with FEV = 10 * pop_size"""
    def run(pop, seed, budget):
        return RunResult(pop >= threshold, 10 * pop if pop >= threshold else budget)
    return run


def test_protocol_finds_the_threshold_by_scan_and_bisection():
    res = find_optimal_population_size(_fake(100), n_runs=5, required_success=5,
                                       sizes=(32, 64, 128, 256), n_repeats=3, final_runs=5, seed=1)
    assert res.successful and res.n_est == [128, 128, 128]
    assert 100 <= res.n_opt <= 104                       # bisection tolerance max(2, 2%)
    assert res.success_rate == 1.0 and res.corrected_fev == pytest.approx(10 * res.n_opt)
    assert res.interdecile_fev == (10 * res.n_opt, 10 * res.n_opt)
    assert {e["phase"] for e in res.log} == {"scan", "bisect", "final"}


def test_unsuccessful_when_no_size_reaches_the_optimum():
    res = find_optimal_population_size(_fake(10 ** 9), n_runs=4, required_success=4,
                                       sizes=(32, 64), n_repeats=2, final_runs=4)
    assert not res.successful and res.n_opt is None and "unsuccessful" in res.summary()
    assert res.n_runs_total == sum(e["runs"] for e in res.log) and res.n_runs_total > 0


def test_map_fn_used_in_final_runs():
    map_calls = []

    def tracking_map(fn, items):
        items = list(items)
        map_calls.append(len(items))
        return [fn(x) for x in items]

    res = find_optimal_population_size(_fake(32), n_runs=3, required_success=3,
                                       sizes=(32,), n_repeats=1, final_runs=7,
                                       bisection_tol=10.0, map_fn=tracking_map)
    assert res.successful and 7 in map_calls


def test_corrected_fev_divides_by_success_rate():
    calls = {"n": 0}

    def flaky(pop, seed, budget):                        # 50% success at every size
        calls["n"] += 1
        return RunResult(calls["n"] % 2 == 0, 1000)
    res = find_optimal_population_size(flaky, n_runs=4, required_success=1, sizes=(32,),
                                       n_repeats=1, final_runs=20, bisection_tol=10.0)
    assert res.success_rate == pytest.approx(0.5)
    assert res.corrected_fev == pytest.approx(res.mean_fev / 0.5)


def test_reproducible_for_a_given_seed_and_early_stop_saves_runs():
    r = np.random.default_rng

    def noisy(pop, seed, budget):                        # success prob grows with the size
        return RunResult(r(seed).random() < min(0.999, pop / 400), 100 + pop)
    kw = dict(n_runs=10, required_success=9, sizes=(32, 64, 128, 256, 512, 1024), n_repeats=2,
              final_runs=10)
    a = find_optimal_population_size(noisy, seed=3, **kw)
    b = find_optimal_population_size(noisy, seed=3, **kw)
    assert a.n_opt == b.n_opt and a.final_evaluations == b.final_evaluations
    assert any(e["runs"] < 10 for e in a.log)            # a failing size is abandoned early


def test_argument_validation():
    with pytest.raises(ValueError):
        find_optimal_population_size(_fake(1), n_runs=5, required_success=6)


# ---------------- CI smoke tests on real EDAs (reduced protocol) ---------------------
def test_onemax_n40_umda_minimal_population():
    n = 40

    def factory(pop, seed, budget):
        return UMDA(n_vars=n, cardinality=2, fitness_func=onemax, pop_size=pop,
                    n_gen=max(1, budget // pop), selection_ratio=0.5, random_seed=seed)
    res = find_optimal_population_size(eda_run_fn(factory, optimum=n), n_runs=10, required_success=9,
                                       eval_budget=4000, sizes=(8, 16, 32, 64, 128), n_repeats=1,
                                       final_runs=10, seed=0)
    assert res.successful and 12 <= res.n_opt <= 128      # OneMax: small populations suffice
    # the final runs are an independent sample at the minimal size: success rate is
    # typically below the 90% used to find it, which is why FEV is divided by it
    assert res.success_rate >= 0.4 and res.corrected_fev < 4000 / 0.4


def test_trap5_n25_fda_with_true_blocks_needs_a_moderate_population():
    n, k = 25, 5
    cliques = np.array([[0, k] + list(range(s, s + k)) for s in range(0, n, k)])
    from pateda.functions import get_function
    trap = get_function("trap")
    opt = float(n)

    def factory(pop, seed, budget):
        return FDA(n_vars=n, cardinality=2, fitness_func=trap, cliques=cliques, pop_size=pop,
                   n_gen=max(1, budget // pop), random_seed=seed)
    res = find_optimal_population_size(eda_run_fn(factory, optimum=opt), n_runs=8, required_success=7,
                                       eval_budget=12000, sizes=(16, 32, 64, 128, 256), n_repeats=1,
                                       final_runs=6, seed=0)
    assert res.successful
    onemax_n = res.n_opt
    assert onemax_n >= 32                                 # deceptive blocks need more than OneMax


def test_config_run_fn_and_script(tmp_path):
    cfg = {"problem": {"name": "onemax", "n_vars": 16, "cardinality": 2},
           "algorithm": {"name": "UMDA", "params": {"selection_ratio": 0.5}}}
    run = config_run_fn(cfg, optimum=16)
    r = run(64, 1, 5000)
    assert isinstance(r, RunResult) and r.success and 0 < r.evaluations <= 5000
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location(
        "population_sizing_script",
        os.path.join(os.path.dirname(__file__), "..", "scripts", "population_sizing.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    c = tmp_path / "c.json"
    c.write_text(json.dumps(cfg))
    out = tmp_path / "o.json"
    assert mod.main(["x", "1", str(c), "16", str(out), "6", "5", "5000", "1", "6"]) == 0
    data = json.loads(out.read_text())
    assert data["successful"] and data["seed"] == 1 and data["n_opt"] >= 8
    assert mod.main(["x", "1", str(c), "16", str(out)]) == 0      # skips existing
