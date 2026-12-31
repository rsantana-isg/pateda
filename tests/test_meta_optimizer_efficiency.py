"""PipelineMetaOptimizer efficiency (roadmap 2.3): batch fitness, worker thread pinning,
adaptive straggler timeout."""
import os
import time

import numpy as np
import pytest

from pateda.pipelines import meta_optimizer as mo
from pateda.pipelines.meta_optimizer import (
    MetaProblem, PipelineMetaOptimizer, _BatchFitness, _parallel_evaluate, _pin_worker_threads)


def onemax(x):
    return float(np.sum(x))


def onemax_pop(P):
    return np.sum(P, axis=1).astype(float)


def test_batch_fitness_wrapper_matches_scalar_and_pickles():
    import pickle
    bf = _BatchFitness(onemax, onemax_pop)
    P = np.random.default_rng(0).integers(0, 2, (7, 9))
    np.testing.assert_array_equal(bf.evaluate_population(P), [onemax(r) for r in P])
    assert bf(P[0]) == onemax(P[0])
    pickle.loads(pickle.dumps(bf))
    # a (m, k) multi-column batch objective is reduced to its first objective
    bf2 = _BatchFitness(onemax, lambda P: np.column_stack([P.sum(1), -P.sum(1)]))
    np.testing.assert_array_equal(bf2.evaluate_population(P), P.sum(1))


def test_worker_payload_with_batch_objective_runs_inner_eda():
    from pateda.pipelines.grammar import sample_derivation, parse_derivation
    opt = PipelineMetaOptimizer(
        MetaProblem(fitness=onemax, n_vars=12, cardinality=np.full(12, 2), optimum=12.0,
                    fitness_population=onemax_pop),
        inner_pop=30, inner_gen=4, meta_pop=2, meta_gens=1, seed=0)
    spec = opt._random_spec()
    q, t, ok = mo._evaluate_spec_worker(opt._payload(spec))[:3]
    assert ok and 0.0 < q <= 1.0
    # Same pipeline without the batch objective.  (Not asserted equal: the LearnIntFDA /
    # SampleIntFDA pipeline drawn by this seed is itself not reproducible between runs --
    # a pre-existing issue independent of the batch path; trajectory identity of the batch
    # path is tested at EDA level in test_batch_evaluation_tracker.)
    opt2 = PipelineMetaOptimizer(
        MetaProblem(fitness=onemax, n_vars=12, cardinality=np.full(12, 2), optimum=12.0),
        inner_pop=30, inner_gen=4, meta_pop=2, meta_gens=1, seed=0)
    q2, _, ok2 = mo._evaluate_spec_worker(opt2._payload(spec))[:3]
    assert ok2 and 0.0 < q2 <= 1.0


def test_pin_worker_threads_sets_env(monkeypatch):
    for v in mo._PIN_THREAD_VARS:
        monkeypatch.setenv(v, "8")
    _pin_worker_threads()
    assert all(os.environ[v] == "1" for v in mo._PIN_THREAD_VARS)
    from pateda._accelerated._threads import resolve_num_threads
    assert resolve_num_threads(0) == 1                # pateda kernels see the cap


def _sleepy(payload):
    time.sleep(payload)
    return (1.0, float(payload), True)


def test_straggler_is_cut_by_adaptive_timeout(monkeypatch):
    monkeypatch.setattr(mo, "_evaluate_spec_worker", _sleepy)
    payloads = [0.05] * 5 + [30.0]                    # five fast tasks and one straggler
    t = time.time()
    res = _parallel_evaluate(payloads, n_jobs=3, timeout=60.0, straggler_factor=10.0,
                             straggler_min_done=0.5, straggler_floor=0.5)
    dt = time.time() - t
    assert dt < 10.0, f"straggler not cut ({dt:.1f}s)"
    assert [r[2] for r in res] == [True] * 5 + [False]
    assert res[-1][0] == float("-inf")


def test_without_straggler_factor_fixed_timeout_still_applies(monkeypatch):
    monkeypatch.setattr(mo, "_evaluate_spec_worker", _sleepy)
    t = time.time()
    res = _parallel_evaluate([0.05, 30.0], n_jobs=2, timeout=1.5)
    assert time.time() - t < 8.0 and [r[2] for r in res] == [True, False]
