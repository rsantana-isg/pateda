"""Batch ``evaluate_population`` hooks of the discrete benchmark objectives (Phase 1b, §2.3).

Every objective factory used by the runners must expose ``evaluate_population`` so that
``EDA.evaluate_fitness`` evaluates a generation in one call; the batch result must equal
the per-individual one (exactly for integer-valued functions, to 1e-12 otherwise).
"""
import importlib

import numpy as np
import pytest

from pateda.functions.discrete_binary import toy_functions as tf
# (the package re-exports a *function* named ``contiguous_block``, shadowing the module)
bnt = importlib.import_module("pateda.functions.discrete_binary.toy_functions.bimodal_noised_trap")
cb = importlib.import_module("pateda.functions.discrete_binary.toy_functions.contiguous_block")


def _pop(n, N=60, seed=0):
    return np.random.default_rng(seed).integers(0, 2, (N, n))


FACTORIES = [
    ("k_deceptive", lambda: tf.create_k_deceptive_function(3), 30),
    ("hiff_fn", lambda: tf.create_hiff_function(), 32),
    ("decep3", lambda: tf.create_decep3_function(), 30),
    ("cniah", lambda: tf.create_cniah_objective_function(4), 32),
    ("bimodal_noised", lambda: tf.create_bimodal_noised_trap_objective_function(), 40),
    ("contig", lambda: tf.create_contiguous_block_function(5), 30),
    ("contig_pen", lambda: tf.create_contiguous_block_function(5, with_penalty=True), 30),
    ("trap", lambda: tf.create_trap_objective_function(5), 30),
    ("leading_traps", lambda: tf.create_leading_traps_objective_function(4), 32),
    ("hiff", lambda: tf.create_hiff_objective_function(), 32) if hasattr(tf, "create_hiff_objective_function") else None,
]
FACTORIES = [f for f in FACTORIES if f is not None]


@pytest.mark.parametrize("name,factory,n", FACTORIES, ids=[f[0] for f in FACTORIES])
def test_factory_exposes_batch_hook_equal_to_loop(name, factory, n):
    f = factory()
    assert callable(getattr(f, "evaluate_population", None)), name
    P = _pop(n)
    batch = np.asarray(f.evaluate_population(P), dtype=float).ravel()
    loop = np.array([float(np.asarray(f(x)).ravel()[0]) for x in P])
    np.testing.assert_allclose(batch, loop, atol=1e-12)


@pytest.mark.parametrize("compiled", [True, False])
def test_bimodal_noised_trap_batch_paths(compiled, monkeypatch):
    if not compiled:
        monkeypatch.setattr(bnt, "has_c_problems", lambda: False)
    P = _pop(50, N=200, seed=1)
    ref = np.array([bnt.bimodal_noised_trap_n(x) for x in P])
    np.testing.assert_array_equal(bnt.bimodal_noised_trap_population(P), ref)


@pytest.mark.parametrize("compiled", [True, False])
def test_contiguous_block_batch_paths(compiled, monkeypatch):
    if not compiled:
        monkeypatch.setattr(cb, "has_c_problems", lambda: False)
    P = _pop(37, N=300, seed=2)
    P[0] = 0
    P[1] = 1
    ref = np.array([cb.contiguous_block(x) for x in P])
    np.testing.assert_array_equal(cb.contiguous_block_population(P), ref)
    assert ref[0] == 0 and ref[1] == 37


def test_bimodal_noised_trap_rejects_bad_length():
    with pytest.raises(ValueError):
        bnt.bimodal_noised_trap_population(np.zeros((3, 15), dtype=int))


@pytest.mark.parametrize("objective,norm", [("min_error", "fro"), ("min_error", "op"),
                                            ("full", "fro"), ("full", "op")])
def test_braid_batch_objective_matches_loop(objective, norm):
    from pateda.functions.discrete_non_binary.problems.braid_benchmark import (
        create_braid_benchmark_objective_function, make_braid_benchmark)
    prob = make_braid_benchmark(3, 24)
    f = create_braid_benchmark_objective_function(3, 24, objective=objective, norm=norm,
                                                  lam=0.3 if objective == "full" else 0.0)
    assert callable(f.evaluate_population)
    P = np.random.default_rng(3).integers(0, prob.cardinality, (40, 24))
    if objective == "min_error":
        ref = [prob.min_error_fitness(x, phase_invariant=True, norm=norm) for x in P]
    else:
        ref = [prob.fitness(x, lam=0.3, phase_invariant=True, norm=norm) for x in P]
    np.testing.assert_allclose(f.evaluate_population(P), ref, atol=1e-12)
    # single individual still returns a scalar
    assert np.isscalar(f(P[0])) or np.ndim(f(P[0])) == 0


def test_p3_problem_wrapper_exposes_batch_hook_and_uses_it():
    from scripts.p3_benchmark_problems import get_p3_problem
    from pateda.algorithms.discrete import UMDA
    prob = get_p3_problem("Trap5", length=25, seed=0)
    assert callable(getattr(prob.eval_fn, "evaluate_population", None))
    calls = {"batch": 0, "single": 0}
    orig = prob.eval_fn

    def counting(pop):
        pop = np.asarray(pop)
        calls["batch" if pop.ndim == 2 else "single"] += 1
        return orig(pop)

    counting.evaluate_population = counting
    eda = UMDA(n_vars=25, cardinality=np.full(25, 2), fitness_func=counting,
               pop_size=60, n_gen=4, random_seed=1)
    eda.run()
    assert calls["batch"] >= 4 and calls["single"] == 0
