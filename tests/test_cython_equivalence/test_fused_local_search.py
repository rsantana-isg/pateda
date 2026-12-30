"""Fused (callback-free) local search for the compiled objectives (Phase 1b, §2.3).

``fused_search`` runs a whole steepest-ascent / first-improvement descent or RMHC in C.  The
steepest-ascent result is deterministic, so with continuous weights it must equal the callback
path exactly (same optimum, same evaluation count); the first-improvement and random-mutation
paths use an internal generator, so they are checked through invariants (local optimality, exact
budget accounting, tracker bookkeeping).
"""
import numpy as np
import pytest

from pateda._accelerated import has_c_local_search, has_c_problems
from pateda.local_optimization import budgeted_search as bs
from pateda.local_optimization.budgeted_search import (
    _BudgetEvaluator, _fused_spec_of, best_improvement_descent, first_improvement_descent, fused_search,
)
from pateda.stop_conditions.max_evaluations import BudgetExhausted, _EvaluationTracker

pytestmark = pytest.mark.skipif(not (has_c_local_search() and has_c_problems()),
                                reason="compiled extensions not available")


def _ubqp(n=40, edges=250, seed=0):
    from pateda.functions.discrete_binary.problems.ubqp import UBQPInstance
    rng = np.random.default_rng(seed)
    inst = UBQPInstance(n_vars=n, n_objectives=1)
    for _ in range(edges):
        i, j = rng.integers(1, n + 1, 2)
        inst.add_interaction(0, int(i), int(j), float(rng.normal()))
    return n, (lambda x: float(np.ravel(inst.evaluate(np.asarray(x)))[0])), inst.evaluate


def _ising():
    from pateda.functions.discrete_binary.problems.ising import create_ising_objective_function
    f = create_ising_objective_function(64, 1)
    return 64, (lambda x: float(f(np.asarray(x)))), f


def _nk(n=30, k=3):
    from pateda.functions.discrete_binary.problems.nk_landscape import NKLandscape
    nk = NKLandscape(n_vars=n, k=k, random_seed=3)
    return n, (lambda x: float(nk.evaluate(np.asarray(x)))), nk.evaluate


def _deceptive3(n=30):
    from pateda.functions.discrete_binary.toy_functions.deceptive import deceptive3
    return n, (lambda x: float(deceptive3(np.asarray(x)))), deceptive3


def _sat(n=40, m=170):
    from pateda.functions.discrete_binary.problems.sat import make_random_formulas
    inst = make_random_formulas(n, m, 1, seed=5)
    return n, (lambda x: float(np.ravel(inst.evaluate(np.asarray(x)))[0])), inst.evaluate


PROBLEMS = {"ubqp": _ubqp, "ising": _ising, "nk": _nk, "deceptive3": _deceptive3, "sat": _sat}


def _problem(name):
    n, ref, func = PROBLEMS[name]()
    return n, ref, func


def _start(n, seed=1):
    return np.random.default_rng(seed).integers(0, 2, n)


def _is_local_optimum(ref, x, fx):
    for i in range(len(x)):
        y = x.copy()
        y[i] = 1 - y[i]
        if ref(y) > fx + 1e-9:
            return False
    return True


@pytest.mark.parametrize("name", list(PROBLEMS))
def test_every_compiled_objective_advertises_its_spec(name):
    n, ref, func = _problem(name)
    tracker, spec = _fused_spec_of(_EvaluationTracker(func))
    assert tracker is not None and spec is not None
    assert spec[0] == name


@pytest.mark.parametrize("name", list(PROBLEMS))
@pytest.mark.parametrize("mode", ["best", "first"])
def test_descent_reaches_a_local_optimum_with_consistent_fitness_and_budget(name, mode):
    n, ref, func = _problem(name)
    for seed in range(4):
        x0 = _start(n, seed)
        f0 = ref(x0)
        ev = _BudgetEvaluator(func, 100_000)
        x, f = fused_search(mode, x0, f0, ev, np.full(n, 2), np.random.default_rng(seed))
        assert f == pytest.approx(ref(x), abs=1e-9)             # reported fitness is the real one
        assert f >= f0 - 1e-12
        assert _is_local_optimum(ref, x, f)
        assert 0 < ev.n_evals <= 100_000 and ev.n_evals % n == 0 or mode == "first"


def test_steepest_ascent_equals_the_callback_path_exactly(monkeypatch):
    n, ref, func = _problem("ubqp")                              # continuous weights: no ties
    for seed in range(5):
        x0, rng_seed = _start(n, seed), seed
        f0 = ref(x0)
        ev_f = _BudgetEvaluator(func, 50_000)
        xf, ff = fused_search("best", x0, f0, ev_f, np.full(n, 2), np.random.default_rng(rng_seed))
        monkeypatch.setattr(bs, "fused_search", lambda *a, **k: None)
        ev_c = _BudgetEvaluator(func, 50_000)
        xc, fc = best_improvement_descent(x0, f0, ev_c, np.full(n, 2), np.random.default_rng(rng_seed))
        monkeypatch.undo()
        assert np.array_equal(xf, xc) and ff == pytest.approx(fc, abs=1e-9)
        assert ev_f.n_evals == ev_c.n_evals


@pytest.mark.parametrize("name", list(PROBLEMS))
@pytest.mark.parametrize("mode", ["best", "first", "random"])
def test_per_solution_budget_is_exact_and_never_exceeded(name, mode):
    n, ref, func = _problem(name)
    x0 = _start(n, 7)
    for budget in (1, 5, 37):
        ev = _BudgetEvaluator(func, budget)
        x, f = fused_search(mode, x0, ref(x0), ev, np.full(n, 2), np.random.default_rng(1))
        assert ev.n_evals <= budget
        assert f == pytest.approx(ref(x), abs=1e-9) and f >= ref(x0) - 1e-12
        if mode == "random":
            assert ev.n_evals == budget                          # RMHC always spends its budget


def test_rmhc_never_worsens_and_is_deterministic_for_a_fixed_rng():
    n, ref, func = _problem("nk")
    x0 = _start(n, 2)
    a = fused_search("random", x0, ref(x0), _BudgetEvaluator(func, 300), np.full(n, 2), np.random.default_rng(9))
    b = fused_search("random", x0, ref(x0), _BudgetEvaluator(func, 300), np.full(n, 2), np.random.default_rng(9))
    assert np.array_equal(a[0], b[0]) and a[1] == b[1] and a[1] >= ref(x0)


@pytest.mark.parametrize("mode", ["best", "first", "random"])
def test_tracker_is_charged_and_tracks_the_best_evaluated_point(mode):
    n, ref, func = _problem("ubqp")
    x0 = _start(n, 4)
    trk = _EvaluationTracker(func, budget=None)
    ev = _BudgetEvaluator(trk, 400)
    x, f = fused_search(mode, x0, ref(x0), ev, np.full(n, 2), np.random.default_rng(3))
    assert trk.n_evals == ev.n_evals > 0
    assert trk.best_fitness is not None and trk.best_fitness >= f - 1e-9
    assert trk.best_fitness == pytest.approx(ref(trk.best_x), abs=1e-9)     # a real evaluated point
    assert 1 <= trk.best_eval <= trk.n_evals


@pytest.mark.parametrize("mode", ["best", "first", "random"])
def test_global_budget_raises_exactly_when_the_python_path_would(mode):
    n, ref, func = _problem("ubqp")
    x0 = _start(n, 5)
    trk = _EvaluationTracker(func, budget=25)
    ev = _BudgetEvaluator(trk, 10_000)
    with pytest.raises(BudgetExhausted):
        fused_search(mode, x0, ref(x0), ev, np.full(n, 2), np.random.default_rng(1))
    assert trk.n_evals == 25 and ev.n_evals == 25
    assert trk.best_fitness == pytest.approx(ref(trk.best_x), abs=1e-9)


def test_no_raise_when_the_search_ends_exactly_at_the_global_budget():
    """A descent that reaches its local optimum without needing another evaluation must not raise."""
    n, ref, func = _problem("deceptive3")
    x0 = np.ones(n, dtype=int)                                   # already optimal: one full scan only
    trk = _EvaluationTracker(func, budget=n)                     # exactly the scan
    ev = _BudgetEvaluator(trk, 10_000)
    x, f = fused_search("best", x0, ref(x0), ev, np.full(n, 2), np.random.default_rng(0))
    assert trk.n_evals == n and np.array_equal(x, x0)


def test_non_compiled_objectives_fall_back():
    ev = _BudgetEvaluator(lambda x: float(np.sum(x)), 100)
    assert fused_search("best", np.zeros(5, dtype=int), 0.0, ev, np.full(5, 2), np.random.default_rng(0)) is None


def test_speed_of_the_fused_search_over_the_callback_path(monkeypatch):
    import time
    n, ref, func = _problem("ubqp")
    x0 = _start(n, 8)
    f0 = ref(x0)
    t0 = time.perf_counter()
    for s in range(20):
        fused_search("best", x0, f0, _BudgetEvaluator(func, 50_000), np.full(n, 2), np.random.default_rng(s))
    t_fused = time.perf_counter() - t0
    monkeypatch.setattr(bs, "fused_search", lambda *a, **k: None)
    t0 = time.perf_counter()
    for s in range(20):
        best_improvement_descent(x0, f0, _BudgetEvaluator(func, 50_000), np.full(n, 2), np.random.default_rng(s))
    t_cb = time.perf_counter() - t0
    assert t_fused < t_cb          # (measured ~4x)


def test_memetic_eda_with_fused_local_search_respects_the_global_budget():
    from pateda import EDA, EDAComponents
    from pateda.seeding import RandomInit
    from pateda.learning import LearnUMDA
    from pateda.sampling import SampleFDA
    from pateda.selection import TruncationSelection
    from pateda.replacement import ElitistReplacement
    from pateda.stop_conditions import MaxEvaluations
    from pateda.local_optimization import FirstImprovementHillClimber
    n, ref, func = _problem("deceptive3")
    budget = 6000
    comps = EDAComponents(
        seeding=RandomInit(), learning=LearnUMDA(alpha=1.0), sampling=SampleFDA(n_samples=60),
        selection=TruncationSelection(ratio=0.3), replacement=ElitistReplacement(),
        local_opt=FirstImprovementHillClimber(subset_fraction=0.3, evaluation_budget=600, seed=1),
        stop_condition=MaxEvaluations(budget))
    eda = EDA(pop_size=60, n_vars=n, fitness_func=func, cardinality=np.full(n, 2), components=comps,
              random_seed=2)
    eda.run(verbose=False)
    assert eda.n_evaluations <= budget
    best = float(np.max(eda.fitness))
    assert best == pytest.approx(ref(eda.population[int(np.argmax(np.ravel(eda.fitness)))]), abs=1e-9)


def test_multiobjective_and_mutated_specs_and_bounds_safety():
    from pateda._accelerated import c_local_search
    from pateda.functions.discrete_binary.problems.ubqp import UBQPInstance
    from pateda.functions.discrete_binary.problems.sat import SATInstance, make_random_formulas
    from pateda.functions.discrete_binary.problems.nk_landscape import NKLandscape
    from pateda.functions.discrete_binary.toy_functions.deceptive import deceptive3

    # Multi-objective UBQP and multi-formula SAT fall back to Python
    u2 = UBQPInstance(n_vars=8, n_objectives=2)
    u2.add_interaction(0, 1, 2, 1.0)
    u2.add_interaction(1, 1, 2, -1.0)
    assert u2.fused_spec() is None and _fused_spec_of(u2.evaluate)[1] is None
    s2 = make_random_formulas(8, 12, 2, seed=1)
    assert s2.fused_spec() is None and _fused_spec_of(s2.evaluate)[1] is None

    # Unrelated bound methods must not match fused_spec
    u1 = UBQPInstance(n_vars=6, n_objectives=1)
    u1.add_interaction(0, 1, 2, 1.0)
    assert _fused_spec_of(u1.add_interaction)[1] is None

    # Mutations refresh fused_spec data
    s1 = SATInstance()
    s1.add_formula([(1, 2, 3, 1, 1, 1)])
    assert len(s1.fused_spec()[1][0]) == 1
    s1.formulas[0].append((4, 5, 6, 0, 0, 0))
    assert len(s1.fused_spec()[1][0]) == 2

    nk = NKLandscape(n_vars=6, k=2, random_seed=1)
    _ = nk.fused_spec()
    nk.tables[0][0] = 999.0
    assert nk.fused_spec()[1][3][0] == pytest.approx(999.0)

    # Deceptive3 with n % 3 != 0 and out-of-bounds indices must raise ValueError
    with pytest.raises(ValueError):
        fused_search("best", np.zeros(10, dtype=int), 0.0, _BudgetEvaluator(deceptive3, 10),
                     np.full(10, 2), np.random.default_rng(0))
    with pytest.raises(ValueError):
        c_local_search.c_fused_descent(
            0, (np.array([99], dtype=np.int64), np.array([0], dtype=np.int64), np.array([1.0])),
            np.zeros(6, dtype=np.int64), 0.0, np.full(6, 2, dtype=np.int64), 10, 10, 0, 1)

    # Zero budget returns seen_f = -inf, seen_eval = 0
    res = c_local_search.c_fused_descent(
        3, (), np.zeros(6, dtype=np.int64), 0.0, np.full(6, 2, dtype=np.int64), 0, 10, 0, 1)
    assert res[2] == 0 and res[3] == 0 and res[5] == float("-inf") and res[6] == 0

    # Exact tie between per-solution budget and global tracker budget must not raise
    n, ref, func = _problem("ubqp")
    x0 = _start(n, 3)
    for mode in ("best", "first", "random"):
        trk = _EvaluationTracker(func, budget=15)
        ev = _BudgetEvaluator(trk, 15)
        fused_search(mode, x0, ref(x0), ev, np.full(n, 2), np.random.default_rng(1))
        assert trk.n_evals == ev.n_evals <= 15
