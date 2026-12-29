"""Phase 1a API changes (roadmap 4.1): PBIL(learning_rate), ElitistReplacement
multi-objective warning and Pareto mode."""
import warnings

import numpy as np
import pytest

from pateda.algorithms.discrete import PBIL
from pateda.replacement.elitist import ElitistReplacement


def _f(x):
    return float(np.sum(x))


def test_pbil_learning_rate_equals_alpha():
    a = PBIL(10, 2, _f, pop_size=30, n_gen=5, alpha=0.3, random_seed=4).run()
    b = PBIL(10, 2, _f, pop_size=30, n_gen=5, learning_rate=0.3, random_seed=4).run()
    assert a[0].best_fitness == b[0].best_fitness and a[0].mean_fitness == b[0].mean_fitness


def test_pbil_both_args_warn_and_learning_rate_wins():
    with pytest.warns(FutureWarning):
        PBIL(8, 2, _f, pop_size=20, n_gen=2, alpha=1.0, learning_rate=0.2, random_seed=1)


def test_pbil_learning_rate_alone_is_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PBIL(8, 2, _f, pop_size=20, n_gen=2, learning_rate=0.2, random_seed=1)


def _mo_pops():
    rng = np.random.default_rng(0)
    pop = rng.integers(0, 2, (20, 5))
    fit = np.column_stack([pop.sum(1), 5 - pop.sum(1)]).astype(float)  # conflicting
    return pop, fit


def test_scalar_mode_warns_once_for_multiobjective():
    pop, fit = _mo_pops()
    r = ElitistReplacement(n_elite=2)
    with pytest.warns(UserWarning, match="multi-objective"):
        r.replace(pop, fit, pop.copy(), fit.copy())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r.replace(pop, fit, pop.copy(), fit.copy())  # second call: no warning


def test_scalar_mode_single_objective_silent():
    pop, fit = _mo_pops()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ElitistReplacement(n_elite=2).replace(pop, fit[:, 0], pop.copy(), fit[:, 0].copy())


def test_pareto_mode_keeps_extreme_nondominated_points():
    # row-mean ranking cannot distinguish the conflicting objectives; pareto does
    old = np.arange(6).reshape(6, 1) * np.ones((1, 3), dtype=int)
    old_fit = np.array([[0, 10], [10, 0], [5, 5], [1, 1], [2, 2], [3, 3]], float)
    new = old.copy() + 10
    new_fit = np.array([[0, 0]] * 6, float)
    pop, fit = ElitistReplacement(n_elite=3, mode="pareto").replace(old, old_fit, new, new_fit)
    kept = {tuple(r) for r in fit.tolist()}
    assert (0.0, 10.0) in kept and (10.0, 0.0) in kept and (5.0, 5.0) in kept
    assert pop.shape[0] == 6


def test_invalid_mode():
    with pytest.raises(ValueError):
        ElitistReplacement(mode="bogus")


def test_elitist_zero_elites_preserves_pop_size():
    old = np.zeros((5, 3), dtype=int)
    new = np.ones((5, 3), dtype=int)
    pop, fit = ElitistReplacement(n_elite=0).replace(
        old, np.arange(5, dtype=float), new, np.arange(5, dtype=float)
    )
    assert pop.shape == (5, 3) and np.all(pop == 1)
    assert fit.shape == (5,)


def test_autoconfig_missing_deps_message_is_generic():
    from pateda.autoconfig.registry import _REGISTRY, register_configurator, create_configurator

    name = "_test_dummy_missing_dep"
    register_configurator(
        name,
        lambda: None,
        kind="static",
        description="test",
        requires=("_nonexistent_pkg_xyz_12345",),
    )
    try:
        with pytest.raises(ImportError) as exc:
            create_configurator(name)
        assert "_nonexistent_pkg_xyz_12345" in str(exc.value)
        assert "rl_eda" not in str(exc.value)
    finally:
        _REGISTRY.pop(name, None)
