"""Phase 2 §5: pateda.rl packaging, lazy registration, bandit and Bayesian configurators."""
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from pateda.autoconfig import (
    BanditAutoConfigurator, BayesianAutoConfigurator, LinUCBPolicy, create_configurator,
    list_configurators, get_configurator_info,
)


def _run_py(code: str) -> str:
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)],
                          capture_output=True, text=True, check=True).stdout


def test_import_never_pulls_torch_or_gymnasium():
    out = _run_py("""
        import sys
        import pateda, pateda.autoconfig
        import pateda.rl, pateda.rl.actions
        assert 'torch' not in sys.modules and 'gymnasium' not in sys.modules and 'ioh' not in sys.modules
        print('ok')
    """)
    assert out.strip() == "ok"


def test_registry_lists_all_four():
    assert {"bandit", "bayesian", "pipeline", "rl"} <= set(list_configurators())
    assert get_configurator_info("rl").requires == ("torch", "gymnasium")
    assert get_configurator_info("bandit").kind == "dynamic"
    assert get_configurator_info("bayesian").kind == "static"


def test_rl_registration_points_inside_the_package():
    import pateda.autoconfig.registry as reg
    src = open(reg.__file__).read() + open(sys.modules["pateda.autoconfig"].__file__).read()
    assert "pateda.rl.autoconfig_adapter" in src and "rl_eda" not in src


def test_rl_missing_dependency_gives_install_hint(monkeypatch):
    import pateda.autoconfig.registry as reg
    monkeypatch.setattr(reg, "_importable", lambda m: m != "torch")
    with pytest.raises(ImportError, match=r"pateda\[rl\]"):
        create_configurator("rl")


def test_rl_configurator_works_without_torch_for_baselines():
    # the registry gates "rl" on torch + gymnasium being importable (pateda[rl]); without the extra
    # create_configurator raises the install hint (see test_rl_missing_dependency_gives_install_hint)
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    cfg = create_configurator("rl")
    cfg.configure(kind="ucb1")
    a = cfg.step(np.zeros(12))
    assert 0 <= a < 10
    assert cfg.report()["n_actions"] == 10


def test_action_menu_builds_recipes_from_the_wheel_only():
    pytest.importorskip("ioh")
    from pateda.rl.actions import ActionMenu
    from pateda.rl.problems import make_problem
    prob = make_problem(1, 16)
    menu = ActionMenu()
    recipes = menu.build(prob, pop_size=30, n_gen=2, sel_ratio=0.5, seed=0)
    assert [r.name for r in recipes] == menu.names()
    assert all(r.learning is not None and r.sampling is not None for r in recipes)
    # the research scripts directory must not be needed
    import pateda.rl.actions as A
    assert "compare_weighted_edas_pbo" not in open(A.__file__).read()


def test_recipe_selection_methods_set_replacement_and_weighting():
    pytest.importorskip("ioh")
    from pateda.rl._recipes import build_W
    from pateda.rl.problems import make_problem
    from pateda.replacement.niching import RestrictedTournamentReplacement
    prob = make_problem(1, 16)
    e = build_W("UMDA", "RTS", prob, 40, 2, 0.5, 0)
    assert isinstance(e.components.replacement, RestrictedTournamentReplacement)
    assert e.selection_weighting == "boltzmann"
    assert build_W("UMDA", "FP", prob, 40, 2, 0.5, 0).selection_weighting == "proportional"
    with pytest.raises(ValueError):
        build_W("UMDA", "XX", prob, 40, 2, 0.5, 0)


# ------------------------------------------------------------------------- bandit
def _bandit_env(rng, n_ctx=4):
    """Arm 0 is best when x[0] > 0, arm 1 when x[0] < 0, arm 2 never."""
    def reward(arm, x):
        base = {0: x[0], 1: -x[0], 2: -1.0}[arm]
        return base + 0.05 * rng.normal()
    return reward


def test_linucb_learns_context_dependent_best_arm():
    rng = np.random.default_rng(0)
    reward = _bandit_env(rng)
    cfg = BanditAutoConfigurator(arms=["a", "b", "c"], context_dim=4, seed=0).configure(alpha=0.3)
    regret = 0.0
    for t in range(600):
        x = np.array([rng.choice([-1.0, 1.0]), 1.0, 0.0, 0.0])
        arm = cfg.step(x)
        r = reward(arm, x)
        cfg.observe_reward(r)
        if t >= 300:
            regret += max(x[0], -x[0]) - r
    cfg.flush()
    assert regret / 300 < 0.15
    assert cfg.report()["pulls"][2] < 100               # the dominated arm is rarely pulled
    assert cfg.arm(1) == "b"


def test_linucb_matches_closed_form_ridge_solution():
    pol = LinUCBPolicy(2, 3, alpha=0.0, ridge=2.0, seed=0)
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20, 3)); y = rng.normal(size=20)
    for xi, yi in zip(X, y):
        pol.update(0, xi, yi)
    A = 2.0 * np.eye(3) + X.T @ X
    theta = np.linalg.solve(A, X.T @ y)
    assert np.allclose(np.einsum("ij,j->i", pol.A_inv[0], pol.b[0]), theta)
    x = rng.normal(size=3)
    assert pol.scores(x)[0] == pytest.approx(theta @ x)


def test_bandit_validation_and_reset():
    with pytest.raises(ValueError):
        LinUCBPolicy(0, 3)
    cfg = BanditAutoConfigurator(arms=[1, 2], context_dim=3)
    with pytest.raises(RuntimeError):
        cfg.step(np.zeros(3))
    cfg.configure()
    with pytest.raises(ValueError):
        cfg.step(np.zeros(4))                           # wrong dimension
    with pytest.raises(ValueError):
        cfg.step(np.array([0.0, np.nan, 0.0]))
    with pytest.raises(ValueError):
        cfg.step(None)
    cfg.step(np.ones(3)); cfg.observe_reward(1.0); cfg.step(np.ones(3))
    assert cfg.policy.counts.sum() == 1
    cfg.policy.reset()
    assert cfg.policy.counts.sum() == 0


def test_bandit_is_usable_through_the_registry():
    cfg = create_configurator("bandit", arms=list("abcd"), context_dim=5).configure(seed=3)
    assert 0 <= cfg.step(np.ones(5)) < 4
    cfg2 = create_configurator("bandit").configure(n_arms=3, context_dim=2)
    assert cfg2.report()["n_arms"] == 3


# ---------------------------------------------------------------------- bayesian
def test_bayesian_optimises_a_smooth_function_better_than_random():
    space = {"x": ("float", -3.0, 3.0), "y": ("float", -3.0, 3.0)}
    f = lambda c: -((c["x"] - 1.0) ** 2 + (c["y"] + 0.5) ** 2)
    bo = BayesianAutoConfigurator(space, f, seed=0).configure(n_init=5, n_iter=18, seed=0)
    rep = bo.report()
    rng = np.random.default_rng(0)
    rand = max(f({"x": rng.uniform(-3, 3), "y": rng.uniform(-3, 3)}) for _ in range(rep["n_evaluations"]))
    assert rep["best_value"] > -0.15
    assert rep["best_value"] >= rand
    assert np.all(np.diff(rep["best_so_far"]) >= 0)
    best = bo.step()
    assert abs(best["x"] - 1.0) < 0.5 and abs(best["y"] + 0.5) < 0.5


def test_bayesian_supports_int_log_and_choice_and_stays_in_bounds():
    space = {"pop": ("int", 10, 200), "alpha": ("log", 1e-3, 10.0), "model": ("choice", ["umda", "tree", "bn"])}
    seen = []

    def obj(c):
        seen.append(c)
        return (c["model"] == "tree") * 1.0 - abs(np.log10(c["alpha"]))
    bo = BayesianAutoConfigurator(space, obj, seed=1).configure(n_init=6, n_iter=8, seed=1)
    assert all(10 <= c["pop"] <= 200 and isinstance(c["pop"], int) for c in seen)
    assert all(1e-3 <= c["alpha"] <= 10.0 for c in seen)
    assert all(c["model"] in ("umda", "tree", "bn") for c in seen)
    assert bo.step()["model"] == "tree"


def test_bayesian_validation():
    from pateda.autoconfig.bayesian_configurator import SearchSpace
    with pytest.raises(ValueError):
        SearchSpace({})
    with pytest.raises(ValueError):
        SearchSpace({"a": ("float", 2.0, 1.0)})
    with pytest.raises(ValueError):
        SearchSpace({"a": ("log", 0.0, 1.0)})
    with pytest.raises(ValueError):
        SearchSpace({"a": ("weird", 0, 1)})
    bo = BayesianAutoConfigurator({"a": ("float", 0, 1)}, lambda c: float("nan"))
    with pytest.raises(ValueError):
        bo.configure(n_init=2, n_iter=0)
    with pytest.raises(RuntimeError):
        BayesianAutoConfigurator({"a": ("float", 0, 1)}, lambda c: 0.0).step()


def test_bayesian_tunes_a_real_eda():
    from pateda.algorithms.discrete import UMDA
    from pateda.functions.discrete_binary.toy_functions import onemax  # noqa: F401
    n = 30

    def obj(c):
        st, _ = UMDA(n_vars=n, cardinality=2, fitness_func=lambda x: float(np.sum(x)),
                     pop_size=c["pop"], n_gen=10, selection_ratio=c["sel"], random_seed=0).run()
        return float(st.best_fitness_overall) - 0.001 * c["pop"]
    bo = BayesianAutoConfigurator({"pop": ("int", 20, 200), "sel": ("float", 0.1, 0.9)}, obj, seed=0)
    bo.configure(n_init=4, n_iter=6, seed=0)
    assert bo.report()["best_value"] > 20
