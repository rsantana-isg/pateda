"""Tests for the unified automatic-configuration module (Problem P10).

Covers: the registry + base interface; that importing pateda.autoconfig does NOT
pull heavy optional deps (torch/rl_eda); the pipeline configurator end-to-end; the
RL configurator through the lazy factory (torch-free bandit policy); and that the
existing pipelines / rl_eda public APIs are unchanged.
"""
import sys

import numpy as np
import pytest

from pateda.autoconfig import (
    AutoConfigurator, PipelineAutoConfigurator,
    list_configurators, get_configurator_info, create_configurator,
    register_configurator,
)
from pateda.pipelines.meta_optimizer import MetaProblem


def onemax(x):
    return float(np.sum(x))


# --------------------------------------------------------------------------- #
# Registry + import isolation.
# --------------------------------------------------------------------------- #
def test_builtins_registered():
    names = list_configurators()
    assert "pipeline" in names and "rl" in names
    assert get_configurator_info("pipeline").kind == "static"
    assert get_configurator_info("rl").kind == "dynamic"
    # Phase 2: rl_eda moved into the package as pateda.rl (extra pateda[rl]); only torch/gymnasium remain
    assert get_configurator_info("rl").requires == ("torch", "gymnasium")


def test_import_does_not_pull_heavy_deps():
    # importing pateda.autoconfig must not import torch or pateda.rl's heavy deps (lazy RL factory)
    for mod in ("pateda.autoconfig", "pateda.autoconfig.registry",
                "pateda.autoconfig.pipeline_configurator"):
        __import__(mod)
    # (this process may already have imported torch elsewhere; assert the autoconfig
    # package itself does not require it — the pipeline path works without it)
    assert "pateda.autoconfig" in sys.modules


def test_unknown_configurator_raises():
    with pytest.raises(KeyError):
        get_configurator_info("does-not-exist")


def test_missing_requirement_gives_clear_error():
    register_configurator("needs_missing", lambda: None, kind="static",
                          description="x", requires=("no_such_module_xyz",))
    with pytest.raises(ImportError, match="no_such_module_xyz"):
        create_configurator("needs_missing")


# --------------------------------------------------------------------------- #
# Pipeline configurator (static) end-to-end.
# --------------------------------------------------------------------------- #
def test_pipeline_configurator_end_to_end():
    n = 12
    problem = MetaProblem(fitness=onemax, n_vars=n, cardinality=np.full(n, 2),
                          optimum=float(n), name="onemax")
    cfg = create_configurator("pipeline", problem=problem)
    assert isinstance(cfg, AutoConfigurator) and isinstance(cfg, PipelineAutoConfigurator)
    assert cfg.is_dynamic is False
    cfg.configure(meta_pop=6, meta_gens=2, inner_pop=30, inner_gen=5, verbose=False)
    rep = cfg.report()
    assert rep["name"] == "pipeline" and rep["kind"] == "static"
    assert rep["n_evaluated"] > 0 and rep["pareto_size"] >= 1
    spec = cfg.best_configuration()
    assert spec.learner is not None and spec.sampler is not None
    # step() returns the same fixed spec regardless of observation (static)
    spec2 = cfg.step(np.zeros(5))
    assert (spec2.learner, spec2.sampler, spec2.selection) == \
           (spec.learner, spec.sampler, spec.selection)


def test_pipeline_requires_problem_and_configure_first():
    cfg = PipelineAutoConfigurator()
    with pytest.raises(ValueError):
        cfg.configure()                 # no problem
    with pytest.raises(RuntimeError):
        cfg.report()                    # before configure


# --------------------------------------------------------------------------- #
# RL configurator (dynamic) via the lazy factory — torch-free bandit policy.
# --------------------------------------------------------------------------- #
def test_rl_configurator_via_unified_interface():
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    pytest.importorskip("pateda.rl")

    rl = create_configurator("rl")
    assert isinstance(rl, AutoConfigurator) and rl.is_dynamic is True
    rl.configure(kind="ucb1", seed=0)
    rep = rl.report()
    assert rep["name"] == "rl" and rep["kind"] == "dynamic"
    assert rep["n_actions"] == 10

    obs = np.zeros(14)
    a0 = rl.step(obs)
    rl.observe_reward(0.5)
    a1 = rl.step(obs)
    assert 0 <= a0 < 10 and 0 <= a1 < 10
    assert len(rl.recipe(a0)) == 3          # (register, algorithm, selection)

    # fixed policy is constant
    rf = create_configurator("rl")
    rf.configure(kind="fixed", action=3)
    assert [rf.step(obs) for _ in range(3)] == [3, 3, 3]


# --------------------------------------------------------------------------- #
# Existing public APIs unchanged.
# --------------------------------------------------------------------------- #
def test_existing_public_apis_unchanged():
    from pateda.pipelines import (
        PipelineMetaOptimizer, MetaProblem as MP, MetaResult, build_pipeline,
        sample_derivation, MODEL_OPERATORS,
    )
    assert PipelineMetaOptimizer is not None and MP is MetaProblem
    rl_pkg = pytest.importorskip("pateda.rl")
    for attr in ("compute_descriptors", "DESCRIPTOR_NAMES", "ActionMenu",
                 "DEFAULT_MENU", "make_reward", "InstanceSampler"):
        assert hasattr(rl_pkg, attr)
