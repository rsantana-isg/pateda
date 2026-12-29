"""Automatic configuration of EDAs — a unified façade (Problem P10).

Groups pateda's automatic-configuration methods behind one interface
(:class:`AutoConfigurator`) with a small registry, so they can be discovered and
used uniformly and new approaches (irace-style tuning, Bayesian optimisation of
configs, bandit methods) can be added without restructuring.

Registered out of the box:

* ``"pipeline"`` — :class:`PipelineAutoConfigurator`, wrapping the grammar-based
  meta-search in :mod:`pateda.pipelines` (static, offline).
* ``"rl"`` — the RL operator-control configurator in ``rl_eda`` (dynamic, per
  generation). Registered **lazily**: ``rl_eda`` / ``torch`` / ``gymnasium`` are not
  imported unless it is actually created, so ``pateda`` keeps no heavy dependency.

Example::

    from pateda.autoconfig import list_configurators, create_configurator
    list_configurators()                     # ['pipeline', 'rl']
    cfg = create_configurator("pipeline", problem=my_meta_problem)
    cfg.configure(meta_gens=4)
    best_pipeline = cfg.best_configuration()

The existing ``pateda.pipelines`` and ``rl_eda`` public APIs are unchanged; this
package only adds a wrapping layer. See ``docs/autoconfig_module.md``.
"""

from pateda.autoconfig.base import AutoConfigurator
from pateda.autoconfig.registry import (
    ConfiguratorInfo,
    register_configurator,
    list_configurators,
    get_configurator_info,
    create_configurator,
    _lazy_factory,
)
from pateda.autoconfig.pipeline_configurator import PipelineAutoConfigurator

# --- register the built-in configurators ---------------------------------- #
register_configurator(
    "pipeline",
    PipelineAutoConfigurator,
    kind="static",
    description=PipelineAutoConfigurator.description,
)

# RL is registered lazily: its factory imports rl_eda (and torch/gymnasium) only
# when the configurator is actually created, so importing pateda.autoconfig never
# pulls those heavy, optional dependencies.
register_configurator(
    "rl",
    _lazy_factory("rl_eda.autoconfig_adapter:RLAutoConfigurator"),
    kind="dynamic",
    description=("RL policy selecting EDA operator recipes per generation. "
                 "Requires the optional companion package rl_eda (not in the PyPI "
                 "wheel; planned as pateda[rl]) plus torch and gymnasium."),
    requires=("torch", "gymnasium", "rl_eda"),
)

__all__ = [
    "AutoConfigurator",
    "ConfiguratorInfo",
    "PipelineAutoConfigurator",
    "register_configurator",
    "list_configurators",
    "get_configurator_info",
    "create_configurator",
]
