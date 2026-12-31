"""Automatic configuration of EDAs — a unified façade (Problem P10).

Groups pateda's automatic-configuration methods behind one interface
(:class:`AutoConfigurator`) with a small registry, so they can be discovered and
used uniformly and new approaches (irace-style tuning, Bayesian optimisation of
configs, bandit methods) can be added without restructuring.

Registered out of the box:

* ``"pipeline"`` — :class:`PipelineAutoConfigurator`, wrapping the grammar-based
  meta-search in :mod:`pateda.pipelines` (static, offline).
* ``"rl"`` — the RL operator-control configurator in :mod:`pateda.rl` (dynamic, per
  generation; ``pip install "pateda[rl]"``). Registered **lazily**: ``torch`` and
  ``gymnasium`` are not imported unless it is actually created, so ``pateda`` keeps no
  heavy dependency.
* ``"bandit"`` — :class:`BanditAutoConfigurator`, a contextual LinUCB bandit over search-state
  descriptors (dynamic, torch-free).
* ``"bayesian"`` — :class:`BayesianAutoConfigurator`, Gaussian-process Bayesian optimisation
  of EDA hyper-parameters (static, offline, torch-free).

Example::

    from pateda.autoconfig import list_configurators, create_configurator
    list_configurators()                     # ['bandit', 'bayesian', 'pipeline', 'rl']
    cfg = create_configurator("pipeline", problem=my_meta_problem)
    cfg.configure(meta_gens=4)
    best_pipeline = cfg.best_configuration()

The existing ``pateda.pipelines`` public API is unchanged; this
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
from pateda.autoconfig.bandit_configurator import BanditAutoConfigurator, LinUCBPolicy
from pateda.autoconfig.bayesian_configurator import BayesianAutoConfigurator

# --- register the built-in configurators ---------------------------------- #
register_configurator(
    "pipeline",
    PipelineAutoConfigurator,
    kind="static",
    description=PipelineAutoConfigurator.description,
)

register_configurator(
    "bandit",
    BanditAutoConfigurator,
    kind="dynamic",
    description=BanditAutoConfigurator.description,
)

register_configurator(
    "bayesian",
    BayesianAutoConfigurator,
    kind="static",
    description=BayesianAutoConfigurator.description,
)

# RL is registered lazily: its factory imports pateda.rl (and torch/gymnasium) only
# when the configurator is actually created, so importing pateda.autoconfig never
# pulls those heavy, optional dependencies.
register_configurator(
    "rl",
    _lazy_factory("pateda.rl.autoconfig_adapter:RLAutoConfigurator"),
    kind="dynamic",
    description=("RL policy selecting EDA operator recipes per generation. "
                 "Requires the optional extra: pip install 'pateda[rl]' "
                 "(torch, gymnasium, ioh)."),
    requires=("torch", "gymnasium"),
)

__all__ = [
    "AutoConfigurator",
    "ConfiguratorInfo",
    "PipelineAutoConfigurator",
    "BanditAutoConfigurator",
    "BayesianAutoConfigurator",
    "LinUCBPolicy",
    "register_configurator",
    "list_configurators",
    "get_configurator_info",
    "create_configurator",
]
