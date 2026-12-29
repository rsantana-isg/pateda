"""Declarative (JSON/YAML) configuration of pateda EDAs -- schema version 1.

Two equivalent ways to describe a run:

**A. A plug-and-play algorithm** (the classes of :mod:`pateda.algorithms`)::

    {"schema_version": 1,
     "problem":   {"name": "trap", "params": {"n_trap": 5}, "n_vars": 30, "cardinality": 2},
     "algorithm": {"name": "TreeEDA",
                   "params": {"pop_size": 200, "n_gen": 40, "random_seed": 1}}}

**B. An explicit component pipeline** (what :class:`pateda.core.components.EDAComponents`
holds)::

    {"schema_version": 1,
     "problem": {"name": "onemax", "n_vars": 20, "cardinality": 2},
     "eda": {"pop_size": 100, "random_seed": 1,
             "components": {
                 "seeding":        "RandomInit",
                 "selection":      {"class": "TruncationSelection", "params": {"ratio": 0.5}},
                 "learning":       {"class": "LearnUMDA", "params": {"alpha": 1.0}},
                 "sampling":       {"class": "SampleFDA", "params": {"n_samples": 100}},
                 "replacement":    {"class": "ElitistReplacement", "params": {"n_elite": 1}},
                 "stop_condition": {"class": "MaxGenerations", "params": {"max_gen": 30}}}}}

``problem`` selects the objective by name (:func:`resolve_problem`).  Alternatively
``fitness_func`` (a callable), ``n_vars`` and ``cardinality`` / ``bounds`` may be given
directly in Python.  Component entries are either a class name or
``{"class": name, "params": {constructor kwargs}, "runtime_params": {the matching
EDAComponents ``*_params`` dict}}``.  Class names are looked up in the ``pateda`` package
of that component kind (``pateda.learning``, ``pateda.sampling`` ...); a dotted
``"pateda.some.module:Class"`` is also accepted but restricted to the ``pateda`` namespace.

Entry points: :func:`build_algorithm`, :func:`build_eda` (= ``EDA.from_config``),
:func:`load_config` / :func:`dump_config`, :func:`validate_config`.  Configs are code-like
(they instantiate classes): load only configurations you trust.
"""
from __future__ import annotations

import functools
import importlib
import inspect
import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

SCHEMA_VERSION = 1

#: EDAComponents field -> package searched for the class
COMPONENT_PACKAGES: Dict[str, str] = {
    "seeding": "pateda.seeding",
    "selection": "pateda.selection",
    "learning": "pateda.learning",
    "sampling": "pateda.sampling",
    "replacement": "pateda.replacement",
    "stop_condition": "pateda.stop_conditions",
    "local_opt": "pateda.local_optimization",
    "repairing": "pateda.repairing",
    "mutation": "pateda.mutation",
    "restart": "pateda.restart",
}


class ConfigError(ValueError):
    """Invalid or unsupported configuration."""


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #
def load_config(path: str) -> Dict[str, Any]:
    """Read a ``.json`` (or ``.yaml`` / ``.yml`` when PyYAML is installed) config."""
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    if path.lower().endswith((".yaml", ".yml")):
        try:
            import yaml
        except ImportError as err:                    # pragma: no cover
            raise ConfigError("YAML configs need PyYAML (pip install pyyaml)") from err
        return yaml.safe_load(text)
    return json.loads(text)


def dump_config(config: Dict[str, Any], path: Optional[str] = None) -> str:
    """JSON text of ``config`` (also written to ``path`` when given)."""
    text = json.dumps(config, indent=2, sort_keys=True, default=_json_default)
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return text


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


# --------------------------------------------------------------------------- #
# Name resolution
# --------------------------------------------------------------------------- #
def _resolve_class(kind: str, name: str):
    if ":" in name:
        mod, _, cls = name.partition(":")
        if mod != "pateda" and not mod.startswith("pateda."):
            raise ConfigError(f"dotted class paths are restricted to the pateda namespace: {name!r}")
        return getattr(importlib.import_module(mod), cls)
    pkg = importlib.import_module(COMPONENT_PACKAGES[kind])
    if hasattr(pkg, name):
        return getattr(pkg, name)
    # fall back to the most common spot: the algorithms/other packages are not searched
    raise ConfigError(f"unknown {kind} class {name!r} in {COMPONENT_PACKAGES[kind]}")


def _plain(value):
    """Lists of numbers -> numpy arrays where the library expects arrays (cardinality,
    bounds, interaction matrices); everything else unchanged."""
    if isinstance(value, list) and value and all(isinstance(v, (int, float, list)) for v in value):
        return np.asarray(value)
    return value


def _instantiate(kind: str, spec) -> Tuple[Any, Dict[str, Any]]:
    """``(instance, runtime_params)`` from a component entry."""
    if spec is None:
        return None, {}
    if isinstance(spec, str):
        spec = {"class": spec}
    if not isinstance(spec, dict) or "class" not in spec:
        raise ConfigError(f"{kind}: expected a class name or {{'class': ..., 'params': ...}}, got {spec!r}")
    cls = _resolve_class(kind, spec["class"])
    params = {k: _plain(v) for k, v in (spec.get("params") or {}).items()}
    try:
        obj = cls(**params)
    except TypeError as err:
        raise ConfigError(f"{kind} {spec['class']}: {err}") from err
    return obj, {k: _plain(v) for k, v in (spec.get("runtime_params") or {}).items()}


def algorithm_registry() -> Dict[str, type]:
    """Plug-and-play algorithm classes by name (every ``_BaseEDA`` subclass exported by
    ``pateda.algorithms.discrete`` / ``continuous`` / ``modelless``)."""
    from pateda.algorithms.base import _BaseEDA
    reg: Dict[str, type] = {}
    for modname in ("pateda.algorithms.discrete", "pateda.algorithms.continuous",
                    "pateda.algorithms.modelless"):
        mod = importlib.import_module(modname)
        for name, obj in vars(mod).items():
            if (inspect.isclass(obj) and issubclass(obj, _BaseEDA) and obj is not _BaseEDA
                    and not name.startswith("_") and obj.__module__ == modname):
                reg[name] = obj
    return reg


# --------------------------------------------------------------------------- #
# Problems
# --------------------------------------------------------------------------- #
def problem_names() -> List[str]:
    """Names accepted by ``problem.name``."""
    from pateda.functions.continuous import CONTINUOUS_FUNCTIONS
    disc = ["onemax", "sum", "deceptive3", "trap", "step_trap", "bimodal_trap", "asymmetric_trap",
            "bimodal_noised_trap", "hard_jump", "parity_modular", "cniah", "leading_traps",
            "onemax_prime", "hiff", "hierarchical_trap", "htrap", "asymmetric_hierarchical_trap",
            "htop", "contiguous_block", "overlapped_chains", "ubqp", "ising"]
    return sorted(set(disc) | set(CONTINUOUS_FUNCTIONS))


def resolve_problem(spec: Dict[str, Any]):
    """``(fitness, kwargs)`` for a ``problem`` entry.

    ``kwargs`` has ``n_vars`` and either ``cardinality`` (discrete) or ``bounds``
    (continuous).  Continuous benchmark functions are *minimization* functions; the
    returned fitness is negated (pateda maximizes) and ``kwargs["sense"] == "min"``.
    ``"maximize": false`` / ``true`` overrides the default sense of any problem.
    Optional keys: ``params`` (extra arguments of the function), ``n_vars``,
    ``cardinality`` (int or list), ``bounds`` (``[lo, hi]`` or a ``2 x n`` list).
    """
    name = str(spec["name"]).lower()
    params = dict(spec.get("params") or {})
    n_vars = spec.get("n_vars")
    from pateda.functions.continuous import CONTINUOUS_FUNCTIONS
    out: Dict[str, Any] = {}
    if name in CONTINUOUS_FUNCTIONS:
        if n_vars is None:
            raise ConfigError("continuous problem needs n_vars")
        fn = functools.partial(CONTINUOUS_FUNCTIONS[name], **params) if params else CONTINUOUS_FUNCTIONS[name]
        bounds = spec.get("bounds", [-5.12, 5.12])
        out["bounds"] = (np.asarray(bounds, dtype=float) if np.ndim(bounds) == 2
                         else tuple(float(b) for b in bounds))
        sense = "min" if spec.get("maximize") is not True else "max"
    elif name == "ubqp":
        from pateda.functions.discrete_binary.problems.ubqp import load_ubqp_benchmark_instance
        inst, _ = load_ubqp_benchmark_instance(params.get("instance", "bqp100"))
        n_vars = inst.n_vars
        fn = _UBQPObjective(inst)
        out["cardinality"] = 2
        sense = "max"
    elif name == "ising":
        from pateda.functions.discrete_binary.problems.ising import (
            eval_ising, load_ising_benchmark_instance)
        n_vars, lattice, inter, _ = load_ising_benchmark_instance(params.get("instance", "SG_100_1"))
        fn = functools.partial(eval_ising, lattice=lattice, inter=inter)
        out["cardinality"] = 2
        sense = "max"
    else:
        from pateda.functions import get_function
        try:
            base = get_function(name)
        except ValueError as err:
            raise ConfigError(str(err)) from err
        fn = functools.partial(base, **params) if params else base
        out["cardinality"] = spec.get("cardinality", 2)
        sense = "max"
    if spec.get("maximize") is False:
        sense = "min"
    elif spec.get("maximize") is True:
        sense = "max"
    if n_vars is None:
        raise ConfigError("problem needs n_vars")
    out["n_vars"] = int(n_vars)
    if "cardinality" in spec and "bounds" not in out:
        out["cardinality"] = _plain(spec["cardinality"])
    out["sense"] = sense
    fitness = _Negated(fn) if sense == "min" else fn
    return fitness, out


class _UBQPObjective:
    """Picklable single-objective UBQP fitness with batch evaluation."""

    def __init__(self, instance):
        self.instance = instance

    def __call__(self, x):
        return float(np.ravel(self.instance.evaluate(np.asarray(x, dtype=int)))[0])

    def evaluate_population(self, population):
        out = self.instance.evaluate_population(np.asarray(population, dtype=int))
        return np.asarray(out, dtype=np.float64)[:, 0]


class _Negated:
    """``-f(x)`` so that pateda (a maximizer) minimizes ``f``; picklable."""

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, x):
        return -float(self.fn(x))

    def evaluate_population(self, population):
        batch = getattr(self.fn, "evaluate_population", None)
        if batch is not None and callable(batch):
            return -np.asarray(batch(population), dtype=np.float64)
        return np.array([-float(self.fn(row)) for row in population], dtype=np.float64)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_config(config: Dict[str, Any]) -> None:
    """Raise :class:`ConfigError` if ``config`` is not a valid schema-1 configuration."""
    if not isinstance(config, dict):
        raise ConfigError("configuration must be a mapping")
    ver = config.get("schema_version", SCHEMA_VERSION)
    if ver != SCHEMA_VERSION:
        raise ConfigError(f"unsupported schema_version {ver!r} (this pateda reads {SCHEMA_VERSION})")
    has_alg, has_eda = "algorithm" in config, "eda" in config
    if has_alg == has_eda:
        raise ConfigError("give exactly one of 'algorithm' (plug-and-play) or 'eda' (components)")
    if "problem" not in config and "fitness_func" not in config:
        raise ConfigError("give 'problem' (by name) or 'fitness_func' (a callable)")
    if has_alg:
        a = config["algorithm"]
        if not isinstance(a, dict) or "name" not in a:
            raise ConfigError("algorithm must be {'name': ..., 'params': {...}}")
        if a["name"] not in algorithm_registry():
            raise ConfigError(f"unknown algorithm {a['name']!r}; known: {sorted(algorithm_registry())}")
    else:
        comps = (config["eda"] or {}).get("components") or {}
        unknown = set(comps) - set(COMPONENT_PACKAGES)
        if unknown:
            raise ConfigError(f"unknown component kinds {sorted(unknown)}; known: {sorted(COMPONENT_PACKAGES)}")
        for req in ("seeding", "learning", "sampling", "selection", "stop_condition"):
            if req not in comps:
                raise ConfigError(f"eda.components.{req} is required")


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def _problem_of(config) -> Tuple[Callable, Dict[str, Any]]:
    if "problem" in config:
        fitness, kw = resolve_problem(config["problem"])
    else:
        fitness = config["fitness_func"]
        kw = {"n_vars": int(config["n_vars"]), "sense": "max"}
        if "bounds" in config:
            kw["bounds"] = _plain(config["bounds"])
        else:
            kw["cardinality"] = _plain(config.get("cardinality", 2))
    return fitness, kw


def build_algorithm(config: Dict[str, Any]):
    """Plug-and-play algorithm object (``.run()``) described by an ``algorithm`` config."""
    validate_config(config)
    if "algorithm" not in config:
        raise ConfigError("build_algorithm needs an 'algorithm' entry; use build_eda for 'eda'")
    fitness, kw = _problem_of(config)
    a = config["algorithm"]
    cls = algorithm_registry()[a["name"]]
    params = {k: _plain(v) for k, v in (a.get("params") or {}).items()}
    sig = inspect.signature(cls.__init__).parameters
    args: Dict[str, Any] = {"n_vars": kw["n_vars"]}
    if "fitness_func" in sig:
        args["fitness_func"] = fitness
    if "bounds" in sig:
        if "bounds" not in kw:
            raise ConfigError(f"{a['name']} is a continuous algorithm: the problem needs 'bounds'")
        args["bounds"] = kw["bounds"]
    elif "cardinality" in sig:
        if "cardinality" not in kw:
            raise ConfigError(f"{a['name']} is a discrete algorithm: the problem needs 'cardinality'")
        args["cardinality"] = kw["cardinality"]
    args.update(params)
    try:
        alg = cls(**args)
    except TypeError as err:
        raise ConfigError(f"{a['name']}: {err}") from err
    alg.config = config
    return alg


def build_eda(config: Dict[str, Any]):
    """Return the :class:`~pateda.core.eda.EDA` described by ``config`` (``EDA.from_config``).

    Both forms are accepted: an ``eda`` component pipeline, or an ``algorithm`` (the EDA
    wrapped by the plug-and-play class is returned).
    """
    from pateda.core.components import EDAComponents
    from pateda.core.eda import EDA

    validate_config(config)
    if "algorithm" in config:
        alg = build_algorithm(config)
        eda = alg._eda
        eda.config = config
        return eda
    fitness, kw = _problem_of(config)
    spec = config["eda"]
    fields: Dict[str, Any] = {}
    for kind, entry in (spec.get("components") or {}).items():
        obj, runtime = _instantiate(kind, entry)
        fields[kind] = obj
        if runtime:
            fields[f"{kind}_params"] = runtime
    components = EDAComponents(**fields)
    cardinality = kw["bounds"] if "bounds" in kw else kw["cardinality"]
    if not isinstance(cardinality, np.ndarray) and "bounds" not in kw:
        cardinality = np.full(kw["n_vars"], int(cardinality))
    if "bounds" in kw and not isinstance(cardinality, np.ndarray):
        lo, hi = cardinality
        cardinality = np.vstack([np.full(kw["n_vars"], lo), np.full(kw["n_vars"], hi)])
    eda = EDA(pop_size=int(spec.get("pop_size", 100)), n_vars=kw["n_vars"], fitness_func=fitness,
              cardinality=cardinality, components=components,
              random_seed=spec.get("random_seed"))
    eda.config = config
    return eda
