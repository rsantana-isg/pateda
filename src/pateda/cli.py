"""``pateda-bench``: run a configured EDA from a JSON/YAML file.

Positional arguments only, seed first (the convention of the cluster launchers)::

    pateda-bench SEED CONFIG [OUTPUT.json]     run CONFIG with random seed SEED
    pateda-bench list                          algorithms, problems and component classes
    pateda-bench validate CONFIG               check CONFIG without running it
    pateda-bench example [umda|components]     print a ready-to-edit example config

``CONFIG`` follows the schema documented in :mod:`pateda.config`.  The seed argument
overrides any ``random_seed`` in the file.  The run prints its configuration, every new
best fitness, and writes a self-describing JSON log (config, seed, versions, per-generation
best/mean fitness, best individual, evaluations, wall time) to ``OUTPUT.json``
(default ``pateda_bench_<algorithm>_<problem>_<seed>.json``; an existing file is not
recomputed, so a SLURM array can be safely re-submitted).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np

EXAMPLES: Dict[str, Dict[str, Any]] = {
    "umda": {
        "schema_version": 1,
        "problem": {"name": "onemax", "n_vars": 30, "cardinality": 2},
        "algorithm": {"name": "UMDA",
                      "params": {"pop_size": 100, "n_gen": 30, "selection_ratio": 0.5}},
    },
    "tree": {
        "schema_version": 1,
        "problem": {"name": "trap", "params": {"n_trap": 5}, "n_vars": 30, "cardinality": 2},
        "algorithm": {"name": "TreeEDA",
                      "params": {"pop_size": 200, "n_gen": 40, "selection_ratio": 0.5}},
    },
    "components": {
        "schema_version": 1,
        "problem": {"name": "onemax", "n_vars": 30, "cardinality": 2},
        "eda": {"pop_size": 100, "components": {
            "seeding": "RandomInit",
            "selection": {"class": "TruncationSelection", "params": {"ratio": 0.5}},
            "learning": {"class": "LearnUMDA", "params": {"alpha": 1.0}},
            "sampling": {"class": "SampleFDA", "params": {"n_samples": 100}},
            "replacement": {"class": "ElitistReplacement", "params": {"n_elite": 1}},
            "stop_condition": {"class": "MaxGenerations", "params": {"max_gen": 30}}}},
    },
}


def _problem_tag(cfg: Dict[str, Any]) -> str:
    p = cfg.get("problem", {})
    return f"{p.get('name', 'custom')}{p.get('n_vars', '')}"


def _algorithm_tag(cfg: Dict[str, Any]) -> str:
    return cfg["algorithm"]["name"] if "algorithm" in cfg else "components"


def _cmd_list() -> int:
    from pateda.config import COMPONENT_PACKAGES, algorithm_registry, problem_names
    import importlib
    print("Algorithms ('algorithm.name'):")
    print("  " + ", ".join(sorted(algorithm_registry())))
    print("\nProblems ('problem.name'):")
    print("  " + ", ".join(problem_names()))
    print("\nComponent classes ('eda.components.<kind>'):")
    for kind, pkg in COMPONENT_PACKAGES.items():
        mod = importlib.import_module(pkg)
        names = sorted(n for n in dir(mod) if n[:1].isupper())
        print(f"  {kind:<15s} {', '.join(names)}")
    return 0


def run_config(config: Dict[str, Any], seed: int, verbose: bool = True) -> Dict[str, Any]:
    """Run ``config`` with ``seed`` and return the JSON-serialisable log."""
    from pateda import __version__
    from pateda.config import build_eda, validate_config

    cfg = copy.deepcopy(config)
    validate_config(cfg)
    if "algorithm" in cfg:
        params = cfg["algorithm"].get("params")
        if params is None:
            params = {}
            cfg["algorithm"]["params"] = params
        params["random_seed"] = int(seed)
    else:
        cfg["eda"]["random_seed"] = int(seed)
    eda = build_eda(cfg)
    pop = cfg["algorithm"]["params"].get("pop_size", 100) if "algorithm" in cfg else cfg["eda"].get("pop_size", 100)
    if verbose:
        print(f"Seed:             {seed}")
        print(f"Algorithm:        {_algorithm_tag(cfg)}")
        print(f"Problem:          {_problem_tag(cfg)}")
        print(f"Population Size:  {pop}")
        if "algorithm" in cfg:
            print(f"Generations:      {cfg['algorithm']['params'].get('n_gen', 'default')}")
        sys.stdout.flush()
    t0 = time.perf_counter()
    stats, _ = _run_quiet(eda)
    wall = time.perf_counter() - t0
    best = [float(b) for b in stats.best_fitness]
    mean = [float(m) for m in stats.mean_fitness]
    run_best = -np.inf
    if verbose:
        for g, b in enumerate(best):
            if b > run_best:
                run_best = b
                print(f"generation {g}: new best {b:.6g}")
    sense = _sense(cfg)
    sign = -1.0 if sense == "min" else 1.0
    return {
        "pateda_version": __version__,
        "schema_version": cfg.get("schema_version", 1),
        "seed": int(seed),
        "config": cfg,
        "sense": sense,
        "best_fitness": float(stats.best_fitness_overall),
        "best_objective": sign * float(stats.best_fitness_overall),
        "best_individual": np.asarray(stats.best_individual).tolist(),
        "generation_found": int(stats.generation_found),
        "best_fitness_by_generation": best,
        "mean_fitness_by_generation": mean,
        "n_evaluations": int(eda.n_evaluations),
        "wall_seconds": wall,
    }


def _run_quiet(eda):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return eda.run(verbose=False)


def _sense(cfg) -> str:
    from pateda.config import resolve_problem
    if "problem" not in cfg:
        return "max"
    try:
        return resolve_problem(cfg["problem"])[1]["sense"]
    except Exception:
        return "max"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pateda-bench",
        description="Run pateda EDAs from a JSON/YAML configuration "
                    "(see `pateda-bench example`, schema in pateda.config).",
        epilog="usage: pateda-bench SEED CONFIG [OUTPUT.json] | list | validate CONFIG | example [umda|components]")
    parser.add_argument("args", nargs="*", help="SEED CONFIG [OUTPUT] | list | validate CONFIG | example [NAME]")
    ns = parser.parse_args(argv)
    a = ns.args
    if not a:
        parser.print_help()
        return 2
    from pateda.config import ConfigError, dump_config, load_config, validate_config
    cmd = a[0]
    try:
        if cmd == "list":
            return _cmd_list()
        if cmd == "example":
            name = a[1] if len(a) > 1 else "umda"
            if name not in EXAMPLES:
                print(f"unknown example {name!r}; choose from {sorted(EXAMPLES)}", file=sys.stderr)
                return 2
            print(dump_config(EXAMPLES[name]))
            return 0
        if cmd == "validate":
            if len(a) < 2:
                parser.error("validate needs CONFIG")
            validate_config(load_config(a[1]))
            print("OK")
            return 0
        try:
            seed = int(cmd)
        except ValueError:
            parser.error(f"first argument must be an integer seed or one of list/validate/example, got {cmd!r}")
        if len(a) < 2:
            parser.error("missing CONFIG")
        config = load_config(a[1])
        validate_config(config)
        out = a[2] if len(a) > 2 else (
            f"pateda_bench_{_algorithm_tag(config)}_{_problem_tag(config)}_{seed}.json")
        if os.path.exists(out):
            print(f"{out} exists; skipping (delete it to recompute)")
            return 0
        log = run_config(config, seed)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(log, fh, indent=2)
        print(f"best fitness {log['best_fitness']:.6g} "
              f"({log['n_evaluations']} evaluations, {log['wall_seconds']:.2f}s) -> {out}")
        return 0
    except ConfigError as err:
        print(f"configuration error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":                      # pragma: no cover
    raise SystemExit(main())
