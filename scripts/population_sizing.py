#!/usr/bin/env python3
"""Population sizing of a configured pateda EDA (GOMEA 'Pitfalls' protocol).

Positional arguments only, seed first::

    python3 scripts/population_sizing.py SEED CONFIG OPTIMUM [OUTPUT.json] [N_RUNS] [REQUIRED] [BUDGET] [REPEATS] [FINAL]

``CONFIG`` is an ``algorithm`` configuration (see ``pateda-bench example``); defaults follow
the protocol: 50 runs, 49 required, 10^7 evaluations, 5 repeats, 50 final runs.
An existing OUTPUT.json is not recomputed.
"""
import json
import os
import sys

from pateda.benchmarks import config_run_fn, find_optimal_population_size
from pateda.config import load_config, validate_config


def main(argv):
    if len(argv) < 4:
        print(__doc__)
        return 2
    seed, cfg_path, optimum = int(argv[1]), argv[2], float(argv[3])
    out = argv[4] if len(argv) > 4 else f"population_sizing_{os.path.basename(cfg_path)}_{seed}.json"
    n_runs = int(argv[5]) if len(argv) > 5 else 50
    required = int(argv[6]) if len(argv) > 6 else 49
    budget = int(float(argv[7])) if len(argv) > 7 else 10 ** 7
    repeats = int(argv[8]) if len(argv) > 8 else 5
    final = int(argv[9]) if len(argv) > 9 else 50
    if os.path.exists(out):
        print(f"{out} exists; skipping")
        return 0
    cfg = load_config(cfg_path)
    validate_config(cfg)
    print(f"Seed:             {seed}")
    print(f"Algorithm:        {cfg['algorithm']['name']}")
    print(f"Optimum:          {optimum}")
    print(f"Runs/required:    {n_runs}/{required}  budget={budget}  repeats={repeats}  final={final}")
    res = find_optimal_population_size(config_run_fn(cfg, optimum), n_runs, required, budget,
                                       n_repeats=repeats, final_runs=final, seed=seed)
    print(res.summary())
    with open(out, "w") as fh:
        json.dump({"seed": seed, "config": cfg, "optimum": optimum, **res.to_dict()}, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
