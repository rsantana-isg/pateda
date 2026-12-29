"""Unified automatic-configuration interface (Problem P10).

Lists the registered auto-configurators and drives each one through the same
``AutoConfigurator`` API (``configure`` / ``step`` / ``report``):

* ``pipeline`` — a static grammar meta-search returning the best EDA pipeline.
* ``rl``       — a dynamic per-generation policy selecting an operator recipe
                 (shown here with the torch-free UCB1 bandit, so it runs without
                 training a PPO agent).

Run::

    python3 examples/09_pipelines_and_autoconfig/autoconfig_unified.py
"""
import os
import sys

import numpy as np

# rl_eda is a repo-root package (not pip-installed); make it importable when this
# example is run as a script from examples/ so the RL configurator branch runs.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pateda.autoconfig import (
    list_configurators, get_configurator_info, create_configurator,
)
from pateda.pipelines.meta_optimizer import MetaProblem


def onemax(x):
    return float(np.sum(x))


def main():
    print("Registered auto-configurators:")
    for name in list_configurators():
        info = get_configurator_info(name)
        avail = "available" if info.available() else f"needs {info.requires}"
        print(f"  - {name:9s} [{info.kind:7s}] {info.description}  ({avail})")
    print()

    # --- static: pipeline meta-search -----------------------------------------
    n = 16
    problem = MetaProblem(fitness=onemax, n_vars=n, cardinality=np.full(n, 2),
                          optimum=float(n), name="onemax")
    pipe = create_configurator("pipeline", problem=problem)
    pipe.configure(meta_pop=6, meta_gens=2, inner_pop=40, inner_gen=6, verbose=False)
    print("[pipeline] report:", pipe.report())
    best = pipe.best_configuration()
    print(f"[pipeline] best pipeline: learner={best.learner}, sampler={best.sampler}, "
          f"selection={best.selection}\n")

    # --- dynamic: RL policy (torch-free bandit) -------------------------------
    if get_configurator_info("rl").available():
        rl = create_configurator("rl")
        rl.configure(kind="ucb1", seed=0)
        print("[rl] report:", rl.report())
        # Simulate a few generations: feed a search-state descriptor, get a recipe,
        # feed back a (here synthetic) reward for the online bandit update.
        rng = np.random.default_rng(0)
        n_desc = 14
        for gen in range(5):
            obs = rng.standard_normal(n_desc)
            action = rl.step(obs)
            reward = float(rng.random())            # stand-in for the EDA reward
            rl.observe_reward(reward)
            reg, alg, sel = rl.recipe(action)
            print(f"[rl] gen {gen}: action={action} -> recipe {alg}/{sel} "
                  f"(reward={reward:.2f})")
    else:
        print("[rl] skipped (needs torch / gymnasium / rl_eda).")


if __name__ == "__main__":
    main()
