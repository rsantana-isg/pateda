"""Unified automatic-configuration interface (Problem P10).

Lists the registered auto-configurators and drives each one through the same
``AutoConfigurator`` API (``configure`` / ``step`` / ``report``):

* ``pipeline`` — a static grammar meta-search returning the best EDA pipeline.
* ``rl``       — a dynamic per-generation policy selecting an operator recipe
                 (shown here with the torch-free UCB1 bandit, so it runs without
                 training a PPO agent).  Needs ``pip install "pateda[rl]"``.
* ``bandit``   — a dynamic contextual (LinUCB) bandit over search-state descriptors
                 (torch-free).
* ``bayesian`` — a static Gaussian-process Bayesian optimisation of EDA
                 hyper-parameters (torch-free).

Run::

    python3 examples/09_pipelines_and_autoconfig/autoconfig_unified.py
"""
import numpy as np

from pateda import UMDA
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
        print("[rl] skipped (needs the optional extra: pip install 'pateda[rl]').")

    # --- dynamic: contextual LinUCB bandit over descriptors (torch-free) ------
    arms = ["UMDA/BZ", "TreeEDA/BZ", "MNFDA/BZ"]
    bandit = create_configurator("bandit", arms=arms, context_dim=4).configure(alpha=0.5, seed=0)
    rng = np.random.default_rng(1)
    for gen in range(30):
        ctx = np.array([rng.choice([-1.0, 1.0]), 1.0, 0.0, 0.0])     # toy descriptor
        arm = bandit.step(ctx)
        reward = ctx[0] * (1.0 if arm == 0 else -1.0 if arm == 1 else 0.0)   # arm 0 wins when ctx>0
        bandit.observe_reward(reward + 0.05 * rng.standard_normal())
    bandit.flush()
    print("[bandit] pulls per arm after 30 generations:", dict(zip(arms, bandit.report()["pulls"])))

    # --- static: Bayesian optimisation of EDA hyper-parameters ----------------
    def tune_objective(cfg):
        st, _ = UMDA(n_vars=30, cardinality=2, fitness_func=onemax, pop_size=cfg["pop"],
                     n_gen=12, selection_ratio=cfg["sel"], random_seed=0).run()
        return float(st.best_fitness_overall) - 0.005 * cfg["pop"]   # reward quality, penalise cost

    bo = create_configurator("bayesian", space={"pop": ("int", 20, 200), "sel": ("float", 0.1, 0.9)},
                             objective=tune_objective, seed=0)
    bo.configure(n_init=4, n_iter=6, seed=0)
    rep = bo.report()
    print(f"[bayesian] best configuration {rep['best_configuration']} -> {rep['best_value']:.3f} "
          f"after {rep['n_evaluations']} evaluations")


if __name__ == "__main__":
    main()
