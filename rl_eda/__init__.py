"""rl_eda -- a reinforcement-learning agent that controls EDA search operators.

Built *on top of* pateda (imports it as a library); this package is NOT part of
the pateda source and adds no dependencies to it.  See
``docs/RL_operator_control_EDA_plan.md`` for the design.  Phases implemented here:

  Phase 0  baselines.py    static + bandit baselines, AOCC/closeness harness
  Phase 1  env.py          EDAEnv -- a Gymnasium env driving pateda one generation/step
  Phase 2  descriptors.py  size/pop-invariant search-state descriptors
  Phase 3  actions.py      curated menu of valid operator recipes (discrete action)
  Phase 4  rewards.py      scale-free reward functions (optimum known in training)
"""

from rl_eda.descriptors import compute_descriptors, DESCRIPTOR_NAMES, SearchState
from rl_eda.actions import ActionMenu, DEFAULT_MENU
from rl_eda.rewards import make_reward, REWARD_NAMES
from rl_eda.problems import (
    InstanceSampler, make_problem, make_fitness, known_optimum_fids,
    DEFAULT_TRAIN_FIDS, DEFAULT_TEST_FIDS,
)

__all__ = [
    "compute_descriptors", "DESCRIPTOR_NAMES", "SearchState",
    "ActionMenu", "DEFAULT_MENU", "make_reward", "REWARD_NAMES",
    "InstanceSampler", "make_problem", "make_fitness", "known_optimum_fids",
    "DEFAULT_TRAIN_FIDS", "DEFAULT_TEST_FIDS",
]
