"""pateda.rl -- a reinforcement-learning agent that controls EDA search operators.

Optional subpackage installed with ``pip install "pateda[rl]"`` (torch, gymnasium, ioh).
Importing ``pateda`` or ``pateda.autoconfig`` never imports it; the modules that need
torch / gymnasium (``agent``, ``env``, ``factored*``, ``train*``) are imported on demand.
This ``__init__`` itself is NumPy-only.  See ``docs/RL_operator_control_EDA_plan.md`` for the
design.  Phases implemented here:

  Phase 0  baselines.py    static + bandit baselines, AOCC/closeness harness
  Phase 1  env.py          EDAEnv -- a Gymnasium env driving pateda one generation/step
  Phase 2  descriptors.py  size/pop-invariant search-state descriptors
  Phase 3  actions.py      curated menu of valid operator recipes (discrete action)
  Phase 4  rewards.py      scale-free reward functions (optimum known in training)
"""

from pateda.rl.descriptors import compute_descriptors, DESCRIPTOR_NAMES, SearchState
from pateda.rl.actions import ActionMenu, DEFAULT_MENU
from pateda.rl.rewards import make_reward, REWARD_NAMES
from pateda.rl.problems import (
    InstanceSampler, make_problem, make_fitness, known_optimum_fids,
    DEFAULT_TRAIN_FIDS, DEFAULT_TEST_FIDS,
)

__all__ = [
    "compute_descriptors", "DESCRIPTOR_NAMES", "SearchState",
    "ActionMenu", "DEFAULT_MENU", "make_reward", "REWARD_NAMES",
    "InstanceSampler", "make_problem", "make_fitness", "known_optimum_fids",
    "DEFAULT_TRAIN_FIDS", "DEFAULT_TEST_FIDS",
]
