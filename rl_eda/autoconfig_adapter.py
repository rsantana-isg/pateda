"""RL auto-configurator adapter (Problem P10).

Presents the ``rl_eda`` reinforcement-learning operator controller through pateda's
:class:`pateda.autoconfig.base.AutoConfigurator` interface, *without* changing any
of the RL code. A "configuration" here is a **policy** that, each generation,
selects an operator recipe (:class:`rl_eda.actions.Recipe`) from the current
search-state descriptor — i.e. dynamic, per-generation configuration.

This module lives in ``rl_eda`` (which already depends on pateda and on
torch/gymnasium) so that ``pateda`` itself never imports those heavy dependencies;
``pateda.autoconfig`` registers it lazily by dotted path.

All wrapped policies share the ``rl_eda`` policy protocol: ``reset()`` and
``act(observation, last_reward=None) -> action_index``. Supported without training:
the torch-free baselines (``ucb1`` bandit, ``random``, ``fixed``); with training or
a provided policy: a PPO ``TorchPolicy``.
"""

from typing import Any, Dict, Optional

from pateda.autoconfig.base import AutoConfigurator

from rl_eda.actions import DEFAULT_MENU


class RLAutoConfigurator(AutoConfigurator):
    """Dynamic auto-configuration by an RL / bandit policy over operator recipes.

    Wraps an ``rl_eda`` policy + action menu. Use :meth:`configure` to obtain a
    policy (a torch-free bandit/baseline by default, a supplied policy, or a freshly
    trained PPO), then :meth:`step` to select the recipe index for the current
    search-state ``observation`` each generation.
    """

    name = "rl"
    kind = "dynamic"
    description = "RL policy selecting EDA operator recipes per generation (rl_eda)."

    def __init__(self, policy: Optional[Any] = None, action_menu: Optional[Any] = None):
        self.menu = action_menu if action_menu is not None else DEFAULT_MENU
        self.policy = policy
        self._last_reward: Optional[float] = None
        self._info: Dict[str, Any] = {}

    def configure(
        self,
        policy: Optional[Any] = None,
        kind: str = "ucb1",
        action: int = 0,
        seed: int = 0,
        train: bool = False,
        env_kwargs: Optional[Dict[str, Any]] = None,
        **train_kwargs,
    ) -> "RLAutoConfigurator":
        """Obtain the per-generation policy.

        Parameters
        ----------
        policy : object, optional
            A ready ``rl_eda`` policy (must expose ``reset`` / ``act``). If given,
            it is used directly (``kind``/``train`` ignored).
        kind : {"ucb1", "random", "fixed"}
            Which torch-free baseline policy to build when no ``policy`` is supplied
            and ``train`` is False (``rl_eda.baselines``).
        action : int
            The fixed recipe index for ``kind="fixed"``.
        train : bool
            If True, train a PPO agent via ``rl_eda.train.train_agent`` (needs
            torch) and wrap it as a greedy ``TorchPolicy``. ``env_kwargs`` /
            ``train_kwargs`` are forwarded.
        """
        n_actions = len(self.menu)
        if policy is not None:
            self.policy = policy
            self._info = {"policy": type(policy).__name__, "source": "provided"}
        elif train:
            from rl_eda.train import train_agent
            from rl_eda.agent import TorchPolicy
            ppo = train_agent(seed=seed, **{**(env_kwargs or {}), **train_kwargs})
            self.policy = TorchPolicy(ppo)
            self._info = {"policy": "TorchPolicy(PPO)", "source": "trained"}
        else:
            from rl_eda.baselines import RandomPolicy, FixedPolicy, UCB1Bandit
            if kind == "random":
                self.policy = RandomPolicy(n_actions, seed=seed)
            elif kind == "fixed":
                self.policy = FixedPolicy(action)
            elif kind == "ucb1":
                self.policy = UCB1Bandit(n_actions)
            else:
                raise ValueError("kind must be 'ucb1', 'random' or 'fixed'")
            self._info = {"policy": type(self.policy).__name__, "source": kind}

        if hasattr(self.policy, "reset"):
            self.policy.reset()
        self._last_reward = None
        self._info.update(n_actions=n_actions)
        return self

    def step(self, observation: Optional[Any] = None,
             last_reward: Optional[float] = None) -> int:
        """Return the operator-recipe index chosen for ``observation`` (the current
        search-state descriptor vector). ``last_reward`` feeds bandit/online updates;
        the previously returned reward is remembered if omitted."""
        if self.policy is None:
            raise RuntimeError("call configure() before step().")
        r = last_reward if last_reward is not None else self._last_reward
        action = int(self.policy.act(observation, r))
        return action

    def observe_reward(self, reward: float) -> None:
        """Record the reward for the last :meth:`step` (used by online policies on
        the next step)."""
        self._last_reward = float(reward)

    def recipe(self, action_index: int):
        """Resolve an action index to its menu entry (an ``ActionMenu`` wraps its
        entries in ``.entries``; the default ``DEFAULT_MENU`` is a plain list)."""
        entries = getattr(self.menu, "entries", self.menu)
        return entries[action_index]

    def report(self) -> Dict[str, Any]:
        return {"name": self.name, "kind": self.kind, **self._info}
