"""Contextual-bandit auto-configurator (dynamic, per-generation, torch-free).

A disjoint-model **LinUCB** bandit (Li, Chu, Langford, Schapire, WWW 2010) over a menu of
EDA configurations ("arms", e.g. the operator recipes of :class:`pateda.rl.actions.ActionMenu`
or any list of component settings).  The context is the search-state descriptor vector of
the current generation (see ``pateda.rl.descriptors``; any fixed-length numeric vector
works).  Each arm ``a`` keeps a ridge-regression model of the reward and the arm with the
largest upper confidence bound ``theta_a . x + alpha * sqrt(x^T A_a^{-1} x)`` is chosen.

The policy follows the shared ``pateda.rl`` protocol (``reset()`` and
``act(observation, last_reward)``), so it can also be passed to
:class:`pateda.rl.autoconfig_adapter.RLAutoConfigurator`.
"""
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from pateda.autoconfig.base import AutoConfigurator


class LinUCBPolicy:
    """Disjoint LinUCB: one ridge model per arm over a ``context_dim`` context."""

    def __init__(self, n_arms: int, context_dim: int, alpha: float = 1.0,
                 ridge: float = 1.0, seed: Optional[int] = None):
        if n_arms < 1 or context_dim < 1:
            raise ValueError("n_arms and context_dim must be >= 1")
        if alpha < 0 or ridge <= 0:
            raise ValueError("alpha must be >= 0 and ridge > 0")
        self.n_arms, self.d = int(n_arms), int(context_dim)
        self.alpha, self.ridge = float(alpha), float(ridge)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        self.A_inv = np.stack([np.eye(self.d) / self.ridge for _ in range(self.n_arms)])
        self.b = np.zeros((self.n_arms, self.d))
        self.counts = np.zeros(self.n_arms, dtype=int)
        self._last: Optional[tuple] = None          # (arm, context) awaiting a reward

    def _ctx(self, observation) -> np.ndarray:
        x = np.asarray(observation, dtype=float).ravel()
        if x.size != self.d:
            raise ValueError(f"context must have {self.d} entries, got {x.size}")
        if not np.all(np.isfinite(x)):
            raise ValueError("context contains NaN or infinite values")
        return x

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        """Sherman-Morrison rank-one update of arm ``arm``'s ridge model."""
        r = float(reward)
        if not np.isfinite(r):
            raise ValueError(f"reward must be finite, got {reward!r}")
        Ai = self.A_inv[arm]
        Ax = Ai @ x
        self.A_inv[arm] = Ai - np.outer(Ax, Ax) / (1.0 + x @ Ax)
        self.b[arm] += r * x
        self.counts[arm] += 1

    def scores(self, x: np.ndarray) -> np.ndarray:
        theta = np.einsum("aij,aj->ai", self.A_inv, self.b)
        mean = theta @ x
        var = np.einsum("i,aij,j->a", x, self.A_inv, x)
        return mean + self.alpha * np.sqrt(np.maximum(var, 0.0))

    def act(self, observation, last_reward: Optional[float] = None) -> int:
        """Credit ``last_reward`` to the previous arm/context, then pick the next arm."""
        if last_reward is not None and self._last is not None:
            self.update(self._last[0], self._last[1], float(last_reward))
        self._last = None
        x = self._ctx(observation)
        s = self.scores(x)
        best = np.flatnonzero(s >= s.max() - 1e-12)
        arm = int(self.rng.choice(best))               # random tie-break (untrained arms tie)
        self._last = (arm, x)
        return arm


class BanditAutoConfigurator(AutoConfigurator):
    """Dynamic auto-configuration with a contextual (LinUCB) bandit over descriptors.

    Parameters
    ----------
    arms : sequence, optional
        The configurations to choose among (any objects, e.g. recipes); ``len(arms)`` fixes
        the number of arms.  Alternatively pass ``n_arms`` to :meth:`configure`.
    context_dim : int, optional
        Length of the descriptor vector (default: ``pateda.rl.descriptors.N_DESCRIPTORS``).

    Usage::

        cfg = BanditAutoConfigurator(arms=menu_entries, context_dim=12).configure(alpha=0.5)
        for gen in range(n_gen):
            i = cfg.step(descriptor_vector)          # index of the arm to use this generation
            ...                                      # run one generation with arms[i]
            cfg.observe_reward(reward)               # e.g. improvement of the best fitness
    """

    name = "bandit"
    kind = "dynamic"
    description = ("Contextual LinUCB bandit selecting an EDA configuration per generation "
                   "from search-state descriptors (torch-free).")

    def __init__(self, arms: Optional[Sequence[Any]] = None, context_dim: Optional[int] = None,
                 seed: Optional[int] = None):
        self.arms: Optional[List[Any]] = list(arms) if arms is not None else None
        self.context_dim = context_dim
        self.seed = seed
        self.policy: Optional[LinUCBPolicy] = None
        self._pending_reward: Optional[float] = None

    def configure(self, n_arms: Optional[int] = None, context_dim: Optional[int] = None,
                  alpha: float = 1.0, ridge: float = 1.0, seed: Optional[int] = None,
                  **_ignored) -> "BanditAutoConfigurator":
        k = len(self.arms) if self.arms is not None else n_arms
        if k is None:
            raise ValueError("give `arms` to __init__ or `n_arms` to configure()")
        d = context_dim if context_dim is not None else self.context_dim
        if d is None:
            from pateda.rl.descriptors import N_DESCRIPTORS
            d = N_DESCRIPTORS
        self.context_dim = int(d)
        self.policy = LinUCBPolicy(int(k), self.context_dim, alpha=alpha, ridge=ridge,
                                   seed=seed if seed is not None else self.seed)
        self._pending_reward = None
        return self

    def _require(self) -> LinUCBPolicy:
        if self.policy is None:
            raise RuntimeError("call configure() before step()/observe_reward()")
        return self.policy

    def step(self, observation: Optional[Any] = None, last_reward: Optional[float] = None) -> int:
        """Index of the arm chosen for the context ``observation``.  A reward recorded with
        :meth:`observe_reward` (or passed as ``last_reward``) is credited to the previous choice."""
        pol = self._require()
        if observation is None:
            raise ValueError("a bandit needs the context vector (observation)")
        r = last_reward if last_reward is not None else self._pending_reward
        self._pending_reward = None
        return pol.act(observation, r)

    def observe_reward(self, reward: float) -> None:
        """Reward of the arm returned by the last :meth:`step` (credited at the next step)."""
        self._pending_reward = float(reward)

    def flush(self) -> None:
        """Credit a pending reward immediately (use after the last generation)."""
        pol = self._require()
        if self._pending_reward is not None and pol._last is not None:
            pol.update(pol._last[0], pol._last[1], self._pending_reward)
            pol._last = None
            self._pending_reward = None

    def arm(self, index: int) -> Any:
        """The configuration object registered for arm ``index``."""
        if self.arms is None:
            raise RuntimeError("no arm objects were given; use the index directly")
        return self.arms[index]

    def report(self) -> Dict[str, Any]:
        pol = self.policy
        return {"name": self.name, "kind": self.kind, "configured": pol is not None,
                "n_arms": None if pol is None else pol.n_arms,
                "context_dim": self.context_dim,
                "pulls": None if pol is None else pol.counts.tolist()}
