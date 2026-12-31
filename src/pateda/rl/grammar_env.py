"""EDAEnv over the grammar-derived action space (roadmap §5.4).

The action is a ``MultiDiscrete`` vector over the non-terminals of ``pateda.pipelines.grammar``
(:class:`pateda.rl.grammar_align.GrammarActionSpace`); every action is sanitised into a
type-consistent derivation and assembled with the grammar's own builders, so the agent explores
exactly the learner / sampler / operator combinations the pipeline meta-search can emit.
A component that fails at run time (a learner that cannot handle the sample) skips the generation
and is penalised, mirroring :class:`pateda.rl.hybrid.HybridFactoredEDAEnv`.
"""
import numpy as np
from gymnasium import spaces

from pateda.rl.env import EDAEnv
from pateda.rl.grammar_align import (GRAMMAR_HEAD_SIZES, N_THETA, THETA_HEAD_NAMES,
                                     GrammarActionSpace, active_theta, decode_theta,
                                     grammar_action_to_recipe)

FAILURE_PENALTY = -0.5


class GrammarEDAEnv(EDAEnv):
    """Grammar-derived action space.  With ``theta_head=True`` the action is
    ``{"discrete": MultiDiscrete(GRAMMAR_HEAD_SIZES), "theta": Box(-1, 1, (N_THETA,))}``: the
    continuous heads are the θ parameters of :mod:`pateda.pipelines.grammar` (same ranges, scales
    and defaults as the static meta-search; see :data:`THETA_HEAD_NAMES`), inactive ones are
    reported in ``info["inactive_theta"]``."""

    def __init__(self, theta_head: bool = False, **kwargs):
        kwargs.setdefault("menu", None)
        super().__init__(**kwargs)
        self.theta_head = bool(theta_head)
        if self.theta_head:
            self.action_space = spaces.Dict({
                "discrete": spaces.MultiDiscrete(GRAMMAR_HEAD_SIZES),
                "theta": spaces.Box(-1.0, 1.0, shape=(N_THETA,), dtype=np.float32)})
        else:
            self.action_space = spaces.MultiDiscrete(GRAMMAR_HEAD_SIZES)
        self._failed = False

    def _on_reset_build(self):
        self._cache = {}
        self.recipes = None

    def _resolve_recipe(self, action):
        if self.theta_head:
            disc, u = (action["discrete"], action["theta"]) if isinstance(action, dict) \
                else (action[:len(GRAMMAR_HEAD_SIZES)], action[len(GRAMMAR_HEAD_SIZES):])
            key = tuple(GrammarActionSpace.sanitize(disc))
            theta = decode_theta(u)
            self._active = active_theta(key)
            active_names = {n for n, a in zip(THETA_HEAD_NAMES, self._active) if a}
            ck = (key, tuple(sorted((k, round(float(v), 3))
                                    for k, v in theta.items() if k in active_names)))
            if ck not in self._cache:
                self._cache[ck] = grammar_action_to_recipe(key, self.pop_size, self.budget, theta)
            return self._cache[ck]
        key = tuple(GrammarActionSpace.sanitize(action))
        if key not in self._cache:
            self._cache[key] = grammar_action_to_recipe(key, self.pop_size, self.budget)
        return self._cache[key]

    def _run_generation(self, recipe):
        try:
            super()._run_generation(recipe)
            self._failed = False
        except (RuntimeError, ValueError, FloatingPointError, TypeError, IndexError):
            self._failed = True                                   # population left unchanged

    def step(self, action):
        obs, reward, done, trunc, info = super().step(action)
        info["failed"] = self._failed
        if self.theta_head:
            info["inactive_theta"] = [n for n, a in zip(THETA_HEAD_NAMES, self._active) if not a]
        if self._failed:
            reward += FAILURE_PENALTY
        return obs, float(reward), done, trunc, info
