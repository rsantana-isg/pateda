"""EDAEnv over the grammar-derived action space (roadmap §5.4).

The action is a ``MultiDiscrete`` vector over the non-terminals of ``pateda.pipelines.grammar``
(:class:`pateda.rl.grammar_align.GrammarActionSpace`); every action is sanitised into a
type-consistent derivation and assembled with the grammar's own builders, so the agent explores
exactly the learner / sampler / operator combinations the pipeline meta-search can emit.
A component that fails at run time (a learner that cannot handle the sample) skips the generation
and is penalised, mirroring :class:`pateda.rl.hybrid.HybridFactoredEDAEnv`.
"""
from gymnasium import spaces

from pateda.rl.env import EDAEnv
from pateda.rl.grammar_align import (GRAMMAR_HEAD_SIZES, GrammarActionSpace,
                                     grammar_action_to_recipe)

FAILURE_PENALTY = -0.5


class GrammarEDAEnv(EDAEnv):
    def __init__(self, **kwargs):
        kwargs.setdefault("menu", None)
        super().__init__(**kwargs)
        self.action_space = spaces.MultiDiscrete(GRAMMAR_HEAD_SIZES)
        self._failed = False

    def _on_reset_build(self):
        self._cache = {}
        self.recipes = None

    def _resolve_recipe(self, action):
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
        if self._failed:
            reward += FAILURE_PENALTY
        return obs, float(reward), done, trunc, info
