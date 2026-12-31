"""Phase 1 -- EDAEnv: a Gymnasium environment that drives a pateda EDA one
generation per step, under a discrete operator-recipe action (Phase 3), with
size/pop-invariant observations (Phase 2) and a scale-free reward (Phase 4).

Fixed budget per episode (a fixed number of generations); fixed population size;
the optimum is known (training on known-optimum PBO functions).  Each ``step``
runs one self-contained generation: select -> learn model -> sample -> evaluate
-> replace, using the chosen recipe's pateda components.
"""
from typing import Optional
import time
import numpy as np

import gymnasium as gym
from gymnasium import spaces

from pateda.selection.weighting import compute_selection_probabilities

from pateda.rl.actions import ActionMenu
from pateda.rl.descriptors import (compute_descriptors, SearchState, N_DESCRIPTORS,
                                _per_locus_entropy)
from pateda.rl.rewards import make_reward
from pateda.rl.problems import (make_problem, make_fitness, problem_optimum,
                             InstanceSampler, DEFAULT_TRAIN_FIDS)


class EDAEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, menu: ActionMenu = None, fids=None, dims=(16, 64),
                 pop_size: int = 200, budget: int = 30, sel_ratio: float = 0.5,
                 reward: str = "closeness", instance_seed: int = 0,
                 fixed_instance=None, time_limit: Optional[float] = None,
                 time_penalty: float = -1.0, time_coef: float = 0.0,
                 problem_factory=None):
        super().__init__()
        # Optional custom problem builder problem_factory(fid, dim) -> problem
        # (IOH-like: callable, meta_data.n_variables, optimum.y, reset).  Lets the
        # env run pateda-native benchmarks instead of IOH PBO.
        self.problem_factory = problem_factory
        self.menu = menu if menu is not None else ActionMenu()
        self.pop_size = int(pop_size)
        self.budget = int(budget)
        self.sel_ratio = float(sel_ratio)
        # Temporal-constraint reward shaping (favour feasible/fast policies):
        # a generation exceeding ``time_limit`` seconds gets a ``time_penalty``
        # added to its reward; ``time_coef`` adds a continuous per-second cost.
        self.time_limit = time_limit
        self.time_penalty = float(time_penalty)
        self.time_coef = float(time_coef)
        self.reward_factory = make_reward(reward)
        self.reward_kind = reward
        self.sampler = InstanceSampler(list(fids) if fids else DEFAULT_TRAIN_FIDS,
                                       list(dims), seed=instance_seed)
        self.fixed_instance = fixed_instance         # (fid, dim, seed) for eval

        self.action_space = spaces.Discrete(len(self.menu))
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(N_DESCRIPTORS,), dtype=np.float32)
        self._reset_episode_vars()

    # ------------------------------------------------------------------ utils
    def _reset_episode_vars(self):
        self.problem = None
        self.recipes = None
        self.pop = self.fit = None
        self.state = None
        self.reward_obj = None
        self.evals = 0

    def _evaluate(self, pop):
        self.evals += len(pop)
        return np.array([self.fitness_func(pop[i]) for i in range(len(pop))],
                        dtype=float)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        if seed is not None and self.sampler is not None:
            self.sampler.rng = np.random.default_rng(seed)
        if self.fixed_instance is not None:
            fid, dim, iseed = self.fixed_instance
        elif options and "instance" in options:
            fid, dim, iseed = options["instance"]
        else:
            fid, dim, iseed = self.sampler.sample()
        if seed is not None and self.fixed_instance is None and not (options and "instance" in options):
            iseed = int(seed)

        if self.problem_factory is not None:
            self.problem = self.problem_factory(fid, dim)
        else:
            self.problem = make_problem(fid, dim)
        self.problem.reset()
        self.fitness_func = make_fitness(self.problem)
        self.n = self.problem.meta_data.n_variables
        self.card = np.full(self.n, 2, dtype=int)         # PBO: binary
        self.rng = np.random.default_rng(iseed)
        self.evals = 0

        self._iseed = iseed
        self._on_reset_build()          # menu: build recipes; factored: reset cache

        # gen-0 population
        self.pop = np.empty((self.pop_size, self.n), dtype=int)
        for v in range(self.n):
            self.pop[:, v] = self.rng.integers(0, self.card[v], self.pop_size)
        self.fit = self._evaluate(self.pop)

        best0 = float(self.fit.max())
        ref0 = float(self.fit.mean())                    # random-baseline reference
        range0 = float(self.fit.max() - self.fit.min())
        opt = problem_optimum(self.problem)
        if not np.isfinite(opt) and self.reward_kind in ("closeness", "aocc"):
            opt = best0 + max(range0, 1.0)                # fallback proxy span
        self.opt = opt

        self.state = SearchState(budget=self.budget, range0=max(range0, 1e-9),
                                 best_so_far=best0, prev_best=best0,
                                 prev_mean=ref0,
                                 prev_std=float(self.fit.std()),
                                 prev_div_pop=_per_locus_entropy(self.pop, self.card))
        self.reward_obj = self.reward_factory(opt, ref0, range0, self.budget)

        obs = compute_descriptors(self.pop, self.fit, self.card, self.state,
                                  self.rng, self.sel_ratio)
        info = {"fid": fid, "dim": dim, "opt": opt, "best_so_far": best0,
                "n_recipes": len(self.recipes) if self.recipes is not None else 0}
        return obs, info

    # Hooks so a factored-action env can reuse the whole loop -----------------
    def _on_reset_build(self):
        """Menu mode: pre-build one recipe per menu entry for this instance."""
        self.recipes = self.menu.build(self.problem, self.pop_size, self.budget,
                                       self.sel_ratio, self._iseed)

    def _resolve_recipe(self, action):
        """Menu mode: an action is an index into the pre-built recipes."""
        return self.recipes[int(action)]

    def _run_generation(self, recipe):
        sel_pop, sel_f = recipe.selection.select(
            self.pop, self.fit, rng=self.rng, **recipe.selection_params)
        p = compute_selection_probabilities(
            sel_f, mode=recipe.selection_weighting, beta=recipe.weighting_beta)
        lp = dict(recipe.learning_params)
        if p is not None:
            lp["p"] = p
        # learners that break ties randomly (Tree family) declare ``accepts_rng``; as in EDA.run
        # they must draw from the environment's generator, or episodes are not reproducible
        if getattr(recipe.learning, "accepts_rng", False) and "rng" not in lp:
            lp["rng"] = self.rng
        model = recipe.learning.learn(self.state.gen, self.n, self.card,
                                      sel_pop, sel_f, **lp)
        sp = dict(recipe.sampling_params)
        sp.setdefault("n_samples", self.pop_size)
        new_pop = recipe.sampling.sample(self.n, model, self.card, self.pop,
                                         self.fit, rng=self.rng, **sp)
        new_pop = np.asarray(new_pop, dtype=int)
        new_fit = self._evaluate(new_pop)
        if recipe.replacement is not None:
            self.pop, self.fit = recipe.replacement.replace(
                self.pop, self.fit, new_pop, new_fit, rng=self.rng,
                **recipe.replacement_params)
        else:
            self.pop, self.fit = new_pop, new_fit

    def step(self, action):
        recipe = self._resolve_recipe(action)
        prev_best = self.state.best_so_far
        _t0 = time.perf_counter()
        self._run_generation(recipe)
        gen_time = time.perf_counter() - _t0

        mean_f = float(self.fit.mean())
        std_f = float(self.fit.std())
        best_f = float(self.fit.max())
        best_so_far = max(prev_best, best_f)
        div_pop = _per_locus_entropy(self.pop, self.card)

        done = (self.state.gen + 1) >= self.budget
        reward = self.reward_obj.step(best_so_far, prev_best, mean_f,
                                      self.state.prev_mean, self.state.prev_std, done)
        # Temporal-constraint penalty: discourage infeasibly slow operators.
        if self.time_limit is not None and gen_time > self.time_limit:
            reward += self.time_penalty
        if self.time_coef:
            reward -= self.time_coef * gen_time

        # observation for the NEW state, then roll the state forward.
        obs = compute_descriptors(self.pop, self.fit, self.card, self.state,
                                  self.rng, self.sel_ratio)
        self.state.update(mean_f, std_f, best_f, div_pop)

        norm_best = self.reward_obj._norm_best(best_so_far) \
            if np.isfinite(self.opt) else float("nan")
        info = {"best_so_far": best_so_far, "norm_best": norm_best,
                "recipe": recipe.name, "evals": self.evals, "gen": self.state.gen,
                "gen_time": gen_time}
        return obs, float(reward), bool(done), False, info
