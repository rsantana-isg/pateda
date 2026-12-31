"""Hybrid (discrete + continuous) factored action space with restart control (roadmap §5.3).

Extends the Phase-7 factored space of :mod:`pateda.rl.factored` with

* an explicit **restart head** ``off | soft | full`` coupled to :mod:`pateda.restart`
  (``soft`` regenerates the population around the incumbent, ``full`` from scratch; both keep the
  incumbent, and the regeneration costs ``pop_size`` evaluations -- the episode ends when the
  nominal evaluation budget ``(budget + 1) * pop_size`` is spent, so restarts are not free);
* four **continuous parameter heads** (a Box in ``[-1, 1]^4`` decoded to physical ranges) that
  replace the discretised ``sel_ratio`` and ``smoothing`` heads and add the weighting
  temperature and the structure-test threshold:

  ============== ============================================ ==================== =========
  head           meaning                                      range                active
  ============== ============================================ ==================== =========
  selection_ratio fraction of the population selected          [0.10, 0.90]         always
  alpha          Laplace smoothing of the model parameters    [0.01, 3.0]          always
  beta           weighting inverse temperature                [0.0, 5.0]           weighting != uniform
  threshold      significance level of the MN-FDA edge test   [0.001, 0.2] (log)   model == MNFDA
  ============== ============================================ ==================== =========

* **budget / history-aware descriptors** (:data:`pateda.rl.descriptors.EXT_DESCRIPTOR_NAMES`).

The discrete heads are ``[model, bn_learner, K, mpc, sel_type, sel_strength, weighting, elitism,
restart]`` (:data:`HYB_HEAD_SIZES`).  A flat action is ``[9 discrete ints] + [4 floats in [-1,1]]``
(a dict ``{"discrete":..., "continuous":...}`` is also accepted).  Inactive heads are ignored
(and reported in ``info["inactive"]``), exactly like the gated heads of the factored space.
Components that fail at run time (a learner that cannot handle the sample) skip the generation
and are penalised instead of crashing the episode.
"""
from typing import Dict, List, Sequence

import numpy as np

import gymnasium as gym
from gymnasium import spaces

from pateda.restart import StagnationRestart
from pateda.replacement import ElitistReplacement
from pateda.selection import (TruncationSelection, TournamentSelection, BoltzmannSelection,
                              RankingSelection)
from pateda.selection.weighting import compute_selection_probabilities
from pateda.sampling.bounded_bn_mpc import SampleBNWithMPC
from pateda.sampling.fda_mpc import SampleFDAWithMPC

from pateda.rl import factored as F
from pateda.rl.actions import Recipe
from pateda.rl.descriptors import (compute_descriptors, N_DESCRIPTORS_EXT, N_DESCRIPTORS_EVALS,
                                   _per_locus_entropy)
from pateda.rl.env import EDAEnv
from pateda.rl.problems import make_fitness

RESTART_MODES = ["off", "soft", "full"]
SOFT_KEEP_FRACTION = 0.5
FAILURE_PENALTY = -0.5

HYB_HEAD_NAMES = ["model", "bn_learner", "K", "mpc", "sel_type", "sel_strength", "weighting",
                  "elitism", "restart"]
HYB_HEAD_SIZES = [len(F.MODELS), len(F.BN_LEARNERS), 6, 2, len(F.SEL_TYPES), 4,
                  len(F.WEIGHTING), len(F.ELITISM), len(RESTART_MODES)]
H_MODEL, H_SELTYPE, H_RESTART = 0, 4, 8
H_WEIGHTING = 6
HYB_MODEL_GATES = [(1, frozenset({F.BN_IDX})), (2, F.K_MODEL_IDX), (3, F.MPC_MODEL_IDX)]
HYB_SELTYPE_GATES = [(5, frozenset({1, 2, 3}))]
N_DISCRETE = len(HYB_HEAD_SIZES)

CONT_NAMES = ["selection_ratio", "alpha", "beta", "threshold"]
N_CONT = len(CONT_NAMES)
CONT_LOW = np.array([0.10, 0.01, 0.0, 0.001])
CONT_HIGH = np.array([0.90, 3.0, 5.0, 0.2])
CONT_LOG = np.array([False, False, False, True])
MNFDA_IDX = F.MODELS.index("MNFDA")
PBIL_IDX = F.MODELS.index("PBIL")
UNIFORM_IDX = F.WEIGHTING.index("uniform")
BOLTZMANN_IDX = F.WEIGHTING.index("boltzmann")


def decode_continuous(u) -> Dict[str, float]:
    """Map ``u in [-1, 1]^4`` (clipped) to the physical parameter values."""
    u = np.clip(np.asarray(u, dtype=float).ravel(), -1.0, 1.0)
    if u.size != N_CONT:
        raise ValueError(f"expected {N_CONT} continuous values, got {u.size}")
    t = (u + 1.0) / 2.0
    out = {}
    for i, name in enumerate(CONT_NAMES):
        lo, hi = CONT_LOW[i], CONT_HIGH[i]
        out[name] = float(np.exp(np.log(lo) + t[i] * (np.log(hi) - np.log(lo))) if CONT_LOG[i]
                          else lo + t[i] * (hi - lo))
    return out


def sanitize_discrete(d) -> List[int]:
    """Zero the gated heads that are inactive for the chosen model / selection type."""
    a = [int(x) for x in d]
    if len(a) != N_DISCRETE:
        raise ValueError(f"expected {N_DISCRETE} discrete heads, got {len(a)}")
    for i, (v, sz) in enumerate(zip(a, HYB_HEAD_SIZES)):
        if v < 0 or v >= sz:
            raise ValueError(f"discrete head {i} ({HYB_HEAD_NAMES[i]}) out of range [0, {sz}): {v}")
    for h, allowed in HYB_MODEL_GATES:
        if a[H_MODEL] not in allowed:
            a[h] = 0
    for h, allowed in HYB_SELTYPE_GATES:
        if a[H_SELTYPE] not in allowed:
            a[h] = 0
    return a


def active_continuous(d) -> np.ndarray:
    """Boolean mask of the continuous heads that influence the generation for discrete action ``d``."""
    return np.array([True, True, int(d[H_WEIGHTING]) == BOLTZMANN_IDX, int(d[H_MODEL]) == MNFDA_IDX])


def split_action(action):
    """``(discrete list, continuous array)`` from a flat vector or a ``{"discrete","continuous"}`` dict."""
    if isinstance(action, dict):
        d, c = action["discrete"], action["continuous"]
    else:
        arr = np.asarray(action, dtype=float).ravel()
        if arr.size != N_DISCRETE + N_CONT:
            raise ValueError(f"flat action must have {N_DISCRETE + N_CONT} entries, got {arr.size}")
        d, c = arr[:N_DISCRETE], arr[N_DISCRETE:]
    d = np.asarray(d).ravel()
    if not np.all(np.equal(np.mod(d, 1), 0)):
        raise ValueError("discrete heads must be integers")
    return sanitize_discrete(d.astype(int)), np.asarray(c, dtype=float).ravel()


def _factored_proxy(d) -> List[int]:
    """Factored-space action with placeholder ratio / smoothing (overridden by the continuous heads)."""
    return [d[0], d[1], d[2], d[3], d[4], 0, d[5], d[6], d[7], F.ALPHA.index(1.0)]


def build_hybrid_recipe(d, c, problem, pop, ngen, seed, cache) -> Recipe:
    """Assemble the generation's components from the discrete heads ``d`` and the continuous
    parameters ``c`` (decoded dict)."""
    fa = F.sanitize(_factored_proxy(d))
    learner, sampler = F._base_components(fa, problem, pop, ngen, seed, cache)
    model = F.MODELS[fa[0]]
    # PBIL's alpha is a learning rate in (0, 1], not Laplace smoothing: map [0.01, 3.0] -> [0.01, 1.0]
    eff_alpha = (
        float(0.01 + 0.99 * (c["alpha"] - CONT_LOW[1]) / (CONT_HIGH[1] - CONT_LOW[1]))
        if fa[0] == PBIL_IDX
        else c["alpha"]
    )
    if hasattr(learner, "alpha"):
        learner.alpha = eff_alpha                            # cached instance: set every step
    if hasattr(learner, "min_smooth"):
        learner.min_smooth = 0.0                             # let continuous alpha < 1 take effect on TreeEDA
    if fa[0] == MNFDA_IDX and hasattr(learner, "threshold"):
        learner.threshold = c["threshold"]
    if fa[3] == 1 and fa[0] in F.MPC_MODEL_IDX:
        sampler = (SampleBNWithMPC(base_sampler=sampler, n_samples=pop) if model == "BN"
                   else SampleFDAWithMPC(n_samples=pop))
    ratio = c["selection_ratio"]
    st = F.SEL_TYPES[fa[4]]
    if st == "truncation":
        sel = TruncationSelection(ratio=ratio)
    elif st == "tournament":
        sel = TournamentSelection(tournament_size=F.S_TOURN[fa[6]], ratio=ratio)
    elif st == "boltzmann":
        sel = BoltzmannSelection(ratio=ratio, temperature=F.S_BOLTZ[fa[6]])
    else:
        sel = RankingSelection(ratio=ratio, selection_pressure=F.S_RANK[fa[6]])
    elit = F.ELITISM[fa[8]]
    repl = (ElitistReplacement(n_elite=1) if elit == "one"
            else ElitistReplacement(n_elite=max(1, int(round(ratio * pop)))) if elit == "best" else None)
    return Recipe(name=f"{model}/{st}(r{ratio:.2f})/{F.WEIGHTING[fa[7]]}/{elit}/a{eff_alpha:.2f}",
                  learning=learner, sampling=sampler, selection=sel, replacement=repl,
                  learning_params={"alpha": eff_alpha}, sampling_params={}, selection_params={},
                  replacement_params={}, selection_weighting=F.WEIGHTING[fa[7]],
                  weighting_beta=c["beta"])


class HybridFactoredEDAEnv(EDAEnv):
    """EDAEnv over the hybrid action space with restart control and extended descriptors."""

    def __init__(self, eval_descriptors: bool = False, **kwargs):
        """``eval_descriptors=True`` appends the duplicate rate to the observation (width
        ``N_DESCRIPTORS_EVALS``); the evaluation-budget options (``eval_budget``,
        ``unique_evals``) and the ``aocc_evals`` reward come from :class:`EDAEnv`."""
        kwargs.setdefault("menu", None)
        super().__init__(**kwargs)
        self.eval_descriptors = bool(eval_descriptors)
        self._ext_mode = "evals" if eval_descriptors else True
        self.action_space = spaces.Dict({
            "discrete": spaces.MultiDiscrete(HYB_HEAD_SIZES),
            "continuous": spaces.Box(-1.0, 1.0, shape=(N_CONT,), dtype=np.float32)})
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, dtype=np.float32,
            shape=(N_DESCRIPTORS_EVALS if eval_descriptors else N_DESCRIPTORS_EXT,))

    def _on_reset_build(self):
        self._cache = {}
        self.recipes = None

    def _obs(self):
        self.state.dup_rate = self.dup_rate
        return compute_descriptors(self.pop, self.fit, self.card, self.state, self.rng,
                                   self.sel_ratio, extended=self._ext_mode)

    def reset(self, *, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        # evals_budget: eval_budget if given, else the nominal (budget + 1) * pop_size (EDAEnv)
        self.state.evals_budget = self.evals_budget
        self.state.evals_used = float(self.evals)
        self.best_x = self.pop[int(np.argmax(self.fit))].copy()
        info["evals_budget"] = self.evals_budget
        return self._obs(), info

    # -- restart ---------------------------------------------------------------
    def _restart(self, mode: int):
        strat = StagnationRestart(keep_best=True,
                                  regeneration="partial" if mode == 1 else "full",
                                  keep_fraction=SOFT_KEEP_FRACTION if mode == 1 else 0.0)
        self.pop = strat.regenerate(self.n, self.pop_size, self.card, self.best_x,
                                    float(self.state.best_so_far), rng=self.rng)
        self.fit = self._evaluate(self.pop)
        rb = float(self.fit.max())
        if rb >= self.state.best_so_far:
            self.best_x = self.pop[int(np.argmax(self.fit))].copy()
        # Clear cached stateful learners (e.g. LearnPBIL probability vector) on restart
        self._cache.clear()
        self.state.n_restarts += 1
        self.state.gens_since_restart = 0
        self.state.prev_div_pop = _per_locus_entropy(self.pop, self.card)
        return rb

    def step(self, action):
        import time
        d, u = split_action(action)
        c = decode_continuous(u)
        active = active_continuous(d)
        if self._done:
            best_so_far = self.state.best_so_far
            norm_best = (self.reward_obj._norm_best(best_so_far) if np.isfinite(self.opt)
                         else float("nan"))
            info = {"best_so_far": best_so_far, "norm_best": norm_best, "evals": self.evals,
                    "gen": self.state.gen, "gen_time": 0.0, "dup_rate": self.dup_rate,
                    "restart": RESTART_MODES[d[H_RESTART]], "n_restarts": self.state.n_restarts,
                    "failed": False, "params": c, "recipe": "done",
                    "inactive": [n for n, a in zip(CONT_NAMES, active) if not a]}
            return self._obs(), 0.0, True, False, info
        prev_best = self.state.best_so_far
        restart_best = -np.inf
        t0 = time.perf_counter()
        restarted = d[H_RESTART] > 0
        if restarted and self.evals < self.evals_budget:
            restart_best = self._restart(d[H_RESTART])
        failed = False
        recipe = None
        if self.evals < self.evals_budget:
            try:
                recipe = build_hybrid_recipe(d, c, self.problem, self.pop_size, self.budget,
                                             self._iseed, self._cache)
                self._run_generation(recipe)
            except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError):
                failed = True
                recipe = None                                     # the population is left unchanged
        gen_time = time.perf_counter() - t0

        mean_f, std_f = float(self.fit.mean()), float(self.fit.std())
        best_f = float(self.fit.max())
        if best_f >= max(self.state.best_so_far, restart_best):
            self.best_x = self.pop[int(np.argmax(self.fit))].copy()
        best_so_far = max(prev_best, best_f, restart_best)
        div_pop = _per_locus_entropy(self.pop, self.card)
        self.state.evals_used = float(self.evals)
        done = (self.state.gen + 1) >= self.budget or self.evals >= self.evals_budget
        self._done = bool(done)
        reward = self.reward_obj.step(best_so_far, prev_best, mean_f, self.state.prev_mean,
                                      self.state.prev_std, done)
        if done and self.reward_kind == "aocc_evals":
            reward += self.aocc_evals()
        if failed:
            reward += FAILURE_PENALTY
        if self.time_limit is not None and gen_time > self.time_limit:
            reward += self.time_penalty
        if self.time_coef:
            reward -= self.time_coef * gen_time
        self.state.dup_rate = self.dup_rate
        obs = compute_descriptors(self.pop, self.fit, self.card, self.state, self.rng,
                                  self.sel_ratio, extended=self._ext_mode)
        self.state.update(mean_f, std_f, max(best_f, restart_best), div_pop)
        norm_best = (self.reward_obj._norm_best(best_so_far) if np.isfinite(self.opt)
                     else float("nan"))
        recipe_name = (recipe.name if recipe is not None
                       else ("failed" if failed else "budget_exhausted"))
        info = {"best_so_far": best_so_far, "norm_best": norm_best, "evals": self.evals,
                "gen": self.state.gen, "gen_time": gen_time, "dup_rate": self.dup_rate, "restart": RESTART_MODES[d[H_RESTART]],
                "n_restarts": self.state.n_restarts, "failed": failed, "params": c,
                "recipe": recipe_name,
                "inactive": [n for n, a in zip(CONT_NAMES, active) if not a]}
        return obs, float(reward), bool(done), False, info
