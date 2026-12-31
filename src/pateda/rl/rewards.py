"""Phase 4 -- scale-free reward functions.

All rewards are dimensionless and comparable across PBO functions.  The optimum
is known during training (per the initial scope), so the closeness rewards use
it; ``response`` is optimum-free.  Report AOCC/closeness for evaluation
regardless of the training reward.

  closeness  : dense, potential-based normalised best-so-far improvement.  The
               episode return equals the closeness gain (best_final - best_0) /
               (opt - best_0) in [0,1] -- "get as close to the optimum as
               possible".
  response   : accumulated response of selection (mean-fitness gain per
               generation in sigma-units) -- "improve as much as possible every
               generation"; optimum-free.
  aocc       : terminal reward = area over the convergence curve of the
               normalised best-so-far (in [0,1]); rewards reaching good fitness
               *early* (quality + speed).
  aocc_evals : like ``aocc`` but over **evaluations** (unique ones when the env counts
               unique evaluations) instead of generations: the terminal reward is
               :func:`aocc_from_fitness_log` of the run's evaluation log, so it is
               independent of the population size and of how many evaluations a
               generation spends (restarts, local search, duplicates).
"""
import numpy as np

EPS = 1e-9
REWARD_NAMES = ["closeness", "response", "aocc", "aocc_evals"]


class Reward:
    def __init__(self, kind: str, opt: float, ref0: float, range0: float,
                 budget: int):
        """``ref0`` is the *random-baseline* reference (gen-0 mean fitness), so
        normalised closeness ``(best - ref0)/(opt - ref0)`` is an absolute
        quality in [0,1] (1 == optimum), not merely improvement over the lucky
        initial best."""
        if kind not in REWARD_NAMES:
            raise ValueError(f"unknown reward '{kind}', pick from {REWARD_NAMES}")
        self.kind = kind
        self.opt = float(opt)
        self.ref0 = float(ref0)
        self.range0 = max(float(range0), EPS)
        self.budget = int(budget)
        self._span = (max(self.opt - self.ref0, EPS)
                      if np.isfinite(self.opt) and np.isfinite(self.ref0) else EPS)
        self._aocc_sum = 0.0
        self._aocc_steps = 0

    def _norm_best(self, best_so_far: float) -> float:
        if not np.isfinite(self.opt) or not np.isfinite(self.ref0):
            return float("nan")
        if self.opt <= self.ref0:
            return 1.0 if best_so_far >= self.opt - EPS else 0.0
        return float(np.clip((best_so_far - self.ref0) / self._span, 0.0, 1.0))

    def step(self, best_so_far: float, prev_best_so_far: float,
             mean_f: float, prev_mean: float, prev_std: float,
             done: bool) -> float:
        if self.kind == "closeness":
            # increment of the (clipped, absolute) normalised-best metric;
            # episode return telescopes to final_closeness - gen0_closeness in [0,1].
            return max(0.0, self._norm_best(best_so_far) - self._norm_best(prev_best_so_far))
        if self.kind == "response":
            if prev_std <= EPS:
                return 0.0
            return float(np.clip((mean_f - prev_mean) / (prev_std + EPS), -100.0, 100.0))
        if self.kind == "aocc_evals":
            return 0.0                    # terminal reward is added by the env from the run log
        if self.kind == "aocc":
            self._aocc_sum += self._norm_best(best_so_far)
            self._aocc_steps += 1
            if done:
                return self._aocc_sum / max(self._aocc_steps, 1)
            return 0.0
        return 0.0


def make_reward(kind: str):
    """Return a factory ``(opt, ref0, range0, budget) -> Reward`` (ref0 = gen-0
    mean fitness, the random baseline)."""
    def factory(opt, ref0, range0, budget):
        return Reward(kind, opt, ref0, range0, budget)
    return factory


def aocc_from_fitness_log(fitness_log, opt: float, ref0: float, budget: int) -> float:
    """Area over the convergence curve of the normalised best-so-far, over evaluations.

    ``fitness_log`` holds the fitness of every *performed* evaluation in order (the unique
    ones when the env counts unique evaluations).  The curve is the running maximum
    normalised as ``(best - ref0) / (opt - ref0)`` clipped to [0, 1]; it is truncated at
    ``budget`` evaluations, and a run that stops earlier (optimum reached, budget not spent)
    keeps its last value until ``budget`` -- finishing early is rewarded.  The result is the
    mean of the curve over ``budget`` evaluations, in [0, 1].
    """
    f = np.asarray(fitness_log, dtype=float).ravel()
    budget = int(budget)
    if f.size == 0 or budget <= 0:
        return 0.0
    opt_f, ref_f = float(opt), float(ref0)
    if not (np.isfinite(opt_f) and np.isfinite(ref_f)):
        return float("nan")
    best = np.maximum.accumulate(f)[:budget]
    if opt_f <= ref_f:
        curve = np.where(best >= opt_f - EPS, 1.0, 0.0)
    else:
        curve = np.clip((best - ref_f) / (opt_f - ref_f), 0.0, 1.0)
    if curve.size < budget:
        curve = np.concatenate([curve, np.full(budget - curve.size, curve[-1])])
    return float(curve.mean())
