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
"""
import numpy as np

EPS = 1e-9
REWARD_NAMES = ["closeness", "response", "aocc"]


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
        self._span = max(self.opt - self.ref0, EPS)      # for closeness/aocc
        self._aocc_sum = 0.0
        self._aocc_steps = 0

    def _norm_best(self, best_so_far: float) -> float:
        return float(np.clip((best_so_far - self.ref0) / self._span, 0.0, 1.0))

    def step(self, best_so_far: float, prev_best_so_far: float,
             mean_f: float, prev_mean: float, prev_std: float,
             done: bool) -> float:
        if self.kind == "closeness":
            # increment of the (clipped, absolute) normalised-best metric;
            # episode return telescopes to final_closeness - gen0_closeness in [0,1].
            return max(0.0, self._norm_best(best_so_far) - self._norm_best(prev_best_so_far))
        if self.kind == "response":
            return float((mean_f - prev_mean) / (prev_std + EPS))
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
