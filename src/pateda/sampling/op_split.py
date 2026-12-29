"""Adaptive split of the evaluations of a generation among full sampling, partial sampling and blocked hill climbing (BHC).

``OperatorSplit`` implements the *worst-improvement* scheme (tag ``OSPLIT.worst``) of the TriModel study
(:mod:`pateda.sampling.tri_model`, ``SPLIT.improvement`` with ``TT.worst``, formerly ``SPLIT.worst_improvement``) for three **operators** instead of three models: the share of the
``N`` evaluations of generation ``t`` that goes to operator ``m`` is proportional to

    p_m = total_improved_m / total_sampled_m ,

the cumulative fraction, over all previous generations, of the offspring of operator ``m`` that beat the worst fitness of the population
``P_{t-1}`` (before the replacement of that generation).  Generation 0 (no history) and total stagnation (all ``p_m = 0``) use the uniform split
(``N // 3`` each, the remainder distributed one by one).  Every operator keeps a floor of ``floor_frac * N`` evaluations.

What is an *offspring* of each operator:
  * full sampling: the rows of the full model (including the MPC row);
  * partial sampling: the rows with one clique re-sampled;
  * BHC: every candidate evaluated by the climber (one evaluation = one offspring).
The yardstick is the same for the three: fitness > min fitness of ``P_{t-1}``.

``SampleOperatorSplit`` is the sampler of the BHC variants with this split: per generation it draws the allocation, samples
``n_full + n_part`` rows (MPC + full rows + partial rows, parents drawn at random) and leaves the remaining ``N - n_full - n_part``
evaluations to the BHC stage of the replacement (:class:`~pateda.replacement.jts_replacement.BHCReplacement`).
"""
from typing import Any, List, Optional, Tuple

import numpy as np

from pateda.core.components import SamplingMethod
from pateda.sampling.hybrid_jt import RhoSchedule

OPS = ("full", "partial", "bhc")


def allocate_proportional(total: int, weights, min_floor: int = 1) -> List[int]:
    """Largest-remainder (Hare-Niemeyer) allocation of ``total`` units with a minimum of ``min_floor`` per operator
    (same rule as ``pateda.sampling.tri_model._allocate_proportional``)."""
    w = np.asarray(weights, dtype=float)
    k = len(w)
    total = int(total)
    if min_floor * k > total:
        q, r = divmod(total, k)
        return [q + (1 if i < r else 0) for i in range(k)]
    s = w.sum()
    wn = np.full(k, 1.0 / k) if s <= 0 else w / s
    rem_total = total - k * min_floor
    exact = rem_total * wn
    base = np.floor(exact).astype(int)
    rem = rem_total - int(base.sum())
    order = np.argsort(-(exact - base), kind="stable")
    for i in order[:rem]:
        base[i] += 1
    return [int(x) for x in (base + min_floor)]


def uniform_split(total: int, k: int = 3) -> List[int]:
    q, r = divmod(int(total), k)
    return [q + (1 if i < r else 0) for i in range(k)]


class OperatorSplit:
    """State and allocation rule of the worst-improvement split."""

    def __init__(self, floor_frac: float = 0.05):
        if not 0.0 <= floor_frac < 1.0 / 3.0:
            raise ValueError("floor_frac must be in [0, 1/3)")
        self.floor_frac = float(floor_frac)
        self.total_sampled = np.zeros(3, dtype=np.int64)
        self.total_improved = np.zeros(3, dtype=np.int64)
        self.last_alloc: Optional[List[int]] = None
        self.last_rates: Optional[np.ndarray] = None
        self.fallback = False
        self.history: List[dict] = []

    def rates(self) -> np.ndarray:
        r = np.zeros(3)
        nz = self.total_sampled > 0
        r[nz] = self.total_improved[nz] / self.total_sampled[nz]
        return r

    def allocate(self, n_total: int) -> Tuple[int, int, int]:
        """Evaluations of this generation for (full, partial, bhc); sums to ``n_total``."""
        r = self.rates()
        self.last_rates = r
        if self.total_sampled.sum() == 0 or r.sum() <= 0.0:
            self.fallback = True
            alloc = uniform_split(n_total)
        else:
            self.fallback = False
            floor = max(2, int(round(self.floor_frac * n_total)))
            alloc = allocate_proportional(n_total, r, min_floor=floor)
        self.last_alloc = list(alloc)
        return tuple(alloc)

    def observe(self, n_sampled, n_improved) -> None:
        """Add the counts of one generation (3-vectors)."""
        ns, ni = np.asarray(n_sampled, dtype=np.int64), np.asarray(n_improved, dtype=np.int64)
        self.total_sampled += ns
        self.total_improved += ni
        self.history.append(dict(alloc=list(self.last_alloc) if self.last_alloc else None, sampled=ns.tolist(), improved=ni.tolist(),
                                 fallback=self.fallback))


class SampleOperatorSplit(SamplingMethod):
    """Sampler of the BHC variants with an adaptive split.

    ``mpc_sampler`` is :class:`~pateda.sampling.jts_mpc.SampleJTSWithMPC` around ``hybrid`` (:class:`SampleScheduledHybrid`); the
    allocation sets the number of rows and the fraction of full rows of the hybrid for the generation.
    """

    def __init__(self, mpc_sampler, hybrid, split: OperatorSplit, pop_size: int, bridge=None, mpc_rows: int = 1):
        self.mpc_sampler = mpc_sampler
        self.hybrid = hybrid
        self.split = split
        self.pop_size = int(pop_size)
        self.bridge = bridge
        self.mpc_rows = int(mpc_rows)

    def sample(self, n_vars, model, cardinality, aux_pop=None, aux_fitness=None, rng=None, **params):
        if rng is None:
            rng = np.random.default_rng()
        n_full, n_part, n_bhc = self.split.allocate(self.pop_size)
        m = n_full + n_part
        if self.bridge is not None:
            self.bridge.model_ref = model
            self.bridge.op_alloc = (n_full, n_part, n_bhc)
        n_rows = max(1, m - self.mpc_rows)
        full_rows = min(n_rows, max(0, n_full - self.mpc_rows))      # the MPC row counts as a full-sampling offspring
        self.hybrid.rho_schedule = RhoSchedule("fixed", full_rows / n_rows)
        sub = {k: v for k, v in params.items() if k != "n_samples"}
        if aux_pop is None:
            return self.mpc_sampler.sample(n_vars, model, cardinality, aux_pop=None, aux_fitness=None, rng=rng, n_samples=m, **sub)
        pop = np.asarray(aux_pop)
        idx = rng.choice(pop.shape[0], size=min(m, pop.shape[0]), replace=False)
        fit = None if aux_fitness is None else np.asarray(aux_fitness)[idx]
        return self.mpc_sampler.sample(n_vars, model, cardinality, aux_pop=pop[idx], aux_fitness=fit, rng=rng, n_samples=m, **sub)
