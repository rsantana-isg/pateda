"""Hybrid partial/full sampler and k / rho schedules for the JTS family.

``SampleScheduledHybrid`` generates every row with the partial sampler (row ``i``
derived from ``aux_pop[i]``, so parent-offspring alignment is preserved), then
overwrites ``round(rho * N)`` randomly chosen rows with full BN draws.  The
overwritten indices are published in ``bridge.full_idx``.  ``rho=0`` consumes the
random stream exactly like the plain partial sampler; ``rho=1`` is pure full sampling.

Schedules read the stagnation counters kept by ``BridgeReplacement`` in the shared
:class:`~pateda.sampling.jts_mpc.JTSBridge` (``stagnant`` = generations since the
best fitness last improved, ``improved`` = last generation improved it).
"""
import math
from typing import Optional, Union

import numpy as np

from pateda.core.components import SamplingMethod
from pateda.sampling.jts_mpc import JTSBridge


class KSchedule:
    """Number of cliques re-sampled per individual.

    ``spec``: int (fixed), ``'auto16'`` (ceil(n/16)) or ``'adaptive'`` (start at 1,
    double after every ``g`` stagnant generations up to ``n//8``, halve on improvement).
    """

    def __init__(self, spec: Union[int, str] = 1, n_vars: int = 1, g: int = 2):
        self.spec = spec
        self.n_vars = int(n_vars)
        self.g = max(1, int(g))
        self.k_max = max(1, self.n_vars // 8)
        self._k = 1
        self._last_double_gen = -1

    def __call__(self, bridge: Optional[JTSBridge]) -> int:
        spec = self.spec
        if callable(spec):                      # a KDraw: per-solution draw done by the sampler
            return spec
        if spec == "auto16":
            return max(1, math.ceil(self.n_vars / 16))
        if spec == "adaptive":
            if bridge is not None:
                if bridge.improved:
                    self._k = max(1, self._k // 2)
                    self._last_double_gen = bridge.generation
                elif (bridge.stagnant >= self.g
                      and bridge.generation - self._last_double_gen >= self.g):
                    self._k = min(self.k_max, self._k * 2)
                    self._last_double_gen = bridge.generation
            return self._k
        return max(1, int(spec))

    def reset(self):
        self._k = 1
        self._last_double_gen = -1


class RhoSchedule:
    """Fraction of rows drawn by the full sampler.

    ``fixed``: ``rho0``.  ``stagn``: start at ``rho0``, multiply by ``decay`` after
    every ``g`` stagnant generations (floor ``rho_min``).  ``linear``: decrease
    linearly from ``rho0`` to ``rho_min`` over ``horizon`` generations.
    """

    def __init__(self, kind: str = "fixed", rho0: float = 0.5, rho_min: float = 0.0,
                 decay: float = 0.5, g: int = 3, horizon: int = 100):
        if kind not in ("fixed", "stagn", "linear"):
            raise ValueError(f"unknown rho schedule {kind!r}")
        self.kind = kind
        self.rho0 = float(rho0)
        self.rho_min = float(rho_min)
        self.decay = float(decay)
        self.g = max(1, int(g))
        self.horizon = max(1, int(horizon))
        self._rho = self.rho0
        self._last_decay_gen = -1

    def __call__(self, bridge: Optional[JTSBridge]) -> float:
        if self.kind == "fixed" or bridge is None:
            return self.rho0
        if self.kind == "linear":
            frac = min(1.0, bridge.generation / self.horizon)
            return self.rho0 + (self.rho_min - self.rho0) * frac
        if (bridge.stagnant >= self.g
                and bridge.generation - self._last_decay_gen >= self.g):
            self._rho = max(self.rho_min, self._rho * self.decay)
            self._last_decay_gen = bridge.generation
        return self._rho

    def reset(self):
        self._rho = self.rho0
        self._last_decay_gen = -1


class SampleScheduledHybrid(SamplingMethod):
    """Partial sampler (scheduled ``k``) with a scheduled fraction of full rows."""

    def __init__(self, base_partial, base_full, n_samples,
                 k_schedule: Optional[KSchedule] = None,
                 rho_schedule: Optional[RhoSchedule] = None,
                 bridge: Optional[JTSBridge] = None,
                 full_at: str = "rand", skip_worst: int = 0):
        if full_at not in ("rand", "worst"):
            raise ValueError("full_at must be 'rand' or 'worst'")
        # full_at='worst': the full-sampled rows go to the worst-fitness slots, so under
        # parent-offspring replacement they replace the worst solutions if better.
        # skip_worst reserves the very worst slots (e.g. the one used by the MPC rule).
        self.full_at = full_at
        self.skip_worst = int(skip_worst)
        self.partial = base_partial
        self.full = base_full
        self.n_samples = int(n_samples)
        self.k_schedule = k_schedule if k_schedule is not None else KSchedule(1)
        self.rho_schedule = (rho_schedule if rho_schedule is not None
                             else RhoSchedule("fixed", 0.0))
        self.bridge = bridge

    def sample(self, n_vars, model, cardinality, aux_pop=None, aux_fitness=None,
               rng=None, **params):
        if rng is None:
            rng = np.random.default_rng()
        n = int(params.get("n_samples", self.n_samples))
        rest = {k: v for k, v in params.items() if k not in ("n_samples", "k")}
        k = self.k_schedule(self.bridge)
        k_log = k if callable(k) else int(k)
        if not callable(k):
            k = int(k)
        rho = float(min(1.0, max(0.0, self.rho_schedule(self.bridge))))
        n_full = int(round(rho * n))
        if self.bridge is not None:
            self.bridge.k_used = getattr(k, "k_max", None) if callable(k) else k_log
            self.bridge.rho_used = rho
        if n_full >= n or aux_pop is None:
            rows = np.asarray(self.full.sample(
                n_vars, model, cardinality, rng=rng, n_samples=n, **rest)).astype(int)
            if self.bridge is not None:
                self.bridge.full_idx = np.arange(n)
            return rows
        rows = np.asarray(self.partial.sample(
            n_vars, model, cardinality, aux_pop=aux_pop, aux_fitness=aux_fitness,
            rng=rng, n_samples=n, k=k, **rest)).astype(int)
        if callable(k) and self.bridge is not None and getattr(k, "last_ks", None) is not None:
            self.bridge.k_used = float(np.mean(k.last_ks))     # mean k actually drawn
        idx = np.empty(0, dtype=int)
        if n_full > 0:
            if self.full_at == "worst" and aux_fitness is not None:
                f = np.asarray(aux_fitness, dtype=float)
                f = f.mean(axis=1) if f.ndim == 2 else f.reshape(-1)
                order = np.argsort(f[:n], kind="stable")
                skip = min(self.skip_worst, max(0, n - n_full))
                idx = np.sort(order[skip:skip + n_full])
            else:
                idx = np.sort(rng.choice(n, size=n_full, replace=False))
            rows[idx] = np.asarray(self.full.sample(
                n_vars, model, cardinality, rng=rng, n_samples=n_full, **rest)).astype(int)
        if self.bridge is not None:
            self.bridge.full_idx = idx
        return rows
