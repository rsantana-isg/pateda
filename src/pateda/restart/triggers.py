"""Concrete restart triggers (Problem P4).

Each strategy decides *when* to restart; regeneration (keeping the incumbent) is
inherited from :class:`~pateda.restart.base.RestartStrategy`.

* :class:`StagnationRestart` — restart after ``patience`` generations with no
  significant improvement of the best fitness (reuses the ``NoImprovement`` logic,
  but as a trigger that resets after each restart instead of stopping).
* :class:`ConvergenceRestart` — restart when population diversity drops below a
  tolerance (reuses :func:`population_diversity`).
* :class:`ScheduledRestart` — restart on a fixed / doubling / Luby schedule,
  independent of the search state (the classic restart schedules).
* :class:`CompositeRestart` — restart when any wrapped trigger fires.
"""

from typing import Any, List, Optional

import numpy as np

from pateda.restart.base import RestartStrategy
from pateda.stop_conditions.no_improvement import _scalar_best
from pateda.stop_conditions.convergence import population_diversity


class StagnationRestart(RestartStrategy):
    """Restart after ``patience`` consecutive non-improving generations.

    Parameters
    ----------
    patience : int
        Consecutive stagnating generations tolerated before a restart fires.
    epsilon : float
        Minimum best-fitness increase that counts as an improvement.
    reset_best_on_restart : bool
        ``False`` (default): improvement is measured against the best fitness seen in the whole
        run, so after a restart the new population must beat the incumbent to count as
        progress (a restart then fires again after ``patience`` generations without a new
        global best).  ``True``: improvement is measured per restart run -- the reference is
        cleared at every restart, so each restarted run is judged on its own progress.  This is
        what population-sizing schemes (IPOP / BIPOP) need.
    keep_best, regeneration, keep_fraction : see :class:`RestartStrategy`.
    """

    def __init__(self, patience: int = 10, epsilon: float = 1e-6,
                 reset_best_on_restart: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.patience = int(patience)
        self.epsilon = float(epsilon)
        self.reset_best_on_restart = bool(reset_best_on_restart)
        self._best: Optional[float] = None
        self._stall = 0

    def should_restart(self, generation, population, fitness, **params) -> bool:
        current = _scalar_best(fitness)
        if self._best is None or current > self._best + self.epsilon:
            self._best = current
            self._stall = 0
        else:
            self._stall += 1
        return self._stall >= self.patience

    def reset(self) -> None:
        # Keep the incumbent-best reference so a post-restart random population
        # (which is typically worse) does not immediately re-trigger; only the
        # stall counter is cleared -- unless per-run measurement was requested.
        self._stall = 0
        if self.reset_best_on_restart:
            self._best = None

    def reset_all(self) -> None:
        super().reset_all()
        self._stall = 0
        self._best = None


class ConvergenceRestart(RestartStrategy):
    """Restart when population diversity stays below ``tol`` for ``patience`` gens.

    Parameters
    ----------
    tol : float
        Diversity threshold (see :func:`population_diversity`); small, e.g. 1e-2.
    patience : int
        Consecutive low-diversity generations required before a restart fires.
    keep_best, regeneration, keep_fraction : see :class:`RestartStrategy`.
    """

    def __init__(self, tol: float = 1e-2, patience: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.tol = float(tol)
        self.patience = int(patience)
        self._below = 0
        self.last_diversity: Optional[float] = None

    def should_restart(self, generation, population, fitness, **params) -> bool:
        self.last_diversity = population_diversity(population)
        if self.last_diversity < self.tol:
            self._below += 1
        else:
            self._below = 0
        return self._below >= self.patience

    def reset(self) -> None:
        self._below = 0


def luby(i: int) -> int:
    """The i-th term (1-indexed) of the Luby sequence 1,1,2,1,1,2,4,1,1,2,1,1,2,4,8...
    (the optimal universal restart schedule of Luby, Sinclair & Zuckerman 1993)."""
    k = 1
    while True:
        if i == (1 << k) - 1:
            return 1 << (k - 1)
        if (1 << (k - 1)) <= i < (1 << k) - 1:
            return luby(i - (1 << (k - 1)) + 1)
        k += 1


class ScheduledRestart(RestartStrategy):
    """Restart on a state-independent schedule of generation gaps.

    Parameters
    ----------
    schedule : {"fixed", "doubling", "luby"}
        ``"fixed"`` restarts every ``base`` generations; ``"doubling"`` uses gaps
        ``base, 2·base, 4·base, ...``; ``"luby"`` uses ``base × Luby(i)``.
    base : int
        Base period (generations) of the schedule.
    keep_best, regeneration, keep_fraction : see :class:`RestartStrategy`.
    """

    def __init__(self, schedule: str = "luby", base: int = 10, **kwargs):
        super().__init__(**kwargs)
        if schedule not in ("fixed", "doubling", "luby"):
            raise ValueError("schedule must be 'fixed', 'doubling' or 'luby'")
        self.schedule = schedule
        self.base = int(base)
        self._i = 1                       # which restart interval we are on
        self._since = 0                   # generations since the last restart
        self._next_gap = self._gap(1)

    def _gap(self, i: int) -> int:
        if self.schedule == "fixed":
            return self.base
        if self.schedule == "doubling":
            return self.base * (1 << (i - 1))
        return self.base * luby(i)        # luby

    def should_restart(self, generation, population, fitness, **params) -> bool:
        self._since += 1
        if self._since >= self._next_gap:
            return True
        return False

    def reset(self) -> None:
        # Advance to the next interval of the schedule after a restart.
        self._since = 0
        self._i += 1
        self._next_gap = self._gap(self._i)

    def reset_all(self) -> None:
        super().reset_all()
        self._i = 1
        self._since = 0
        self._next_gap = self._gap(1)


class CompositeRestart(RestartStrategy):
    """Restart when *any* of the wrapped triggers fires (logical OR).

    Regeneration settings come from this composite (not the children), so the
    children are used purely as detectors.
    """

    def __init__(self, strategies: List[RestartStrategy], **kwargs):
        super().__init__(**kwargs)
        if not strategies:
            raise ValueError("CompositeRestart requires at least one strategy")
        self.strategies = list(strategies)

    def should_restart(self, generation, population, fitness, **params) -> bool:
        # Evaluate all (no short-circuit) so every child's state stays consistent.
        fired = [s.should_restart(generation, population, fitness, **params)
                 for s in self.strategies]
        return any(fired)

    def reset(self) -> None:
        for s in self.strategies:
            s.reset()

    def reset_all(self) -> None:
        super().reset_all()
        for s in self.strategies:
            if hasattr(s, "reset_all"):
                s.reset_all()
            else:
                s.reset()
