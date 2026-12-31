"""Population-sizing and basin-aware restarts (IPOP, BIPOP, basin repulsion).

All three wrap a *trigger* (any :class:`~pateda.restart.base.RestartStrategy`, by default a
:class:`~pateda.restart.triggers.StagnationRestart`) that decides **when** to restart, and
change **how** the restarted run is configured:

* :class:`IPOPRestart` -- Increasing POPulation size (Auger & Hansen, CEC 2005): the population
  is multiplied by ``factor`` (default 2) at every restart.
* :class:`BIPOPRestart` -- Bi-POPulation (Hansen, CEC 2009): restarts alternate between a *large*
  regime (population doubled with every large restart) and a *small* regime (a random population
  between the default size and half the last large size), always running the regime that has used
  the smaller evaluation budget so far.
* :class:`BasinRepulsionRestart` -- the archive-based idea of multi-start CMA-ES with basin
  avoidance (e.g. MSC-CMA-ES-style niching): converged optima are archived and the fresh
  population is drawn *away from* the Hamming (or Euclidean, for continuous problems) basins
  already visited.

The population-size / attribute changes are returned through
:meth:`RestartStrategy.config_delta`, which ``EDA.run`` applies after regeneration.
"""
from typing import Any, Dict, List, Optional

import numpy as np

from pateda.restart.base import RestartStrategy, _is_continuous
from pateda.restart.triggers import StagnationRestart


DEFAULT_MAX_POP_SIZE = 65536


def _default_trigger() -> RestartStrategy:
    # per-run stagnation: every restarted (larger / smaller) run is judged on its own progress
    return StagnationRestart(patience=10, reset_best_on_restart=True)


class _WrappedTriggerRestart(RestartStrategy):
    """Shared plumbing: delegate ``should_restart`` to a trigger and track the evaluation budget."""

    def __init__(self, trigger: Optional[RestartStrategy] = None, attributes: Optional[Dict[str, Dict[str, Any]]] = None,
                 **kwargs):
        super().__init__(**kwargs)
        self.trigger = trigger if trigger is not None else _default_trigger()
        self.attributes = {k: dict(v) for k, v in (attributes or {}).items()}
        self._delta: Optional[dict] = None
        self._gen_pop = 0                       # evaluations spent since the last restart
        self._last_best_x: Optional[np.ndarray] = None

    def should_restart(self, generation, population, fitness, **params) -> bool:
        self._gen_pop += int(np.asarray(population).shape[0])
        f = np.asarray(fitness)
        f1 = f if f.ndim == 1 else f.mean(axis=1)
        self._last_best_x = np.array(np.asarray(population)[int(np.argmax(f1))], copy=True)
        return self.trigger.should_restart(generation, population, fitness, **params)

    def reset(self) -> None:
        self.trigger.reset()
        self._gen_pop = 0

    def reset_all(self) -> None:
        super().reset_all()
        if hasattr(self.trigger, "reset_all"):
            self.trigger.reset_all()
        else:
            self.trigger.reset()
        self._delta = None
        self._gen_pop = 0
        self._last_best_x = None

    def notify_restart(self) -> None:
        super().notify_restart()
        if hasattr(self.trigger, "notify_restart"):
            self.trigger.n_restarts = self.n_restarts

    def config_delta(self) -> Optional[dict]:
        d, self._delta = self._delta, None
        return d

    def _make_delta(self, pop_size: Optional[int]) -> Optional[dict]:
        d: dict = {}
        if pop_size is not None:
            d["pop_size"] = int(pop_size)
        if self.attributes:
            d["attributes"] = {k: dict(v) for k, v in self.attributes.items()}
        return d or None


class IPOPRestart(_WrappedTriggerRestart):
    """Multiply the population size by ``factor`` at every restart (IPOP).

    Parameters
    ----------
    trigger : RestartStrategy, optional
        When to restart (default ``StagnationRestart(patience=10)``).
    factor : float
        Growth factor (``> 1``; default 2).
    max_pop_size : int or None
        Upper bound for the population size (default 65536; pass ``None`` to remove the cap).
        Doubling at every stagnation is exponential: without a cap a run that keeps stagnating
        after the optimum is found would exhaust memory, so a finite cap is the safe default.
    attributes : dict, optional
        Extra component attributes to set at every restart, e.g.
        ``{"selection": {"ratio": 0.3}}`` (see :meth:`RestartStrategy.config_delta`).
    keep_best, regeneration, keep_fraction : see :class:`RestartStrategy`.  ``keep_best`` is
        ``False`` by default here: IPOP/BIPOP restarts are *independent* runs, and an injected
        incumbent would both bias the new model toward the old basin and hide the new run's own
        progress from a per-run stagnation trigger.  The best solution of the whole run is still
        returned by the EDA's statistics.
    """

    def __init__(self, trigger: Optional[RestartStrategy] = None, factor: float = 2.0,
                 max_pop_size: Optional[int] = DEFAULT_MAX_POP_SIZE, attributes=None,
                 keep_best: bool = False, **kwargs):
        if not factor > 1.0:
            raise ValueError("factor must be > 1")
        if max_pop_size is not None and max_pop_size < 2:
            raise ValueError("max_pop_size must be >= 2")
        super().__init__(trigger, attributes, keep_best=keep_best, **kwargs)
        self.factor = float(factor)
        self.max_pop_size = None if max_pop_size is None else int(max_pop_size)
        self.pop_size_history: List[int] = []

    def reset_all(self) -> None:
        super().reset_all()
        self.pop_size_history = []

    def regenerate(self, n_vars, pop_size, cardinality, incumbent, incumbent_fitness=None,
                   rng=None, **params):
        new_size = int(round(pop_size * self.factor))
        if self.max_pop_size is not None:
            new_size = min(new_size, self.max_pop_size)
        new_size = max(new_size, 2)
        self.pop_size_history.append(new_size)
        self._delta = self._make_delta(new_size)
        return super().regenerate(n_vars, new_size, cardinality, incumbent, incumbent_fitness,
                                  rng=rng, **params)


class BIPOPRestart(_WrappedTriggerRestart):
    """Bi-population restarts (Hansen 2009): alternate large (doubling) and small regimes.

    The first run uses the default population ``pop0`` (the EDA's initial size, read on the
    first call) and counts as small-regime budget.  At each restart the regime with the
    *smaller* total evaluation budget so far runs next (large on ties); a large restart uses ``pop0 * factor**n_large``, a small restart draws
    ``floor(pop0 * (0.5 * pop_large / pop0) ** (U**2))`` with ``U ~ Uniform(0, 1)`` (never below 2).
    """

    def __init__(self, trigger: Optional[RestartStrategy] = None, factor: float = 2.0,
                 max_pop_size: Optional[int] = DEFAULT_MAX_POP_SIZE, attributes=None,
                 keep_best: bool = False, **kwargs):
        if not factor > 1.0:
            raise ValueError("factor must be > 1")
        if max_pop_size is not None and max_pop_size < 2:
            raise ValueError("max_pop_size must be >= 2")
        super().__init__(trigger, attributes, keep_best=keep_best, **kwargs)
        self.factor = float(factor)
        self.max_pop_size = None if max_pop_size is None else int(max_pop_size)
        self.pop0: Optional[int] = None
        self.n_large = 0
        self.budget_large = 0
        self.budget_small = 0
        self._regime = "default"                # regime of the run that is currently executing
        self.regime_history: List[str] = []
        self.pop_size_history: List[int] = []

    def reset_all(self) -> None:
        super().reset_all()
        self.pop0 = None
        self.n_large = 0
        self.budget_large = 0
        self.budget_small = 0
        self._regime = "default"
        self.regime_history = []
        self.pop_size_history = []

    def _capped_power_size(self, exp: int) -> int:
        """Compute ``round(pop0 * factor**exp)`` without float overflow, capped by ``max_pop_size``."""
        log_val = np.log(max(1, self.pop0)) + exp * np.log(self.factor)
        if self.max_pop_size is not None and log_val >= np.log(self.max_pop_size):
            return self.max_pop_size
        if log_val >= 700.0:
            return self.max_pop_size if self.max_pop_size is not None else int(1e12)
        size = int(round(np.exp(log_val)))
        if self.max_pop_size is not None:
            size = min(size, self.max_pop_size)
        return max(self.pop0, size)

    def regenerate(self, n_vars, pop_size, cardinality, incumbent, incumbent_fitness=None,
                   rng=None, **params):
        if rng is None:
            rng = np.random.default_rng()
        if self.pop0 is None:
            self.pop0 = int(pop_size)           # first restart: the running size is the default
        # account the run that just ended; the initial default-size run belongs to the small
        # regime (Hansen 2009), so the first restart is a large one
        if self._regime == "large":
            self.budget_large += self._gen_pop
        else:
            self.budget_small += self._gen_pop
        large_size = self._capped_power_size(self.n_large + 1)
        if self.budget_large <= self.budget_small:
            self._regime = "large"
            self.n_large += 1
            new_size = large_size
        else:
            self._regime = "small"
            u = float(rng.random())
            last_large = self._capped_power_size(self.n_large)
            ratio = max(1.0, 0.5 * last_large / self.pop0)
            new_size = int(np.floor(self.pop0 * (ratio ** (u * u))))
            if self.max_pop_size is not None:
                new_size = min(new_size, self.max_pop_size)
        new_size = max(new_size, 2)
        self.regime_history.append(self._regime)
        self.pop_size_history.append(new_size)
        self._delta = self._make_delta(new_size)
        return super().regenerate(n_vars, new_size, cardinality, incumbent, incumbent_fitness,
                                  rng=rng, **params)


class BasinRepulsionRestart(_WrappedTriggerRestart):
    """Restart away from the basins of previously converged optima.

    At every restart the best individual of the converged population is added to an archive.
    The fresh population is drawn from an oversampled random pool, keeping the individuals
    whose distance to *every* archived optimum is at least ``radius``; if too few qualify the
    farthest ones fill the population.  Distance is the Hamming distance (number of differing
    loci) for discrete problems and the Euclidean distance in the unit-scaled box for
    continuous ones.

    Parameters
    ----------
    radius : float
        Basin radius: a fraction of ``n_vars`` for Hamming distance (default ``0.25``) or of
        the box diagonal for continuous problems.
    oversample : int
        Size of the random candidate pool as a multiple of ``pop_size`` (default 10).
    archive_limit : int, optional
        Keep only the most recent optima.
    keep_best : bool
        Defaults to ``False`` here (injecting the incumbent would put one individual in an
        already-visited basin); set ``True`` to keep k=1 elitism.
    """

    def __init__(self, trigger: Optional[RestartStrategy] = None, radius: float = 0.25,
                 oversample: int = 10, archive_limit: Optional[int] = None, attributes=None,
                 keep_best: bool = False, **kwargs):
        if not 0.0 < radius <= 1.0:
            raise ValueError("radius must be in (0, 1]")
        if oversample < 1:
            raise ValueError("oversample must be >= 1")
        if archive_limit is not None and int(archive_limit) < 1:
            raise ValueError("archive_limit must be >= 1 or None")
        super().__init__(trigger, attributes, keep_best=keep_best, **kwargs)
        self.radius = float(radius)
        self.oversample = int(oversample)
        self.archive_limit = None if archive_limit is None else int(archive_limit)
        self.archive: List[np.ndarray] = []

    def reset_all(self) -> None:
        super().reset_all()
        self.archive = []

    def _distances(self, pool: np.ndarray, cardinality) -> np.ndarray:
        A = np.array(self.archive)
        if _is_continuous(cardinality):
            b = np.asarray(cardinality, dtype=float)
            span = np.maximum(b[1] - b[0], 1e-12)
            P = (pool - b[0]) / span
            Q = (A - b[0]) / span
            d = np.sqrt(((P[:, None, :] - Q[None, :, :]) ** 2).sum(axis=2))
            return (d / np.sqrt(pool.shape[1])).min(axis=1)       # fraction of the box diagonal
        d = (pool[:, None, :] != A[None, :, :]).sum(axis=2)
        return (d / pool.shape[1]).min(axis=1)                    # fraction of differing loci

    def regenerate(self, n_vars, pop_size, cardinality, incumbent, incumbent_fitness=None,
                   rng=None, **params):
        if rng is None:
            rng = np.random.default_rng()
        if self._last_best_x is not None:
            self.archive.append(np.array(self._last_best_x, copy=True))
            if self.archive_limit is not None and len(self.archive) > self.archive_limit:
                self.archive = self.archive[-int(self.archive_limit):]
        self._delta = self._make_delta(None)
        pool = self._random_population(n_vars, max(pop_size, 1) * self.oversample, cardinality, rng)
        if self.archive:
            dist = self._distances(pool, cardinality)
            ok = np.flatnonzero(dist >= self.radius)
            if ok.size >= pop_size:
                chosen = rng.choice(ok, size=pop_size, replace=False)
            else:
                far_first = np.argsort(-dist, kind="stable")
                chosen = far_first[:pop_size]                      # farthest available fill the rest
            new_pop = pool[chosen]
        else:
            new_pop = pool[:pop_size]
        if self.regeneration == "partial" and self.keep_fraction > 0.0 and incumbent is not None:
            keep = rng.random(new_pop.shape) < self.keep_fraction
            new_pop = np.where(keep, np.asarray(incumbent, dtype=new_pop.dtype)[None, :], new_pop)
        if self.keep_best and incumbent is not None:
            new_pop[0] = np.asarray(incumbent, dtype=new_pop.dtype)
        return new_pop

    def min_distance_to_archive(self, population: np.ndarray, cardinality) -> np.ndarray:
        """Distance (fraction of loci / box diagonal) of each individual to its nearest archived optimum."""
        if not self.archive:
            return np.full(np.asarray(population).shape[0], np.inf)
        return self._distances(np.asarray(population), cardinality)
