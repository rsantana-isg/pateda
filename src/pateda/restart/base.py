"""Restart strategies for EDAs — shared base + regeneration (Problem P4).

A restart discards the current model/population and regenerates a fresh, diverse
population **while keeping the incumbent best** (k=1 elitism), then continues the
run. This is the discrete-EDA analogue of CMA-ES automatic restarts.

:class:`RestartStrategy` provides the shared **regeneration** (used by every
trigger) and leaves only :meth:`should_restart` to the concrete strategies in
:mod:`pateda.restart.triggers`. Regeneration reuses the partial-sampling idea from
``pateda.sampling.partial``: a *full* restart randomizes every locus, while a
*partial* (soft) restart keeps a fraction of the incumbent's loci fixed and
randomizes the rest — the "fuse complete random generation with partial sampling"
option in the problem statement.
"""

from typing import Any, Optional

import numpy as np

from pateda.core.components import RestartMethod


def _is_continuous(cardinality) -> bool:
    """Continuous problems pass their bounds as a ``(2, n_vars)`` float array."""
    c = np.asarray(cardinality)
    return c.ndim == 2 and c.shape[0] == 2


def _as_cardinality(cardinality, n_vars: int) -> np.ndarray:
    c = np.asarray(cardinality)
    if c.ndim == 0:
        return np.full(n_vars, int(c), dtype=int)
    return c.astype(int)


class RestartStrategy(RestartMethod):
    """Base class for restart strategies: shared regeneration + incumbent elitism.

    Parameters
    ----------
    keep_best : bool
        If True (default), inject the incumbent best as one individual of the new
        population (k=1 elitism) so a restart never loses the best solution.
    regeneration : {"full", "partial"}
        ``"full"`` randomizes every locus of every new individual; ``"partial"``
        keeps a random ``keep_fraction`` of each individual's loci at the
        incumbent's values and randomizes the rest (a soft restart that stays near
        the incumbent basin — reuses the partial-sampling template idea).
    keep_fraction : float
        Fraction of loci kept from the incumbent in ``"partial"`` regeneration.
    """

    def __init__(self, keep_best: bool = True, regeneration: str = "full",
                 keep_fraction: float = 0.0):
        if regeneration not in ("full", "partial"):
            raise ValueError("regeneration must be 'full' or 'partial'")
        self.keep_best = bool(keep_best)
        self.regeneration = regeneration
        self.keep_fraction = float(keep_fraction)
        self.n_restarts = 0

    # -- regeneration (shared by every trigger) --------------------------- #
    def regenerate(
        self,
        n_vars: int,
        pop_size: int,
        cardinality: np.ndarray,
        incumbent: Optional[np.ndarray],
        incumbent_fitness: Optional[Any] = None,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> np.ndarray:
        """Return a fresh (unevaluated) population; row 0 is the incumbent when
        ``keep_best`` and an incumbent is available."""
        if rng is None:
            rng = np.random.default_rng()

        new_pop = self._random_population(n_vars, pop_size, cardinality, rng)

        # Partial (soft) restart: keep a fraction of the incumbent's loci fixed.
        if (self.regeneration == "partial" and self.keep_fraction > 0.0
                and incumbent is not None):
            incumbent = np.asarray(incumbent, dtype=new_pop.dtype)
            keep_mask = rng.random((pop_size, n_vars)) < self.keep_fraction
            new_pop = np.where(keep_mask, incumbent[None, :], new_pop)

        # k=1 elitism: inject the incumbent as one individual.
        if self.keep_best and incumbent is not None:
            new_pop[0] = np.asarray(incumbent, dtype=new_pop.dtype)

        return new_pop

    @staticmethod
    def _random_population(n_vars: int, pop_size: int, cardinality, rng) -> np.ndarray:
        """Uniform random population: integers per variable, or uniform in the bounds
        for continuous problems (``cardinality`` of shape ``(2, n_vars)``)."""
        if _is_continuous(cardinality):
            b = np.asarray(cardinality, dtype=float)
            return b[0][None, :] + rng.random((pop_size, n_vars)) * (b[1] - b[0])[None, :]
        card = _as_cardinality(cardinality, n_vars)
        new_pop = np.empty((pop_size, n_vars), dtype=int)
        for j in range(n_vars):
            new_pop[:, j] = rng.integers(0, int(card[j]), size=pop_size)
        return new_pop

    def config_delta(self) -> Optional[dict]:
        """Optional configuration change to apply right after the last :meth:`regenerate`.

        Returns ``None`` (default: nothing to change) or a dict with any of

        * ``"pop_size"``: new population size (the EDA also updates the sampler's ``n_samples``),
        * ``"attributes"``: ``{"selection" | "learning" | "sampling" | "replacement":
          {attr: value}}`` -- existing attributes of those components to overwrite
          (e.g. ``{"selection": {"ratio": 0.3}, "learning": {"alpha": 0.5}}``).

        ``EDA.run`` calls this hook once per restart; strategies that never change the
        configuration need not override it.
        """
        return None

    def reset(self) -> None:
        """Reset per-restart detector state. Subclasses override and should call
        ``super().reset()`` if they add state; ``n_restarts`` persists across the
        run (it is a cumulative counter, reset only by :meth:`reset_all`)."""
        pass

    def reset_all(self) -> None:
        """Full reset including the cumulative restart counter (start of a run)."""
        self.n_restarts = 0
        self.reset()

    def notify_restart(self) -> None:
        """Called by the EDA right after a restart is performed."""
        self.n_restarts += 1
        self.reset()
