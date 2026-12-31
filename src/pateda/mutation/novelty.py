"""
Novelty (duplicate-avoiding) mutation

Replaces every sampled solution that was **already evaluated** in the current run by a
nearby unseen one: it flips 1, 2, 3, ... random bits (the flip count grows with the
number of failed attempts, up to ``max_flips``) until an unseen neighbour is found.  It is
the mutation-slot counterpart of P3's duplicate prevention: no evaluation is spent on a
solution the run has already scored.  Binary variables only.

The EDA driver gives the operator the run's evaluation archive (``needs_archive``), so no
explicit wiring is needed: put ``NoveltyMutation()`` in ``EDAComponents(mutation=...)``.
Combined with ``EDA(cache_evaluations=True)`` the saved evaluations show up as a lower
unique-evaluation count for the same trajectory quality.

References
----------
- Prototype in the EDA-vs-P3 campaign (``campaign/operators.py``, operator O1b).
- Duplicate prevention of P3: Goldman & Punch (2014), "Parameter-less population pyramid",
  GECCO.
"""

from typing import Any, Optional

import numpy as np

from pateda.core.components import MutationMethod


class NoveltyMutation(MutationMethod):
    """Replace already-evaluated individuals by unseen neighbours (see module docstring).

    Parameters
    ----------
    max_flips : int
        Largest number of bits flipped when searching an unseen neighbour.
    attempts_per_level : int
        Random neighbours tried at each flip count before the count grows (the total is
        ``attempts_per_level * max_flips``).

    Attributes
    ----------
    repaired : int
        Individuals replaced so far (across generations).
    """

    needs_archive = True

    def __init__(self, max_flips: int = 8, attempts_per_level: int = 5):
        if max_flips < 1 or attempts_per_level < 1:
            raise ValueError("max_flips and attempts_per_level must be >= 1")
        self.max_flips = int(max_flips)
        self.attempts_per_level = int(attempts_per_level)
        self.repaired = 0

    def reset(self) -> None:
        self.repaired = 0

    def mutate(self, n_vars: int, cardinality: np.ndarray, population: np.ndarray,
               rng: Optional[np.random.Generator] = None, archive: Any = None,
               **params: Any) -> np.ndarray:
        if archive is None or not getattr(archive, "archive", False):
            return population.copy()
        card = np.asarray(cardinality)
        if card.ndim != 1 or np.any(card != 2):
            raise ValueError("NoveltyMutation supports binary variables only")
        rng = rng or np.random.default_rng()
        P = population.copy()
        seen_here = set()                      # duplicates inside the batch count as seen too
        eff_max = min(self.max_flips, n_vars)
        for r in range(P.shape[0]):
            key = P[r].tobytes()
            if archive.seen(P[r]) or key in seen_here:
                found = False
                for k in range(1, eff_max + 1):
                    n_tries = 1 if k == n_vars else self.attempts_per_level
                    for _ in range(n_tries):
                        y = P[r].copy()
                        idx = rng.choice(n_vars, size=k, replace=False)
                        y[idx] = 1 - y[idx]
                        if not archive.seen(y) and y.tobytes() not in seen_here:
                            P[r] = y
                            self.repaired += 1
                            found = True
                            break
                    if found:
                        break
            seen_here.add(P[r].tobytes())
        return P
