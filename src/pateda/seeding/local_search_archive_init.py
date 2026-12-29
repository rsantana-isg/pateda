"""Local-search archive seeding.

Implements the initial archive used in ``docs/trap5_structure_learning_study.pdf``
(Sec. 2.2) and ``docs/trap5_jt_screening_study.pdf`` (Sec. 3.1).  The archive is
built by repeating a two-phase routine ``m`` times:

1. **Local-search pass** (``n + 1`` solutions).  A uniform random solution ``x0`` is
   evaluated.  Then, traversing a random permutation of the variables, a one-flip
   mutant of the *current* solution is evaluated for each variable; if it improves
   the fitness, it becomes the current solution.  ``x0`` and every probed mutant
   are archived.
2. **Diversity complement** (``n - 1`` solutions).  Uniform random solutions.

Each repetition therefore costs exactly ``2n`` evaluations.  On deceptive modular
problems (e.g. Trap-5) the greedy pass drags every block towards a deceptive
attractor, which injects the pairwise dependence (non-zero mutual information)
that structure learners need, while the random complement keeps the variance of
every variable.

Fitness is maximised.  For variables with more than two values, the "flip" sets the
variable to a uniformly drawn *different* value.  All evaluations are cached in
``pop_fitness`` so the EDA does not re-evaluate generation 0.
"""

from typing import Any, Callable, Optional
import numpy as np

from pateda.core.components import SeedingMethod


class LocalSearchArchiveInit(SeedingMethod):
    """Archive of single-pass 1-flip local-search trajectories plus random solutions.

    Parameters
    ----------
    fitness_func : callable, optional
        Objective ``f(x) -> float`` (maximised).  Normally supplied by the EDA through
        the seeding parameters, so evaluations are counted by the EDA's tracker.
    n_random : int, optional
        Random solutions per repetition (phase 2).  Default ``n_vars - 1`` so that a
        repetition holds ``2 * n_vars`` solutions, as in the studies.
    shuffle : bool, default False
        Shuffle the final archive rows (the order carries no information for the
        learners, but this removes the trajectory ordering if wanted).

    Notes
    -----
    Repetitions are generated until ``pop_size`` solutions are archived and the last
    repetition is truncated; ``pop_size = 2 * n_vars * m`` reproduces exactly ``m``
    repetitions (``N = 2nm``).  The cost is ``pop_size`` evaluations, all cached in
    ``pop_fitness``.
    """

    def __init__(
        self,
        fitness_func: Optional[Callable[[np.ndarray], float]] = None,
        n_random: Optional[int] = None,
        shuffle: bool = False,
    ):
        self.fitness_func = fitness_func
        self.n_random = n_random
        self.shuffle = bool(shuffle)
        self.pop_fitness: Optional[np.ndarray] = None
        self.n_repetitions: int = 0

    @staticmethod
    def _flip(x: np.ndarray, v: int, card: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        y = x.copy()
        c = int(card[v])
        if c == 2:
            y[v] = 1 - y[v]
        elif c > 2:
            y[v] = (y[v] + rng.integers(1, c)) % c
        return y

    def seed(
        self,
        n_vars: int,
        pop_size: int,
        cardinality: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        fitness_func: Optional[Callable[[np.ndarray], float]] = None,
        n_random: Optional[int] = None,
        **params: Any,
    ) -> np.ndarray:
        """Build the archive.  Returns a ``(pop_size, n_vars)`` integer array."""
        if rng is None:
            rng = np.random.default_rng()
        f_func = fitness_func or self.fitness_func or params.get("fitness_func")
        if f_func is None:
            raise ValueError("LocalSearchArchiveInit requires a fitness_func.")

        card = np.asarray(cardinality, dtype=int).ravel()
        if card.size == 1 and n_vars > 1:
            card = np.full(n_vars, card[0], dtype=int)
        n_rand = n_random if n_random is not None else self.n_random
        n_rand = n_vars - 1 if n_rand is None else int(n_rand)

        def evaluate(x: np.ndarray) -> float:
            return float(np.ravel(f_func(x))[0])

        def random_solution() -> np.ndarray:
            return np.array([rng.integers(0, c) for c in card], dtype=int)

        pop = np.empty((pop_size, n_vars), dtype=int)
        fit = np.empty((pop_size, 1), dtype=np.float64)
        filled = 0
        self.n_repetitions = 0

        while filled < pop_size:
            self.n_repetitions += 1

            # Phase 1: single-pass first-improvement 1-flip local search
            x = random_solution()
            fx = evaluate(x)
            pop[filled], fit[filled, 0] = x, fx
            filled += 1
            for v in rng.permutation(n_vars):
                if filled >= pop_size:
                    break
                y = self._flip(x, int(v), card, rng)
                fy = evaluate(y)
                pop[filled], fit[filled, 0] = y, fy
                filled += 1
                if fy > fx:
                    x, fx = y, fy

            # Phase 2: random complement
            for _ in range(n_rand):
                if filled >= pop_size:
                    break
                r = random_solution()
                pop[filled], fit[filled, 0] = r, evaluate(r)
                filled += 1

        if self.shuffle:
            perm = rng.permutation(pop_size)
            pop, fit = pop[perm], fit[perm]

        self.pop_fitness = fit
        return pop
