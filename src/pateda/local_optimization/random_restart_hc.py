"""
Random Restart First-Improvement Hill Climber (RR-FIHC).

This is the complete, stand-alone optimizer used as a baseline in the
Parameter-less Population Pyramid papers:

- B. W. Goldman and W. F. Punch, "Fast and Efficient Black Box Optimization
  using the Parameter-less Population Pyramid", GECCO 2014 (Section 3.1).
- B. W. Goldman and W. F. Punch, "Fast Evolutionary Algorithms and Gray-Box
  Optimization" (journal extension).

It is a faithful Python port of ``RandomRestartHC`` + the ``first_improvement``
hill climber in ``external_code/P3_Code/FastEfficientP3-master`` (files
``RandomRestartHC.cpp`` and ``HillCimb.cpp``):

* **First-Improvement Hill Climb (FIHC).** Consider the variables in a random
  order; change a variable to the first value that strictly improves fitness,
  keep the change and continue.  To avoid wasted evaluations the climber keeps
  the set of loci tested *since the last improvement* and never re-tests them
  until an improvement resets that set (this is what makes FIHC solve all linear
  functions in O(N) evaluations).  Iterate until a full sweep finds no
  improvement -- a local optimum.

* **Random restart.** Whenever a local optimum is reached, restart from a fresh
  random solution.  The best solution ever seen is retained.  Search runs until
  the evaluation budget is spent or a target fitness is reached.

Unlike the memetic hill climbers in :mod:`pateda.local_optimization.hill_climbing`
(which refine a *fraction of an EDA's population* under the
:class:`~pateda.core.components.LocalOptMethod` contract), this class is a
*complete optimizer* with its own ``run()`` loop and evaluation accounting, so
it can be benchmarked head-to-head with the EDA algorithm classes and with P3 /
LTGA / hBOA under an identical evaluation budget.

pateda maximizes fitness (see the user guide, Section 3.6); this climber assumes
higher-is-better and accepts strict improvements only.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple, Union
import numpy as np

from pateda.core.components import LocalOptMethod
from pateda.local_optimization.budgeted_search import _BudgetEvaluator


def _rand_vector(rng: np.random.Generator, cardinality: np.ndarray) -> np.ndarray:
    """Uniform random discrete vector respecting per-variable cardinalities."""
    return np.array([int(rng.integers(0, int(c))) for c in cardinality], dtype=int)


def first_improvement_climb(
    solution: np.ndarray,
    fitness: float,
    evaluator: _BudgetEvaluator,
    cardinality: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    """First-improvement hill climb to a local optimum (P3-faithful).

    Variables are scanned in a random order; the first strictly-improving change
    of a variable is accepted immediately and the sweep continues.  Loci tested
    since the last improvement are skipped (``tried``); any improvement clears
    that set.  The outer loop repeats until a full sweep yields no improvement.
    Stops early if ``evaluator`` runs out of budget.

    For binary variables (``cardinality == 2``) this reproduces exactly the
    ``hill_climb::first_improvement`` routine of the P3 code (a single bit flip
    per variable).  For multi-valued variables every alternative value of a
    variable is tried, in a random order, and the first improving one is kept.

    The ``solution`` array is modified in place; it and its fitness are also
    returned.
    """
    n = solution.shape[0]
    options = np.arange(n)
    tried = set()
    improvement = True

    while improvement and not evaluator.exhausted:
        improvement = False
        rng.shuffle(options)
        for index in options:
            if index in tried:
                continue
            if evaluator.exhausted:
                break
            current = int(solution[index])
            card = int(cardinality[index])
            # Alternative values in random order (a single flip when card == 2).
            alternatives = [(current + off) % card for off in range(1, card)]
            if len(alternatives) > 1:
                rng.shuffle(alternatives)
            found = False
            for cand_val in alternatives:
                if evaluator.exhausted:
                    break
                solution[index] = cand_val
                new_fitness = evaluator(solution)
                if new_fitness > fitness:
                    fitness = new_fitness
                    found = True
                    break
                solution[index] = current          # revert non-improving change
            if found:
                improvement = True
                tried.clear()
            tried.add(int(index))

    return solution, fitness


@dataclass
class HillClimberResult:
    """Outcome of a :meth:`RandomRestartHillClimber.run`.

    Attributes mirror the EDA ``Statistics`` where sensible so benchmark code can
    treat an RR-FIHC run and an EDA run uniformly (``best_fitness_overall``).
    """
    best_fitness: float
    best_solution: np.ndarray
    evaluations: int
    evaluations_to_best: int
    restarts: int
    reached_target: bool
    # (evaluation_count, best_fitness_so_far) each time a new best is found.
    progression: List[Tuple[int, float]] = field(default_factory=list)

    @property
    def best_fitness_overall(self) -> float:
        return self.best_fitness


class RandomRestartHillClimber:
    """Random Restart First-Improvement Hill Climber (complete optimizer)."""

    def __init__(
        self,
        n_vars: int,
        fitness_func: Callable[[np.ndarray], float],
        cardinality: Union[int, np.ndarray] = 2,
        eval_limit: int = 100_000,
        fitness_limit: Optional[float] = None,
        random_seed: Optional[int] = None,
    ):
        self.n_vars = int(n_vars)
        self.fitness_func = fitness_func
        if np.isscalar(cardinality):
            self.cardinality = np.full(self.n_vars, int(cardinality), dtype=int)
        else:
            self.cardinality = np.asarray(cardinality, dtype=int).reshape(self.n_vars)
        self.eval_limit = int(eval_limit)
        self.fitness_limit = fitness_limit
        self.random_seed = random_seed

    def run(self, verbose: bool = False) -> HillClimberResult:
        """Run random-restart FIHC until the budget or the target is reached."""
        rng = np.random.default_rng(self.random_seed)
        evaluator = _BudgetEvaluator(self.fitness_func, self.eval_limit)

        best_x: Optional[np.ndarray] = None
        best_f = -np.inf
        best_at = 0
        restarts = 0
        progression: List[Tuple[int, float]] = []

        def target_reached() -> bool:
            return self.fitness_limit is not None and best_f >= self.fitness_limit

        while not evaluator.exhausted and not target_reached():
            x = _rand_vector(rng, self.cardinality)
            if evaluator.exhausted:
                break
            fx = evaluator(x)
            x, fx = first_improvement_climb(x, fx, evaluator, self.cardinality, rng)
            restarts += 1
            if fx > best_f:
                best_f, best_x = fx, x.copy()
                best_at = evaluator.n_evals
                progression.append((best_at, best_f))
                if verbose:
                    print(f"  [RR-FIHC] evals={best_at:>10} best={best_f:.6g} "
                          f"restart={restarts}", flush=True)

        if best_x is None:                             # budget < 1; degenerate
            best_x = _rand_vector(rng, self.cardinality)
            best_f = float(self.fitness_func(best_x))

        return HillClimberResult(
            best_fitness=float(best_f),
            best_solution=best_x,
            evaluations=evaluator.n_evals,
            evaluations_to_best=best_at,
            restarts=restarts,
            reached_target=bool(target_reached()),
            progression=progression,
        )


class RandomRestartLocalOpt(LocalOptMethod):
    """
    Random-Restart First-Improvement Hill Climbing component for EDAs.
    """

    def __init__(self, restarts: int = 1, per_solution_budget: int = 100):
        self.restarts = restarts
        self.per_solution_budget = per_solution_budget

    def optimize(
        self,
        population: np.ndarray,
        fitness: np.ndarray,
        fitness_func: Callable,
        cardinality: np.ndarray,
        **params: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        rng = params.get("rng", np.random.default_rng())
        new_pop = population.copy()
        new_fit = fitness.copy()

        for i in range(len(new_pop)):
            evaluator = _BudgetEvaluator(fitness_func, self.per_solution_budget)
            x, fx = first_improvement_climb(
                new_pop[i].copy(), new_fit[i], evaluator, cardinality, rng
            )
            for _ in range(self.restarts):
                if evaluator.exhausted:
                    break
                x_rand = _rand_vector(rng, cardinality)
                if evaluator.exhausted:
                    break
                fx_rand = evaluator(x_rand)
                x_rand, fx_rand = first_improvement_climb(
                    x_rand, fx_rand, evaluator, cardinality, rng
                )
                if fx_rand > fx:
                    x, fx = x_rand, fx_rand
            if fx > new_fit[i]:
                new_pop[i] = x
                new_fit[i] = fx

        return new_pop, new_fit
