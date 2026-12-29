"""
Maximum-evaluations (evaluation-budget) stopping condition.

Stops the search once a fixed number of *fitness evaluations* has been consumed,
independently of the number of generations or the population size. Every fitness
evaluation counts — the ones spent evaluating a sampled population **and** the
ones spent inside local optimizers (:mod:`pateda.local_optimization`) — because
the EDA routes all of them through a single counting wrapper
(:class:`_EvaluationTracker`) installed around the objective function.

Granularity guarantee
---------------------
The budget is a **hard cap**: the EDA performs **at most ``max_evaluations``**
evaluations and never more. When the budget is reached in the middle of a
population evaluation or in the middle of a local search, the wrapper raises
:class:`BudgetExhausted` *before* the surplus evaluation happens; the EDA catches
it at the next evaluation site and stops gracefully. Whatever partial work was in
progress is discarded, but the **best solution and fitness evaluated so far are
always retained and returned** (the wrapper tracks them independently of the
per-generation statistics, so even a run interrupted during the very first
population still returns its best point).

Composition
-----------
:class:`MaxEvaluations` composes with the other stopping conditions through
:class:`~pateda.stop_conditions.composite.CompositeStop`. Because an evaluation
budget is a *physical* resource limit (you cannot evaluate past it), it always
acts as a hard stop regardless of the composite ``mode`` — i.e. it behaves like an
``"any"`` term even inside an ``"all"`` composite. Combine it with ``mode="any"``
(stop at whichever limit comes first) for the intuitive behaviour.
"""

from typing import Any, Optional
import numpy as np

from pateda.core.components import StopCondition


class BudgetExhausted(Exception):
    """Internal signal raised by :class:`_EvaluationTracker` when the evaluation
    budget is reached mid-generation, so the EDA loop can unwind gracefully.

    Not part of the public API: the EDA catches it internally and turns it into
    an ordinary termination. It carries the evaluation count for diagnostics.
    """

    def __init__(self, n_evaluations: int):
        self.n_evaluations = int(n_evaluations)
        super().__init__(
            f"Evaluation budget reached after {n_evaluations} evaluations"
        )


class _EvaluationTracker:
    """Callable wrapper around the objective that counts every evaluation, tracks
    the best solution/fitness seen, and (optionally) enforces a hard budget.

    Installed by :meth:`pateda.core.eda.EDA.run` around ``fitness_func`` so that
    *both* population evaluations and local-optimizer evaluations pass through it.

    Parameters
    ----------
    func : callable
        The underlying objective ``f(x) -> float`` (or vector for multi-objective).
    budget : int or None
        Hard evaluation budget. When set, the ``budget``-th evaluation is the last
        one performed; the next call raises :class:`BudgetExhausted` before
        evaluating. ``None`` disables the cap (pure counting).

    Notes
    -----
    Best tracking is only meaningful for single-objective (scalar) fitness; for
    vector-valued objectives ``best_fitness`` stays ``None`` and best selection is
    left to the per-generation statistics.
    """

    __slots__ = ("func", "budget", "n_evals", "best_x", "best_fitness",
                 "best_eval")

    def __init__(self, func, budget: Optional[int] = None):
        self.func = func
        self.budget = None if budget is None else int(budget)
        self.n_evals = 0
        self.best_x: Optional[np.ndarray] = None
        self.best_fitness: Optional[float] = None
        self.best_eval: Optional[int] = None

    def __call__(self, x):
        # Enforce the hard cap *before* the surplus evaluation so the budget is
        # never exceeded (exactly ``budget`` evaluations are ever performed).
        if self.budget is not None and self.n_evals >= self.budget:
            raise BudgetExhausted(self.n_evals)

        result = self.func(x)
        self.n_evals += 1

        # Track best for scalar / single-objective fitness only.
        scalar: Optional[float] = None
        if np.isscalar(result):
            scalar = float(result)
        else:
            arr = np.atleast_1d(result)
            if arr.size == 1:
                scalar = float(arr[0])
        if scalar is not None and (self.best_fitness is None
                                   or scalar > self.best_fitness):
            self.best_fitness = scalar
            self.best_x = np.array(x).copy()
            self.best_eval = self.n_evals

        return result


def _track_batch(self, population, evaluator):
    """Evaluate a whole population through ``evaluator(population)`` (a batch /
    vectorized objective) while keeping the tracker's invariants: every individual is
    counted, the best solution is tracked, and a hard budget is never exceeded.

    If the batch would cross the budget, ``None`` is returned and the caller must fall
    back to per-individual calls (which stop exactly at the budget).
    """
    m = int(population.shape[0])
    if self.budget is not None and self.n_evals + m > self.budget:
        return None
    fit = np.asarray(evaluator(population), dtype=np.float64)
    self.n_evals += m
    col = fit if fit.ndim == 1 else (fit[:, 0] if fit.shape[1] == 1 else None)
    if col is not None and m:
        j = int(np.argmax(col))
        if self.best_fitness is None or col[j] > self.best_fitness:
            self.best_fitness = float(col[j])
            self.best_x = np.array(population[j]).copy()
            self.best_eval = self.n_evals - m + j + 1
    return fit


_EvaluationTracker.evaluate_batch = _track_batch


class MaxEvaluations(StopCondition):
    """Stop after a maximum number of fitness evaluations (an evaluation budget).

    Parameters
    ----------
    max_evaluations : int
        The evaluation budget (>= 1). The EDA performs at most this many fitness
        evaluations, counting local-optimizer evaluations too.
    """

    def __init__(self, max_evaluations: int):
        if int(max_evaluations) < 1:
            raise ValueError("max_evaluations must be >= 1")
        self.max_evaluations = int(max_evaluations)

    def should_stop(
        self,
        generation: int,
        population: np.ndarray,
        fitness: np.ndarray,
        **params: Any,
    ) -> bool:
        """Return True once the number of evaluations reaches the budget.

        The EDA passes the running count as the ``n_evaluations`` keyword. This
        checkpoint check catches the case where the budget is reached exactly at a
        generation boundary; the mid-generation case is handled by the hard cap in
        :class:`_EvaluationTracker`. If ``n_evaluations`` is not supplied (the
        condition used outside the EDA loop), it cannot fire and returns False.
        """
        n_evaluations = params.get("n_evaluations")
        if n_evaluations is None:
            return False
        return int(n_evaluations) >= self.max_evaluations

    def reset(self) -> None:
        """Reset stopping condition (evaluation counting lives on the EDA)."""
        pass


def find_evaluation_budget(stop_condition: Optional[StopCondition]) -> Optional[int]:
    """Return the tightest evaluation budget declared by ``stop_condition``.

    Recurses into :class:`~pateda.stop_conditions.composite.CompositeStop`
    (detected structurally via its ``conditions`` attribute, to avoid an import
    cycle) and returns the minimum ``max_evaluations`` across every nested
    :class:`MaxEvaluations`, or ``None`` if there is none. Used by
    :meth:`pateda.core.eda.EDA.run` to arm the hard cap.
    """
    if stop_condition is None:
        return None
    if isinstance(stop_condition, MaxEvaluations):
        return stop_condition.max_evaluations
    conditions = getattr(stop_condition, "conditions", None)
    if conditions:
        budgets = [find_evaluation_budget(c) for c in conditions]
        budgets = [b for b in budgets if b is not None]
        return min(budgets) if budgets else None
    return None
