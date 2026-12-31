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


class EvaluationCache:
    """Objective wrapper that remembers every solution it has evaluated.

    A repeated solution is answered from the memo and is **not** evaluated again, so
    ``n_unique`` counts the distinct solutions that reached the underlying objective
    while ``n_calls`` counts every request.  Works for scalar and vector (multi-objective)
    objectives and keeps a batch hook (``evaluate_population``) when the wrapped
    objective has one, evaluating only the unseen distinct rows of a batch.

    Solutions are keyed by their raw bytes, so two arrays are the same solution only if
    they have the same dtype, shape and values.

    Attributes
    ----------
    n_calls : int
        Evaluation requests (duplicates included).
    n_unique : int
        Distinct solutions evaluated by the underlying objective.
    duplicate_fraction : float
        ``1 - n_unique / n_calls`` (``0.0`` before any call).
    """

    def __init__(self, func):
        self.func = func
        self.store: dict = {}
        self.n_calls = 0
        self.n_unique = 0
        base = getattr(func, "evaluate_population", None)
        if base is None and hasattr(func, "__self__"):
            base = getattr(func.__self__, "evaluate_population", None)
        self._batch = base if callable(base) else None
        if self._batch is not None:                # advertise the batch hook only if present
            self.evaluate_population = self._evaluate_population

    @staticmethod
    def key(x) -> bytes:
        a = np.ascontiguousarray(x)
        if a.dtype == object:
            raise TypeError("EvaluationCache.key does not support object arrays")
        if np.issubdtype(a.dtype, np.floating):
            a = a + 0.0  # canonicalise -0.0 to +0.0
        return a.dtype.str.encode() + bytes(str(a.shape), "ascii") + a.tobytes()

    @staticmethod
    def _normalise_value(result):
        if np.isscalar(result):
            return float(result)
        arr = np.asarray(result)
        if arr.size == 1:
            return float(arr.ravel()[0])
        return arr.copy()

    @staticmethod
    def _clone_value(val):
        return val.copy() if isinstance(val, np.ndarray) else val

    @property
    def duplicate_fraction(self) -> float:
        return 0.0 if self.n_calls == 0 else 1.0 - self.n_unique / self.n_calls

    def __call__(self, x):
        self.n_calls += 1
        k = self.key(x)
        if k in self.store:
            return self._clone_value(self.store[k])
        result = self.func(x)
        stored = self._normalise_value(result)
        self.store[k] = stored
        self.n_unique += 1
        return result

    def _evaluate_population(self, population):
        population = np.asarray(population)
        m = population.shape[0]
        if m == 0:
            return np.zeros((0,), dtype=np.float64)
        keys = [self.key(population[i]) for i in range(m)]
        first: dict = {}
        for i, k in enumerate(keys):
            if k not in self.store and k not in first:
                first[k] = i
        if first:
            idx = np.fromiter(first.values(), dtype=int)
            new = np.asarray(self._batch(population[idx]), dtype=np.float64)
            for j, k in enumerate(first):
                self.store[k] = self._normalise_value(new[j])
            self.n_unique += len(first)
        self.n_calls += m
        rows = [np.asarray(self.store[k]) for k in keys]
        return np.stack(rows)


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
    unique : bool
        Count **unique** solutions. A solution already evaluated in this run is answered
        from a memo: it does not reach ``func``, is not counted in ``n_evals`` and does not
        consume the budget (``n_calls`` / ``n_duplicates`` still record it). With the
        default ``False`` every request is evaluated and counted (legacy behaviour).

    Notes
    -----
    Best tracking is only meaningful for single-objective (scalar) fitness; for
    vector-valued objectives ``best_fitness`` stays ``None`` and best selection is
    left to the per-generation statistics.
    With ``unique=True`` a converged population keeps ``n_evals`` flat while generations
    advance, so an evaluation budget alone may never be reached: keep a generation cap
    (e.g. :class:`MaxGenerations` in a composite) as a safety net.
    """

    __slots__ = ("func", "budget", "n_evals", "best_x", "best_fitness",
                 "best_eval", "best_gen", "current_gen", "unique", "store",
                 "n_calls", "n_duplicates", "archive", "_seen", "X", "F")

    def __init__(self, func, budget: Optional[int] = None, unique: bool = False,
                 archive: bool = False):
        self.func = func
        self.budget = None if budget is None else int(budget)
        self.n_evals = 0                 # evaluations performed (unique ones if ``unique``)
        self.n_calls = 0                 # evaluation requests, duplicates included
        self.n_duplicates = 0            # requests answered from the memo (``unique`` only)
        self.unique = bool(unique)
        self.store = {} if unique else None
        self.best_x: Optional[np.ndarray] = None
        self.best_fitness: Optional[float] = None
        self.best_eval: Optional[int] = None
        self.best_gen: Optional[int] = None
        self.current_gen: int = 0
        # Archive of every distinct evaluated solution (single-objective runs only): ``X``
        # rows and ``F`` fitness in order of first evaluation.  Used by archive-aware
        # components (NoveltyMutation, ArchiveLearning) via ``seen``.
        self.archive = bool(archive)
        self._seen = set() if archive else None
        self.X: list = []
        self.F: list = []

    def seen(self, x) -> bool:
        """``True`` if solution ``x`` was already evaluated in this run (needs ``archive``)."""
        return EvaluationCache.key(x) in self._seen

    def _record(self, x, result) -> None:
        k = EvaluationCache.key(x)
        if k in self._seen:
            return
        self._seen.add(k)
        arr = np.atleast_1d(result)
        if arr.size != 1:                      # multi-objective: no scalar archive
            return
        self.X.append(np.array(x).copy())
        self.F.append(float(arr[0]))

    @property
    def duplicate_fraction(self) -> float:
        return 0.0 if self.n_calls == 0 else self.n_duplicates / self.n_calls

    def _track(self, result, x) -> None:
        scalar: Optional[float] = None
        if np.isscalar(result):
            scalar = float(result)
        else:
            arr = np.atleast_1d(result)
            if arr.size == 1:
                scalar = float(arr[0])
        if scalar is not None and not np.isnan(scalar) and (
            self.best_fitness is None or scalar > self.best_fitness
        ):
            self.best_fitness = scalar
            self.best_x = np.array(x).copy()
            self.best_eval = self.n_evals
            self.best_gen = self.current_gen

    def __call__(self, x):
        self.n_calls += 1
        if self.unique:
            k = EvaluationCache.key(x)
            hit = self.store.get(k)
            if hit is not None:
                self.n_duplicates += 1
                return EvaluationCache._clone_value(hit)
        # Enforce the hard cap *before* the surplus evaluation so the budget is
        # never exceeded (exactly ``budget`` evaluations are ever performed).
        if self.budget is not None and self.n_evals >= self.budget:
            self.n_calls -= 1
            raise BudgetExhausted(self.n_evals)

        result = self.func(x)
        self.n_evals += 1
        if self.unique:
            self.store[k] = EvaluationCache._normalise_value(result)
        if self.archive:
            self._record(x, result)
        self._track(result, x)
        return result

    def evaluate_batch(self, population, evaluator):
        """Evaluate a whole population through ``evaluator(population)`` (a batch /
        vectorized objective) while keeping the tracker's invariants: every individual is
        counted (only the distinct, unseen ones when ``unique``), the best solution is
        tracked, and a hard budget is never exceeded.

        If the batch would cross the budget, ``None`` is returned and the caller must fall
        back to per-individual calls (which stop exactly at the budget).
        """
        m = int(population.shape[0])
        if m == 0:
            return np.zeros((0,), dtype=np.float64)
        if not self.unique:
            if self.budget is not None and self.n_evals + m > self.budget:
                return None
            fit = np.asarray(evaluator(population), dtype=np.float64)
            self.n_calls += m
            self.n_evals += m
            if self.archive:
                for i in range(m):
                    self._record(population[i], fit[i])
            col = fit if fit.ndim == 1 else (fit[:, 0] if fit.shape[1] == 1 else None)
            if col is not None and m and np.any(~np.isnan(col)):
                j = int(np.nanargmax(col))
                if self.best_fitness is None or col[j] > self.best_fitness:
                    self.best_fitness = float(col[j])
                    self.best_x = np.array(population[j]).copy()
                    self.best_eval = self.n_evals - m + j + 1
                    self.best_gen = self.current_gen
            return fit

        keys = [EvaluationCache.key(population[i]) for i in range(m)]
        first: dict = {}                       # unseen distinct solutions -> first row
        for i, k in enumerate(keys):
            if k not in self.store and k not in first:
                first[k] = i
        if self.budget is not None and self.n_evals + len(first) > self.budget:
            return None                        # per-individual fallback stops at the budget
        if first:
            idx = np.fromiter(first.values(), dtype=int)
            new = np.asarray(evaluator(population[idx]), dtype=np.float64)
            base = self.n_evals
            self.n_evals += len(first)
            for j, k in enumerate(first):
                self.store[k] = EvaluationCache._normalise_value(new[j])
                if self.archive:
                    self._record(population[idx[j]], new[j])
            col = new if new.ndim == 1 else (new[:, 0] if new.shape[1] == 1 else None)
            if col is not None and np.any(~np.isnan(col)):
                j = int(np.nanargmax(col))
                if self.best_fitness is None or col[j] > self.best_fitness:
                    self.best_fitness = float(col[j])
                    self.best_x = np.array(population[idx[j]]).copy()
                    self.best_eval = base + j + 1
                    self.best_gen = self.current_gen
        self.n_calls += m
        self.n_duplicates += m - len(first)
        rows = [np.asarray(self.store[k]) for k in keys]
        return np.stack(rows)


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
