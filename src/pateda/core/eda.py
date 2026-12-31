"""
Main EDA execution framework

This module implements the core EDA algorithm, equivalent to MATEDA's RunEDA.m
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import math
import numpy as np
import warnings

from pateda.core.components import (
    EDAComponents,
    CacheConfig,
    StopCondition,
    StatisticsMethod,
    _deep_sizeof,
)
from pateda.core.models import Model
from pateda.selection.weighting import compute_selection_probabilities


@dataclass
class Statistics:
    """Container for EDA execution statistics"""

    # Per-generation statistics (for multi-objective: arrays per generation)
    best_fitness: List[Union[float, np.ndarray]] = field(default_factory=list)
    mean_fitness: List[Union[float, np.ndarray]] = field(default_factory=list)
    std_fitness: List[Union[float, np.ndarray]] = field(default_factory=list)
    worst_fitness: List[Union[float, np.ndarray]] = field(default_factory=list)

    # Best solution found
    best_individual: Optional[np.ndarray] = None
    best_fitness_overall: Optional[Union[float, np.ndarray]] = None
    generation_found: Optional[int] = None

    # Evaluation accounting of the run (set by EDA.run).  ``n_evaluations`` counts the
    # evaluations performed -- the *unique* solutions when the EDA was built with
    # ``cache_evaluations=True``; ``n_calls`` counts every request and
    # ``duplicate_fraction`` is the share of requests answered from the memo
    # (always 0 without ``cache_evaluations``).  ``evaluations_at_best`` is the
    # evaluation index at which ``best_fitness_overall`` was first reached.
    n_evaluations: Optional[int] = None
    n_unique_evals: Optional[int] = None
    n_calls: Optional[int] = None
    duplicate_fraction: Optional[float] = None
    evaluations_at_best: Optional[int] = None

    # Custom statistics from StatisticsMethod
    custom: Dict[str, List[Any]] = field(default_factory=dict)

    def update(
        self, generation: int, population: np.ndarray, fitness: np.ndarray
    ) -> None:
        """
        Update statistics for current generation

        Args:
            generation: Current generation number
            population: Population array (pop_size, n_vars)
            fitness: Fitness array (pop_size, n_objectives)
        """
        # Handle both single and multi-objective fitness
        if fitness.ndim == 1 or fitness.shape[1] == 1:
            # Single objective: keep backward compatibility
            if fitness.ndim == 2:
                fitness_1d = fitness[:, 0]
            else:
                fitness_1d = fitness

            self.best_fitness.append(float(np.max(fitness_1d)))
            self.mean_fitness.append(float(np.mean(fitness_1d)))
            self.std_fitness.append(float(np.std(fitness_1d)))
            self.worst_fitness.append(float(np.min(fitness_1d)))

            # Update overall best
            gen_best_idx = np.argmax(fitness_1d)
            gen_best_fitness = fitness_1d[gen_best_idx]

            if (
                self.best_fitness_overall is None
                or gen_best_fitness > self.best_fitness_overall
            ):
                self.best_fitness_overall = float(gen_best_fitness)
                self.best_individual = population[gen_best_idx].copy()
                self.generation_found = generation

        else:
            # Multi-objective: store per-objective statistics
            self.best_fitness.append(np.max(fitness, axis=0))
            self.mean_fitness.append(np.mean(fitness, axis=0))
            self.std_fitness.append(np.std(fitness, axis=0))
            self.worst_fitness.append(np.min(fitness, axis=0))

            # For multi-objective, track best by mean fitness (simple aggregation)
            mean_fit = np.mean(fitness, axis=1)
            gen_best_idx = np.argmax(mean_fit)
            gen_best_fitness = fitness[gen_best_idx]

            if self.best_fitness_overall is None:
                self.best_fitness_overall = gen_best_fitness.copy()
                self.best_individual = population[gen_best_idx].copy()
                self.generation_found = generation
            else:
                # Update if mean fitness is better
                if np.mean(gen_best_fitness) > np.mean(self.best_fitness_overall):
                    self.best_fitness_overall = gen_best_fitness.copy()
                    self.best_individual = population[gen_best_idx].copy()
                    self.generation_found = generation


@dataclass
class Cache:
    """Container for cached EDA execution data"""

    populations: List[np.ndarray] = field(default_factory=list)
    fitness_values: List[np.ndarray] = field(default_factory=list)
    models: List[Model] = field(default_factory=list)
    statistics: List[Dict[str, Any]] = field(default_factory=list)
    selected_populations: List[np.ndarray] = field(default_factory=list)


_ABSENT = object()      # sentinel: attribute / parameter that did not exist


def _expected_generations(stop_condition, pop_size: int) -> Optional[int]:
    """Best-effort estimate of how many generations a run will last, for the
    cache memory pre-estimate. Reads a generation cap from MaxGenerations-style
    conditions, converts an evaluation budget to generations, recurses into
    CompositeStop, and returns the tightest bound (or ``None`` if unbounded)."""
    bounds = []
    max_gen = getattr(stop_condition, "max_gen", None)
    if isinstance(max_gen, int):
        bounds.append(max_gen)
    try:
        from pateda.stop_conditions.max_evaluations import find_evaluation_budget
        budget = find_evaluation_budget(stop_condition)
        if budget is not None:
            bounds.append(math.ceil(budget / max(1, pop_size)))
    except Exception:  # pragma: no cover - defensive
        pass
    for child in getattr(stop_condition, "conditions", None) or []:
        b = _expected_generations(child, pop_size)
        if b is not None:
            bounds.append(b)
    return min(bounds) if bounds else None


# Sentinel generation count used by the runtime model-cache probe when the run is
# unbounded (no generation cap or evaluation budget).  The number of cached models
# is then limited only by ``max_generations_cached``; feeding this deliberately
# large value lets ``CacheConfig.effective_generations`` apply that cap, or — when
# even that is unset — project a cache that grows without bound so the memory limit
# is still enforced instead of the probe collapsing to a single snapshot.
_UNBOUNDED_GENERATION_ESTIMATE = 10 ** 9


class EDA:
    """
    Main EDA (Estimation of Distribution Algorithm) executor

    This class implements the core EDA algorithm, equivalent to MATEDA's RunEDA.m.
    It orchestrates all EDA components to perform evolutionary optimization.

    Example:
        >>> from pateda import EDA, EDAComponents
        >>> from pateda.seeding import RandomInit
        >>> from pateda.learning import LearnFDA
        >>> # ... configure components
        >>> eda = EDA(pop_size=300, n_vars=30, fitness_func=my_func,
        ...           cardinality=np.full(30, 2), components=components)
        >>> stats, cache = eda.run()
    """

    def __init__(
        self,
        pop_size: int,
        n_vars: int,
        fitness_func: Union[Callable, str],
        cardinality: Union[np.ndarray, List],
        components: EDAComponents,
        random_seed: Optional[int] = None,
        selection_weighting: str = "uniform",
        weighting_beta: float = 1.0,
        cache_evaluations: bool = False,
    ):
        """
        Initialize EDA

        Args:
            pop_size: Population size
            n_vars: Number of variables
            fitness_func: Fitness evaluation function or function name
            cardinality: Variable cardinalities (discrete) or ranges (continuous)
                        For discrete: 1D array of cardinalities
                        For continuous: 2D array [min_values, max_values]
            components: EDA components configuration
            random_seed: Random seed for reproducibility (None = use system entropy)
            selection_weighting: How to weight the selected individuals when
                        learning the model (*customized selection*).  One of
                        ``"uniform"`` (every selected solution has weight
                        ``1/N``), ``"proportional"`` (fitness-proportional) or
                        ``"boltzmann"``.  With ``"uniform"`` the behaviour is
                        identical to the classic EDA.
            weighting_beta: Inverse-temperature used by the ``"boltzmann"``
                        weighting (ignored otherwise).
            cache_evaluations: Count **unique** evaluations. A solution already
                        evaluated in the current run is answered from a memo, is not
                        evaluated again and does not consume an ``MaxEvaluations``
                        budget.  ``Statistics.n_unique_evals`` / ``duplicate_fraction``
                        report the savings.  Default ``False`` (every request is
                        evaluated and counted, the historical behaviour).  When the
                        population converges the count stays flat, so pair an
                        evaluation budget with a generation cap.

        Raises:
            ValueError: If components are invalid or incompatible
        """
        self.pop_size = pop_size
        self.n_vars = n_vars
        self.cardinality = np.array(cardinality)
        self.components = components
        self.selection_weighting = selection_weighting
        self.weighting_beta = weighting_beta
        self.cache_evaluations = bool(cache_evaluations)

        # Initialize random number generator
        self.rng = np.random.default_rng(random_seed)

        # Validate components
        self.components.validate()

        # Handle fitness function
        if isinstance(fitness_func, str):
            # Import from functions module
            from pateda.functions import get_function

            self.fitness_func = get_function(fitness_func)
        else:
            self.fitness_func = fitness_func

        # State variables
        self.generation = 0
        self.population: Optional[np.ndarray] = None
        self.fitness: Optional[np.ndarray] = None
        self.model: Optional[Model] = None
        self.statistics: Optional[Any] = None

    def evaluate_fitness(self, population: np.ndarray) -> np.ndarray:
        """
        Evaluate fitness for a population

        Args:
            population: Population to evaluate

        Returns:
            Fitness values for each individual as a 2D array (n_individuals, n_objectives)
            For single-objective problems, n_objectives = 1
        """
        from pateda.stop_conditions.max_evaluations import _EvaluationTracker
        n_individuals = population.shape[0]

        # Fast path: Check if fitness_func or its underlying instance supports batch evaluation.
        # ``run`` wraps the objective in an _EvaluationTracker, so look through the wrapper
        # (otherwise the batch hook is hidden and every individual is evaluated one by one).
        base = getattr(self.fitness_func, "func", self.fitness_func) \
            if isinstance(self.fitness_func, _EvaluationTracker) else self.fitness_func
        pop_evaluator = getattr(base, "evaluate_population", None)
        if pop_evaluator is None and hasattr(base, "__self__"):
            pop_evaluator = getattr(base.__self__, "evaluate_population", None)

        if pop_evaluator is not None and callable(pop_evaluator):
            if isinstance(self.fitness_func, _EvaluationTracker):
                fit = self.fitness_func.evaluate_batch(population, pop_evaluator)
            else:
                fit = pop_evaluator(population)
            if fit is not None:                       # None: batch would cross the budget
                fit = np.asarray(fit, dtype=np.float64)
                if fit.ndim == 1:
                    return fit[:, np.newaxis]
                return fit

        # Evaluate first individual to determine number of objectives
        first_fitness = self.fitness_func(population[0])

        # Handle both scalar and vector returns
        if np.isscalar(first_fitness):
            n_objectives = 1
            fitness = np.zeros((n_individuals, 1))
            fitness[0, 0] = first_fitness
        else:
            first_fitness = np.atleast_1d(first_fitness)
            n_objectives = len(first_fitness)
            fitness = np.zeros((n_individuals, n_objectives))
            fitness[0, :] = first_fitness

        # Evaluate remaining individuals
        for i in range(1, n_individuals):
            result = self.fitness_func(population[i])
            if np.isscalar(result):
                fitness[i, 0] = result
            else:
                fitness[i, :] = np.atleast_1d(result)

        return fitness

    def _probe_model_cache(self, model, cache_config, n_stored: int) -> bool:
        """Measure the first cached model and decide whether continued model
        caching would breach ``memory_limit_mb`` (Problem P12 runtime safeguard).

        Returns True if further model caching should be skipped (degradation),
        False to keep caching. Also warns once if the model is not picklable (the
        model cache could not be saved to disk).
        """
        import pickle

        limit = float(cache_config.memory_limit_mb) * (1024 ** 2)
        per_model = _deep_sizeof(model)
        projected = per_model * max(1, int(n_stored))

        class _NullWriter:
            def write(self, data):
                return len(data)

        try:
            pickle.Pickler(_NullWriter()).dump(model)
        except Exception:
            warnings.warn(
                f"CacheConfig: cached model of type {type(model).__name__} is not "
                "picklable; the model cache cannot be saved to disk.",
                stacklevel=2,
            )

        if projected <= limit:
            return False

        msg = (f"CacheConfig: caching models would use ~{projected / (1024 ** 2):.1f} "
               f"MB ({per_model / (1024 ** 2):.2f} MB x {n_stored} snapshots), "
               f"exceeding the limit {cache_config.memory_limit_mb} MB")
        if cache_config.on_exceed == "raise":
            raise MemoryError(msg + " (on_exceed='raise').")
        if cache_config.on_exceed == "warn":
            warnings.warn(msg + "; proceeding anyway (on_exceed='warn').", stacklevel=2)
            return False
        warnings.warn(msg + "; skipping model caching from now on "
                      f"(on_exceed='{cache_config.on_exceed}').", stacklevel=2)
        return True

    @staticmethod
    def _accepts(fn, name: str) -> bool:
        """True if callable ``fn`` takes keyword ``name`` (explicitly or via **kwargs)."""
        import inspect
        try:
            ps = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return name in ps or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in ps.values())

    def _generation_kwargs(self, fn, params: dict) -> dict:
        """``params`` plus ``generation=self.generation`` when ``fn`` accepts it
        and the user did not set one (enables temperature/cooling schedules)."""
        if "generation" in params or not self._accepts(fn, "generation"):
            return params
        out = dict(params)
        out["generation"] = self.generation
        return out

    def _repair_kwargs(self) -> dict:
        """Repairing params, plus the EDA's ``rng`` when the repairing method
        accepts one (so seeded runs reproduce)."""
        kwargs = dict(self.components.repairing_params or {})
        if "rng" not in kwargs:
            import inspect
            try:
                if "rng" in inspect.signature(self.components.repairing.repair).parameters:
                    kwargs["rng"] = self.rng
            except (TypeError, ValueError):
                pass
        return kwargs

    def run(
        self,
        cache_config: Optional[Union[CacheConfig, List]] = None,
        verbose: bool = True,
    ) -> Tuple[Statistics, Cache]:
        """
        Execute the EDA

        Args:
            cache_config: Configuration for caching data
                         Can be CacheConfig object or MATEDA-style list
            verbose: Print progress information

        Returns:
            Tuple of (statistics, cache) containing execution results

        Raises:
            RuntimeError: If execution fails
        """
        # Setup cache
        if cache_config is None:
            cache_config = CacheConfig()
        elif isinstance(cache_config, list):
            cache_config = CacheConfig.from_list(cache_config)

        # Restore any configuration deltas from a previous run's restarts BEFORE
        # CacheConfig.prepare() estimates memory using self.pop_size.
        self._restore_restart_config()

        # Memory safeguard (Problem P12): if the user set a memory limit, estimate
        # the array-cache size up front and warn / degrade before running. No-op
        # (returns the same config) when memory_limit_mb is None -> default behaviour.
        if cache_config.memory_limit_mb is not None:
            exp_gen = _expected_generations(self.components.stop_condition,
                                            self.pop_size)
            if exp_gen is None:
                warnings.warn(
                    "CacheConfig: a memory_limit_mb is set but the number of "
                    "generations is unbounded (no MaxGenerations/evaluation budget); "
                    "the array-cache size cannot be pre-estimated. Relying on "
                    "cache_every, max_generations_cached and the runtime model probe.",
                    stacklevel=2,
                )
            else:
                cache_config = cache_config.prepare(
                    self.n_vars, self.pop_size, exp_gen)

        # Warn (instead of silently caching nothing) if statistics are requested
        # but no statistics component is configured.
        if cache_config.cache_statistics and self.components.statistics is None:
            warnings.warn(
                "CacheConfig: cache_statistics=True but no statistics component is "
                "configured; nothing will be cached for statistics.",
                stacklevel=2,
            )

        cache = Cache()
        statistics = Statistics()
        self.statistics = statistics

        # Cache degradation bookkeeping (Problem P12).
        n_cached = 0
        _model_probe_active = (cache_config.memory_limit_mb is not None
                               and cache_config.cache_models)
        _model_probed = False
        _skip_models_runtime = False

        # Reset stopping condition
        self.components.stop_condition.reset()

        # Reset the restart strategy (fresh detector state + restart counter).
        if self.components.restart is not None:
            reset_all = getattr(self.components.restart, "reset_all", None)
            (reset_all or self.components.restart.reset)()
        if self.components.mutation is not None and hasattr(self.components.mutation, "reset"):
            self.components.mutation.reset()

        # Install the evaluation-counting wrapper around the objective so that
        # *every* fitness evaluation is counted -- population evaluations and the
        # ones spent inside local optimizers alike (they all call self.fitness_func).
        # If the stopping condition declares an evaluation budget, arm the hard cap
        # (see pateda.stop_conditions.max_evaluations).
        from pateda.stop_conditions.max_evaluations import (
            _EvaluationTracker,
            BudgetExhausted,
            find_evaluation_budget,
        )
        base_fitness = (
            self.fitness_func.func
            if isinstance(self.fitness_func, _EvaluationTracker)
            else self.fitness_func
        )
        budget = find_evaluation_budget(self.components.stop_condition)
        needs_archive = any(getattr(c, "needs_archive", False) for c in (
            self.components.mutation, self.components.learning, self.components.local_opt,
            self.components.seeding, self.components.sampling))
        self._eval_tracker = _EvaluationTracker(base_fitness, budget=budget,
                                                unique=self.cache_evaluations,
                                                archive=needs_archive)
        self.fitness_func = self._eval_tracker

        # Main evolution loop
        self.generation = 0
        continue_evolution = True

        if verbose:
            print(f"Starting EDA execution: {self.pop_size} individuals, "
                  f"{self.n_vars} variables")

        try:
          while continue_evolution:
            self._eval_tracker.current_gen = self.generation
            if self.generation == 0:
                # Initial population
                if verbose:
                    print(f"Generation {self.generation}: Seeding initial population")

                seed_params = dict(self.components.seeding_params)
                seed_params.setdefault("fitness_func", self.fitness_func)
                if getattr(self.components.seeding, "needs_archive", False):
                    seed_params["archive"] = self._eval_tracker
                try:
                    self.population = self.components.seeding.seed(
                        self.n_vars,
                        self.pop_size,
                        self.cardinality,
                        rng=self.rng,
                        **seed_params,
                    )
                except BudgetExhausted:
                    break

                # Repair if needed
                if self.components.repairing is not None:
                    self.population = self.components.repairing.repair(
                        self.population,
                        self.cardinality,
                        **self._repair_kwargs(),
                    )
                    if hasattr(self.components.seeding, "pop_fitness"):
                        self.components.seeding.pop_fitness = None

                # Evaluate fitness.  A BudgetExhausted here means the evaluation
                # budget was reached mid-population: stop gracefully (the best-so-far
                # is retained by the tracker and reconciled after the loop).
                try:
                    if hasattr(self.components.seeding, "pop_fitness") and self.components.seeding.pop_fitness is not None:
                        self.fitness = np.asarray(self.components.seeding.pop_fitness, dtype=np.float64)
                        if self.fitness.ndim == 1:
                            self.fitness = self.fitness[:, np.newaxis]
                        self.components.seeding.pop_fitness = None
                    else:
                        self.fitness = self.evaluate_fitness(self.population)

                    # Local optimization if requested.  The current model is made
                    # available so structure-aware local searches (e.g. substructural
                    # neighborhood search) can exploit the learned dependency graph;
                    # methods that ignore it simply absorb it into **params.
                    if self.components.local_opt is not None:
                        lo_params = dict(self.components.local_opt_params)
                        lo_params.setdefault("model", self.model)
                        if getattr(self.components.local_opt, "accepts_rng", False):
                            lo_params.setdefault("rng", self.rng)
                        if getattr(self.components.local_opt, "needs_archive", False):
                            lo_params["archive"] = self._eval_tracker
                        lo_result = self.components.local_opt.optimize(
                            self.population,
                            self.fitness,
                            self.fitness_func,
                            self.cardinality,
                            **lo_params,
                        )
                        # optimizers may return (pop, fitness) or (pop, fitness, n_evals)
                        self.population, self.fitness = lo_result[0], lo_result[1]
                except BudgetExhausted:
                    break

            else:
                # Subsequent generations: sample from model
                samp_params = self._generation_kwargs(
                    self.components.sampling.sample,
                    self.components.sampling_params)
                if getattr(self.components.sampling, "needs_archive", False):
                    samp_params = {**samp_params, "archive": self._eval_tracker}
                new_pop = self.components.sampling.sample(
                    self.n_vars,
                    self.model,
                    self.cardinality,
                    self.population,
                    self.fitness,
                    rng=self.rng,
                    **samp_params,
                )

                if getattr(self, "_pop_size_changed", False) and new_pop.shape[0] != self.pop_size:
                    raise RuntimeError(
                        f"{type(self.components.sampling).__name__} returned {new_pop.shape[0]} "
                        f"individuals but the restart changed the population size to "
                        f"{self.pop_size}: this sampler does not honour 'n_samples', so "
                        "population-size restarts (IPOP/BIPOP) are not supported with it")

                # Repair if needed
                if self.components.repairing is not None:
                    new_pop = self.components.repairing.repair(
                        new_pop, self.cardinality, **self._repair_kwargs()
                    )

                # Apply mutation if specified
                if self.components.mutation is not None:
                    mut_params = dict(self.components.mutation_params)
                    if getattr(self.components.mutation, "needs_archive", False):
                        mut_params["archive"] = self._eval_tracker
                    new_pop = self.components.mutation.mutate(
                        self.n_vars,
                        self.cardinality,
                        new_pop,
                        rng=self.rng,
                        **mut_params,
                    )

                # Evaluate fitness.  A BudgetExhausted here (population or the
                # local search below) means the budget was reached mid-generation:
                # stop gracefully without applying this partial generation, keeping
                # the previous population as the run's final state; the best-so-far
                # is retained by the tracker and reconciled after the loop.
                try:
                    new_fitness = self.evaluate_fitness(new_pop)

                    # Local optimization if requested.  self.model is the model that
                    # produced this population; structure-aware local searches use it.
                    if self.components.local_opt is not None:
                        lo_params = dict(self.components.local_opt_params)
                        lo_params.setdefault("model", self.model)
                        if getattr(self.components.local_opt, "accepts_rng", False):
                            lo_params.setdefault("rng", self.rng)
                        if getattr(self.components.local_opt, "needs_archive", False):
                            lo_params["archive"] = self._eval_tracker
                        lo_result = self.components.local_opt.optimize(
                            new_pop,
                            new_fitness,
                            self.fitness_func,
                            self.cardinality,
                            **lo_params,
                        )
                        # optimizers may return (pop, fitness) or (pop, fitness, n_evals)
                        new_pop, new_fitness = lo_result[0], lo_result[1]
                except BudgetExhausted:
                    break

                # Replacement
                if self.components.replacement is not None:
                    self.population, self.fitness = self.components.replacement.replace(
                        self.population,
                        self.fitness,
                        new_pop,
                        new_fitness,
                        rng=self.rng,
                        **self.components.replacement_params,
                    )
                else:
                    # No replacement: just use new population
                    self.population = new_pop
                    self.fitness = new_fitness

            # Update statistics
            statistics.update(self.generation, self.population, self.fitness)

            if verbose:
                # Handle both single and multi-objective output
                if isinstance(statistics.best_fitness[-1], (int, float)):
                    print(
                        f"Generation {self.generation}:"
                        f"  Best: {statistics.best_fitness[-1]:.6f}, "
                        f"Mean: {statistics.mean_fitness[-1]:.6f}, "
                        f"Std: {statistics.std_fitness[-1]:.6f}"
                    )
                else:
                    # Multi-objective: show per-objective stats
                    best_str = ", ".join([f"{v:.4f}" for v in statistics.best_fitness[-1]])
                    mean_str = ", ".join([f"{v:.4f}" for v in statistics.mean_fitness[-1]])
                    print(f"  Best: [{best_str}], Mean: [{mean_str}]")

            # Custom statistics
            if self.components.statistics is not None:
                custom_stats = self.components.statistics.collect(
                    self.generation,
                    self.population,
                    self.fitness,
                    self.model,
                    **self.components.statistics_params,
                )
                for key, value in custom_stats.items():
                    if key not in statistics.custom:
                        statistics.custom[key] = []
                    statistics.custom[key].append(value)

            # Restart if the strategy fires (Problem P4): regenerate a fresh,
            # diverse population keeping the incumbent best (k=1 elitism), drop the
            # model, and continue -- a restart is NOT a stop. Placed after the
            # statistics update (so the incumbent recorded there is current and
            # preserved) and before selection (so this generation's learning uses
            # the fresh population). Any lucky random solution survives via elitism
            # and is recorded by the next generation's statistics update.
            if self.components.restart is not None:
                rparams = dict(self.components.restart_params)
                if self.components.restart.should_restart(
                        self.generation, self.population, self.fitness,
                        statistics=statistics, **rparams):
                    new_pop = self.components.restart.regenerate(
                        self.n_vars, self.pop_size, self.cardinality,
                        statistics.best_individual, statistics.best_fitness_overall,
                        rng=self.rng, model=self.model, **rparams)
                    if self.components.repairing is not None:
                        new_pop = self.components.repairing.repair(
                            new_pop,
                            self.cardinality,
                            **self._repair_kwargs(),
                        )
                    try:
                        new_fit = self.evaluate_fitness(new_pop)
                    except BudgetExhausted:
                        # Discard unapplied delta if budget ran out mid-restart
                        if hasattr(self.components.restart, "config_delta"):
                            self.components.restart.config_delta()
                        break
                    self.population = new_pop
                    self.fitness = new_fit
                    self.model = None
                    self._apply_restart_delta(new_pop)
                    statistics.custom.setdefault("restart_generations", []).append(
                        self.generation)
                    if hasattr(self.components.restart, "notify_restart"):
                        self.components.restart.notify_restart()
                    else:
                        self.components.restart.reset()
                    if verbose:
                        n_r = getattr(self.components.restart, "n_restarts", "?")
                        print(f"  [restart #{n_r} at generation {self.generation}]")

            # Selection
            selected_pop, selected_fitness = self.components.selection.select(
                self.population,
                self.fitness,
                rng=self.rng,
                **self._generation_kwargs(
                    self.components.selection.select,
                    self.components.selection_params),
            )

            #if verbose:
            #    print(f"  Selected {len(selected_pop)} individuals for learning")

            # Customized selection: turn the selected fitness into a
            # per-individual probability vector p (sum == 1).  With the default
            # "uniform" weighting this is None and the learning methods take
            # their classic unweighted path.
            current_beta = getattr(self, "weighting_beta", 1.0)
            if hasattr(current_beta, "update"):
                beta_val = current_beta.update(
                    generation=self.generation,
                    population=self.population,
                    fitness=self.fitness,
                    selected_pop=selected_pop,
                    selected_fitness=selected_fitness,
                    statistics=statistics,
                    eda=self,
                )
            else:
                beta_val = float(current_beta)

            p = compute_selection_probabilities(
                selected_fitness,
                mode=getattr(self, "selection_weighting", "uniform"),
                beta=beta_val,
            )

            learning_params = dict(self.components.learning_params)
            if p is not None:
                learning_params["p"] = p
            if getattr(self.components.learning, "needs_archive", False):
                learning_params["archive"] = self._eval_tracker

            # Learning.  Learners that declare ``accepts_rng`` get the EDA's generator, so
            # their random tie-breaking is reproducible for a fixed ``random_seed``.
            if (getattr(self.components.learning, "accepts_rng", False)
                    and "rng" not in learning_params):
                learning_params = {**learning_params, "rng": self.rng}
            self.model = self.components.learning.learn(
                self.generation,
                self.n_vars,
                self.cardinality,
                selected_pop,
                selected_fitness,
                **learning_params,
            )

            # Cache data if requested (honouring cache_every / max_generations_cached)
            if cache_config.should_cache_generation(self.generation, n_cached):
                if cache_config.cache_populations:
                    cache.populations.append(self.population.copy())
                if cache_config.cache_fitness:
                    cache.fitness_values.append(self.fitness.copy())
                if cache_config.cache_models and not _skip_models_runtime:
                    # Runtime model-memory probe: model size is unknown a priori, so
                    # measure the first cached model, extrapolate to the number of
                    # snapshots, and warn / stop caching models if it would breach
                    # the limit (prevents runaway growth on high-order models).
                    if _model_probe_active and not _model_probed:
                        _model_probed = True
                        exp_gen = _expected_generations(
                            self.components.stop_condition, self.pop_size)
                        # Unbounded run: projecting from the current generation
                        # index (~1 at the first probe) collapses the estimate to a
                        # single snapshot and silently defeats the safeguard, so
                        # assume the worst case instead (bounded only by
                        # max_generations_cached, else grows without bound).
                        if exp_gen is None:
                            exp_gen = _UNBOUNDED_GENERATION_ESTIMATE
                        _skip_models_runtime = self._probe_model_cache(
                            self.model, cache_config,
                            cache_config.effective_generations(exp_gen))
                    if not _skip_models_runtime:
                        cache.models.append(self.model)
                if cache_config.cache_statistics and self.components.statistics is not None:
                    cache.statistics.append(custom_stats.copy())
                if cache_config.cache_selections:
                    cache.selected_populations.append(selected_pop.copy())
                n_cached += 1

            # Check stopping condition.  ``n_evaluations`` lets MaxEvaluations stop
            # exactly at a generation boundary (the mid-generation case is handled
            # by the hard cap that raises BudgetExhausted above).
            stop_params = dict(self.components.stop_params)
            stop_params["n_evaluations"] = self._eval_tracker.n_evals
            continue_evolution = not self.components.stop_condition.should_stop(
                self.generation,
                self.population,
                self.fitness,
                **stop_params,
            )
            if (self._eval_tracker.budget is not None
                    and self._eval_tracker.n_evals >= self._eval_tracker.budget):
                continue_evolution = False

            self.generation += 1
        finally:
            # Restore the un-wrapped objective so repeated runs (or exceptions) do not
            # leave a stale tracker wrapped around ``fitness_func``.
            self.fitness_func = self._eval_tracker.func

        # Reconcile the best-so-far.  When the budget interrupted a generation
        # (or the very first population), the per-generation statistics may not
        # have seen the best evaluated point -- but the tracker did.  This
        # guarantees the returned statistics always carry the best solution and
        # fitness that were actually evaluated, even for an interrupted run.
        tracker = self._eval_tracker
        if tracker.best_fitness is not None and (
            statistics.best_fitness_overall is None
            or not isinstance(statistics.best_fitness_overall, (int, float))
            or tracker.best_fitness > statistics.best_fitness_overall
        ):
            statistics.best_fitness_overall = tracker.best_fitness
            statistics.best_individual = tracker.best_x
            statistics.generation_found = (
                tracker.best_gen if tracker.best_gen is not None else self.generation
            )

        statistics.n_evaluations = tracker.n_evals
        statistics.n_unique_evals = tracker.n_evals if tracker.unique else None
        statistics.n_calls = tracker.n_calls
        statistics.duplicate_fraction = tracker.duplicate_fraction
        statistics.evaluations_at_best = tracker.best_eval

        if verbose:
            print(f"\nEDA completed after {self.generation} generations "
                  f"({tracker.n_evals} evaluations)")
            if isinstance(statistics.best_fitness_overall, (int, float)):
                print(f"Best fitness found: {statistics.best_fitness_overall:.6f}")
            elif statistics.best_fitness_overall is not None:
                fitness_str = ", ".join([f"{v:.4f}" for v in statistics.best_fitness_overall])
                print(f"Best fitness found: [{fitness_str}]")
            print(f"  at generation {statistics.generation_found}")

        return statistics, cache

    def _apply_restart_delta(self, new_pop: np.ndarray) -> None:
        """Apply the optional configuration change a restart strategy requests
        (:meth:`RestartStrategy.config_delta`): a new population size (IPOP / BIPOP) and/or
        attribute overwrites on the selection / learning / sampling / replacement components."""
        restart = self.components.restart
        delta = restart.config_delta() if hasattr(restart, "config_delta") else None
        if new_pop is not None and new_pop.shape[0] != self.pop_size:
            delta = dict(delta or {})
            delta.setdefault("pop_size", int(new_pop.shape[0]))
        if not delta:
            return
        saved = self.__dict__.setdefault("_restart_saved", {})   # originals, restored at the next run()
        new_size = delta.get("pop_size")
        if new_size is not None and int(new_size) != self.pop_size:
            sampler = self.components.sampling
            saved.setdefault("pop_size", self.pop_size)
            saved.setdefault("n_samples_attr", getattr(sampler, "n_samples", _ABSENT))
            saved.setdefault("n_samples_param",
                             self.components.sampling_params.get("n_samples", _ABSENT))
            self.pop_size = int(new_size)
            if hasattr(sampler, "n_samples"):
                sampler.n_samples = self.pop_size
            self.components.sampling_params["n_samples"] = self.pop_size
            self._pop_size_changed = True
        for comp_name, attrs in (delta.get("attributes") or {}).items():
            if comp_name not in ("selection", "learning", "sampling", "replacement"):
                raise ValueError(f"unknown component {comp_name!r} in restart config delta")
            comp = getattr(self.components, comp_name)
            for attr, value in attrs.items():
                if not hasattr(comp, attr):
                    raise AttributeError(
                        f"restart config delta: {type(comp).__name__} has no attribute {attr!r}")
                saved.setdefault(("attr", comp_name, attr), getattr(comp, attr))
                if callable(value):
                    n_r = getattr(restart, "n_restarts", 0) + 1
                    value = value(n_r, getattr(comp, attr))
                setattr(comp, attr, value)

    def _restore_restart_config(self) -> None:
        """Undo the configuration changes of a previous run's restarts (population size,
        sampler ``n_samples`` and component attributes) so that ``run()`` is repeatable."""
        saved = self.__dict__.pop("_restart_saved", None)
        if not saved:
            return
        for key, old in saved.items():
            if key == "pop_size":
                self.pop_size = old
            elif key == "n_samples_attr":
                if old is not _ABSENT:
                    self.components.sampling.n_samples = old
            elif key == "n_samples_param":
                if old is _ABSENT:
                    self.components.sampling_params.pop("n_samples", None)
                else:
                    self.components.sampling_params["n_samples"] = old
            else:
                _, comp_name, attr = key
                setattr(getattr(self.components, comp_name), attr, old)
        self._pop_size_changed = False

    @property
    def n_evaluations(self) -> int:
        """Number of fitness evaluations consumed by the most recent :meth:`run`
        (population evaluations plus local-optimizer evaluations). ``0`` before the
        first run."""
        tracker = getattr(self, "_eval_tracker", None)
        return 0 if tracker is None else tracker.n_evals

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "EDA":
        """
        Create an EDA from a declarative configuration (schema version 1).

        ``config`` is a ``dict`` (e.g. loaded from JSON/YAML with
        :func:`pateda.config.load_config`) in one of two forms: an ``"algorithm"``
        (plug-and-play class name + params) or an ``"eda"`` (explicit component
        pipeline), plus a ``"problem"`` selected by name -- or, in Python, a
        ``fitness_func`` callable with ``n_vars`` and ``cardinality`` / ``bounds``.
        The full schema, with examples, is documented in :mod:`pateda.config`.

        The returned EDA keeps the configuration in ``eda.config`` so a run can be
        reproduced from it; with a fixed ``random_seed`` the trajectory is identical to
        that of the equivalent hand-built EDA.

        Raises:
            pateda.config.ConfigError: invalid or unsupported configuration.
        """
        from pateda.config import build_eda
        return build_eda(config)
