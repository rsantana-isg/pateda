"""
Component interfaces for EDAs

This module defines the abstract base classes for all EDA components,
replacing MATLAB's eval()-based dynamic dispatch with a type-safe
component architecture.
"""

import math
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Optional, Tuple
import numpy as np

from pateda.core.models import Model


def _deep_sizeof(obj: Any, _seen: Optional[set] = None, _depth: int = 0) -> int:
    """Best-effort deep byte size of a cached model object.

    Sums ``ndarray.nbytes`` for arrays and recurses into dict/list/tuple/set and
    an object's ``__dict__`` / ``parameters`` / ``structure`` so heterogeneous
    model objects (BayesianNetworkModel, MixtureModel, plain ndarrays, dicts, ...)
    all get a sensible estimate. Guards against cycles and caps recursion depth so
    it never loops or blows up; falls back to ``sys.getsizeof`` for leaves.
    """
    import sys

    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen or _depth > 6:
        return 0
    _seen.add(oid)

    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, (str, bytes, int, float, bool, type(None))):
        return sys.getsizeof(obj)

    total = sys.getsizeof(obj) if not hasattr(obj, "__dict__") else 0
    if isinstance(obj, dict):
        for k, v in obj.items():
            total += _deep_sizeof(k, _seen, _depth + 1)
            total += _deep_sizeof(v, _seen, _depth + 1)
        return total
    if isinstance(obj, (list, tuple, set, frozenset)):
        for v in obj:
            total += _deep_sizeof(v, _seen, _depth + 1)
        return total
    # Generic object: recurse into its attributes.
    attrs = getattr(obj, "__dict__", None)
    if attrs is not None:
        total += _deep_sizeof(attrs, _seen, _depth + 1)
        return total
    return sys.getsizeof(obj)


class SeedingMethod(ABC):
    """Abstract base class for population seeding methods"""

    @abstractmethod
    def seed(
        self,
        n_vars: int,
        pop_size: int,
        cardinality: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> np.ndarray:
        """
        Generate initial population

        Args:
            n_vars: Number of variables
            pop_size: Population size
            cardinality: Variable cardinalities (discrete) or ranges (continuous)
            rng: Random number generator (None = create new generator)
            **params: Additional method-specific parameters

        Returns:
            Initial population as (pop_size, n_vars) array
        """
        pass


class LearningMethod(ABC):
    """Abstract base class for probabilistic model learning methods"""

    @abstractmethod
    def learn(
        self,
        generation: int,
        n_vars: int,
        cardinality: np.ndarray,
        population: np.ndarray,
        fitness: np.ndarray,
        **params: Any,
    ) -> Model:
        """
        Learn probabilistic model from population

        Args:
            generation: Current generation number
            n_vars: Number of variables
            cardinality: Variable cardinalities or ranges
            population: Selected population to learn from
            fitness: Fitness values (may be used by some methods)
            **params: Additional method-specific parameters

        Returns:
            Learned probabilistic model
        """
        pass


class SamplingMethod(ABC):
    """Abstract base class for sampling methods"""

    @abstractmethod
    def sample(
        self,
        n_vars: int,
        model: Model,
        cardinality: np.ndarray,
        aux_pop: Optional[np.ndarray] = None,
        aux_fitness: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> np.ndarray:
        """
        Sample new population from probabilistic model

        Args:
            n_vars: Number of variables
            model: Probabilistic model to sample from
            cardinality: Variable cardinalities or ranges
            aux_pop: Auxiliary population (for partial sampling/resampling)
            aux_fitness: Auxiliary fitness values
            rng: Random number generator (None = create new generator)
            **params: Additional method-specific parameters

        Returns:
            Sampled population as (n_samples, n_vars) array
        """
        pass


class SelectionMethod(ABC):
    """Abstract base class for selection methods"""

    @abstractmethod
    def select(
        self,
        population: np.ndarray,
        fitness: np.ndarray,
        n_select: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Select individuals from population

        Args:
            population: Population to select from
            fitness: Fitness values
            n_select: Number of individuals to select (None = use method default)
            rng: Random number generator (None = create new generator)
            **params: Additional method-specific parameters

        Returns:
            Tuple of (selected_population, selected_fitness)
        """
        pass


class ReplacementMethod(ABC):
    """Abstract base class for replacement strategies"""

    @abstractmethod
    def replace(
        self,
        old_pop: np.ndarray,
        old_fitness: np.ndarray,
        new_pop: np.ndarray,
        new_fitness: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Combine old and new populations

        Args:
            old_pop: Previous generation population
            old_fitness: Previous generation fitness
            new_pop: Newly sampled population
            new_fitness: New population fitness
            rng: Random number generator (None = create new generator)
            **params: Additional method-specific parameters

        Returns:
            Tuple of (combined_population, combined_fitness)
        """
        pass


class StopCondition(ABC):
    """Abstract base class for stopping conditions"""

    @abstractmethod
    def should_stop(
        self,
        generation: int,
        population: np.ndarray,
        fitness: np.ndarray,
        **params: Any,
    ) -> bool:
        """
        Check if evolution should stop

        Args:
            generation: Current generation number
            population: Current population
            fitness: Current fitness values
            **params: Additional method-specific parameters

        Returns:
            True if evolution should stop, False otherwise
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset the stopping condition state"""
        pass


class LocalOptMethod(ABC):
    """Abstract base class for local optimization methods"""

    @abstractmethod
    def optimize(
        self,
        population: np.ndarray,
        fitness: np.ndarray,
        fitness_func: Callable,
        cardinality: np.ndarray,
        **params: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply local optimization to population

        Args:
            population: Population to optimize
            fitness: Current fitness values
            fitness_func: Fitness evaluation function
            cardinality: Variable cardinalities or ranges
            **params: Additional method-specific parameters

        Returns:
            Tuple of (optimized_population, optimized_fitness)
        """
        pass


class RepairingMethod(ABC):
    """Abstract base class for constraint repair methods"""

    @abstractmethod
    def repair(
        self,
        population: np.ndarray,
        cardinality: np.ndarray,
        **params: Any,
    ) -> np.ndarray:
        """
        Repair invalid solutions

        Args:
            population: Population to repair
            cardinality: Variable cardinalities or ranges
            **params: Additional method-specific parameters

        Returns:
            Repaired population
        """
        pass


class MutationMethod(ABC):
    """Abstract base class for mutation operators"""

    @abstractmethod
    def mutate(
        self,
        n_vars: int,
        cardinality: np.ndarray,
        population: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> np.ndarray:
        """
        Apply mutation to population

        Args:
            n_vars: Number of variables
            cardinality: Variable cardinalities or ranges
            population: Population to mutate
            rng: Seeded random generator supplied by the EDA driver for
                reproducibility. Implementations should draw all randomness from
                it; ``None`` falls back to the global NumPy RNG (non-reproducible).
            **params: Additional method-specific parameters

        Returns:
            Mutated population
        """
        pass


class StatisticsMethod(ABC):
    """Abstract base class for statistics collection methods"""

    @abstractmethod
    def collect(
        self,
        generation: int,
        population: np.ndarray,
        fitness: np.ndarray,
        model: Optional[Model] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        """
        Collect statistics for current generation

        Args:
            generation: Current generation number
            population: Current population
            fitness: Current fitness values
            model: Current probabilistic model (if available)
            **params: Additional method-specific parameters

        Returns:
            Dictionary of statistics
        """
        pass


class RestartMethod(ABC):
    """Abstract base class for restart strategies (Problem P4).

    A restart strategy detects — from the search state — when the EDA should
    *restart* (regenerate its population from scratch while keeping the incumbent
    best) and continue the run. A restart is **not** a stop: the EDA keeps going
    with a fresh, diverse population, which is how CMA-ES-style automatic restarts
    escape stagnation / local optima.

    Concrete strategies live in :mod:`pateda.restart`.
    """

    @abstractmethod
    def should_restart(
        self,
        generation: int,
        population: np.ndarray,
        fitness: np.ndarray,
        **params: Any,
    ) -> bool:
        """Return True if the EDA should restart *after* this generation."""
        pass

    @abstractmethod
    def regenerate(
        self,
        n_vars: int,
        pop_size: int,
        cardinality: np.ndarray,
        incumbent: Optional[np.ndarray],
        incumbent_fitness: Optional[Any],
        rng: np.random.Generator,
        **params: Any,
    ) -> np.ndarray:
        """Return a fresh (unevaluated) population for the restart.

        Implementations regenerate diversity (random, or partial around the
        incumbent) and inject the incumbent as one individual (k=1 elitism) so the
        best solution is never lost. The caller (``EDA.run``) evaluates it.
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset the strategy's internal state (called after each restart and at
        the start of a run)."""
        pass


@dataclass
class EDAComponents:
    """
    Container for all EDA components

    This replaces MATLAB's edaparams cell array with a typed structure.
    """

    # Required components
    seeding: Optional[SeedingMethod] = None
    learning: Optional[LearningMethod] = None
    sampling: Optional[SamplingMethod] = None
    selection: Optional[SelectionMethod] = None
    stop_condition: Optional[StopCondition] = None

    # Optional components with defaults
    replacement: Optional[ReplacementMethod] = None
    local_opt: Optional[LocalOptMethod] = None
    repairing: Optional[RepairingMethod] = None
    mutation: Optional[MutationMethod] = None
    statistics: Optional[StatisticsMethod] = None
    restart: Optional[RestartMethod] = None

    # Component parameters (method-specific)
    seeding_params: Dict[str, Any] = field(default_factory=dict)
    learning_params: Dict[str, Any] = field(default_factory=dict)
    sampling_params: Dict[str, Any] = field(default_factory=dict)
    selection_params: Dict[str, Any] = field(default_factory=dict)
    replacement_params: Dict[str, Any] = field(default_factory=dict)
    stop_params: Dict[str, Any] = field(default_factory=dict)
    local_opt_params: Dict[str, Any] = field(default_factory=dict)
    repairing_params: Dict[str, Any] = field(default_factory=dict)
    mutation_params: Dict[str, Any] = field(default_factory=dict)
    statistics_params: Dict[str, Any] = field(default_factory=dict)
    restart_params: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate that required components are present"""
        required = ["seeding", "learning", "sampling", "selection", "stop_condition"]
        missing = [name for name in required if getattr(self, name) is None]
        if missing:
            raise ValueError(f"Missing required EDA components: {missing}")


@dataclass
class CacheConfig:
    """
    Configuration for caching EDA execution data.

    Equivalent to MATEDA's cache parameter [c1, c2, c3, c4, c5], extended with
    optional memory-safety controls (Problem P12). The five booleans select what
    is cached; the extra fields are **opt-in safeguards** — with their defaults
    (``memory_limit_mb=None``, ``cache_every=1``, ``max_generations_cached=None``)
    the cache stores exactly what it did before, every generation, with no
    warnings. See ``docs/cacheconfig_audit.md``.

    Parameters
    ----------
    cache_populations, cache_fitness, cache_models, cache_statistics,
    cache_selections : bool
        What to cache (one entry per cached generation).
    memory_limit_mb : float, optional
        Soft cap (MB) on the estimated cache size. ``None`` (default) disables all
        estimation, warnings and degradation — behaviour identical to before.
    cache_every : int
        Store only every ``cache_every``-th generation (1 = every generation).
        A degradation lever and also user-settable directly.
    max_generations_cached : int, optional
        Hard cap on the number of cached snapshots (per field). ``None`` = no cap.
    on_exceed : {"warn", "sample", "skip_models", "raise"}
        Action when the estimate exceeds ``memory_limit_mb``: ``"warn"`` (warn and
        proceed), ``"sample"`` (auto-raise ``cache_every`` to fit), ``"skip_models"``
        (disable model caching), ``"raise"`` (raise ``MemoryError``).
    """

    cache_populations: bool = False  # Cache all populations
    cache_fitness: bool = False  # Cache all fitness evaluations
    cache_models: bool = False  # Cache probabilistic models
    cache_statistics: bool = False  # Cache statistics
    cache_selections: bool = False  # Cache selected populations

    # --- opt-in memory safeguards (defaults preserve original behaviour) ---
    memory_limit_mb: Optional[float] = None
    cache_every: int = 1
    max_generations_cached: Optional[int] = None
    on_exceed: str = "warn"

    def __post_init__(self):
        if int(self.cache_every) < 1:
            raise ValueError("cache_every must be >= 1")
        self.cache_every = int(self.cache_every)
        if self.max_generations_cached is not None and int(self.max_generations_cached) < 0:
            raise ValueError("max_generations_cached must be >= 0 or None")
        if self.on_exceed not in ("warn", "sample", "skip_models", "raise"):
            raise ValueError(
                "on_exceed must be one of 'warn', 'sample', 'skip_models', 'raise'"
            )

    @classmethod
    def from_list(cls, cache_list: list) -> "CacheConfig":
        """Create from MATEDA-style list [c1, c2, c3, c4, c5]"""
        if len(cache_list) != 5:
            raise ValueError("cache_list must have exactly 5 elements")
        return cls(
            cache_populations=bool(cache_list[0]),
            cache_fitness=bool(cache_list[1]),
            cache_models=bool(cache_list[2]),
            cache_statistics=bool(cache_list[3]),
            cache_selections=bool(cache_list[4]),
        )

    def to_list(self) -> list:
        """Convert to MATEDA-style list"""
        return [
            int(self.cache_populations),
            int(self.cache_fitness),
            int(self.cache_models),
            int(self.cache_statistics),
            int(self.cache_selections),
        ]

    # ------------------------------------------------------------------ #
    # Memory estimation + degradation (Problem P12 safeguards)
    # ------------------------------------------------------------------ #
    def effective_generations(self, n_gen: int) -> int:
        """Number of snapshots actually stored given ``cache_every`` and
        ``max_generations_cached``."""
        stored = math.ceil(max(0, int(n_gen)) / self.cache_every)
        if self.max_generations_cached is not None:
            stored = min(stored, int(self.max_generations_cached))
        return int(stored)

    def estimated_bytes(
        self,
        n_vars: int,
        pop_size: int,
        n_gen: int,
        n_objectives: int = 1,
        selected_size: Optional[int] = None,
        genotype_itemsize: int = 8,
        model_bytes: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Estimate cache memory (bytes) for the enabled fields.

        The array fields are estimated exactly from the shapes; ``models`` are
        a-priori unknown unless ``model_bytes`` (bytes per single model) is given —
        otherwise ``per_field["models"]`` is ``None`` and ``model_unknown`` is True.
        ``statistics`` is not estimated (typically small/scalar) and reported as 0.

        Returns a dict ``{per_field, total, model_unknown, n_stored}`` where
        ``total`` sums only the known contributions.
        """
        stored = self.effective_generations(n_gen)
        if selected_size is None:
            selected_size = pop_size
        per_field: Dict[str, Optional[int]] = {}
        if self.cache_populations:
            per_field["populations"] = stored * pop_size * n_vars * genotype_itemsize
        if self.cache_fitness:
            per_field["fitness"] = stored * pop_size * max(1, n_objectives) * 8
        if self.cache_selections:
            per_field["selections"] = stored * selected_size * n_vars * genotype_itemsize
        if self.cache_statistics:
            per_field["statistics"] = 0  # not estimated (usually small)
        model_unknown = False
        if self.cache_models:
            if model_bytes is None:
                per_field["models"] = None
                model_unknown = True
            else:
                per_field["models"] = stored * int(model_bytes)
        total = sum(v for v in per_field.values() if v)
        return {
            "per_field": per_field,
            "total": int(total),
            "model_unknown": model_unknown,
            "n_stored": stored,
        }

    def estimated_mb(self, *args, **kwargs) -> float:
        """Convenience: total estimated cache size in MB (known fields only)."""
        return self.estimated_bytes(*args, **kwargs)["total"] / (1024 ** 2)

    def prepare(
        self,
        n_vars: int,
        pop_size: int,
        n_gen: int,
        n_objectives: int = 1,
        selected_size: Optional[int] = None,
        genotype_itemsize: int = 8,
    ) -> "CacheConfig":
        """Return an (possibly degraded) copy of this config to actually use for a
        run, after checking the estimate against ``memory_limit_mb``.

        With ``memory_limit_mb=None`` this is a no-op returning ``self`` (default
        behaviour, no warnings). Otherwise it estimates the array-field memory and,
        if the limit is exceeded, warns and degrades per ``on_exceed``. The caller's
        object is never mutated. Model memory (unknown here) is handled by the
        runtime probe in ``EDA.run``.
        """
        if self.memory_limit_mb is None:
            return self

        limit = float(self.memory_limit_mb) * (1024 ** 2)
        cfg = replace(self)  # work on a copy; never mutate the caller's config
        est = cfg.estimated_bytes(n_vars, pop_size, n_gen, n_objectives,
                                  selected_size, genotype_itemsize)

        if est["total"] <= limit:
            if est["model_unknown"]:
                warnings.warn(
                    "CacheConfig: model cache size cannot be estimated in advance; "
                    "it will be probed on the first generation and capped at "
                    f"{cfg.memory_limit_mb} MB.",
                    stacklevel=2,
                )
            return cfg

        over_mb = est["total"] / (1024 ** 2)
        base = (f"CacheConfig: estimated array-cache size {over_mb:.1f} MB exceeds "
                f"the limit {cfg.memory_limit_mb} MB")

        if cfg.on_exceed == "raise":
            raise MemoryError(base + " (on_exceed='raise').")

        if cfg.on_exceed == "skip_models" and cfg.cache_models:
            cfg.cache_models = False
            # Re-estimate without models (may already be under the limit).
            est = cfg.estimated_bytes(n_vars, pop_size, n_gen, n_objectives,
                                      selected_size, genotype_itemsize)
            over_mb = est["total"] / (1024 ** 2)

        if cfg.on_exceed == "sample" or (est["total"] > limit and cfg.on_exceed == "skip_models"):
            # Raise cache_every so the array fields fit under the limit.
            if est["total"] > limit:
                factor = math.ceil(est["total"] / max(1.0, limit))
                cfg.cache_every = max(cfg.cache_every, cfg.cache_every * factor)
                est = cfg.estimated_bytes(n_vars, pop_size, n_gen, n_objectives,
                                          selected_size, genotype_itemsize)
            warnings.warn(
                base + f"; degrading: caching every {cfg.cache_every} generation(s) "
                f"(~{est['total'] / (1024 ** 2):.1f} MB stored).",
                stacklevel=2,
            )
            return cfg

        # on_exceed == "warn" (or skip_models that already fit): warn and proceed.
        warnings.warn(
            base + f"; proceeding anyway (on_exceed='{cfg.on_exceed}'). Consider "
            "cache_every>1, max_generations_cached, or disabling a field.",
            stacklevel=2,
        )
        return cfg

    def should_cache_generation(self, generation: int, n_already_cached: int) -> bool:
        """Whether snapshot ``generation`` should be stored, honouring
        ``cache_every`` and ``max_generations_cached``."""
        if generation % self.cache_every != 0:
            return False
        if (self.max_generations_cached is not None
                and n_already_cached >= self.max_generations_cached):
            return False
        return True
