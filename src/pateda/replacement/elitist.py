"""
Elitist replacement

Equivalent to MATEDA's elitist replacement strategies
"""

import warnings
from typing import Any, Literal, Optional, Tuple
import numpy as np

from pateda.core.components import ReplacementMethod


class ElitistReplacement(ReplacementMethod):
    """
    Elitist replacement: keep best individuals from both populations

    The best n_elite individuals from the old population are preserved
    and the rest is replaced by the new population.

    Multi-objective fitness (``fitness.shape[1] > 1``):

    * ``mode="scalar"`` (default, historical behaviour) ranks individuals by the
      *row mean* of the objectives.  This is rarely what is wanted for
      conflicting or differently-scaled objectives, so a ``UserWarning`` is
      emitted (once per instance).
    * ``mode="pareto"`` ranks by non-dominated front (maximization) and breaks
      ties inside a front by crowding distance (larger = better), for both the
      elite of the old population and the survivors of the new one.
    """

    def __init__(
        self,
        n_elite: Optional[int] = None,
        elite_ratio: float = 0.1,
        mode: Literal["scalar", "pareto"] = "scalar",
    ):
        """
        Initialize elitist replacement

        Args:
            n_elite: Number of elite individuals to preserve (None = use ratio)
            elite_ratio: Fraction of population to preserve (used if n_elite is None)
            mode: ``"scalar"`` (row-mean ranking) or ``"pareto"`` (front rank +
                crowding distance); only matters for multi-objective fitness.
        """
        if mode not in ("scalar", "pareto"):
            raise ValueError(f"mode must be 'scalar' or 'pareto', got {mode!r}")
        self.n_elite = n_elite
        self.elite_ratio = elite_ratio
        self.mode = mode
        self._warned_mo = False

    @staticmethod
    def _pareto_order(fit: np.ndarray) -> np.ndarray:
        """Indices sorted from worst to best (front rank, then crowding)."""
        from pateda.selection.utils.pareto import pareto_ranking
        from pateda.multiobjective.crowding import crowding_distance

        fit = np.asarray(fit, dtype=float)
        ranks, _ = pareto_ranking(fit, maximize=True)
        crowd = np.zeros(fit.shape[0])
        for r in np.unique(ranks):
            idx = np.flatnonzero(ranks == r)
            crowd[idx] = crowding_distance(fit[idx])
        crowd = np.where(np.isinf(crowd), np.finfo(float).max, crowd)
        # best first: low rank, high crowding; reverse -> worst first
        best_first = np.lexsort((-crowd, ranks))
        return best_first[::-1]

    def replace(
        self,
        old_pop: np.ndarray,
        old_fitness: np.ndarray,
        new_pop: np.ndarray,
        new_fitness: np.ndarray,
        **params: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Replace population while preserving elite individuals

        Args:
            old_pop: Previous generation population
            old_fitness: Previous generation fitness
            new_pop: Newly sampled population
            new_fitness: New population fitness
            **params: Additional parameters
                     - n_elite: Override instance n_elite
                     - elite_ratio: Override instance elite_ratio

        Returns:
            Tuple of (combined_population, combined_fitness)
        """
        old_pop_size = old_pop.shape[0]
        new_pop_size = new_pop.shape[0]

        # Determine number of elite individuals
        n_elite = params.get("n_elite", self.n_elite)
        if n_elite is None:
            elite_ratio = params.get("elite_ratio", self.elite_ratio)
            n_elite = max(1, int(old_pop_size * elite_ratio))

        # Ensure n_elite is within [0, old_pop_size]
        n_elite = max(0, min(n_elite, old_pop_size))

        # Handle multi-objective fitness by using mean fitness for selection
        # For single-objective, this just flattens if needed
        is_mo = old_fitness.ndim == 2 and old_fitness.shape[1] > 1
        mode = params.get("mode", self.mode)
        if is_mo and mode == "pareto":
            old_order = self._pareto_order(old_fitness)
            new_order = self._pareto_order(new_fitness)
        elif is_mo:
            if not self._warned_mo:
                self._warned_mo = True
                warnings.warn(
                    "ElitistReplacement received multi-objective fitness "
                    f"({old_fitness.shape[1]} objectives) with mode='scalar': "
                    "individuals are ranked by the row MEAN of the objectives. "
                    "Use mode='pareto' for non-dominated/crowding elitism.",
                    UserWarning, stacklevel=2)
            old_order = np.argsort(np.mean(old_fitness, axis=1))
            new_order = np.argsort(np.mean(new_fitness, axis=1))
        else:
            old_order = np.argsort(old_fitness.flatten())
            new_order = np.argsort(new_fitness.flatten())

        if n_elite == 0:
            return new_pop.copy(), new_fitness.copy()

        # Get best individuals from old population
        elite_indices = old_order[-n_elite:]
        elite_pop = old_pop[elite_indices]
        elite_fitness = old_fitness[elite_indices]

        # Take best individuals from new population to fill the rest
        n_from_new = new_pop_size - n_elite

        if n_from_new > 0:
            # Sort new population and take best n_from_new
            new_sorted_indices = new_order[-n_from_new:]
            selected_new_pop = new_pop[new_sorted_indices]
            selected_new_fitness = new_fitness[new_sorted_indices]

            # Combine elite and new
            combined_pop = np.vstack([elite_pop, selected_new_pop])

            # Determine if single or multi-objective based on original fitness shape
            is_single_objective = old_fitness.ndim == 1 or (old_fitness.ndim == 2 and old_fitness.shape[1] == 1)

            if is_single_objective:
                # For single objective, flatten both, concatenate, and reshape if needed
                elite_fit_flat = elite_fitness.flatten()
                new_fit_flat = selected_new_fitness.flatten()
                combined_fitness = np.concatenate([elite_fit_flat, new_fit_flat])
                # Reshape back to (n, 1) if original was 2D
                if old_fitness.ndim == 2:
                    combined_fitness = combined_fitness.reshape(-1, 1)
            else:
                # Multi-objective: use vstack
                combined_fitness = np.vstack([elite_fitness, selected_new_fitness])
        else:
            # Only keep elite (shouldn't normally happen)
            combined_pop = elite_pop
            combined_fitness = elite_fitness

        return combined_pop, combined_fitness


class RTRReplacement(ReplacementMethod):
    """
    Restricted Tournament Replacement (RTR)

    Each new individual competes with similar individuals from old population
    for survival. Helps maintain diversity.
    """

    def __init__(self, window_size: int = 20):
        """
        Initialize RTR replacement

        Args:
            window_size: Number of random individuals to compare for similarity
        """
        self.window_size = window_size

    def _hamming_distance(self, ind1: np.ndarray, ind2: np.ndarray) -> int:
        """Calculate Hamming distance between two individuals"""
        return np.sum(ind1 != ind2)

    def replace(
        self,
        old_pop: np.ndarray,
        old_fitness: np.ndarray,
        new_pop: np.ndarray,
        new_fitness: np.ndarray,
        **params: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Replace using restricted tournament replacement

        Args:
            old_pop: Previous generation population
            old_fitness: Previous generation fitness
            new_pop: Newly sampled population
            new_fitness: New population fitness
            **params: Additional parameters
                     - window_size: Override instance window_size

        Returns:
            Tuple of (combined_population, combined_fitness)
        """
        old_pop_size = old_pop.shape[0]
        new_pop_size = new_pop.shape[0]
        window_size = params.get("window_size", self.window_size)

        # Start with old population
        combined_pop = old_pop.copy()
        combined_fitness = old_fitness.copy()

        # For each new individual
        for i in range(new_pop_size):
            new_ind = new_pop[i]
            new_fit = new_fitness[i]

            # Randomly select window_size individuals from current population
            window_size_actual = min(window_size, old_pop_size)
            random_indices = np.random.choice(old_pop_size, size=window_size_actual, replace=False)

            # Find most similar individual in window
            min_distance = float("inf")
            most_similar_idx = random_indices[0]

            for idx in random_indices:
                distance = self._hamming_distance(new_ind, combined_pop[idx])
                if distance < min_distance:
                    min_distance = distance
                    most_similar_idx = idx

            # Replace if new individual is better
            if new_fit > combined_fitness[most_similar_idx]:
                combined_pop[most_similar_idx] = new_ind
                combined_fitness[most_similar_idx] = new_fit

        return combined_pop, combined_fitness
