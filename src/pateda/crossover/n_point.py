"""
N-Point (K-Point) Crossover for EDAs

Implements parameterized multi-point crossover operator in the EDA framework,
split into learning and sampling phases.

N-Point Crossover:
------------------
A genetic algorithm recombination operator that selects k distinct crossover
points along the genome and alternates gene segment inheritance between two
parents.

For parents P1 and P2 with sorted crossover points [p1, p2, ..., pk]:
- Offspring 1: P1[0:p1] + P2[p1:p2] + P1[p2:p3] + ...
- Offspring 2: P2[0:p1] + P1[p1:p2] + P2[p2:p3] + ...

When k=1, this is equivalent to One-Point Crossover.
When k=2, this is equivalent to Two-Point Crossover.

EDA Implementation:
-------------------
Following the non-probabilistic model paradigm from MATEDA-2.0 Section 4.5,
this operator is split into two phases:

1. Learning Phase (LearnNPointCrossover):
   - Randomly selects N/2 parent pairs from the selected population
   - For each pair, randomly selects k unique sorted crossover points
   - Stores this information in a model

2. Sampling Phase (SampleNPointCrossover):
   - Applies n-point crossover using the learned parameters
   - Creates two offspring per parent pair (N/2 pairs → N offspring)
   - Optionally applies mutation operator to offspring

References:
-----------
- De Jong, K. A., & Spears, W. M. (1992). "A formal analysis of the role of
  multi-point crossover in genetic algorithms." Annals of Mathematics and AI.
- MATEDA-2.0 User Guide, Section 4.5: "Non probabilistic models"
"""

from typing import Any, Optional, Callable
import numpy as np

from pateda.core.components import LearningMethod, SamplingMethod
from pateda.core.models import Model


class LearnNPointCrossover(LearningMethod):
    """
    Learn N-point (k-point) crossover model from selected population

    Creates a crossover plan by randomly selecting parent pairs and
    k distinct crossover points for each pair.
    """

    def __init__(self, n_offspring: int, k: int = 3):
        """
        Initialize N-point crossover learning

        Args:
            n_offspring: Number of offspring to generate (must be even)
            k: Number of crossover points (default 3)
        """
        if n_offspring % 2 != 0:
            raise ValueError(f"n_offspring must be even, got {n_offspring}")
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        self.n_offspring = n_offspring
        self.k = k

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
        Learn N-point crossover model from population

        Args:
            generation: Current generation number
            n_vars: Number of variables
            cardinality: Variable cardinalities (not used)
            population: Selected population to sample parents from
            fitness: Fitness values (not used)
            **params: Additional parameters
                     - n_offspring: Override instance n_offspring
                     - k or n_points: Override instance k

        Returns:
            Model containing mating pool and crossover points
            - structure: Mating pool matrix (n_pairs, 2) with parent indices
            - parameters: Crossover points matrix (n_pairs, k_actual)
        """
        n_offspring = params.get("n_offspring", self.n_offspring)
        k = params.get("k", params.get("n_points", self.k))

        if n_offspring % 2 != 0:
            raise ValueError(f"n_offspring must be even, got {n_offspring}")
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")

        n_sel = population.shape[0]  # Number of selected individuals
        n_pairs = n_offspring // 2   # Number of parent pairs

        # Cap k to max possible unique split points
        max_k = max(1, n_vars - 1)
        k_actual = min(k, max_k)

        # Randomly select parent pairs
        mating_pool = np.random.randint(0, n_sel, size=(n_pairs, 2))

        # Select k_actual unique sorted crossover points for each pair in range [1, n_vars - 1]
        points = np.zeros((n_pairs, k_actual), dtype=int)
        for i in range(n_pairs):
            if n_vars > 1:
                selected_pts = np.random.choice(n_vars - 1, size=k_actual, replace=False) + 1
                points[i] = np.sort(selected_pts)
            else:
                points[i] = 0

        # Create and return model
        model = Model(
            structure=mating_pool,
            parameters=points,
            metadata={
                "generation": generation,
                "model_type": "NPointCrossover",
                "n_offspring": n_offspring,
                "k": k_actual,
            },
        )

        return model


class SampleNPointCrossover(SamplingMethod):
    """
    Sample new population using N-point crossover

    Applies N-point crossover according to the learned model and
    optionally applies a mutation operator to the offspring.
    """

    def __init__(
        self,
        n_samples: int,
        k: int = 3,
        mutation_fn: Optional[Callable] = None,
        mutation_params: Optional[dict] = None,
    ):
        """
        Initialize N-point crossover sampling

        Args:
            n_samples: Number of samples to generate (must be even)
            k: Number of crossover points (default 3)
            mutation_fn: Optional mutation function to apply after crossover
            mutation_params: Parameters to pass to mutation function
        """
        if n_samples % 2 != 0:
            raise ValueError(f"n_samples must be even, got {n_samples}")
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        self.n_samples = n_samples
        self.k = k
        self.mutation_fn = mutation_fn
        self.mutation_params = mutation_params or {}

    def sample(
        self,
        n_vars: int,
        model: Model,
        cardinality: np.ndarray,
        aux_pop: Optional[np.ndarray] = None,
        aux_fitness: Optional[np.ndarray] = None,
        **params: Any,
    ) -> np.ndarray:
        """
        Sample new population using N-point crossover

        Args:
            n_vars: Number of variables
            model: NPointCrossover model from learning phase
            cardinality: Variable cardinalities
            aux_pop: Auxiliary population to select parents from (required)
            aux_fitness: Auxiliary fitness (not used)
            **params: Additional parameters
                     - n_samples: Override instance n_samples
                     - mutation_fn: Override instance mutation function
                     - mutation_params: Override instance mutation parameters

        Returns:
            New population generated by N-point crossover (n_samples, n_vars)
        """
        if aux_pop is None:
            raise ValueError("aux_pop is required for n-point crossover sampling")

        n_samples = params.get("n_samples", self.n_samples)
        if n_samples % 2 != 0:
            raise ValueError(f"n_samples must be even, got {n_samples}")

        # Extract model components
        mating_pool = model.structure  # (n_pairs, 2)
        points = model.parameters      # (n_pairs, k_actual)

        n_pairs = n_samples // 2
        new_pop = np.zeros((n_samples, n_vars), dtype=aux_pop.dtype)

        # Generate two offspring from each parent pair
        for i in range(n_pairs):
            parent1_idx = mating_pool[i, 0]
            parent2_idx = mating_pool[i, 1]

            parent1 = aux_pop[parent1_idx]
            parent2 = aux_pop[parent2_idx]

            pair_pts = np.atleast_1d(points[i])
            bounds = np.concatenate(([0], np.sort(pair_pts), [n_vars]))

            off1 = np.zeros(n_vars, dtype=aux_pop.dtype)
            off2 = np.zeros(n_vars, dtype=aux_pop.dtype)

            for seg_idx in range(len(bounds) - 1):
                start, end = bounds[seg_idx], bounds[seg_idx + 1]
                if start >= end:
                    continue
                if seg_idx % 2 == 0:
                    off1[start:end] = parent1[start:end]
                    off2[start:end] = parent2[start:end]
                else:
                    off1[start:end] = parent2[start:end]
                    off2[start:end] = parent1[start:end]

            new_pop[i] = off1
            offspring2_idx = i + n_pairs
            new_pop[offspring2_idx] = off2

        # Apply mutation if specified
        mutation_fn = params.get("mutation_fn", self.mutation_fn)
        mutation_params = params.get("mutation_params", self.mutation_params)

        if mutation_fn is not None:
            new_pop = mutation_fn(n_vars, cardinality, new_pop, mutation_params)

        return new_pop
