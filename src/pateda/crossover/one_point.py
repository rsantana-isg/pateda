"""
One-Point Crossover for EDAs

Implements the classic one-point crossover operator in the EDA framework,
split into learning and sampling phases.

One-Point Crossover:
--------------------
A genetic algorithm recombination operator that selects one random crossover
point and exchanges the sequence of genes after that point between two parent
solutions.

For parents P1 and P2 with crossover point at position i (0 < i < n_vars):
- Offspring 1: P1[0:i] + P2[i:end]
- Offspring 2: P2[0:i] + P1[i:end]

EDA Implementation:
-------------------
Following the non-probabilistic model paradigm from MATEDA-2.0 Section 4.5,
this operator is split into two phases:

1. Learning Phase (LearnOnePointCrossover):
   - Randomly selects N/2 parent pairs from the selected population
   - For each pair, randomly selects one crossover point
   - Stores this information in a model

2. Sampling Phase (SampleOnePointCrossover):
   - Applies the one-point crossover using the learned parameters
   - Creates two offspring per parent pair (N/2 pairs → N offspring)
   - Optionally applies mutation operator to offspring

References:
-----------
- Holland, J. H. (1975). "Adaptation in Natural and Artificial Systems."
- MATEDA-2.0 User Guide, Section 4.5: "Non probabilistic models"
"""

from typing import Any, Optional, Callable
import numpy as np

from pateda.core.components import LearningMethod, SamplingMethod
from pateda.core.models import Model


class LearnOnePointCrossover(LearningMethod):
    """
    Learn one-point crossover model from selected population

    Creates a crossover plan by randomly selecting parent pairs and
    one crossover point for each pair.
    """

    def __init__(self, n_offspring: int):
        """
        Initialize one-point crossover learning

        Args:
            n_offspring: Number of offspring to generate (must be even)
        """
        if n_offspring % 2 != 0:
            raise ValueError(f"n_offspring must be even, got {n_offspring}")
        self.n_offspring = n_offspring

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
        Learn one-point crossover model from population

        Args:
            generation: Current generation number
            n_vars: Number of variables
            cardinality: Variable cardinalities (not used)
            population: Selected population to sample parents from
            fitness: Fitness values (not used)
            **params: Additional parameters
                     - n_offspring: Override instance n_offspring

        Returns:
            Model containing mating pool and crossover points
            - structure: Mating pool matrix (n_pairs, 2) with parent indices
            - parameters: Crossover points array (n_pairs,)
        """
        n_offspring = params.get("n_offspring", self.n_offspring)
        if n_offspring % 2 != 0:
            raise ValueError(f"n_offspring must be even, got {n_offspring}")

        n_sel = population.shape[0]  # Number of selected individuals
        n_pairs = n_offspring // 2   # Number of parent pairs

        # Randomly select parent pairs
        mating_pool = np.random.randint(0, n_sel, size=(n_pairs, 2))

        # Randomly select one crossover point for each pair
        if n_vars > 1:
            points = np.random.randint(1, n_vars, size=n_pairs)
        else:
            points = np.zeros(n_pairs, dtype=int)

        # Create and return model
        model = Model(
            structure=mating_pool,
            parameters=points,
            metadata={
                "generation": generation,
                "model_type": "OnePointCrossover",
                "n_offspring": n_offspring,
            },
        )

        return model


class SampleOnePointCrossover(SamplingMethod):
    """
    Sample new population using one-point crossover

    Applies one-point crossover according to the learned model and
    optionally applies a mutation operator to the offspring.
    """

    def __init__(
        self,
        n_samples: int,
        mutation_fn: Optional[Callable] = None,
        mutation_params: Optional[dict] = None,
    ):
        """
        Initialize one-point crossover sampling

        Args:
            n_samples: Number of samples to generate (must be even)
            mutation_fn: Optional mutation function to apply after crossover
            mutation_params: Parameters to pass to mutation function
        """
        if n_samples % 2 != 0:
            raise ValueError(f"n_samples must be even, got {n_samples}")
        self.n_samples = n_samples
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
        Sample new population using one-point crossover

        Args:
            n_vars: Number of variables
            model: OnePointCrossover model from learning phase
            cardinality: Variable cardinalities
            aux_pop: Auxiliary population to select parents from (required)
            aux_fitness: Auxiliary fitness (not used)
            **params: Additional parameters
                     - n_samples: Override instance n_samples
                     - mutation_fn: Override instance mutation function
                     - mutation_params: Override instance mutation parameters

        Returns:
            New population generated by one-point crossover (n_samples, n_vars)
        """
        if aux_pop is None:
            raise ValueError("aux_pop is required for one-point crossover sampling")

        n_samples = params.get("n_samples", self.n_samples)
        if n_samples % 2 != 0:
            raise ValueError(f"n_samples must be even, got {n_samples}")

        # Extract model components
        mating_pool = model.structure  # (n_pairs, 2)
        points = np.asarray(model.parameters).ravel()  # (n_pairs,)

        n_pairs = n_samples // 2
        new_pop = np.zeros((n_samples, n_vars), dtype=aux_pop.dtype)

        # Generate two offspring from each parent pair
        for i in range(n_pairs):
            parent1_idx = mating_pool[i, 0]
            parent2_idx = mating_pool[i, 1]
            point = points[i]

            parent1 = aux_pop[parent1_idx]
            parent2 = aux_pop[parent2_idx]

            # Offspring 1: P1[0:point] + P2[point:end]
            new_pop[i, :point] = parent1[:point]
            new_pop[i, point:] = parent2[point:]

            # Offspring 2: P2[0:point] + P1[point:end]
            offspring2_idx = i + n_pairs
            new_pop[offspring2_idx, :point] = parent2[:point]
            new_pop[offspring2_idx, point:] = parent1[point:]

        # Apply mutation if specified
        mutation_fn = params.get("mutation_fn", self.mutation_fn)
        mutation_params = params.get("mutation_params", self.mutation_params)

        if mutation_fn is not None:
            new_pop = mutation_fn(n_vars, cardinality, new_pop, mutation_params)

        return new_pop
