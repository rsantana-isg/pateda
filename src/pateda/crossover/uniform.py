"""
Uniform Crossover for EDAs

Implements the uniform crossover operator in the EDA framework,
split into learning and sampling phases.

Uniform Crossover:
------------------
A genetic algorithm recombination operator that evaluates each gene position
independently. For each gene, Offspring 1 inherits from Parent 1 with
probability (1 - p) and Parent 2 with probability p (default p = 0.5).
Offspring 2 receives the complementary genes from the parents.

For parents P1 and P2 with binary mask M (where M[j]=1 with probability p):
- Offspring 1: P2[j] if M[j]==1 else P1[j]
- Offspring 2: P1[j] if M[j]==1 else P2[j]

EDA Implementation:
-------------------
Following the non-probabilistic model paradigm from MATEDA-2.0 Section 4.5,
this operator is split into two phases:

1. Learning Phase (LearnUniformCrossover):
   - Randomly selects N/2 parent pairs from the selected population
   - Generates random binary masks for each parent pair
   - Stores this information in a model

2. Sampling Phase (SampleUniformCrossover):
   - Applies uniform crossover using the learned masks
   - Creates two offspring per parent pair (N/2 pairs → N offspring)
   - Optionally applies mutation operator to offspring

References:
-----------
- Syswerda, G. (1989). "Uniform Crossover in Genetic Algorithms." ICGA 1989.
- MATEDA-2.0 User Guide, Section 4.5: "Non probabilistic models"
"""

from typing import Any, Optional, Callable
import numpy as np

from pateda.core.components import LearningMethod, SamplingMethod
from pateda.core.models import Model


class LearnUniformCrossover(LearningMethod):
    """
    Learn uniform crossover model from selected population

    Creates a crossover plan by randomly selecting parent pairs and
    binary crossover masks for each pair.
    """

    def __init__(self, n_offspring: int, p: float = 0.5):
        """
        Initialize uniform crossover learning

        Args:
            n_offspring: Number of offspring to generate (must be even)
            p: Probability of inheriting gene from parent 2 (default 0.5)
        """
        if n_offspring % 2 != 0:
            raise ValueError(f"n_offspring must be even, got {n_offspring}")
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        self.n_offspring = n_offspring
        self.p = p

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
        Learn uniform crossover model from population

        Args:
            generation: Current generation number
            n_vars: Number of variables
            cardinality: Variable cardinalities (not used)
            population: Selected population to sample parents from
            fitness: Fitness values (not used)
            **params: Additional parameters
                     - n_offspring: Override instance n_offspring
                     - p: Override instance probability p

        Returns:
            Model containing mating pool and crossover masks
            - structure: Mating pool matrix (n_pairs, 2) with parent indices
            - parameters: Dictionary containing binary masks matrix (n_pairs, n_vars) and p
        """
        n_offspring = params.get("n_offspring", self.n_offspring)
        p = params.get("p", self.p)

        if n_offspring % 2 != 0:
            raise ValueError(f"n_offspring must be even, got {n_offspring}")
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")

        n_sel = population.shape[0]  # Number of selected individuals
        n_pairs = n_offspring // 2   # Number of parent pairs

        # Randomly select parent pairs
        mating_pool = np.random.randint(0, n_sel, size=(n_pairs, 2))

        # Generate binary crossover mask for each pair (1 = take from parent 2)
        masks = (np.random.rand(n_pairs, n_vars) < p).astype(int)

        # Create and return model
        model = Model(
            structure=mating_pool,
            parameters={"masks": masks, "p": p},
            metadata={
                "generation": generation,
                "model_type": "UniformCrossover",
                "n_offspring": n_offspring,
                "p": p,
            },
        )

        return model


class SampleUniformCrossover(SamplingMethod):
    """
    Sample new population using uniform crossover

    Applies uniform crossover according to the learned model and
    optionally applies a mutation operator to the offspring.
    """

    def __init__(
        self,
        n_samples: int,
        mutation_fn: Optional[Callable] = None,
        mutation_params: Optional[dict] = None,
    ):
        """
        Initialize uniform crossover sampling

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
        Sample new population using uniform crossover

        Args:
            n_vars: Number of variables
            model: UniformCrossover model from learning phase
            cardinality: Variable cardinalities
            aux_pop: Auxiliary population to select parents from (required)
            aux_fitness: Auxiliary fitness (not used)
            **params: Additional parameters
                     - n_samples: Override instance n_samples
                     - mutation_fn: Override instance mutation function
                     - mutation_params: Override instance mutation parameters

        Returns:
            New population generated by uniform crossover (n_samples, n_vars)
        """
        if aux_pop is None:
            raise ValueError("aux_pop is required for uniform crossover sampling")

        n_samples = params.get("n_samples", self.n_samples)
        if n_samples % 2 != 0:
            raise ValueError(f"n_samples must be even, got {n_samples}")

        # Extract model components
        mating_pool = model.structure  # (n_pairs, 2)
        if isinstance(model.parameters, dict):
            masks = model.parameters["masks"]
        else:
            masks = model.parameters

        n_pairs = n_samples // 2
        new_pop = np.zeros((n_samples, n_vars), dtype=aux_pop.dtype)

        # Generate two offspring from each parent pair
        for i in range(n_pairs):
            parent1_idx = mating_pool[i, 0]
            parent2_idx = mating_pool[i, 1]
            mask = masks[i]

            parent1 = aux_pop[parent1_idx]
            parent2 = aux_pop[parent2_idx]

            # Offspring 1: P2 where mask == 1 else P1
            new_pop[i] = np.where(mask == 1, parent2, parent1)

            # Offspring 2: P1 where mask == 1 else P2
            offspring2_idx = i + n_pairs
            new_pop[offspring2_idx] = np.where(mask == 1, parent1, parent2)

        # Apply mutation if specified
        mutation_fn = params.get("mutation_fn", self.mutation_fn)
        mutation_params = params.get("mutation_params", self.mutation_params)

        if mutation_fn is not None:
            new_pop = mutation_fn(n_vars, cardinality, new_pop, mutation_params)

        return new_pop
