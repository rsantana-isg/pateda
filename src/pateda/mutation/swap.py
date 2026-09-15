"""
Swap Mutation for discrete EDAs

Implements swap mutation operator for discrete/binary variables.

Swap Mutation:
--------------
A classical variation operator that selects two gene positions in an individual
and exchanges their values.

For an individual [x_0, ..., x_i, ..., x_j, ..., x_n]:
- Swap genes at position i and position j (i != j)
- Output: [x_0, ..., x_j, ..., x_i, ..., x_n]

EDA Implementation:
-------------------
Provides:
1. `swap_mutation`: Standalone function interface.
2. `SwapMutation`: Component class implementing `MutationMethod`.
3. `LearnSwapMutation` / `SampleSwapMutation`: Model-based learning/sampling phase pair.

References:
-----------
- Eiben, A. E., & Smith, J. E. (2015). "Introduction to Evolutionary Computing."
"""

from typing import Dict, Any, Optional
import numpy as np

from pateda.core.components import MutationMethod, LearningMethod, SamplingMethod
from pateda.core.models import Model


def swap_mutation(
    n_vars: int,
    cardinality: np.ndarray,
    population: np.ndarray,
    params: Dict[str, Any],
) -> np.ndarray:
    """
    Apply swap mutation to a discrete/binary population

    Args:
        n_vars: Number of variables
        cardinality: Variable cardinalities (not used)
        population: Population to mutate (n_individuals, n_vars)
        params: Dictionary with mutation parameters
               - 'mutation_prob': Probability that an individual undergoes mutation
               - 'n_swaps': Number of gene pairs to swap per mutated individual (default 1)

    Returns:
        Mutated population (n_individuals, n_vars)
    """
    mutation_prob = params.get("mutation_prob", 0.1)
    n_swaps = params.get("n_swaps", 1)

    if not 0 <= mutation_prob <= 1:
        raise ValueError(f"mutation_prob must be in [0, 1], got {mutation_prob}")
    if n_swaps < 1:
        raise ValueError(f"n_swaps must be >= 1, got {n_swaps}")

    new_pop = population.copy()
    if n_vars < 2 or mutation_prob == 0:
        return new_pop

    n_individuals = population.shape[0]
    mutate_mask = np.random.rand(n_individuals) < mutation_prob

    for i in np.where(mutate_mask)[0]:
        for _ in range(n_swaps):
            idx1, idx2 = np.random.choice(n_vars, size=2, replace=False)
            new_pop[i, idx1], new_pop[i, idx2] = new_pop[i, idx2], new_pop[i, idx1]

    return new_pop


class SwapMutation(MutationMethod):
    """
    Swap mutation component for EDA framework
    """

    def __init__(self, mutation_prob: float = 0.1, n_swaps: int = 1):
        """
        Initialize swap mutation

        Args:
            mutation_prob: Probability that an individual undergoes mutation
            n_swaps: Number of swaps per mutated individual
        """
        if not 0 <= mutation_prob <= 1:
            raise ValueError(f"mutation_prob must be in [0, 1], got {mutation_prob}")
        if n_swaps < 1:
            raise ValueError(f"n_swaps must be >= 1, got {n_swaps}")
        self.mutation_prob = mutation_prob
        self.n_swaps = n_swaps

    def mutate(
        self,
        n_vars: int,
        cardinality: np.ndarray,
        population: np.ndarray,
        **params: Any,
    ) -> np.ndarray:
        """Apply swap mutation to population"""
        mutation_prob = params.get("mutation_prob", self.mutation_prob)
        n_swaps = params.get("n_swaps", self.n_swaps)
        return swap_mutation(
            n_vars,
            cardinality,
            population,
            {"mutation_prob": mutation_prob, "n_swaps": n_swaps},
        )


class LearnSwapMutation(LearningMethod):
    """
    Learn swap mutation plan from selected population
    """

    def __init__(self, n_offspring: int, mutation_prob: float = 0.1, n_swaps: int = 1):
        self.n_offspring = n_offspring
        self.mutation_prob = mutation_prob
        self.n_swaps = n_swaps

    def learn(
        self,
        generation: int,
        n_vars: int,
        cardinality: np.ndarray,
        population: np.ndarray,
        fitness: np.ndarray,
        **params: Any,
    ) -> Model:
        n_offspring = params.get("n_offspring", self.n_offspring)
        mutation_prob = params.get("mutation_prob", self.mutation_prob)
        n_swaps = params.get("n_swaps", self.n_swaps)

        n_sel = population.shape[0]
        parent_indices = np.random.randint(0, n_sel, size=n_offspring)

        # Plan swaps for each offspring
        swap_plans = []
        for _ in range(n_offspring):
            swaps_for_ind = []
            if n_vars >= 2 and np.random.rand() < mutation_prob:
                for _ in range(n_swaps):
                    i1, i2 = np.random.choice(n_vars, size=2, replace=False)
                    swaps_for_ind.append((int(i1), int(i2)))
            swap_plans.append(swaps_for_ind)

        return Model(
            structure=parent_indices,
            parameters=swap_plans,
            metadata={
                "generation": generation,
                "model_type": "SwapMutation",
                "n_offspring": n_offspring,
            },
        )


class SampleSwapMutation(SamplingMethod):
    """
    Sample new population using swap mutation model
    """

    def __init__(self, n_samples: int):
        self.n_samples = n_samples

    def sample(
        self,
        n_vars: int,
        model: Model,
        cardinality: np.ndarray,
        aux_pop: Optional[np.ndarray] = None,
        aux_fitness: Optional[np.ndarray] = None,
        **params: Any,
    ) -> np.ndarray:
        if aux_pop is None:
            raise ValueError("aux_pop is required for swap mutation sampling")

        n_samples = params.get("n_samples", self.n_samples)
        parent_indices = model.structure
        swap_plans = model.parameters

        new_pop = np.zeros((n_samples, n_vars), dtype=aux_pop.dtype)
        for i in range(n_samples):
            parent = aux_pop[parent_indices[i]].copy()
            for i1, i2 in swap_plans[i]:
                parent[i1], parent[i2] = parent[i2], parent[i1]
            new_pop[i] = parent

        return new_pop
