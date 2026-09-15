"""
Inversion Mutation for discrete EDAs

Implements inversion mutation operator for discrete/binary variables.

Inversion Mutation:
-------------------
A variation operator that selects a contiguous segment of genes in an
individual and reverses their order.

For an individual [x_0, ..., x_i, x_{i+1}, ..., x_j, ..., x_n]:
- Reverse segment between position i and position j (i < j)
- Output: [x_0, ..., x_j, ..., x_{i+1}, x_i, ..., x_n]

EDA Implementation:
-------------------
Provides:
1. `inversion_mutation`: Standalone function interface.
2. `InversionMutation`: Component class implementing `MutationMethod`.
3. `LearnInversionMutation` / `SampleInversionMutation`: Model-based learning/sampling phase pair.

References:
-----------
- Fogel, D. B. (1993). "Applying evolutionary programming to selected traveling salesman problems."
- Eiben, A. E., & Smith, J. E. (2015). "Introduction to Evolutionary Computing."
"""

from typing import Dict, Any, Optional
import numpy as np

from pateda.core.components import MutationMethod, LearningMethod, SamplingMethod
from pateda.core.models import Model


def inversion_mutation(
    n_vars: int,
    cardinality: np.ndarray,
    population: np.ndarray,
    params: Dict[str, Any],
) -> np.ndarray:
    """
    Apply inversion mutation to a discrete/binary population

    Args:
        n_vars: Number of variables
        cardinality: Variable cardinalities (not used)
        population: Population to mutate (n_individuals, n_vars)
        params: Dictionary with mutation parameters
               - 'mutation_prob': Probability that an individual undergoes mutation

    Returns:
        Mutated population (n_individuals, n_vars)
    """
    mutation_prob = params.get("mutation_prob", 0.1)

    if not 0 <= mutation_prob <= 1:
        raise ValueError(f"mutation_prob must be in [0, 1], got {mutation_prob}")

    new_pop = population.copy()
    if n_vars < 2 or mutation_prob == 0:
        return new_pop

    n_individuals = population.shape[0]
    mutate_mask = np.random.rand(n_individuals) < mutation_prob

    for i in np.where(mutate_mask)[0]:
        idx1, idx2 = np.random.choice(n_vars + 1, size=2, replace=False)
        start, end = min(idx1, idx2), max(idx1, idx2)
        if end - start > 1:
            new_pop[i, start:end] = new_pop[i, start:end][::-1]

    return new_pop


class InversionMutation(MutationMethod):
    """
    Inversion mutation component for EDA framework
    """

    def __init__(self, mutation_prob: float = 0.1):
        """
        Initialize inversion mutation

        Args:
            mutation_prob: Probability that an individual undergoes mutation
        """
        if not 0 <= mutation_prob <= 1:
            raise ValueError(f"mutation_prob must be in [0, 1], got {mutation_prob}")
        self.mutation_prob = mutation_prob

    def mutate(
        self,
        n_vars: int,
        cardinality: np.ndarray,
        population: np.ndarray,
        **params: Any,
    ) -> np.ndarray:
        """Apply inversion mutation to population"""
        mutation_prob = params.get("mutation_prob", self.mutation_prob)
        return inversion_mutation(
            n_vars, cardinality, population, {"mutation_prob": mutation_prob}
        )


class LearnInversionMutation(LearningMethod):
    """
    Learn inversion mutation plan from selected population
    """

    def __init__(self, n_offspring: int, mutation_prob: float = 0.1):
        self.n_offspring = n_offspring
        self.mutation_prob = mutation_prob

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

        n_sel = population.shape[0]
        parent_indices = np.random.randint(0, n_sel, size=n_offspring)

        inversion_plans = []
        for _ in range(n_offspring):
            if n_vars >= 2 and np.random.rand() < mutation_prob:
                idx1, idx2 = np.random.choice(n_vars + 1, size=2, replace=False)
                start, end = int(min(idx1, idx2)), int(max(idx1, idx2))
                inversion_plans.append((start, end))
            else:
                inversion_plans.append(None)

        return Model(
            structure=parent_indices,
            parameters=inversion_plans,
            metadata={
                "generation": generation,
                "model_type": "InversionMutation",
                "n_offspring": n_offspring,
            },
        )


class SampleInversionMutation(SamplingMethod):
    """
    Sample new population using inversion mutation model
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
            raise ValueError("aux_pop is required for inversion mutation sampling")

        n_samples = params.get("n_samples", self.n_samples)
        parent_indices = model.structure
        inversion_plans = model.parameters

        new_pop = np.zeros((n_samples, n_vars), dtype=aux_pop.dtype)
        for i in range(n_samples):
            parent = aux_pop[parent_indices[i]].copy()
            plan = inversion_plans[i]
            if plan is not None:
                start, end = plan
                if end - start > 1:
                    parent[start:end] = parent[start:end][::-1]
            new_pop[i] = parent

        return new_pop
