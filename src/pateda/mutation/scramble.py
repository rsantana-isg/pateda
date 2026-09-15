"""
Scramble Mutation for discrete EDAs

Implements scramble mutation operator for discrete/binary variables.

Scramble Mutation:
------------------
A variation operator that selects a contiguous segment of genes in an
individual and randomly permutes (scrambles) the order of those genes.

For an individual [x_0, ..., x_i, ..., x_j, ..., x_n]:
- Randomly permute segment between position i and position j (i < j)
- Output: [x_0, ..., permuted(x_i...x_j), ..., x_n]

EDA Implementation:
-------------------
Provides:
1. `scramble_mutation`: Standalone function interface.
2. `ScrambleMutation`: Component class implementing `MutationMethod`.
3. `LearnScrambleMutation` / `SampleScrambleMutation`: Model-based learning/sampling phase pair.

References:
-----------
- Syswerda, G. (1991). "Schedule Optimization Using Genetic Algorithms."
- Eiben, A. E., & Smith, J. E. (2015). "Introduction to Evolutionary Computing."
"""

from typing import Dict, Any, Optional
import numpy as np

from pateda.core.components import MutationMethod, LearningMethod, SamplingMethod
from pateda.core.models import Model


def scramble_mutation(
    n_vars: int,
    cardinality: np.ndarray,
    population: np.ndarray,
    params: Dict[str, Any],
) -> np.ndarray:
    """
    Apply scramble mutation to a discrete/binary population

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
            segment = new_pop[i, start:end].copy()
            np.random.shuffle(segment)
            new_pop[i, start:end] = segment

    return new_pop


class ScrambleMutation(MutationMethod):
    """
    Scramble mutation component for EDA framework
    """

    def __init__(self, mutation_prob: float = 0.1):
        """
        Initialize scramble mutation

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
        """Apply scramble mutation to population"""
        mutation_prob = params.get("mutation_prob", self.mutation_prob)
        return scramble_mutation(
            n_vars, cardinality, population, {"mutation_prob": mutation_prob}
        )


class LearnScrambleMutation(LearningMethod):
    """
    Learn scramble mutation plan from selected population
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

        scramble_plans = []
        for _ in range(n_offspring):
            if n_vars >= 2 and np.random.rand() < mutation_prob:
                idx1, idx2 = np.random.choice(n_vars + 1, size=2, replace=False)
                start, end = int(min(idx1, idx2)), int(max(idx1, idx2))
                if end - start > 1:
                    perm = np.random.permutation(end - start).tolist()
                    scramble_plans.append((start, end, perm))
                else:
                    scramble_plans.append(None)
            else:
                scramble_plans.append(None)

        return Model(
            structure=parent_indices,
            parameters=scramble_plans,
            metadata={
                "generation": generation,
                "model_type": "ScrambleMutation",
                "n_offspring": n_offspring,
            },
        )


class SampleScrambleMutation(SamplingMethod):
    """
    Sample new population using scramble mutation model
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
            raise ValueError("aux_pop is required for scramble mutation sampling")

        n_samples = params.get("n_samples", self.n_samples)
        parent_indices = model.structure
        scramble_plans = model.parameters

        new_pop = np.zeros((n_samples, n_vars), dtype=aux_pop.dtype)
        for i in range(n_samples):
            parent = aux_pop[parent_indices[i]].copy()
            plan = scramble_plans[i]
            if plan is not None:
                start, end, perm = plan
                segment = parent[start:end]
                parent[start:end] = segment[perm]
            new_pop[i] = parent

        return new_pop
