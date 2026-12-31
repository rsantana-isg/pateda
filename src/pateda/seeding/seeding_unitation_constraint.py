"""
Unitation-constrained seeding

Equivalent to MATEDA's seeding_unitation_constraint.m
"""

from typing import Any, Optional
import numpy as np

from pateda.core.components import SeedingMethod


class SeedingUnitationConstraint(SeedingMethod):
    """
    Generate a population of binary vectors with a fixed number of ones

    All generated vectors will have exactly the same number of ones,
    specified by the num_ones parameter.

    Example:
        >>> seeder = SeedingUnitationConstraint()
        >>> pop = seeder.seed(10, 15, np.ones(10)*2, num_ones=4)
        >>> # Creates population of 15 individuals with 10 binary variables
        >>> # where each individual has exactly 4 ones
    """

    def seed(
        self,
        n_vars: int,
        pop_size: int,
        cardinality: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> np.ndarray:
        """
        Generate initial population with unitation constraint

        Args:
            n_vars: Number of variables
            pop_size: Population size
            cardinality: Vector with the cardinality of all variables (should be 2 for binary)
            rng: Random number generator (None = create new generator)
            **params: Additional parameters
                num_ones (int): Number of ones in each binary solution (must be in [1, n_vars-1]);
                    with multi-valued variables, the number of non-zero entries

        Returns:
            Population as (pop_size, n_vars) array where each row has exactly num_ones ones

        Raises:
            ValueError: If num_ones is not provided or is out of valid range
        """
        if rng is None:
            rng = np.random.default_rng()

        if 'num_ones' not in params:
            raise ValueError("num_ones parameter is required for SeedingUnitationConstraint")

        num_ones = params['num_ones']

        # Validate num_ones
        if not (0 <= num_ones <= n_vars):
            raise ValueError(
                f"num_ones must be in [0, {n_vars}], got {num_ones}"
            )

        # Initialize population with zeros
        new_pop = np.zeros((pop_size, n_vars), dtype=int)
        if num_ones == 0:
            return new_pop

        card = np.asarray(cardinality, dtype=int)
        if card.ndim == 0:
            card = np.full(n_vars, int(card), dtype=int)
        elif card.shape != (n_vars,):
            card = np.broadcast_to(card, (n_vars,)).astype(int)
        multivalued = bool(np.any(card > 2))
        if int(np.sum(card >= 2)) < num_ones:
            raise ValueError("fewer variables with a non-zero value than num_ones")
        # For each individual, randomly place num_ones non-zero entries
        for i in range(pop_size):
            # Generate random permutation of variable indices
            perm = rng.permutation(n_vars)
            pos = perm[:num_ones]
            if np.any(card[pos] < 2):
                pos = perm[card[perm] >= 2][:num_ones]
            if not multivalued:
                # Set the selected positions to 1
                new_pop[i, pos] = 1
            else:
                # multi-valued: num_ones non-zero entries, each with a uniform non-zero value
                new_pop[i, pos] = 1 + (rng.random(pos.size) * (card[pos] - 1)).astype(int)

        return new_pop
