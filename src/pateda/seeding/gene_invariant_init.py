"""
Gene-Invariant Population Initialization (GeneInvariantInit / PCInit).

Gene-invariant seeding generates an initial population whose column-wise (per-variable)
allele counts match a target distribution EXACTLY (not just in expectation).

For binary variables with target p = 0.5 (or uniform), this corresponds to
Probabilistically Complete (PC) sampling (Bouter, Thierens & Bosman, GECCO 2025):
exact equal counts of 0s and 1s per column (e.g. 50 zeros and 50 ones for pop_size = 100).

For arbitrary discrete / multi-valued variables, target integer counts per allele are
computed using the Largest Remainder Method (Hare-Niemeyer quota allocation) from target
probabilities (or uniform 1/K_i if omitted), ensuring exact column-wise allele counts.

References
----------
- J. Culberson (1992). "Genetic Invariance: A New Paradigm for Genetic Algorithm Design."
  Technical Report TR 92-02, University of Alberta.
- A. Bouter, D. Thierens, and P. A. N. Bosman (2025). "The Pitfalls and Potentials of
  Adding Gene-invariance to Optimal Mixing." GECCO Companion, Section 3.
"""

from typing import Any, List, Optional, Sequence, Union
import numpy as np

from pateda.core.components import SeedingMethod


def compute_exact_allele_counts(
    pop_size: int,
    cardinality_i: int,
    prob_dist: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute exact integer allele counts for a variable summing to pop_size
    using the Largest Remainder Method (Hare-Niemeyer).

    Args:
        pop_size: Population size (total sum of counts).
        cardinality_i: Variable cardinality K_i.
        prob_dist: Target probability vector of length K_i (None = uniform 1/K_i).

    Returns:
        1D integer array of shape (K_i,) containing exact counts for each allele.
    """
    if prob_dist is None:
        prob_dist = np.full(cardinality_i, 1.0 / cardinality_i)
    else:
        prob_dist = np.asarray(prob_dist, dtype=float)
        prob_dist = prob_dist / np.sum(prob_dist)

    exact_shares = pop_size * prob_dist
    integer_counts = np.floor(exact_shares).astype(int)
    remainders = exact_shares - integer_counts

    missing = pop_size - int(np.sum(integer_counts))

    if missing > 0:
        # Distribute remaining slots to largest remainders
        largest_indices = np.argsort(-remainders)[:missing]
        integer_counts[largest_indices] += 1

    return integer_counts


class GeneInvariantInit(SeedingMethod):
    """
    Generate an initial population with exact column-wise allele counts.

    Ensures that for each variable i, the multiset/counts of alleles across the
    population match the target distribution exactly.

    Attributes:
        probs: Optional per-variable target probability distributions.
        target_counts: Optional explicit per-variable integer count matrix/list.
    """

    def __init__(
        self,
        probs: Optional[Union[Sequence[np.ndarray], np.ndarray]] = None,
        target_counts: Optional[Union[Sequence[np.ndarray], np.ndarray]] = None,
    ):
        """
        Args:
            probs: Per-variable probability distributions (list of 1D arrays or 2D array).
            target_counts: Per-variable explicit integer count arrays.
        """
        self.probs = probs
        self.target_counts = target_counts

    def get_exact_counts(
        self,
        pop_size: int,
        n_vars: int,
        cardinality: np.ndarray,
        params_probs: Optional[Any] = None,
    ) -> List[np.ndarray]:
        """
        Get exact integer counts per variable.

        Returns:
            List of 1D integer arrays of length n_vars, where element i has length cardinality[i].
        """
        cardinality = np.asarray(cardinality, dtype=int)
        counts_list: List[np.ndarray] = []

        if self.target_counts is not None:
            for i in range(n_vars):
                c_i = np.asarray(self.target_counts[i], dtype=int)
                if np.sum(c_i) != pop_size:
                    raise ValueError(
                        f"Target counts for variable {i} sum to {np.sum(c_i)}, expected pop_size {pop_size}"
                    )
                counts_list.append(c_i)
            return counts_list

        probs = params_probs if params_probs is not None else self.probs

        for i in range(n_vars):
            r_i = int(cardinality[i])
            p_i = probs[i] if probs is not None else None
            counts_i = compute_exact_allele_counts(pop_size, r_i, p_i)
            counts_list.append(counts_i)

        return counts_list

    def seed(
        self,
        n_vars: int,
        pop_size: int,
        cardinality: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> np.ndarray:
        """
        Generate a gene-invariant initial population.

        Args:
            n_vars: Number of variables.
            pop_size: Population size.
            cardinality: 1D array of variable cardinalities.
            rng: Random number generator (None = default_rng).
            **params: Additional parameters (e.g., probs).

        Returns:
            Integer array of shape (pop_size, n_vars) with exact column counts.
        """
        if rng is None:
            rng = np.random.default_rng()

        cardinality = np.asarray(cardinality, dtype=int)
        if cardinality.ndim != 1:
            raise ValueError("GeneInvariantInit requires a 1D discrete cardinality array")

        counts_list = self.get_exact_counts(
            pop_size, n_vars, cardinality, params_probs=params.get("probs", None)
        )

        population = np.empty((pop_size, n_vars), dtype=int)

        for i in range(n_vars):
            counts_i = counts_list[i]
            column_vals = []
            for val, cnt in enumerate(counts_i):
                column_vals.extend([val] * cnt)

            col_arr = np.array(column_vals, dtype=int)
            rng.shuffle(col_arr)
            population[:, i] = col_arr

        return population


# Aliases for convenience
PCInit = GeneInvariantInit
ProbabilisticallyCompleteInit = GeneInvariantInit
