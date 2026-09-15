"""
Gene-Invariant Sampling (SampleGeneInvariant / GeneInvariantSampling).

Implements a gene-invariant sampling method component for EDAs.
Gene-invariant sampling generation-to-generation ensures that the total genetic material
(exact per-variable column allele counts) is preserved across generations, counteracting
diversity loss while maintaining search bias from the learned probability model.

Mechanism (Rank-Preserving Frequency Repair / Permutation Sampling):
---------------------------------------------------------------------
1. Use an underlying base sampler (e.g. SampleFDA, SampleUMDA, SampleTreeEDA, etc.) to
   draw a raw candidate population S_raw from the learned model.
2. For each variable i:
   a. Retrieve or infer the exact target allele counts (c_{i,0}, c_{i,1}, ...) to preserve.
   b. Rank the sampled values S_raw[:, i] (with small random jitter for unbiased tie-breaking).
   c. Re-assign the exact target allele multiset to column i according to the rank order.

This guarantees:
- 100% exact conservation of column-wise allele counts generation-to-generation.
- Strict alignment with the probabilistic model's sampled preferences (higher-ranked
  sampled values receive preferred alleles).

References
----------
- J. Culberson (1992). "Genetic Invariance: A New Paradigm for Genetic Algorithm Design."
  Technical Report TR 92-02, University of Alberta.
- A. Bouter, D. Thierens, and P. A. N. Bosman (2025). "The Pitfalls and Potentials of
  Adding Gene-invariance to Optimal Mixing." GECCO Companion, Section 3.
"""

from typing import Any, List, Optional, Sequence, Union
import numpy as np

from pateda.core.components import SamplingMethod
from pateda.core.models import Model
from pateda.seeding.gene_invariant_init import compute_exact_allele_counts


class SampleGeneInvariant(SamplingMethod):
    """
    Gene-Invariant Sampling wrapper for EDAs.

    Wraps a base sampling method and applies rank-preserving column permutation to
    enforce exact column-wise allele counts generation-to-generation.

    Attributes:
        base_sampler: Base SamplingMethod instance (e.g. SampleFDA(n_samples)).
        target_counts: Optional explicit list of 1D count arrays per variable.
        reference_pop: Optional reference population matrix to extract target counts from.
    """

    def __init__(
        self,
        base_sampler: SamplingMethod,
        target_counts: Optional[Union[Sequence[np.ndarray], np.ndarray]] = None,
        reference_pop: Optional[np.ndarray] = None,
    ):
        """
        Args:
            base_sampler: Underlying base sampler (e.g. SampleFDA(n_samples)).
            target_counts: Per-variable exact count vectors (optional).
            reference_pop: Population matrix to extract initial counts from (optional).
        """
        self.base_sampler = base_sampler
        self.target_counts = target_counts
        self.reference_pop = reference_pop

    def _extract_counts_from_pop(
        self,
        pop: np.ndarray,
        n_vars: int,
        cardinality: np.ndarray,
    ) -> List[np.ndarray]:
        """Extract exact column-wise allele counts from a population matrix."""
        counts = []
        for i in range(n_vars):
            r_i = int(cardinality[i])
            c_i = np.bincount(pop[:, i], minlength=r_i)
            counts.append(c_i)
        return counts

    def get_target_counts(
        self,
        n_samples: int,
        n_vars: int,
        cardinality: np.ndarray,
        params: dict,
        aux_pop: Optional[np.ndarray] = None,
    ) -> List[np.ndarray]:
        """Determine target exact allele counts per variable for sampling."""
        # 1. Explicit params override
        if "target_counts" in params and params["target_counts"] is not None:
            return [np.asarray(c, dtype=int) for c in params["target_counts"]]

        # 2. Instance target_counts
        if self.target_counts is not None:
            return [np.asarray(c, dtype=int) for c in self.target_counts]

        # 3. Explicit reference_pop in params or instance
        ref_pop = params.get("reference_pop", self.reference_pop)
        if ref_pop is not None:
            return self._extract_counts_from_pop(ref_pop, n_vars, cardinality)

        # 4. Fallback to aux_pop if provided and integer
        if aux_pop is not None and not np.issubdtype(aux_pop.dtype, np.floating):
            return self._extract_counts_from_pop(aux_pop, n_vars, cardinality)

        # 5. Default uniform exact counts
        counts = []
        for i in range(n_vars):
            r_i = int(cardinality[i])
            counts.append(compute_exact_allele_counts(n_samples, r_i))
        return counts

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
        Sample population from model and repair column frequencies to match target counts.

        Args:
            n_vars: Number of variables.
            model: Learned EDA model.
            cardinality: Variable cardinalities.
            aux_pop: Auxiliary population (optional).
            aux_fitness: Auxiliary fitness (optional).
            rng: Random number generator.
            **params: Additional parameters.

        Returns:
            Sampled population of shape (n_samples, n_vars) with exact column counts.
        """
        if rng is None:
            rng = np.random.default_rng()

        cardinality = np.asarray(cardinality, dtype=int)

        # 1. Draw raw sampled population from base sampler
        raw_pop = self.base_sampler.sample(
            n_vars, model, cardinality, aux_pop, aux_fitness, rng, **params
        )

        n_samples = raw_pop.shape[0]

        # If reference_pop is not set yet, store raw_pop or initial aux_pop as reference
        if self.reference_pop is None and "reference_pop" not in params:
            if aux_pop is not None and not np.issubdtype(aux_pop.dtype, np.floating):
                self.reference_pop = aux_pop.copy()
            else:
                self.reference_pop = raw_pop.copy()

        # 2. Get exact target counts per variable
        target_counts_list = self.get_target_counts(
            n_samples, n_vars, cardinality, params, aux_pop=aux_pop
        )

        # 3. Perform rank-preserving column permutation
        gene_invariant_pop = np.empty((n_samples, n_vars), dtype=int)

        for i in range(n_vars):
            counts_i = target_counts_list[i]

            # Build sorted reference allele pool
            ref_pool = []
            for val, cnt in enumerate(counts_i):
                ref_pool.extend([val] * cnt)
            ref_pool_arr = np.array(ref_pool, dtype=int)  # length n_samples, sorted

            # Extract raw column and compute ranks with small random tie-breaker
            col_raw = raw_pop[:, i].astype(float)
            jitter = rng.uniform(0.0, 1e-6, size=n_samples)
            ranked_indices = np.argsort(col_raw + jitter)

            # Assign sorted reference alleles to ranked rows
            gene_invariant_pop[ranked_indices, i] = ref_pool_arr

        return gene_invariant_pop


# Aliases
GeneInvariantSampling = SampleGeneInvariant
