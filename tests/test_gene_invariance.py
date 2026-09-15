"""
Unit tests for Gene Invariance in pateda.

Verifies:
1. GeneInvariantInit creates initial populations with exact column-wise allele counts for binary and multi-valued discrete variables.
2. SampleGeneInvariant preserves column-wise allele counts generation-to-generation during EDA sampling and multi-generation runs.
"""

import pytest
import numpy as np

from pateda.core.eda import EDA
from pateda.core.components import EDAComponents, CacheConfig
from pateda.seeding.gene_invariant_init import (
    GeneInvariantInit,
    compute_exact_allele_counts,
)
from pateda.sampling.gene_invariant_sampling import SampleGeneInvariant
from pateda.sampling.fda import SampleFDA
from pateda.learning.umda import LearnUMDA
from pateda.selection.truncation import TruncationSelection
from pateda.stop_conditions.max_generations import MaxGenerations
from pateda.functions.discrete_binary.toy_functions.onemax import onemax


class TestGeneInvariantInit:
    """Test GeneInvariantInit seeding method."""

    def test_binary_even_pop_size(self):
        pop_size = 100
        n_vars = 15
        cardinality = np.full(n_vars, 2)
        seeder = GeneInvariantInit()
        rng = np.random.default_rng(42)

        pop = seeder.seed(n_vars, pop_size, cardinality, rng=rng)

        assert pop.shape == (pop_size, n_vars)
        for col in range(n_vars):
            counts = np.bincount(pop[:, col], minlength=2)
            assert counts[0] == 50
            assert counts[1] == 50

    def test_binary_odd_pop_size(self):
        pop_size = 101
        n_vars = 10
        cardinality = np.full(n_vars, 2)
        seeder = GeneInvariantInit()
        rng = np.random.default_rng(42)

        pop = seeder.seed(n_vars, pop_size, cardinality, rng=rng)

        assert pop.shape == (pop_size, n_vars)
        for col in range(n_vars):
            counts = np.bincount(pop[:, col], minlength=2)
            assert np.sum(counts) == 101
            assert counts[0] in (50, 51)
            assert counts[1] in (50, 51)

    def test_multivalued_discrete(self):
        pop_size = 100
        n_vars = 8
        cardinality = np.array([3, 4, 5, 2, 4, 3, 5, 2])
        seeder = GeneInvariantInit()
        rng = np.random.default_rng(42)

        pop = seeder.seed(n_vars, pop_size, cardinality, rng=rng)

        assert pop.shape == (pop_size, n_vars)
        for col in range(n_vars):
            k_i = cardinality[col]
            counts = np.bincount(pop[:, col], minlength=k_i)
            assert np.sum(counts) == pop_size
            expected_counts = compute_exact_allele_counts(pop_size, k_i)
            assert np.array_equal(counts, expected_counts)

    def test_custom_probabilities(self):
        pop_size = 100
        n_vars = 3
        cardinality = np.array([2, 3, 4])
        probs = [
            np.array([0.7, 0.3]),
            np.array([0.5, 0.3, 0.2]),
            np.array([0.25, 0.25, 0.25, 0.25]),
        ]
        seeder = GeneInvariantInit(probs=probs)
        rng = np.random.default_rng(42)

        pop = seeder.seed(n_vars, pop_size, cardinality, rng=rng)

        counts0 = np.bincount(pop[:, 0], minlength=2)
        assert counts0[0] == 70 and counts0[1] == 30

        counts1 = np.bincount(pop[:, 1], minlength=3)
        assert counts1[0] == 50 and counts1[1] == 30 and counts1[2] == 20

        counts2 = np.bincount(pop[:, 2], minlength=4)
        assert np.all(counts2 == 25)


class TestSampleGeneInvariant:
    """Test SampleGeneInvariant sampling method."""

    def test_single_sampling_step_preserves_counts(self):
        pop_size = 80
        n_vars = 10
        cardinality = np.full(n_vars, 2)
        rng = np.random.default_rng(42)

        seeder = GeneInvariantInit()
        p0 = seeder.seed(n_vars, pop_size, cardinality, rng=rng)

        # Record initial counts
        initial_counts = [np.bincount(p0[:, i], minlength=2) for i in range(n_vars)]
        fitness0 = np.sum(p0, axis=1, keepdims=True).astype(float)

        # Learn model from p0
        learner = LearnUMDA()
        model = learner.learn(0, n_vars, cardinality, p0, fitness0, rng=rng)

        # Sample using SampleGeneInvariant
        base_sampler = SampleFDA(n_samples=pop_size)
        gi_sampler = SampleGeneInvariant(base_sampler=base_sampler, reference_pop=p0)

        p_sampled = gi_sampler.sample(n_vars, model, cardinality, aux_pop=p0, rng=rng)

        assert p_sampled.shape == (pop_size, n_vars)
        for i in range(n_vars):
            sampled_counts = np.bincount(p_sampled[:, i], minlength=2)
            assert np.array_equal(sampled_counts, initial_counts[i])

    def test_eda_multigenerational_gene_invariance(self):
        pop_size = 100
        n_vars = 12
        cardinality = np.full(n_vars, 2)

        components = EDAComponents(
            seeding=GeneInvariantInit(),
            learning=LearnUMDA(),
            sampling=SampleGeneInvariant(base_sampler=SampleFDA(n_samples=pop_size)),
            selection=TruncationSelection(ratio=0.3),
            replacement=None,  # Generational replacement (full replacement by sampled pop)
            stop_condition=MaxGenerations(max_gen=5),
        )

        eda = EDA(
            pop_size=pop_size,
            n_vars=n_vars,
            fitness_func=onemax,
            cardinality=cardinality,
            components=components,
            random_seed=42,
        )

        cache_cfg = CacheConfig(cache_populations=True)
        stats, cache = eda.run(cache_config=cache_cfg, verbose=False)

        # Retrieve population history from cache
        pops_history = cache.populations
        assert len(pops_history) >= 5

        # Verify that for EVERY generation t=0..T, EVERY column has EXACTLY 50 0s and 50 1s!
        for gen, pop in enumerate(pops_history):
            for col in range(n_vars):
                counts = np.bincount(pop[:, col], minlength=2)
                assert counts[0] == 50, f"Gen {gen} col {col} 0-count is {counts[0]}, expected 50"
                assert counts[1] == 50, f"Gen {gen} col {col} 1-count is {counts[1]}, expected 50"
