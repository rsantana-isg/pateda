"""
Tests for partial sampling (SamplePartialFDA) from discrete EDAs.

Validates that partial sampling:
1. Keeps fixed (non-NaN) positions unchanged.
2. Samples NaN positions from the model.
3. Works with UMDA (independent univariate), Tree-EDA (tree structure),
   MN-FDA / MN-FDAG (Markov-network cliques), and binary / multi-valued variables.
4. Works with a single template (1-D array) and a population of templates (2-D).
5. Handles edge cases: all NaN (equivalent to full sampling), no NaN (all fixed).
"""

import numpy as np
import pytest

from pateda.sampling.partial import SamplePartialFDA
from pateda.learning.umda import LearnUMDA
from pateda.learning.tree import LearnTreeModel
from pateda.learning.mnfda import LearnMNFDA
from pateda.core.models import FactorizedModel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _learn_umda(population, cardinality):
    n_vars = population.shape[1]
    learner = LearnUMDA(alpha=0.01)
    return learner.learn(0, n_vars, cardinality, population, np.zeros(len(population)))


def _learn_tree(population, cardinality):
    n_vars = population.shape[1]
    learner = LearnTreeModel(alpha=0.01, mi_threshold=0.0)
    return learner.learn(0, n_vars, cardinality, population, np.zeros(len(population)))


def _learn_mnfda(population, cardinality):
    n_vars = population.shape[1]
    learner = LearnMNFDA(max_clique_size=2, threshold=0.0, prior=True)
    return learner.learn(0, n_vars, cardinality, population, np.zeros(len(population)))


# ---------------------------------------------------------------------------
# Basic interface tests
# ---------------------------------------------------------------------------

class TestSamplePartialFDAInterface:
    """Tests for the SamplePartialFDA interface."""

    def test_no_template_equivalent_to_full_sampling(self):
        """With aux_pop=None all positions are NaN → produces full samples."""
        rng = np.random.default_rng(0)
        n_vars = 8
        cardinality = np.full(n_vars, 2, dtype=int)
        population = rng.integers(0, 2, (50, n_vars))
        model = _learn_umda(population, cardinality)

        sampler = SamplePartialFDA(n_samples=20)
        result = sampler.sample(n_vars, model, cardinality, aux_pop=None, rng=rng)

        assert result.shape == (20, n_vars)
        assert np.all((result == 0) | (result == 1))

    def test_single_1d_template_shape(self):
        """A single 1-D template is replicated for every sample."""
        rng = np.random.default_rng(1)
        n_vars = 6
        cardinality = np.full(n_vars, 2, dtype=int)
        population = rng.integers(0, 2, (40, n_vars))
        model = _learn_umda(population, cardinality)

        template = np.array([0.0, 1.0, np.nan, 0.0, np.nan, 1.0])
        sampler = SamplePartialFDA(n_samples=15)
        result = sampler.sample(n_vars, model, cardinality, aux_pop=template, rng=rng)

        assert result.shape == (15, n_vars)

    def test_2d_template_shape(self):
        """A 2-D template population is accepted."""
        rng = np.random.default_rng(2)
        n_vars = 6
        n_samples = 10
        cardinality = np.full(n_vars, 2, dtype=int)
        population = rng.integers(0, 2, (40, n_vars))
        model = _learn_umda(population, cardinality)

        templates = np.random.choice([0.0, 1.0, np.nan], size=(n_samples, n_vars))
        sampler = SamplePartialFDA(n_samples=n_samples)
        result = sampler.sample(
            n_vars, model, cardinality, aux_pop=templates, rng=rng
        )

        assert result.shape == (n_samples, n_vars)

    def test_wrong_model_type_raises(self):
        """Non-FactorizedModel raises TypeError."""
        from pateda.core.models import GaussianModel

        sampler = SamplePartialFDA(n_samples=5)
        bad_model = GaussianModel(structure=None, parameters={})
        with pytest.raises(TypeError, match="FactorizedModel"):
            sampler.sample(4, bad_model, np.array([2, 2, 2, 2]))

    def test_1d_template_wrong_length_raises(self):
        """A 1-D template with wrong length raises ValueError."""
        rng = np.random.default_rng(3)
        n_vars = 6
        cardinality = np.full(n_vars, 2, dtype=int)
        population = rng.integers(0, 2, (40, n_vars))
        model = _learn_umda(population, cardinality)

        template = np.array([0.0, 1.0, np.nan])  # too short
        sampler = SamplePartialFDA(n_samples=5)
        with pytest.raises(ValueError):
            sampler.sample(n_vars, model, cardinality, aux_pop=template)

    def test_2d_template_wrong_sample_count_raises(self):
        """A 2-D template with wrong number of rows raises ValueError."""
        rng = np.random.default_rng(4)
        n_vars = 6
        n_samples = 10
        cardinality = np.full(n_vars, 2, dtype=int)
        population = rng.integers(0, 2, (40, n_vars))
        model = _learn_umda(population, cardinality)

        templates = np.full((5, n_vars), np.nan)  # only 5 rows, not 10
        sampler = SamplePartialFDA(n_samples=n_samples)
        with pytest.raises(ValueError, match="n_samples"):
            sampler.sample(n_vars, model, cardinality, aux_pop=templates)


# ---------------------------------------------------------------------------
# Fixed-position preservation tests
# ---------------------------------------------------------------------------

class TestFixedPositionPreservation:
    """Fixed (non-NaN) positions must be unchanged in the output."""

    def test_umda_fixed_positions_unchanged(self):
        """UMDA: non-NaN positions are preserved exactly."""
        rng = np.random.default_rng(10)
        n_vars = 10
        cardinality = np.full(n_vars, 2, dtype=int)
        population = rng.integers(0, 2, (60, n_vars))
        model = _learn_umda(population, cardinality)

        # Fix all even positions to 0, odd positions are NaN
        template = np.array(
            [0.0 if i % 2 == 0 else np.nan for i in range(n_vars)]
        )
        sampler = SamplePartialFDA(n_samples=20)
        result = sampler.sample(n_vars, model, cardinality, aux_pop=template, rng=rng)

        # Even positions must be 0
        assert np.all(result[:, ::2] == 0)

    def test_umda_all_fixed_no_sampling(self):
        """UMDA: if no positions are NaN, output equals the template."""
        rng = np.random.default_rng(11)
        n_vars = 8
        cardinality = np.full(n_vars, 2, dtype=int)
        population = rng.integers(0, 2, (40, n_vars))
        model = _learn_umda(population, cardinality)

        template = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
        sampler = SamplePartialFDA(n_samples=5)
        result = sampler.sample(n_vars, model, cardinality, aux_pop=template, rng=rng)

        expected = np.tile(template.astype(int), (5, 1))
        np.testing.assert_array_equal(result, expected)

    def test_tree_fixed_positions_unchanged(self):
        """Tree-EDA: non-NaN positions are preserved exactly."""
        rng = np.random.default_rng(12)
        n_vars = 8
        cardinality = np.full(n_vars, 2, dtype=int)
        population = rng.integers(0, 2, (60, n_vars))
        model = _learn_tree(population, cardinality)

        # Fix first half to 1, second half NaN
        template = np.array([1.0] * 4 + [np.nan] * 4)
        sampler = SamplePartialFDA(n_samples=20)
        result = sampler.sample(n_vars, model, cardinality, aux_pop=template, rng=rng)

        assert np.all(result[:, :4] == 1)

    def test_mnfda_fixed_positions_unchanged(self):
        """MN-FDA: non-NaN positions are preserved exactly."""
        rng = np.random.default_rng(13)
        n_vars = 8
        cardinality = np.full(n_vars, 2, dtype=int)
        population = rng.integers(0, 2, (60, n_vars))
        model = _learn_mnfda(population, cardinality)

        template = np.array([0.0, np.nan, 0.0, np.nan, 1.0, np.nan, 1.0, np.nan])
        sampler = SamplePartialFDA(n_samples=20)
        result = sampler.sample(n_vars, model, cardinality, aux_pop=template, rng=rng)

        assert np.all(result[:, 0] == 0)
        assert np.all(result[:, 2] == 0)
        assert np.all(result[:, 4] == 1)
        assert np.all(result[:, 6] == 1)


# ---------------------------------------------------------------------------
# Sampled positions tests
# ---------------------------------------------------------------------------

class TestSampledPositions:
    """NaN positions must be filled with valid values."""

    def test_umda_sampled_positions_valid(self):
        """UMDA: sampled (NaN) positions hold valid integer values in range."""
        rng = np.random.default_rng(20)
        n_vars = 10
        cardinality = np.full(n_vars, 2, dtype=int)
        population = rng.integers(0, 2, (60, n_vars))
        model = _learn_umda(population, cardinality)

        # All positions NaN
        template = np.full(n_vars, np.nan)
        sampler = SamplePartialFDA(n_samples=30)
        result = sampler.sample(n_vars, model, cardinality, aux_pop=template, rng=rng)

        assert np.all((result == 0) | (result == 1))

    def test_tree_sampled_positions_valid(self):
        """Tree-EDA: sampled positions hold valid integers."""
        rng = np.random.default_rng(21)
        n_vars = 8
        cardinality = np.full(n_vars, 2, dtype=int)
        population = rng.integers(0, 2, (60, n_vars))
        model = _learn_tree(population, cardinality)

        template = np.full(n_vars, np.nan)
        sampler = SamplePartialFDA(n_samples=20)
        result = sampler.sample(n_vars, model, cardinality, aux_pop=template, rng=rng)

        assert np.all((result == 0) | (result == 1))

    def test_multivalue_sampled_positions_valid(self):
        """Multi-valued variables: sampled positions are within [0, cardinality-1]."""
        rng = np.random.default_rng(22)
        n_vars = 6
        card_value = 4
        cardinality = np.full(n_vars, card_value, dtype=int)
        population = rng.integers(0, card_value, (60, n_vars))
        model = _learn_umda(population, cardinality)

        # Fix first 3 positions, sample the rest
        template = np.array([0.0, 1.0, 2.0, np.nan, np.nan, np.nan])
        sampler = SamplePartialFDA(n_samples=20)
        result = sampler.sample(n_vars, model, cardinality, aux_pop=template, rng=rng)

        # Fixed positions intact
        assert np.all(result[:, 0] == 0)
        assert np.all(result[:, 1] == 1)
        assert np.all(result[:, 2] == 2)
        # Sampled positions in range
        assert np.all(result[:, 3:] >= 0)
        assert np.all(result[:, 3:] < card_value)


# ---------------------------------------------------------------------------
# Correctness tests: verify sampling respects model distributions
# ---------------------------------------------------------------------------

class TestDistributionCorrectness:
    """Sampled positions should reflect the learned probability distribution."""

    def test_umda_biased_probability(self):
        """
        With a strongly biased UMDA model (p≈1 for value 1), NaN positions
        should predominantly sample value 1.
        """
        rng = np.random.default_rng(30)
        n_vars = 5
        cardinality = np.full(n_vars, 2, dtype=int)

        # Almost all 1s
        population = np.ones((80, n_vars), dtype=int)
        population[:5] = 0  # a few 0s to avoid degenerate distribution

        model = _learn_umda(population, cardinality)

        template = np.full(n_vars, np.nan)
        sampler = SamplePartialFDA(n_samples=200)
        result = sampler.sample(n_vars, model, cardinality, aux_pop=template, rng=rng)

        # With strong bias toward 1, most samples should be 1
        assert np.mean(result) > 0.8

    def test_tree_biased_probability(self):
        """
        With a biased Tree-EDA model, NaN positions reflect the learned conditional
        distributions.
        """
        rng = np.random.default_rng(31)
        n_vars = 6
        cardinality = np.full(n_vars, 2, dtype=int)

        # Strongly biased toward all-zeros
        population = np.zeros((80, n_vars), dtype=int)
        population[:5] = 1

        model = _learn_tree(population, cardinality)

        template = np.full(n_vars, np.nan)
        sampler = SamplePartialFDA(n_samples=200)
        result = sampler.sample(n_vars, model, cardinality, aux_pop=template, rng=rng)

        assert np.mean(result) < 0.2

    def test_partial_sampling_does_not_change_fixed_stats(self):
        """
        When only some positions are NaN, the fixed positions remain exactly as
        given and sampled positions obey the model distribution.
        """
        rng = np.random.default_rng(32)
        n_vars = 8
        cardinality = np.full(n_vars, 2, dtype=int)

        # Model with strong bias toward 1
        population = np.ones((80, n_vars), dtype=int)
        population[:5] = 0
        model = _learn_umda(population, cardinality)

        # Fix first 4 positions to 0 (against the model's bias)
        template = np.array([0.0, 0.0, 0.0, 0.0, np.nan, np.nan, np.nan, np.nan])
        sampler = SamplePartialFDA(n_samples=100)
        result = sampler.sample(n_vars, model, cardinality, aux_pop=template, rng=rng)

        # Fixed positions must all be 0 regardless of model bias
        assert np.all(result[:, :4] == 0)
        # Sampled positions should be mostly 1 (following model)
        assert np.mean(result[:, 4:]) > 0.7


# ---------------------------------------------------------------------------
# Per-sample template tests
# ---------------------------------------------------------------------------

class TestPerSampleTemplates:
    """Each row in a 2-D template array acts as its own template."""

    def test_different_templates_different_fixed_positions(self):
        """
        Different templates in a 2-D aux_pop produce samples with different
        fixed-position patterns.
        """
        rng = np.random.default_rng(40)
        n_vars = 6
        n_samples = 4
        cardinality = np.full(n_vars, 2, dtype=int)
        population = rng.integers(0, 2, (60, n_vars))
        model = _learn_umda(population, cardinality)

        # Each row has a different fixed value at position 0
        templates = np.full((n_samples, n_vars), np.nan)
        templates[0, 0] = 0.0
        templates[1, 0] = 1.0
        templates[2, 0] = 0.0
        templates[3, 0] = 1.0

        sampler = SamplePartialFDA(n_samples=n_samples)
        result = sampler.sample(n_vars, model, cardinality, aux_pop=templates, rng=rng)

        assert result[0, 0] == 0
        assert result[1, 0] == 1
        assert result[2, 0] == 0
        assert result[3, 0] == 1


# ---------------------------------------------------------------------------
# Integration tests: run a short EDA loop using partial sampling
# ---------------------------------------------------------------------------

class TestPartialSamplingInEDALoop:
    """Integration tests combining learning and partial sampling."""

    def test_umda_partial_sampling_loop(self):
        """
        Run a short UMDA optimization where half the variables are fixed per
        generation.  The non-fixed half should still show learning progress.
        """
        rng = np.random.default_rng(50)
        n_vars = 10
        cardinality = np.full(n_vars, 2, dtype=int)
        pop_size = 60

        population = rng.integers(0, 2, (pop_size, n_vars))

        best_fitness_history = []
        sampler = SamplePartialFDA(n_samples=pop_size)

        for _ in range(10):
            fitness = np.sum(population, axis=1)
            best_fitness_history.append(int(np.max(fitness)))

            # Select top 50 %
            idx = np.argsort(-fitness)[: pop_size // 2]
            selected = population[idx]

            model = _learn_umda(selected, cardinality)

            # Fix first half of positions to best individual's values
            best_ind = population[np.argmax(fitness)]
            template = best_ind.astype(float)
            template[n_vars // 2 :] = np.nan  # sample second half

            population = sampler.sample(
                n_vars, model, cardinality, aux_pop=template, rng=rng
            )

        # First half is always fixed to best → should be good
        assert best_fitness_history[-1] >= best_fitness_history[0]

    def test_tree_eda_partial_sampling_preserves_fixed(self):
        """
        In a Tree-EDA loop with partial sampling, fixed positions are always
        kept intact generation after generation.
        """
        rng = np.random.default_rng(51)
        n_vars = 8
        cardinality = np.full(n_vars, 2, dtype=int)
        pop_size = 50

        population = rng.integers(0, 2, (pop_size, n_vars))

        sampler = SamplePartialFDA(n_samples=pop_size)
        fixed_template = np.array([1.0, 0.0] + [np.nan] * (n_vars - 2))

        for _ in range(5):
            fitness = np.sum(population, axis=1)
            idx = np.argsort(-fitness)[: pop_size // 2]
            model = _learn_tree(population[idx], cardinality)
            population = sampler.sample(
                n_vars, model, cardinality, aux_pop=fixed_template, rng=rng
            )

        # Positions 0 and 1 must always be 1 and 0 respectively
        assert np.all(population[:, 0] == 1)
        assert np.all(population[:, 1] == 0)


# ---------------------------------------------------------------------------
# Tests for SampleBlockPartial and SamplePartialJT (Block/Clique Partial Sampling)
# ---------------------------------------------------------------------------

class TestSampleBlockPartialAndJT:
    """Tests for SampleBlockPartial and SamplePartialJT."""

    def test_k1_changes_at_most_one_variable_in_bn(self):
        """When k=1 on a BN, exactly 1 family block is resampled so at most 1 variable changes."""
        from pateda.sampling.partial import SamplePartialJT
        from pateda.learning.bounded_bn import LearnBoundedBN

        rng = np.random.default_rng(42)
        n_vars = 12
        card = np.full(n_vars, 2, dtype=int)
        pop = rng.integers(0, 2, (50, n_vars))
        fit = np.sum(pop, axis=1).astype(float)

        model = LearnBoundedBN(method="k2_pen", k=3).learn(0, n_vars, card, pop, fit)

        sampler = SamplePartialJT(n_samples=20, k=1, selection_ratio=0.5)
        # Pass a single base individual
        base_ind = pop[0:1]
        new_pop = sampler.sample(n_vars, model, card, aux_pop=base_ind, rng=rng)

        assert new_pop.shape == (20, n_vars)
        # Every offspring was produced by modifying exactly 1 variable
        diffs = np.sum(new_pop != base_ind, axis=1)
        assert np.all(diffs <= 1)

    def test_k_modes_accepted(self):
        """Verify integer, float fraction, 'random', and 'half_random' modes."""
        from pateda.sampling.partial import SampleBlockPartial
        from pateda.learning.bounded_bn import LearnBoundedBN

        rng = np.random.default_rng(10)
        n_vars = 16
        card = np.full(n_vars, 2, dtype=int)
        pop = rng.integers(0, 2, (40, n_vars))
        fit = np.sum(pop, axis=1).astype(float)

        model = LearnBoundedBN(method="k2_pen", k=3).learn(0, n_vars, card, pop, fit)

        for k_val in [1, 4, 0.25, "random", "half_random"]:
            sampler = SampleBlockPartial(n_samples=15, k=k_val)
            out = sampler.sample(n_vars, model, card, aux_pop=pop, aux_fitness=fit, rng=rng)
            assert out.shape == (15, n_vars)
            assert np.all((out == 0) | (out == 1))

    def test_decision_tree_partial_sampling(self):
        """Verify partial sampling works seamlessly with decision-tree CPDs."""
        from pateda.sampling.partial import SamplePartialJT
        from pateda.learning.bounded_bn import LearnBoundedBN

        rng = np.random.default_rng(20)
        n_vars = 10
        card = np.full(n_vars, 2, dtype=int)
        pop = rng.integers(0, 2, (50, n_vars))
        fit = np.sum(pop, axis=1).astype(float)

        model = LearnBoundedBN(method="dt", k=3, local_structure="dt").learn(0, n_vars, card, pop, fit)

        sampler = SamplePartialJT(n_samples=25, k=2)
        out = sampler.sample(n_vars, model, card, aux_pop=pop, aux_fitness=fit, rng=rng)
        assert out.shape == (25, n_vars)

    def test_factorized_model_block_partial_sampling(self):
        """Verify SampleBlockPartial operates on FactorizedModel (MN-FDA)."""
        from pateda.sampling.partial import SampleBlockPartial

        rng = np.random.default_rng(30)
        n_vars = 10
        card = np.full(n_vars, 2, dtype=int)
        pop = rng.integers(0, 2, (50, n_vars))
        fit = np.sum(pop, axis=1).astype(float)

        model = _learn_mnfda(pop, card)
        sampler = SampleBlockPartial(n_samples=20, k=1)
        out = sampler.sample(n_vars, model, card, aux_pop=pop, aux_fitness=fit, rng=rng)
        assert out.shape == (20, n_vars)

    def test_end_to_end_jt_eda_with_partial_sampling(self):
        """Verify full EDA run using partial_sampling parameter in JT algorithms."""
        from pateda.algorithms.discrete import JT_EBNA_K2, JT_A1_dt
        from pateda.functions.discrete_binary.toy_functions.onemax import onemax

        # Tabular JT algorithm with k=1 partial sampling
        eda_tab = JT_EBNA_K2(
            n_vars=15,
            cardinality=2,
            fitness_func=onemax,
            pop_size=40,
            n_gen=10,
            k=3,
            partial_sampling=1,
            random_seed=42,
        )
        stats_tab, _ = eda_tab.run(verbose=False)
        assert stats_tab.best_fitness_overall >= 10.0

        # Decision-tree JT algorithm with 'random' partial sampling
        eda_dt = JT_A1_dt(
            n_vars=15,
            cardinality=2,
            fitness_func=onemax,
            pop_size=40,
            n_gen=10,
            k=3,
            partial_sampling="random",
            random_seed=42,
        )
        stats_dt, _ = eda_dt.run(verbose=False)
        assert stats_dt.best_fitness_overall >= 10.0


# ---------------------------------------------------------------------------
# Tests for SampleDifferentCliquePartial
# ---------------------------------------------------------------------------

class TestSampleDifferentCliquePartial:
    """Tests for SampleDifferentCliquePartial."""

    def test_different_clique_guaranteed_bn(self):
        """When forbid_current=True on BN, the resampled individual is strictly different."""
        from pateda.sampling.partial import SampleDifferentCliquePartial
        from pateda.learning.bounded_bn import LearnBoundedBN

        rng = np.random.default_rng(42)
        n_vars = 12
        card = np.full(n_vars, 2, dtype=int)
        pop = rng.integers(0, 2, (50, n_vars))
        fit = np.sum(pop, axis=1).astype(float)

        model = LearnBoundedBN(method="k2_pen", k=3).learn(0, n_vars, card, pop, fit)
        sampler = SampleDifferentCliquePartial(n_samples=50, k=1, forbid_current=True)
        out = sampler.sample(n_vars, model, card, aux_pop=pop, rng=rng)

        assert out.shape == pop.shape
        # Every individual must differ from its base parent by at least 1 variable
        diffs = np.sum(out != pop, axis=1)
        assert np.all(diffs >= 1)

    def test_different_clique_guaranteed_factorized(self):
        """When forbid_current=True on FactorizedModel (MN-FDA), offspring differs from parent."""
        from pateda.sampling.partial import SampleDifferentCliquePartial

        rng = np.random.default_rng(43)
        n_vars = 10
        card = np.full(n_vars, 2, dtype=int)
        pop = rng.integers(0, 2, (40, n_vars))

        model = _learn_mnfda(pop, card)
        sampler = SampleDifferentCliquePartial(n_samples=40, k=1, forbid_current=True)
        out = sampler.sample(n_vars, model, card, aux_pop=pop, rng=rng)

        assert out.shape == pop.shape
        diffs = np.sum(out != pop, axis=1)
        assert np.all(diffs >= 1)

    def test_default_allows_all_clique_configurations(self):
        """By default (forbid_current=False), all configurations can be sampled from model probabilities."""
        from pateda.sampling.partial import SampleDifferentCliquePartial
        from pateda.learning.bounded_bn import LearnBoundedBN

        rng = np.random.default_rng(42)
        n_vars = 12
        card = np.full(n_vars, 2, dtype=int)
        pop = rng.integers(0, 2, (50, n_vars))
        fit = np.sum(pop, axis=1).astype(float)

        model = LearnBoundedBN(method="k2_pen", k=3).learn(0, n_vars, card, pop, fit)
        sampler = SampleDifferentCliquePartial(n_samples=50, k=1)  # forbid_current=False
        out = sampler.sample(n_vars, model, card, aux_pop=pop, rng=rng)

        assert out.shape == pop.shape
        assert np.all((out == 0) | (out == 1))

    def test_different_clique_k_modes(self):
        """Test int, float, random, half_random on BN."""
        from pateda.sampling.partial import SampleDifferentCliquePartial
        from pateda.learning.bounded_bn import LearnBoundedBN

        rng = np.random.default_rng(44)
        n_vars = 12
        card = np.full(n_vars, 2, dtype=int)
        pop = rng.integers(0, 2, (30, n_vars))
        fit = np.sum(pop, axis=1).astype(float)

        model = LearnBoundedBN(method="k2_pen", k=3).learn(0, n_vars, card, pop, fit)

        for k_val in [1, 3, 0.25, "random", "half_random"]:
            sampler = SampleDifferentCliquePartial(n_samples=30, k=k_val, forbid_current=True)
            out = sampler.sample(n_vars, model, card, aux_pop=pop, rng=rng)
            assert out.shape == pop.shape
            diffs = np.sum(out != pop, axis=1)
            assert np.all(diffs >= 1)

    def test_different_clique_multivalued(self):
        """Test with non-binary variables (cardinality=4)."""
        from pateda.sampling.partial import SampleDifferentCliquePartial
        from pateda.learning.bounded_bn import LearnBoundedBN

        rng = np.random.default_rng(45)
        n_vars = 8
        card = np.full(n_vars, 4, dtype=int)
        pop = rng.integers(0, 4, (40, n_vars))
        fit = np.sum(pop, axis=1).astype(float)

        model = LearnBoundedBN(method="k2_pen", k=2).learn(0, n_vars, card, pop, fit)
        sampler = SampleDifferentCliquePartial(n_samples=40, k=2, forbid_current=True)
        out = sampler.sample(n_vars, model, card, aux_pop=pop, rng=rng)

        assert out.shape == pop.shape
        assert np.all((out >= 0) & (out < 4))
        diffs = np.sum(out != pop, axis=1)
        assert np.all(diffs >= 1)

    def test_fallback_when_aux_pop_is_none(self):
        """When aux_pop is None, falls back to full sampling."""
        from pateda.sampling.partial import SampleDifferentCliquePartial
        from pateda.learning.bounded_bn import LearnBoundedBN

        rng = np.random.default_rng(46)
        n_vars = 8
        card = np.full(n_vars, 2, dtype=int)
        pop = rng.integers(0, 2, (40, n_vars))
        fit = np.sum(pop, axis=1).astype(float)

        model = LearnBoundedBN(method="k2_pen", k=2).learn(0, n_vars, card, pop, fit)
        sampler = SampleDifferentCliquePartial(n_samples=15, k=1)
        out = sampler.sample(n_vars, model, card, aux_pop=None, rng=rng)
        assert out.shape == (15, n_vars)
        assert np.all((out == 0) | (out == 1))


# ---------------------------------------------------------------------------
# Tests for ParentOffspringReplacement
# ---------------------------------------------------------------------------

class TestParentOffspringReplacement:
    """Tests for ParentOffspringReplacement (1-to-1 competition)."""

    def test_one_to_one_strict_better_only(self):
        """Offspring replaces parent only when fitness is strictly higher."""
        from pateda.replacement.niching import ParentOffspringReplacement

        old_pop = np.array([
            [0, 0, 0],
            [1, 1, 0],
            [1, 1, 1],
        ])
        old_fit = np.array([0.0, 2.0, 3.0])

        new_pop = np.array([
            [0, 0, 1],  # fit = 1.0 > 0.0 -> REPLACES
            [1, 0, 0],  # fit = 1.0 < 2.0 -> REJECTED
            [1, 1, 1],  # fit = 3.0 == 3.0 -> REJECTED (strict)
        ])
        new_fit = np.array([1.0, 1.0, 3.0])

        repl = ParentOffspringReplacement(allow_equal=False, window_size=1)
        res_pop, res_fit = repl.replace(old_pop, old_fit, new_pop, new_fit)

        expected_pop = np.array([
            [0, 0, 1],  # replaced
            [1, 1, 0],  # kept
            [1, 1, 1],  # kept
        ])
        expected_fit = np.array([1.0, 2.0, 3.0])

        np.testing.assert_array_equal(res_pop, expected_pop)
        np.testing.assert_array_equal(res_fit, expected_fit)

    def test_one_to_one_allow_equal(self):
        """When allow_equal=True, ties are also accepted."""
        from pateda.replacement.niching import ParentOffspringReplacement

        old_pop = np.array([[0, 1], [1, 0]])
        old_fit = np.array([1.0, 1.0])

        new_pop = np.array([[1, 0], [0, 0]])
        new_fit = np.array([1.0, 0.0])

        repl = ParentOffspringReplacement(allow_equal=True, window_size=1)
        res_pop, res_fit = repl.replace(old_pop, old_fit, new_pop, new_fit)

        # First replaces due to equal fitness; second rejected because 0.0 < 1.0
        np.testing.assert_array_equal(res_pop[0], new_pop[0])
        np.testing.assert_array_equal(res_pop[1], old_pop[1])
        np.testing.assert_array_equal(res_fit, [1.0, 1.0])

    def test_restricted_tournament_window(self):
        """When window_size > 1, competes against nearest in window."""
        from pateda.replacement.niching import ParentOffspringReplacement

        rng = np.random.default_rng(123)
        n = 20
        d = 10
        old_pop = rng.integers(0, 2, (n, d))
        old_fit = np.sum(old_pop, axis=1).astype(float)

        new_pop = old_pop.copy()
        new_pop[:, 0] = 1 - new_pop[:, 0]
        new_fit = np.sum(new_pop, axis=1).astype(float)

        repl = ParentOffspringReplacement(window_size=5)
        res_pop, res_fit = repl.replace(old_pop, old_fit, new_pop, new_fit, rng=rng)

        assert res_pop.shape == old_pop.shape
        assert res_fit.shape == old_fit.shape
        assert np.min(res_fit) >= np.min(old_fit)


# ---------------------------------------------------------------------------
# Integration tests: End-to-end EDA with different cliques + 1-to-1 replacement
# ---------------------------------------------------------------------------

class TestDifferentCliquePartialInEDA:
    """Integration test of JT algorithms with different cliques partial sampling."""

    def test_jt_ebna_k2_with_parent_offspring_replacement(self):
        from pateda.algorithms.discrete import JT_EBNA_K2
        from pateda.functions.discrete_binary.toy_functions.onemax import onemax

        eda = JT_EBNA_K2(
            n_vars=15,
            cardinality=2,
            fitness_func=onemax,
            pop_size=40,
            n_gen=10,
            k=3,
            partial_sampling=2,
            different_cliques=True,
            replacement="parent_offspring",
            random_seed=42,
        )
        stats, _ = eda.run(verbose=False)
        assert stats.best_fitness_overall >= 12.0


# ---------------------------------------------------------------------------
# Tests for Entropy-based Clique Selection (Proportional and Inversely Proportional)
# ---------------------------------------------------------------------------

class TestEntropyCliqueSelection:
    """Tests for SampleEntropyCliquePartial and SampleInvEntropyCliquePartial."""

    def test_normalized_entropy_calculation(self):
        """Test that normalized entropy is in [0, 1] across different clique sizes."""
        from pateda.sampling.partial import SampleDifferentCliquePartial

        card = np.array([2, 2, 2, 2])
        cliques = [[0], [0, 1], [0, 1, 2]]
        # Uniform distributions
        p0 = np.array([0.5, 0.5])
        p1 = np.array([0.25, 0.25, 0.25, 0.25])
        p2 = np.array([0.125] * 8)
        probs = [p0, p1, p2]

        p_sel = SampleDifferentCliquePartial._compute_clique_selection_probs(
            cliques, probs, card, mode="entropy"
        )
        assert p_sel is not None
        assert np.isclose(p_sel.sum(), 1.0)
        # All uniform cliques of different sizes have normalized entropy 1.0 -> equal selection probability
        np.testing.assert_allclose(p_sel, [1/3, 1/3, 1/3], atol=1e-3)

    def test_proportional_vs_inverse_entropy_probabilities(self):
        """Test that entropy-proportional favours high entropy and inverse favours low entropy."""
        from pateda.sampling.partial import SampleDifferentCliquePartial

        card = np.array([2, 2])
        cliques = [[0], [1]]
        # Clique 0 is uniform (high entropy: 1.0)
        p0 = np.array([0.5, 0.5])
        # Clique 1 is almost converged (low entropy: ~0.08)
        p1 = np.array([0.99, 0.01])
        probs = [p0, p1]

        p_prop = SampleDifferentCliquePartial._compute_clique_selection_probs(
            cliques, probs, card, mode="entropy"
        )
        p_inv = SampleDifferentCliquePartial._compute_clique_selection_probs(
            cliques, probs, card, mode="inverse_entropy"
        )

        assert p_prop is not None and p_inv is not None
        # Proportional: high-entropy clique 0 has higher probability
        assert p_prop[0] > p_prop[1]
        # Inversely proportional: low-entropy clique 1 has higher probability
        assert p_inv[1] > p_inv[0]

    def test_entropy_variants_sample_shape(self):
        """Verify SampleEntropyCliquePartial and SampleInvEntropyCliquePartial produce valid samples."""
        from pateda.sampling.partial import SampleEntropyCliquePartial, SampleInvEntropyCliquePartial
        from pateda.learning.bounded_bn import LearnBoundedBN

        rng = np.random.default_rng(42)
        n_vars = 12
        card = np.full(n_vars, 2, dtype=int)
        pop = rng.integers(0, 2, (40, n_vars))
        fit = np.sum(pop, axis=1).astype(float)

        model = LearnBoundedBN(method="k2_pen", k=3).learn(0, n_vars, card, pop, fit)

        sampler_ent = SampleEntropyCliquePartial(n_samples=40, k=2)
        out_ent = sampler_ent.sample(n_vars, model, card, aux_pop=pop, rng=rng)
        assert out_ent.shape == (40, n_vars)
        assert np.all((out_ent == 0) | (out_ent == 1))

        sampler_inv = SampleInvEntropyCliquePartial(n_samples=40, k=2)
        out_inv = sampler_inv.sample(n_vars, model, card, aux_pop=pop, rng=rng)
        assert out_inv.shape == (40, n_vars)
        assert np.all((out_inv == 0) | (out_inv == 1))

    def test_jt_eda_with_forbid_current_and_mpc(self):
        """Verify JT EDA works with forbid_current=True and mpc=True under inverse entropy."""
        from pateda.algorithms.discrete import JT_EBNA_K2, JT_A1_dt
        from pateda.functions.discrete_binary.toy_functions.onemax import onemax

        for alg_cls in [JT_EBNA_K2, JT_A1_dt]:
            eda = alg_cls(
                n_vars=15,
                cardinality=2,
                fitness_func=onemax,
                pop_size=30,
                n_gen=5,
                k=3,
                partial_sampling=2,
                clique_selection="inverse_entropy",
                forbid_current=True,
                mpc=True,
                replacement="parent_offspring",
                random_seed=42,
            )
            stats, _ = eda.run(verbose=False)
            assert stats.best_fitness_overall >= 10.0



