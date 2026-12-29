"""
Statistical and operational equivalence tests for Phase 2 accelerated sampling kernels:
- Factorized Distribution Algorithm (FDA) sampling (c_fda_sampling)
- Markov Network / MOA Gibbs sampling (c_gibbs)
"""
import pytest
import numpy as np
from scipy.stats import ks_2samp

from pateda._accelerated import (
    has_c_fda_sampling,
    has_c_gibbs,
    set_cython_acceleration,
)
from pateda.core.models import FactorizedModel, MarkovNetworkModel
from pateda.sampling.fda import SampleFDA
from pateda.sampling.gibbs import SampleGibbs
from pateda.learning.fda import LearnFDA
from pateda.learning.moa import LearnMOA


@pytest.mark.skipif(not has_c_fda_sampling(), reason="c_fda_sampling not compiled")
class TestFDASamplingEquivalence:
    """Test equivalence and validity of accelerated FDA sampling."""

    def test_fda_sampling_shape_and_bounds(self):
        """Verify output shapes and that all sampled values are within valid cardinalities."""
        n_vars = 12
        cardinality = np.array([2, 3, 2, 4, 2, 3, 2, 2, 3, 2, 4, 2], dtype=int)
        pop_size = 300
        rng = np.random.default_rng(123)
        init_pop = np.column_stack([
            rng.integers(0, cardinality[i], size=pop_size) for i in range(n_vars)
        ])

        learner = LearnFDA()
        model = learner.learn(0, n_vars, cardinality, init_pop, None)

        sampler = SampleFDA(n_samples=250)

        # 1. With Cython acceleration
        set_cython_acceleration(True)
        samples_cy = sampler.sample(n_vars, model, cardinality, rng=rng)

        assert samples_cy.shape == (250, n_vars)
        assert not np.any(samples_cy == -1)
        for i in range(n_vars):
            assert np.all(samples_cy[:, i] >= 0)
            assert np.all(samples_cy[:, i] < cardinality[i])

        # 2. With Pure-Python fallback
        set_cython_acceleration(False)
        samples_py = sampler.sample(n_vars, model, cardinality, rng=rng)

        assert samples_py.shape == (250, n_vars)
        assert not np.any(samples_py == -1)
        for i in range(n_vars):
            assert np.all(samples_py[:, i] >= 0)
            assert np.all(samples_py[:, i] < cardinality[i])

        set_cython_acceleration(True)

    def test_fda_sampling_statistical_distribution(self):
        """
        Verify that Cython FDA sampler draws from the same distribution as Python sampler
        using a two-sample Kolmogorov-Smirnov test on marginals.
        """
        n_vars = 6
        cardinality = np.array([2, 3, 2, 3, 2, 2], dtype=int)
        pop_size = 800
        rng = np.random.default_rng(456)
        train_pop = np.column_stack([
            rng.integers(0, cardinality[i], size=pop_size) for i in range(n_vars)
        ])

        learner = LearnFDA()
        model = learner.learn(0, n_vars, cardinality, train_pop, None)

        n_draws = 4000
        sampler = SampleFDA(n_samples=n_draws)

        # Sample pure Python
        set_cython_acceleration(False)
        samples_py = sampler.sample(n_vars, model, cardinality, rng=np.random.default_rng(1001))

        # Sample Cython
        set_cython_acceleration(True)
        samples_cy = sampler.sample(n_vars, model, cardinality, rng=np.random.default_rng(1002))

        # Check marginal distributions match via KS test
        for var in range(n_vars):
            stat, p_val = ks_2samp(samples_py[:, var], samples_cy[:, var])
            assert p_val > 0.005, f"KS test rejected equality on var {var} (stat={stat:.4f}, p={p_val:.4e})"


@pytest.mark.skipif(not has_c_gibbs(), reason="c_gibbs not compiled")
class TestGibbsSamplingEquivalence:
    """Test equivalence and validity of accelerated Markov Network Gibbs sampling."""

    def test_gibbs_sampling_moa_shape_and_bounds(self):
        """Verify output shapes and validity across cardinalities."""
        n_vars = 8
        cardinality = np.array([2, 3, 2, 4, 2, 3, 2, 2], dtype=int)
        pop_size = 200
        rng = np.random.default_rng(789)
        train_pop = np.column_stack([
            rng.integers(0, cardinality[i], size=pop_size) for i in range(n_vars)
        ])

        learner = LearnMOA()
        model = learner.learn(0, n_vars, cardinality, train_pop, None)

        sampler = SampleGibbs(n_samples=150, n_iterations=30)

        # Cython sampling
        set_cython_acceleration(True)
        samples_cy = sampler.sample(n_vars, model, cardinality, rng=rng)

        assert samples_cy.shape == (150, n_vars)
        for i in range(n_vars):
            assert np.all(samples_cy[:, i] >= 0)
            assert np.all(samples_cy[:, i] < cardinality[i])

        # Python sampling fallback
        set_cython_acceleration(False)
        samples_py = sampler.sample(n_vars, model, cardinality, rng=rng)

        assert samples_py.shape == (150, n_vars)
        for i in range(n_vars):
            assert np.all(samples_py[:, i] >= 0)
            assert np.all(samples_py[:, i] < cardinality[i])

        set_cython_acceleration(True)

    def test_gibbs_sampling_modes(self):
        """Verify sequential, random order, and chromatic Gibbs modes in Cython."""
        n_vars = 6
        cardinality = np.array([2, 2, 2, 2, 2, 2], dtype=int)
        pop_size = 300
        rng = np.random.default_rng(999)
        train_pop = rng.integers(0, 2, size=(pop_size, n_vars))

        learner = LearnMOA()
        model = learner.learn(0, n_vars, cardinality, train_pop, None)

        # 1. Random order (default)
        sampler_rand = SampleGibbs(n_samples=100, n_iterations=20, random_order=True)
        out_rand = sampler_rand.sample(n_vars, model, cardinality, rng=rng)
        assert out_rand.shape == (100, n_vars)

        # 2. Sequential order
        sampler_seq = SampleGibbs(n_samples=100, n_iterations=20, random_order=False)
        out_seq = sampler_seq.sample(n_vars, model, cardinality, rng=rng)
        assert out_seq.shape == (100, n_vars)

        # 3. Chromatic order
        sampler_chrom = SampleGibbs(n_samples=100, n_iterations=20, chromatic=True)
        out_chrom = sampler_chrom.sample(n_vars, model, cardinality, rng=rng)
        assert out_chrom.shape == (100, n_vars)

        # 4. Temperature != 1.0
        sampler_temp = SampleGibbs(n_samples=100, n_iterations=20, temperature=1.5)
        out_temp = sampler_temp.sample(n_vars, model, cardinality, rng=rng)
        assert out_temp.shape == (100, n_vars)

    def test_gibbs_sampling_statistical_distribution(self):
        """Verify stationary distribution fidelity between Python and Cython Gibbs."""
        n_vars = 5
        cardinality = np.array([2, 2, 2, 2, 2], dtype=int)
        pop_size = 500
        rng = np.random.default_rng(333)
        train_pop = rng.integers(0, 2, size=(pop_size, n_vars))

        learner = LearnMOA()
        model = learner.learn(0, n_vars, cardinality, train_pop, None)

        n_samples = 3000
        sampler = SampleGibbs(n_samples=n_samples, n_iterations=50)

        set_cython_acceleration(False)
        samples_py = sampler.sample(n_vars, model, cardinality, rng=np.random.default_rng(1234))

        set_cython_acceleration(True)
        samples_cy = sampler.sample(n_vars, model, cardinality, rng=np.random.default_rng(5678))

        for var in range(n_vars):
            stat, p_val = ks_2samp(samples_py[:, var], samples_cy[:, var])
            assert p_val > 0.005, f"Gibbs KS rejected equality on var {var} (stat={stat:.4f}, p={p_val:.4e})"
