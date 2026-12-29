"""SampleCUMDA sampling methods (roadmap 4.1.1): exact unitation, seeded
determinism (C10) and sparse-coverage regression."""
import numpy as np
import pytest

from pateda.core.models import FactorizedModel
from pateda.sampling.cumda import SampleCUMDA


def _model(p):
    return FactorizedModel(
        structure=np.array([[0, 1, i] for i in range(len(p))]),
        parameters=[np.array([1 - q, q]) for q in p],
        metadata={},
    )


@pytest.mark.parametrize("method", ["sus", "permuted_sus", "choice"])
def test_exact_unitation(method):
    rng = np.random.default_rng(0)
    p = rng.random(40)
    p[:3] = 5.0  # concentrated: q_i * n_ones > 1 forces SUS duplicates
    n_ones = 7
    pop = SampleCUMDA(100, n_ones, method=method).sample(
        40, _model(p / p.max()), np.full(40, 2), rng=np.random.default_rng(1))
    assert pop.shape == (100, 40)
    assert np.all(pop.sum(axis=1) == n_ones)


@pytest.mark.parametrize("method", ["sus", "permuted_sus", "choice"])
def test_deterministic_under_seed(method):
    p = np.random.default_rng(3).random(30)
    s = SampleCUMDA(50, 5, method=method)
    a = s.sample(30, _model(p), np.full(30, 2), rng=np.random.default_rng(11))
    b = s.sample(30, _model(p), np.full(30, 2), rng=np.random.default_rng(11))
    np.testing.assert_array_equal(a, b)


def test_invalid_method():
    with pytest.raises(ValueError):
        SampleCUMDA(10, 3, method="nope")


@pytest.mark.parametrize("method", ["sus", "permuted_sus", "choice"])
def test_cumda_range_respects_bounds_with_concentrated_probs(method):
    from pateda.sampling.cumda import SampleCUMDARange

    p = np.array([0.99, 0.99] + [0.01] * 8)
    s = SampleCUMDARange(50, min_ones=4, max_ones=6, method=method)
    pop = s.sample(10, _model(p), np.full(10, 2), rng=np.random.default_rng(4))
    sums = pop.sum(axis=1)
    assert np.all((sums >= 4) & (sums <= 6))


@pytest.mark.slow
@pytest.mark.parametrize("method", ["permuted_sus", "choice"])
def test_sparse_coverage_n1802_k10(method):
    """Flat model, n=1802, k=10: the fraction of variables set at least once
    must reach >= 0.95 (fixed-order SUS reached only 0.64 in covid_vaccine)."""
    n, k, N = 1802, 10, 1000
    pop = SampleCUMDA(N, k, method=method).sample(
        n, _model(np.full(n, 0.5)), np.full(n, 2), rng=np.random.default_rng(0))
    assert np.all(pop.sum(axis=1) == k)
    assert (pop.sum(axis=0) > 0).mean() >= 0.95
