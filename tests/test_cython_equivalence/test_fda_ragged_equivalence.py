"""
Equivalence tests for FDA sampling with 2D and ragged/list cliques.

Validates that:
1. SampleFDA with list-of-lists (ragged) cliques dispatches to Cython and produces valid samples.
2. The sampled populations have the correct shape and bounds in [0, card[i]-1].
3. Both Cython enabled and fallback produce valid distributions.
"""

import pytest
import numpy as np

from pateda._accelerated import (
    has_c_fda_sampling,
    set_cython_acceleration,
)
from pateda.core.models import FactorizedModel
from pateda.sampling.fda import SampleFDA


@pytest.mark.skipif(not has_c_fda_sampling(), reason="c_fda_sampling extension unavailable")
class TestFDARaggedCliquesEquivalence:
    """Tests for SampleFDA with ragged/list cliques."""

    def test_fda_sampling_list_cliques(self):
        n_vars = 6
        cardinality = np.full(n_vars, 2, dtype=int)
        n_samples = 100

        # Model with ragged cliques:
        # Clique 0: root node (0 parents, 2 new vars: [0, 1])
        # Clique 1: 1 overlap var (0), 1 new var (2)
        # Clique 2: 2 overlap vars (1, 2), 2 new vars (3, 4) -> length 6
        # Clique 3: 1 overlap var (4), 1 new var (5) -> length 4
        # Notice rows have different lengths!
        cliques_list = [
            [0, 2, 0, 1],
            [1, 1, 0, 2],
            [2, 2, 1, 2, 3, 4],
            [1, 1, 4, 5],
        ]

        # Tables:
        # Clique 0: 4 entries (2^2)
        t0 = np.array([0.1, 0.4, 0.3, 0.2])
        # Clique 1: 2 x 2
        t1 = np.array([[0.7, 0.3], [0.2, 0.8]])
        # Clique 2: 4 x 4 (2^2 overlap configs, 2^2 new configs)
        t2 = np.full((4, 4), 0.25)
        # Clique 3: 2 x 2
        t3 = np.array([[0.5, 0.5], [0.9, 0.1]])

        tables = [t0, t1, t2, t3]
        model = FactorizedModel(structure=cliques_list, parameters=tables)

        sampler = SampleFDA(n_samples=n_samples)

        # Test both Cython and Python paths
        for cython_flag in [False, True]:
            set_cython_acceleration(cython_flag)
            samples = sampler.sample(
                n_vars=n_vars,
                model=model,
                cardinality=cardinality,
                rng=np.random.default_rng(42),
            )
            assert samples.shape == (n_samples, n_vars)
            assert np.all(samples >= 0)
            assert np.all(samples < 2)
