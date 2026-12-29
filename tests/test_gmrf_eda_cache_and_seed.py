"""Regression tests for GMRFEDA / GaussianNetworkEDA.

* ``run(cache_config=...)`` / ``run(cache_models=True)`` must fill the returned cache
  (the knowledge-extraction tools of User Guide Sec. 9.4 need ``cache.models``).
* The run must be reproducible for a fixed ``random_seed`` (the sampler used to draw from the
  global NumPy generator instead of the algorithm's own).
"""
import warnings

import numpy as np

from pateda import GaussianNetworkEDA
from pateda.core.components import CacheConfig


def _rosenbrock_max(x):
    return -float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def _make(seed=1):
    return GaussianNetworkEDA(n_vars=5, bounds=(-2.0, 2.0), fitness_func=_rosenbrock_max,
                              pop_size=60, n_gen=4, random_seed=seed)


def test_cache_config_populates_cache():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, cache = _make().run(cache_config=CacheConfig(
            cache_models=True, cache_populations=True, cache_fitness=True))
    assert len(cache.models) == 4
    # one entry per generation in which a model was learned
    assert len(cache.populations) == 4 and len(cache.fitness_values) == 4
    assert cache.populations[0].shape == (60, 5)


def test_cache_models_flag_and_default_is_empty():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, with_models = _make().run(cache_models=True)
        _, without = _make().run()
    assert len(with_models.models) == 4
    assert len(without.models) == 0


def test_run_is_reproducible_for_fixed_seed():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, _ = _make(7).run()
        b, _ = _make(7).run()
    assert a.best_fitness_overall == b.best_fitness_overall
    assert np.allclose(a.best_fitness, b.best_fitness)
