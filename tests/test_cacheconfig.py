"""Tests for CacheConfig correctness and the P12 memory safeguards.

Covers:
* caching works across diverse algorithm families (marginal, Markov/MOA, mixture,
  model-less) and stores the (heterogeneous) model objects without crashing;
* default behaviour is unchanged when no memory limit is set;
* the memory estimate and the degradation policies (sample / skip_models / raise)
  fire correctly under a small artificial limit;
* the runtime model probe caps a-priori-unknown model memory;
* cache_every / max_generations_cached and the statistics no-op warning.
"""
import warnings

import numpy as np
import pytest

from pateda import UMDA, MOA, MTED, ModelLessEDA
from pateda.core.components import CacheConfig, _deep_sizeof


def onemax(x):
    return float(np.sum(x))


def _alg(cls, n=15, pop=50, n_gen=5):
    return cls(n_vars=n, cardinality=2, fitness_func=onemax, pop_size=pop,
               n_gen=n_gen, random_seed=1)


# --------------------------------------------------------------------------- #
# Generality: cache across diverse families (heterogeneous model objects).
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cls,expected_model_type", [
    (UMDA, "FactorizedModel"),
    (MOA, "MarkovNetworkModel"),
    (MTED, "MixtureModel"),
    (ModelLessEDA, "ndarray"),      # model-less: the "model" is a population ndarray
])
def test_caching_across_families(cls, expected_model_type):
    alg = _alg(cls, n_gen=4)
    stats, cache = alg.run(
        cache_config=CacheConfig(cache_populations=True, cache_fitness=True,
                                 cache_models=True, cache_selections=True),
        verbose=False)
    assert len(cache.populations) == len(cache.models) == 5   # gen 0..4
    assert len(cache.fitness_values) == 5
    assert {type(m).__name__ for m in cache.models} == {expected_model_type}
    # cached arrays are independent copies of the live state
    assert all(isinstance(p, np.ndarray) for p in cache.populations)


# --------------------------------------------------------------------------- #
# Default behaviour unchanged (no limit -> every generation, no warnings).
# --------------------------------------------------------------------------- #
def test_default_behaviour_unchanged_and_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error")   # any warning fails the test
        alg = _alg(UMDA, n_gen=6)
        stats, cache = alg.run(
            cache_config=CacheConfig(cache_populations=True, cache_models=True),
            verbose=False)
    assert len(cache.populations) == 7          # gen 0..6, every generation
    assert len(cache.models) == 7


def test_prepare_is_identity_without_limit_and_does_not_mutate():
    cc = CacheConfig(cache_populations=True)          # no memory_limit_mb
    out = cc.prepare(100, 200, 50)
    assert out is cc                                   # identity, no copy/degrade


# --------------------------------------------------------------------------- #
# Memory estimation.
# --------------------------------------------------------------------------- #
def test_estimated_bytes_arrays():
    cc = CacheConfig(cache_populations=True, cache_fitness=True)
    est = cc.estimated_bytes(n_vars=10, pop_size=100, n_gen=20,
                             n_objectives=1, genotype_itemsize=8)
    assert est["per_field"]["populations"] == 20 * 100 * 10 * 8
    assert est["per_field"]["fitness"] == 20 * 100 * 1 * 8
    assert est["total"] == 20 * 100 * 10 * 8 + 20 * 100 * 1 * 8
    assert est["model_unknown"] is False


def test_estimated_bytes_models_unknown():
    cc = CacheConfig(cache_models=True)
    est = cc.estimated_bytes(10, 100, 20)
    assert est["per_field"]["models"] is None
    assert est["model_unknown"] is True


def test_effective_generations():
    assert CacheConfig().effective_generations(50) == 50
    assert CacheConfig(cache_every=5).effective_generations(50) == 10
    assert CacheConfig(max_generations_cached=3).effective_generations(50) == 3


# --------------------------------------------------------------------------- #
# Degradation policies under a small artificial limit.
# --------------------------------------------------------------------------- #
def test_sample_degradation_raises_cache_every():
    with pytest.warns(UserWarning, match="degrading"):
        alg = UMDA(n_vars=100, cardinality=2, fitness_func=onemax, pop_size=200,
                   n_gen=50, random_seed=1)
        _, cache = alg.run(cache_config=CacheConfig(
            cache_populations=True, memory_limit_mb=0.5, on_exceed="sample"),
            verbose=False)
    assert 0 < len(cache.populations) < 51        # fewer than every-generation


def test_skip_models_disables_model_cache():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alg = UMDA(n_vars=100, cardinality=2, fitness_func=onemax, pop_size=200,
                   n_gen=50, random_seed=1)
        _, cache = alg.run(cache_config=CacheConfig(
            cache_populations=True, cache_models=True, memory_limit_mb=0.5,
            on_exceed="skip_models"), verbose=False)
    assert len(cache.models) == 0
    assert len(cache.populations) > 0


def test_raise_policy():
    alg = UMDA(n_vars=100, cardinality=2, fitness_func=onemax, pop_size=200,
               n_gen=50, random_seed=1)
    with pytest.raises(MemoryError):
        alg.run(cache_config=CacheConfig(
            cache_populations=True, memory_limit_mb=0.1, on_exceed="raise"),
            verbose=False)


def test_runtime_model_probe_caps_unknown_models():
    # Arrays are tiny (under the limit) so the a-priori estimate passes; the model
    # is only sized at runtime and the probe must skip it under the tiny limit.
    with pytest.warns(UserWarning, match="caching models would use"):
        from pateda import EBNA_K2
        alg = EBNA_K2(n_vars=20, cardinality=2, fitness_func=onemax, pop_size=60,
                      n_gen=6, random_seed=1)
        _, cache = alg.run(cache_config=CacheConfig(
            cache_models=True, memory_limit_mb=0.001, on_exceed="skip_models"),
            verbose=False)
    assert len(cache.models) == 0


# --------------------------------------------------------------------------- #
# cache_every / max_generations_cached as direct user levers (no limit).
# --------------------------------------------------------------------------- #
def test_cache_every_direct():
    alg = _alg(UMDA, n_gen=10)
    _, cache = alg.run(cache_config=CacheConfig(cache_populations=True,
                                                cache_every=3), verbose=False)
    # gens 0,3,6,9 of 0..10 -> 4 snapshots
    assert len(cache.populations) == 4


def test_max_generations_cached_direct():
    alg = _alg(UMDA, n_gen=20)
    _, cache = alg.run(cache_config=CacheConfig(cache_populations=True,
                                                max_generations_cached=5),
                       verbose=False)
    assert len(cache.populations) == 5


# --------------------------------------------------------------------------- #
# Silent-failure fix: statistics requested but no statistics component.
# --------------------------------------------------------------------------- #
def test_statistics_noop_warning():
    with pytest.warns(UserWarning, match="no statistics component"):
        alg = _alg(UMDA, n_gen=3)
        alg.run(cache_config=CacheConfig(cache_statistics=True), verbose=False)


# --------------------------------------------------------------------------- #
# Validation and helpers.
# --------------------------------------------------------------------------- #
def test_config_validation():
    with pytest.raises(ValueError):
        CacheConfig(cache_every=0)
    with pytest.raises(ValueError):
        CacheConfig(on_exceed="nonsense")


def test_deep_sizeof():
    assert _deep_sizeof(np.zeros((10, 10), dtype=np.float64)) == 800
    assert _deep_sizeof({"a": np.ones(5), "b": [1, 2, 3]}) > 0

    class M:
        def __init__(self):
            self.structure = np.zeros((4, 4))
            self.parameters = {"x": np.ones(8)}
    assert _deep_sizeof(M()) >= 4 * 4 * 8 + 8 * 8


def test_from_list_roundtrip_unaffected():
    cc = CacheConfig.from_list([1, 0, 1, 0, 1])
    assert cc.to_list() == [1, 0, 1, 0, 1]
    assert cc.memory_limit_mb is None and cc.cache_every == 1
