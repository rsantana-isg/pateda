"""Roadmap 4.1.7 (covid_vaccine C9) + C10: UnitationRepairing /
SeedingUnitationConstraint speed gate and RNG reproducibility."""
import time

import numpy as np
import pytest

from pateda.algorithms.discrete import CUMDA
from pateda.repairing.unitation_method import UnitationRepairing
from pateda.seeding.seeding_unitation_constraint import SeedingUnitationConstraint

N_VARS, POP, K = 1802, 500, 10
CARD = np.full(N_VARS, 2)


def test_seeding_exact_and_reproducible():
    a = SeedingUnitationConstraint().seed(N_VARS, POP, CARD, rng=np.random.default_rng(3), num_ones=K)
    b = SeedingUnitationConstraint().seed(N_VARS, POP, CARD, rng=np.random.default_rng(3), num_ones=K)
    np.testing.assert_array_equal(a, b)
    assert np.all(a.sum(axis=1) == K)


def test_repair_exact_and_reproducible():
    rng0 = np.random.default_rng(0)
    x = (rng0.random((POP, N_VARS)) < 0.02).astype(int)
    rep = UnitationRepairing.exact_k_ones(K)
    a = rep.repair(x, CARD, rng=np.random.default_rng(5))
    b = rep.repair(x, CARD, rng=np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)
    assert np.all(a.sum(axis=1) == K)


@pytest.mark.slow
def test_speed_gate_per_generation():
    rng = np.random.default_rng(0)
    x = (rng.random((POP, N_VARS)) < 0.02).astype(int)
    rep = UnitationRepairing.exact_k_ones(K)
    rep.repair(x, CARD, rng=rng)  # warm-up
    t = time.perf_counter()
    rep.repair(x, CARD, rng=rng)
    assert time.perf_counter() - t < 0.05
    t = time.perf_counter()
    SeedingUnitationConstraint().seed(N_VARS, POP, CARD, rng=rng, num_ones=K)
    assert time.perf_counter() - t < 0.05


def test_cumda_run_reproducible_all_methods():
    f = lambda x: float(np.sum(x[:10]))
    for method in ("sus", "permuted_sus", "choice"):
        runs = [CUMDA(60, 2, f, n_ones=6, pop_size=30, n_gen=5, random_seed=9,
                      method=method).run()[0] for _ in range(2)]
        assert runs[0].best_fitness == runs[1].best_fitness
        assert runs[0].mean_fitness == runs[1].mean_fitness
