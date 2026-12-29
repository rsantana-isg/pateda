"""Tests for LocalSearchArchiveInit (Trap-5 archive of the structure-learning studies)."""
import numpy as np

from pateda.seeding import LocalSearchArchiveInit


def trap5(x):
    u = x.reshape(-1, 5).sum(axis=1)
    return float(np.where(u == 5, 5, 4 - u).sum())


def test_archive_size_cost_and_fitness_cache():
    n, m = 20, 3
    calls = []

    def f(x):
        calls.append(1)
        return trap5(x)

    seeder = LocalSearchArchiveInit()
    pop = seeder.seed(n, 2 * n * m, np.full(n, 2), rng=np.random.default_rng(1), fitness_func=f)
    assert pop.shape == (2 * n * m, n)
    assert len(calls) == 2 * n * m                      # exactly one evaluation per archived row
    assert seeder.n_repetitions == m
    expected = np.array([trap5(r) for r in pop])
    np.testing.assert_allclose(seeder.pop_fitness.ravel(), expected)


def test_trajectory_is_one_flip_chain_and_enriches_attractor():
    n = 50
    seeder = LocalSearchArchiveInit()
    pop = seeder.seed(n, 2 * n, np.full(n, 2), rng=np.random.default_rng(0), fitness_func=trap5)
    traj = pop[: n + 1]                                  # phase 1 of repetition 1
    # every probe differs from the current accepted solution in exactly one bit, so
    # consecutive archived rows differ in <= 2 bits (rejected probe then a new probe)
    diffs = (traj[1:] != traj[:-1]).sum(axis=1)
    assert diffs.max() <= 2
    # local search pulls blocks to 00000 far above the uniform 1/32
    blocks = pop[: n + 1].reshape(-1, n // 5, 5)
    assert (blocks.sum(axis=2) == 0).mean() > 1 / 32


def test_truncation_and_multivalued_variables():
    n = 7
    seeder = LocalSearchArchiveInit(n_random=2)
    card = np.array([2, 3, 4, 2, 3, 4, 2])
    pop = seeder.seed(n, 20, card, rng=np.random.default_rng(2),
                      fitness_func=lambda x: float(x.sum()))
    assert pop.shape == (20, n)
    assert np.all(pop < card)
