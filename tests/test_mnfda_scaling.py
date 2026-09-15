"""Tests for the four MN-FDA scaling methods.

1. AccumBP  — accumulated bivariate probability table
2. AccumMI  — accumulated mutual information matrix
3. Archive  — full model from external archive
4. ArchiveStruct — structure from archive, params from selected pop
"""
import numpy as np
import pytest

from pateda.learning.mnfda_scaling import (
    compute_bivariate_probs,
    mi_from_bivariate_probs,
    LearnMNFDAAccumBP,
    LearnMNFDAAccumMI,
    LearnMNFDAArchive,
    LearnMNFDAArchiveStruct,
)
from pateda.learning.utils.mnfda_fast import compute_mi_matrix_fast
from pateda import (
    MNFDAAccumBP,
    MNFDAAccumMI,
    MNFDAArchive,
    MNFDAArchiveStruct,
)


# ---- helpers ---------------------------------------------------------------

def _deceptive3(x):
    x = np.asarray(x, int)
    t = 0.0
    for i in range(0, (len(x) // 3) * 3, 3):
        u = int(x[i:i+3].sum())
        t += 1.0 if u == 3 else (0.9 - 0.3 * u)
    return float(t)


def _onemax(x):
    return float(np.sum(x))


# ---- bivariate probability helpers -----------------------------------------

def test_bivariate_probs_consistent_with_mi():
    """MI from bivariate probs matches the fast MI computation."""
    rng = np.random.default_rng(42)
    pop = rng.integers(0, 2, size=(200, 12))
    card = np.full(12, 2)
    bp = compute_bivariate_probs(pop, card)
    mi_bp = mi_from_bivariate_probs(bp)
    mi_fast = compute_mi_matrix_fast(pop, card)
    np.testing.assert_allclose(mi_bp, mi_fast, atol=1e-10)


def test_bivariate_probs_weighted():
    """Weighted bivariate probs give different MI than unweighted."""
    rng = np.random.default_rng(7)
    pop = rng.integers(0, 2, size=(200, 10))
    card = np.full(10, 2)
    w = rng.dirichlet(np.ones(200)) * 200
    bp = compute_bivariate_probs(pop, card, w)
    mi_bp = mi_from_bivariate_probs(bp)
    mi_uw = compute_mi_matrix_fast(pop, card)
    assert not np.allclose(mi_bp, mi_uw, atol=1e-5)  # different


# ---- Method 1: AccumBP learner --------------------------------------------

def test_accum_bp_learner_runs():
    """AccumBP learner produces a valid model over 3 generations."""
    rng = np.random.default_rng(1)
    n, N = 15, 100
    card = np.full(n, 2)
    learner = LearnMNFDAAccumBP(ema_alpha=0.8, max_clique_size=4,
                                 random_state=1)
    for gen in range(3):
        pop = rng.integers(0, 2, size=(N, n))
        fit = np.array([_onemax(x) for x in pop])
        model = learner.learn(gen, n, card, pop, fit)
        assert model.structure.shape[0] > 0


def test_accum_bp_accumulates():
    """The accumulated BP tensor changes from gen to gen."""
    rng = np.random.default_rng(2)
    n, N = 12, 80
    card = np.full(n, 2)
    learner = LearnMNFDAAccumBP(ema_alpha=0.7, max_clique_size=3,
                                 random_state=2)
    pop1 = rng.integers(0, 2, size=(N, n))
    fit1 = np.array([_onemax(x) for x in pop1])
    learner.learn(0, n, card, pop1, fit1)
    bp_after_gen0 = learner._bp_global.copy()

    pop2 = rng.integers(0, 2, size=(N, n))
    fit2 = np.array([_onemax(x) for x in pop2])
    learner.learn(1, n, card, pop2, fit2)
    bp_after_gen1 = learner._bp_global.copy()

    assert not np.allclose(bp_after_gen0, bp_after_gen1)


# ---- Method 2: AccumMI learner --------------------------------------------

def test_accum_mi_learner_runs():
    rng = np.random.default_rng(3)
    n, N = 15, 100
    card = np.full(n, 2)
    learner = LearnMNFDAAccumMI(ema_alpha=0.8, max_clique_size=4,
                                 random_state=3)
    for gen in range(3):
        pop = rng.integers(0, 2, size=(N, n))
        fit = np.array([_onemax(x) for x in pop])
        model = learner.learn(gen, n, card, pop, fit)
        assert model.structure.shape[0] > 0


def test_accum_mi_accumulates():
    rng = np.random.default_rng(4)
    n, N = 12, 80
    card = np.full(n, 2)
    learner = LearnMNFDAAccumMI(ema_alpha=0.6, max_clique_size=3,
                                 random_state=4)
    pop1 = rng.integers(0, 2, size=(N, n))
    fit1 = np.array([_onemax(x) for x in pop1])
    learner.learn(0, n, card, pop1, fit1)
    mi_after_gen0 = learner._mi_global.copy()

    pop2 = rng.integers(0, 2, size=(N, n))
    fit2 = np.array([_onemax(x) for x in pop2])
    learner.learn(1, n, card, pop2, fit2)
    mi_after_gen1 = learner._mi_global.copy()

    assert not np.allclose(mi_after_gen0, mi_after_gen1)


# ---- Method 3: Archive learner -------------------------------------------

def test_archive_fills_and_learns():
    """Archive fills up and learning switches to archive-based."""
    rng = np.random.default_rng(5)
    n, N = 12, 30
    card = np.full(n, 2)
    learner = LearnMNFDAArchive(
        archive_multiplier=3, weighting_mode="proportional",
        max_clique_size=3, random_state=5)
    # no EDA ref → archive update is skipped; we simulate manually
    learner._init_archive(n, N)
    # Fill archive beyond 3*N=90 solutions
    for gen in range(5):
        pop = rng.integers(0, 2, size=(N, n))
        fit = np.array([_onemax(x) for x in pop])
        learner._update_archive(pop, fit)
    assert learner._archive_full()

    # Now learn from archive
    sel_pop = rng.integers(0, 2, size=(N // 2, n))
    sel_fit = np.array([_onemax(x) for x in sel_pop])
    model = learner.learn(5, n, card, sel_pop, sel_fit)
    assert model.metadata["model_type"] == "MN-FDA-Archive"
    assert model.metadata["archive_full"] is True


def test_archive_replacement_policy():
    """Better solutions replace closest archive members once full."""
    rng = np.random.default_rng(6)
    n = 8
    learner = LearnMNFDAArchive(archive_multiplier=2, max_clique_size=3)
    learner._init_archive(n, 5)  # archive_size = 10
    # Fill with mediocre solutions
    for i in range(10):
        x = rng.integers(0, 2, size=n)
        learner._update_archive(x[None, :], [float(np.sum(x))])
    assert learner._archive_full()
    old_fit = learner._archive_fitness.copy()

    # Insert a perfect solution (all ones) — should replace closest
    perfect = np.ones((1, n), dtype=int)
    learner._update_archive(perfect, [float(n)])
    # The perfect solution should be in the archive
    assert (learner._archive == 1).all(axis=1).any()


def test_archive_duplicate_skipped():
    """Exact duplicates are not added twice."""
    n = 6
    learner = LearnMNFDAArchive(archive_multiplier=5, max_clique_size=3)
    learner._init_archive(n, 10)  # archive_size = 50
    x = np.ones((1, n), dtype=int)
    learner._update_archive(x, [6.0])
    learner._update_archive(x, [6.0])
    learner._update_archive(x, [6.0])
    assert learner._archive_count == 1


# ---- Method 4: ArchiveStruct learner --------------------------------------

def test_archive_struct_tables_from_selected():
    """ArchiveStruct uses archive for structure but selected pop for tables."""
    rng = np.random.default_rng(7)
    n, N = 12, 30
    card = np.full(n, 2)
    learner = LearnMNFDAArchiveStruct(
        archive_multiplier=3, weighting_mode="proportional",
        max_clique_size=3, random_state=7)
    learner._init_archive(n, N)

    # Fill archive
    for gen in range(5):
        pop = rng.integers(0, 2, size=(N, n))
        fit = np.array([_onemax(x) for x in pop])
        learner._update_archive(pop, fit)
    assert learner._archive_full()

    sel_pop = rng.integers(0, 2, size=(N // 2, n))
    sel_fit = np.array([_onemax(x) for x in sel_pop])
    model = learner.learn(5, n, card, sel_pop, sel_fit)
    assert model.metadata["model_type"] == "MN-FDA-ArchiveStruct"


# ---- Generation ESS (chi-square N inflation) --------------------------------

def test_accum_bp_gen_ess_ramps_up():
    """AccumBP's generation ESS grows from 1 toward (1+alpha)/(1-alpha)."""
    rng = np.random.default_rng(20)
    n, N = 12, 80
    card = np.full(n, 2)
    alpha = 0.8
    learner = LearnMNFDAAccumBP(ema_alpha=alpha, max_clique_size=3,
                                 random_state=20)
    gen_ess_values = []
    for gen in range(30):
        pop = rng.integers(0, 2, size=(N, n))
        fit = np.array([_onemax(x) for x in pop])
        model = learner.learn(gen, n, card, pop, fit)
        gen_ess_values.append(model.metadata["gen_ess"])

    # gen 0: ESS = 1
    assert gen_ess_values[0] == pytest.approx(1.0)
    # Should increase monotonically
    for i in range(1, len(gen_ess_values)):
        assert gen_ess_values[i] >= gen_ess_values[i - 1] - 1e-12
    # Should converge toward (1+alpha)/(1-alpha) = 9 for alpha=0.8
    limit = (1 + alpha) / (1 - alpha)
    assert gen_ess_values[-1] == pytest.approx(limit, rel=0.05)


def test_accum_mi_gen_ess_matches_alpha():
    """AccumMI generation ESS is higher for higher alpha."""
    rng = np.random.default_rng(21)
    n, N = 12, 80
    card = np.full(n, 2)
    n_gen = 20
    final_ess = {}
    for alpha in [0.2, 0.5, 0.8]:
        r = np.random.default_rng(21)  # same populations
        learner = LearnMNFDAAccumMI(ema_alpha=alpha, max_clique_size=3,
                                     random_state=21)
        for gen in range(n_gen):
            pop = r.integers(0, 2, size=(N, n))
            fit = np.array([_onemax(x) for x in pop])
            model = learner.learn(gen, n, card, pop, fit)
        final_ess[alpha] = model.metadata["gen_ess"]
    # Higher alpha → higher generation ESS
    assert final_ess[0.2] < final_ess[0.5] < final_ess[0.8]


def test_accum_bp_neff_accum_larger_than_per_gen():
    """The accumulated n_eff is gen_ess × per-gen ESS, so > per-gen ESS."""
    rng = np.random.default_rng(22)
    n, N = 12, 80
    card = np.full(n, 2)
    learner = LearnMNFDAAccumBP(ema_alpha=0.6, max_clique_size=3,
                                 random_state=22)
    from pateda.learning.utils.mnfda_fast import effective_sample_size
    for gen in range(5):
        pop = rng.integers(0, 2, size=(N, n))
        fit = np.array([_onemax(x) for x in pop])
        model = learner.learn(gen, n, card, pop, fit)
    # gen_ess > 1 after 5 gens with alpha=0.6
    assert model.metadata["gen_ess"] > 1.5
    # n_eff_accum = per_gen_ess × gen_ess, so it should be noticeably
    # larger than N alone (since gen_ess > 1 and per_gen_ess ≈ N)
    assert model.metadata["n_eff_accum"] > N


# ---- Wrapper classes (end-to-end) ------------------------------------------

def test_wrapper_accum_bp():
    alg = MNFDAAccumBP(n_vars=12, cardinality=2, fitness_func=_onemax,
                        pop_size=40, n_gen=5, ema_alpha=0.5, random_seed=1)
    stats, _ = alg.run(verbose=False)
    assert stats.best_fitness_overall is not None
    assert stats.best_fitness_overall > 0


def test_wrapper_accum_mi():
    alg = MNFDAAccumMI(n_vars=12, cardinality=2, fitness_func=_onemax,
                        pop_size=40, n_gen=5, ema_alpha=0.5, random_seed=1)
    stats, _ = alg.run(verbose=False)
    assert stats.best_fitness_overall is not None


def test_wrapper_archive():
    alg = MNFDAArchive(n_vars=12, cardinality=2, fitness_func=_onemax,
                        pop_size=40, n_gen=8, archive_multiplier=3,
                        random_seed=1)
    stats, _ = alg.run(verbose=False)
    assert stats.best_fitness_overall is not None


def test_wrapper_archive_struct():
    alg = MNFDAArchiveStruct(n_vars=12, cardinality=2, fitness_func=_onemax,
                              pop_size=40, n_gen=8, archive_multiplier=3,
                              random_seed=1)
    stats, _ = alg.run(verbose=False)
    assert stats.best_fitness_overall is not None


def test_wrapper_accum_bp_with_proportional():
    """AccumBP with proportional selection weighting."""
    alg = MNFDAAccumBP(n_vars=15, cardinality=2, fitness_func=_deceptive3,
                        pop_size=60, n_gen=5, ema_alpha=0.8, random_seed=2)
    alg._eda.selection_weighting = "proportional"
    stats, _ = alg.run(verbose=False)
    assert stats.best_fitness_overall > 0


def test_wrapper_archive_with_use_ess():
    """Archive with use_ess flag."""
    alg = MNFDAArchive(n_vars=12, cardinality=2, fitness_func=_onemax,
                        pop_size=40, n_gen=8, archive_multiplier=3,
                        use_ess=True, random_seed=3)
    alg._eda.selection_weighting = "proportional"
    stats, _ = alg.run(verbose=False)
    assert stats.best_fitness_overall is not None
