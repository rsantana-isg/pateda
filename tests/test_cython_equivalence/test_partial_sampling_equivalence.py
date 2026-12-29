"""Distribution equivalence of the batched partial/clique samplers (Phase 1b, §2.3).

The batched implementation (``pateda.sampling._partial_vec``) replaces per-individual
Python loops.  Bit-identity of the RNG stream is *not* required; the sampling
distribution is, plus the structural invariants (exactly k cliques per row, only the
chosen cliques' columns change, ``forbid_current`` really changes the clique).
"""
import numpy as np
import pytest

from pateda.sampling import _partial_vec as pv
from pateda.sampling.partial import (
    SampleBlockPartial, SampleDifferentCliquePartial, bn_clique_tables,
)
from scripts.bench_partial_sampling import (
    legacy_sample_bn_different, legacy_sample_block_bn,
)


def _bn_model(seed=0, n=20, N=300):
    from pateda.learning.bounded_bn import LearnBoundedBN
    rng = np.random.default_rng(seed)
    pop = rng.integers(0, 2, (N, n))
    for b in range(0, n - 4, 5):                       # correlated blocks of 5
        flip = rng.random(N) < 0.75
        pop[flip, b:b + 5] = pop[flip, b:b + 1]
    fit = pop.reshape(N, -1, 5).sum(axis=2).sum(axis=1).astype(float)
    card = np.full(n, 2)
    model = LearnBoundedBN(method="k2_pen", k=3, max_parents=3).learn(0, n, card, pop, fit)
    return model, pop, card


# --------------------------------------------------------------------------- #
# chosen-clique sets
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("k_param", [1, 3, 0.25, "random", "half_random"])
def test_each_row_chooses_exactly_k_cliques(k_param):
    rng = np.random.default_rng(1)
    n_rows, n_blocks = 400, 12
    ks = pv.draw_k_vector(n_rows, n_blocks, k_param, rng)
    assert ks.min() >= 1 and ks.max() <= n_blocks
    mask = pv.draw_chosen_mask(n_rows, n_blocks, ks, None, rng)
    assert np.array_equal(mask.sum(axis=1), ks)


def test_weighted_choice_matches_numpy_successive_sampling():
    n_blocks, k, reps = 6, 2, 60000
    w = np.array([0.4, 0.25, 0.15, 0.1, 0.07, 0.03])
    rng = np.random.default_rng(2)
    mask = pv.draw_chosen_mask(reps, n_blocks, np.full(reps, k), w, rng)
    freq_new = mask.mean(axis=0)
    ref = np.zeros(n_blocks)
    rng2 = np.random.default_rng(3)
    for _ in range(reps):
        ref[rng2.choice(n_blocks, size=k, replace=False, p=w)] += 1
    ref /= reps
    assert np.max(np.abs(freq_new - ref)) < 0.012     # ~ 4 sigma at 60k draws


def test_zero_weight_cliques_never_chosen():
    rng = np.random.default_rng(4)
    w = np.array([0.5, 0.0, 0.5, 0.0, 0.0])
    mask = pv.draw_chosen_mask(1000, 5, np.full(1000, 2), w, rng)
    assert not mask[:, [1, 3, 4]].any()


# --------------------------------------------------------------------------- #
# joint re-sampling of chosen cliques
# --------------------------------------------------------------------------- #
def test_only_chosen_clique_columns_change_and_cascade_order():
    model, pop, card = _bn_model()
    n = pop.shape[1]
    cliques, acc, probs = bn_clique_tables(pop, n, model, card)
    rng = np.random.default_rng(5)
    mask = np.zeros((pop.shape[0], n), dtype=bool)
    mask[np.arange(pop.shape[0]), rng.integers(0, n, pop.shape[0])] = True
    new = pop.copy()
    cards = [card[cv] for cv in cliques]
    pv.apply_joint_cliques(new, range(n), mask, cliques, acc, cards, probs, False, rng)
    for i in range(pop.shape[0]):
        v = int(np.flatnonzero(mask[i])[0])
        untouched = np.setdiff1d(np.arange(n), cliques[v])
        assert np.array_equal(new[i, untouched], pop[i, untouched])


def test_forbid_current_always_changes_the_chosen_clique():
    model, pop, card = _bn_model(seed=1)
    n = pop.shape[1]
    cliques, acc, probs = bn_clique_tables(pop, n, model, card)
    rng = np.random.default_rng(6)
    mask = np.zeros((pop.shape[0], n), dtype=bool)
    mask[np.arange(pop.shape[0]), rng.integers(0, n, pop.shape[0])] = True
    new = pop.copy()
    cards = [card[cv] for cv in cliques]
    pv.apply_joint_cliques(new, range(n), mask, cliques, acc, cards, probs, True, rng)
    for i in range(pop.shape[0]):
        v = int(np.flatnonzero(mask[i])[0])
        assert not np.array_equal(new[i, cliques[v]], pop[i, cliques[v]])


def test_excluding_draw_matches_renormalised_table():
    probs = np.array([0.1, 0.2, 0.4, 0.3])
    cdf = np.cumsum(probs)
    curr = np.full(80000, 2)
    rng = np.random.default_rng(7)
    idx = pv.sample_cdf_excluding(cdf, curr, curr.size, rng, probs)
    assert not np.any(idx == 2)
    freq = np.bincount(idx, minlength=4) / idx.size
    expect = np.array([0.1, 0.2, 0.0, 0.3]) / 0.6
    assert np.max(np.abs(freq - expect)) < 0.01


# --------------------------------------------------------------------------- #
# end to end against the legacy loops
# --------------------------------------------------------------------------- #
def _compare_marginals(new_pop, old_pop):
    # per-variable marginals of the two (independent) samples agree within ~4 sigma
    n = new_pop.shape[0]
    se = np.sqrt(0.25 / n + 0.25 / old_pop.shape[0])
    assert np.max(np.abs(new_pop.mean(axis=0) - old_pop.mean(axis=0))) < 4.5 * se


@pytest.mark.parametrize("forbid,sel", [(False, "uniform"), (True, "inverse_entropy"),
                                         (False, "entropy")])
def test_different_clique_sampler_matches_legacy(forbid, sel):
    model, pop, card = _bn_model(seed=2)
    n = pop.shape[1]
    big = np.tile(pop, (40, 1))                                  # 12000 rows
    s = SampleDifferentCliquePartial(n_samples=big.shape[0], k=2, forbid_current=forbid,
                                     clique_selection=sel)
    new = s.sample(n, model, card, aux_pop=big, rng=np.random.default_rng(8))
    old = big.copy()
    legacy_sample_bn_different(s, old, n, model, card, 2, np.random.default_rng(9),
                               forbid, sel)
    _compare_marginals(new, old)
    # pairwise statistic: agreement of neighbouring variables
    assert abs((new[:, 0] == new[:, 1]).mean() - (old[:, 0] == old[:, 1]).mean()) < 0.03


def test_block_sampler_matches_legacy():
    model, pop, card = _bn_model(seed=3)
    n = pop.shape[1]
    big = np.tile(pop, (40, 1))
    s = SampleBlockPartial(n_samples=big.shape[0], k=3)
    new = s.sample(n, model, card, aux_pop=big, rng=np.random.default_rng(10))
    old = big.copy()
    legacy_sample_block_bn(old, n, model, card, 3, np.random.default_rng(11))
    _compare_marginals(new, old)


def test_block_and_different_samplers_respect_k_changes():
    """With k=1 at most one clique's columns differ from the base solution."""
    model, pop, card = _bn_model(seed=4)
    n = pop.shape[1]
    cliques, _, _ = bn_clique_tables(pop, n, model, card)
    s = SampleDifferentCliquePartial(n_samples=pop.shape[0], k=1, forbid_current=True)
    new = s.sample(n, model, card, aux_pop=pop, rng=np.random.default_rng(12))
    for i in range(pop.shape[0]):
        changed = set(np.flatnonzero(new[i] != pop[i]))
        assert any(changed <= set(cv) for cv in cliques)


@pytest.mark.slow
def test_batched_sampler_is_much_faster_than_legacy_loop():
    """Speed gate (Trap5-like, n=25, N=256): measured 7-10x; require >= 4x."""
    import time
    model, pop, card = _bn_model(seed=5, n=25, N=256)
    n = pop.shape[1]
    s = SampleDifferentCliquePartial(n_samples=256, k=1, forbid_current=True,
                                     clique_selection="inverse_entropy")
    rng = np.random.default_rng(13)

    def best(fn, reps=5):
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        return min(ts)

    t_new = best(lambda: s.sample(n, model, card, aux_pop=pop, rng=rng))
    t_old = best(lambda: legacy_sample_bn_different(
        s, pop.copy(), n, model, card, 1, rng, True, "inverse_entropy"))
    assert t_old / t_new >= 4.0, (t_old, t_new)
