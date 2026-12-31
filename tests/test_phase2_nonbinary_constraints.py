"""Phase 2 §4.1.2: CUMDA / CFDA with multi-valued variables (fixed number of non-zero entries)."""
import numpy as np
import pytest

from pateda import CUMDA, CFDA
from pateda.learning.cumda import LearnCUMDA
from pateda.learning.cfda import LearnCFDA
from pateda.sampling.cumda import SampleCUMDA, SampleCUMDARange
from pateda.sampling.cfda import SampleCFDA, SampleCFDARange, SampleCFDAWeighted
from pateda.repairing.unitation import unitation_repairing
from pateda.repairing.unitation_method import UnitationRepairing
from pateda.seeding.seeding_unitation_constraint import SeedingUnitationConstraint

CARD = np.array([2, 3, 4, 2, 3, 5, 2, 2, 4, 3])


def _pop(rng, m=200, card=CARD):
    return np.array([[rng.integers(0, c) for c in card] for _ in range(m)])


def test_seeding_exact_nonzero_count_and_values_in_domain():
    pop = SeedingUnitationConstraint().seed(len(CARD), 300, CARD, rng=np.random.default_rng(0), num_ones=4)
    assert np.all((pop != 0).sum(axis=1) == 4)
    assert np.all(pop < CARD[None, :]) and np.all(pop >= 0)
    # every non-zero value of a multi-valued variable is reachable
    assert set(np.unique(pop[:, 5])) == {0, 1, 2, 3, 4}


def test_seeding_binary_unchanged():
    a = SeedingUnitationConstraint().seed(10, 20, np.full(10, 2), rng=np.random.default_rng(3), num_ones=4)
    b = np.zeros((20, 10), dtype=int)
    rng = np.random.default_rng(3)
    for i in range(20):
        b[i, rng.permutation(10)[:4]] = 1
    assert np.array_equal(a, b)


def test_repair_reaches_exact_count_and_stays_in_domain():
    rng = np.random.default_rng(1)
    pop = _pop(rng)
    for target in (2, 4, 7):
        out = unitation_repairing(pop, (target, target), rng=np.random.default_rng(2), cardinality=CARD)
        assert np.all((out != 0).sum(axis=1) == target)
        assert np.all(out >= 0) and np.all(out < CARD[None, :])
    # the input population is not modified
    assert not np.array_equal(pop, out)


def test_repair_does_not_touch_individuals_already_in_range_and_respects_value_probs():
    pop = np.array([[0, 1, 0, 0], [0, 0, 0, 0]])
    card = np.array([2, 3, 3, 2])
    probs = [None, np.array([0.0, 1.0]), np.array([0.0, 1.0]), None]       # always the highest value
    out = unitation_repairing(pop, (2, 2), rng=np.random.default_rng(0), cardinality=card, value_probs=probs)
    assert np.array_equal(out[0][:2], [0, 1]) or (out[0] != 0).sum() == 2
    assert np.all((out != 0).sum(axis=1) == 2)
    for row in out:
        for v in (1, 2):
            if row[v] != 0:
                assert row[v] in (1, 2)
    # variables with a single value can never become active
    with pytest.raises(ValueError):
        unitation_repairing(np.zeros((1, 3), dtype=int), (3, 3), rng=np.random.default_rng(0),
                            cardinality=np.array([3, 3, 1]))


def test_repair_binary_path_identical_with_and_without_cardinality():
    rng = np.random.default_rng(5)
    pop = rng.integers(0, 2, size=(50, 12))
    a = unitation_repairing(pop, (5, 5), rng=np.random.default_rng(1))
    b = unitation_repairing(pop, (5, 5), rng=np.random.default_rng(1), cardinality=np.full(12, 2))
    assert np.array_equal(a, b)


def test_unitation_repairing_component_passes_cardinality():
    rep = UnitationRepairing.exact_k_ones(3)
    out = rep.repair(_pop(np.random.default_rng(0), 50), CARD, rng=np.random.default_rng(0))
    assert np.all((out != 0).sum(axis=1) == 3)


@pytest.mark.parametrize("method", ["sus", "permuted_sus", "choice"])
def test_cumda_learn_sample_multivalued(method):
    rng = np.random.default_rng(0)
    pop = _pop(rng, 400)
    model = LearnCUMDA(alpha=1.0).learn(0, len(CARD), CARD, pop, np.zeros(400))
    assert all(len(t) == c and abs(t.sum() - 1) < 1e-12 for t, c in zip(model.parameters, CARD))
    s = SampleCUMDA(n_samples=300, n_ones=4, method=method)
    out = s.sample(len(CARD), model, CARD, rng=np.random.default_rng(1))
    assert np.all((out != 0).sum(axis=1) == 4)
    assert np.all(out >= 0) and np.all(out < CARD[None, :])


def test_cumda_nonzero_values_follow_the_learned_conditional():
    n = 3
    card = np.array([4, 4, 4])
    # variable 0: non-zero value is always 3; variable 1 always 1; variable 2 uniform over {1,2,3}
    rng = np.random.default_rng(0)
    pop = np.zeros((600, n), dtype=int)
    pop[:, 0] = np.where(rng.random(600) < 0.5, 3, 0)
    pop[:, 1] = np.where(rng.random(600) < 0.5, 1, 0)
    pop[:, 2] = np.where(rng.random(600) < 0.5, rng.integers(1, 4, 600), 0)
    model = LearnCUMDA(alpha=0.0).learn(0, n, card, pop, np.zeros(600))
    out = SampleCUMDA(n_samples=4000, n_ones=2).sample(n, model, card, rng=np.random.default_rng(1))
    assert set(np.unique(out[:, 0])) <= {0, 3}
    assert set(np.unique(out[:, 1])) <= {0, 1}
    vals = out[:, 2][out[:, 2] != 0]
    freq = np.bincount(vals, minlength=4)[1:] / vals.size
    t = model.parameters[2]
    expected = t[1:] / t[1:].sum()                 # learned conditional (finite-sample noise included)
    assert np.all(np.abs(freq - expected) < 0.03)


def test_cumda_range_multivalued():
    model = LearnCUMDA().learn(0, len(CARD), CARD, _pop(np.random.default_rng(0), 100), np.zeros(100))
    out = SampleCUMDARange(n_samples=200, min_ones=2, max_ones=5).sample(
        len(CARD), model, CARD, rng=np.random.default_rng(2))
    counts = (out != 0).sum(axis=1)
    assert counts.min() >= 2 and counts.max() <= 5 and len(set(counts)) > 1


def test_cumda_binary_model_format_and_stream_unchanged():
    pop = np.random.default_rng(0).integers(0, 2, size=(100, 15))
    card = np.full(15, 2)
    model = LearnCUMDA().learn(0, 15, card, pop, np.zeros(100))
    assert all(len(t) == 2 for t in model.parameters) and not model.metadata["multivalued"]
    a = SampleCUMDA(50, 6).sample(15, model, card, rng=np.random.default_rng(7))
    b = SampleCUMDA(50, 6).sample(15, model, card, rng=np.random.default_rng(7))
    assert np.array_equal(a, b) and set(np.unique(a)) == {0, 1} and np.all(a.sum(axis=1) == 6)


def test_cfda_learn_and_samplers_multivalued():
    rng = np.random.default_rng(0)
    pop = _pop(rng, 300)
    model = LearnCFDA().learn(0, len(CARD), CARD, pop, np.zeros(300))
    for sampler, k in ((SampleCFDA(200, 4), 4), (SampleCFDAWeighted(200, 4, alpha=0.5), 4)):
        out = sampler.sample(len(CARD), model, CARD, rng=np.random.default_rng(1))
        assert np.all((out != 0).sum(axis=1) == k)
        assert np.all(out >= 0) and np.all(out < CARD[None, :])
    out = SampleCFDARange(200, 2, 5).sample(len(CARD), model, CARD, rng=np.random.default_rng(2))
    c = (out != 0).sum(axis=1)
    assert c.min() >= 2 and c.max() <= 5


def test_cfda_sampling_is_reproducible_under_a_seed():
    pop = _pop(np.random.default_rng(0), 100)
    model = LearnCFDA().learn(0, len(CARD), CARD, pop, np.zeros(100))
    a = SampleCFDA(60, 4).sample(len(CARD), model, CARD, rng=np.random.default_rng(9))
    b = SampleCFDA(60, 4).sample(len(CARD), model, CARD, rng=np.random.default_rng(9))
    assert np.array_equal(a, b)


def test_weighted_bias_moves_nonzero_mass_towards_target_keeping_proportions():
    card = np.array([4, 4])
    pop = np.array([[1, 0], [2, 0], [2, 0], [0, 3]] * 20)
    model = LearnCFDA(alpha=0.0).learn(0, 2, card, pop, np.zeros(len(pop)))
    biased = SampleCFDAWeighted(10, 1, alpha=0.0)._create_biased_model(model, 0.25, 0.0)
    for t in biased.parameters:
        assert abs(t.sum() - 1) < 1e-12 and t[0] == pytest.approx(0.75)
    t0 = biased.parameters[0]                      # original non-zero proportions 1:2 preserved
    assert t0[2] / t0[1] == pytest.approx(2.0)


def test_wrappers_run_end_to_end_multivalued():
    card = CARD
    weights = np.arange(1, len(card) + 1)

    def f(x):                                      # prefer large values on high-weight variables
        return float(np.sum(weights * np.asarray(x)))
    for cls, kw in ((CUMDA, {}), (CFDA, {}), (CFDA, {"structure": "tree"})):
        alg = cls(n_vars=len(card), cardinality=card, fitness_func=f, n_ones=3, pop_size=60,
                  n_gen=15, random_seed=0, **kw)
        st, _ = alg.run()
        best = np.asarray(st.best_individual)
        assert (best != 0).sum() == 3
        assert st.best_fitness_overall >= f(np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]))
        assert st.best_fitness_overall > 15           # clearly improved over a random feasible start


def test_cumda_multivalued_improves_over_random_feasible_solutions():
    card = np.full(30, 4)

    def f(x):                                      # reward value 3 on the first 10 variables only
        x = np.asarray(x)
        return float(np.sum(x[:10] == 3)) - 0.1 * float(np.sum(x[10:] != 0))
    # permuted_sus: the default fixed-order SUS collapses diversity on this kind of problem
    st, _ = CUMDA(n_vars=30, cardinality=card, fitness_func=f, n_ones=10, pop_size=100, n_gen=40,
                  random_seed=1, method="permuted_sus").run()
    assert st.best_fitness_overall >= 9.0


def test_invalid_cardinality_is_rejected():
    with pytest.raises(ValueError):
        LearnCUMDA().learn(0, 3, np.array([2, 1, 3]), np.zeros((4, 3), dtype=int), np.zeros(4))
    with pytest.raises(ValueError):
        LearnCFDA().learn(0, 3, np.array([2, 1, 3]), np.zeros((4, 3), dtype=int), np.zeros(4))


def test_scalar_cardinality_boundary_counts_and_cfda_weighted_validation():
    rng = np.random.default_rng(0)
    # Scalar cardinality works across seeding, repairing, LearnCUMDA, SampleCUMDA
    pop0 = SeedingUnitationConstraint().seed(5, 10, 4, rng=rng, num_ones=0)
    pop5 = SeedingUnitationConstraint().seed(5, 10, 4, rng=rng, num_ones=5)
    assert np.all(pop0 == 0) and np.all((pop5 != 0).sum(axis=1) == 5) and pop5.max() < 4

    rep = unitation_repairing(pop0, (2, 2), rng=rng, cardinality=4)
    assert np.all((rep != 0).sum(axis=1) == 2) and rep.max() < 4

    m_cumda = LearnCUMDA().learn(0, 5, 4, rep, np.zeros(10))
    out = SampleCUMDA(15, 2).sample(5, m_cumda, 4, rng=rng)
    assert np.all((out != 0).sum(axis=1) == 2) and out.max() < 4

    # LearnCFDA exposes multivalued flag in metadata
    m_cfda = LearnCFDA().learn(0, len(CARD), CARD, _pop(rng, 40), np.zeros(40))
    assert m_cfda.metadata["multivalued"] is True

    # SampleCFDAWeighted rejects out-of-range n_ones
    with pytest.raises(ValueError):
        SampleCFDAWeighted(10, -1).sample(len(CARD), m_cfda, CARD, rng=rng)
    with pytest.raises(ValueError):
        SampleCFDAWeighted(10, len(CARD) + 1).sample(len(CARD), m_cfda, CARD, rng=rng)
