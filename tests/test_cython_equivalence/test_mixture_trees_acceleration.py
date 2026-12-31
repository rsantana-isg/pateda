"""Equivalence and performance tests for accelerated Mixture-of-Trees (R2)."""
import time
import numpy as np
import pytest

from pateda.learning.mixture_trees import LearnMixtureTrees
from pateda.sampling.mixture_trees import SampleMixtureTrees
from pateda.learning.utils.conversions import find_acc_card, num_convert_card


def _reference_likelihood_fda(cliques, parameters, population, cardinality):
    """Exact pre-acceleration per-row reference implementation."""
    n_samples = len(population)
    log_likelihoods = np.zeros(n_samples, dtype=np.float64)
    for c in range(len(parameters)):
        n_overlap = int(cliques[c, 0])
        n_new = int(cliques[c, 1])
        table = parameters[c]
        overlap_vars = cliques[c, 2:2 + n_overlap].astype(int) if n_overlap > 0 else np.array([], dtype=int)
        new_vars = cliques[c, 2 + n_overlap:2 + n_overlap + n_new].astype(int)
        if n_new > 0:
            new_card = cardinality[new_vars]
            new_acc_card = find_acc_card(n_new, new_card)
        for s in range(n_samples):
            sample = population[s]
            if n_overlap == 0:
                if n_new > 0:
                    new_idx = num_convert_card(sample[new_vars], n_new, new_acc_card)
                    if len(table.shape) == 1:
                        prob = table[new_idx] if new_idx < len(table) else 1e-10
                    else:
                        prob = np.mean(table)
                else:
                    prob = 1.0
            else:
                overlap_card = cardinality[overlap_vars]
                overlap_acc_card = find_acc_card(n_overlap, overlap_card)
                overlap_idx = num_convert_card(sample[overlap_vars], n_overlap, overlap_acc_card)
                if n_new > 0:
                    new_idx = num_convert_card(sample[new_vars], n_new, new_acc_card)
                    if len(table.shape) == 2:
                        prob = (
                            table[overlap_idx, new_idx]
                            if overlap_idx < table.shape[0] and new_idx < table.shape[1]
                            else 1e-10
                        )
                    elif len(table.shape) == 1:
                        idx = overlap_idx * int(np.prod(new_card)) + new_idx
                        prob = table[idx] if idx < len(table) else 1e-10
                    else:
                        prob = 1e-10
                else:
                    prob = 1.0
            log_likelihoods[s] += np.log(max(prob, 1e-10))
    return np.exp(log_likelihoods)


def _reference_em_weights(components, population, cardinality, em_iterations):
    n_components = len(components)
    n_samples = len(population)
    weights = np.ones(n_components) / n_components
    for _ in range(em_iterations):
        resp = np.zeros((n_samples, n_components))
        for j, comp in enumerate(components):
            resp[:, j] = weights[j] * _reference_likelihood_fda(
                comp.structure, comp.parameters, population, cardinality
            )
        resp /= np.maximum(resp.sum(axis=1, keepdims=True), 1e-10)
        weights = resp.sum(axis=0) / n_samples
    return weights


def test_fda_likelihood_cython_and_numpy_match_reference():
    rng = np.random.default_rng(7)
    card = np.array([2, 3, 2, 4, 2, 3, 2, 2], dtype=int)
    pop = np.column_stack([rng.integers(0, c, size=60) for c in card])
    fit = pop.sum(axis=1).astype(float)

    learner = LearnMixtureTrees(n_components=4, weight_learning="em", em_iterations=10, random_seed=0)
    model = learner.learn(0, len(card), card, pop, fit)

    for struct, params in zip(model.structure, model.parameters["components"]):
        ref = _reference_likelihood_fda(struct, params, pop, card)
        fast = learner._exact_likelihood_fda(struct, params, pop, card)
        vec = learner._exact_likelihood_fda_numpy(
            np.asarray(struct, dtype=np.float64),
            params,
            np.asarray(pop, dtype=np.int64),
            np.asarray(card, dtype=np.int64),
        )
        np.testing.assert_allclose(fast, ref, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(vec, ref, rtol=1e-12, atol=1e-15)


def test_fda_likelihood_multi_variable_cliques_and_1d_flattened():
    rng = np.random.default_rng(11)
    card = np.array([2, 3, 2, 2, 3], dtype=int)
    pop = np.column_stack([rng.integers(0, c, size=40) for c in card])
    cliques = np.array([
        [0, 2, 0, 1, 0, 0],  # root clique over vars (0, 1): 6 states
        [2, 2, 0, 1, 2, 3],  # 2 overlap -> 2 new: (6, 4) 2D table
        [1, 1, 3, 4, 0, 0],  # 1 overlap -> 1 new: 1D flattened table of length 6
    ], dtype=float)
    t0 = rng.dirichlet(np.ones(6))
    t1 = np.vstack([rng.dirichlet(np.ones(4)) for _ in range(6)])
    t2 = np.concatenate([rng.dirichlet(np.ones(3)) for _ in range(2)])  # 1D flattened
    tables = [t0, t1, t2]

    learner = LearnMixtureTrees()
    ref = _reference_likelihood_fda(cliques, tables, pop, card)
    fast = learner._exact_likelihood_fda(cliques, tables, pop, card)
    vec = learner._exact_likelihood_fda_numpy(cliques, tables, pop.astype(np.int64), card.astype(np.int64))
    np.testing.assert_allclose(fast, ref, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(vec, ref, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("weight_learning,use_priors,use_adaptive", [
    ("em", False, False),
    ("em", True, True),
    ("fitness_proportional", False, False),
    ("uniform", True, False),
])
def test_mixture_trees_weights_and_priors_match_reference(weight_learning, use_priors, use_adaptive):
    rng = np.random.default_rng(13)
    n_vars = 16
    card = np.full(n_vars, 2, dtype=int)
    pop = rng.integers(0, 2, size=(80, n_vars))
    fit = pop.sum(axis=1).astype(float)

    learner = LearnMixtureTrees(
        n_components=5,
        weight_learning=weight_learning,
        em_iterations=10,
        use_priors=use_priors,
        use_adaptive=use_adaptive,
        random_seed=3,
    )
    model = learner.learn(0, n_vars, card, pop, fit)

    # Reconstruct TreeModel objects to check EM weights against reference
    from pateda.core.models import TreeModel
    comps = [
        TreeModel(structure=s, parameters=p, metadata={})
        for s, p in zip(model.structure, model.parameters["components"])
    ]
    if weight_learning == "em":
        ref_w = _reference_em_weights(comps, pop, card, em_iterations=10)
        np.testing.assert_allclose(model.parameters["weights"], ref_w, rtol=1e-12, atol=1e-14)
    if use_adaptive:
        ref_probs = sum(
            w * _reference_likelihood_fda(c.structure, c.parameters, pop, card)
            for w, c in zip(model.parameters["weights"], comps)
        )
        assert model.metadata["p_bar_d"] == pytest.approx(float(np.mean(ref_probs)), rel=1e-12, abs=1e-15)


def test_sample_mixture_trees_seeded_reproducible_and_valid():
    rng = np.random.default_rng(21)
    n_vars = 12
    card = np.array([2, 3] * 6, dtype=int)
    pop = np.column_stack([rng.integers(0, c, size=60) for c in card])
    fit = pop.sum(axis=1).astype(float)

    model = LearnMixtureTrees(n_components=4, weight_learning="em", random_seed=0).learn(
        0, n_vars, card, pop, fit
    )
    s1 = SampleMixtureTrees(100).sample(n_vars, model, card, rng=np.random.default_rng(99))
    s2 = SampleMixtureTrees(100).sample(n_vars, model, card, rng=np.random.default_rng(99))
    assert np.array_equal(s1, s2)
    assert s1.shape == (100, n_vars)
    assert np.all(s1 >= 0) and np.all(s1 < card[None, :])


def test_mixture_trees_em_speed_gate():
    rng = np.random.default_rng(42)
    n_vars = 40
    card = np.full(n_vars, 2, dtype=int)
    pop = rng.integers(0, 2, size=(100, n_vars))
    fit = pop.sum(axis=1).astype(float)

    t0 = time.perf_counter()
    learner = LearnMixtureTrees(
        n_components=5, weight_learning="em", em_iterations=10,
        use_priors=True, use_adaptive=True, random_seed=0,
    )
    learner.learn(0, n_vars, card, pop, fit)
    dt = time.perf_counter() - t0
    # Baseline was ~3.25 s/gen; accelerated should be well under 0.15 s/gen (>20x)
    assert dt < 0.15, f"MTED EM+prior+adaptive took {dt:.3f}s (expected <0.15s)"
