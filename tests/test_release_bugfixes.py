"""Regression tests for bugs fixed ahead of the next pateda release."""

import numpy as np
import pytest

import pateda
from pateda.functions.discrete_binary.problems.ising import (
    ISING_KNOWN_OPTIMA,
    create_ising_objective_function,
)
from pateda.functions.discrete_binary.problems.sat import (
    SATInstance,
    build_sat_interaction_matrix,
    load_sat_benchmark_instance,
)
from pateda.functions.discrete_binary.problems.ubqp import UBQPInstance
from pateda.inference.kmpc import KMPCBayesianNetwork
from pateda.knowledge_extraction.model_structure import _cliques_of
from pateda.learning.cfda import LearnCFDA
from pateda.learning.ebna import LearnEBNA
from pateda.learning.fda import LearnFDA
from pateda.learning.mixture_kikuchi import LearnMixtureKikuchi
from pateda.learning.mnkikuchi import LearnKikuchi
from pateda.sampling.gmrf_eda import sample_gmrf_eda
from pateda.sampling.kikuchi import SampleKikuchi
from pateda.stop_conditions.max_generations_or_optimum import MaxGenerationsOrOptimum


def test_ising_known_optima_and_batch_eval():
    assert ISING_KNOWN_OPTIMA["SG_100_1"] == 136
    assert ISING_KNOWN_OPTIMA["SG_100_2"] == 142
    assert ISING_KNOWN_OPTIMA["SG_100_3"] == 142
    assert ISING_KNOWN_OPTIMA["SG_100_4"] == 138
    obj = create_ising_objective_function(16, 1)
    assert hasattr(obj, "evaluate_population")
    pop = np.zeros((5, 16), dtype=int)
    vals = obj.evaluate_population(pop)
    assert vals.shape == (5,)


def test_sat_loader_clause_layout_and_interaction_matrix():
    inst, _ = load_sat_benchmark_instance("uf100-01")
    assert hasattr(inst, "evaluate_population")
    # Every clause must have (v1, v2, v3, s1, s2, s3) with vars in 1..100 and signs in {0, 1}
    for clause in inst.formulas[0]:
        v1, v2, v3, s1, s2, s3 = clause
        assert 1 <= v1 <= inst.n_vars
        assert 1 <= v2 <= inst.n_vars
        assert 1 <= v3 <= inst.n_vars
        assert s1 in (0, 1) and s2 in (0, 1) and s3 in (0, 1)
    R = build_sat_interaction_matrix(inst)
    assert R.shape == (inst.n_vars, inst.n_vars)
    assert np.array_equal(R, R.T)
    # First clause's three variables must interact in R
    v1, v2, v3 = inst.formulas[0][0][:3]
    assert R[v1 - 1, v2 - 1] == 1
    assert R[v1 - 1, v3 - 1] == 1
    assert R[v2 - 1, v3 - 1] == 1


def test_ubqp_exposes_evaluate_population():
    inst = UBQPInstance(n_vars=4, n_objectives=1)
    inst.add_interaction(0, 1, 2, 2.0)  # variable indices are 1-based
    assert hasattr(inst, "evaluate_population")
    pop = np.ones((3, 4), dtype=int)
    res = inst.evaluate_population(pop)
    assert res.shape == (3, 1)
    assert np.allclose(res, 2.0)


def test_max_generations_or_optimum_overshoot_and_minimize():
    pop = np.zeros((4, 3))
    stop_max = MaxGenerationsOrOptimum(max_gen=10, optimal_fitness=5.0)
    assert stop_max.should_stop(0, pop, np.array([1.0, 2.0, 6.0, 3.0])) is True
    assert stop_max.should_stop(0, pop, np.array([1.0, 2.0, 4.0, 3.0])) is False

    stop_min = MaxGenerationsOrOptimum(max_gen=10, optimal_fitness=2.0, minimize=True)
    assert stop_min.should_stop(0, pop, np.array([5.0, 1.5, 3.0, 4.0])) is True
    assert stop_min.should_stop(0, pop, np.array([5.0, 2.5, 3.0, 4.0])) is False


def test_fda_accepts_ragged_cliques():
    rng = np.random.default_rng(0)
    pop = rng.integers(0, 2, size=(40, 3))
    cliques = [
        [0, 1, 0],
        [1, 1, 0, 1],
        [1, 1, 1, 2],
    ]
    model = LearnFDA(cliques=cliques).learn(0, 3, np.full(3, 2), pop, pop.sum(axis=1))
    assert model.structure.shape == (3, 4)


def test_mixture_kikuchi_short_alphas_and_no_nan():
    rng = np.random.default_rng(1)
    pop = rng.integers(0, 2, size=(80, 6))
    pop[:, 1] = pop[:, 0]
    learner = LearnMixtureKikuchi(n_components=3, em_iters=2, alphas=[0.3, 0.8])
    model = learner.learn(0, 6, np.full(6, 2), pop, pop.sum(axis=1))
    assert len(model.parameters["components"]) == 3


def test_kikuchi_sampling_no_overflow_with_negative_counting_numbers():
    rng = np.random.default_rng(2)
    pop = np.zeros((60, 6), dtype=int)
    pop[:30, :3] = 1
    pop[30:, 3:] = 1
    model = LearnKikuchi(alpha=0.5, max_neighbors=4, laplace=0.0).learn(
        0, 6, np.full(6, 2), pop, pop.sum(axis=1)
    )
    samples = SampleKikuchi(n_samples=20, n_iterations=5).sample(
        6, model, np.full(6, 2), rng=np.random.default_rng(3)
    )
    assert samples.shape == (20, 6)
    assert np.all((samples == 0) | (samples == 1))


def test_kmpc_bayesian_network_native_pateda_model():
    # Build a strongly peaked binary population at [1, 1, 0, 0]
    pop = np.tile([1, 1, 0, 0], (60, 1))
    pop[:5, 0] = 0
    pop[:5, 1] = 0
    model = LearnEBNA(alpha=0.1).learn(0, 4, np.full(4, 2), pop, pop.sum(axis=1))
    res = KMPCBayesianNetwork(model, np.full(4, 2)).compute(k=2)
    # Must find [1, 1, 0, 0] as the #1 most probable configuration (not uniform fallback!)
    assert np.array_equal(res.configurations[0], np.array([1, 1, 0, 0]))
    assert res.probabilities[0] > 0.5


def test_cfda_alpha_parameter_changes_tables():
    rng = np.random.default_rng(4)
    pop = np.zeros((40, 4), dtype=int)
    pop[:, 0] = 1
    m_low = LearnCFDA(alpha=0.01).learn(0, 4, np.full(4, 2), pop, pop.sum(axis=1))
    m_high = LearnCFDA(alpha=5.0).learn(0, 4, np.full(4, 2), pop, pop.sum(axis=1))
    assert not np.allclose(m_low.parameters[0], m_high.parameters[0])


def test_gmrf_sampling_reproducible_with_rng():
    model = {
        "cliques": [[0, 1], [2]],
        "clique_models": [
            {"mean": np.array([0.0, 1.0]), "cov": np.eye(2)},
            {"mean": np.array([2.0]), "cov": np.array([[0.5]])},
        ],
    }
    s1 = sample_gmrf_eda(model, 20, rng=np.random.default_rng(99))
    s2 = sample_gmrf_eda(model, 20, rng=np.random.default_rng(99))
    assert np.array_equal(s1, s2)


def test_model_structure_cliques_of_heterogeneous_safe():
    assert _cliques_of(np.zeros((3, 3)), 3) is None

    class Dummy:
        pass

    assert _cliques_of(Dummy(), 3) is None


def test_user_guide_v4_top_level_exports():
    for name in (
        "TreeEDAM",
        "IntFDA",
        "MkRgEDA",
        "PADA",
        "MNFDASparse",
        "MNFDAS",
        "MNFDASSparse",
        "MNFDAF",
        "GaussianFull",
        "GaussianNetworkEDA",
    ):
        assert hasattr(pateda, name), f"Missing top-level export: {name}"
