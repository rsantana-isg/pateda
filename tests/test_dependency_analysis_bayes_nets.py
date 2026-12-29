"""learn_bayesian_network delegates to bayes_nets (roadmap 7.1)."""
import numpy as np
import pytest

from pateda.knowledge_extraction.dependency_analysis import learn_bayesian_network


def _data(seed=0, n=300):
    rng = np.random.default_rng(seed)
    x0 = rng.integers(0, 2, n)
    x1 = np.where(rng.random(n) < 0.9, x0, 1 - x0)
    x2 = rng.integers(0, 2, n)
    x3 = np.where(rng.random(n) < 0.9, x1, 1 - x1)
    return np.column_stack([x0, x1, x2, x3])


def test_k2_identical_to_python_reference():
    P = _data()
    a = learn_bayesian_network(P, "k2", 2)
    b = learn_bayesian_network(P, "k2", 2, backend="python")
    assert a["edge_list"] == b["edge_list"]
    assert a["score"] == pytest.approx(b["score"])


@pytest.mark.parametrize("score", ["bic", "aic"])
def test_greedy_reaches_reference_score(score):
    P = _data(1)
    a = learn_bayesian_network(P, "greedy", 2, score, backend="bayes_nets")
    b = learn_bayesian_network(P, "greedy", 2, score, backend="python")
    assert a["score"] >= b["score"] - 1e-9          # at least as good a structure
    assert a["adjacency_matrix"].sum(axis=0).max() <= 2


def test_mi_tree_finds_chain_without_spurious_edges():
    P = _data(2)
    r = learn_bayesian_network(P, "mi")
    und = {tuple(sorted(e)) for e in r["edge_list"]}
    assert {(0, 1), (1, 3)} <= und or {(0, 1), (0, 3)} <= und
    assert not any(2 in e for e in und)             # independent variable stays isolated


def test_result_schema_and_invalid_args():
    r = learn_bayesian_network(_data(), "k2", 2)
    assert set(r) == {"adjacency_matrix", "edge_list", "score", "method", "n_edges"}
    with pytest.raises(ValueError):
        learn_bayesian_network(_data(), "nope")
    with pytest.raises(ValueError):
        learn_bayesian_network(_data(), "k2", backend="nope")


def test_ll_greedy_falls_back_to_python():
    r = learn_bayesian_network(_data(), "greedy", 1, "ll")
    assert r["method"] == "greedy"


@pytest.mark.parametrize("sf", ["aic", "ll"])
def test_k2_non_bic_score_matches_python(sf):
    P = _data(3)
    a = learn_bayesian_network(P, "k2", 2, score_function=sf, backend="bayes_nets")
    b = learn_bayesian_network(P, "k2", 2, score_function=sf, backend="python")
    assert a["edge_list"] == b["edge_list"]
    assert a["score"] == pytest.approx(b["score"])


def test_negative_spin_values_supported():
    P_spin = 2 * _data(4) - 1   # {-1, +1} spin encoding
    a = learn_bayesian_network(P_spin, "k2", 2, backend="bayes_nets")
    b = learn_bayesian_network(P_spin, "k2", 2, backend="python")
    assert a["edge_list"] == b["edge_list"]
