"""Tests for MPC on additional model families (Problem P13).

* Markov-chain models: EXACT MPC (== brute-force argmax of the model joint).
* Mixtures of trees: APPROXIMATE MPC (argmax over the component modes under the
  mixture), verified on hand-built models with a known answer and against the
  component-MPC candidates.
"""
import itertools

import numpy as np
import pytest

from pateda.core.models import FactorizedModel, MixtureModel, MarkovNetworkModel
from pateda.inference import (
    compute_model_mpc, compute_mpc_markov_chain, compute_mpc_mixture,
    mixture_components, mixture_config_logprob, factorized_config_logprob,
)
from pateda.inference.model_mpc import _exact_factorized_mpc
from pateda.learning.utils.conversions import find_acc_card, num_convert_card
from pateda.learning.markov import LearnMarkovChain
from pateda.learning.mixture_trees import LearnMixtureTrees


def _brute_force_argmax(logprob_fn, n, card=2):
    best_v, best_x = -np.inf, None
    for x in itertools.product(range(card), repeat=n):
        v = logprob_fn(np.array(x))
        if v > best_v:
            best_v, best_x = v, np.array(x)
    return best_x


def _independent_component(marginals):
    """A tree/factorized model of independent variables: one root clique per var
    (structure row [0, 1, var]) with the given 1-D marginal tables."""
    n = len(marginals)
    structure = np.array([[0, 1, i] for i in range(n)], dtype=int)
    tables = [np.asarray(m, dtype=float) for m in marginals]
    return FactorizedModel(structure=structure, parameters=tables)


# --------------------------------------------------------------------------- #
# Markov chain — EXACT
# --------------------------------------------------------------------------- #
def test_markov_chain_handbuilt_known_mpc():
    # First-order chain over 3 binary vars engineered so the MPC is all-ones:
    # root marginal over (0,1) peaks at (1,1); each conditional prefers x_i=1.
    card = np.full(3, 2)
    acc = find_acc_card(2, np.array([2, 2]))
    root = np.full(4, 0.1)
    root[num_convert_card(np.array([1, 1]), 2, acc)] = 0.7   # peak at (1,1)
    cond = np.array([[0.2, 0.8], [0.3, 0.7]])               # both rows prefer col 1
    structure = np.array([
        [0, 2, 0, 1],      # root clique over vars 0,1
        [1, 1, 1, 2],      # P(x2 | x1)
    ], dtype=int)
    model = FactorizedModel(structure=structure, parameters=[root, cond])
    x = compute_mpc_markov_chain(model, card)
    assert np.array_equal(x, np.array([1, 1, 1]))
    # exactness: equals brute-force argmax of the model joint
    x_bf = _brute_force_argmax(
        lambda z: factorized_config_logprob(structure, [root, cond], card, z), 3)
    assert np.array_equal(x, x_bf)


def test_markov_chain_learned_is_exact():
    rng = np.random.default_rng(1)
    n = 8
    card = np.full(n, 2)
    anchor = rng.integers(0, 2, size=(200, 1))
    pop = np.concatenate([(anchor + (rng.random((200, 1)) < 0.15)) % 2
                          for _ in range(n)], axis=1).astype(int)
    model = LearnMarkovChain(k=1).learn(0, n, card, pop, None)
    x = compute_mpc_markov_chain(model, card)
    x_bf = _brute_force_argmax(
        lambda z: factorized_config_logprob(model.structure, model.parameters, card, z), n)
    assert np.array_equal(x, x_bf)          # exact
    assert np.array_equal(compute_model_mpc(model, card), x)   # dispatcher agrees


# --------------------------------------------------------------------------- #
# Mixture of trees — APPROXIMATE (argmax over component modes)
# --------------------------------------------------------------------------- #
def test_mixture_handbuilt_known_choice():
    # Component A peaks at all-zeros (strong), component B at all-ones (weaker).
    # Under a 50/50 mixture the all-zeros mode wins (worked out by hand).
    n = 4
    card = np.full(n, 2)
    compA = _independent_component([[0.9, 0.1]] * n)   # MPC = 0000, P=0.9^4
    compB = _independent_component([[0.4, 0.6]] * n)   # MPC = 1111, P=0.6^4
    model = MixtureModel(
        structure=[compA.structure, compB.structure],
        parameters={"components": [compA.parameters, compB.parameters],
                    "weights": np.array([0.5, 0.5])})
    x, chosen, scores = compute_mpc_mixture(model, card, return_details=True)
    assert np.array_equal(x, np.zeros(n, dtype=int))    # all-zeros mode chosen
    assert chosen == 0


def test_mixture_returns_argmax_over_component_modes():
    rng = np.random.default_rng(2)
    n = 8
    card = np.full(n, 2)
    anchor = rng.integers(0, 2, size=(200, 1))
    pop = np.concatenate([(anchor + (rng.random((200, 1)) < 0.2)) % 2
                          for _ in range(n)], axis=1).astype(int)
    model = LearnMixtureTrees(n_components=3).learn(0, n, card, pop, None)
    x, chosen, scores = compute_mpc_mixture(model, card, return_details=True)

    comps = mixture_components(model)
    candidates = [_exact_factorized_mpc(c.structure, c.parameters, card)
                  for c in comps]
    cand_scores = [mixture_config_logprob(model, card, c) for c in candidates]
    # returned = argmax over component modes under the mixture score
    assert chosen == int(np.argmax(cand_scores))
    assert np.array_equal(x, candidates[chosen])
    assert np.isclose(scores[chosen], max(cand_scores))
    # each candidate is that component's exact MPC
    for j, c in enumerate(comps):
        assert np.array_equal(candidates[j],
                              _exact_factorized_mpc(c.structure, c.parameters, card))
    assert np.array_equal(compute_model_mpc(model, card), x)


# --------------------------------------------------------------------------- #
# Scoring helper sanity + dispatcher errors
# --------------------------------------------------------------------------- #
def test_factorized_logprob_normalizes_to_one():
    # A valid tree/factorized model's joint must sum to 1 over all configurations.
    n = 5
    card = np.full(n, 2)
    comp = _independent_component([[0.3, 0.7], [0.5, 0.5], [0.8, 0.2],
                                   [0.1, 0.9], [0.6, 0.4]])
    total = sum(np.exp(factorized_config_logprob(comp.structure, comp.parameters,
                                                 card, np.array(x)))
                for x in itertools.product(range(2), repeat=n))
    assert np.isclose(total, 1.0)


def test_dispatcher_rejects_markov_network():
    model = MarkovNetworkModel(structure=np.array([[0, 1]], dtype=object),
                               parameters=[np.ones((2, 2))])
    with pytest.raises(NotImplementedError):
        compute_model_mpc(model, np.full(2, 2))
