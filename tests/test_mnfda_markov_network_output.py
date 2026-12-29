"""Regression: LearnMNFDA(return_factorized=False) must yield a model that the
undirected-model consumers (SampleGibbs, MAPInference, SampleInsertMAP, KMPC,
model_logprob) can read (roadmap 2.1 item 8)."""
import numpy as np
import pytest

from pateda.core.models import MarkovNetworkModel
from pateda.inference.map_inference import MAPInference
from pateda.inference.model_logprob import model_logprob
from pateda.learning.mnfda import LearnMNFDA
from pateda.learning.mnfdag import LearnMNFDAG
from pateda.learning.mnfda_r import LearnMNFDAR
from pateda.sampling.gibbs import SampleGibbs
from pateda.sampling.map_sampling import SampleInsertMAP

N = 12
CARD = np.full(N, 2)


@pytest.fixture(scope="module")
def pop():
    rng = np.random.default_rng(0)
    p = rng.integers(0, 2, (300, N))
    for i in range(0, N, 3):                  # three perfectly coupled blocks
        p[:, i + 1] = p[:, i]
        p[:, i + 2] = p[:, i]
    return p


def _learners():
    R = np.zeros((N, N), dtype=int)
    for i in range(0, N, 3):
        R[i:i + 3, i:i + 3] = 1
    np.fill_diagonal(R, 0)
    return {
        "mnfda": lambda: LearnMNFDA(return_factorized=False),
        "mnfdag": lambda: LearnMNFDAG(return_factorized=False),
        "mnfda_r": lambda: LearnMNFDAR(interaction_matrix=R, return_factorized=False),
    }


@pytest.mark.parametrize("name", ["mnfda", "mnfdag", "mnfda_r"])
def test_markov_network_output_is_consumable(name, pop):
    model = _learners()[name]().learn(0, N, CARD, pop, None)
    assert isinstance(model, MarkovNetworkModel)
    for c, t in zip(model.structure, model.parameters):
        assert np.asarray(t).shape == tuple(int(CARD[v]) for v in c)

    # Gibbs (previously IndexError): coupled bits must agree.
    s = SampleGibbs(n_samples=60, n_iterations=20).sample(N, model, CARD)
    assert s.shape == (60, N)
    assert np.mean(s[:, 0] == s[:, 1]) > 0.9

    # MAP inference and SampleInsertMAP.
    cfg = MAPInference(cliques=list(model.structure), tables=list(model.parameters),
                       cardinalities=CARD).compute_map().configuration
    assert cfg.shape == (N,) and cfg[0] == cfg[1] == cfg[2]
    out = SampleInsertMAP(n_samples=20).sample(N, model, CARD)
    assert out.shape == (20, N)


def test_logprob_matches_factorized(pop):
    mf = LearnMNFDA(return_factorized=True).learn(0, N, CARD, pop, None)
    mn = LearnMNFDA(return_factorized=False).learn(0, N, CARD, pop, None)
    np.testing.assert_allclose(model_logprob(mf, pop[:20], CARD),
                               model_logprob(mn, pop[:20], CARD))


def test_gibbs_singleton_does_not_shadow_higher_order_clique():
    """Regression: when var_cliques[0] is a singleton (ndim=1) and var also
    belongs to a 2-clique (ndim=2) -- e.g. root of a chain from
    fda_to_markov_network -- SampleGibbs must multiply all clique potentials."""
    from pateda.learning.utils.markov_network import as_object_array, fda_to_markov_network
    from pateda.learning.utils.mnfda_fast import compute_clique_tables_fast

    rng = np.random.default_rng(1)
    pop_ch = rng.integers(0, 2, (400, 3))
    pop_ch[:, 1] = pop_ch[:, 0]
    pop_ch[:, 2] = pop_ch[:, 1]
    chain_struct = np.array([[0, 1, 0, 0], [1, 1, 0, 1], [1, 1, 1, 2]])
    card3 = np.full(3, 2)
    tables = compute_clique_tables_fast(pop_ch, chain_struct, card3)
    cliques, pots = fda_to_markov_network(chain_struct, tables, card3)
    mn = MarkovNetworkModel(structure=as_object_array(cliques), parameters=pots, metadata={})
    samples = SampleGibbs(n_samples=200, n_iterations=30).sample(3, mn, card3, rng=np.random.default_rng(2))
    assert np.mean(samples[:, 0] == samples[:, 1]) > 0.90
    assert np.mean(samples[:, 1] == samples[:, 2]) > 0.90
