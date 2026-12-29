"""Fixed-structure BN learner for the JT_VID algorithm.

After the variable interaction detection (VID) phase discovers the problem
structure, the BN scaffold is fixed for the remainder of the run.  Each
generation only the conditional probability distributions (CPDs) are
re-estimated from the current (selected, weighted) population.

This avoids the cost of MI computation + k-tree construction + structure
scoring on every generation, since the structure was already determined by
the perturbation probes.
"""

import numpy as np

from pateda.core.components import LearningMethod
from pateda.core.models import BayesianNetworkModel


class LearnFixedScaffoldBN(LearningMethod):
    """BN learner with a pre-computed, immutable DAG structure.

    The structure (adjacency matrix and topological order) is set once at
    construction time — typically from the VID interaction matrix fed through
    ``build_mi_ktree``.  Each call to :meth:`learn` only re-estimates the CPDs
    via MLE with Laplace smoothing.

    Parameters
    ----------
    adjacency : ndarray (n, n)
        Fixed DAG adjacency matrix (``adjacency[p, c] = 1`` means p -> c).
    order : ndarray (n,)
        Topological / introduction order used to build the scaffold.
    ktree : ndarray (n, n)
        The k-tree adjacency (undirected) from which the DAG was derived.
    k : int
        Treewidth bound.
    alpha : float
        Laplace smoothing pseudo-count for CPD estimation.
    """

    def __init__(self, adjacency, order, ktree, k, alpha=1.0):
        self.adjacency = np.asarray(adjacency, dtype=int)
        self.order = np.asarray(order, dtype=int)
        self.ktree = np.asarray(ktree, dtype=int)
        self.k = int(k)
        self.alpha = float(alpha)

    def learn(self, generation, n_vars, cardinality, population, fitness, **params):
        from bayes_nets.bayesian_network import BayesianNetwork
        from pateda.learning.utils.weights import normalize_probabilities

        data = np.asarray(population, dtype=int)
        card = np.asarray(cardinality, dtype=int)
        sw = normalize_probabilities(params.get("p"), data.shape[0])

        bn = BayesianNetwork(n_vars=n_vars, cardinality=card)
        bn.set_structure(self.adjacency)
        bn.learn_parameters(data, alpha=self.alpha, sample_weights=sw)

        return BayesianNetworkModel(
            structure=self.adjacency,
            parameters=bn.cpds,
            metadata={
                "generation": generation,
                "model_type": "FixedScaffoldBN",
                "treewidth_bound": self.k,
                "order": self.order,
                "ktree": self.ktree,
                "topological_order": list(self.order),
            },
        )
