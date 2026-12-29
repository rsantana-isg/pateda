"""
Model operators: transforming a learned model (User Guide, Sec. 12.1)

Besides the primary components, pateda.pipelines provides operators that act on a *learned
model* before it is sampled:

* MODMOD (model modifier): returns a new, usually simpler, model of the same family --
    - ``prune_factorized(model, K)`` marginalizes every clique down to at most K variables,
    - ``tree_to_forest(model, cut_fraction)`` cuts the weakest tree edges into a forest,
    - ``tree_to_malign(model)`` keeps only the *malign* tree edges (those whose interaction
      changes the child's conditional mode) -- a model-level Tree-EDA-M;
* MODCONV (model conversor): changes the model type so that a different sampler can consume
  it -- ``bn_to_factorized`` turns a Bayesian network into an equivalent factorized model.

The script learns a tree and a Bayesian network from the same selected population of a
Deceptive-3 problem, applies each operator, and reports the number of dependency edges of the
resulting model together with the mean fitness of 2000 samples drawn from it.  The converted
Bayesian network is sampled with the *factorized* sampler and matches direct network sampling.

Run:
    python3 model_operators_modmod_modconv.py

References:
    R. Santana, P. Larranaga, J. A. Lozano (2005). Interactions and dependencies in estimation
        of distribution algorithms. IEEE CEC 2005.  (malign interactions, Tree-EDA-M)
    H. Muehlenbein and T. Mahnig (1999). FDA -- A scalable evolutionary algorithm for the
        optimization of additively decomposed functions. Evolutionary Computation 7(4).
"""
import numpy as np

from pateda.learning import LearnTreeModel, LearnEBNA
from pateda.sampling import SampleFDA
from pateda.sampling.bayesian_network import SampleBayesianNetwork
from pateda.pipelines.model_operators import (
    prune_factorized, tree_to_forest, tree_to_malign, bn_to_factorized,
)
from pateda.functions.discrete_binary.toy_functions.additive_decomposable import decep3

N = 24
CARD = np.full(N, 2)
N_SAMPLES = 2000


def fitness(x):
    return decep3(x, overlap=False)


def n_dependencies(model):
    """Number of conditional cliques (variables with at least one parent)."""
    rows = [np.asarray(r) for r in model.structure]
    return int(sum(1 for r in rows if int(r[0]) > 0))


def mean_fitness(model, sampler):
    pop = sampler.sample(N, model, CARD)
    return float(np.mean([fitness(x) for x in pop]))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # Selected population: the best half of a random population (truncation selection).
    pop = rng.integers(0, 2, (3000, N))   # initial random population
    f = np.array([fitness(x) for x in pop])
    sel = pop[np.argsort(-f)[:1500]]
    sel_f = np.array([fitness(x) for x in sel])

    tree = LearnTreeModel().learn(0, N, CARD, sel, sel_f)
    bn = LearnEBNA(max_parents=2).learn(0, N, CARD, sel, sel_f)
    fda = SampleFDA(n_samples=N_SAMPLES)

    print(f"Deceptive-3 (n = {N}); samples per model = {N_SAMPLES}\n")
    print(f"{'Model':<42}{'dependencies':>13}{'mean fitness':>14}")
    print("-" * 69)

    rows = [("Tree (learned)", tree, fda),
            ("  tree_to_forest(cut_fraction=0.5)", tree_to_forest(tree, cut_fraction=0.5,
                                                                 rng=np.random.default_rng(1)), fda),
            ("  tree_to_malign", tree_to_malign(tree), fda)]
    for name, m, s in rows:
        print(f"{name:<42}{n_dependencies(m):>13}{mean_fitness(m, s):>14.3f}")

    bn_fact = bn_to_factorized(bn)
    print(f"{'Bayesian network (EBNA, sampled by BN)':<42}{'':>13}"
          f"{mean_fitness(bn, SampleBayesianNetwork(n_samples=N_SAMPLES)):>14.3f}")
    print(f"{'  bn_to_factorized (sampled by SampleFDA)':<42}{n_dependencies(bn_fact):>13}"
          f"{mean_fitness(bn_fact, fda):>14.3f}")
    print(f"{'  prune_factorized(K=2)':<42}{n_dependencies(prune_factorized(bn_fact, K=2)):>13}"
          f"{mean_fitness(prune_factorized(bn_fact, K=2), fda):>14.3f}")
