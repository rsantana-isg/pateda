"""
Exact k most probable configurations (k-MPC) of a learned model (User Guide, Sec. 5.7)

Besides sampling, a learned probabilistic model can be *queried*: ``compute_kmpc`` returns the
k most probable configurations of the model, using the algorithm that matches the model class
(univariate, tree, junction tree / factorized, or Bayesian network; Nilsson, 1998).  The
most probable configuration (MPC, k = 1) is the model's mode; EDAs can inject it, or the
top-k, into the population (see ``bayesian_tree_ising_kmap.py``).

This example learns three models of different families from the same selected population of
a Deceptive-3 problem (UMDA, Tree-EDA, EBNA), computes their 5 most probable configurations
and *verifies them against brute-force enumeration* of all 2^n configurations.

Run:
    python3 kmpc_exact_inference.py [n_blocks]

References:
    D. Nilsson (1998). An efficient algorithm for finding the M most probable configurations
        in probabilistic expert systems. Statistics and Computing 8(2).
    C. Echegoyen, A. Mendiburu, R. Santana, J. A. Lozano (2009). Analyzing the probability of
        the optimum in EDAs based on Bayesian networks. IEEE CEC 2009.
"""
import sys
import itertools
import numpy as np

from pateda import UMDA, TreeEDA, EBNA
from pateda.inference import compute_kmpc
from pateda.inference.model_logprob import model_logprob
from pateda.core.components import CacheConfig
from pateda.functions.discrete_binary.toy_functions.additive_decomposable import decep3

K = 5


def learn_model(cls, n_vars, **kw):
    """Run a few generations and return the model learned in the last one."""
    alg = cls(n_vars=n_vars, cardinality=2, fitness_func=lambda x: decep3(x, overlap=False),
              pop_size=400, n_gen=6, random_seed=5, **kw)
    _, cache = alg.run(cache_config=CacheConfig(cache_models=True))
    return cache.models[-1]


def brute_force_topk(model, n_vars, card, k):
    X = np.array(list(itertools.product([0, 1], repeat=n_vars)), dtype=int)
    lp = np.asarray(model_logprob(model, X, card)).reshape(-1)
    order = np.argsort(-lp)[:k]
    return X[order], lp[order]


if __name__ == "__main__":
    n_blocks = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    n = 3 * n_blocks
    card = np.full(n, 2)
    print(f"Deceptive-3 with {n_blocks} blocks (n = {n}); k = {K}\n")

    for name, cls, kw in [("UMDA (univariate)", UMDA, {}),
                          ("Tree-EDA (tree)", TreeEDA, {}),
                          ("EBNA (Bayesian network)", EBNA, {"max_parents": 2})]:
        model = learn_model(cls, n, **kw)
        res = compute_kmpc(model, card, K)
        ref_cfg, ref_lp = brute_force_topk(model, n, card, K)
        same = np.allclose(np.sort(res.log_probabilities)[::-1], np.sort(ref_lp)[::-1], atol=1e-8)
        print(f"{name}: algorithm = {res.method}, k found = {res.k_found}, "
              f"matches brute force: {same}")
        for cfg, lp in zip(res.configurations[:3], res.log_probabilities[:3]):
            print(f"    {''.join(map(str, cfg))}   log p = {lp:8.3f}   fitness = "
                  f"{decep3(cfg, overlap=False):.1f}")
        print()
