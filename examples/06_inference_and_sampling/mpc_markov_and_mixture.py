"""Most-probable configuration (MPC) for Markov-chain and mixture-of-trees models.

Problem P13 extends MPC beyond factorized / BN / junction-tree models:

* **Markov chain** (``LearnMarkovChain``) — the MPC is **exact** (a k-order chain has
  treewidth k, so junction-tree max-product is always tractable).
* **Mixture of trees** (``LearnMixtureTrees``) — the MPC is **approximate**: compute
  the exact MPC of each component, then output the one with the highest probability
  under the full mixture (``argmax_j Σ_l λ_l P_l(x_j*)``).

Both are usable through the same dispatcher ``compute_model_mpc(model, cardinality)``.

Run::

    python3 examples/06_inference_and_sampling/mpc_markov_and_mixture.py            # defaults (n=12)
    python3 examples/06_inference_and_sampling/mpc_markov_and_mixture.py 20
"""
import sys

import numpy as np

from pateda.learning.markov import LearnMarkovChain
from pateda.learning.mixture_trees import LearnMixtureTrees
from pateda.inference import (
    compute_model_mpc, compute_mpc_markov_chain, compute_mpc_mixture,
    factorized_config_logprob, mixture_config_logprob, mixture_components,
)
from pateda.inference.model_mpc import _exact_factorized_mpc


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    card = np.full(n, 2)
    rng = np.random.default_rng(42)

    # A structured selected population (correlated bits) so the learned models are
    # non-trivial: a shared "signal" bit with 15% per-variable noise.
    signal = rng.integers(0, 2, size=(300, 1))
    pop = np.concatenate([(signal + (rng.random((300, 1)) < 0.15)) % 2
                          for _ in range(n)], axis=1).astype(int)

    print(f"Variables: {n}   selected population: {pop.shape[0]} rows\n")

    # --- Markov chain: EXACT MPC ----------------------------------------------
    chain = LearnMarkovChain(k=1).learn(0, n, card, pop, None)
    x_chain = compute_mpc_markov_chain(chain, card)
    logp = factorized_config_logprob(chain.structure, chain.parameters, card, x_chain)
    print("Markov chain (EXACT):")
    print(f"  MPC      = {x_chain.tolist()}")
    print(f"  log P    = {logp:.3f}")
    print(f"  via dispatcher matches: {np.array_equal(compute_model_mpc(chain, card), x_chain)}\n")

    # --- Mixture of trees: APPROXIMATE MPC ------------------------------------
    mixture = LearnMixtureTrees(n_components=3).learn(0, n, card, pop, None)
    x_mix, chosen, scores = compute_mpc_mixture(mixture, card, return_details=True)
    comps = mixture_components(mixture)
    print("Mixture of 3 trees (APPROXIMATE — best component mode under the mixture):")
    for j, c in enumerate(comps):
        xj = _exact_factorized_mpc(c.structure, c.parameters, card)
        mark = "  <-- chosen" if j == chosen else ""
        print(f"  component {j}: MPC log-mixture-score = {scores[j]:.3f}{mark}")
    print(f"  approximate mixture MPC = {x_mix.tolist()}  (component {chosen})")
    print(f"  mixture log-score       = {mixture_config_logprob(mixture, card, x_mix):.3f}")


if __name__ == "__main__":
    main()
