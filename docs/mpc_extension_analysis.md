# Extending Most-Probable-Configuration (MPC) to more models (Problem P13)

MPC (a.k.a. MAP / MPE) is the highest-probability configuration of a learned model.
pateda already computes it exactly for **non-overlapping / MN-FDA factorizations**,
**Bayesian networks**, and **junction trees** (`inference/max_product_mpc.py`,
`inference/kmpc.py`, `inference/map_inference.py`; `sampling/fda_mpc.py`,
`sampling/map_sampling.py`, `sampling/kmap_sampling.py`). This note (a) classifies every
other model family by whether an **exact** or a principled **approximate** MPC is
feasible, and (b) records what was implemented.

## Key fact used throughout

The exact engine `inference.max_product_mpc.max_product_mpc(structure, tables, card)` is
**junction-tree max-product variable elimination**: it computes the exact MPC of *any*
factorization given as (clique, potential) factors, in time exponential in the
**treewidth** (with `MPCIntractable` raised, not an OOM, when the treewidth is too high).
So "does an exact MPC exist and is it tractable?" reduces to "can the model be written as
a product of clique factors, and is its treewidth small?".

## 1. Classification of every model family

| Model family (learner → model) | Exact MPC? | Verdict | Reason |
|---|---|---|---|
| UMDA/FDA/CFDA/CUMDA, MN-FDA, affinity (→ `FactorizedModel`) | yes | **exact** (already) | non-overlapping / MN-FDA factorization; `sampling.fda_mpc.compute_mpc` (max-product, greedy fallback if dense) |
| Tree / MIMIC (→ `TreeModel`) | yes | **exact** (already) | treewidth 1 |
| EBNA/BOA/LFDA/`JT_*`, PADA (→ `BayesianNetworkModel`) | yes if treewidth low | **exact when tractable** (already, incl. `JT_*` via `sampling/bounded_bn_mpc.py`) | BN family factors; unbounded BNs may hit `MPCIntractable` |
| **Markov-chain** (`LearnMarkovChain` → `FactorizedModel`) | yes | **EXACT — implemented** | a k-order chain is a factorization of treewidth k; always tractable |
| **Mixture of trees** (`LearnMixtureTrees` → `MixtureModel`) | no (mixture MAP is NP-hard in general) | **APPROXIMATE — implemented** | component-mode scheme below |
| MOA / regularized Markov net (→ `MarkovNetworkModel`) | not via plain max-product | **exact infeasible as-is (future: region max-product)** | its region/junction-graph factorization means ∏ clique *potentials* ≠ the joint (overlaps are double-counted), so max-product over the raw potentials would give a wrong argmax; the correct route is region-graph / Kikuchi max-product, out of scope here |
| Mixture of Gaussians (`→ MixtureModel`, continuous) | — | **approximate (continuous, not implemented)** | continuous domain; MPC = argmax of the mixture density; the component-mode scheme applies with component means as candidates, but this is a *continuous* MPC unrelated to the discrete engine |
| Univariate/multivariate Gaussian (`→ GaussianModel`) | yes (trivially) | **exact but out of scope** | the mode of a Gaussian is its mean; a one-liner, not part of the discrete MPC machinery |

## 2. What was implemented (`inference/model_mpc.py`)

Exposed from `pateda.inference` and usable the same way as the existing MPC routines:

* **`compute_mpc_markov_chain(model, cardinality)` — EXACT.** A Markov-chain
  `FactorizedModel` has treewidth = chain order, so junction-tree max-product is exact and
  cheap. Thin, clearly-named wrapper over the exact factorized MPC.
* **`compute_mpc_mixture(model, cardinality, return_details=…)` — APPROXIMATE.** The scheme
  from the problem statement: compute the exact MPC `x_j*` of each component (each is a
  tree → tractable), then return `argmax_j Σ_l λ_l P_l(x_j*)` — the candidate with the
  highest probability **under the full mixture**. This is the mixture MAP *restricted to
  the k component modes*; the true mixture MAP can lie at a point that is no single
  component's mode, so the result is a principled approximation (it is never worse, under
  the mixture score, than the best component mode). `return_details=True` also returns the
  chosen component index and the per-candidate mixture log-scores.
* **`compute_model_mpc(model, cardinality)` — dispatcher.** Routes `FactorizedModel`/
  `TreeModel` (incl. Markov chains) → exact, `MixtureModel` → approximate,
  `BayesianNetworkModel` → exact-when-tractable (`bounded_bn_mpc.mpc_from_bn`), and raises
  `NotImplementedError` with a pointer here for `MarkovNetworkModel` (MOA) and continuous
  mixtures.
* Helpers: `factorized_config_logprob` (log P(x) under a tree/factorized model),
  `mixture_config_logprob` (log Σ_j λ_j P_j(x), numerically stable),
  `mixture_components` (reconstruct components as `FactorizedModel`s).

Each routine's docstring states explicitly whether it is **exact** or **approximate**.

## 3. Correctness evidence

`tests/test_model_mpc.py`:
* **Markov chain** — on hand-built chains and on learned chains, the computed MPC equals
  the brute-force argmax of the model joint over all `2^n` configurations (exactness).
* **Mixture of trees** — the returned configuration is exactly `argmax_j` (mixture score of
  component `j`'s exact MPC), each candidate is verified to be the corresponding
  component's exact MPC, and on a hand-built 2-component mixture the chosen mode is the
  known better one.
* **Dispatcher** — returns the same result as the specific routines and raises
  `NotImplementedError` for `MarkovNetworkModel`.

Example: `examples/mpc_markov_and_mixture.py`.

## 4. Notes / future work

* **MOA / Markov nets:** an exact MPC needs region-graph (Kikuchi) or junction-graph
  max-product that respects the overlap-corrected factorization — a natural follow-up
  aligned with the Kikuchi EDA task (P9).
* **Mixture of Gaussians:** the same component-mode approximation transfers to the
  continuous case (candidates = component means, score = mixture density), but belongs
  with the continuous-model tooling, not the discrete max-product engine.
