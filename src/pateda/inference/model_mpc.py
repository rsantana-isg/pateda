"""Most-probable-configuration (MPC) for additional model families (Problem P13).

Extends the MPC machinery beyond the non-overlapping factorizations / BNs /
junction trees that already had it (``inference.max_product_mpc``,
``sampling.fda_mpc``) to:

* **Markov-chain models** (``LearnMarkovChain`` -> :class:`FactorizedModel`):
  **EXACT** MPC. A k-order Markov chain is a factorization of treewidth k, so exact
  junction-tree max-product is always tractable.
* **Mixtures of trees / mixtures of factorized models**
  (``LearnMixtureTrees`` -> :class:`MixtureModel`): **APPROXIMATE** MPC, using the
  scheme in the problem statement — compute the exact MPC of each component, then
  output the single-component MPC with the highest probability *under the full
  mixture*. This is the mixture-MAP restricted to the k component modes; the true
  mixture MAP can lie elsewhere, so the result is a principled approximation.

A single dispatcher, :func:`compute_model_mpc`, routes any supported model to the
right routine (exact where possible, approximate otherwise), mirroring how
``sampling.fda_mpc.compute_mpc`` is used for factorized models. Each routine's
docstring states explicitly whether it is exact or approximate. See
``docs/mpc_extension_analysis.md`` for the full model-by-model classification.
"""

from typing import List, Optional, Tuple

import numpy as np

from pateda.core.models import (
    Model,
    FactorizedModel,
    TreeModel,
    MixtureModel,
    BayesianNetworkModel,
    MarkovNetworkModel,
)
from pateda.inference.max_product_mpc import max_product_mpc, MPCIntractable
from pateda.learning.utils.conversions import find_acc_card, num_convert_card


# --------------------------------------------------------------------------- #
# Scoring: log-probability of a full configuration under a factorized model
# --------------------------------------------------------------------------- #
def factorized_config_logprob(
    structure: np.ndarray,
    tables: List[np.ndarray],
    cardinality: np.ndarray,
    x: np.ndarray,
) -> float:
    """Log-probability ``log P(x)`` of configuration ``x`` under a factorized /
    tree model in the FDA clique format ``[n_overlap, n_new, overlap..., new...]``.

    The joint is the product of the per-clique (marginal / conditional) table
    entries selected by ``x`` — exact for a tree or any non-overlapping / chain
    factorization whose tables are a valid factorization of the joint. Zeros are
    floored to a tiny value so the log is finite.
    """
    cardinality = np.asarray(cardinality)
    x = np.asarray(x, dtype=int)
    tiny = 1e-300
    total = 0.0
    for c in range(structure.shape[0]):
        n_overlap = int(structure[c, 0])
        n_new = int(structure[c, 1])
        overlap_vars = structure[c, 2:2 + n_overlap].astype(int)
        new_vars = structure[c, 2 + n_overlap:2 + n_overlap + n_new].astype(int)
        new_idx = num_convert_card(x[new_vars], n_new,
                                   find_acc_card(n_new, cardinality[new_vars]))
        table = np.asarray(tables[c])
        if n_overlap == 0:
            p = float(table.ravel()[new_idx])
        else:
            overlap_idx = num_convert_card(
                x[overlap_vars], n_overlap,
                find_acc_card(n_overlap, cardinality[overlap_vars]))
            p = float(table[overlap_idx, new_idx])
        total += np.log(max(p, tiny))
    return total


def _exact_factorized_mpc(structure, tables, cardinality) -> np.ndarray:
    """Exact MPC of one factorized/tree component by junction-tree max-product,
    trying min_degree then min_fill; for trees/chains this always succeeds."""
    for order in ("min_degree", "min_fill"):
        try:
            x, _ = max_product_mpc(structure, tables, cardinality,
                                   order_method=order)
            return x
        except MPCIntractable:
            continue
    # Extremely dense component (should not happen for trees/chains): fall back to
    # the greedy single-forward-pass MPC (lazy import avoids an import cycle).
    from pateda.sampling.fda_mpc import compute_mpc_factorized
    return compute_mpc_factorized(len(cardinality),
                                  FactorizedModel(structure=structure,
                                                  parameters=tables),
                                  cardinality)


# --------------------------------------------------------------------------- #
# Markov-chain models  (EXACT)
# --------------------------------------------------------------------------- #
def compute_mpc_markov_chain(
    model: FactorizedModel, cardinality: np.ndarray, n_vars: Optional[int] = None
) -> np.ndarray:
    """**EXACT** MPC of a Markov-chain model (``LearnMarkovChain``).

    A k-order Markov chain is a :class:`FactorizedModel` of treewidth k, so exact
    junction-tree max-product is tractable regardless of the number of variables.
    Returns a 1-D int array of length ``n_vars``.
    """
    cardinality = np.asarray(cardinality)
    if model.metadata.get("sparse"):
        raise NotImplementedError(
            "MPC of a sparse Markov chain (LearnMarkovChain(sparse=...)) is not supported; "
            "use the dense model for the exact MPC.")
    return _exact_factorized_mpc(model.structure, model.parameters, cardinality)


# --------------------------------------------------------------------------- #
# Mixtures of trees / factorized models  (APPROXIMATE)
# --------------------------------------------------------------------------- #
def mixture_components(model: MixtureModel) -> List[FactorizedModel]:
    """Reconstruct the mixture's components as :class:`FactorizedModel` objects
    (structure per component + its parameter tables)."""
    structures = model.structure
    comp_params = model.parameters["components"]
    return [FactorizedModel(structure=structures[j], parameters=comp_params[j])
            for j in range(len(structures))]


def mixture_config_logprob(
    model: MixtureModel, cardinality: np.ndarray, x: np.ndarray
) -> float:
    """Log mixture probability ``log Σ_j λ_j P_j(x)`` of configuration ``x`` under a
    :class:`MixtureModel` of factorized/tree components (numerically stable)."""
    weights = np.asarray(model.parameters["weights"], dtype=float)
    comps = mixture_components(model)
    terms = np.array([
        np.log(max(float(weights[j]), 1e-300))
        + factorized_config_logprob(c.structure, c.parameters, cardinality, x)
        for j, c in enumerate(comps)
    ])
    m = float(np.max(terms))
    return m + float(np.log(np.sum(np.exp(terms - m))))


def compute_mpc_mixture(
    model: MixtureModel, cardinality: np.ndarray, n_vars: Optional[int] = None,
    return_details: bool = False,
) -> np.ndarray:
    """**APPROXIMATE** MPC of a mixture of trees / factorized models.

    Implements the scheme from the problem statement: compute the *exact* MPC
    ``x_j*`` of each component ``j`` (each is a tree -> tractable), then return the
    candidate with the highest probability **under the full mixture**
    ``argmax_j Σ_l λ_l P_l(x_j*)``.

    This is the mixture MAP *restricted to the component modes*; the true mixture
    MAP may lie at a configuration that is not the mode of any single component, so
    the result is a principled approximation (never worse than the best single
    component's mode under the mixture score).

    With ``return_details=True`` returns ``(x_star, chosen_component, scores)``
    where ``scores[j] = log Σ_l λ_l P_l(x_j*)``.
    """
    cardinality = np.asarray(cardinality)
    comps = mixture_components(model)
    candidates = [_exact_factorized_mpc(c.structure, c.parameters, cardinality)
                  for c in comps]
    scores = np.array([mixture_config_logprob(model, cardinality, x)
                       for x in candidates])
    best = int(np.argmax(scores))
    x_star = candidates[best]
    if return_details:
        return x_star, best, scores
    return x_star


# --------------------------------------------------------------------------- #
# Dispatcher
# --------------------------------------------------------------------------- #
def compute_model_mpc(
    model: Model, cardinality: np.ndarray, n_vars: Optional[int] = None
) -> np.ndarray:
    """Most-probable configuration of ``model``, dispatching on its type.

    * :class:`FactorizedModel` / :class:`TreeModel` (incl. Markov chains) — **exact**
      (junction-tree max-product; graceful greedy fallback only if genuinely too
      dense for exact inference).
    * :class:`MixtureModel` (mixtures of trees) — **approximate**
      (:func:`compute_mpc_mixture`).
    * :class:`BayesianNetworkModel` — **exact** when the treewidth is tractable
      (delegates to ``sampling.bounded_bn_mpc.mpc_from_bn``).

    Continuous Gaussian / GMRF models return their mode and Gaussian mixtures their
    *component mode* (:func:`pateda.inference.continuous_logprob.continuous_mpc`).

    Raises ``NotImplementedError`` for models without a supported MPC
    (:class:`MarkovNetworkModel` / MOA — undirected region factorization — and
    continuous mixtures); see ``docs/mpc_extension_analysis.md``.
    """
    from pateda.inference.continuous_logprob import continuous_mpc, is_continuous_model
    if is_continuous_model(model):
        return continuous_mpc(model)
    cardinality = np.asarray(cardinality)
    if n_vars is None:
        n_vars = len(cardinality)

    if isinstance(model, MixtureModel):
        return compute_mpc_mixture(model, cardinality, n_vars)
    if isinstance(model, (FactorizedModel, TreeModel)):
        return _exact_factorized_mpc(model.structure, model.parameters, cardinality)
    if isinstance(model, BayesianNetworkModel):
        from pateda.sampling.bounded_bn_mpc import mpc_from_bn
        return mpc_from_bn(n_vars, model, cardinality)
    if isinstance(model, MarkovNetworkModel):
        raise NotImplementedError(
            "Exact MPC for MarkovNetworkModel (MOA) is not implemented: its "
            "region/junction-graph factorization means the product of clique "
            "potentials is not the joint, so plain max-product would be wrong. "
            "See docs/mpc_extension_analysis.md for the region-graph route.")
    raise NotImplementedError(
        f"No MPC routine for model type {type(model).__name__}; see "
        "docs/mpc_extension_analysis.md.")
