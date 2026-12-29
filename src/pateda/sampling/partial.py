"""
Partial Sampling for Discrete EDAs

Implements partial sampling for factorized distribution models (FDA, UMDA, Tree-EDA,
MN-FDA, MN-FDAG, MK-EDA, etc.).

In partial sampling, a template solution is provided where some positions are fixed
(non-NaN) and others are marked with NaN to indicate they should be sampled from the
model.

Algorithm:
1. Receive a template (or population of templates) where NaN positions are to be
   sampled and non-NaN positions are kept fixed.
2. Process cliques in topological order (root nodes first):
   a. If a position's template value is non-NaN: keep it as-is.
   b. If a position's template value is NaN: sample it from the conditional
      distribution given any already-fixed or previously-sampled parent variables.

This method works for:
- UMDA: each variable is independent, NaN positions sampled from univariate marginals.
- Tree-EDA / MK-EDA: sampling follows tree order from root; root NaN → marginal,
  child NaN → conditional on parent (whether fixed from template or sampled earlier).
- MN-FDA / MN-FDAG: same logic applies via the FactorizedModel clique structure.

References:
- Mühlenbein, H., & Paass, G. (1996). "From recombination of genes to the
  estimation of distributions I. Binary parameters." PPSN IV, pp. 178-187.
- Santana, R. (2003). "A Markov network based factorized distribution algorithm
  for optimization." ECML 2003.
"""

from typing import Any, List, Optional, Union
import numpy as np

from pateda.core.components import SamplingMethod
from pateda.core.models import Model, FactorizedModel, BayesianNetworkModel
from pateda.learning.utils.conversions import (
    find_acc_card,
    index_convert_card,
    num_convert_card,
)


class SamplePartialFDA(SamplingMethod):
    """
    Partial sampling from a Factorized Distribution Algorithm (FDA) model.

    A template solution (or population of templates) is provided where NaN values
    mark positions to be sampled from the model.  Non-NaN positions are kept fixed.

    Cliques are processed in topological order so that parent values — whether
    fixed by the template or sampled in an earlier clique — are always available
    when a child is sampled.

    Compatible with any EDA that produces a FactorizedModel:
    - UMDA (univariate independent cliques, n_overlap=0, n_new=1 per clique)
    - Tree-EDA / MK-EDA (tree cliques, n_overlap=1, n_new=1 per non-root clique)
    - MN-FDA / MN-FDAG (Markov-network cliques, possibly n_new>1)

    Attributes:
        n_samples: Default number of individuals to generate.
    """

    def __init__(self, n_samples: int):
        """
        Initialize partial FDA sampling.

        Args:
            n_samples: Default number of individuals to sample.
        """
        self.n_samples = n_samples

    def sample(
        self,
        n_vars: int,
        model: Model,
        cardinality: np.ndarray,
        aux_pop: Optional[np.ndarray] = None,
        aux_fitness: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> np.ndarray:
        """
        Partially sample a new population from an FDA model.

        Args:
            n_vars: Number of variables.
            model: FactorizedModel to sample from.
            cardinality: Variable cardinalities, shape (n_vars,).
            aux_pop: Template(s) containing NaN at positions to be sampled.
                     Accepted shapes:
                     - ``(n_vars,)``  – a single template reused for every sample.
                     - ``(n_samples, n_vars)`` – one template per output individual.
                     - ``None`` – all positions are NaN (equivalent to standard
                       full sampling via :class:`SampleFDA`).
            aux_fitness: Not used; present for interface compatibility.
            rng: Optional random-number generator.
            **params: Keyword overrides:
                      - ``n_samples`` (int): override ``self.n_samples``.

        Returns:
            Sampled population of shape ``(n_samples, n_vars)``.

        Raises:
            TypeError: If *model* is not a :class:`FactorizedModel`.
            ValueError: If ``aux_pop`` has an incompatible shape.
            RuntimeError: If any variable remains unassigned after processing all
                          cliques (indicates a mis-ordered or incomplete model).
        """
        if rng is None:
            rng = np.random.default_rng()

        if not isinstance(model, FactorizedModel):
            raise TypeError(f"Expected FactorizedModel, got {type(model)}")

        n_samples = params.get("n_samples", self.n_samples)
        cliques = model.structure
        tables = model.parameters
        n_cliques = cliques.shape[0]

        # ------------------------------------------------------------------
        # Build float templates: NaN = sample, non-NaN = keep fixed
        # ------------------------------------------------------------------
        if aux_pop is None:
            # All positions NaN → standard full sampling
            templates = np.full((n_samples, n_vars), np.nan)
        elif aux_pop.ndim == 1:
            if aux_pop.shape[0] != n_vars:
                raise ValueError(
                    f"1-D aux_pop must have length n_vars={n_vars}, "
                    f"got {aux_pop.shape[0]}"
                )
            templates = np.tile(aux_pop.astype(float), (n_samples, 1))
        else:
            if aux_pop.shape[1] != n_vars:
                raise ValueError(
                    f"2-D aux_pop must have {n_vars} columns, "
                    f"got {aux_pop.shape[1]}"
                )
            if aux_pop.shape[0] != n_samples:
                raise ValueError(
                    f"Number of templates ({aux_pop.shape[0]}) "
                    f"does not match n_samples ({n_samples})"
                )
            templates = aux_pop.astype(float)

        # ------------------------------------------------------------------
        # Initialize output: fixed values copied from template, NaN → -1
        # ------------------------------------------------------------------
        new_pop = np.full((n_samples, n_vars), -1, dtype=int)
        fixed_mask = ~np.isnan(templates)          # shape (n_samples, n_vars)
        new_pop[fixed_mask] = templates[fixed_mask].astype(int)

        # ------------------------------------------------------------------
        # Process cliques in topological order
        # ------------------------------------------------------------------
        for c in range(n_cliques):
            n_overlap = int(cliques[c, 0])
            n_new = int(cliques[c, 1])

            overlap_vars = (
                cliques[c, 2 : 2 + n_overlap].astype(int)
                if n_overlap > 0
                else np.array([], dtype=int)
            )
            new_vars = cliques[c, 2 + n_overlap : 2 + n_overlap + n_new].astype(int)
            table = tables[c]

            new_card = cardinality[new_vars]
            new_acc_card = find_acc_card(n_new, new_card)

            # Pre-compute overlap lookup structures (only once per clique)
            if n_overlap > 0:
                overlap_card = cardinality[overlap_vars]
                overlap_acc_card = find_acc_card(n_overlap, overlap_card)
            else:
                overlap_acc_card = np.array([], dtype=int)

            for j in range(n_samples):
                # Identify which of the new_vars need to be sampled
                nan_positions = new_pop[j, new_vars] == -1  # True → needs sampling

                if not np.any(nan_positions):
                    # All new_vars already fixed by template; nothing to do
                    continue

                # Get overlap variable values (must all be assigned by now)
                if n_overlap > 0:
                    overlap_vals = new_pop[j, overlap_vars]
                    if np.any(overlap_vals == -1):
                        # Overlap vars not yet assigned — clique ordering issue;
                        # skip and leave unsampled (will raise RuntimeError below)
                        continue
                    k = num_convert_card(overlap_vals, n_overlap, overlap_acc_card)
                    joint_probs = table[k, :].copy()
                else:
                    joint_probs = table.ravel().copy()

                if np.all(nan_positions):
                    # --------------------------------------------------------
                    # All new_vars are NaN: standard conditional sampling
                    # --------------------------------------------------------
                    prob_sum = np.sum(joint_probs)
                    if prob_sum > 0:
                        joint_probs /= prob_sum
                    else:
                        joint_probs = np.ones(len(joint_probs)) / len(joint_probs)

                    cumsum = np.cumsum(joint_probs)
                    idx = int(np.searchsorted(cumsum, rng.random()))
                    idx = min(idx, len(joint_probs) - 1)

                    var_values = index_convert_card(idx, n_new, new_acc_card)
                    new_pop[j, new_vars] = var_values

                else:
                    # --------------------------------------------------------
                    # Mixed case: some new_vars fixed, some NaN
                    # Marginalise over fixed positions to sample only NaN ones.
                    # --------------------------------------------------------
                    # The flat table uses LSB-first (little-endian) indexing:
                    #   flat_idx = v0*1 + v1*card0 + v2*card0*card1 + ...
                    # This matches numpy F-order (Fortran/column-major), so
                    # we must reshape AND ravel with order='F' to keep axes
                    # aligned with the acc_card convention used throughout.
                    shape = tuple(new_card)
                    probs_tensor = joint_probs.reshape(shape, order='F')

                    # Slice out the fixed-variable dimensions
                    slices = [slice(None)] * n_new
                    for pos in np.where(~nan_positions)[0]:
                        slices[pos] = int(new_pop[j, new_vars[pos]])

                    marginal = probs_tensor[tuple(slices)].ravel(order='F')

                    prob_sum = np.sum(marginal)
                    if prob_sum > 0:
                        marginal /= prob_sum
                    else:
                        marginal = np.ones(len(marginal)) / len(marginal)

                    cumsum = np.cumsum(marginal)
                    idx = int(np.searchsorted(cumsum, rng.random()))
                    idx = min(idx, len(marginal) - 1)

                    nan_new_vars = new_vars[nan_positions]
                    nan_new_card = cardinality[nan_new_vars]
                    nan_acc_card = find_acc_card(len(nan_new_vars), nan_new_card)
                    var_values = index_convert_card(idx, len(nan_new_vars), nan_acc_card)
                    new_pop[j, nan_new_vars] = var_values

        # ------------------------------------------------------------------
        # Sanity check: all positions must be assigned
        # ------------------------------------------------------------------
        if np.any(new_pop == -1):
            unassigned = np.where(new_pop == -1)
            raise RuntimeError(
                f"Some variables were not assigned during partial sampling. "
                f"Check clique ordering in the model. Unassigned: {unassigned}"
            )

        return new_pop


class SampleBlockPartial(SamplingMethod):
    """
    Block/clique-based partial sampling for discrete EDAs.

    Instead of constructing a new solution from scratch, each offspring starts from
    a base solution selected from the population (or top individuals by fitness),
    and exactly 1 <= k <= n_blocks blocks/cliques are randomly selected and modified:

    - For JT algorithms (BayesianNetworkModel), each variable family {Pa(v), v}
      defines a block (n_blocks = n_vars).
    - For factorized models (FactorizedModel: MN-FDA, Tree-EDA, UMDA), each row of
      the structure matrix defines a clique.

    For each selected block/clique:
    - If the block has overlaps with other blocks (parents in BN, or overlap variables in FDA):
      the overlapped variables remain fixed as in the current solution, and the dependent
      variables are conditionally sampled from P(dependent | overlap).
    - If the block has no overlaps (root variable with no parents, or independent clique):
      the new configuration is sampled according to its marginal probabilities.

    When k > 1 blocks are selected, they are processed in topological (ancestral) order
    so that if an earlier modified variable is an overlap/parent of a later selected block,
    the updated configuration cascades correctly.

    Parameters
    ----------
    n_samples : int, default=100
        Default number of individuals to generate.
    k : Union[int, float, str], default=1
        Number of blocks to modify per offspring:
        - int: exact number of blocks (1 <= k <= n_blocks).
        - float in (0, 1]: fraction of blocks, k = max(1, round(k * n_blocks)).
        - 'random': uniformly chosen in [1, n_blocks] independently for each offspring.
        - 'half_random': uniformly chosen in [1, max(1, n_blocks // 2)] for each offspring.
    selection_ratio : float, default=0.5
        Fraction of top individuals in aux_pop from which base solutions are drawn
        (using aux_fitness if available). Set to 1.0 to sample uniformly from the whole population.
    """

    def __init__(
        self,
        n_samples: int = 100,
        k: Union[int, float, str] = 1,
        selection_ratio: float = 0.5,
    ):
        self.n_samples = int(n_samples)
        self.k = k
        self.selection_ratio = float(selection_ratio)

    def sample(
        self,
        n_vars: int,
        model: Model,
        cardinality: np.ndarray,
        aux_pop: Optional[np.ndarray] = None,
        aux_fitness: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()

        n_samples = int(params.get("n_samples", self.n_samples))
        k_param = params.get("k", self.k)
        selection_ratio = float(params.get("selection_ratio", self.selection_ratio))
        cardinality = np.asarray(cardinality, dtype=int)

        if not isinstance(model, (BayesianNetworkModel, FactorizedModel)):
            raise TypeError(
                f"SampleBlockPartial expects BayesianNetworkModel or FactorizedModel, "
                f"got {type(model)}"
            )

        # Base population pool & template selection
        if aux_pop is None:
            if isinstance(model, BayesianNetworkModel):
                from pateda.sampling.bayesian_network import SampleBayesianNetwork
                return SampleBayesianNetwork(n_samples=n_samples).sample(
                    n_vars, model, cardinality, rng=rng, **params
                )
            else:
                from pateda.sampling.fda import SampleFDA
                return SampleFDA(n_samples=n_samples).sample(
                    n_vars, model, cardinality, rng=rng, **params
                )

        pool = np.asarray(aux_pop, dtype=int)
        if pool.ndim == 1:
            pool = pool.reshape(1, -1)
        pool_size = pool.shape[0]

        # Select base solutions from top individuals if fitness is available
        if aux_fitness is not None and 0.0 < selection_ratio < 1.0 and pool_size > 1:
            s_fit = np.asarray(aux_fitness, dtype=float)
            if s_fit.ndim == 2 and s_fit.shape[1] > 1:
                s_fit = np.mean(s_fit, axis=1)
            else:
                s_fit = s_fit.reshape(-1)
            n_top = max(1, int(round(pool_size * selection_ratio)))
            top_indices = np.argsort(s_fit)[::-1][:n_top]
            base_indices = rng.choice(top_indices, size=n_samples, replace=True)
        else:
            base_indices = rng.integers(0, pool_size, size=n_samples)

        new_pop = pool[base_indices].copy()

        # Modify k blocks per offspring
        if isinstance(model, BayesianNetworkModel):
            self._sample_bn(new_pop, n_vars, model, cardinality, k_param, rng)
        else:
            self._sample_factorized(new_pop, n_vars, model, cardinality, k_param, rng)

        return new_pop

    def _sample_bn(
        self,
        pop: np.ndarray,
        n_vars: int,
        model: BayesianNetworkModel,
        cardinality: np.ndarray,
        k_param: Union[int, float, str],
        rng: np.random.Generator,
    ) -> None:
        n_samples = pop.shape[0]
        n_blocks = n_vars
        cpds = model.parameters

        # Retrieve or compute topological order
        topo_order = (
            model.metadata.get("topological_order")
            if hasattr(model, "metadata") and isinstance(model.metadata, dict)
            else None
        )
        if topo_order is None:
            from pateda.sampling.bayesian_network import SampleBayesianNetwork
            topo_order = SampleBayesianNetwork(n_samples=1)._topological_sort(model.structure)
        topo_pos = {var: pos for pos, var in enumerate(topo_order)}

        for i in range(n_samples):
            # Determine number of blocks to modify for individual i
            if k_param == "random":
                k_i = int(rng.integers(1, n_blocks + 1))
            elif k_param == "half_random":
                k_i = int(rng.integers(1, max(2, n_blocks // 2 + 1)))
            elif isinstance(k_param, float):
                k_i = max(1, min(n_blocks, int(round(k_param * n_blocks))))
            else:
                k_i = max(1, min(n_blocks, int(k_param)))

            # Randomly select k_i blocks (variables)
            chosen_blocks = rng.choice(n_blocks, size=k_i, replace=False)
            # Process in topological order so dependencies cascade
            chosen_blocks = sorted(chosen_blocks, key=lambda v: topo_pos[v])

            for v in chosen_blocks:
                info = cpds[v]
                parents = list(info["parents"]) if isinstance(info, dict) else []
                local = info.get("local") if isinstance(info, dict) else None
                k_card = int(cardinality[v])

                if not parents:
                    # No overlaps: sample from marginal distribution
                    p = np.asarray(info["cpd"], dtype=float).ravel()
                    psum = p.sum()
                    if psum > 0:
                        p = p / psum
                    else:
                        p = np.ones(k_card) / k_card
                    pop[i, v] = rng.choice(k_card, p=p)
                elif local is not None:
                    # Has overlaps: route fixed parent values through decision tree/graph
                    pv = pop[i, parents].reshape(1, -1)
                    pop[i, v] = int(local.sample_rows(pv, rng)[0])
                else:
                    # Has overlaps: sample from tabular conditional distribution
                    cpd = np.asarray(info["cpd"], dtype=float)
                    if cpd.ndim == 1:
                        cpd = cpd.reshape(1, -1)
                    parent_card = [int(cardinality[p]) for p in parents]
                    mult = np.cumprod([1] + parent_card[:-1])
                    cfg = int(np.sum(pop[i, parents] * mult))
                    probs = cpd[cfg, :].copy()
                    psum = probs.sum()
                    if psum > 0:
                        probs /= psum
                    else:
                        probs = np.ones(k_card) / k_card
                    pop[i, v] = rng.choice(k_card, p=probs)

    def _sample_factorized(
        self,
        pop: np.ndarray,
        n_vars: int,
        model: FactorizedModel,
        cardinality: np.ndarray,
        k_param: Union[int, float, str],
        rng: np.random.Generator,
    ) -> None:
        n_samples = pop.shape[0]
        cliques = model.structure
        tables = model.parameters
        n_blocks = cliques.shape[0]

        for i in range(n_samples):
            if k_param == "random":
                k_i = int(rng.integers(1, n_blocks + 1))
            elif k_param == "half_random":
                k_i = int(rng.integers(1, max(2, n_blocks // 2 + 1)))
            elif isinstance(k_param, float):
                k_i = max(1, min(n_blocks, int(round(k_param * n_blocks))))
            else:
                k_i = max(1, min(n_blocks, int(k_param)))

            chosen_cliques = sorted(rng.choice(n_blocks, size=k_i, replace=False))

            for c in chosen_cliques:
                n_overlap = int(cliques[c, 0])
                n_new = int(cliques[c, 1])
                overlap_vars = (
                    cliques[c, 2 : 2 + n_overlap].astype(int)
                    if n_overlap > 0
                    else np.array([], dtype=int)
                )
                new_vars = cliques[c, 2 + n_overlap : 2 + n_overlap + n_new].astype(int)
                table = tables[c]
                new_card = cardinality[new_vars]
                new_acc_card = find_acc_card(n_new, new_card)

                if n_overlap == 0:
                    joint_probs = table.ravel().copy()
                else:
                    overlap_card = cardinality[overlap_vars]
                    overlap_acc_card = find_acc_card(n_overlap, overlap_card)
                    overlap_vals = pop[i, overlap_vars]
                    cfg = num_convert_card(overlap_vals, n_overlap, overlap_acc_card)
                    joint_probs = table[cfg, :].copy()

                psum = np.sum(joint_probs)
                if psum > 0:
                    joint_probs /= psum
                else:
                    joint_probs = np.ones(len(joint_probs)) / len(joint_probs)

                cumsum = np.cumsum(joint_probs)
                idx = int(np.searchsorted(cumsum, rng.random()))
                idx = min(idx, len(joint_probs) - 1)
                pop[i, new_vars] = index_convert_card(idx, n_new, new_acc_card)


class SamplePartialJT(SampleBlockPartial):
    """
    Specialized block/clique partial sampler for Junction Tree (JT) algorithms.

    In a Junction Tree / bounded-treewidth EDA, each variable family {Pa(v), v}
    constitutes a block in the factorization. Each offspring is created by selecting
    a base solution from the selected set and modifying exactly 1 <= k <= n blocks:
    - If the block has parents (overlaps), they remain fixed as in the current solution,
      and the dependent variable is conditionally sampled.
    - If the block has no parents, it is sampled from its marginal distribution.
    - Modifications cascade in topological order.
    """
    pass


def bn_clique_tables(pop: np.ndarray, n_vars: int, model: BayesianNetworkModel,
                     cardinality: np.ndarray):
    """Families ``{Pa(v), v}`` of a BN with their joint configuration probabilities.

    The joint of family ``v`` is ``P(v | Pa(v)) * P(Pa(v))`` with ``P(Pa(v))`` estimated
    (Laplace-smoothed) from the rows of ``pop``.  Returns ``(cliques, acc, probs)``: the
    variable lists (parents first, ``v`` last), the accumulated-cardinality vectors that
    index a configuration (:func:`find_acc_card`) and the normalised joint tables.
    Shared by the partial samplers and the model-informed blocked hill climbing.
    """
    cardinality = np.asarray(cardinality, dtype=int)
    cpds = model.parameters
    cliques, clique_acc, clique_probs = [], [], []
    for v in range(n_vars):
        info = cpds[v]
        parents = [int(p) for p in info["parents"]] if isinstance(info, dict) else []
        cv = parents + [v]
        ccard = cardinality[cv]
        acc = find_acc_card(len(cv), ccard)
        cpd = np.asarray(info["cpd"], dtype=float)

        if not parents:
            prob_flat = cpd.ravel().copy()
        else:
            pa_card = cardinality[parents]
            pa_acc = find_acc_card(len(parents), pa_card)
            n_pa_cfg = int(np.prod(pa_card))
            pa_cfgs = np.sum(pop[:, parents] * pa_acc, axis=1)
            pa_prior = 1.0 / max(1, n_pa_cfg)
            pa_counts = np.bincount(pa_cfgs, minlength=n_pa_cfg).astype(float) + pa_prior
            p_pa = pa_counts / pa_counts.sum()

            # cpd has shape (n_pa_cfg, card[v])
            joint = cpd * p_pa[:, None]
            prob_flat = joint.ravel(order="F").copy()

        psum = prob_flat.sum()
        if psum > 0:
            prob_flat /= psum
        else:
            prob_flat = np.ones(len(prob_flat)) / len(prob_flat)

        cliques.append(cv)
        clique_acc.append(acc)
        clique_probs.append(prob_flat)
    return cliques, clique_acc, clique_probs


class SampleDifferentCliquePartial(SamplingMethod):
    """
    Partial sampling of model cliques {Pa(v), v}.

    For each solution in the current population (aux_pop), exactly 1 <= k <= n
    cliques are randomly selected from the model. For each chosen clique, a
    configuration is sampled based on the clique configuration probabilities.
    By default, all clique configurations can be sampled (forbid_current=False).
    If forbid_current=True, the current configuration is excluded from selection.

    A clique is defined as a variable v and all its parents Pa(v) in the model.
    The resulting candidate solutions can then be evaluated and used with
    ParentOffspringReplacement (or RestrictedTournamentReplacement).

    Parameters
    ----------
    n_samples : int, default=100
        Default number of individuals to generate.
    k : Union[int, float, str], default=1
        Number of cliques to modify per individual:
        - int: exact number of cliques (1 <= k <= n_cliques).
        - float in (0, 1]: fraction of cliques, k = max(1, round(k * n_cliques)).
        - 'random': uniformly chosen in [1, n_cliques] independently for each individual.
        - 'half_random': uniformly chosen in [1, max(1, n_cliques // 2)] for each individual.
    forbid_current : bool, default=False
        Whether to forbid the current clique configuration from being sampled.
        When False (default), all configurations can be sampled according to model
        probabilities. When True, P(c_curr) is set to 0.
    """

    def __init__(
        self,
        n_samples: int = 100,
        k: Union[int, float, str] = 1,
        forbid_current: bool = False,
        clique_selection: str = "uniform",
        allow_same_config: Optional[bool] = None,
        maximal_only: bool = False,
    ):
        if allow_same_config is not None:
            forbid_current = not allow_same_config
        self.n_samples = int(n_samples)
        self.k = k
        self.forbid_current = bool(forbid_current)
        self.clique_selection = str(clique_selection).lower()
        # maximal_only: only families {Pa(v), v} that are not contained in another family
        # are offered for re-sampling (BN models); n_cliques then counts those.
        self.maximal_only = bool(maximal_only)
        self._aux_fitness = None

    def sample(
        self,
        n_vars: int,
        model: Model,
        cardinality: np.ndarray,
        aux_pop: Optional[np.ndarray] = None,
        aux_fitness: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()

        n_samples = int(params.get("n_samples", self.n_samples))
        k_param = params.get("k", self.k)
        allow_same_config = params.get("allow_same_config", None)
        if allow_same_config is not None:
            forbid_current = not allow_same_config
        else:
            forbid_current = bool(params.get("forbid_current", self.forbid_current))
        clique_selection = str(params.get("clique_selection", self.clique_selection)).lower()
        cardinality = np.asarray(cardinality, dtype=int)

        if not isinstance(model, (BayesianNetworkModel, FactorizedModel)):
            raise TypeError(
                f"SampleDifferentCliquePartial expects BayesianNetworkModel or FactorizedModel, "
                f"got {type(model)}"
            )

        if aux_pop is None:
            if isinstance(model, BayesianNetworkModel):
                from pateda.sampling.bayesian_network import SampleBayesianNetwork
                return SampleBayesianNetwork(n_samples=n_samples).sample(
                    n_vars, model, cardinality, rng=rng, **params
                )
            else:
                from pateda.sampling.fda import SampleFDA
                return SampleFDA(n_samples=n_samples).sample(
                    n_vars, model, cardinality, rng=rng, **params
                )

        pool = np.asarray(aux_pop, dtype=int)
        if pool.ndim == 1:
            pool = pool.reshape(1, -1)
        pool_size = pool.shape[0]
        self._aux_fitness = aux_fitness

        # In 1-to-1 candidate generation, candidate i is generated from solution i
        if pool_size == n_samples:
            new_pop = pool.copy()
        else:
            indices = np.arange(n_samples) % pool_size
            new_pop = pool[indices].copy()

        if isinstance(model, BayesianNetworkModel):
            self._sample_bn_different(
                new_pop, n_vars, model, cardinality, k_param, rng,
                forbid_current=forbid_current, clique_selection=clique_selection
            )
        else:
            self._sample_factorized_different(
                new_pop, n_vars, model, cardinality, k_param, rng,
                forbid_current=forbid_current, clique_selection=clique_selection
            )

        return new_pop

    @staticmethod
    def _maximal_mask(cliques: List[Any]) -> np.ndarray:
        """True for families not strictly contained in another one (duplicates: first kept)."""
        sets = [frozenset(int(x) for x in c) for c in cliques]
        keep = np.ones(len(sets), dtype=bool)
        for i, si in enumerate(sets):
            for j, sj in enumerate(sets):
                if i != j and si <= sj and (si < sj or j < i):
                    keep[i] = False
                    break
        return keep

    def _draw_k(self, i: int, n_blocks: int, k_param: Any, rng: np.random.Generator) -> int:
        """Number of cliques to re-sample for solution ``i`` (``n_blocks`` available)."""
        if callable(k_param):
            k_i = int(k_param(i, rng))
        elif k_param == "random":
            k_i = int(rng.integers(1, n_blocks + 1))
        elif k_param == "half_random":
            k_i = int(rng.integers(1, max(2, n_blocks // 2 + 1)))
        elif isinstance(k_param, float):
            k_i = int(round(k_param * n_blocks))
        else:
            k_i = int(k_param)
        return max(1, min(n_blocks, k_i))

    @staticmethod
    def _compute_clique_selection_probs(
        cliques: List[Any],
        clique_probs: List[np.ndarray],
        cardinality: np.ndarray,
        mode: str,
    ) -> Optional[np.ndarray]:
        mode = str(mode).lower()
        if mode in ("uniform", "none", ""):
            return None

        n = len(cliques)
        h_norm = np.zeros(n, dtype=float)

        for v in range(n):
            cv = cliques[v]
            probs = clique_probs[v]
            pos_p = probs[probs > 0]
            if len(pos_p) <= 1:
                h_norm[v] = 0.0
            else:
                h_raw = -float(np.sum(pos_p * np.log2(pos_p)))
                # Maximum possible entropy is log2(prod(cardinality[cv]))
                h_max = float(np.sum(np.log2(cardinality[cv])))
                if h_max > 0:
                    h_norm[v] = max(0.0, min(1.0, h_raw / h_max))
                else:
                    h_norm[v] = 0.0

        if mode in ("entropy", "proportional", "max_entropy", "prop_entropy"):
            weights = h_norm + 1e-6
        elif mode in ("inv_entropy", "inverse_entropy", "min_entropy", "inverse"):
            weights = (1.0 - h_norm) + 1e-6
        elif mode in ("inverse_reciprocal", "reciprocal"):
            weights = 1.0 / (h_norm + 0.05)
        else:
            return None

        total_w = weights.sum()
        if total_w > 0:
            return weights / total_w
        return np.ones(n) / n

    def _sample_bn_different(
        self,
        pop: np.ndarray,
        n_vars: int,
        model: BayesianNetworkModel,
        cardinality: np.ndarray,
        k_param: Union[int, float, str],
        rng: np.random.Generator,
        forbid_current: bool = False,
        clique_selection: str = "uniform",
    ) -> None:
        n_samples = pop.shape[0]
        n_blocks = n_vars
        cpds = model.parameters

        # Retrieve topological order
        topo_order = (
            model.metadata.get("topological_order")
            if hasattr(model, "metadata") and isinstance(model.metadata, dict)
            else None
        )
        if topo_order is None:
            from pateda.sampling.bayesian_network import SampleBayesianNetwork
            topo_order = SampleBayesianNetwork(n_samples=1)._topological_sort(model.structure)
        topo_pos = {var: pos for pos, var in enumerate(topo_order)}

        # Precompute joint probability distributions for each clique {Pa(v), v}
        cliques, clique_acc, clique_probs = bn_clique_tables(pop, n_vars, model, cardinality)

        # Compute clique selection probabilities (entropy-weighted or uniform)
        clique_sel_probs = self._compute_clique_selection_probs(
            cliques, clique_probs, cardinality, clique_selection
        )
        n_pool = n_blocks
        if self.maximal_only:
            mask = self._maximal_mask(cliques)
            n_pool = int(mask.sum())
            w = (np.ones(n_blocks) if clique_sel_probs is None else clique_sel_probs) * mask
            clique_sel_probs = w / w.sum()
        if hasattr(k_param, "set_pool"):
            k_param.set_pool(n_pool)
            k_param.prepare(self._aux_fitness, n_samples, rng)

        # Mutate k cliques per individual
        for i in range(n_samples):
            k_i = self._draw_k(i, n_pool, k_param, rng)

            chosen = rng.choice(n_blocks, size=k_i, replace=False, p=clique_sel_probs)
            chosen = sorted(chosen, key=lambda v: topo_pos[v])

            for v in chosen:
                cv = cliques[v]
                acc = clique_acc[v]
                probs = clique_probs[v]

                if forbid_current:
                    c_vals = pop[i, cv]
                    idx_curr = num_convert_card(c_vals, len(cv), acc)

                    p_sample = probs.copy()
                    p_sample[idx_curr] = 0.0
                    total_p = p_sample.sum()
                    if total_p > 0:
                        p_sample /= total_p
                    else:
                        p_sample = np.ones(len(p_sample))
                        p_sample[idx_curr] = 0.0
                        p_sample /= p_sample.sum()
                else:
                    p_sample = probs

                idx_new = int(rng.choice(len(p_sample), p=p_sample))
                pop[i, cv] = index_convert_card(idx_new, len(cv), acc)

    def _sample_factorized_different(
        self,
        pop: np.ndarray,
        n_vars: int,
        model: FactorizedModel,
        cardinality: np.ndarray,
        k_param: Union[int, float, str],
        rng: np.random.Generator,
        forbid_current: bool = False,
        clique_selection: str = "uniform",
    ) -> None:
        n_samples = pop.shape[0]
        cliques_mat = model.structure
        tables = model.parameters
        n_blocks = cliques_mat.shape[0]

        cliques = []
        clique_acc = []
        clique_probs = []

        for c in range(n_blocks):
            n_overlap = int(cliques_mat[c, 0])
            n_new = int(cliques_mat[c, 1])
            cv = cliques_mat[c, 2 : 2 + n_overlap + n_new].astype(int)
            acc = find_acc_card(len(cv), cardinality[cv])
            table = np.asarray(tables[c], dtype=float)
            prob_flat = table.ravel(order="F").copy()
            psum = prob_flat.sum()
            if psum > 0:
                prob_flat /= psum
            else:
                prob_flat = np.ones(len(prob_flat)) / len(prob_flat)

            cliques.append(cv)
            clique_acc.append(acc)
            clique_probs.append(prob_flat)

        # Compute clique selection probabilities (entropy-weighted or uniform)
        clique_sel_probs = self._compute_clique_selection_probs(
            cliques, clique_probs, cardinality, clique_selection
        )

        if hasattr(k_param, "set_pool"):
            k_param.set_pool(n_blocks)
            k_param.prepare(self._aux_fitness, n_samples, rng)

        for i in range(n_samples):
            k_i = self._draw_k(i, n_blocks, k_param, rng)

            chosen = sorted(rng.choice(n_blocks, size=k_i, replace=False, p=clique_sel_probs))

            for c in chosen:
                cv = cliques[c]
                acc = clique_acc[c]
                probs = clique_probs[c]

                if forbid_current:
                    c_vals = pop[i, cv]
                    idx_curr = num_convert_card(c_vals, len(cv), acc)

                    p_sample = probs.copy()
                    p_sample[idx_curr] = 0.0
                    total_p = p_sample.sum()
                    if total_p > 0:
                        p_sample /= total_p
                    else:
                        p_sample = np.ones(len(p_sample))
                        p_sample[idx_curr] = 0.0
                        p_sample /= p_sample.sum()
                else:
                    p_sample = probs

                idx_new = int(rng.choice(len(p_sample), p=p_sample))
                pop[i, cv] = index_convert_card(idx_new, len(cv), acc)


class SampleEntropyCliquePartial(SampleDifferentCliquePartial):
    """
    Partial sampling where cliques are selected proportional to their normalized entropy.

    Cliques with higher normalized entropy (more uncertainty / diversity) are more
    likely to be selected for resampling.

    Parameters
    ----------
    n_samples : int, default=100
        Default number of individuals to generate.
    k : Union[int, float, str], default=1
        Number of cliques to modify per individual.
    forbid_current : bool, default=False
        Whether to forbid the current clique configuration from being sampled.
    allow_same_config : bool, optional
        Inverse of forbid_current. If False, forbid_current is True.
    """

    def __init__(
        self,
        n_samples: int = 100,
        k: Union[int, float, str] = 1,
        forbid_current: bool = False,
        allow_same_config: Optional[bool] = None,
        **kwargs: Any,
    ):
        super().__init__(
            n_samples=n_samples,
            k=k,
            forbid_current=forbid_current,
            clique_selection="entropy",
            allow_same_config=allow_same_config,
            **kwargs,
        )


class SampleInvEntropyCliquePartial(SampleDifferentCliquePartial):
    """
    Partial sampling where cliques are selected inversely proportional to their normalized entropy.

    Cliques with lower normalized entropy (less uncertainty / more converged) are more
    likely to be selected for resampling.

    Parameters
    ----------
    n_samples : int, default=100
        Default number of individuals to generate.
    k : Union[int, float, str], default=1
        Number of cliques to modify per individual.
    forbid_current : bool, default=False
        Whether to forbid the current clique configuration from being sampled.
    allow_same_config : bool, optional
        Inverse of forbid_current. If False, forbid_current is True.
    """

    def __init__(
        self,
        n_samples: int = 100,
        k: Union[int, float, str] = 1,
        forbid_current: bool = False,
        allow_same_config: Optional[bool] = None,
        **kwargs: Any,
    ):
        super().__init__(
            n_samples=n_samples,
            k=k,
            forbid_current=forbid_current,
            clique_selection="inverse_entropy",
            allow_same_config=allow_same_config,
            **kwargs,
        )


# Aliases for convenience and backward compatibility
SampleCliquePartial = SampleDifferentCliquePartial
SampleDifferentCliqueJT = SampleDifferentCliquePartial
SampleMaxEntropyCliquePartial = SampleEntropyCliquePartial
SampleMinEntropyCliquePartial = SampleInvEntropyCliquePartial
SampleInverseEntropyCliquePartial = SampleInvEntropyCliquePartial

