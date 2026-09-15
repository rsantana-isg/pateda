"""
Scaling methods for MN-FDA beyond n=100.

The standard MN-FDA uses pairwise mutual information (MI) estimated from the
current selected population to detect variable dependencies. When the population
size N is small relative to the number of variables n, the MI estimates become
noisy and true interactions are drowned by the finite-sample noise floor. These
four methods address that by pooling information across generations or by
maintaining a larger, evolving archive of evaluated solutions.

Methods
-------
1. **LearnMNFDAAccumBP** — Accumulated bivariate probability tables.
   At each generation the bivariate probability table is computed from the
   selected population and smoothed with an EMA::

       BPGlobal = alpha * BPGlobal + (1-alpha) * BPcurrent

   MI is computed from the accumulated table, yielding a lower-variance
   estimator. Clique parameter tables are learned from the current population.

2. **LearnMNFDAAccumMI** — Accumulated mutual information matrix.
   Same idea, but the EMA is applied to the MI matrix directly::

       MIGlobal = alpha * MIGlobal + (1-alpha) * MIcurrent

3. **LearnMNFDAArchive** — External archive (5×N), full model from archive.
   An archive of size ``archive_multiplier × N`` accumulates evaluated solutions.
   While filling, learning uses the selected population. Once full, the entire
   MNFDA model (structure + clique tables) is learned from the archive with
   the same selection weighting applied to archive members.

4. **LearnMNFDAArchiveStruct** — Archive for structure, selected pop for params.
   Like Method 3 but *structure* (MI, adjacency, cliques, forest) is learned from
   the archive while *clique parameter tables* are learned from the current
   selected population. This disentangles structural and parametric learning
   on the hypothesis that larger N is needed only for accurate structure recovery.
"""

from typing import Any, Optional

import numpy as np

from pateda.core.models import FactorizedModel
from pateda.learning.mnfda import LearnMNFDA
from pateda.learning.utils.mnfda_fast import (
    compute_mi_matrix_fast,
    corrected_adjacency,
    bound_neighborhood,
    effective_sample_size,
    neff_for_target_degree,
    build_per_variable_cliques,
    remove_subsumed_cliques,
    build_running_intersection_forest,
    compute_clique_tables_fast,
)
from pateda.learning.utils.weights import count_weights_from_p
from pateda.selection.weighting import compute_selection_probabilities


# ---------------------------------------------------------------------------
# Helper: bivariate probability tensor
# ---------------------------------------------------------------------------

def compute_bivariate_probs(population, cardinality, weights=None):
    """Bivariate probability tensor ``P[i, a, j, b] = P(X_i=a, X_j=b)``.

    Uses the same one-hot design matrix approach as the homogeneous fast path
    of ``compute_mi_matrix_fast``, but returns the full ``(n, c, n, c)`` tensor
    instead of reducing to MI.  Homogeneous cardinalities only (all equal).
    """
    card = np.asarray(cardinality).astype(int)
    c = int(card[0])
    if card.min() != card.max():
        raise NotImplementedError(
            "AccumBP requires homogeneous cardinalities; use AccumMI for mixed.")
    N, n = population.shape
    w = np.ones(N) if weights is None else np.asarray(weights, dtype=float)
    oh = np.zeros((N, n * c))
    cols = population.astype(int) + (np.arange(n) * c)[None, :]
    oh[np.arange(N)[:, None], cols] = 1.0
    ohw = oh * w[:, None]
    G = ohw.T @ oh                                      # (n*c, n*c)
    total = w.sum()
    if total <= 0:
        return np.zeros((n, c, n, c))
    return G.reshape(n, c, n, c) / total


def mi_from_bivariate_probs(bp):
    """MI matrix (bits) from a ``(n, c, n, c)`` bivariate probability tensor."""
    pmarg = np.einsum("iaib->ia", bp)                    # (n, c) marginals
    denom = pmarg[:, :, None, None] * pmarg[None, None, :, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(bp > 0, bp / denom, 1.0)
        terms = np.where(bp > 0, bp * np.log2(ratio), 0.0)
    mi = terms.sum(axis=(1, 3))
    np.fill_diagonal(mi, 0.0)
    mi = 0.5 * (mi + mi.T)
    np.fill_diagonal(mi, 0.0)
    return mi


# ---------------------------------------------------------------------------
# Common structure-learning pipeline (avoids duplicating the LearnMNFDA body)
# ---------------------------------------------------------------------------

def _learn_structure_and_tables(
    mi_matrix, population, cardinality, weights, n_vars, n_samples,
    *, max_clique_size, threshold, correction, max_neighborhood,
    limit_table_size, prior, alpha, use_ess, target_degree,
    threshold_formula, rng,
    tables_population=None, tables_weights=None,
    n_eff_override=None,
):
    """Run the MNFDA pipeline from MI matrix to FactorizedModel.

    Parameters
    ----------
    mi_matrix : (n, n) MI matrix used for structure (adjacency, cliques).
    population, weights : data used for clique tables — unless
        ``tables_population`` is given, in which case that one is used.
    tables_population, tables_weights : if given, clique tables are learned
        from this data instead of ``population`` / ``weights``.
    n_eff_override : float, optional
        If given, replaces the internally computed effective sample size for
        the chi-square edge-detection test.  Used by the accumulated learners
        (AccumBP, AccumMI) to inflate N by the "generation ESS" of the EMA,
        reflecting the fact that the accumulated MI pools information from
        multiple generations.
    """
    # Effective sample size for the chi-square test.
    if n_eff_override is not None:
        n_eff = float(n_eff_override)
    elif target_degree is not None:
        n_eff = neff_for_target_degree(
            mi_matrix, threshold, correction, cardinality,
            target_degree, n_samples)
    elif use_ess:
        n_eff = effective_sample_size(weights, n_samples)
    else:
        n_eff = n_samples

    adjacency = corrected_adjacency(
        mi_matrix, n_eff, threshold, correction,
        cardinality=cardinality,
        alpha_fn=threshold_formula, n_vars=n_vars, pop_size=n_samples)
    adjacency = bound_neighborhood(adjacency, mi_matrix, max_neighborhood)

    max_table = n_samples if limit_table_size else None
    cliques = build_per_variable_cliques(
        mi_matrix, adjacency, max_clique_size,
        cardinality=cardinality, max_table_size=max_table)
    cliques = remove_subsumed_cliques(cliques)

    structure = build_running_intersection_forest(cliques, rng=rng)

    # Clique tables — from the tables source if specified.
    t_pop = tables_population if tables_population is not None else population
    t_w = tables_weights if tables_population is not None else weights
    tables = compute_clique_tables_fast(
        t_pop, structure, cardinality, t_w, prior, alpha)

    return structure, tables, n_eff


# ===================================================================
# Method 1: Accumulated bivariate probability table
# ===================================================================

class LearnMNFDAAccumBP(LearnMNFDA):
    """Accumulated bivariate probability table (EMA across generations).

    At each generation, bivariate probabilities are computed from the selected
    population and accumulated with an exponential moving average controlled by
    ``ema_alpha``.  MI is derived from the smoothed table; clique parameter
    tables are always learned from the current selected population.

    Parameters
    ----------
    ema_alpha : float
        EMA decay factor (0 < alpha < 1).  ``alpha = 0.8`` retains 80% of the
        accumulated history each generation.  Larger values give more memory.
    **kwargs :
        Forwarded to :class:`LearnMNFDA`.
    """

    def __init__(self, ema_alpha: float = 0.8, **kwargs):
        super().__init__(**kwargs)
        self.ema_alpha = float(ema_alpha)
        self._bp_global: Optional[np.ndarray] = None
        # Track the sum-of-squared EMA weights across generations to compute
        # the "generation ESS" — the effective number of independent
        # generation-level MI estimates pooled by the EMA.
        # Recursion: S2_0 = 1,  S2_g = alpha^2 * S2_{g-1} + (1-alpha)^2
        # Generation ESS = 1 / S2_g, converges to (1+alpha)/(1-alpha).
        self._sum_sq_w: Optional[float] = None

    def learn(self, generation, n_vars, cardinality, population, fitness,
              **params):
        n_samples = population.shape[0]
        weights = params.get("weights")
        if weights is None:
            weights = count_weights_from_p(params.get("p"), n_samples)

        # Current bivariate probability tensor.
        bp_cur = compute_bivariate_probs(population, cardinality, weights)

        # EMA accumulation.
        if self._bp_global is None:
            self._bp_global = bp_cur.copy()
            self._sum_sq_w = 1.0                           # gen 0: weight = 1
        else:
            a = self.ema_alpha
            self._bp_global = a * self._bp_global + (1.0 - a) * bp_cur
            self._sum_sq_w = a * a * self._sum_sq_w + (1.0 - a) ** 2

        # Generation ESS: effective number of independent generation estimates
        # pooled by the EMA.  At gen 0 this is 1; at stationarity it converges
        # to (1+alpha)/(1-alpha)  (e.g. 9 for alpha=0.8, 3 for alpha=0.5).
        gen_ess = 1.0 / self._sum_sq_w

        # MI from accumulated bivariate probs.
        mi_matrix = mi_from_bivariate_probs(self._bp_global)

        # Effective sample size for the chi-square test: per-generation ESS
        # (from selection weights) × generation ESS (from EMA pooling).
        per_gen_ess = effective_sample_size(weights, n_samples)
        n_eff_accum = per_gen_ess * gen_ess

        # Structure + tables.
        structure, tables, n_eff = _learn_structure_and_tables(
            mi_matrix, population, cardinality, weights, n_vars, n_samples,
            max_clique_size=self.max_clique_size,
            threshold=self.threshold, correction=self.correction,
            max_neighborhood=self.max_neighborhood,
            limit_table_size=self.limit_table_size,
            prior=self.prior, alpha=self.alpha,
            use_ess=self.use_ess, target_degree=self.target_degree,
            threshold_formula=self.threshold_formula, rng=self._rng,
            n_eff_override=n_eff_accum)

        metadata = {
            "generation": generation,
            "model_type": "MN-FDA-AccumBP",
            "n_cliques": int(structure.shape[0]) if structure.shape[0] else 0,
            "max_clique_size": self.max_clique_size,
            "ema_alpha": self.ema_alpha,
            "effective_n": n_eff,
            "gen_ess": gen_ess,
            "n_eff_accum": n_eff_accum,
        }
        return FactorizedModel(
            structure=structure, parameters=tables, metadata=metadata)


# ===================================================================
# Method 2: Accumulated mutual information matrix
# ===================================================================

class LearnMNFDAAccumMI(LearnMNFDA):
    """Accumulated MI matrix (EMA across generations).

    At each generation, the MI matrix is computed from the selected population
    and accumulated::

        MIGlobal = ema_alpha * MIGlobal + (1 - ema_alpha) * MIcurrent

    Clique parameter tables are always learned from the current selected pop.

    Parameters
    ----------
    ema_alpha : float
        EMA decay factor (0 < alpha < 1).
    **kwargs :
        Forwarded to :class:`LearnMNFDA`.
    """

    def __init__(self, ema_alpha: float = 0.8, **kwargs):
        super().__init__(**kwargs)
        self.ema_alpha = float(ema_alpha)
        self._mi_global: Optional[np.ndarray] = None
        # Track the sum-of-squared EMA weights (same as AccumBP).
        self._sum_sq_w: Optional[float] = None

    def learn(self, generation, n_vars, cardinality, population, fitness,
              **params):
        n_samples = population.shape[0]
        weights = params.get("weights")
        if weights is None:
            weights = count_weights_from_p(params.get("p"), n_samples)

        # Current MI.
        mi_cur = compute_mi_matrix_fast(population, cardinality, weights)

        # EMA accumulation.
        if self._mi_global is None:
            self._mi_global = mi_cur.copy()
            self._sum_sq_w = 1.0
        else:
            a = self.ema_alpha
            self._mi_global = a * self._mi_global + (1.0 - a) * mi_cur
            self._sum_sq_w = a * a * self._sum_sq_w + (1.0 - a) ** 2

        mi_matrix = self._mi_global

        # Generation ESS — effective number of pooled generations.
        gen_ess = 1.0 / self._sum_sq_w

        # Inflate chi-square N to reflect accumulated information.
        per_gen_ess = effective_sample_size(weights, n_samples)
        n_eff_accum = per_gen_ess * gen_ess

        structure, tables, n_eff = _learn_structure_and_tables(
            mi_matrix, population, cardinality, weights, n_vars, n_samples,
            max_clique_size=self.max_clique_size,
            threshold=self.threshold, correction=self.correction,
            max_neighborhood=self.max_neighborhood,
            limit_table_size=self.limit_table_size,
            prior=self.prior, alpha=self.alpha,
            use_ess=self.use_ess, target_degree=self.target_degree,
            threshold_formula=self.threshold_formula, rng=self._rng,
            n_eff_override=n_eff_accum)

        metadata = {
            "generation": generation,
            "model_type": "MN-FDA-AccumMI",
            "n_cliques": int(structure.shape[0]) if structure.shape[0] else 0,
            "max_clique_size": self.max_clique_size,
            "ema_alpha": self.ema_alpha,
            "effective_n": n_eff,
            "gen_ess": gen_ess,
            "n_eff_accum": n_eff_accum,
        }
        return FactorizedModel(
            structure=structure, parameters=tables, metadata=metadata)


# ===================================================================
# Archive helpers (shared by Methods 3 and 4)
# ===================================================================

class _ArchiveMixin:
    """Shared archive bookkeeping for Methods 3 and 4."""

    def _init_archive(self, n_vars: int, pop_size: int):
        size = int(self.archive_multiplier * pop_size)
        self._archive = np.zeros((size, n_vars), dtype=int)
        self._archive_fitness = np.full(size, -np.inf)
        self._archive_count = 0
        self._archive_size = size

    def _archive_full(self) -> bool:
        return self._archive_count >= self._archive_size

    def _update_archive(self, candidates, candidate_fitness):
        """Insert candidates into the archive.

        While the archive is not full, candidates are appended (duplicates
        skipped).  Once full, a candidate replaces the closest archive member
        (Hamming distance) if it has strictly better fitness.
        """
        candidates = np.asarray(candidates, dtype=int)
        cand_fit = np.asarray(candidate_fitness, dtype=float).ravel()

        for i in range(len(candidates)):
            x = candidates[i]
            f = float(cand_fit[i])

            if self._archive_count == 0:
                self._archive[0] = x
                self._archive_fitness[0] = f
                self._archive_count = 1
                continue

            # Hamming distances to current archive members.
            active = self._archive[:self._archive_count]
            dists = np.count_nonzero(active != x[None, :], axis=1)

            if dists.min() == 0:
                # Already in archive — update fitness if better (same solution
                # can be re-evaluated with an improved objective, e.g. after
                # local search).
                idx = int(np.argmin(dists))
                if f > self._archive_fitness[idx]:
                    self._archive_fitness[idx] = f
                continue

            if self._archive_count < self._archive_size:
                # Archive not full: append.
                self._archive[self._archive_count] = x
                self._archive_fitness[self._archive_count] = f
                self._archive_count += 1
            else:
                # Archive full: replace closest if new is better.
                closest = int(np.argmin(dists))
                if f > self._archive_fitness[closest]:
                    self._archive[closest] = x
                    self._archive_fitness[closest] = f

    def _archive_weights(self):
        """Compute count-scale weights for the archive using the same weighting
        scheme as the main EDA's selection (stored in ``self.weighting_mode``)."""
        fit = self._archive_fitness[:self._archive_count]
        p = compute_selection_probabilities(
            fit, mode=self.weighting_mode, beta=self.weighting_beta)
        return count_weights_from_p(p, self._archive_count)


# ===================================================================
# Method 3: Archive — full model from archive
# ===================================================================

class LearnMNFDAArchive(_ArchiveMixin, LearnMNFDA):
    """External archive, full model (structure + tables) from archive once full.

    An archive of ``archive_multiplier × pop_size`` solutions is maintained
    across generations.  While the archive is not yet full, learning proceeds
    from the selected population as in standard MN-FDA.  Once the archive is
    full, **all** model components (MI, structure, clique tables) are learned
    from the archive with selection weights computed from archive fitness.

    The archive is updated each generation with the EDA's current full
    population: during the filling phase every unique solution is appended;
    once full, a new solution replaces the closest archive member (Hamming
    distance) only if the new solution is strictly better.

    Parameters
    ----------
    archive_multiplier : int
        Archive size as a multiple of the population size (default 5).
    weighting_mode : str
        Selection-weighting scheme applied to archive members when learning
        the model (default ``"proportional"``).
    weighting_beta : float
        Beta parameter for the weighting scheme (default 1.0).
    **kwargs :
        Forwarded to :class:`LearnMNFDA`.
    """

    def __init__(self, archive_multiplier: int = 5,
                 weighting_mode: str = "proportional",
                 weighting_beta: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.archive_multiplier = int(archive_multiplier)
        self.weighting_mode = weighting_mode
        self.weighting_beta = float(weighting_beta)
        self._archive = None
        self._eda_ref = None

    def set_eda_ref(self, eda):
        """Store a reference to the EDA so ``learn()`` can access the full
        (pre-selection) population for the archive update."""
        self._eda_ref = eda

    def learn(self, generation, n_vars, cardinality, population, fitness,
              **params):
        # Lazy archive initialisation.
        if self._archive is None:
            pop_size = (self._eda_ref.pop_size
                        if self._eda_ref is not None
                        else population.shape[0] * 2)
            self._init_archive(n_vars, pop_size)

        # Update archive with the full population.
        if self._eda_ref is not None and self._eda_ref.population is not None:
            full_fit = self._eda_ref.fitness
            if full_fit.ndim == 2:
                full_fit = full_fit[:, 0]
            self._update_archive(self._eda_ref.population, full_fit)

        if not self._archive_full():
            # Archive still filling: learn from selected population (standard).
            return super().learn(
                generation, n_vars, cardinality, population, fitness, **params)

        # Archive full — learn everything from archive.
        arc_pop = self._archive[:self._archive_count]
        arc_weights = self._archive_weights()
        n_arc = arc_pop.shape[0]

        mi_matrix = compute_mi_matrix_fast(arc_pop, cardinality, arc_weights)

        structure, tables, n_eff = _learn_structure_and_tables(
            mi_matrix, arc_pop, cardinality, arc_weights, n_vars, n_arc,
            max_clique_size=self.max_clique_size,
            threshold=self.threshold, correction=self.correction,
            max_neighborhood=self.max_neighborhood,
            limit_table_size=self.limit_table_size,
            prior=self.prior, alpha=self.alpha,
            use_ess=self.use_ess, target_degree=self.target_degree,
            threshold_formula=self.threshold_formula, rng=self._rng)

        metadata = {
            "generation": generation,
            "model_type": "MN-FDA-Archive",
            "n_cliques": int(structure.shape[0]) if structure.shape[0] else 0,
            "max_clique_size": self.max_clique_size,
            "archive_count": self._archive_count,
            "archive_full": True,
            "effective_n": n_eff,
        }
        return FactorizedModel(
            structure=structure, parameters=tables, metadata=metadata)


# ===================================================================
# Method 4: Archive structure, selected-population parameters
# ===================================================================

class LearnMNFDAArchiveStruct(_ArchiveMixin, LearnMNFDA):
    """Structure from archive, clique tables from the selected population.

    Identical to :class:`LearnMNFDAArchive` except that, once the archive is
    full, **structural learning** (MI, adjacency, cliques, forest) uses the
    archive while **parametric learning** (clique probability tables) uses the
    current selected population.  The hypothesis is that a large, diverse
    archive is needed only for *accurate dependency detection*, whereas the
    model parameters should reflect the *current search distribution* to
    drive optimisation forward.

    Parameters
    ----------
    archive_multiplier, weighting_mode, weighting_beta, **kwargs :
        See :class:`LearnMNFDAArchive`.
    """

    def __init__(self, archive_multiplier: int = 5,
                 weighting_mode: str = "proportional",
                 weighting_beta: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.archive_multiplier = int(archive_multiplier)
        self.weighting_mode = weighting_mode
        self.weighting_beta = float(weighting_beta)
        self._archive = None
        self._eda_ref = None

    def set_eda_ref(self, eda):
        self._eda_ref = eda

    def learn(self, generation, n_vars, cardinality, population, fitness,
              **params):
        # Lazy archive initialisation.
        if self._archive is None:
            pop_size = (self._eda_ref.pop_size
                        if self._eda_ref is not None
                        else population.shape[0] * 2)
            self._init_archive(n_vars, pop_size)

        # Update archive with full population.
        if self._eda_ref is not None and self._eda_ref.population is not None:
            full_fit = self._eda_ref.fitness
            if full_fit.ndim == 2:
                full_fit = full_fit[:, 0]
            self._update_archive(self._eda_ref.population, full_fit)

        if not self._archive_full():
            # Archive still filling: standard MN-FDA from selected population.
            return super().learn(
                generation, n_vars, cardinality, population, fitness, **params)

        # Archive full — structure from archive, tables from selected pop.
        n_samples = population.shape[0]
        sel_weights = params.get("weights")
        if sel_weights is None:
            sel_weights = count_weights_from_p(params.get("p"), n_samples)

        arc_pop = self._archive[:self._archive_count]
        arc_weights = self._archive_weights()
        n_arc = arc_pop.shape[0]

        mi_matrix = compute_mi_matrix_fast(arc_pop, cardinality, arc_weights)

        structure, tables, n_eff = _learn_structure_and_tables(
            mi_matrix, arc_pop, cardinality, arc_weights, n_vars, n_arc,
            max_clique_size=self.max_clique_size,
            threshold=self.threshold, correction=self.correction,
            max_neighborhood=self.max_neighborhood,
            limit_table_size=self.limit_table_size,
            prior=self.prior, alpha=self.alpha,
            use_ess=self.use_ess, target_degree=self.target_degree,
            threshold_formula=self.threshold_formula, rng=self._rng,
            # ↓ clique tables from the selected population, not the archive
            tables_population=population, tables_weights=sel_weights)

        metadata = {
            "generation": generation,
            "model_type": "MN-FDA-ArchiveStruct",
            "n_cliques": int(structure.shape[0]) if structure.shape[0] else 0,
            "max_clique_size": self.max_clique_size,
            "archive_count": self._archive_count,
            "archive_full": True,
            "effective_n": n_eff,
        }
        return FactorizedModel(
            structure=structure, parameters=tables, metadata=metadata)
