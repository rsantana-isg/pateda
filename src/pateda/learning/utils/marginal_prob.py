"""
Marginal probability learning utilities

Equivalent to MATEDA's FindMargProb.m and LearnFDAParameters.m
"""

import numpy as np
from typing import List, Optional, Tuple

from pateda.learning.utils.conversions import (
    find_acc_card,
    num_convert_card,
    index_convert_card,
)
from pateda.learning.utils.weights import (
    weighted_univariate_counts,
    weighted_bivariate_counts,
)
from pateda._accelerated import has_c_marginal_prob
from pateda.core.dispatch import ensure_contiguous_int64, ensure_contiguous_float64


def find_marginal_prob(
    population: np.ndarray,
    n_vars: int,
    cardinality: np.ndarray,
    alpha: float = 0.0,
    weights: Optional[np.ndarray] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Calculate univariate and bivariate marginal probabilities from population

    Equivalent to MATEDA's FindMargProb.m

    Args:
        population: Population data (n_samples, n_vars)
        n_vars: Number of variables
        cardinality: Cardinality of each variable
        alpha: Laplace smoothing pseudo-count added to bivariate counts before
               normalisation (default: 0.0, i.e. no smoothing).  A value such
               as 0.5 prevents zero-probability entries in the joint table when
               some configurations are absent from the selected set.
        weights: Optional count-scale per-sample weights (``N * p``) of length
               ``n_samples`` for *customized selection*.  ``None`` reproduces
               the uniform (raw-count) behaviour.  See
               :mod:`pateda.learning.utils.weights`.

    Returns:
        Tuple of (univariate_probs, bivariate_probs)
        - univariate_probs: List of n_vars arrays, each of size Card[i]
        - bivariate_probs: List of arrays for each pair (i,j) where i<j
    """
    n_samples = population.shape[0]
    w = None if weights is None else np.asarray(weights, dtype=float)

    if has_c_marginal_prob():
        try:
            from pateda._accelerated import c_marginal_prob
            pop_c = ensure_contiguous_int64(population)
            card_c = ensure_contiguous_int64(cardinality)
            has_w = 0 if w is None else 1
            w_c = ensure_contiguous_float64(w) if has_w else np.empty(0, dtype=np.float64)
            return c_marginal_prob.c_find_marginal_prob(
                pop_c, int(n_vars), card_c, float(alpha), w_c, has_w
            )
        except Exception:
            pass

    # Initialize probability lists
    univ_prob = []
    biv_prob = []

    # Calculate univariate probabilities
    for i in range(n_vars):
        # Count occurrences of each value (optionally fitness/probability weighted)
        counts = weighted_univariate_counts(population[:, i], cardinality[i], w)

        # Convert to probabilities (apply alpha consistently with bivariate)
        counts += alpha
        total = counts.sum()
        probs = counts / total if total > 0 else np.ones(cardinality[i]) / cardinality[i]
        univ_prob.append(probs)

    # Calculate bivariate probabilities for all pairs
    for i in range(n_vars):
        biv_row = []
        for j in range(n_vars):
            if j <= i:
                biv_row.append(None)
            else:
                # Count co-occurrences (optionally weighted)
                counts = weighted_bivariate_counts(
                    population[:, i], population[:, j],
                    cardinality[i], cardinality[j], w,
                )

                # Apply Laplace smoothing and normalise
                counts += alpha
                probs = (counts / counts.sum()).flatten()
                biv_row.append(probs)

        biv_prob.append(biv_row)

    return univ_prob, biv_prob


def learn_fda_parameters(
    cliques: np.ndarray,
    population: np.ndarray,
    n_vars: int,
    cardinality: np.ndarray,
    alpha: float = 1.0,
    weights: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """
    Learn probability tables for FDA model given clique structure

    Equivalent to MATEDA's LearnFDAParameters.m

    Args:
        cliques: Clique structure matrix
                Each row: [n_overlap, n_new, overlap_indices..., new_indices...]
        population: Population to learn from
        n_vars: Number of variables
        cardinality: Cardinality of each variable
        alpha: Laplace smoothing pseudo-count added to every cell of every
               probability table.  Default 1.0 matches the original MATEDA
               behaviour; set to 0.0 to disable smoothing.
        weights: Optional count-scale per-sample weights (``N * p``) of length
               ``n_samples`` for *customized selection*.  ``None`` reproduces
               the uniform (raw-count) behaviour.  Approximate counts
               ``N * sum p_i`` are accumulated first and Laplace smoothing is
               applied on top, exactly as for raw counts.

    Returns:
        List of probability tables, one per clique
    """
    n_samples = population.shape[0]
    n_cliques = cliques.shape[0]
    sample_w = None if weights is None else np.asarray(weights, dtype=float)

    if has_c_marginal_prob():
        try:
            from pateda._accelerated import c_marginal_prob
            cliques_c = ensure_contiguous_int64(cliques)
            pop_c = ensure_contiguous_int64(population)
            card_c = ensure_contiguous_int64(cardinality)
            has_w = 0 if sample_w is None else 1
            w_c = ensure_contiguous_float64(sample_w) if has_w else np.empty(0, dtype=np.float64)
            return c_marginal_prob.c_learn_fda_parameters(
                cliques_c, pop_c, int(n_vars), card_c, float(alpha), w_c, has_w
            )
        except Exception:
            pass

    tables = []

    for c in range(n_cliques):
        n_overlap = int(cliques[c, 0])
        n_new = int(cliques[c, 1])

        # Extract variable indices
        if n_overlap > 0:
            overlap_vars = cliques[c, 2 : 2 + n_overlap].astype(int)
        else:
            overlap_vars = np.array([], dtype=int)

        new_vars = cliques[c, 2 + n_overlap : 2 + n_overlap + n_new].astype(int)
        all_vars = np.concatenate([overlap_vars, new_vars])

        # Calculate table dimensions
        if n_overlap > 0:
            overlap_card = cardinality[overlap_vars]
            n_overlap_configs = int(np.prod(overlap_card))
        else:
            n_overlap_configs = 1

        new_card = cardinality[new_vars]
        n_new_configs = int(np.prod(new_card))

        # Count occurrences
        if n_overlap > 0:
            # Conditional table: P(new | overlap)
            table = np.zeros((n_overlap_configs, n_new_configs))

            overlap_acc_card = find_acc_card(n_overlap, overlap_card)
            new_acc_card = find_acc_card(n_new, new_card)

            for s, sample in enumerate(population):
                overlap_vals = sample[overlap_vars]
                new_vals = sample[new_vars]

                overlap_idx = num_convert_card(overlap_vals, n_overlap, overlap_acc_card)
                new_idx = num_convert_card(new_vals, n_new, new_acc_card)

                table[overlap_idx, new_idx] += 1 if sample_w is None else sample_w[s]

            # Normalize to get probabilities (with Laplace smoothing of strength alpha)
            for i in range(n_overlap_configs):
                count_sum = np.sum(table[i, :])
                if count_sum > 0 or alpha > 0:
                    table[i, :] = (table[i, :] + alpha) / (count_sum + alpha * n_new_configs)
                else:
                    # Uniform if no data and no smoothing requested
                    table[i, :] = 1.0 / n_new_configs

        else:
            # Marginal table: P(new)
            table = np.zeros(n_new_configs)
            new_acc_card = find_acc_card(n_new, new_card)

            for s, sample in enumerate(population):
                new_vals = sample[new_vars]
                new_idx = num_convert_card(new_vals, n_new, new_acc_card)
                table[new_idx] += 1 if sample_w is None else sample_w[s]

            # Normalize (with Laplace smoothing of strength alpha).  Weighted
            # counts sum to n_samples, so the denominator is unchanged.
            table = (table + alpha) / (n_samples + alpha * n_new_configs)

        tables.append(table)

    return tables
