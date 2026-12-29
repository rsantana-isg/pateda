"""
Mutual Information computation for Markov network learning

Implements efficient MI computation for discrete variables, used by MN-FDA,
MN-FDAG, and MOA algorithms.

References:
- Santana, R. (2013). "Message Passing Methods for EDAs Based on Markov Networks"
- C++ implementation: cpp_EDAs/FDA.cpp, IntTreeModel
"""

from typing import Optional, Tuple
import numpy as np
from scipy import stats


from pateda._accelerated import has_c_mutual_info
from pateda.core.dispatch import ensure_contiguous_int64, ensure_contiguous_float64


def compute_pairwise_mi(
    population: np.ndarray,
    var_i: int,
    var_j: int,
    card_i: int,
    card_j: int,
    weights: Optional[np.ndarray] = None,
) -> float:
    """
    Compute mutual information MI(Xi, Xj) for a single variable pair

    MI(Xi, Xj) = ∑∑ p(xi, xj) * log(p(xi, xj) / (p(xi) * p(xj)))

    Args:
        population: Population array (n_samples, n_vars)
        var_i: Index of first variable
        var_j: Index of second variable
        card_i: Cardinality of variable i
        card_j: Cardinality of variable j
        weights: Sample weights (default: uniform)

    Returns:
        Mutual information MI(Xi, Xj)
    """
    n_samples = population.shape[0]

    # Normalize weights
    if weights is None:
        norm_weights = np.full(n_samples, 1.0 / n_samples, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w_sum = np.sum(w)
        if w_sum > 0:
            norm_weights = w / w_sum
        else:
            norm_weights = np.full(n_samples, 1.0 / n_samples, dtype=np.float64)

    if has_c_mutual_info():
        try:
            from pateda._accelerated import c_mutual_info
            pop_c = ensure_contiguous_int64(population)
            w_c = ensure_contiguous_float64(norm_weights)
            return float(c_mutual_info.c_compute_pairwise_mi(
                pop_c, int(var_i), int(var_j), int(card_i), int(card_j), w_c
            ))
        except Exception:
            pass

    # Fallback reference pure-Python implementation
    joint_freq = np.zeros((card_i, card_j))
    for sample_idx in range(n_samples):
        xi = int(population[sample_idx, var_i])
        xj = int(population[sample_idx, var_j])
        joint_freq[xi, xj] += norm_weights[sample_idx]

    marginal_i = np.sum(joint_freq, axis=1)  # p(xi)
    marginal_j = np.sum(joint_freq, axis=0)  # p(xj)

    mi = 0.0
    for xi in range(card_i):
        for xj in range(card_j):
            p_joint = joint_freq[xi, xj]
            p_i = marginal_i[xi]
            p_j = marginal_j[xj]

            if p_joint > 0 and p_i > 0 and p_j > 0:
                mi += p_joint * np.log2(p_joint / (p_i * p_j))

    return mi


def compute_mutual_information_matrix(
    population: np.ndarray,
    cardinality: np.ndarray,
    weights: Optional[np.ndarray] = None,
    interaction_matrix: Optional[np.ndarray] = None,
    alpha: float = 0.0,
    normalize: bool = False,
    sparse: bool = False,
) -> np.ndarray:
    """
    Compute pairwise mutual information matrix for variable pairs.

    **Default behaviour is unchanged** (``alpha=0``, ``normalize=False``): raw,
    unsmoothed MI in bits with sample weights normalised to sum 1.  This is what
    MN-FDA, MN-FDAG, MOA, bounded-BN, tri-scaffold, ... rely on to learn
    structures.

    Optional smoothing/normalisation (used by Tree-EDA and Tree-EDA_r):

    * ``alpha > 0``: Laplace pseudo-count added to every cell of every bivariate
      table and to the univariate counts (same convention as
      ``find_marginal_prob(alpha=...)``).  ``weights`` are then interpreted on
      the **count scale** (``None`` = all ones), so that ``alpha`` keeps its
      meaning relative to the number of samples.
    * ``normalize=True``: return symmetric uncertainty ``2*I/(H_i+H_j)`` in
      [0, 1] (unit free) instead of MI in bits.

    * ``sparse=True``: force the sparse per-pair routine even with ``alpha=0``
      and ``normalize=False`` (raw MI in bits, identical value).  It never builds a
      ``card_i x card_j`` table, so cost per pair is O(N log N) whatever the
      cardinality; use it for high-cardinality integer variables (Int_FDA).  The
      default path keeps using the original dense routine.

    Whenever one of them is requested the compiled routine
    ``c_compute_smoothed_mi_matrix`` is used if available (OpenMP; pairs with
    large ``card_i*card_j`` are processed sparsely, so memory and time do not
    grow with the cardinality), otherwise a vectorised numpy fallback.

    If interaction_matrix is provided, mutual information is computed only
    for pairs (i, j) where interaction_matrix[i, j] != 0. All other pairs
    are set to 0.0.

    Uses efficient computation by iterating through all pairs once.
    Result is symmetric: MI[i,j] = MI[j,i]

    Args:
        population: Population array (n_samples, n_vars)
        cardinality: Variable cardinalities (n_vars,)
        weights: Sample weights (default: uniform)
        interaction_matrix: Optional binary interaction matrix (n_vars, n_vars)

    Returns:
        MI matrix (n_vars, n_vars) where MI[i,j] = MI(Xi, Xj)
        Diagonal is set to 0
    """
    n_vars = population.shape[1]
    n_samples = population.shape[0]

    if alpha != 0.0 or normalize or sparse:
        return _smoothed_mutual_information_matrix(
            population, cardinality, weights, interaction_matrix, alpha, normalize
        )

    # Normalize weights
    if weights is None:
        norm_weights = np.full(n_samples, 1.0 / n_samples, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w_sum = np.sum(w)
        if w_sum > 0:
            norm_weights = w / w_sum
        else:
            norm_weights = np.full(n_samples, 1.0 / n_samples, dtype=np.float64)

    if interaction_matrix is not None:
        int_mat = np.asarray(interaction_matrix, dtype=int)
        mi_matrix = np.zeros((n_vars, n_vars), dtype=float)
        i_idx, j_idx = np.where(np.triu(int_mat, k=1) != 0)
        for idx in range(len(i_idx)):
            i = int(i_idx[idx])
            j = int(j_idx[idx])
            mi = compute_pairwise_mi(
                population, i, j, int(cardinality[i]), int(cardinality[j]), norm_weights
            )
            mi_matrix[i, j] = mi
            mi_matrix[j, i] = mi
        return mi_matrix

    if has_c_mutual_info():
        try:
            from pateda._accelerated import c_mutual_info
            pop_c = ensure_contiguous_int64(population)
            card_c = ensure_contiguous_int64(cardinality)
            w_c = ensure_contiguous_float64(norm_weights)
            return c_mutual_info.c_compute_mutual_information_matrix(pop_c, card_c, w_c)
        except Exception:
            pass

    # Fallback reference pure-Python implementation
    mi_matrix = np.zeros((n_vars, n_vars))
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            mi = compute_pairwise_mi(
                population, i, j, int(cardinality[i]), int(cardinality[j]), norm_weights
            )
            mi_matrix[i, j] = mi
            mi_matrix[j, i] = mi

    return mi_matrix


def _smoothed_mutual_information_matrix(
    population, cardinality, weights, interaction_matrix, alpha, normalize
) -> np.ndarray:
    """Smoothed / normalised MI matrix: compiled routine or numpy fallback."""
    n_samples, n_vars = population.shape
    w = (
        np.ones(n_samples, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    mask = None
    if interaction_matrix is not None:
        mask = np.asarray(interaction_matrix) != 0

    if has_c_mutual_info():
        try:
            from pateda._accelerated import c_mutual_info
            if hasattr(c_mutual_info, "c_compute_smoothed_mi_matrix"):
                mask_c = (
                    np.zeros((1, 1), dtype=np.uint8)
                    if mask is None
                    else np.ascontiguousarray(mask, dtype=np.uint8)
                )
                return c_mutual_info.c_compute_smoothed_mi_matrix(
                    ensure_contiguous_int64(population),
                    ensure_contiguous_int64(cardinality),
                    ensure_contiguous_float64(w),
                    float(alpha),
                    bool(normalize),
                    mask_c,
                    mask is not None,
                )
        except Exception:
            pass

    from pateda.learning.utils.fast_mi import normalized_mi_matrix
    return normalized_mi_matrix(
        np.asarray(population), np.asarray(cardinality), alpha=alpha,
        weights=None if weights is None else w, pair_mask=mask, normalize=normalize,
    )


def g_test_statistic(
    mi: float, n_samples: int, card_i: int, card_j: int
) -> Tuple[float, float]:
    """
    Compute G-test statistic and p-value for independence test

    G-test of independence:
        G(Xi, Xj) = 2 * N * MI(Xi, Xj) * ln(2)

    The G-statistic follows a chi-square distribution with
    degrees of freedom: df = (card_i - 1) * (card_j - 1)

    Reference: Algorithm 2, Santana (2013)
    C++ implementation: FDA.cpp:1610-1632 (LearnMatrixGTest)

    Args:
        mi: Mutual information MI(Xi, Xj) in bits (log2)
        n_samples: Number of samples
        card_i: Cardinality of variable i
        card_j: Cardinality of variable j

    Returns:
        Tuple of (G_statistic, p_value)
        - G_statistic: G-test statistic value
        - p_value: Probability of observing this G under null hypothesis
    """
    # Convert MI from bits to nats (natural log)
    mi_nats = mi * np.log(2)

    # G-statistic: G = 2*N*MI (in nats)
    g_statistic = 2 * n_samples * mi_nats

    # Degrees of freedom
    df = (card_i - 1) * (card_j - 1)

    # Chi-square p-value
    p_value = 1.0 - stats.chi2.cdf(g_statistic, df)

    return g_statistic, p_value


def compute_g_test_matrix(
    population: np.ndarray,
    cardinality: np.ndarray,
    weights: Optional[np.ndarray] = None,
    alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute G-test statistics for all variable pairs

    Used by MN-FDAG (MN-FDA with G-test).

    Args:
        population: Population array (n_samples, n_vars)
        cardinality: Variable cardinalities (n_vars,)
        weights: Sample weights (default: uniform)
        alpha: Significance level for independence test

    Returns:
        Tuple of (g_matrix, adjacency_matrix)
        - g_matrix: Matrix of G-statistics (n_vars, n_vars)
        - adjacency_matrix: Binary matrix where [i,j]=1 if variables are dependent
                           (i.e., p_value < alpha)
    """
    n_vars = population.shape[1]
    n_samples = population.shape[0]

    # First compute MI matrix
    mi_matrix = compute_mutual_information_matrix(population, cardinality, weights)

    # Then compute G-statistics and p-values
    g_matrix = np.zeros((n_vars, n_vars))
    adjacency = np.zeros((n_vars, n_vars), dtype=int)

    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            mi = mi_matrix[i, j]
            g_stat, p_value = g_test_statistic(
                mi, n_samples, int(cardinality[i]), int(cardinality[j])
            )

            g_matrix[i, j] = g_stat
            g_matrix[j, i] = g_stat

            # Reject null hypothesis (variables are dependent) if p < alpha
            if p_value < alpha:
                adjacency[i, j] = 1
                adjacency[j, i] = 1

    # Set diagonal to 1 (variable is dependent on itself)
    np.fill_diagonal(adjacency, 1)

    return g_matrix, adjacency


def chi_square_test(
    mi: float, n_samples: int, threshold: float = 0.05
) -> Tuple[float, bool]:
    """
    Chi-square test for independence (simplified, assumes df=1)

    Used by base MN-FDA (without G-test).

    Reference: C++ implementation FDA.cpp:1635-1672 (LearnMatrix)

    Args:
        mi: Mutual information MI(Xi, Xj)
        n_samples: Number of samples
        threshold: Significance threshold (probability)

    Returns:
        Tuple of (chi_square_value, is_dependent)
        - chi_square_value: Chi-square statistic
        - is_dependent: True if variables are dependent
    """
    # Convert MI to chi-square (approximation for df=1)
    # Chi^2 ≈ 2*N*MI*ln(2)
    chi_square = 2 * n_samples * mi * np.log(2)

    # Critical value for chi-square with df=1
    df = 1
    critical_value = stats.chi2.ppf(1 - threshold, df)

    is_dependent = chi_square > critical_value

    return chi_square, is_dependent


def compute_conditional_mi(
    population: np.ndarray,
    var_i: int,
    var_j: int,
    cond_vars: np.ndarray,
    cardinality: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> float:
    """
    Compute conditional mutual information MI(Xi; Xj | Z)

    MI(Xi; Xj | Z) = ∑ p(z) * MI(Xi; Xj | Z=z)

    Useful for graph refinement (Algorithm 2, step 2).

    Args:
        population: Population array (n_samples, n_vars)
        var_i: Index of first variable
        var_j: Index of second variable
        cond_vars: Indices of conditioning variables
        cardinality: Variable cardinalities
        weights: Sample weights

    Returns:
        Conditional mutual information
    """
    n_samples = population.shape[0]

    if weights is None:
        weights = np.ones(n_samples) / n_samples
    else:
        weights = weights / np.sum(weights)

    # Get unique configurations of conditioning variables
    cond_configs = population[:, cond_vars]
    unique_configs = np.unique(cond_configs, axis=0)

    cond_mi = 0.0

    for config in unique_configs:
        # Find samples matching this conditioning configuration
        mask = np.all(cond_configs == config, axis=1)
        sub_pop = population[mask]
        sub_weights = weights[mask]

        if len(sub_pop) > 1:  # Need at least 2 samples
            # Normalize sub-weights
            sub_weights = sub_weights / np.sum(sub_weights)

            # Compute MI for this subset
            mi = compute_pairwise_mi(
                sub_pop,
                var_i,
                var_j,
                int(cardinality[var_i]),
                int(cardinality[var_j]),
                sub_weights,
            )

            # Weight by probability of this configuration
            p_config = np.sum(weights[mask])
            cond_mi += p_config * mi

    return cond_mi
