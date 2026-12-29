"""
Affinity-based Factorization for EDAs

Implements factorization methods using affinity propagation clustering
to identify groups of related variables based on mutual information.

Based on MATEDA-2.0 FactAffinity.m and FactAffinityElim.m

References:
    - Frey, B. J., & Dueck, D. (2007). Clustering by passing messages between
      data points. Science, 315(5814), 972-976.
    - Santana, R. (2011). Estimation of Distribution Algorithms: A New
      Evolutionary Computation Approach for Graph Matching Problems.
"""

from typing import Any, Dict, List, Tuple, Optional
import warnings
import numpy as np
from scipy.sparse.csgraph import connected_components as scipy_cc
from sklearn.cluster import AffinityPropagation
from sklearn.exceptions import ConvergenceWarning

from pateda.core.components import LearningMethod
from pateda.core.models import FactorizedModel
from pateda.learning.utils.marginal_prob import find_marginal_prob
from pateda.learning.utils.weights import count_weights_from_p
from pateda.learning.utils.conversions import find_acc_card
# Approach A/B: vectorized, exact MN-FDA kernels reused for AffEDA.
from pateda.learning.utils.mnfda_fast import compute_mi_matrix_fast


def _fast_clique_tables(cliques, population, cardinality, weights, alpha):
    """Vectorized joint-marginal tables for AffEDA cliques (approach B).

    Numerically identical to the per-sample ``_learn_clique_parameters`` loop
    (same mixed-radix index, same Laplace-``alpha`` normalisation), but the
    per-sample counting is done with ``np.bincount``.  Fully general for
    heterogeneous cardinalities (the index is mixed-radix over each clique's own
    cardinalities).
    """
    cardinality = np.asarray(cardinality)
    w = None if weights is None else np.asarray(weights, dtype=float)
    tables = []
    for i in range(cliques.shape[0]):
        n_overlap = int(cliques[i, 0])
        n_new = int(cliques[i, 1])
        clique_vars = cliques[i, 2:2 + n_overlap + n_new].astype(int)
        clique_vars = clique_vars[clique_vars >= 0]
        clique_cards = cardinality[clique_vars].astype(int)
        acc = find_acc_card(len(clique_vars), clique_cards)
        n_configs = int(np.prod(clique_cards))
        idx = (population[:, clique_vars].astype(int) @ acc).astype(int)
        if w is None:
            counts = np.bincount(idx, minlength=n_configs)[:n_configs].astype(float)
        else:
            counts = np.bincount(idx, weights=w, minlength=n_configs)[:n_configs]
        if alpha > 0:
            counts = counts + alpha
        total = counts.sum()
        tables.append(counts / total if total > 0
                      else np.ones(n_configs) / n_configs)
    return tables


class LearnAffinityFactorization(LearningMethod):
    """
    Learn factorization using affinity propagation clustering

    This method uses affinity propagation on a mutual information matrix
    to discover groups of related variables. Variables with high mutual
    information are clustered together into cliques/factors.

    The algorithm recursively applies affinity propagation when clusters
    exceed the size constraint.
    """

    def __init__(
        self,
        max_clique_size: int = 5,
        preference: Optional[float] = None,
        damping: float = 0.5,
        max_iter: int = 200,
        convergence_iter: int = 15,
        alpha: float = 1.0,
        recursive: bool = True,
        max_recursion_depth: int = 10,
    ):
        """
        Initialize affinity-based factorization learning

        Args:
            max_clique_size: Maximum size of factors/cliques (default: 5)
            preference: Preference parameter for affinity propagation.
                       Controls number of clusters (higher = more clusters).
                       If None, uses median of similarities.
            damping: Damping factor in [0.5, 1) to avoid numerical oscillations
            max_iter: Maximum number of iterations for affinity propagation
            convergence_iter: Number of iterations with no change for convergence
            alpha: Smoothing parameter for probability estimation
            recursive: Whether to recursively factor large clusters
            max_recursion_depth: Maximum recursion depth to prevent infinite loops
        """
        self.max_clique_size = max_clique_size
        self.preference = preference
        self.damping = damping
        self.max_iter = max_iter
        self.convergence_iter = convergence_iter
        self.alpha = alpha
        self.recursive = recursive
        self.max_recursion_depth = max_recursion_depth

    def _compute_mutual_information_matrix(
        self,
        population: np.ndarray,
        n_vars: int,
        cardinality: np.ndarray,
        univ_prob: List[np.ndarray],
        biv_prob: List[List[np.ndarray]],
    ) -> np.ndarray:
        """
        Compute mutual information matrix from marginal probabilities

        Args:
            population: Population data
            n_vars: Number of variables
            cardinality: Variable cardinalities
            univ_prob: List of univariate probability distributions
            biv_prob: List of lists containing bivariate probability distributions

        Returns:
            Symmetric matrix of mutual information values
        """
        mi_matrix = np.zeros((n_vars, n_vars))

        for i in range(n_vars):
            for j in range(i + 1, n_vars):
                # Compute mutual information from marginal probabilities
                mi = 0.0
                card_i = int(cardinality[i])
                card_j = int(cardinality[j])

                for k in range(card_i):
                    for l in range(card_j):
                        # Get bivariate probability P(X_i=k, X_j=l)
                        idx = card_j * k + l
                        p_ij = biv_prob[i][j][idx]
                        p_i = univ_prob[i][k]
                        p_j = univ_prob[j][l]

                        if p_ij > 0 and p_i > 0 and p_j > 0:
                            mi += p_ij * np.log2(p_ij / (p_i * p_j))

                mi_matrix[i, j] = mi
                mi_matrix[j, i] = mi

        return mi_matrix

    def _affinity_clustering(
        self,
        similarity_matrix: np.ndarray,
        preference: Optional[float] = None,
        add_noise: bool = False,
    ) -> Tuple[np.ndarray, bool]:
        """
        Perform affinity propagation clustering

        Args:
            similarity_matrix: Symmetric similarity matrix
            preference: Preference parameter (if None, uses median)
            add_noise: Whether to add small random noise to break ties

        Returns:
            Tuple of (cluster labels, converged flag)
        """
        # Add small noise to help convergence if requested
        if add_noise:
            noise = np.random.randn(*similarity_matrix.shape) * 0.01 * np.mean(
                similarity_matrix
            )
            similarity_matrix = similarity_matrix + noise

        # Set preference
        if preference is None:
            pref = np.median(similarity_matrix)
        else:
            pref = preference

        # Check for degenerate case: all similarities equal → AP will warn and
        # return an arbitrary single cluster, so skip it and return one cluster.
        sim_flat = similarity_matrix.ravel()
        if np.all(sim_flat == sim_flat[0]):
            labels = np.zeros(similarity_matrix.shape[0], dtype=int)
            return labels, False

        # Run affinity propagation, suppressing sklearn's ConvergenceWarning and
        # the "mutually equal similarities" UserWarning — both are handled below.
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                warnings.simplefilter("ignore", UserWarning)
                ap = AffinityPropagation(
                    damping=self.damping,
                    max_iter=self.max_iter,
                    convergence_iter=self.convergence_iter,
                    preference=pref,
                    affinity="precomputed",
                    random_state=None,
                )
                ap.fit(similarity_matrix)
            labels = ap.labels_
            converged = ap.n_iter_ < self.max_iter
            # Degenerate output: all assigned to label -1 means no exemplars found
            if np.all(labels == -1) or len(np.unique(labels)) == 0:
                labels = np.zeros(similarity_matrix.shape[0], dtype=int)
                converged = False
        except Exception:
            labels = np.zeros(similarity_matrix.shape[0], dtype=int)
            converged = False

        return labels, converged

    def _recursive_factorization(
        self,
        mi_matrix: np.ndarray,
        var_indices: np.ndarray,
        preference: Optional[float],
        depth: int = 0,
    ) -> List[np.ndarray]:
        """
        Recursively factorize variables using affinity propagation

        Args:
            mi_matrix: Mutual information matrix for variables
            var_indices: Current variable indices being factorized
            preference: Preference parameter for affinity propagation
            depth: Current recursion depth

        Returns:
            List of cliques (variable groups)
        """
        n_vars = len(var_indices)
        cliques = []

        # Add noise to MI matrix if deep recursion to help convergence
        add_noise = depth >= self.max_recursion_depth

        # Cluster variables using affinity propagation
        labels, converged = self._affinity_clustering(
            mi_matrix, preference, add_noise=add_noise
        )

        # Group variables by cluster
        unique_labels = np.unique(labels)
        n_clusters = len(unique_labels)

        for label in unique_labels:
            cluster_mask = labels == label
            cluster_vars = var_indices[cluster_mask]
            cluster_size = len(cluster_vars)

            if cluster_size > self.max_clique_size and depth < self.max_recursion_depth:
                # Recursively factorize large clusters
                cluster_mi = mi_matrix[np.ix_(cluster_mask, cluster_mask)]

                # Adjust preference for recursion
                if preference is None:
                    sub_pref = np.median(cluster_mi)
                else:
                    mi_range = np.max(cluster_mi) - np.min(cluster_mi)
                    sub_pref = np.random.rand() * mi_range + np.min(cluster_mi)

                sub_cliques = self._recursive_factorization(
                    cluster_mi, cluster_vars, sub_pref, depth + 1
                )
                cliques.extend(sub_cliques)
            else:
                # Recursion depth limit reached or cluster is within size limit.
                # If the cluster is still too large, split it into chunks to
                # prevent the joint probability table from exceeding memory.
                if cluster_size > self.max_clique_size:
                    for k in range(0, cluster_size, self.max_clique_size):
                        cliques.append(cluster_vars[k : k + self.max_clique_size])
                else:
                    cliques.append(cluster_vars)

        return cliques

    def _create_clique_structure(
        self, cliques_list: List[np.ndarray], n_vars: int
    ) -> np.ndarray:
        """
        Convert list of cliques to standard clique array format

        Args:
            cliques_list: List of arrays, each containing variable indices in a clique
            n_vars: Total number of variables

        Returns:
            Array where each row is [n_overlap, n_new, overlap_vars..., new_vars...]
        """
        max_clique_size = max(len(c) for c in cliques_list)
        # Format: [n_overlap, n_new, variables...]
        cliques_array = np.zeros((len(cliques_list), max_clique_size + 2), dtype=int)

        for i, clique in enumerate(cliques_list):
            n_vars_in_clique = len(clique)
            # First clique has no overlap
            cliques_array[i, 0] = 0  # n_overlap
            cliques_array[i, 1] = n_vars_in_clique  # n_new
            cliques_array[i, 2 : 2 + n_vars_in_clique] = sorted(clique)

        return cliques_array

    def _learn_clique_parameters(
        self,
        cliques: np.ndarray,
        population: np.ndarray,
        cardinality: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> List[np.ndarray]:
        """
        Learn probability tables for each clique

        Args:
            cliques: Clique structure array
            population: Population data
            cardinality: Variable cardinalities
            weights: Optional count-scale weights (``N * p``) for customized
                     selection (``None`` -> uniform raw counts).

        Returns:
            List of probability tables
        """
        tables = []
        n_samples = population.shape[0]
        w = None if weights is None else np.asarray(weights, dtype=float)

        for i in range(cliques.shape[0]):
            n_overlap = int(cliques[i, 0])
            n_new = int(cliques[i, 1])
            clique_vars = cliques[i, 2 : 2 + n_overlap + n_new].astype(int)
            clique_vars = clique_vars[clique_vars >= 0]  # Remove padding

            # Get cardinalities for variables in this clique
            clique_cards = cardinality[clique_vars].astype(int)
            total_card = np.prod(clique_cards)

            # Count occurrences of each configuration
            counts = np.zeros(total_card)

            for s, sample in enumerate(population):
                # Convert variable values to a single index
                idx = 0
                multiplier = 1
                for j, var in enumerate(clique_vars):
                    val = int(sample[var])
                    idx += val * multiplier
                    multiplier *= clique_cards[j]

                counts[int(idx)] += 1.0 if w is None else w[s]

            # Apply Laplace smoothing
            if self.alpha > 0:
                counts += self.alpha

            # Normalize to probabilities
            probs = counts / np.sum(counts)
            tables.append(probs)

        return tables

    def learn(
        self,
        generation: int,
        n_vars: int,
        cardinality: np.ndarray,
        population: np.ndarray,
        fitness: np.ndarray,
        **params: Any,
    ) -> FactorizedModel:
        """
        Learn factorization using affinity propagation

        Args:
            generation: Current generation number
            n_vars: Number of variables
            cardinality: Variable cardinalities
            population: Selected population to learn from
            fitness: Fitness values (not used)
            **params: Additional parameters

        Returns:
            Learned FactorizedModel with affinity-based factorization
        """
        # Customized selection: count-scale weights (N * p) or None for uniform.
        weights = count_weights_from_p(params.get("p"), population.shape[0])

        # Approach A: mutual-information matrix computed with the vectorized,
        # numerically-exact kernel (handles heterogeneous cardinalities).  This
        # replaces find_marginal_prob + the per-pair Python MI loop, which were
        # ~80% of AffEDA's runtime and were used only to build this matrix.
        mi_matrix = compute_mi_matrix_fast(population, cardinality, weights)

        # Determine preference
        pref = self.preference
        if pref is None:
            pref = np.median(mi_matrix)

        # Perform recursive factorization
        var_indices = np.arange(n_vars)
        if self.recursive:
            cliques_list = self._recursive_factorization(mi_matrix, var_indices, pref)
        else:
            # Non-recursive: single level of clustering
            labels, _ = self._affinity_clustering(mi_matrix, pref)
            cliques_list = []
            for label in np.unique(labels):
                cluster_vars = var_indices[labels == label]
                if len(cluster_vars) <= self.max_clique_size:
                    cliques_list.append(cluster_vars)
                else:
                    # Split large clusters into smaller ones
                    for i in range(0, len(cluster_vars), self.max_clique_size):
                        cliques_list.append(
                            cluster_vars[i : i + self.max_clique_size]
                        )

        # Convert to standard clique format
        cliques = self._create_clique_structure(cliques_list, n_vars)

        # Approach B: vectorized clique probability tables (bincount).
        tables = _fast_clique_tables(cliques, population, cardinality, weights,
                                     self.alpha)

        # Create and return model
        model = FactorizedModel(
            structure=cliques,
            parameters=tables,
            metadata={
                "generation": generation,
                "model_type": "AffinityFactorization",
                "max_clique_size": self.max_clique_size,
                "n_cliques": len(cliques_list),
                "mi_matrix": mi_matrix,
                "preference": pref,
            },
        )

        return model


class LearnAffinityFactorizationElim(LearningMethod):
    """
    Learn factorization using affinity propagation with elimination strategy

    Similar to LearnAffinityFactorization but uses an elimination strategy
    where large clusters are eliminated and recursively processed together,
    rather than individually. This can lead to different factorizations.
    """

    def __init__(
        self,
        max_clique_size: int = 5,
        preference: Optional[float] = None,
        damping: float = 0.9,
        max_iter: int = 200,
        convergence_iter: int = 15,
        alpha: float = 1.0,
        max_recursion_depth: int = 10,
        max_convergence_retries: int = 10,
    ):
        """
        Initialize affinity-based factorization with elimination

        Args:
            max_clique_size: Maximum size of factors/cliques
            preference: Preference parameter for affinity propagation
            damping: Damping factor (higher for better convergence)
            max_iter: Maximum iterations for affinity propagation
            convergence_iter: Iterations with no change for convergence
            alpha: Smoothing parameter for probability estimation
            max_recursion_depth: Maximum recursion depth
            max_convergence_retries: Max retries if clustering doesn't converge
        """
        self.max_clique_size = max_clique_size
        self.preference = preference
        self.damping = damping
        self.max_iter = max_iter
        self.convergence_iter = convergence_iter
        self.alpha = alpha
        self.max_recursion_depth = max_recursion_depth
        self.max_convergence_retries = max_convergence_retries

    def _compute_mutual_information_matrix(
        self,
        population: np.ndarray,
        n_vars: int,
        cardinality: np.ndarray,
        univ_prob: List[np.ndarray],
        biv_prob: List[List[np.ndarray]],
    ) -> np.ndarray:
        """Compute mutual information matrix (same as LearnAffinityFactorization)"""
        mi_matrix = np.zeros((n_vars, n_vars))

        for i in range(n_vars):
            for j in range(i + 1, n_vars):
                mi = 0.0
                card_i = int(cardinality[i])
                card_j = int(cardinality[j])

                for k in range(card_i):
                    for l in range(card_j):
                        idx = card_j * k + l
                        p_ij = biv_prob[i][j][idx]
                        p_i = univ_prob[i][k]
                        p_j = univ_prob[j][l]

                        if p_ij > 0 and p_i > 0 and p_j > 0:
                            mi += p_ij * np.log2(p_ij / (p_i * p_j))

                mi_matrix[i, j] = mi
                mi_matrix[j, i] = mi

        return mi_matrix

    def _affinity_clustering_with_retry(
        self, similarity_matrix: np.ndarray, preference: Optional[float]
    ) -> Tuple[np.ndarray, bool]:
        """
        Perform affinity propagation with retries on non-convergence

        Args:
            similarity_matrix: Similarity matrix
            preference: Preference parameter

        Returns:
            Tuple of (cluster labels, converged flag)
        """
        converged = False
        labels = None
        n_retries = 0

        while not converged and n_retries < self.max_convergence_retries:
            # Add noise on retries to help convergence
            if n_retries > 0:
                noise = np.random.randn(*similarity_matrix.shape) * 0.01 * np.mean(
                    np.abs(similarity_matrix)
                )
                sim_matrix = similarity_matrix + noise
            else:
                sim_matrix = similarity_matrix

            pref = preference if preference is not None else np.median(sim_matrix)

            try:
                ap = AffinityPropagation(
                    damping=self.damping,
                    max_iter=self.max_iter,
                    convergence_iter=self.convergence_iter,
                    preference=pref,
                    affinity="precomputed",
                    random_state=None,
                )
                ap.fit(sim_matrix)
                labels = ap.labels_
                converged = ap.n_iter_ < self.max_iter
            except Exception:
                labels = np.zeros(similarity_matrix.shape[0], dtype=int)
                converged = False

            n_retries += 1

        if labels is None:
            labels = np.zeros(similarity_matrix.shape[0], dtype=int)

        return labels, converged

    def _elimination_factorization(
        self,
        mi_matrix: np.ndarray,
        var_indices: np.ndarray,
        preference: Optional[float],
        depth: int = 0,
    ) -> List[np.ndarray]:
        """
        Factorize using elimination strategy

        Variables are clustered, and small clusters are kept as cliques.
        Large clusters are collected and recursively factorized together.

        Args:
            mi_matrix: Mutual information matrix
            var_indices: Variable indices
            preference: Preference parameter
            depth: Current recursion depth

        Returns:
            List of cliques
        """
        n_vars = len(var_indices)
        cliques = []

        # Add noise at deep recursion levels
        if depth >= self.max_recursion_depth:
            noise = np.random.randn(*mi_matrix.shape) * np.mean(mi_matrix) * 0.1
            mi_matrix = mi_matrix + noise

        # Cluster variables
        labels, converged = self._affinity_clustering_with_retry(mi_matrix, preference)

        # Separate clusters by size
        small_clusters = []
        large_cluster_vars = []

        for label in np.unique(labels):
            cluster_mask = labels == label
            cluster_vars = var_indices[cluster_mask]

            if len(cluster_vars) <= self.max_clique_size:
                small_clusters.append(cluster_vars)
            else:
                large_cluster_vars.extend(cluster_vars)

        # Add small clusters as cliques
        cliques.extend(small_clusters)

        # Recursively process large clusters together
        if len(large_cluster_vars) > 0:
            if depth < self.max_recursion_depth:
                large_vars = np.array(large_cluster_vars)

                # Create sub-matrix for large cluster variables
                var_to_idx = {v: i for i, v in enumerate(var_indices)}
                large_indices = np.array([var_to_idx[v] for v in large_vars])
                sub_mi = mi_matrix[np.ix_(large_indices, large_indices)]

                # Use median as preference for recursion
                sub_pref = np.median(sub_mi)

                # Recursive call
                sub_cliques = self._elimination_factorization(
                    sub_mi, large_vars, sub_pref, depth + 1
                )
                cliques.extend(sub_cliques)
            else:
                # Reached max recursion depth, split remaining vars into smaller cliques
                # to avoid memory issues with huge cliques
                large_vars_array = np.array(large_cluster_vars)
                for i in range(0, len(large_vars_array), self.max_clique_size):
                    chunk = large_vars_array[i:i + self.max_clique_size]
                    cliques.append(chunk)

        return cliques

    def _create_clique_structure(
        self, cliques_list: List[np.ndarray], n_vars: int
    ) -> np.ndarray:
        """Convert list of cliques to standard array format"""
        max_clique_size = max(len(c) for c in cliques_list)
        cliques_array = np.zeros((len(cliques_list), max_clique_size + 2), dtype=int)

        for i, clique in enumerate(cliques_list):
            n_vars_in_clique = len(clique)
            cliques_array[i, 0] = 0  # n_overlap
            cliques_array[i, 1] = n_vars_in_clique  # n_new
            cliques_array[i, 2 : 2 + n_vars_in_clique] = sorted(clique)

        return cliques_array

    def _learn_clique_parameters(
        self,
        cliques: np.ndarray,
        population: np.ndarray,
        cardinality: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> List[np.ndarray]:
        """Learn probability tables for each clique (optionally p-weighted)"""
        tables = []
        n_samples = population.shape[0]
        w = None if weights is None else np.asarray(weights, dtype=float)

        for i in range(cliques.shape[0]):
            n_overlap = int(cliques[i, 0])
            n_new = int(cliques[i, 1])
            clique_vars = cliques[i, 2 : 2 + n_overlap + n_new].astype(int)
            clique_vars = clique_vars[clique_vars >= 0]

            clique_cards = cardinality[clique_vars].astype(int)
            total_card = np.prod(clique_cards)

            counts = np.zeros(total_card)

            for s, sample in enumerate(population):
                idx = 0
                multiplier = 1
                for j, var in enumerate(clique_vars):
                    val = int(sample[var])
                    idx += val * multiplier
                    multiplier *= clique_cards[j]

                counts[int(idx)] += 1.0 if w is None else w[s]

            if self.alpha > 0:
                counts += self.alpha

            probs = counts / np.sum(counts)
            tables.append(probs)

        return tables

    def learn(
        self,
        generation: int,
        n_vars: int,
        cardinality: np.ndarray,
        population: np.ndarray,
        fitness: np.ndarray,
        **params: Any,
    ) -> FactorizedModel:
        """
        Learn factorization using affinity propagation with elimination

        Args:
            generation: Current generation number
            n_vars: Number of variables
            cardinality: Variable cardinalities
            population: Selected population to learn from
            fitness: Fitness values (not used)
            **params: Additional parameters

        Returns:
            Learned FactorizedModel
        """
        # Customized selection: count-scale weights (N * p) or None for uniform.
        weights = count_weights_from_p(params.get("p"), population.shape[0])

        # Approach A: vectorized, exact mutual-information matrix.
        mi_matrix = compute_mi_matrix_fast(population, cardinality, weights)

        # Determine preference
        pref = self.preference if self.preference is not None else np.median(mi_matrix)

        # Perform elimination-based factorization
        var_indices = np.arange(n_vars)
        cliques_list = self._elimination_factorization(mi_matrix, var_indices, pref)

        # Convert to standard format
        cliques = self._create_clique_structure(cliques_list, n_vars)

        # Approach B: vectorized clique probability tables (bincount).
        tables = _fast_clique_tables(cliques, population, cardinality, weights,
                                     self.alpha)

        # Create model
        model = FactorizedModel(
            structure=cliques,
            parameters=tables,
            metadata={
                "generation": generation,
                "model_type": "AffinityFactorizationElim",
                "max_clique_size": self.max_clique_size,
                "n_cliques": len(cliques_list),
                "mi_matrix": mi_matrix,
                "preference": pref,
            },
        )

        return model


# ---------------------------------------------------------------------------
# Custom numpy AP (replaces sklearn for speed + access to r/a messages)
# ---------------------------------------------------------------------------

def _affinity_propagation_numpy(S, preference=None, damping=0.5, max_iter=200,
                                convergence_iter=15):
    """Affinity propagation in pure numpy (2-3x faster than sklearn)."""
    n = S.shape[0]
    if preference is None:
        preference = np.median(S)
    S = S.copy()
    np.fill_diagonal(S, preference)

    R = np.zeros((n, n), dtype=np.float64)
    A = np.zeros((n, n), dtype=np.float64)

    prev_exemplars = np.array([], dtype=int)
    stable_count = 0
    n_iter = 0
    converged = False

    for it in range(max_iter):
        # Responsibility update
        AS = A + S
        idx1 = np.argmax(AS, axis=1)
        max1 = AS[np.arange(n), idx1]
        AS[np.arange(n), idx1] = -np.inf
        max2 = np.max(AS, axis=1)
        Rnew = S - max1[:, None]
        Rnew[np.arange(n), idx1] = S[np.arange(n), idx1] - max2
        R = damping * R + (1 - damping) * Rnew

        # Availability update
        Rp = np.maximum(R, 0)
        np.fill_diagonal(Rp, np.diag(R))
        col_sum = Rp.sum(axis=0)
        Anew = col_sum[None, :] - Rp
        dA = np.diag(Anew).copy()
        Anew = np.minimum(Anew, 0)
        np.fill_diagonal(Anew, dA)
        A = damping * A + (1 - damping) * Anew

        # Convergence check
        exemplars = np.where(np.diag(R) + np.diag(A) > 0)[0]
        n_iter = it + 1
        if np.array_equal(exemplars, prev_exemplars):
            stable_count += 1
            if stable_count >= convergence_iter:
                converged = True
                break
        else:
            stable_count = 0
            prev_exemplars = exemplars

    if len(prev_exemplars) == 0:
        return np.zeros(n, dtype=int), n_iter, False
    c = S[:, prev_exemplars]
    labels_raw = np.argmax(c, axis=1)
    _, labels = np.unique(labels_raw, return_inverse=True)
    return labels, n_iter, converged


# ---------------------------------------------------------------------------
# LearnAffinityFactorizationOpt  — all paper optimisations + performance
# ---------------------------------------------------------------------------

class LearnAffinityFactorizationOpt(LearningMethod):
    """Optimised AffEDA learner with all paper algorithms + performance gains.

    1. Connected-component pre-processing (paper Alg 4)
    2. Partitioning improvement (paper Alg 3)
    3. Adaptive delta = floor(log_r(N))
    4. Damping escalation on AP non-convergence
    5. Custom numpy AP (~2-3x vs sklearn)
    6. MI matrix caching across generations
    """

    def __init__(
        self,
        max_clique_size: int = 0,
        preference: Optional[float] = None,
        damping: float = 0.5,
        max_iter: int = 200,
        convergence_iter: int = 15,
        alpha: float = 1.0,
        max_recursion_depth: int = 30,
        pi_max_iter: int = 3,
        cc_threshold: float = 1e-12,
        mi_cache_tol: float = 0.0,
        use_numpy_ap: bool = True,
        damping_escalation: bool = True,
        max_damping_retries: int = 5,
    ):
        self.max_clique_size = max_clique_size
        self.preference = preference
        self.damping = damping
        self.max_iter = max_iter
        self.convergence_iter = convergence_iter
        self.alpha = alpha
        self.max_recursion_depth = max_recursion_depth
        self.pi_max_iter = pi_max_iter
        self.cc_threshold = cc_threshold
        self.mi_cache_tol = mi_cache_tol
        self.use_numpy_ap = use_numpy_ap
        self.damping_escalation = damping_escalation
        self.max_damping_retries = max_damping_retries
        self._cached_mi: Optional[np.ndarray] = None
        self._cached_pop_hash: Optional[int] = None

    @staticmethod
    def _connected_components(mi_matrix, threshold):
        adj = (mi_matrix > threshold).astype(np.int8)
        np.fill_diagonal(adj, 0)
        n_comp, labels = scipy_cc(adj, directed=False)
        return n_comp, labels

    @staticmethod
    def _is_homogeneous(mi_sub):
        off = mi_sub[np.triu_indices_from(mi_sub, k=1)]
        if off.size == 0:
            return True
        return np.ptp(off) < 1e-14

    @staticmethod
    def _partitioning_improvement(mi_matrix, labels, max_iter=3):
        n = len(labels)
        labels = labels.copy()
        for _ in range(max_iter):
            unique_labels = np.unique(labels)
            k = len(unique_labels)
            label_map = {lab: idx for idx, lab in enumerate(unique_labels)}
            label_idx = np.array([label_map[l] for l in labels])
            cluster_sums = np.zeros((n, k))
            cluster_counts = np.zeros(k, dtype=int)
            for j in range(k):
                mask = label_idx == j
                cluster_counts[j] = mask.sum()
                if cluster_counts[j] > 0:
                    cluster_sums[:, j] = mi_matrix[:, mask].sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                avg_sim = cluster_sums / cluster_counts[None, :]
            avg_sim = np.nan_to_num(avg_sim, nan=-np.inf)
            new_label_idx = np.argmax(avg_sim, axis=1)
            new_labels = np.array([unique_labels[idx] for idx in new_label_idx])
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
        _, labels = np.unique(labels, return_inverse=True)
        return labels

    def _run_ap(self, similarity_matrix, preference=None, damping=None):
        if damping is None:
            damping = self.damping
        if preference is None:
            preference = np.median(similarity_matrix)
        sim_flat = similarity_matrix[np.triu_indices_from(similarity_matrix, k=1)]
        if sim_flat.size > 0 and np.ptp(sim_flat) < 1e-14:
            return np.zeros(similarity_matrix.shape[0], dtype=int), False
        if self.use_numpy_ap:
            labels, _, converged = _affinity_propagation_numpy(
                similarity_matrix, preference=preference, damping=damping,
                max_iter=self.max_iter, convergence_iter=self.convergence_iter)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                warnings.simplefilter("ignore", UserWarning)
                ap = AffinityPropagation(
                    damping=damping, max_iter=self.max_iter,
                    convergence_iter=self.convergence_iter,
                    preference=preference, affinity="precomputed",
                    random_state=None)
                ap.fit(similarity_matrix)
                labels = ap.labels_
                converged = ap.n_iter_ < self.max_iter
                if np.all(labels == -1) or len(np.unique(labels)) == 0:
                    labels = np.zeros(similarity_matrix.shape[0], dtype=int)
                    converged = False
        return labels, converged

    def _run_ap_with_escalation(self, similarity_matrix, preference=None):
        damping = self.damping
        labels, converged = self._run_ap(similarity_matrix, preference, damping)
        if not self.damping_escalation:
            return labels, converged
        retries = 0
        while not converged and retries < self.max_damping_retries:
            damping = min(damping + 0.05, 0.95)
            labels, converged = self._run_ap(similarity_matrix, preference, damping)
            retries += 1
        return labels, converged

    def _recursive_factorization_opt(self, mi_matrix, var_indices, preference,
                                     depth=0, delta=5):
        n = len(var_indices)
        if n <= delta:
            return [var_indices]
        n_comp, cc_labels = self._connected_components(mi_matrix, self.cc_threshold)
        cliques = []
        for comp in range(n_comp):
            comp_mask = cc_labels == comp
            comp_vars = var_indices[comp_mask]
            comp_mi = mi_matrix[np.ix_(comp_mask, comp_mask)]
            comp_n = len(comp_vars)
            if comp_n <= 3:
                cliques.append(comp_vars)
                continue
            if self._is_homogeneous(comp_mi):
                for k in range(0, comp_n, delta):
                    cliques.append(comp_vars[k:k + delta])
                continue
            sub_cliques = self._cluster_component(
                comp_mi, comp_vars, preference, depth, delta)
            cliques.extend(sub_cliques)
        return cliques

    def _cluster_component(self, mi_matrix, var_indices, preference, depth, delta):
        n = len(var_indices)
        if n <= delta:
            return [var_indices]
        if depth >= self.max_recursion_depth:
            return [var_indices[k:k + delta] for k in range(0, n, delta)]

        pref = preference if preference is not None else np.median(mi_matrix)
        add_noise = depth >= self.max_recursion_depth - 1
        if add_noise:
            noise = np.random.randn(n, n) * 0.01 * np.mean(np.abs(mi_matrix))
            mi_input = mi_matrix + (noise + noise.T) / 2
        else:
            mi_input = mi_matrix
        labels, converged = self._run_ap_with_escalation(mi_input, pref)

        if self.pi_max_iter > 0:
            labels = self._partitioning_improvement(
                mi_matrix, labels, self.pi_max_iter)

        unique_labels = np.unique(labels)
        cliques = []
        for lab in unique_labels:
            cluster_mask = labels == lab
            cluster_vars = var_indices[cluster_mask]
            cluster_size = len(cluster_vars)
            if cluster_size > delta and depth < self.max_recursion_depth:
                cluster_mi = mi_matrix[np.ix_(cluster_mask, cluster_mask)]
                if preference is None:
                    sub_pref = np.median(cluster_mi)
                else:
                    mi_range = np.ptp(cluster_mi)
                    sub_pref = np.random.rand() * mi_range + np.min(cluster_mi)
                sub_cliques = self._cluster_component(
                    cluster_mi, cluster_vars, sub_pref, depth + 1, delta)
                cliques.extend(sub_cliques)
            elif cluster_size > delta:
                for k in range(0, cluster_size, delta):
                    cliques.append(cluster_vars[k:k + delta])
            else:
                cliques.append(cluster_vars)
        return cliques

    @staticmethod
    def _compute_adaptive_delta(pop_size, r_max):
        if r_max < 2:
            r_max = 2
        return max(2, int(np.floor(np.log(pop_size) / np.log(r_max))))

    def _get_mi_matrix(self, population, cardinality, weights):
        if self.mi_cache_tol > 0:
            pop_hash = hash(population.data.tobytes())
            if self._cached_mi is not None and pop_hash == self._cached_pop_hash:
                return self._cached_mi
        mi = compute_mi_matrix_fast(population, cardinality, weights)
        if self.mi_cache_tol > 0:
            if (self._cached_mi is not None
                    and np.linalg.norm(mi - self._cached_mi) < self.mi_cache_tol):
                return self._cached_mi
            self._cached_mi = mi
            self._cached_pop_hash = pop_hash
        return mi

    def learn(self, generation, n_vars, cardinality, population, fitness,
              **params) -> FactorizedModel:
        weights = count_weights_from_p(params.get("p"), population.shape[0])
        cardinality = np.asarray(cardinality)
        mi_matrix = self._get_mi_matrix(population, cardinality, weights)

        if self.max_clique_size <= 0:
            r_max = int(cardinality.max())
            delta = self._compute_adaptive_delta(population.shape[0], r_max)
        else:
            delta = self.max_clique_size

        pref = self.preference if self.preference is not None else np.median(mi_matrix)
        var_indices = np.arange(n_vars)
        cliques_list = self._recursive_factorization_opt(
            mi_matrix, var_indices, pref, depth=0, delta=delta)

        cliques = self._create_clique_structure(cliques_list, n_vars)
        tables = _fast_clique_tables(
            cliques, population, cardinality, weights, self.alpha)

        return FactorizedModel(
            structure=cliques, parameters=tables,
            metadata={
                "generation": generation,
                "model_type": "AffinityFactorizationOpt",
                "max_clique_size": delta,
                "n_cliques": len(cliques_list),
                "mi_matrix": mi_matrix,
                "preference": pref,
            })

    @staticmethod
    def _create_clique_structure(cliques_list, n_vars):
        max_clique_size = max(len(c) for c in cliques_list) if cliques_list else 1
        arr = np.zeros((len(cliques_list), max_clique_size + 2), dtype=int)
        for i, clique in enumerate(cliques_list):
            nv = len(clique)
            arr[i, 0] = 0
            arr[i, 1] = nv
            arr[i, 2:2 + nv] = sorted(clique)
        return arr
