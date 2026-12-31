"""
MIMIC (Mutual Information Maximization for Input Clustering)

MIMIC is an EDA that builds a chain-structured probabilistic model by selecting
variables based on minimum conditional entropy. It creates a specific dependency
chain where each variable depends on at most one other variable.

The algorithm:
1. Start with the variable having minimum entropy (most predictable)
2. Iteratively add variables with minimum conditional entropy given the chain head
3. Each new variable becomes the new head of the chain

This creates a chain structure: X_1 <- X_2 <- ... <- X_n where each variable
depends only on its predecessor in the chain.

References:
    - De Bonet, J. S., Isbell, C. L., & Viola, P. (1997). MIMIC: Finding optima
      by estimating probability densities. In Advances in neural information
      processing systems (pp. 424-430).
    - Pelikan, M., Goldberg, D. E., & Lobo, F. G. (2002). A survey of optimization
      by building and using probabilistic models. Computational Optimization and
      Applications, 21(1), 5-20.
"""

from typing import Any, List, Optional, Tuple
import numpy as np

from pateda.core.components import LearningMethod
from pateda.core.models import FactorizedModel
from pateda.learning.utils.marginal_prob import find_marginal_prob
from pateda.learning.utils.weights import (
    count_weights_from_p,
    weighted_univariate_counts,
    weighted_bivariate_counts,
)


class LearnMIMIC(LearningMethod):
    """
    Learn a MIMIC (Mutual Information Maximization for Input Clustering) model

    MIMIC builds a chain-structured model where each variable depends on at most
    one other variable. The chain is constructed by selecting variables based on
    minimum conditional entropy, which tends to create a dependency structure that
    captures the most important relationships in the data.

    The probability distribution factorizes as a chain:
    P(X) = P(X_root) * ∏_i P(X_i | parent(X_i))

    where each variable has exactly one parent (except the root).
    """

    def __init__(self, alpha: float = 1.0, epsilon: float = 1e-10):
        """
        Initialize MIMIC learning

        Args:
            alpha: Smoothing parameter for Laplace estimation (default: 0.0)
            epsilon: Small value to avoid log(0) in entropy calculations
        """
        self.alpha = alpha
        self.epsilon = epsilon

    def _compute_entropy(
        self,
        var_idx: int,
        population: np.ndarray,
        cardinality: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> float:
        """
        Compute entropy of a variable

        Args:
            var_idx: Index of the variable
            population: Population data
            cardinality: Variable cardinalities
            weights: Optional count-scale weights (``N * p``) for customized
                     selection (``None`` -> uniform raw counts).

        Returns:
            Entropy value H(X_i)
        """
        k = int(cardinality[var_idx])
        pop_size = population.shape[0]

        # Count occurrences (optionally probability/fitness weighted)
        counts = weighted_univariate_counts(population[:, var_idx], k, weights)

        # Calculate probabilities with smoothing
        probs = (counts + self.alpha) / (pop_size + k * self.alpha)

        # Calculate entropy
        entropy = 0.0
        for p in probs:
            if p > self.epsilon:
                entropy -= p * np.log2(p)

        return entropy

    def _compute_conditional_entropy(
        self,
        var_idx: int,
        parent_idx: int,
        population: np.ndarray,
        cardinality: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> float:
        """
        Compute conditional entropy H(X_i | X_parent)

        Args:
            var_idx: Index of the variable
            parent_idx: Index of the parent variable
            population: Population data
            cardinality: Variable cardinalities
            weights: Optional count-scale weights (``N * p``) for customized
                     selection (``None`` -> uniform raw counts).

        Returns:
            Conditional entropy value H(X_i | X_parent)
        """
        k_var = int(cardinality[var_idx])
        k_parent = int(cardinality[parent_idx])
        pop_size = population.shape[0]

        # Compute joint counts (parent as row variable; optionally weighted)
        joint_counts = weighted_bivariate_counts(
            population[:, parent_idx], population[:, var_idx], k_parent, k_var, weights
        )

        # Compute conditional entropy
        cond_entropy = 0.0
        for parent_val in range(k_parent):
            # Count for this parent value
            parent_count = np.sum(joint_counts[parent_val, :])

            if parent_count == 0:
                continue

            # Probability of parent value
            p_parent = parent_count / pop_size

            # Conditional probabilities P(X_i | X_parent = parent_val)
            cond_probs = (joint_counts[parent_val, :] + self.alpha) / (
                parent_count + k_var * self.alpha
            )

            # Add contribution to conditional entropy
            for p_cond in cond_probs:
                if p_cond > self.epsilon:
                    cond_entropy -= p_parent * p_cond * np.log2(p_cond)

        return cond_entropy

    def _build_chain(
        self,
        n_vars: int,
        population: np.ndarray,
        cardinality: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> List[Tuple[int, int]]:
        """
        Build the MIMIC chain structure

        Args:
            n_vars: Number of variables
            population: Population data
            cardinality: Variable cardinalities
            weights: Optional count-scale weights

        Returns:
            List of (variable, parent) tuples representing the chain structure.
            The root has parent -1.
        """
        pop_int = np.asarray(population, dtype=np.int64)
        n_samples = pop_int.shape[0]
        pop_size = float(n_samples)
        card_int = np.asarray(cardinality, dtype=int)
        alpha = self.alpha
        eps = self.epsilon

        # Fast vectorised path for binary variables (all cardinalities == 2)
        if n_vars > 0 and np.all(card_int == 2):
            w_vec = np.ones(n_samples, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
            pop_f = pop_int.astype(np.float64)
            w_pop = pop_f * w_vec[:, None]
            w_tot = float(w_vec.sum())

            c1 = w_pop.sum(axis=0)
            c0 = w_tot - c1
            denom_u = pop_size + 2.0 * alpha
            p0 = (c0 + alpha) / denom_u
            p1 = (c1 + alpha) / denom_u
            with np.errstate(divide="ignore", invalid="ignore"):
                ent = -(
                    np.where(p0 > eps, p0 * np.log2(p0), 0.0)
                    + np.where(p1 > eps, p1 * np.log2(p1), 0.0)
                )
            root_var = int(np.argmin(ent))
            linked = np.zeros(n_vars, dtype=bool)
            linked[root_var] = True
            chain = [(root_var, -1)]
            head = root_var

            with np.errstate(divide="ignore", invalid="ignore"):
                for _ in range(n_vars - 1):
                    m1 = pop_int[:, head] == 1
                    m0 = ~m1
                    n1 = float(w_vec[m1].sum())
                    n0 = w_tot - n1
                    cond_ent = np.zeros(n_vars, dtype=np.float64)
                    if n0 > 0.0:
                        c01 = w_pop[m0].sum(axis=0)
                        c00 = n0 - c01
                        d0 = n0 + 2.0 * alpha
                        q00 = (c00 + alpha) / d0
                        q01 = (c01 + alpha) / d0
                        h0 = -(
                            np.where(q00 > eps, q00 * np.log2(q00), 0.0)
                            + np.where(q01 > eps, q01 * np.log2(q01), 0.0)
                        )
                        cond_ent += (n0 / pop_size) * h0
                    if n1 > 0.0:
                        c11 = w_pop[m1].sum(axis=0)
                        c10 = n1 - c11
                        d1 = n1 + 2.0 * alpha
                        q10 = (c10 + alpha) / d1
                        q11 = (c11 + alpha) / d1
                        h1 = -(
                            np.where(q10 > eps, q10 * np.log2(q10), 0.0)
                            + np.where(q11 > eps, q11 * np.log2(q11), 0.0)
                        )
                        cond_ent += (n1 / pop_size) * h1
                    cond_ent[linked] = np.inf
                    best_var = int(np.argmin(cond_ent))
                    linked[best_var] = True
                    chain.append((best_var, head))
                    head = best_var
            return chain

        # General multi-valued path: compute all marginals once and reuse (single errstate)
        univ_prob, biv_prob = find_marginal_prob(
            pop_int, n_vars, card_int, alpha=0.0, weights=weights
        )
        linked_list = [False] * n_vars
        chain = []

        min_entropy = float("inf")
        root_var = 0
        with np.errstate(divide="ignore", invalid="ignore"):
            for i in range(n_vars):
                k = int(card_int[i])
                counts = univ_prob[i] * pop_size
                probs = (counts + alpha) / (pop_size + k * alpha)
                nz = probs > eps
                entropy_i = float(-np.sum(probs[nz] * np.log2(probs[nz])))
                if entropy_i < min_entropy:
                    min_entropy = entropy_i
                    root_var = i

            linked_list[root_var] = True
            chain.append((root_var, -1))
            current_head = root_var

            for _ in range(n_vars - 1):
                min_cond_entropy = float("inf")
                best_var = -1
                k_parent = int(card_int[current_head])

                for j in range(n_vars):
                    if linked_list[j]:
                        continue
                    k_var = int(card_int[j])
                    if current_head < j:
                        joint_counts = biv_prob[current_head][j].reshape(k_parent, k_var) * pop_size
                    else:
                        joint_counts = biv_prob[j][current_head].reshape(k_var, k_parent).T * pop_size

                    parent_counts = joint_counts.sum(axis=1)
                    active = parent_counts > 0.0
                    if np.any(active):
                        pc = parent_counts[active]
                        jc = joint_counts[active]
                        p_parent = pc / pop_size
                        cond_probs = (jc + alpha) / (pc[:, None] + k_var * alpha)
                        contrib = np.where(cond_probs > eps, cond_probs * np.log2(cond_probs), 0.0)
                        cond_entropy = float(-np.sum(p_parent * contrib.sum(axis=1)))
                    else:
                        cond_entropy = 0.0

                    if cond_entropy < min_cond_entropy:
                        min_cond_entropy = cond_entropy
                        best_var = j

                linked_list[best_var] = True
                chain.append((best_var, current_head))
                current_head = best_var

        return chain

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
        Learn MIMIC model from population

        Args:
            generation: Current generation number
            n_vars: Number of variables
            cardinality: Variable cardinalities
            population: Selected population to learn from
            fitness: Fitness values (not used for MIMIC learning)
            **params: Additional parameters
                     - alpha: Override smoothing parameter

        Returns:
            Learned FactorizedModel with chain structure
        """
        alpha = params.get("alpha", self.alpha)
        pop_int = np.asarray(population, dtype=np.int64)
        card_int = np.asarray(cardinality, dtype=int)
        n_samples = pop_int.shape[0]

        # Customized selection: count-scale weights (N * p) or None for uniform.
        weights = count_weights_from_p(params.get("p"), n_samples)

        # Build chain structure (entropies optionally weighted by p)
        chain = self._build_chain(n_vars, pop_int, card_int, weights)

        # Build cliques and tables directly for the n-1 chain edges (O(n * N) instead of O(n^2 * N))
        cliques = []
        tables = []

        for var_idx, parent_idx in chain:
            k_var = int(card_int[var_idx])

            if parent_idx == -1:
                clique = np.zeros(3)
                clique[0] = 0
                clique[1] = 1
                clique[2] = var_idx

                counts = weighted_univariate_counts(pop_int[:, var_idx], k_var, weights)
                if alpha > 0:
                    counts = counts + alpha
                tot = float(counts.sum())
                prob = counts / tot if tot > 0 else np.full(k_var, 1.0 / k_var)

                cliques.append(clique)
                tables.append(prob)
            else:
                k_parent = int(card_int[parent_idx])
                clique = np.zeros(4)
                clique[0] = 1
                clique[1] = 1
                clique[2] = parent_idx
                clique[3] = var_idx

                joint_counts = weighted_bivariate_counts(
                    pop_int[:, parent_idx], pop_int[:, var_idx], k_parent, k_var, weights
                )
                row_sums = joint_counts.sum(axis=1)
                cond_table = np.zeros((k_parent, k_var))
                for p_val in range(k_parent):
                    if row_sums[p_val] > self.epsilon * n_samples:
                        cond_table[p_val, :] = joint_counts[p_val, :] / row_sums[p_val]
                    else:
                        cond_table[p_val, :] = 1.0 / k_var
                    total = float(cond_table[p_val, :].sum())
                    if total > self.epsilon:
                        cond_table[p_val, :] /= total

                cliques.append(clique)
                tables.append(cond_table)

        # Convert to numpy array
        max_clique_size = max(len(c) for c in cliques)
        cliques_array = np.zeros((len(cliques), max_clique_size))
        for i, clique in enumerate(cliques):
            cliques_array[i, : len(clique)] = clique

        # Create and return model
        model = FactorizedModel(
            structure=cliques_array,
            parameters=tables,
            metadata={
                "generation": generation,
                "model_type": "MIMIC",
                "alpha": alpha,
                "chain_order": [var for var, _ in chain],
            },
        )

        return model
