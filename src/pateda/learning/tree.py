"""
Tree Model (Tree EDA) learning

Implements learning of tree-structured probabilistic models using maximum
spanning tree based on mutual information. Tree models are a type of Bayesian
network where the dependency graph is constrained to be a tree structure.

Tree-structured Bayesian Networks:
A tree is a special case of a Bayesian network where:
- The graph is acyclic and connected
- Each node has at most one parent (except the root which has no parent)
- The structure can be learned efficiently in O(n²) time using maximum spanning tree

The probability distribution factorizes as:
    P(X) = P(X_root) * ∏ᵢ P(Xᵢ | parent(Xᵢ))

where the root variable has no parent and all other variables have exactly one parent.

Learning Algorithm (based on Chow-Liu):
1. Compute pairwise mutual information I(Xᵢ, Xⱼ) for all variable pairs
2. Find maximum weighted spanning tree using MI as edge weights
3. Choose a root variable (typically the one involved in the highest MI edge)
4. Orient edges away from root to create directed tree
5. Learn conditional probability tables P(Xᵢ | parent(Xᵢ)) from data

Advantages over UMDA:
- Can model pairwise dependencies between variables
- Still efficient to learn and sample from (polynomial time)
- Often performs better on problems with moderate variable interactions

Relationship to other EDAs:
- COMIT: Uses tree models with incremental learning
- BMDA: Bivariate extension that models pairwise dependencies
- BOA: More general Bayesian network that can have multiple parents

When to use:
- Problems with pairwise but not higher-order variable interactions
- Need balance between model complexity and learning efficiency
- When UMDA is too simple but full Bayesian networks are too complex

Based on MATEDA-2.0 LearnTreeModel.m

References:
- Chow, C., & Liu, C. (1968). "Approximating discrete probability distributions
  with dependence trees." IEEE Transactions on Information Theory, 14(3):462-467.
- Baluja, S., & Davies, S. (1997). "Using optimal dependency-trees for
  combinatorial optimization: Learning the structure of the search space."
  ICML 1997.
- Pelikan, M., Goldberg, D.E., & Lobo, F.G. (2002). "A survey of optimization
  by building and using probabilistic models." Computational Optimization and
  Applications, 21(1):5–20.
- Santana, R. (2003). "A Markov network based factorized distribution algorithm
  for optimization." ECML 2003.
- MATEDA-2.0 User Guide, Section 4.2: "Bayesian network based factorizations"
"""

from typing import Any, Optional, List, Tuple
import numpy as np

from pateda.core.components import LearningMethod
from pateda.core.models import FactorizedModel
from pateda.learning.utils.marginal_prob import find_marginal_prob
from pateda.learning.utils.fast_mi import max_spanning_tree_cliques
from pateda.learning.utils.mutual_information import compute_mutual_information_matrix
from pateda.learning.utils.weights import count_weights_from_p
try:
    from pateda._accelerated import has_c_ktree, c_ktree
except ImportError:
    has_c_ktree = lambda: False
    c_ktree = None



class LearnTreeModel(LearningMethod):
    """
    Learn a Tree Model for EDAs

    A tree model captures dependencies between variables using a tree structure,
    where each variable has at most one parent. The tree is learned by finding
    the maximum weighted spanning tree on the mutual information matrix.

    The probability distribution factorizes as:
        P(X) = P(X_root) * ∏ᵢ P(Xᵢ | parent(Xᵢ))

    Mutual Information:
    The edge weights for the maximum spanning tree are computed using mutual
    information, which measures the statistical dependence between two variables:

        I(Xᵢ, Xⱼ) = ∑ₓᵢ,ₓⱼ P(Xᵢ=xᵢ, Xⱼ=xⱼ) log(P(Xᵢ=xᵢ, Xⱼ=xⱼ) / (P(Xᵢ=xᵢ)P(Xⱼ=xⱼ)))

    Normalized MI is computed by dividing by the product of cardinalities to make
    values comparable across variable pairs with different cardinalities.

    Clique Representation:
    In MATEDA's factorization framework, tree edges are represented as cliques:
    - Root nodes: [0, 1, child_idx, 0]
      → 0 parents, 1 new variable, variable index, unused
    - Non-root nodes: [1, 1, parent_idx, child_idx]
      → 1 parent, 1 new variable, parent index, child index

    Implementation details:
    - Uses Prim's algorithm variant for maximum spanning tree
    - Handles ties in MI values through random shuffling
    - Optional mi_threshold to create disconnected components (forest) when
      MI values are below threshold
    - Supports Laplace smoothing to avoid zero probabilities
    """

    #: ``EDA`` passes its own ``rng`` (``rng=`` in ``learn``) so tie-breaking is reproducible
    accepts_rng = True
    _rng = None

    def __init__(
        self,
        alpha: float = 1.0,
        mi_threshold: float = 1e-4,
        fast_mi: bool = True,
        min_smooth: float = 1.0,
    ):
        """
        Initialize Tree Model learning

        Args:
            alpha: Smoothing parameter for Laplace estimation (default: 1.0)
            mi_threshold: Minimum mutual information threshold for creating edges
            min_smooth: Floor of the Dirichlet pseudo-count used for the clique
                tables, ``smooth = max(alpha, min_smooth)``.  The default 1.0
                keeps the historical behaviour (at least add-one smoothing);
                large-n users can pass ``alpha=0.01, min_smooth=0.0``.
            fast_mi: If True (default) the mutual-information matrix is computed
                with :func:`pateda.learning.utils.fast_mi.normalized_mi_matrix`
                (vectorised, no dense bivariate tables, O(m) memory per pair)
                and the spanning tree with the O(n^2) vectorised Prim routine.
                Results are numerically equivalent to the reference
                implementation (``fast_mi=False``), which is kept for testing
                and is only practical for small n or small cardinalities.
        """
        self.alpha = alpha
        self.mi_threshold = mi_threshold
        self.fast_mi = fast_mi
        self.min_smooth = float(min_smooth)

    def _compute_mutual_information_matrix(
        self,
        population: np.ndarray,
        n_vars: int,
        cardinality: np.ndarray,
        univ_prob: List[np.ndarray],
        biv_prob: List[List[np.ndarray]],
    ) -> np.ndarray:
        """
        Compute normalized mutual information matrix from marginal probabilities

        Args:
            population: Population data
            n_vars: Number of variables
            cardinality: Variable cardinalities
            univ_prob: List of univariate probability distributions
            biv_prob: List of lists containing bivariate probability distributions

        Returns:
            Symmetric matrix of normalized mutual information values
        """
        mi_matrix = np.zeros((n_vars, n_vars))

        # Pre-compute univariate entropies once for all variables
        entropies = np.array([
            -sum(p * np.log(p) for p in univ_prob[i] if p > 0)
            for i in range(n_vars)
        ])

        for i in range(n_vars - 1):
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
                            mi += p_ij * np.log(p_ij / (p_i * p_j))

                # Compute normalized mutual information (symmetric uncertainty)
                denom = entropies[i] + entropies[j]
                nmi = max(0.0, min(1.0, 2.0 * mi / denom)) if denom > 0 else 0.0
                mi_matrix[i, j] = nmi
                mi_matrix[j, i] = nmi

        return mi_matrix

    def _create_tree_structure(
        self,
        mi_matrix: np.ndarray,
        n_vars: int,
    ) -> np.ndarray:
        """
        Create maximum weighted tree structure from mutual information matrix

        Uses a variant of Prim's algorithm to find maximum spanning tree.

        Args:
            mi_matrix: Symmetric matrix of mutual information values
            n_vars: Number of variables

        Returns:
            Tree structure as cliques array where each row represents a variable:
            [n_parents, n_new_vars, parent_idx, child_idx]
            For root nodes: [0, 1, child_idx, 0]
        """
        # Initialize structure
        cliques = np.zeros((n_vars, 4), dtype=int)
        cliques[:, 1] = 1  # Each clique adds one new variable

        # Tree parent tracking
        tree = np.arange(n_vars)  # Initially each node is its own parent

        # Random shuffle to avoid bias when MI values are equal
        shuffle = (self._rng if getattr(self, "_rng", None) is not None else np.random).permutation(n_vars)

        if has_c_ktree():
            mi_c = np.ascontiguousarray(mi_matrix, dtype=np.float64)
            shuff_c = np.ascontiguousarray(shuffle, dtype=np.int64)
            return c_ktree.c_create_tree_structure(mi_c, shuff_c, float(self.mi_threshold))

        if getattr(self, "fast_mi", True):
            # portable fallback (no compiled extension): same result, O(n^2)
            return max_spanning_tree_cliques(mi_matrix, float(self.mi_threshold), shuffle)

        # Reference (slow, O(n^3)) implementation. Find root: node with maximum MI value
        max_pos = np.unravel_index(np.argmax(mi_matrix), mi_matrix.shape)
        root = max_pos[0]

        # Set root
        cliques[root, :] = [0, 1, root, 0]
        tree[root] = -1
        index = [root]

        # Build tree by adding variables one at a time
        for i in range(n_vars - 1):
            max_val = -10.0
            max_son_idx = -1
            max_father_idx = -1

            # Find the edge with maximum MI connecting tree to non-tree nodes
            for j in range(n_vars):
                for k in range(n_vars):
                    j_shuffled = shuffle[j]
                    k_shuffled = shuffle[k]

                    # j is not in tree, k is in tree
                    if tree[j_shuffled] == j_shuffled and tree[k_shuffled] != k_shuffled:
                        mi_val = mi_matrix[j_shuffled, k_shuffled]
                        if mi_val > max_val:
                            max_son_idx = j_shuffled
                            max_father_idx = k_shuffled
                            max_val = mi_val

            index.append(max_son_idx)

            if max_val > self.mi_threshold:
                tree[max_son_idx] = max_father_idx
                cliques[max_son_idx, :] = [1, 1, max_father_idx, max_son_idx]
            else:
                # Create isolated root if MI is below threshold
                tree[max_son_idx] = -1
                cliques[max_son_idx, :] = [0, 1, max_son_idx, 0]

        # Reorder cliques according to the order variables were added
        cliques = cliques[index, :]

        return cliques

    def _learn_parameters(
        self,
        cliques: np.ndarray,
        population: np.ndarray,
        n_vars: int,
        cardinality: np.ndarray,
        univ_prob: List[np.ndarray],
        biv_prob: List[List[np.ndarray]],
        weights: Optional[np.ndarray] = None,
    ) -> List[np.ndarray]:
        """
        Learn conditional probability tables for tree structure.

        Computes tables directly from population counts (not via bivariate
        marginals) so that Laplace smoothing scales correctly with cardinality
        for both binary and high-cardinality variables.

        Args:
            cliques: Tree structure
            population: Population data
            n_vars: Number of variables
            cardinality: Variable cardinalities
            univ_prob: Univariate marginal probabilities (used for structure only)
            biv_prob: Bivariate marginal probabilities (used for structure only)

        Returns:
            List of probability tables (conditional or marginal)
        """
        n_samples = population.shape[0]
        # smooth: pseudo-count concentration for the Dirichlet prior
        smooth = max(self.alpha, self.min_smooth)
        w = None if weights is None else np.asarray(weights, dtype=float)
        tables = []

        for j in range(n_vars):
            n_parents = int(cliques[j, 0])

            if n_parents == 0:
                child_idx = int(cliques[j, 2])
                card_child = int(cardinality[child_idx])

                counts = np.bincount(
                    population[:, child_idx].astype(int), weights=w, minlength=card_child
                ).astype(float)
                table = (counts + smooth) / (n_samples + smooth * card_child)
                tables.append(table)

            else:
                child_idx = int(cliques[j, 3])
                parent_idx = int(cliques[j, 2])
                card_child = int(cardinality[child_idx])
                card_parent = int(cardinality[parent_idx])

                # Child's smoothed marginal: used as the Dirichlet prior centre
                # for each row of the conditional table.  When a parent value k
                # is rarely (or never) observed, row k falls back to the
                # child's marginal instead of to a flat uniform distribution.
                # This ensures that high-cardinality parents degrade gracefully
                # rather than destroying the child's effective marginal.
                c_counts = np.bincount(
                    population[:, child_idx].astype(int), weights=w, minlength=card_child
                ).astype(float)
                child_marginal = (c_counts + smooth) / (n_samples + smooth * card_child)

                joint = np.zeros((card_parent, card_child))
                pv = population[:, parent_idx].astype(int)
                cv = population[:, child_idx].astype(int)
                np.add.at(joint, (pv, cv), 1.0 if w is None else w)

                row_sums = joint.sum(axis=1, keepdims=True)
                # Bayesian MAP with Dirichlet(smooth * child_marginal) prior:
                #   P(child=l | parent=k) = (n_kl + smooth*p_l) / (n_k + smooth)
                # where p_l = child_marginal[l].  Sparse rows converge to the
                # marginal; data-rich rows converge to the empirical conditional.
                table = (joint + smooth * child_marginal[np.newaxis, :]) / (row_sums + smooth)
                tables.append(table)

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
        Learn Tree Model from population

        Args:
            generation: Current generation number
            n_vars: Number of variables
            cardinality: Variable cardinalities
            population: Selected population to learn from
            fitness: Fitness values (not used for tree learning)
            **params: Additional parameters

        Returns:
            Learned FactorizedModel with tree structure

        Note:
            The returned model has:
            - structure: Cliques array defining tree edges
            - parameters: List of conditional/marginal probability tables
        """
        self._rng = params.get("rng")
        alpha = params.get("alpha", self.alpha)

        # Customized selection: count-scale weights (N * p) or None for uniform.
        weights = count_weights_from_p(params.get("p"), population.shape[0])

        if self.fast_mi:
            # No dense bivariate tables: MI straight from (sparse) counts.
            univ_prob = biv_prob = None
            mi_matrix = compute_mutual_information_matrix(
                population, cardinality, weights=weights,
                alpha=alpha, normalize=True,
            )
        else:
            # Learn univariate and bivariate marginal probabilities (weighted)
            univ_prob, biv_prob = find_marginal_prob(
                population, n_vars, cardinality, alpha=alpha, weights=weights
            )

            # Compute mutual information matrix (from the weighted marginals)
            mi_matrix = self._compute_mutual_information_matrix(
                population, n_vars, cardinality, univ_prob, biv_prob
            )

        # Create tree structure
        cliques = self._create_tree_structure(mi_matrix, n_vars)

        # Learn parameters (conditional probability tables, weighted)
        tables = self._learn_parameters(
            cliques, population, n_vars, cardinality, univ_prob, biv_prob, weights=weights
        )

        # Create and return model
        model = FactorizedModel(
            structure=cliques,
            parameters=tables,
            metadata={
                "generation": generation,
                "model_type": "Tree",
                "alpha": alpha,
                "mi_threshold": self.mi_threshold,
                "mi_matrix": mi_matrix,
            },
        )

        return model
