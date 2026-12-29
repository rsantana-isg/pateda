"""
Tree-EDA_r: Tree EDA restricted to known variable interactions

Variant of Tree-EDA that accepts a binary interaction matrix R where
R[i, j] = 1 means that variables X_i and X_j interact. Mutual information
is computed only for pairs of variables that interact according to R.

This reduces computational cost and incorporates prior structural knowledge
about the problem into model learning.

Definition (from Santana et al., 2012):
    Tree-EDAr restricts the calculation of mutual information to those pairs
    of variables that have some potential interaction relationship. The
    interaction matrix is derived from problem structure knowledge (e.g.,
    variables that appear in the same clause of a SAT formula).

    Step 6 of Tree-EDA is modified so that mutual information between
    two variables Xi and Xj is computed only if R[i, j] = 1.

References:
- Santana, R., Mendiburu, A., and Lozano, J.A. (2012). "Structural transfer
  using EDAs: An application to multi-marker tagging SNP selection."
  Proceedings of the 2012 IEEE Congress on Evolutionary Computation (CEC-2012),
  pages 3484-3491, Brisbane, Australia.
- Santana, R. (2017). "Gray-box optimization and factorized distribution
  algorithms: where two worlds collide." arXiv:1707.03093.
"""

from typing import Any, Optional, List
import numpy as np

from pateda.core.components import LearningMethod
from pateda.core.models import FactorizedModel
from pateda.learning.utils.marginal_prob import find_marginal_prob
from pateda.learning.utils.fast_mi import max_spanning_tree_cliques
try:
    from pateda._accelerated import has_c_ktree, c_ktree
except ImportError:
    has_c_ktree = lambda: False
    c_ktree = None
from pateda.learning.utils.mutual_information import compute_mutual_information_matrix
from pateda.learning.utils.weights import count_weights_from_p


class LearnTreeModelR(LearningMethod):
    """
    Learn a Tree Model restricted to known variable interactions (Tree-EDA_r)

    Variant of LearnTreeModel that restricts mutual information computation
    to variable pairs that are known to interact, based on a binary interaction
    matrix R supplied at construction time.

    When R[i, j] = 1, the MI between X_i and X_j is computed normally.
    When R[i, j] = 0, the MI is set to 0, preventing an edge (i, j) from
    appearing in the spanning tree.

    This allows incorporating prior structural knowledge (e.g., variable
    co-occurrence in SAT clauses, adjacency in an Ising model, linkage
    disequilibrium between SNPs) to bias the tree construction toward
    known interactions, reducing both computational cost and model complexity.

    The probability distribution factorizes as:
        P(X) = P(X_root) * ∏ᵢ P(Xᵢ | parent(Xᵢ))

    where edges only connect interacting variable pairs.
    """

    #: ``EDA`` passes its own ``rng`` (``rng=`` in ``learn``) so tie-breaking is reproducible
    accepts_rng = True
    _rng = None

    def __init__(
        self,
        interaction_matrix: np.ndarray,
        alpha: float = 1.0,
        mi_threshold: float = 1e-4,
        fast_mi: bool = True,
        min_smooth: float = 1.0,
    ):
        """
        Initialize Tree-EDA_r

        Args:
            interaction_matrix: Binary matrix R of shape (n_vars, n_vars).
                R[i, j] = 1 means variables X_i and X_j interact.
                R[i, j] = 0 means MI(X_i, X_j) is not considered.
                The matrix should be symmetric; only the upper triangle is used.
            alpha: Smoothing parameter for Laplace estimation (default: 0.0)
            mi_threshold: Minimum mutual information threshold for creating edges
            min_smooth: Floor of the Dirichlet pseudo-count used for the clique
                tables, ``smooth = max(alpha, min_smooth)``.  The default 1.0
                keeps the historical behaviour (at least add-one smoothing);
                large-n users can pass ``alpha=0.01, min_smooth=0.0``.
            fast_mi: If True (default) MI is computed only for the pairs allowed
                by ``interaction_matrix`` without building the dense bivariate
                tables, and the tree is built with the O(n^2) vectorised Prim
                routine (see :mod:`pateda.learning.utils.fast_mi`).  The
                reference implementation is kept with ``fast_mi=False``.
        """
        self.interaction_matrix = np.asarray(interaction_matrix, dtype=int)
        self.alpha = alpha
        self.mi_threshold = mi_threshold
        self.fast_mi = fast_mi
        self.min_smooth = float(min_smooth)

    def _compute_restricted_mi_matrix(
        self,
        n_vars: int,
        cardinality: np.ndarray,
        univ_prob: List[np.ndarray],
        biv_prob: List[List[np.ndarray]],
    ) -> np.ndarray:
        """
        Compute mutual information matrix restricted to interacting pairs

        For pairs (i, j) where interaction_matrix[i, j] = 0, MI is set to 0.
        For interacting pairs, MI is computed from marginal probabilities.

        Args:
            n_vars: Number of variables
            cardinality: Variable cardinalities
            univ_prob: List of univariate probability distributions
            biv_prob: List of lists containing bivariate probability distributions

        Returns:
            Symmetric matrix of normalized mutual information values,
            with zeros for non-interacting pairs.
        """
        mi_matrix = np.zeros((n_vars, n_vars))

        # Pre-compute univariate entropies once for all variables
        entropies = np.array([
            -sum(p * np.log(p) for p in univ_prob[i] if p > 0)
            for i in range(n_vars)
        ])

        for i in range(n_vars - 1):
            for j in range(i + 1, n_vars):
                # Skip pairs that do not interact
                if self.interaction_matrix[i, j] == 0:
                    continue

                # Compute mutual information from marginal probabilities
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
        Create maximum weighted tree structure from restricted MI matrix

        Uses Prim's algorithm variant. Because MI is zero for non-interacting
        pairs, spanning tree edges are restricted to interacting variable pairs.

        Args:
            mi_matrix: Symmetric MI matrix (zeros for non-interacting pairs)
            n_vars: Number of variables

        Returns:
            Tree structure as cliques array where each row represents a variable:
            [n_parents, n_new_vars, parent_idx, child_idx]
            For root nodes: [0, 1, child_idx, 0]
        """
        shuffle = (self._rng if getattr(self, "_rng", None) is not None else np.random).permutation(n_vars)

        if getattr(self, "fast_mi", True):
            if has_c_ktree():
                return c_ktree.c_create_tree_structure(
                    np.ascontiguousarray(mi_matrix, dtype=np.float64),
                    np.ascontiguousarray(shuffle, dtype=np.int64),
                    float(self.mi_threshold),
                )
            return max_spanning_tree_cliques(mi_matrix, float(self.mi_threshold), shuffle)

        cliques = np.zeros((n_vars, 4), dtype=int)
        cliques[:, 1] = 1  # Each clique adds one new variable

        tree = np.arange(n_vars)  # Initially each node is its own parent

        # Reference (slow, O(n^3)) implementation. Find root: node with maximum MI value (restricted to interacting pairs)
        max_pos = np.unravel_index(np.argmax(mi_matrix), mi_matrix.shape)
        root = max_pos[0]

        cliques[root, :] = [0, 1, root, 0]
        tree[root] = -1
        index = [root]

        for i in range(n_vars - 1):
            max_val = -10.0
            max_son_idx = -1
            max_father_idx = -1

            for j in range(n_vars):
                for k in range(n_vars):
                    j_shuffled = shuffle[j]
                    k_shuffled = shuffle[k]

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
                # Create isolated root if MI is below threshold or no interaction
                tree[max_son_idx] = -1
                cliques[max_son_idx, :] = [0, 1, max_son_idx, 0]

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
        marginals) so that Laplace smoothing scales correctly with cardinality.
        See LearnTreeModel._learn_parameters for the rationale.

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

                # Dirichlet prior centred at child marginal (see LearnTreeModel
                # for the rationale): sparse rows fall back to the marginal.
                c_counts = np.bincount(
                    population[:, child_idx].astype(int), weights=w, minlength=card_child
                ).astype(float)
                child_marginal = (c_counts + smooth) / (n_samples + smooth * card_child)

                joint = np.zeros((card_parent, card_child))
                pv = population[:, parent_idx].astype(int)
                cv = population[:, child_idx].astype(int)
                np.add.at(joint, (pv, cv), 1.0 if w is None else w)

                row_sums = joint.sum(axis=1, keepdims=True)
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
        Learn Tree-EDA_r model from population

        Only computes mutual information for variable pairs with known
        interactions (interaction_matrix[i, j] = 1).

        Args:
            generation: Current generation number
            n_vars: Number of variables
            cardinality: Variable cardinalities
            population: Selected population to learn from
            fitness: Fitness values (not used for tree learning)
            **params: Additional parameters

        Returns:
            Learned FactorizedModel with restricted tree structure

        Raises:
            ValueError: If interaction_matrix shape does not match n_vars
        """
        self._rng = params.get("rng")
        if self.interaction_matrix.shape != (n_vars, n_vars):
            raise ValueError(
                f"interaction_matrix shape {self.interaction_matrix.shape} "
                f"does not match n_vars={n_vars}. "
                f"Expected ({n_vars}, {n_vars})."
            )

        alpha = params.get("alpha", self.alpha)

        # Customized selection: count-scale weights (N * p) or None for uniform.
        weights = count_weights_from_p(params.get("p"), population.shape[0])

        if self.fast_mi:
            univ_prob = biv_prob = None
            mi_matrix = compute_mutual_information_matrix(
                population, cardinality, weights=weights,
                interaction_matrix=np.triu(self.interaction_matrix, k=1),
                alpha=alpha, normalize=True,
            )
        else:
            # Learn univariate and bivariate marginal probabilities (weighted)
            univ_prob, biv_prob = find_marginal_prob(
                population, n_vars, cardinality, alpha=alpha, weights=weights
            )

            # Compute restricted mutual information matrix
            mi_matrix = self._compute_restricted_mi_matrix(
                n_vars, cardinality, univ_prob, biv_prob
            )

        # Create tree structure (restricted to interacting pairs via MI=0)
        cliques = self._create_tree_structure(mi_matrix, n_vars)

        # Learn parameters (conditional probability tables, weighted)
        tables = self._learn_parameters(
            cliques, population, n_vars, cardinality, univ_prob, biv_prob, weights=weights
        )

        n_interactions = int(np.sum(np.triu(self.interaction_matrix, k=1)))

        model = FactorizedModel(
            structure=cliques,
            parameters=tables,
            metadata={
                "generation": generation,
                "model_type": "Tree-EDA_r",
                "alpha": alpha,
                "mi_threshold": self.mi_threshold,
                "mi_matrix": mi_matrix,
                "n_interactions": n_interactions,
            },
        )

        return model
