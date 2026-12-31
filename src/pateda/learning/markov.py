"""
k-order Markov Chain EDA learning

Implements k-order Markov chain models for EDAs. Markov chains are a special type
of factorized distribution where variables have sequential dependencies following
a predefined ordering.

Markov Chain Factorization:
The k-order Markov model factorizes as:
    p_MK(x) = p(x₁, ..., x_{k+1}) * ∏ᵢ₌ₖ₊₂ⁿ p(xᵢ | xᵢ₋₁, ..., xᵢ₋ₖ)

This means:
- The first k+1 variables have a joint distribution (initial distribution)
- Each subsequent variable depends on the k previous variables
- The dependency structure forms a chain following the variable ordering

Markov Property:
A sequence has the Markov property if the conditional distribution of future
states depends only on the present state and k previous states, not on the
entire history. Formally:
    p(xᵢ | x₁, ..., xᵢ₋₁) = p(xᵢ | xᵢ₋ₖ, ..., xᵢ₋₁)

Special Cases:
- k=1 (First-order Markov): Each variable depends on only the previous variable
  p(x) = p(x₁) * ∏ᵢ₌₂ⁿ p(xᵢ | xᵢ₋₁)
- k=0 (Zero-order): Reduces to UMDA (all variables independent)
- k=n-1: Full joint distribution (no independence assumptions)

Advantages:
- More expressive than UMDA (can model sequential dependencies)
- Less complex than full Bayesian networks
- Natural for problems with inherent sequential structure
- Parameter estimation is straightforward (frequency counting)
- Linear number of cliques O(n) vs. potentially exponential for general BNs

Limitations:
- Assumes a specific variable ordering (ordering matters!)
- Can only model chain-structured dependencies
- Cannot represent arbitrary dependency patterns
- May not fit problems without natural sequential structure

Relationship to Markov Random Fields (MRFs):
Markov chains are directed models (Bayesian networks with chain structure).
Markov Random Fields are undirected graphical models where:
- Nodes represent variables
- Edges represent direct probabilistic dependencies
- Factorization based on cliques (fully connected subsets)
- Can represent more complex dependency patterns than chains

When to use Markov Chains:
- Problem has natural sequential ordering (e.g., scheduling, sequencing)
- Variables exhibit temporal or spatial dependencies
- Want middle ground between UMDA and full Bayesian networks
- Need efficient learning and sampling

Computational Complexity:
- Learning: O(n * m * k^(k+1)) where n=variables, m=samples, k=chain order, k=max cardinality
- More efficient than general Bayesian networks for long chains
- Memory: O(n * k^(k+1)) for storing conditional probability tables

Based on MATEDA-2.0 factorized distributions and Markov chain models.

References:
- Mühlenbein, H. (1997). "The equation for response to selection and its use for
  prediction." Evolutionary Computation, 5(3):303-346.
- Höns, R. (2005). "Estimation of Distribution Algorithms and Minimum Relative
  Entropy." PhD Thesis, University of Bonn.
- MATEDA-2.0 User Guide, Section 4.1: "Factorized distributions" and
  Section 4.3: "Markov network based factorizations"
"""

from typing import Any, Optional
import numpy as np

from pateda.core.components import LearningMethod
from pateda.core.models import FactorizedModel
from pateda.learning.utils.weights import count_weights_from_p


class SparseConditionalTable:
    """Sparse conditional distribution p(x_var | parents) with marginal back-off.

    Only the parent contexts observed in the selected population are stored (as a
    sorted array of observed values and their cumulative weights).  For a context
    with total weight ``n_ctx`` the conditional is the Bayesian mixture

        p(v | ctx) = (count_ctx(v) + alpha * r * P(v)) / (n_ctx + alpha * r),

    i.e. the total Laplace prior mass ``alpha * r`` of the dense table, spread
    according to the smoothed univariate marginal ``P`` instead of uniformly (with
    a uniform ``P`` this is exactly the dense estimate).  An unobserved context
    falls back to ``P``.  Memory is O(#observed contexts * #distinct values) instead of
    O(prod(parent cardinalities) * r).
    """

    __slots__ = ("var", "parent_vars", "var_card", "alpha", "marginal_cdf", "contexts")

    def __init__(self, var, parent_vars, var_card, alpha, marginal_cdf, contexts):
        self.var, self.parent_vars, self.var_card = var, list(parent_vars), int(var_card)
        self.alpha = float(alpha)
        self.marginal_cdf = marginal_cdf          # cumulative smoothed marginal P (float64)
        self.contexts = contexts                  # bytes(parent values) -> (values, cdf, total)

    @property
    def n_contexts(self) -> int:
        return len(self.contexts)

    def nbytes(self) -> int:
        n = self.marginal_cdf.nbytes
        for vals, cdf, _ in self.contexts.values():
            n += vals.nbytes + cdf.nbytes
        return n

    def sample(self, parent_rows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Sample one value per row of ``parent_rows`` (shape (m, n_parents), int32)."""
        # keys are the raw bytes of int32 rows: any other dtype/layout would silently
        # miss every context and fall back to the marginal
        parent_rows = np.ascontiguousarray(parent_rows, dtype=np.int32)
        if parent_rows.ndim != 2:
            raise ValueError("parent_rows must be 2-D (m, n_parents)")
        m = parent_rows.shape[0]
        out = np.empty(m, dtype=int)
        u = rng.random(m)
        u2 = rng.random(m)
        fallback = np.ones(m, dtype=bool)
        keys = [row.tobytes() for row in parent_rows] if parent_rows.shape[1] else [b""] * m
        for i, key in enumerate(keys):
            ctx = self.contexts.get(key)
            if ctx is None:
                continue
            vals, cdf, total = ctx
            denom = total + self.alpha * self.var_card
            if denom > 0.0 and total > 0.0 and u[i] < total / denom:   # empirical branch
                out[i] = vals[min(int(np.searchsorted(cdf, u2[i] * cdf[-1], side="right")),
                                  len(vals) - 1)]
                fallback[i] = False
        if fallback.any():
            idx = np.searchsorted(self.marginal_cdf, u2[fallback] * self.marginal_cdf[-1],
                                  side="right")
            out[fallback] = np.minimum(idx, self.var_card - 1)
        return out

    def prob(self, ctx_values: np.ndarray, value: int) -> float:
        """p(value | ctx) (for tests / diagnostics)."""
        pm = np.diff(np.concatenate([[0.0], self.marginal_cdf])) / self.marginal_cdf[-1]
        ctx = self.contexts.get(np.asarray(ctx_values, dtype=np.int32).tobytes())
        if ctx is None:
            return float(pm[value])
        vals, cdf, total = ctx
        counts = np.diff(np.concatenate([[0.0], cdf]))
        c = float(counts[vals == value].sum()) if np.any(vals == value) else 0.0
        a = self.alpha * self.var_card
        denom = total + a
        if denom <= 0.0:
            return float(pm[value])
        return (c + a * float(pm[value])) / denom


class LearnMarkovChain(LearningMethod):
    """
    Learn a k-order Markov Chain model (MK-EDA)

    The k-order Markov model assumes that each variable depends on the k previous
    variables in a sequential ordering. This creates a chain structure where
    conditional dependencies follow the variable ordering.

    For k=1 (first-order Markov), each variable depends only on the immediately
    previous variable. For k>1, dependencies extend to k previous variables.
    """

    def __init__(self, k: int = 1, alpha: float = 1.0, sparse=False):
        """
        Initialize k-order Markov Chain learning

        Args:
            k: Order of the Markov chain (number of previous variables each depends on)
            alpha: Smoothing parameter for probability estimation (Laplace smoothing)
            sparse: False (dense tables, default), True (sparse tables with marginal
                back-off, for high-cardinality variables) or "auto" (sparse when some
                table ``prod(parent cardinalities) * r_i`` exceeds 4096 cells).
                In sparse mode the first k variables use lower-order conditionals
                (no joint table over the first k+1 variables is built).
        """
        if k < 1:
            raise ValueError("k must be at least 1 for Markov chains")
        if sparse not in (True, False, "auto"):
            raise ValueError("sparse must be True, False or 'auto'")
        self.k = k
        self.alpha = alpha
        self.sparse = sparse

    def _use_sparse(self, n_vars: int, cardinality: np.ndarray) -> bool:
        if self.sparse == "auto":
            card = np.asarray(cardinality, dtype=float)
            cells = [float(np.prod(card[max(0, v - self.k):v + 1])) for v in range(n_vars)]
            return max(cells) > 4096
        return bool(self.sparse)

    def _learn_sparse(self, generation, n_vars, cardinality, population, weights, alpha):
        """Sparse k-order chain: one :class:`SparseConditionalTable` per variable."""
        pop = np.asarray(population)
        n = pop.shape[0]
        card_arr = np.asarray(cardinality, dtype=int)
        if pop.ndim != 2 or pop.shape[1] != n_vars or card_arr.shape[0] != n_vars:
            raise ValueError("population / cardinality shape does not match n_vars")
        if n and (pop.min() < 0 or np.any(pop.max(axis=0) >= card_arr)):
            raise ValueError("population contains values outside [0, cardinality)")
        w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != (n,):
            raise ValueError("weights must have one entry per individual")
        tables, cliques = [], []
        for var in range(n_vars):
            lo = max(0, var - self.k)
            parents = list(range(lo, var))
            r = int(cardinality[var])
            marg = np.bincount(pop[:, var].astype(int), weights=w, minlength=r) + alpha
            msum = float(marg.sum())
            marg = marg / msum if msum > 0.0 else np.full(r, 1.0 / r)
            ctxs = {}
            if parents:
                groups = {}
                keys = np.ascontiguousarray(pop[:, lo:var].astype(np.int32))
                for i in range(n):
                    groups.setdefault(keys[i].tobytes(), []).append(i)
                for key, rows in groups.items():
                    vals, inv = np.unique(pop[rows, var].astype(int), return_inverse=True)
                    cnt = np.bincount(inv, weights=w[rows], minlength=len(vals))
                    ctxs[key] = (vals.astype(np.int32), np.cumsum(cnt), float(cnt.sum()))
            tables.append(SparseConditionalTable(var, parents, r, alpha, np.cumsum(marg), ctxs))
            cliques.append([len(parents), 1] + parents + [var])
        width = max(len(c) for c in cliques)
        arr = np.zeros((n_vars, width), dtype=int)
        for i, c in enumerate(cliques):
            arr[i, :len(c)] = c
        return FactorizedModel(
            structure=arr, parameters=tables,
            metadata={"generation": generation, "model_type": "Markov Chain",
                      "order_k": self.k, "alpha": alpha, "sparse": True})

    def _learn_joint_initial(
        self,
        population: np.ndarray,
        cardinality: np.ndarray,
        n_samples: int,
        weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Learn joint distribution for first k+1 variables

        Args:
            population: Population data
            cardinality: Variable cardinalities
            n_samples: Number of samples

        Returns:
            Probability table for joint distribution of first k+1 variables
        """
        n_init_vars = self.k + 1
        init_cards = [int(cardinality[i]) for i in range(n_init_vars)]

        # Calculate number of possible configurations
        n_configs = int(np.prod(init_cards))

        # Count occurrences of each configuration
        counts = np.zeros(n_configs)

        for sample_idx in range(n_samples):
            # Calculate configuration index using mixed-radix numbering
            config_idx = 0
            mult = 1
            for var_idx in range(n_init_vars):
                config_idx += int(population[sample_idx, var_idx]) * mult
                mult *= init_cards[var_idx]

            counts[config_idx] += 1.0 if weights is None else weights[sample_idx]

        # Apply smoothing
        if self.alpha > 0:
            counts += self.alpha

        # Normalize to probabilities
        probabilities = counts / np.sum(counts)

        # Reshape to multidimensional array for easier indexing
        prob_table = probabilities.reshape(init_cards)

        return prob_table

    def _learn_conditional(
        self,
        var: int,
        population: np.ndarray,
        cardinality: np.ndarray,
        n_samples: int,
        weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Learn conditional distribution p(x_var | x_{var-k}, ..., x_{var-1})

        Args:
            var: Variable index
            population: Population data
            cardinality: Variable cardinalities
            n_samples: Number of samples

        Returns:
            Conditional probability table
        """
        # Variables that this variable depends on (k previous variables)
        parent_vars = list(range(var - self.k, var))
        parent_cards = [int(cardinality[i]) for i in parent_vars]
        var_card = int(cardinality[var])

        # Number of parent configurations
        n_parent_configs = int(np.prod(parent_cards))

        # Calculate parent configuration indices for all samples
        parent_configs = np.zeros(n_samples, dtype=int)
        for sample_idx in range(n_samples):
            config_idx = 0
            mult = 1
            for i, parent_var in enumerate(parent_vars):
                config_idx += int(population[sample_idx, parent_var]) * mult
                mult *= parent_cards[i]
            parent_configs[sample_idx] = config_idx

        # Count conditional occurrences
        # cpd[parent_config, var_value] = count
        cpd = np.zeros((n_parent_configs, var_card))

        for sample_idx in range(n_samples):
            parent_config = parent_configs[sample_idx]
            var_value = int(population[sample_idx, var])
            cpd[parent_config, var_value] += (
                1.0 if weights is None else weights[sample_idx]
            )

        # Apply smoothing and normalize
        if self.alpha > 0:
            cpd += self.alpha

        # Normalize each row to get conditional probabilities.
        # Parent configurations unobserved in the selected population yield an
        # all-zero row; fall back to a uniform distribution for those rows so
        # we never divide by zero.
        row_sums = cpd.sum(axis=1, keepdims=True)
        empty_rows = (row_sums.squeeze(-1) == 0)
        if np.any(empty_rows):
            cpd[empty_rows, :] = 1.0 / var_card
            row_sums[empty_rows, 0] = 1.0
        cpd = cpd / row_sums

        return cpd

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
        Learn k-order Markov Chain model from population

        Args:
            generation: Current generation number
            n_vars: Number of variables
            cardinality: Variable cardinalities
            population: Selected population to learn from
            fitness: Fitness values (not used for Markov learning)
            **params: Additional parameters
                     - alpha: Override smoothing parameter

        Returns:
            Learned FactorizedModel with Markov chain structure

        Note:
            The structure is represented using cliques format:
            - First clique: variables 0 to k (k+1 variables total)
            - Subsequent cliques: for each variable i from k+1 to n-1,
              clique contains variables (i-k, ..., i-1, i)
        """
        alpha = params.get("alpha", self.alpha)
        n_samples = population.shape[0]

        # Customized selection: count-scale weights (N * p) or None for uniform.
        weights = count_weights_from_p(params.get("p"), n_samples)

        if self._use_sparse(n_vars, cardinality):
            return self._learn_sparse(generation, n_vars, cardinality, population, weights, alpha)

        # Cliques structure for k-order Markov chain
        # Format: [n_overlap, n_new, overlap_indices..., new_indices...]

        cliques = []
        tables = []

        # First clique: joint distribution over first k+1 variables
        first_clique = np.zeros(2 + self.k + 1, dtype=int)
        first_clique[0] = 0  # No overlapping variables
        first_clique[1] = self.k + 1  # k+1 new variables
        for i in range(self.k + 1):
            first_clique[2 + i] = i  # Variable indices

        cliques.append(first_clique)
        tables.append(
            self._learn_joint_initial(population, cardinality, n_samples, weights)
        )

        # Subsequent cliques: conditional distributions
        # Each variable from k+1 onwards depends on k previous variables
        for var in range(self.k + 1, n_vars):
            # This clique has k overlap variables (the parents) and 1 new variable
            clique = np.zeros(2 + self.k + 1, dtype=int)
            clique[0] = self.k  # k overlapping variables (parents)
            clique[1] = 1  # 1 new variable

            # Overlap variables (parents): var-k to var-1
            for i in range(self.k):
                clique[2 + i] = var - self.k + i

            # New variable
            clique[2 + self.k] = var

            cliques.append(clique)
            tables.append(
                self._learn_conditional(var, population, cardinality, n_samples, weights)
            )

        # Convert cliques list to numpy array with padding
        max_clique_size = max(len(c) for c in cliques)
        cliques_array = np.zeros((len(cliques), max_clique_size), dtype=int)
        for i, clique in enumerate(cliques):
            cliques_array[i, :len(clique)] = clique

        # Create and return model
        model = FactorizedModel(
            structure=cliques_array,
            parameters=tables,
            metadata={
                "generation": generation,
                "model_type": "Markov Chain",
                "order_k": self.k,
                "alpha": alpha,
            },
        )

        return model
