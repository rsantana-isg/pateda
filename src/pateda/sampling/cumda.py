"""
Constraint Univariate Marginal Distribution Algorithm (CUMDA) sampling

Implements sampling for CUMDA models with unitation constraints.
Unlike standard UMDA which samples each variable independently, CUMDA samples
a fixed number of variables to set to 1, ensuring solutions satisfy the constraint.

Sampling Algorithm:
1. Extract marginal probabilities p^s_i(x_i=1,t) from the model
2. Normalize: q_i = p^s_i(x_i=1,t) / Σ_j p^s_j(x_j=1,t)
3. For each individual:
   a. Sample r variables without replacement using probabilities q_i
   b. Set sampled variables to 1, rest to 0

The key innovation is using Stochastic Universal Sampling (SUS) for selecting
which variables to set to 1. SUS has several advantages:
- Zero bias: expected sampling frequency matches q_i exactly
- Minimal spread: number of times variable i is set is in {⌊q_i⌋, ⌈q_i⌉}
- Lower variance than roulette wheel selection
- Ensures the sample closely matches the probability distribution

References:
- Santana, R., & Ochoa, A. "A Constraint Univariate Marginal Distribution Algorithm."
- Baker, J. E. (1987). "Reducing bias and inefficiency in the selection algorithm."
"""

from typing import Any, Literal, Optional
import numpy as np

from pateda.core.components import SamplingMethod
from pateda.core.models import Model, FactorizedModel
from pateda.sampling.utils import stochastic_universal_sampling


def _nonzero_value_tables(model: FactorizedModel, n_vars: int):
    """Per-variable probability of being non-zero and the distribution of its non-zero value.

    Binary models store ``[p(0), p(1)]`` (``p_nz = p(1)``, the only non-zero value is 1);
    multi-valued models store the full marginal over ``r_i`` values (``p_nz = sum(p[1:])``).
    """
    tables = [np.asarray(t, dtype=float) for t in model.parameters]
    p_nz = np.array([t[1:].sum() for t in tables])
    values = [t[1:] for t in tables]
    return p_nz, values


def _assign_nonzero_values(pop: np.ndarray, values, cardinality, rng) -> None:
    """Replace the 1s marking active entries with values drawn from each variable's
    conditional distribution over its non-zero values (in place; binary => no-op)."""
    card_arr = np.asarray(cardinality, dtype=int)
    if card_arr.ndim == 0:
        card_arr = np.full(pop.shape[1], int(card_arr), dtype=int)
    for v in range(pop.shape[1]):
        r = int(card_arr[v])
        if r <= 2:
            continue
        rows = np.flatnonzero(pop[:, v] != 0)
        if rows.size == 0:
            continue
        w = np.asarray(values[v], dtype=float)
        w = w / w.sum() if w.sum() > 0 else np.full(r - 1, 1.0 / (r - 1))
        pop[rows, v] = 1 + rng.choice(r - 1, size=rows.size, p=w)


class SampleCUMDA(SamplingMethod):
    """
    Sample population from a CUMDA model with unitation constraint

    Generates binary solutions where exactly r variables are set to 1,
    using Stochastic Universal Sampling for low variance.

    Attributes:
        n_samples: Number of individuals to sample
        n_ones: Number of ones each solution should have (r in the paper)
        method: How the ``n_ones`` variables are drawn:

            * ``"sus"`` (default): Stochastic Universal Sampling over the
              variables in their fixed index order (original behaviour).  With
              many variables of similar probability the fixed order makes the
              pointer pattern reuse the same neighbourhoods, which collapses
              diversity (coverage 0.64 vs 0.97 at n=1802, k=10).
            * ``"permuted_sus"``: SUS over a fresh random permutation of the
              variables for every individual (variable-order independent).
            * ``"choice"``: ``rng.choice(n, n_ones, replace=False, p=q)``,
              exact sampling without replacement.

        In every mode, if a draw returns duplicates (possible with SUS when
        some ``q_i * n_ones > 1``) the missing ones are drawn without
        replacement among the remaining variables, so each individual has
        *exactly* ``n_ones`` ones.  ``"permuted_sus"`` and ``"choice"`` are
        deterministic for a given ``rng`` seed.
    """

    _METHODS = ("sus", "permuted_sus", "choice")

    def __init__(
        self,
        n_samples: int,
        n_ones: int,
        method: Literal["sus", "permuted_sus", "choice"] = "sus",
    ):
        """
        Initialize CUMDA sampling

        Args:
            n_samples: Number of individuals to sample
            n_ones: Number of variables to set to 1 in each solution (unitation value)
            method: ``"sus"`` (default), ``"permuted_sus"`` or ``"choice"``.
        """
        if method not in self._METHODS:
            raise ValueError(f"method must be one of {self._METHODS}, got {method!r}")
        self.n_samples = n_samples
        self.n_ones = n_ones
        self.method = method

    def _draw(self, q_probs: np.ndarray, n_ones: int, rng: np.random.Generator) -> np.ndarray:
        """Return ``n_ones`` distinct variable indices for one individual."""
        n_vars = q_probs.shape[0]
        if n_ones == 0:
            return np.zeros(0, dtype=int)
        if self.method == "choice":
            nz = int(np.count_nonzero(q_probs))
            if nz >= n_ones:
                return rng.choice(n_vars, size=n_ones, replace=False, p=q_probs)
            first = np.flatnonzero(q_probs)
            rest = np.setdiff1d(np.arange(n_vars), first)
            extra = rng.choice(rest, size=n_ones - nz, replace=False)
            return np.concatenate([first, extra])
        if self.method == "permuted_sus":
            perm = rng.permutation(n_vars)
            cum = np.cumsum(q_probs[perm])
            idx = np.unique(perm[np.minimum(stochastic_universal_sampling(n_ones, cum, rng), n_vars - 1)])
        else:
            cum = np.cumsum(q_probs)
            idx = np.unique(np.minimum(stochastic_universal_sampling(n_ones, cum, rng), n_vars - 1))
        if idx.shape[0] < n_ones:  # duplicates: top up without replacement
            mask = np.ones(n_vars, dtype=bool)
            mask[idx] = False
            rest = np.flatnonzero(mask)
            w = q_probs[rest]
            if w.sum() > 0 and np.count_nonzero(w) >= n_ones - idx.shape[0]:
                w = w / w.sum()
                extra = rng.choice(rest, size=n_ones - idx.shape[0], replace=False, p=w)
            else:
                extra = rng.choice(rest, size=n_ones - idx.shape[0], replace=False)
            idx = np.concatenate([idx, extra])
        return idx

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
        Sample new population from CUMDA model with unitation constraint

        Args:
            n_vars: Number of variables
            model: FactorizedModel learned by CUMDA
            cardinality: Variable cardinalities (all 2 = binary; some > 2 = the constraint
                counts non-zero entries and active entries take values from the model)
            aux_pop: Auxiliary population (not used)
            aux_fitness: Auxiliary fitness (not used)
            rng: Random number generator (optional)
            **params: Additional parameters
                     - n_samples: Override instance n_samples
                     - n_ones: Override instance n_ones

        Returns:
            Sampled population (n_samples, n_vars) where each row has exactly n_ones ones

        Raises:
            TypeError: If model is not a FactorizedModel
            ValueError: If cardinalities are not binary or n_ones is invalid
        """
        if rng is None:
            rng = np.random.default_rng()

        if not isinstance(model, FactorizedModel):
            raise TypeError(f"Expected FactorizedModel, got {type(model)}")

        cardinality = np.asarray(cardinality)
        if np.any(cardinality < 2):
            raise ValueError("CUMDA needs every variable to have at least 2 values")

        # Get parameters
        n_samples = params.get("n_samples", self.n_samples)
        n_ones = params.get("n_ones", self.n_ones)

        # Validate n_ones
        if n_ones < 0 or n_ones > n_vars:
            raise ValueError(f"n_ones ({n_ones}) must be between 0 and {n_vars}")

        # Extract marginal probabilities p(x_i = 1) from the model
        p_ones, values = _nonzero_value_tables(model, n_vars)   # p(x_i != 0) for each variable

        # Normalize to get selection probabilities
        # q_i = p^s_i(x_i=1,t) / S where S = sum of all p^s_j(x_j=1,t)
        S = np.sum(p_ones)

        if S == 0:
            # Edge case: if all probabilities are zero, use uniform
            q_probs = np.ones(n_vars) / n_vars
        else:
            q_probs = p_ones / S

        # Initialize population (all zeros)
        new_pop = np.zeros((n_samples, n_vars), dtype=int)

        # Sample each individual (exactly n_ones distinct variables set to 1)
        for i in range(n_samples):
            new_pop[i, self._draw(q_probs, n_ones, rng)] = 1
        if np.any(cardinality > 2):
            _assign_nonzero_values(new_pop, values, cardinality, rng)

        return new_pop


class SampleCUMDARange(SamplingMethod):
    """
    Sample population from a CUMDA model with unitation range constraint

    Generates binary solutions where the number of ones is within [min_ones, max_ones].
    For each individual, randomly chooses a target number of ones within the range,
    then samples that many variables.

    Attributes:
        n_samples: Number of individuals to sample
        min_ones: Minimum number of ones (inclusive)
        max_ones: Maximum number of ones (inclusive)
    """

    def __init__(
        self,
        n_samples: int,
        min_ones: int,
        max_ones: int,
        method: Literal["sus", "permuted_sus", "choice"] = "sus",
    ):
        """
        Initialize CUMDA range sampling

        Args:
            n_samples: Number of individuals to sample
            min_ones: Minimum number of ones (inclusive)
            max_ones: Maximum number of ones (inclusive)
            method: ``"sus"`` (default), ``"permuted_sus"`` or ``"choice"``.
        """
        if method not in SampleCUMDA._METHODS:
            raise ValueError(f"method must be one of {SampleCUMDA._METHODS}, got {method!r}")
        self.n_samples = n_samples
        self.min_ones = min_ones
        self.max_ones = max_ones
        self.method = method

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
        Sample new population from CUMDA model with unitation range constraint

        Args:
            n_vars: Number of variables
            model: FactorizedModel learned by CUMDA
            cardinality: Variable cardinalities (all 2 = binary; some > 2 = the constraint
                counts non-zero entries and active entries take values from the model)
            aux_pop: Auxiliary population (not used)
            aux_fitness: Auxiliary fitness (not used)
            rng: Random number generator (optional)
            **params: Additional parameters
                     - n_samples: Override instance n_samples
                     - min_ones: Override instance min_ones
                     - max_ones: Override instance max_ones

        Returns:
            Sampled population where each row has between min_ones and max_ones ones

        Raises:
            TypeError: If model is not a FactorizedModel
            ValueError: If parameters are invalid
        """
        if rng is None:
            rng = np.random.default_rng()

        if not isinstance(model, FactorizedModel):
            raise TypeError(f"Expected FactorizedModel, got {type(model)}")

        cardinality = np.asarray(cardinality)
        if np.any(cardinality < 2):
            raise ValueError("CUMDA needs every variable to have at least 2 values")

        # Get parameters
        n_samples = params.get("n_samples", self.n_samples)
        min_ones = params.get("min_ones", self.min_ones)
        max_ones = params.get("max_ones", self.max_ones)

        # Validate parameters
        if min_ones < 0 or max_ones > n_vars:
            raise ValueError(
                f"min_ones ({min_ones}) and max_ones ({max_ones}) must be in [0, {n_vars}]"
            )
        if min_ones > max_ones:
            raise ValueError(f"min_ones ({min_ones}) must be <= max_ones ({max_ones})")

        # Extract marginal probabilities p(x_i = 1) from the model
        p_ones, values = _nonzero_value_tables(model, n_vars)

        # Normalize to get selection probabilities
        S = np.sum(p_ones)
        if S == 0:
            q_probs = np.ones(n_vars) / n_vars
        else:
            q_probs = p_ones / S

        # Initialize population (all zeros)
        new_pop = np.zeros((n_samples, n_vars), dtype=int)
        drawer = SampleCUMDA(n_samples=1, n_ones=0, method=self.method)

        # Sample each individual with exact chosen unitation in [min_ones, max_ones]
        for i in range(n_samples):
            n_ones_this = int(rng.integers(min_ones, max_ones + 1))
            if n_ones_this > 0:
                selected_indices = drawer._draw(q_probs, n_ones_this, rng)
                new_pop[i, selected_indices] = 1
        if np.any(cardinality > 2):
            _assign_nonzero_values(new_pop, values, cardinality, rng)

        return new_pop
