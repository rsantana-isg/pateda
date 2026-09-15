"""
umda_rna_representation.py
==========================
Univariate Marginal Distribution Algorithm (UMDA) using the **reduced**
RNA variable representation from :mod:`rna_representation`.

In this variant, each base pair in the target RNA secondary structure is
represented as a single variable with 6 feasible values (valid WC/wobble
pairs), and adjacent mismatch / trimismatch positions are also grouped.  The
resulting cardinality vector has variable-per-position cardinalities instead
of the uniform cardinality-4 used in the standard UMDA.

The sampling and learning use the ``pateda`` library (``external/pateda``).

Reference
---------
Mühlenbein, H., & Paass, G. (1996). From recombination of genes to the
estimation of distributions I.  Binary parameters.  *PPSN 1996*, 178–187.
"""

from __future__ import annotations

import os
import sys
from typing import Callable, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Path setup for the external pateda library.
# ---------------------------------------------------------------------------
_EXTERNAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "external")
if _EXTERNAL not in sys.path:
    sys.path.insert(0, _EXTERNAL)

from pateda.core.models import FactorizedModel
from pateda.learning.umda import LearnUMDA
from pateda.sampling.fda import SampleFDA

try:
    from .eda_rna_representation import EDABaseReduced
    from .rna_representation import VarGroup
except ImportError:
    from eda_rna_representation import EDABaseReduced
    from rna_representation import VarGroup


class UMDAReduced(EDABaseReduced):
    """
    Univariate Marginal Distribution Algorithm with reduced RNA representation.

    Internally uses pateda's :class:`~pateda.learning.umda.LearnUMDA`
    for model learning and :class:`~pateda.sampling.fda.SampleFDA` for
    probabilistic simulation over the variable-cardinality reduced space.

    Parameters
    ----------
    target : str
        Target RNA secondary structure in dot-bracket notation.
    fitness_fn : callable
        ``fitness_fn(rna_sequence: str, target: str) -> float`` – lower is
        better.
    pop_size : int
        Population size per generation.
    n_select : int
        Number of best individuals kept by truncation selection.
    max_generations : int
        Maximum number of generations.
    mismatch : bool
        Group mismatch positions (default *True*).
    trimismatch : bool
        Group trimismatch positions (default *True*).
    laplace_alpha : float
        Pseudo-count for Laplace smoothing in UMDA (default 0.5).
    seed : int or None
        Random seed for reproducibility.
    verbose : bool
        Print per-generation statistics.
    """

    def __init__(
        self,
        target: str,
        fitness_fn: Callable[[str, str], float],
        pop_size: int = 200,
        n_select: int = 50,
        max_generations: int = 500,
        mismatch: bool = True,
        trimismatch: bool = True,
        laplace_alpha: float = 0.5,
        seed: Optional[int] = None,
        verbose: bool = False,
    ) -> None:
        super().__init__(
            target=target,
            fitness_fn=fitness_fn,
            pop_size=pop_size,
            n_select=n_select,
            max_generations=max_generations,
            mismatch=mismatch,
            trimismatch=trimismatch,
            seed=seed,
            verbose=verbose,
        )
        self.laplace_alpha = laplace_alpha
        # Probability array: probs[i] is a 1-D array of length cardinality[i].
        self.probs: list[np.ndarray] = []
        # Internal pateda objects – initialised in _init_model.
        self._pateda_model: Optional[FactorizedModel] = None
        self._pateda_learner: Optional[LearnUMDA] = None
        self._pateda_sampler: Optional[SampleFDA] = None
        self._pateda_rng: Optional[np.random.Generator] = None

    # ------------------------------------------------------------------

    def _init_model(self) -> None:
        """
        Initialise each reduced variable with a uniform distribution.

        The cardinality vector from the reduced representation determines the
        number of outcomes for each variable.
        """
        # Build a uniform FactorizedModel with variable cardinality.
        # pateda FactorizedModel structure: rows = (overlap, n_new_vars, var_idx)
        cliques = np.zeros((self.m, 3), dtype=int)
        cliques[:, 0] = 0                     # no overlapping variables
        cliques[:, 1] = 1                     # one new variable per clique
        cliques[:, 2] = np.arange(self.m)    # variable indices

        tables = [
            np.full(int(self.cardinality[i]), 1.0 / int(self.cardinality[i]))
            for i in range(self.m)
        ]

        self._pateda_model = FactorizedModel(
            structure=cliques,
            parameters=tables,
            metadata={"model_type": "UMDAReduced"},
        )
        self._pateda_learner = LearnUMDA(alpha=self.laplace_alpha)
        self._pateda_sampler = SampleFDA(n_samples=self.pop_size)
        self._pateda_rng = np.random.default_rng()

        # Keep self.probs in sync for inspection.
        self.probs = [
            np.full(int(self.cardinality[i]), 1.0 / int(self.cardinality[i]))
            for i in range(self.m)
        ]

    def _sample_reduced(self) -> list[list[int]]:
        """Sample ``pop_size`` reduced integer vectors using pateda's SampleFDA."""
        pop_int = self._pateda_sampler.sample(
            self.m,
            self._pateda_model,
            self.cardinality,
            rng=self._pateda_rng,
        )
        return [list(row) for row in pop_int]

    def _update_model_reduced(self, selected_int: list[list[int]]) -> None:
        """
        Re-estimate per-variable marginals from the selected reduced integer
        vectors using pateda's ``LearnUMDA``.
        """
        pop_int = np.array(selected_int, dtype=int)
        fitness_dummy = np.zeros((len(selected_int), 1))
        self._pateda_model = self._pateda_learner.learn(
            0, self.m, self.cardinality, pop_int, fitness_dummy
        )
        # Sync self.probs for inspection.
        self.probs = list(self._pateda_model.parameters)

    # ------------------------------------------------------------------
    # Convenience property
    # ------------------------------------------------------------------

    @property
    def marginals(self) -> list[np.ndarray]:
        """Current marginal distributions (one array per reduced variable)."""
        return [p.copy() for p in self.probs]
