"""
umda.py
=======
Univariate Marginal Distribution Algorithm (UMDA) for RNA design.

UMDA models the probability distribution over sequences as a product of
independent per-position marginals:

    P(x) = ∏_i P_i(x_i)

where each P_i is a categorical distribution over {A, C, G, U}.

This implementation uses the modular pateda library
(``external/pateda``) for model learning (``LearnUMDA``) and
probabilistic sampling (``SampleFDA``), while preserving the same
public API as the original implementation.

Reference
---------
Mühlenbein, H., & Paass, G. (1996). From recombination of genes to the
estimation of distributions I. Binary parameters.  *PPSN 1996*, 178–187.
"""

from __future__ import annotations

import os
import sys
from typing import Callable, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Add external/ to path so that the pateda package can be imported.
# ---------------------------------------------------------------------------
_EXTERNAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "external")
if _EXTERNAL not in sys.path:
    sys.path.insert(0, _EXTERNAL)

from pateda.core.models import FactorizedModel
from pateda.learning.umda import LearnUMDA
from pateda.sampling.fda import SampleFDA
from pateda.sampling.partial import SamplePartialFDA

try:
    from .eda_base import EDABase, RNA_ALPHABET, N_ALLELES, ALLELE_INDEX
except ImportError:
    from eda_base import EDABase, RNA_ALPHABET, N_ALLELES, ALLELE_INDEX


class UMDA(EDABase):
    """
    Univariate Marginal Distribution Algorithm.

    Internally uses pateda's :class:`~pateda.learning.umda.LearnUMDA`
    for model learning and :class:`~pateda.sampling.fda.SampleFDA` for
    probabilistic simulation.

    Parameters
    ----------
    target : str
        Target RNA secondary structure in dot-bracket notation.
    fitness_fn : callable
        ``fitness_fn(sequence, target) -> float`` – lower is better.
    pop_size : int
        Population size.
    n_select : int
        Number of best individuals used to update the model (truncation
        selection).
    max_generations : int
        Maximum number of generations.
    laplace_alpha : float
        Pseudo-count for Laplace smoothing (default 0.5).
    seed : int or None
        Random seed.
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
        laplace_alpha: float = 0.5,
        seed: Optional[int] = None,
        verbose: bool = False,
        partial_fraction: float = 0.0,
    ) -> None:
        super().__init__(
            target=target,
            fitness_fn=fitness_fn,
            pop_size=pop_size,
            n_select=n_select,
            max_generations=max_generations,
            seed=seed,
            verbose=verbose,
            partial_fraction=partial_fraction,
        )
        self.laplace_alpha = laplace_alpha
        # Probability matrix: shape (n, 4); probs[i, k] = P(x_i = alphabet[k])
        self.probs: np.ndarray = np.empty((self.n, N_ALLELES))
        # Internal pateda objects – initialised in _init_model.
        self._pateda_model: Optional[FactorizedModel] = None
        self._pateda_learner: Optional[LearnUMDA] = None
        self._pateda_sampler: Optional[SampleFDA] = None
        self._pateda_partial_sampler: Optional[SamplePartialFDA] = None
        self._pateda_cardinality: Optional[np.ndarray] = None
        self._pateda_rng: Optional[np.random.Generator] = None

    # ------------------------------------------------------------------

    def _init_model(self) -> None:
        """Initialise each position with a uniform distribution (pateda)."""
        cardinality = np.full(self.n, N_ALLELES, dtype=int)

        # Build a uniform FactorizedModel: each variable is independent.
        cliques = np.zeros((self.n, 3), dtype=int)
        cliques[:, 0] = 0               # no overlapping variables
        cliques[:, 1] = 1               # one new variable per clique
        cliques[:, 2] = np.arange(self.n)
        tables = [np.full(N_ALLELES, 1.0 / N_ALLELES) for _ in range(self.n)]

        self._pateda_model = FactorizedModel(
            structure=cliques,
            parameters=tables,
            metadata={"model_type": "UMDA"},
        )
        self._pateda_learner = LearnUMDA(alpha=self.laplace_alpha)
        self._pateda_sampler = SampleFDA(n_samples=self.pop_size)
        self._pateda_partial_sampler = SamplePartialFDA(n_samples=self.pop_size)
        self._pateda_cardinality = cardinality
        self._pateda_rng = np.random.default_rng()

        # Keep self.probs in sync for backward compatibility.
        self.probs = np.full((self.n, N_ALLELES), 1.0 / N_ALLELES)

    def _sample(self) -> list[str]:
        """Sample ``pop_size`` sequences using pateda's SampleFDA or SamplePartialFDA."""
        if (
            self.partial_fraction > 0.0
            and self._partial_template is not None
        ):
            pop_int = self._pateda_partial_sampler.sample(
                self.n,
                self._pateda_model,
                self._pateda_cardinality,
                aux_pop=self._partial_template,
                rng=self._pateda_rng,
            )
        else:
            pop_int = self._pateda_sampler.sample(
                self.n,
                self._pateda_model,
                self._pateda_cardinality,
                rng=self._pateda_rng,
            )
        return ["".join(RNA_ALPHABET[v] for v in row) for row in pop_int]

    def _update_model(self, selected: list[str]) -> None:
        """
        Re-estimate per-position nucleotide frequencies via pateda's
        ``LearnUMDA``, applying Laplace smoothing.
        """
        pop_int = np.array(
            [[ALLELE_INDEX[c] for c in seq] for seq in selected], dtype=int
        )
        # pateda learner does not use fitness; pass dummy zeros.
        fitness_dummy = np.zeros((len(selected), 1))
        self._pateda_model = self._pateda_learner.learn(
            0, self.n, self._pateda_cardinality, pop_int, fitness_dummy
        )
        # Sync self.probs for backward compatibility.
        self.probs = np.array(self._pateda_model.parameters)

    # ------------------------------------------------------------------
    # Convenience property for inspection.
    # ------------------------------------------------------------------

    @property
    def marginals(self) -> np.ndarray:
        """Current probability matrix (n × 4)."""
        return self.probs.copy()
