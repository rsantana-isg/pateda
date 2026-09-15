"""
mn_fda.py
=========
Markov-Network Factorized Distribution Algorithm (MN-FDA) for RNA design.

MN-FDA models pairwise variable dependencies via a Markov network (undirected
graphical model).  Statistical dependencies are detected with a chi-square
independence test; the resulting dependency graph is decomposed into maximal
cliques that define a factorized distribution.

This implementation uses the modular pateda library
(``external/pateda``) for model learning (``LearnMNFDA``) and
probabilistic sampling (``SampleFDA`` / ``SamplePartialFDA``).

Reference
---------
Santana, R. (2013).  Message passing methods for EDAs based on Markov
networks.  *Memetic Computing*, 5(1), 3–17.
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
from pateda.learning.mnfda import LearnMNFDA
from pateda.sampling.fda import SampleFDA
from pateda.sampling.partial import SamplePartialFDA

try:
    from .eda_base import EDABase, RNA_ALPHABET, N_ALLELES, ALLELE_INDEX
except ImportError:
    from eda_base import EDABase, RNA_ALPHABET, N_ALLELES, ALLELE_INDEX


class MNFDA(EDABase):
    """
    Markov-Network Factorized Distribution Algorithm (MN-FDA).

    Internally uses pateda's :class:`~pateda.learning.mnfda.LearnMNFDA`
    for Markov-network structure and parameter learning, and
    :class:`~pateda.sampling.fda.SampleFDA` (or
    :class:`~pateda.sampling.partial.SamplePartialFDA` when
    ``partial_fraction > 0``) for simulation.

    Parameters
    ----------
    target : str
        Target RNA secondary structure in dot-bracket notation.
    fitness_fn : callable
        ``fitness_fn(sequence, target) -> float`` – lower is better.
    pop_size : int
        Population size.
    n_select : int
        Truncation-selection threshold.
    max_generations : int
        Maximum number of generations.
    max_clique_size : int
        Maximum clique size for Markov network learning (default 3).
    threshold : float
        Chi-square significance threshold for dependency detection (default 0.05).
    seed : int or None
        Random seed.
    verbose : bool
        Print per-generation statistics.
    partial_fraction : float
        Fraction in ``[0, 1]`` controlling partial sampling.  When > 0,
        correctly paired positions in the best known solution are fixed
        in the sampling template; remaining positions are sampled from
        the model.  0.0 disables partial sampling (default).
    """

    def __init__(
        self,
        target: str,
        fitness_fn: Callable[[str, str], float],
        pop_size: int = 200,
        n_select: int = 50,
        max_generations: int = 500,
        max_clique_size: int = 3,
        threshold: float = 0.05,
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
        self.max_clique_size = max_clique_size
        self.threshold = threshold
        # Internal pateda objects – initialised in _init_model.
        self._pateda_model: Optional[FactorizedModel] = None
        self._pateda_learner: Optional[LearnMNFDA] = None
        self._pateda_sampler: Optional[SampleFDA] = None
        self._pateda_partial_sampler: Optional[SamplePartialFDA] = None
        self._pateda_cardinality: Optional[np.ndarray] = None
        self._pateda_rng: Optional[np.random.Generator] = None

    # ------------------------------------------------------------------

    def _init_model(self) -> None:
        """Initialise with a uniform UMDA-style model (pateda)."""
        cardinality = np.full(self.n, N_ALLELES, dtype=int)

        # Build a uniform FactorizedModel for the first generation.
        cliques = np.zeros((self.n, 3), dtype=int)
        cliques[:, 0] = 0
        cliques[:, 1] = 1
        cliques[:, 2] = np.arange(self.n)
        tables = [np.full(N_ALLELES, 1.0 / N_ALLELES) for _ in range(self.n)]

        self._pateda_model = FactorizedModel(
            structure=cliques,
            parameters=tables,
            metadata={"model_type": "UMDA"},
        )
        self._pateda_learner = LearnMNFDA(
            max_clique_size=self.max_clique_size,
            threshold=self.threshold,
            prior=True,
            return_factorized=True,
        )
        self._pateda_sampler = SampleFDA(n_samples=self.pop_size)
        self._pateda_partial_sampler = SamplePartialFDA(n_samples=self.pop_size)
        self._pateda_cardinality = cardinality
        self._pateda_rng = np.random.default_rng()

    def _sample(self) -> list[str]:
        """Sample sequences using SampleFDA or SamplePartialFDA."""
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
        """Re-learn the Markov-network model from selected individuals (pateda)."""
        pop_int = np.array(
            [[ALLELE_INDEX[c] for c in seq] for seq in selected], dtype=int
        )
        fitness_dummy = np.zeros((len(selected), 1))
        self._pateda_model = self._pateda_learner.learn(
            0, self.n, self._pateda_cardinality, pop_int, fitness_dummy
        )
