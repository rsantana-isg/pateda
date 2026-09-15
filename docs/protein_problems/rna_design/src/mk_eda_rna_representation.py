"""
mk_eda_rna_representation.py
============================
k-th-order Markov-chain EDA (Mk-EDA) using the **reduced** RNA variable
representation from :mod:`rna_representation`.

Reference
---------
Santana, R., Larrañaga, P., & Lozano, J. A. (2008).  Protein folding in
simplified models with estimation of distribution algorithms.  *IEEE TEVC*,
12(4), 418–438.
"""

from __future__ import annotations

import os
import sys
from typing import Callable, Optional

import numpy as np

_EXTERNAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "external")
if _EXTERNAL not in sys.path:
    sys.path.insert(0, _EXTERNAL)

from pateda.core.models import FactorizedModel
from pateda.learning.markov import LearnMarkovChain
from pateda.sampling.fda import SampleFDA

try:
    from .eda_rna_representation import EDABaseReduced
except ImportError:
    from eda_rna_representation import EDABaseReduced


class MkEDAReduced(EDABaseReduced):
    """
    k-th-order Markov-chain EDA with reduced RNA representation.

    Parameters
    ----------
    target : str
        Target RNA secondary structure in dot-bracket notation.
    fitness_fn : callable
        ``fitness_fn(rna_sequence: str, target: str) -> float``
    order : int
        Markov order k (≥ 1).  k=1 gives a bigram model.
    pop_size : int
        Population size.
    n_select : int
        Truncation-selection count.
    max_generations : int
        Maximum generations.
    mismatch : bool
        Group mismatch positions (default *True*).
    trimismatch : bool
        Group trimismatch positions (default *True*).
    laplace_alpha : float
        Pseudo-count for Laplace smoothing.
    seed : int or None
        Random seed.
    verbose : bool
        Print per-generation statistics.
    """

    def __init__(
        self,
        target: str,
        fitness_fn: Callable[[str, str], float],
        order: int = 1,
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
        if order < 1:
            raise ValueError("Markov order must be at least 1.")
        self.order = order
        self.laplace_alpha = laplace_alpha
        self._pateda_model: Optional[FactorizedModel] = None
        self._pateda_learner: Optional[LearnMarkovChain] = None
        self._pateda_sampler: Optional[SampleFDA] = None
        self._pateda_rng: Optional[np.random.Generator] = None

    def _init_model(self) -> None:
        """Uniform initial distribution and transitions (pateda)."""
        cliques = np.zeros((self.m, 3), dtype=int)
        cliques[:, 0] = 0
        cliques[:, 1] = 1
        cliques[:, 2] = np.arange(self.m)
        # For the initial model, use the max cardinality for uniform tables.
        max_card = int(np.max(self.cardinality))
        tables = [
            np.full(int(self.cardinality[i]), 1.0 / int(self.cardinality[i]))
            for i in range(self.m)
        ]
        self._pateda_model = FactorizedModel(
            structure=cliques,
            parameters=tables,
            metadata={"model_type": "MkEDAReduced"},
        )
        self._pateda_learner = LearnMarkovChain(k=self.order, alpha=self.laplace_alpha)
        self._pateda_sampler = SampleFDA(n_samples=self.pop_size)
        self._pateda_rng = np.random.default_rng()

    def _sample_reduced(self) -> list[list[int]]:
        """Sample sequences using pateda's SampleFDA on the Markov model."""
        pop_int = self._pateda_sampler.sample(
            self.m,
            self._pateda_model,
            self.cardinality,
            rng=self._pateda_rng,
        )
        return [list(row) for row in pop_int]

    def _update_model_reduced(self, selected_int: list[list[int]]) -> None:
        """Re-estimate Markov transition probabilities."""
        pop_int = np.array(selected_int, dtype=int)
        fitness_dummy = np.zeros((len(selected_int), 1))
        self._pateda_model = self._pateda_learner.learn(
            0, self.m, self.cardinality, pop_int, fitness_dummy
        )
