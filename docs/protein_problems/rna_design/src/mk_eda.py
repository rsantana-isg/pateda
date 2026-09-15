"""
mk_eda.py
=========
k-th-order Markov-chain EDA (Mk-EDA) for RNA design.

Mk-EDA models the joint distribution over an RNA sequence as a first-order
(k=1) or higher-order (k≥2) Markov chain:

    P(x_1, …, x_n) = P(x_1, …, x_{k+1}) ∏_{i=k+2}^{n} P(x_i | x_{i-k}, …, x_{i-1})

This implementation uses the modular pateda library
(``external/pateda``) for model learning (``LearnMarkovChain``) and
probabilistic sampling (``SampleFDA``), while preserving the same
public API as the original implementation.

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

# ---------------------------------------------------------------------------
# Add external/ to path so that the pateda package can be imported.
# ---------------------------------------------------------------------------
_EXTERNAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "external")
if _EXTERNAL not in sys.path:
    sys.path.insert(0, _EXTERNAL)

from pateda.core.models import FactorizedModel
from pateda.learning.markov import LearnMarkovChain
from pateda.sampling.fda import SampleFDA
from pateda.sampling.partial import SamplePartialFDA

try:
    from .eda_base import EDABase, RNA_ALPHABET, N_ALLELES, ALLELE_INDEX
except ImportError:
    from eda_base import EDABase, RNA_ALPHABET, N_ALLELES, ALLELE_INDEX


class MkEDA(EDABase):
    """
    k-th-order Markov-chain EDA.

    Internally uses pateda's :class:`~pateda.learning.markov.LearnMarkovChain`
    for model learning and :class:`~pateda.sampling.fda.SampleFDA` for
    sequential sampling.

    Parameters
    ----------
    target : str
        Target RNA secondary structure in dot-bracket notation.
    fitness_fn : callable
        ``fitness_fn(sequence, target) -> float`` – lower is better.
    order : int
        Markov order k (≥ 1).  k=1 gives a bigram model.
    pop_size : int
        Population size.
    n_select : int
        Truncation-selection threshold.
    max_generations : int
        Maximum number of generations.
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
        if order < 1:
            raise ValueError("Markov order must be at least 1.")
        self.order = order
        self.laplace_alpha = laplace_alpha
        # Marginal for the first `order` positions: shape (N_ALLELES^order,)
        self.init_probs: np.ndarray = np.empty(0)
        # Transition tensor: trans[context_index, next_val]
        n_contexts = N_ALLELES ** order
        self.trans: np.ndarray = np.empty((n_contexts, N_ALLELES))
        # Internal pateda objects – initialised in _init_model.
        self._pateda_model: Optional[FactorizedModel] = None
        self._pateda_learner: Optional[LearnMarkovChain] = None
        self._pateda_sampler: Optional[SampleFDA] = None
        self._pateda_partial_sampler: Optional[SamplePartialFDA] = None
        self._pateda_cardinality: Optional[np.ndarray] = None
        self._pateda_rng: Optional[np.random.Generator] = None

    # ------------------------------------------------------------------

    def _init_model(self) -> None:
        """Uniform initial distribution and transitions (pateda)."""
        cardinality = np.full(self.n, N_ALLELES, dtype=int)

        # Build a uniform UMDA-style FactorizedModel for the first generation.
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
        self._pateda_learner = LearnMarkovChain(k=self.order, alpha=self.laplace_alpha)
        self._pateda_sampler = SampleFDA(n_samples=self.pop_size)
        self._pateda_partial_sampler = SamplePartialFDA(n_samples=self.pop_size)
        self._pateda_cardinality = cardinality
        self._pateda_rng = np.random.default_rng()

        # Backward-compatible uniform initial/transition probabilities.
        n_init = N_ALLELES ** self.order
        self.init_probs = np.full(n_init, 1.0 / n_init)
        self.trans = np.full((n_init, N_ALLELES), 1.0 / N_ALLELES)

    def _sample(self) -> list[str]:
        """Sample sequences using pateda's SampleFDA or SamplePartialFDA on the Markov model."""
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
        """Re-estimate Markov transition probabilities via pateda's ``LearnMarkovChain``."""
        pop_int = np.array(
            [[ALLELE_INDEX[c] for c in seq] for seq in selected], dtype=int
        )
        fitness_dummy = np.zeros((len(selected), 1))
        self._pateda_model = self._pateda_learner.learn(
            0, self.n, self._pateda_cardinality, pop_int, fitness_dummy
        )
        # Sync self.trans for backward compatibility.
        # parameters[1] is the first positional CPD P(x_{k+1} | x_1..x_k),
        # shape (N_ALLELES^k, N_ALLELES) with rows summing to 1.
        if len(self._pateda_model.parameters) > 1:
            self.trans = self._pateda_model.parameters[1]
