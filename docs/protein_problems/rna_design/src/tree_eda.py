"""
tree_eda.py
===========
Tree-structured Estimation of Distribution Algorithm (Tree-EDA) for RNA
design.

Tree-EDA extends UMDA by modelling pairwise dependencies between positions
via a maximum-weight spanning tree built on mutual-information scores
(Chow-Liu, 1968).  The resulting directed tree defines a first-order Bayesian
network in which each node has at most one parent.

This implementation uses the modular pateda library
(``external/pateda``) for model learning (``LearnTreeModel``) and
probabilistic sampling (``SampleFDA``), while preserving the same
public API as the original implementation.

Reference
---------
Baluja, S., & Davies, S. (1997).  Using Optimal Dependency-Trees for
Combinatorial Optimization.  *ICML 1997*, 30–38.

Chow, C. K., & Liu, C. N. (1968).  Approximating discrete probability
distributions with dependence trees.  *IEEE Trans. Inf. Theory*, 14(3),
462–467.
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
from pateda.learning.tree import LearnTreeModel
from pateda.sampling.fda import SampleFDA
from pateda.sampling.partial import SamplePartialFDA

try:
    from .eda_base import EDABase, RNA_ALPHABET, N_ALLELES, ALLELE_INDEX
except ImportError:
    from eda_base import EDABase, RNA_ALPHABET, N_ALLELES, ALLELE_INDEX


class TreeEDA(EDABase):
    """
    Tree-structured EDA (first-order Bayesian-network EDA).

    Internally uses pateda's :class:`~pateda.learning.tree.LearnTreeModel`
    for Chow-Liu maximum-spanning-tree learning and
    :class:`~pateda.sampling.fda.SampleFDA` for ancestral sampling.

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
        # Marginals: probs[i, k] = P(x_i = k)
        self.probs: np.ndarray = np.empty((self.n, N_ALLELES))
        # Conditional probabilities: cond[i, parent_val, val] = P(x_i=val | parent=parent_val)
        self.cond: dict[int, np.ndarray] = {}
        # Tree edges as dict: child -> parent
        self.parent_of: dict[int, int] = {}
        # Topological order for sampling (BFS from root=0)
        self.order: list[int] = []
        # Internal pateda objects – initialised in _init_model.
        self._pateda_model: Optional[FactorizedModel] = None
        self._pateda_learner: Optional[LearnTreeModel] = None
        self._pateda_sampler: Optional[SampleFDA] = None
        self._pateda_partial_sampler: Optional[SamplePartialFDA] = None
        self._pateda_cardinality: Optional[np.ndarray] = None
        self._pateda_rng: Optional[np.random.Generator] = None

    # ------------------------------------------------------------------

    def _init_model(self) -> None:
        """Uniform marginals; no tree structure yet (pateda)."""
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
        self._pateda_learner = LearnTreeModel(alpha=self.laplace_alpha)
        self._pateda_sampler = SampleFDA(n_samples=self.pop_size)
        self._pateda_partial_sampler = SamplePartialFDA(n_samples=self.pop_size)
        self._pateda_cardinality = cardinality
        self._pateda_rng = np.random.default_rng()

        # Backward-compatible attributes.
        self.probs = np.full((self.n, N_ALLELES), 1.0 / N_ALLELES)
        self.cond = {}
        self.parent_of = {}
        self.order = list(range(self.n))

    def _sample(self) -> list[str]:
        """Ancestral sampling over the tree using pateda's SampleFDA or SamplePartialFDA."""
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

    @staticmethod
    def _sanitize_tables(tables: list[np.ndarray]) -> list[np.ndarray]:
        """
        Replace any NaN / Inf values in probability tables with uniform
        distributions, and ensure each row (or the whole array for 1-D tables)
        sums to 1.
        """
        clean = []
        for table in tables:
            t = np.array(table, dtype=float)
            if t.ndim == 1:
                if not np.all(np.isfinite(t)) or t.sum() <= 0:
                    t = np.full(len(t), 1.0 / len(t))
                else:
                    t = t / t.sum()
            else:
                for i in range(t.shape[0]):
                    row = t[i]
                    if not np.all(np.isfinite(row)) or row.sum() <= 0:
                        t[i] = 1.0 / t.shape[1]
                    else:
                        t[i] = row / row.sum()
            clean.append(t)
        return clean

    def _update_model(self, selected: list[str]) -> None:
        """Re-learn the tree structure and conditional distributions (pateda)."""
        pop_int = np.array(
            [[ALLELE_INDEX[c] for c in seq] for seq in selected], dtype=int
        )
        fitness_dummy = np.zeros((len(selected), 1))
        model = self._pateda_learner.learn(
            0, self.n, self._pateda_cardinality, pop_int, fitness_dummy
        )
        # Sanitise probability tables to avoid NaN / Inf from MLE estimation.
        model.parameters = self._sanitize_tables(model.parameters)
        self._pateda_model = model
