"""
tree_eda_rna_representation.py
==============================
Tree-structured EDA (Tree-EDA) using the **reduced** RNA variable
representation from :mod:`rna_representation`.

Tree-EDA extends UMDA by modelling pairwise dependencies between variables
via a maximum-weight spanning tree built on mutual-information scores
(Chow-Liu, 1968).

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

_EXTERNAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "external")
if _EXTERNAL not in sys.path:
    sys.path.insert(0, _EXTERNAL)

from pateda.core.models import FactorizedModel
from pateda.learning.tree import LearnTreeModel
from pateda.sampling.fda import SampleFDA

try:
    from .eda_rna_representation import EDABaseReduced
except ImportError:
    from eda_rna_representation import EDABaseReduced


class TreeEDAReduced(EDABaseReduced):
    """
    Tree-structured EDA with reduced RNA representation.

    Parameters
    ----------
    target : str
        Target RNA secondary structure in dot-bracket notation.
    fitness_fn : callable
        ``fitness_fn(rna_sequence: str, target: str) -> float``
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
        self._pateda_model: Optional[FactorizedModel] = None
        self._pateda_learner: Optional[LearnTreeModel] = None
        self._pateda_sampler: Optional[SampleFDA] = None
        self._pateda_rng: Optional[np.random.Generator] = None

    def _init_model(self) -> None:
        """Uniform marginals; no tree structure yet."""
        cliques = np.zeros((self.m, 3), dtype=int)
        cliques[:, 0] = 0
        cliques[:, 1] = 1
        cliques[:, 2] = np.arange(self.m)
        tables = [
            np.full(int(self.cardinality[i]), 1.0 / int(self.cardinality[i]))
            for i in range(self.m)
        ]
        self._pateda_model = FactorizedModel(
            structure=cliques,
            parameters=tables,
            metadata={"model_type": "TreeEDAReduced"},
        )
        self._pateda_learner = LearnTreeModel(alpha=self.laplace_alpha)
        self._pateda_sampler = SampleFDA(n_samples=self.pop_size)
        self._pateda_rng = np.random.default_rng()

    def _sample_reduced(self) -> list[list[int]]:
        """Ancestral sampling over the tree using pateda's SampleFDA."""
        pop_int = self._pateda_sampler.sample(
            self.m,
            self._pateda_model,
            self.cardinality,
            rng=self._pateda_rng,
        )
        return [list(row) for row in pop_int]

    @staticmethod
    def _sanitize_tables(tables: list[np.ndarray]) -> list[np.ndarray]:
        """Replace NaN/Inf in probability tables with uniform distributions."""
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

    def _update_model_reduced(self, selected_int: list[list[int]]) -> None:
        """Re-learn the Chow-Liu tree and conditional distributions."""
        pop_int = np.array(selected_int, dtype=int)
        fitness_dummy = np.zeros((len(selected_int), 1))
        model = self._pateda_learner.learn(
            0, self.m, self.cardinality, pop_int, fitness_dummy
        )
        model.parameters = self._sanitize_tables(model.parameters)
        self._pateda_model = model
