"""
tree_eda_r.py
=============
Tree-EDA restricted to known variable interactions (Tree-EDA_r) for RNA design.

Tree-EDA_r is a variant of Tree-EDA that restricts mutual-information
computation to variable pairs that are known (or expected) to interact.  For
RNA design the natural interaction matrix is derived from the target secondary
structure: positions that form a base pair, or that are sequence-adjacent, are
considered to interact.  All other pairwise MI values are forced to zero,
preventing edges between non-interacting positions from appearing in the
spanning tree.

This greatly reduces computational cost for long sequences and biases the tree
towards structurally meaningful dependencies.

This implementation uses the modular pateda library
(``external/pateda``) for model learning (``LearnTreeModelR``) and
probabilistic sampling (``SampleFDA`` / ``SamplePartialFDA``).

Reference
---------
Santana, R., Mendiburu, A., & Lozano, J. A. (2012).  Structural transfer
using EDAs: An application to multi-marker tagging SNP selection.  *IEEE CEC
2012*, 3484–3491.

Santana, R. (2017).  Gray-box optimization and factorized distribution
algorithms: where two worlds collide.  *arXiv:1707.03093*.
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
from pateda.learning.tree_r import LearnTreeModelR
from pateda.sampling.fda import SampleFDA
from pateda.sampling.partial import SamplePartialFDA

try:
    from .eda_base import EDABase, RNA_ALPHABET, N_ALLELES, ALLELE_INDEX
except ImportError:
    from eda_base import EDABase, RNA_ALPHABET, N_ALLELES, ALLELE_INDEX


def _build_rna_interaction_matrix(
    n: int,
    pairs: list[tuple[int, int]],
    include_adjacent: bool = True,
) -> np.ndarray:
    """
    Build a binary interaction matrix for an RNA sequence of length *n*.

    Two positions interact (R[i, j] = 1) if:
    * they form a Watson-Crick base pair according to *pairs*, or
    * ``include_adjacent`` is True and they are sequence-adjacent (|i−j| ≤ 1).

    Self-loops (R[i, i] = 1) are always set.

    Parameters
    ----------
    n : int
        Sequence length.
    pairs : list of (int, int)
        Base-pair positions derived from the target structure.
    include_adjacent : bool
        Also connect sequence-adjacent positions (default True).

    Returns
    -------
    np.ndarray
        Symmetric binary matrix of shape ``(n, n)``.
    """
    R = np.eye(n, dtype=int)
    for i, j in pairs:
        R[i, j] = 1
        R[j, i] = 1
    if include_adjacent:
        for k in range(n - 1):
            R[k, k + 1] = 1
            R[k + 1, k] = 1
    return R


class TreeEDAR(EDABase):
    """
    Tree-EDA restricted to known variable interactions (Tree-EDA_r).

    Internally uses pateda's :class:`~pateda.learning.tree_r.LearnTreeModelR`
    for structure-aware Chow-Liu tree learning and
    :class:`~pateda.sampling.fda.SampleFDA` (or
    :class:`~pateda.sampling.partial.SamplePartialFDA` when
    ``partial_fraction > 0``) for ancestral sampling.

    The interaction matrix is automatically derived from the target secondary
    structure: base-paired positions and sequence-adjacent positions are
    considered to interact.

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
        Pseudo-count for Laplace smoothing (default 0.5).
    include_adjacent : bool
        Include sequence-adjacent position pairs in the interaction matrix
        (default True).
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
        laplace_alpha: float = 0.5,
        include_adjacent: bool = True,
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
        self.include_adjacent = include_adjacent
        # Internal pateda objects – initialised in _init_model.
        self._pateda_model: Optional[FactorizedModel] = None
        self._pateda_learner: Optional[LearnTreeModelR] = None
        self._pateda_sampler: Optional[SampleFDA] = None
        self._pateda_partial_sampler: Optional[SamplePartialFDA] = None
        self._pateda_cardinality: Optional[np.ndarray] = None
        self._pateda_rng: Optional[np.random.Generator] = None

    # ------------------------------------------------------------------

    def _init_model(self) -> None:
        """Initialise with a uniform model and build the RNA interaction matrix."""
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
        # Build RNA-structure interaction matrix.
        interaction_matrix = _build_rna_interaction_matrix(
            self.n, self._pairs, include_adjacent=self.include_adjacent
        )
        self._pateda_learner = LearnTreeModelR(
            interaction_matrix=interaction_matrix,
            alpha=self.laplace_alpha,
        )
        self._pateda_sampler = SampleFDA(n_samples=self.pop_size)
        self._pateda_partial_sampler = SamplePartialFDA(n_samples=self.pop_size)
        self._pateda_cardinality = cardinality
        self._pateda_rng = np.random.default_rng()

    @staticmethod
    def _sanitize_tables(tables: list[np.ndarray]) -> list[np.ndarray]:
        """Replace NaN / Inf values and re-normalise probability tables."""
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

    def _sample(self) -> list[str]:
        """Ancestral sampling using SampleFDA or SamplePartialFDA."""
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
        """Re-learn the restricted tree model from selected individuals."""
        pop_int = np.array(
            [[ALLELE_INDEX[c] for c in seq] for seq in selected], dtype=int
        )
        fitness_dummy = np.zeros((len(selected), 1))
        model = self._pateda_learner.learn(
            0, self.n, self._pateda_cardinality, pop_int, fitness_dummy
        )
        model.parameters = self._sanitize_tables(model.parameters)
        self._pateda_model = model
