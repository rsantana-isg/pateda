"""
eda_rna_representation.py
=========================
Abstract base class for EDAs that operate on the **reduced** RNA
representation introduced in :mod:`rna_representation`.

In this representation, each base pair in the target structure is merged into
a single variable with 6 feasible values (valid WC/wobble pairs), and
mismatch/trimismatch positions adjacent to pairs are also grouped.  The
result is a shorter vector with variable-per-position cardinalities.

Design
------
- A *solution* in the reduced space is a Python ``list[int]`` of length
  ``m = len(representation)``.  Each element ``v[i]`` is an integer in
  ``[0, representation[i].cardinality)``.
- During fitness evaluation the reduced vector is decoded back to a full
  RNA string and passed to the original fitness function.
- Model learning (``_update_model``) receives decoded RNA strings and
  re-encodes them to the reduced integer representation before updating the
  probabilistic model.
- The EDA loop follows the same canonical steps as :class:`~eda_base.EDABase`
  but operates on the reduced representation internally.

Subclasses must implement
--------------------------
``_init_model()``
    Initialise the probabilistic model over the reduced cardinality vector.
``_sample_reduced() -> list[list[int]]``
    Draw ``pop_size`` reduced integer vectors from the current model.
``_update_model_reduced(selected_int: list[list[int]])``
    Update the model given the selected integer vectors.
"""

from __future__ import annotations

import abc
import random
import time
import warnings
from typing import Callable, List, Optional

import numpy as np

try:
    from .rna_representation import VarGroup, build_reduced_representation, decode_reduced, encode_reduced
    from .rna_fitness import structure_distance
except ImportError:
    from rna_representation import VarGroup, build_reduced_representation, decode_reduced, encode_reduced
    from rna_fitness import structure_distance


# ---------------------------------------------------------------------------
# EDABaseReduced
# ---------------------------------------------------------------------------

class EDABaseReduced(abc.ABC):
    """
    Abstract base class for EDAs using the reduced RNA variable representation.

    Parameters
    ----------
    target : str
        Target RNA secondary structure in dot-bracket notation.
    fitness_fn : callable
        ``fitness_fn(rna_sequence: str, target: str) -> float`` – lower is
        better.  The fitness function operates on *decoded* RNA strings.
    pop_size : int
        Population (sample) size per generation.
    n_select : int
        Number of best individuals used to update the model.
    max_generations : int
        Hard limit on the number of generations.
    mismatch : bool
        If *True* (default), hairpin / internal-loop mismatch positions are
        grouped into 2-position variables (cardinality 16).
    trimismatch : bool
        If *True* (default), 1×n / n×1 asymmetric internal loops are grouped
        into 3-position trimismatch variables (cardinality 64).
    seed : int or None
        Random seed for reproducibility.
    verbose : bool
        If *True*, print a summary line each generation.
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
        seed: Optional[int] = None,
        verbose: bool = False,
    ) -> None:
        self.target = target
        self.fitness_fn = fitness_fn
        self.pop_size = pop_size
        self.n_select = n_select
        self.max_generations = max_generations
        self.mismatch = mismatch
        self.trimismatch = trimismatch
        self.verbose = verbose

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # Build reduced representation from the target structure.
        self.representation: List[VarGroup] = build_reduced_representation(
            target, mismatch=mismatch, trimismatch=trimismatch
        )
        # m: number of variables in the reduced representation
        self.m: int = len(self.representation)
        # Cardinality per reduced variable.
        self.cardinality: np.ndarray = np.array(
            [g.cardinality for g in self.representation], dtype=int
        )

        # Statistics.
        self.history: list[dict] = []
        self.best_sequence: Optional[str] = None   # decoded RNA string
        self.best_reduced: Optional[list[int]] = None  # reduced integer vector
        self.best_fitness: float = float("inf")
        self.n_evaluations: int = 0

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def _init_model(self) -> None:
        """Initialise the probabilistic model (called once before the loop)."""

    @abc.abstractmethod
    def _sample_reduced(self) -> list[list[int]]:
        """Sample ``pop_size`` reduced integer vectors from the current model."""

    @abc.abstractmethod
    def _update_model_reduced(self, selected_int: list[list[int]]) -> None:
        """Update the model given the *selected* reduced integer vectors."""

    # ------------------------------------------------------------------
    # Population helpers
    # ------------------------------------------------------------------

    def _init_population_reduced(self) -> list[list[int]]:
        """
        Generate an initial population by sampling uniformly from the reduced
        cardinality.

        Each position in the reduced vector is drawn independently and
        uniformly from ``[0, cardinality[i])``.  Because pair variables only
        contain valid WC/wobble pairs, the resulting initial sequences are
        guaranteed to be structurally valid.
        """
        rng = np.random.default_rng()
        population: list[list[int]] = []
        for _ in range(self.pop_size):
            individual = [
                int(rng.integers(0, card)) for card in self.cardinality
            ]
            population.append(individual)
        return population

    def _select(
        self,
        population_int: list[list[int]],
        fitnesses: list[float],
    ) -> list[list[int]]:
        """Return the ``n_select`` reduced vectors with the lowest fitness."""
        ranked = sorted(zip(fitnesses, range(len(population_int))))
        return [population_int[idx] for _, idx in ranked[: self.n_select]]

    def _decode_population(
        self, population_int: list[list[int]]
    ) -> list[str]:
        """Decode each reduced integer vector to an RNA string."""
        return [decode_reduced(ind, self.representation) for ind in population_int]

    def _encode_population(
        self, population_rna: list[str]
    ) -> list[list[int]]:
        """
        Encode RNA strings back to reduced integer vectors.

        Sequences with invalid (non-WC) base pairs at paired positions are
        silently corrected by replacing the invalid pair with the nearest
        valid one (CG).  This can happen after mutation or external injection.
        """
        result: list[list[int]] = []
        for seq in population_rna:
            try:
                result.append(encode_reduced(seq, self.representation))
            except ValueError as exc:
                warnings.warn(
                    f"Could not encode sequence '{seq}' into reduced representation "
                    f"({exc}); replacing with a random valid individual.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                # Fall back to a random valid individual.
                result.append(
                    [int(np.random.randint(0, card)) for card in self.cardinality]
                )
        return result

    # ------------------------------------------------------------------
    # Main optimisation loop
    # ------------------------------------------------------------------

    def run(self, track_improvements: bool = False) -> dict:
        """
        Execute the EDA main loop.

        Parameters
        ----------
        track_improvements : bool
            If *True*, print a message every time a strictly better solution
            is found.

        Returns
        -------
        dict
            Result dictionary with keys:
            ``best_sequence``, ``best_fitness``, ``n_generations``,
            ``n_evaluations``, ``history``, ``elapsed_time``.
        """
        self._init_model()
        start = time.time()

        for gen in range(1, self.max_generations + 1):
            if gen == 1:
                population_int = self._init_population_reduced()
            else:
                population_int = self._sample_reduced()

            # Decode reduced vectors to RNA strings for fitness evaluation.
            population_rna = self._decode_population(population_int)

            fitnesses = [
                self.fitness_fn(seq, self.target) for seq in population_rna
            ]
            self.n_evaluations += len(population_rna)

            gen_best_fit = min(fitnesses)
            gen_best_idx = fitnesses.index(gen_best_fit)
            gen_best_seq = population_rna[gen_best_idx]
            gen_best_int = population_int[gen_best_idx]

            if gen_best_fit < self.best_fitness:
                self.best_fitness = gen_best_fit
                self.best_sequence = gen_best_seq
                self.best_reduced = gen_best_int
                if track_improvements:
                    print(
                        f"[Gen {gen:4d}] New best = {self.best_fitness:.6f}"
                    )

            # Select best individuals (as reduced integer vectors).
            selected_int = self._select(population_int, fitnesses)
            self._update_model_reduced(selected_int)

            record = {
                "generation": gen,
                "best_fitness": self.best_fitness,
                "gen_best_fitness": gen_best_fit,
                "mean_fitness": float(np.mean(fitnesses)),
            }
            self.history.append(record)

            if self.verbose:
                print(
                    f"[Gen {gen:4d}] best={self.best_fitness:.4f}  "
                    f"gen_best={gen_best_fit:.4f}  "
                    f"mean={record['mean_fitness']:.4f}"
                )

            # Early stopping: perfect solution found.
            if self.best_fitness == 0.0:
                break

        elapsed = time.time() - start
        return {
            "best_sequence": self.best_sequence,
            "best_fitness": self.best_fitness,
            "n_generations": len(self.history),
            "n_evaluations": self.n_evaluations,
            "history": self.history,
            "elapsed_time": elapsed,
        }
