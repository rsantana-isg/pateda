"""
eda_base.py
===========
Abstract base class for Estimation of Distribution Algorithms (EDAs) applied
to the RNA design problem.

All concrete EDA implementations (UMDA, Tree-EDA, Mk-EDA) inherit from
:class:`EDABase`.

Design
------
- A *solution* is a Python ``str`` over the RNA alphabet ``{A, C, G, U}``.
- The fitness of a solution is a scalar that is **minimised** by the EDA.
  (Use ``structure_distance`` or ``ensemble_defect`` from ``rna_fitness``.)
- Each generation follows the canonical EDA loop:

  1. Sample ``pop_size`` solutions from the current probabilistic model.
  2. Evaluate each solution with the given fitness function.
  3. Select the best ``n_select`` solutions.
  4. Update (learn) the probabilistic model from the selected solutions.
  5. Record statistics and check the stopping criterion.
"""

from __future__ import annotations

import abc
import random
import time
from typing import Callable, Optional

import numpy as np

# Watson-Crick complement map used for partial-template construction.
_WC_COMPLEMENT = {"A": "U", "U": "A", "C": "G", "G": "C"}

RNA_ALPHABET = ("A", "C", "G", "U")
N_ALLELES = len(RNA_ALPHABET)
ALLELE_INDEX = {a: i for i, a in enumerate(RNA_ALPHABET)}

# Watson-Crick base pair assignments used for structured initialisation.
_PAIR_ASSIGNMENTS = (("A", "U"), ("U", "A"), ("C", "G"), ("G", "C"))


def _parse_dot_bracket(structure: str) -> list[tuple[int, int]]:
    """Return a list of (i, j) base-pair indices from a dot-bracket string."""
    pairs: list[tuple[int, int]] = []
    stack: list[int] = []
    for k, ch in enumerate(structure):
        if ch == "(":
            stack.append(k)
        elif ch == ")":
            if not stack:
                raise ValueError(f"Unmatched ')' at position {k}")
            pairs.append((stack.pop(), k))
    if stack:
        raise ValueError(f"Unmatched '(' at positions {stack}")
    return pairs


class EDABase(abc.ABC):
    """
    Abstract base class for EDAs.

    Parameters
    ----------
    target : str
        Target RNA secondary structure in dot-bracket notation.
    fitness_fn : callable
        ``fitness_fn(sequence, target) -> float`` – lower is better.
    pop_size : int
        Population (sample) size per generation.
    n_select : int
        Number of best individuals used to update the model.
    max_generations : int
        Hard limit on the number of generations.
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
        seed: Optional[int] = None,
        verbose: bool = False,
        partial_fraction: float = 0.0,
    ) -> None:
        self.target = target
        self.n = len(target)
        self.fitness_fn = fitness_fn
        self.pop_size = pop_size
        self.n_select = n_select
        self.max_generations = max_generations
        self.verbose = verbose
        self.partial_fraction = partial_fraction

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # Statistics collected during optimisation.
        self.history: list[dict] = []
        self.best_sequence: Optional[str] = None
        self.best_fitness: float = float("inf")
        self.n_evaluations: int = 0

        # Pre-compute base pairs from the target structure for initialisation.
        self._pairs: list[tuple[int, int]] = _parse_dot_bracket(target)

        # Template used for partial sampling; updated each generation.
        self._partial_template: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Abstract interface – subclasses must implement these two methods.
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def _init_model(self) -> None:
        """Initialise the probabilistic model (called once before the loop)."""

    @abc.abstractmethod
    def _sample(self) -> list[str]:
        """Sample ``self.pop_size`` sequences from the current model."""

    @abc.abstractmethod
    def _update_model(self, selected: list[str]) -> None:
        """Update the model given the *selected* (best) sequences."""

    def _make_partial_template(self) -> np.ndarray:
        """
        Build a partial-sampling template from the current best sequence.

        Positions in validated Watson-Crick base pairs (matching the target
        structure) are fixed in the template.  All remaining positions are set
        to NaN so the sampler will draw them from the probabilistic model.

        If no best sequence is known yet (generation 1), all positions are NaN
        (equivalent to full sampling).

        Returns
        -------
        np.ndarray
            Float array of shape ``(n,)``.  Non-NaN entries are integer allele
            indices; NaN entries are sampled by :class:`SamplePartialFDA`.
        """
        template = np.full(self.n, np.nan, dtype=float)
        if self.best_sequence is None:
            return template
        for i, j in self._pairs:
            bi, bj = self.best_sequence[i], self.best_sequence[j]
            if _WC_COMPLEMENT.get(bi) == bj:
                template[i] = float(ALLELE_INDEX[bi])
                template[j] = float(ALLELE_INDEX[bj])
        return template

    # ------------------------------------------------------------------
    # Selection helper
    # ------------------------------------------------------------------

    def _select(
        self, population: list[str], fitnesses: list[float]
    ) -> list[str]:
        """Return the ``n_select`` sequences with the lowest fitness."""
        ranked = sorted(zip(fitnesses, population))
        return [seq for _, seq in ranked[: self.n_select]]

    def _init_population(self) -> list[str]:
        """
        Generate an initial population using structure-aware base-pair
        initialisation.

        For each individual, every paired position receives a randomly chosen
        Watson-Crick assignment (A-U, U-A, C-G, or G-C); the pairs are
        processed in a uniformly random order.  Unpaired positions receive a
        uniformly random nucleotide from the RNA alphabet.
        """
        population: list[str] = []
        for _ in range(self.pop_size):
            seq: list[str] = [random.choice(RNA_ALPHABET) for _ in range(self.n)]
            # Shuffle pairs so each individual explores a different order.
            shuffled = list(self._pairs)
            random.shuffle(shuffled)
            for i, j in shuffled:
                left, right = random.choice(_PAIR_ASSIGNMENTS)
                seq[i] = left
                seq[j] = right
            population.append("".join(seq))
        return population

    # ------------------------------------------------------------------
    # Main optimisation loop
    # ------------------------------------------------------------------

    def run(self, track_improvements: bool = False) -> dict:
        """
        Execute the EDA main loop.

        Parameters
        ----------
        track_improvements : bool
            If *True*, print a message every time a strictly better solution is
            found during the optimisation (regardless of ``verbose``).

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
                population = self._init_population()
            else:
                if self.partial_fraction > 0.0:
                    self._partial_template = self._make_partial_template()
                population = self._sample()
            fitnesses = [
                self.fitness_fn(seq, self.target) for seq in population
            ]
            self.n_evaluations += len(population)

            gen_best_fit = min(fitnesses)
            gen_best_seq = population[fitnesses.index(gen_best_fit)]

            if gen_best_fit < self.best_fitness:
                self.best_fitness = gen_best_fit
                self.best_sequence = gen_best_seq
                if track_improvements:
                    print(
                        f"[Gen {gen:4d}] New best = {self.best_fitness:.6f}"
                    )

            selected = self._select(population, fitnesses)
            self._update_model(selected)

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
