"""
rna_fitness_reduced.py
======================
Variants of the RNA design objective functions that operate on the *reduced*
variable representation introduced in :mod:`rna_representation`.

Each function in this module first **decodes** a reduced integer vector back
to a full RNA sequence string (via :func:`~rna_representation.decode_reduced`)
and then delegates to the corresponding function in :mod:`rna_fitness`.

Public API
----------
make_fitness_fn(original_fn, representation)
    Wrap any ``original_fn(sequence, target) -> float`` so that it accepts a
    reduced integer vector instead of an RNA string.

structure_distance_reduced(reduced_vector, target, representation)
    Structure distance (Hamming to MFE) in reduced space.

boltzmann_probability_reduced(reduced_vector, target, representation)
    Boltzmann probability of the target in reduced space.

ensemble_defect_reduced(reduced_vector, target, representation)
    Normalised ensemble defect in reduced space.

evaluate_reduced(reduced_vector, target, representation, metric)
    Unified evaluation with metric selection.
"""

from __future__ import annotations

from typing import Callable, List

try:
    from .rna_representation import VarGroup, decode_reduced
    from .rna_fitness import (
        structure_distance,
        boltzmann_probability,
        ensemble_defect,
    )
except ImportError:
    from rna_representation import VarGroup, decode_reduced
    from rna_fitness import (
        structure_distance,
        boltzmann_probability,
        ensemble_defect,
    )


# ---------------------------------------------------------------------------
# Generic wrapper
# ---------------------------------------------------------------------------

def make_fitness_fn(
    original_fn: Callable[[str, str], float],
    representation: List[VarGroup],
) -> Callable[[str, str], float]:
    """
    Wrap *original_fn* so that it operates on the reduced representation.

    The returned callable has the same signature as the original:
    ``wrapped(sequence_or_reduced, target) -> float``.

    In the context of the reduced EDAs, the first argument passed to the
    fitness function is actually the **decoded RNA string** (the EDA base
    class decodes before calling the fitness function).  This wrapper is
    therefore a thin identity wrapper provided for completeness and for use
    cases where the caller has a reduced integer list and wants to evaluate it
    directly.

    For direct evaluation from a reduced integer vector use
    :func:`evaluate_reduced` instead.

    Parameters
    ----------
    original_fn : callable
        ``original_fn(sequence: str, target: str) -> float``
    representation : list of VarGroup
        Output of :func:`~rna_representation.build_reduced_representation`.

    Returns
    -------
    callable
        ``wrapped(rna_sequence: str, target: str) -> float``
        The wrapper simply calls *original_fn* unchanged (the EDA has
        already decoded the reduced vector before reaching the fitness
        function).
    """
    def wrapped(rna_sequence: str, target: str) -> float:
        return original_fn(rna_sequence, target)

    wrapped.__name__ = getattr(original_fn, "__name__", "fitness_fn") + "_reduced"
    wrapped.__doc__ = (
        f"Reduced-representation wrapper for {getattr(original_fn, '__name__', '')}."
    )
    return wrapped


def make_reduced_evaluator(
    original_fn: Callable[[str, str], float],
    representation: List[VarGroup],
) -> Callable[[List[int], str], float]:
    """
    Return a callable that takes a *reduced integer vector* and evaluates it.

    Unlike :func:`make_fitness_fn`, this evaluator accepts a raw integer list
    (not a decoded RNA string) and performs the decoding internally.  Useful
    for ad-hoc evaluation outside the EDA loop.

    Parameters
    ----------
    original_fn : callable
        ``original_fn(sequence: str, target: str) -> float``
    representation : list of VarGroup

    Returns
    -------
    callable
        ``evaluator(reduced_vector: list[int], target: str) -> float``
    """
    def evaluator(reduced_vector: List[int], target: str) -> float:
        rna = decode_reduced(reduced_vector, representation)
        return original_fn(rna, target)

    return evaluator


# ---------------------------------------------------------------------------
# Convenience functions (operate directly on reduced integer vectors)
# ---------------------------------------------------------------------------

def structure_distance_reduced(
    reduced_vector: List[int],
    target: str,
    representation: List[VarGroup],
) -> int:
    """
    Hamming distance between the MFE structure of the decoded sequence and
    *target*.

    Parameters
    ----------
    reduced_vector : list of int
    target : str
        Target dot-bracket structure.
    representation : list of VarGroup

    Returns
    -------
    int
        Structure distance (≥ 0; 0 = perfect design).
    """
    sequence = decode_reduced(reduced_vector, representation)
    return structure_distance(sequence, target)


def boltzmann_probability_reduced(
    reduced_vector: List[int],
    target: str,
    representation: List[VarGroup],
) -> float:
    """
    Boltzmann probability of *target* for the decoded sequence.

    Parameters
    ----------
    reduced_vector : list of int
    target : str
    representation : list of VarGroup

    Returns
    -------
    float
        Boltzmann probability ∈ [0, 1].
    """
    sequence = decode_reduced(reduced_vector, representation)
    return boltzmann_probability(sequence, target)


def ensemble_defect_reduced(
    reduced_vector: List[int],
    target: str,
    representation: List[VarGroup],
) -> float:
    """
    Normalised ensemble defect of the decoded sequence with respect to
    *target*.

    Parameters
    ----------
    reduced_vector : list of int
    target : str
    representation : list of VarGroup

    Returns
    -------
    float
        Normalised ensemble defect (≥ 0; 0 = perfect design).
    """
    sequence = decode_reduced(reduced_vector, representation)
    return ensemble_defect(sequence, target)


def evaluate_reduced(
    reduced_vector: List[int],
    target: str,
    representation: List[VarGroup],
    metric: str = "distance",
) -> float:
    """
    Unified evaluation of a reduced vector against *target*.

    Parameters
    ----------
    reduced_vector : list of int
    target : str
    representation : list of VarGroup
    metric : str
        One of ``"distance"``, ``"probability"``, or ``"ned"``.

    Returns
    -------
    float
    """
    if metric == "distance":
        return float(structure_distance_reduced(reduced_vector, target, representation))
    if metric == "probability":
        return boltzmann_probability_reduced(reduced_vector, target, representation)
    if metric == "ned":
        return ensemble_defect_reduced(reduced_vector, target, representation)
    raise ValueError(
        f"Unknown metric '{metric}'. Use 'distance', 'probability', or 'ned'."
    )
