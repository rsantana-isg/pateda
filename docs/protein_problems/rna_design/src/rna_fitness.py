"""
rna_fitness.py
==============
Functions for evaluating candidate RNA sequences against a target secondary
structure.

The evaluation relies on the ViennaRNA Python bindings (package ``RNA``).
Three complementary metrics are provided:

- ``structure_distance``   – Hamming distance between the MFE structure and the
                             target (integer ≥ 0; 0 means perfect match).
- ``boltzmann_probability`` – Boltzmann probability of the target structure
                             (float ∈ [0, 1]; higher is better).
- ``ensemble_defect``      – Normalised ensemble defect
                             (float ≥ 0; 0 means perfect match).
"""

from __future__ import annotations

import RNA  # ViennaRNA Python bindings

# RNA alphabet used throughout the project (RNA notation with U).
RNA_ALPHABET = ("A", "C", "G", "U")

# Canonical Watson-Crick / wobble base pairs (RNA).
VALID_PAIRS = {"AU", "UA", "GC", "CG", "GU", "UG"}


# ---------------------------------------------------------------------------
# Secondary-structure helpers
# ---------------------------------------------------------------------------

def parse_dot_bracket(structure: str) -> list[tuple[int, int]]:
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


def hamming(s1: str, s2: str) -> int:
    """Hamming distance between two strings of equal length."""
    if len(s1) != len(s2):
        raise ValueError("Strings must have equal length.")
    return sum(c1 != c2 for c1, c2 in zip(s1, s2))


# ---------------------------------------------------------------------------
# Fitness functions
# ---------------------------------------------------------------------------

def structure_distance(sequence: str, target: str) -> int:
    """
    Compute the Hamming distance between the MFE structure of *sequence* and
    the *target* dot-bracket structure.

    Parameters
    ----------
    sequence : str
        RNA sequence using alphabet {A, C, G, U}.
    target : str
        Target secondary structure in dot-bracket notation (same length as
        *sequence*).

    Returns
    -------
    int
        Number of positions where MFE structure differs from *target*.
        A value of 0 indicates a perfect design.
    """
    if len(sequence) != len(target):
        raise ValueError("sequence and target must have the same length.")
    mfe_struct, _ = RNA.fold(sequence)
    return hamming(mfe_struct, target)


def boltzmann_probability(sequence: str, target: str) -> float:
    """
    Compute the Boltzmann probability of *target* given *sequence*.

    Parameters
    ----------
    sequence : str
        RNA sequence using alphabet {A, C, G, U}.
    target : str
        Target secondary structure in dot-bracket notation.

    Returns
    -------
    float
        Boltzmann probability of the target structure (∈ [0, 1]).
        Higher is better; 1.0 means the target is the only structure.
    """
    if len(sequence) != len(target):
        raise ValueError("sequence and target must have the same length.")
    fc = RNA.fold_compound(sequence)
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    fc.pf()
    return fc.pr_structure(target)


def ensemble_defect(sequence: str, target: str) -> float:
    """
    Compute the normalised ensemble defect (NED) of *sequence* with respect to
    *target*.

    The ensemble defect counts the expected number of incorrectly paired
    nucleotides over the Boltzmann ensemble, normalised by sequence length.

    Parameters
    ----------
    sequence : str
        RNA sequence using alphabet {A, C, G, U}.
    target : str
        Target secondary structure in dot-bracket notation.

    Returns
    -------
    float
        Normalised ensemble defect (≥ 0; 0 means perfect design).
    """
    if len(sequence) != len(target):
        raise ValueError("sequence and target must have the same length.")
    n = len(sequence)
    fc = RNA.fold_compound(sequence)
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    fc.pf()
    defect = fc.ensemble_defect(target)
    return defect / n


def evaluate(sequence: str, target: str, metric: str = "distance") -> float:
    """
    Unified evaluation function.

    Parameters
    ----------
    sequence : str
        Candidate RNA sequence ({A, C, G, U}).
    target : str
        Target dot-bracket structure.
    metric : str
        One of ``"distance"`` (structure distance, lower is better),
        ``"probability"`` (Boltzmann probability, higher is better), or
        ``"ned"`` (normalised ensemble defect, lower is better).

    Returns
    -------
    float
        Fitness value.  For EDA minimisation, use ``"distance"`` or ``"ned"``.
    """
    if metric == "distance":
        return float(structure_distance(sequence, target))
    if metric == "probability":
        return boltzmann_probability(sequence, target)
    if metric == "ned":
        return ensemble_defect(sequence, target)
    raise ValueError(f"Unknown metric '{metric}'. Use 'distance', 'probability', or 'ned'.")


# ---------------------------------------------------------------------------
# Benchmark data utilities
# ---------------------------------------------------------------------------

def load_benchmark(path: str) -> list[tuple[str, str]]:
    """
    Load a benchmark file.

    The file may be in two formats:

    1. One dot-bracket structure per line (plain list).
    2. ``<id> <structure>`` per line (eterna-style).

    Parameters
    ----------
    path : str
        Path to the benchmark file.

    Returns
    -------
    list of (id, structure) tuples
        Each element is (puzzle_id, dot_bracket_string).
    """
    benchmarks: list[tuple[str, str]] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) == 1:
                benchmarks.append(("", parts[0]))
            elif len(parts) >= 2:
                # Try to detect "id structure" format
                if all(c in ".()[]{}|<>" for c in parts[1]):
                    benchmarks.append((parts[0], parts[1]))
                elif all(c in ".()[]{}|<>" for c in parts[0]):
                    benchmarks.append(("", parts[0]))
                else:
                    # Fallback: last token is the structure
                    benchmarks.append((parts[0], parts[-1]))
    return benchmarks
