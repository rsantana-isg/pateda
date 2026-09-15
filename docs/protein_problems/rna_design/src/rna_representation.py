"""
rna_representation.py
=====================
Reduced-variable representation for RNA design.

Based on the paper:
  "Sampling-based Continuous Optimization with Coupled Variables for RNA Design"
  Tang et al., 2024

This module converts a dot-bracket RNA secondary structure into a compact
representation where groups of related positions are merged into single
variables with a reduced feasible set:

* Each **base pair** (i, j) → one "pair variable" with **6** feasible values
  corresponding to the valid Watson-Crick/wobble pairs:
  {CG, GC, AU, UA, GU, UG}  (instead of the original 4×4 = 16).

* **Hairpin-loop mismatches** (positions i+1 and j-1 immediately adjacent to
  a hairpin pair (i, j)) and **1×1 internal-loop mismatches** → one "mismatch
  variable" over **2 positions** with 4² = **16** feasible values.

* **1×n / n×1 asymmetric internal-loop trimismatches** (one side has exactly
  one unpaired nucleotide, the other side has ≥ 1) → one "trimismatch
  variable" over **3 positions** with 4³ = **64** feasible values.

* All remaining **unpaired positions** → individual variables with **4**
  values ({A, C, G, U}).

Functions
---------
build_reduced_representation(target, mismatch=True, trimismatch=True)
    Return a list of :class:`VarGroup` objects describing the reduced
    representation for the given dot-bracket structure.

decode_reduced(reduced_vector, representation)
    Decode a reduced integer vector back to an RNA sequence string.

encode_reduced(sequence, representation)
    Encode an RNA sequence string into a reduced integer vector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# RNA alphabet in the order used throughout the project.
RNA_ALPHABET: Tuple[str, ...] = ("A", "C", "G", "U")
_NUC_IDX: dict[str, int] = {n: i for i, n in enumerate(RNA_ALPHABET)}

# Valid Watson-Crick / wobble base pairs in canonical index order (0–5).
PAIR_ALPHABET: Tuple[str, ...] = ("CG", "GC", "AU", "UA", "GU", "UG")
_PAIR_IDX: dict[str, int] = {p: i for i, p in enumerate(PAIR_ALPHABET)}

# Pre-built nucleotide tuple strings for 1-, 2-, and 3-position variables.
def _nuc_tuples(size: int) -> List[str]:
    """All length-*size* strings over RNA_ALPHABET in lexicographic order."""
    import itertools
    return ["".join(combo) for combo in itertools.product(RNA_ALPHABET, repeat=size)]


_NUC_TUPLES: dict[int, List[str]] = {
    1: _nuc_tuples(1),  # 4 strings
    2: _nuc_tuples(2),  # 16 strings
    3: _nuc_tuples(3),  # 64 strings
}
_NUC_TUPLES_IDX: dict[int, dict[str, int]] = {
    size: {s: i for i, s in enumerate(strs)}
    for size, strs in _NUC_TUPLES.items()
}


# ---------------------------------------------------------------------------
# VarGroup dataclass
# ---------------------------------------------------------------------------

@dataclass
class VarGroup:
    """
    A group of original RNA-sequence positions merged into a single reduced
    variable.

    Attributes
    ----------
    positions : tuple of int
        Original 0-based indices merged into this variable.
    cardinality : int
        Number of feasible values for this variable.
    kind : str
        One of ``'pair'``, ``'mismatch'``, ``'trimismatch'``, or
        ``'unpaired'``.
    """

    positions: Tuple[int, ...]
    cardinality: int
    kind: str

    def __repr__(self) -> str:
        return (
            f"VarGroup(positions={self.positions}, "
            f"cardinality={self.cardinality}, kind='{self.kind}')"
        )


# ---------------------------------------------------------------------------
# Representation builder
# ---------------------------------------------------------------------------

def build_reduced_representation(
    target: str,
    mismatch: bool = True,
    trimismatch: bool = True,
) -> List[VarGroup]:
    """
    Analyse *target* and return the reduced-variable representation.

    Starting from the RNA secondary structure, base pairs are identified and
    converted into single variables with 6 feasible values.  Mismatch and
    trimismatch positions adjacent to pairs are also grouped according to the
    rules derived from the SamplingDesign paper.

    Parameters
    ----------
    target : str
        Dot-bracket secondary structure.
    mismatch : bool
        If *True* (default), hairpin and internal-loop mismatch positions
        adjacent to base pairs are grouped into 2-position variables (16
        values each).
    trimismatch : bool
        If *True* (default, requires ``mismatch=True``), 1×n / n×1
        asymmetric internal-loop positions are grouped into 3-position
        variables (64 values each).

    Returns
    -------
    list of VarGroup
        One :class:`VarGroup` per reduced variable, sorted by the smallest
        position index within each group.
    """
    n = len(target)
    if not mismatch:
        return _build_pairs_only(target, n)
    return _build_full(target, n, trimismatch)


# ---------------------------------------------------------------------------
# Internal builders
# ---------------------------------------------------------------------------

def _build_pairs_only(target: str, n: int) -> List[VarGroup]:
    """
    v1 representation: only base pairs are grouped; everything else is an
    individual unpaired variable.
    """
    stack: list[int] = []
    pair_positions: set[int] = set()
    groups: List[VarGroup] = []

    for j, ch in enumerate(target):
        if ch == "(":
            stack.append(j)
        elif ch == ")":
            i = stack.pop()
            groups.append(VarGroup(positions=(i, j), cardinality=6, kind="pair"))
            pair_positions.add(i)
            pair_positions.add(j)

    for j in range(n):
        if j not in pair_positions:
            groups.append(VarGroup(positions=(j,), cardinality=4, kind="unpaired"))

    groups.sort(key=lambda g: g.positions[0])
    return groups


def _build_full(target: str, n: int, trimismatch: bool) -> List[VarGroup]:
    """
    v2/v3 representation: base pairs + mismatches + (optional) trimismatches.

    Follows the coupling logic from SamplingDesign main.cpp
    ``initialize_dist()``.  For each pair (i, j) we look inward:

    * ``page == 0`` (hairpin): group ``{i+1, j−1}`` as mismatch
      (if i+1 < j−1, i.e., at least 2 distinct positions in the hairpin).
    * ``page == 1`` (single nested pair at (p, q)):
      - 1×1 internal loop (p−i−1 == 1 and j−q−1 == 1):
        group ``{i+1, j−1}`` as mismatch.
      - 1×n (trimismatch=True, p−i−1 == 1, j−q−1 > 1):
        group ``{i+1, q+1, j−1}`` as trimismatch.
      - n×1 (trimismatch=True, j−q−1 == 1, p−i−1 > 1):
        group ``{i+1, p−1, j−1}`` as trimismatch.
      - 2×2 or larger (p−i−1 > 1 and j−q−1 > 1):
        two separate mismatches ``{i+1, j−1}`` and ``{p−1, q+1}``.

    All positions not covered by any of the above become individual unpaired
    variables.
    """
    idx_covered: set[int] = set()
    groups: List[VarGroup] = []

    # Stack entries: (opening_position, page)
    stk: list[list[int]] = []
    inner_loop: list[int] = [-1, -1]  # (p, q) of last processed pair

    for j in range(n):
        ch = target[j]
        if ch == "(":
            if stk:
                stk[-1][1] += 1  # increment page of the enclosing pair
            stk.append([j, 0])
        elif ch == ")":
            entry = stk.pop()
            i, page = entry[0], entry[1]
            p, q = inner_loop[0], inner_loop[1]

            if page == 0:
                # Hairpin loop mismatch: positions immediately inside (i, j).
                if i + 1 < j - 1:
                    # At least 2 distinct positions in the hairpin.
                    g = VarGroup(
                        positions=(i + 1, j - 1), cardinality=16, kind="mismatch"
                    )
                    groups.append(g)
                    idx_covered.add(i + 1)
                    idx_covered.add(j - 1)
                elif i + 1 == j - 1:
                    # Only one position inside – leave as individual unpaired.
                    pass  # will be picked up by the remaining-unpaired loop
            elif page == 1:
                # Exactly one nested pair (p, q) inside (i, j).
                left = p - i - 1   # unpaired positions on the left side
                right = j - q - 1  # unpaired positions on the right side

                if left == 1 and right == 1:
                    # 1×1 internal loop: mismatch pair {i+1, j−1}
                    g = VarGroup(
                        positions=(i + 1, j - 1), cardinality=16, kind="mismatch"
                    )
                    groups.append(g)
                    idx_covered.add(i + 1)
                    idx_covered.add(j - 1)
                elif trimismatch and left == 1 and right > 1:
                    # 1×n internal loop: trimismatch {i+1, q+1, j−1}
                    g = VarGroup(
                        positions=(i + 1, q + 1, j - 1),
                        cardinality=64,
                        kind="trimismatch",
                    )
                    groups.append(g)
                    idx_covered.update({i + 1, q + 1, j - 1})
                elif trimismatch and right == 1 and left > 1:
                    # n×1 internal loop: trimismatch {i+1, p−1, j−1}
                    g = VarGroup(
                        positions=(i + 1, p - 1, j - 1),
                        cardinality=64,
                        kind="trimismatch",
                    )
                    groups.append(g)
                    idx_covered.update({i + 1, p - 1, j - 1})
                elif left > 1 and right > 1:
                    # 2×2 or larger: two separate mismatches
                    g1 = VarGroup(
                        positions=(i + 1, j - 1), cardinality=16, kind="mismatch"
                    )
                    g2 = VarGroup(
                        positions=(p - 1, q + 1), cardinality=16, kind="mismatch"
                    )
                    groups.append(g1)
                    groups.append(g2)
                    idx_covered.update({i + 1, j - 1, p - 1, q + 1})
                # else: left==0 or right==0 with page==1 (degenerate, no mismatch)

            # Base pair variable.
            groups.append(VarGroup(positions=(i, j), cardinality=6, kind="pair"))
            idx_covered.add(i)
            idx_covered.add(j)

            # Update inner_loop for the next outer pair.
            inner_loop[0] = i
            inner_loop[1] = j

    # Add all positions not yet covered as individual unpaired variables.
    for j in range(n):
        if j not in idx_covered:
            groups.append(VarGroup(positions=(j,), cardinality=4, kind="unpaired"))

    groups.sort(key=lambda g: g.positions[0])
    return groups


# ---------------------------------------------------------------------------
# Encoding / decoding utilities
# ---------------------------------------------------------------------------

def decode_reduced(
    reduced_vector: List[int],
    representation: List[VarGroup],
) -> str:
    """
    Decode a reduced representation integer vector to an RNA sequence string.

    Parameters
    ----------
    reduced_vector : list of int
        One integer per :class:`VarGroup`, in the same order as
        *representation*.  Each value must be in ``[0, group.cardinality)``.
    representation : list of VarGroup
        Output of :func:`build_reduced_representation`.

    Returns
    -------
    str
        RNA sequence over {A, C, G, U}.
    """
    n = max(max(g.positions) for g in representation) + 1
    seq: list[str] = ["N"] * n

    for val, group in zip(reduced_vector, representation):
        if group.kind == "pair":
            pair_str = PAIR_ALPHABET[val]
            seq[group.positions[0]] = pair_str[0]
            seq[group.positions[1]] = pair_str[1]
        elif group.kind == "unpaired":
            seq[group.positions[0]] = RNA_ALPHABET[val]
        else:
            # mismatch (2 positions) or trimismatch (3 positions)
            nuc_str = _NUC_TUPLES[len(group.positions)][val]
            for k, pos in enumerate(group.positions):
                seq[pos] = nuc_str[k]

    return "".join(seq)


def encode_reduced(
    sequence: str,
    representation: List[VarGroup],
) -> List[int]:
    """
    Encode an RNA sequence string into a reduced representation integer vector.

    Parameters
    ----------
    sequence : str
        RNA sequence over {A, C, G, U}.
    representation : list of VarGroup
        Output of :func:`build_reduced_representation`.

    Returns
    -------
    list of int
        Reduced vector with one integer per :class:`VarGroup`.

    Raises
    ------
    ValueError
        If a pair position in *sequence* does not form a valid WC/wobble pair.
    """
    result: list[int] = []
    for group in representation:
        if group.kind == "pair":
            pair_str = sequence[group.positions[0]] + sequence[group.positions[1]]
            if pair_str not in _PAIR_IDX:
                raise ValueError(
                    f"Invalid base pair '{pair_str}' at positions "
                    f"{group.positions}; must be one of {PAIR_ALPHABET}."
                )
            result.append(_PAIR_IDX[pair_str])
        elif group.kind == "unpaired":
            result.append(_NUC_IDX[sequence[group.positions[0]]])
        else:
            nuc_str = "".join(sequence[p] for p in group.positions)
            result.append(_NUC_TUPLES_IDX[len(group.positions)][nuc_str])
    return result


# ---------------------------------------------------------------------------
# Summary utility
# ---------------------------------------------------------------------------

def representation_summary(representation: List[VarGroup]) -> dict:
    """
    Return a summary dictionary describing a reduced representation.

    Parameters
    ----------
    representation : list of VarGroup

    Returns
    -------
    dict with keys:
        ``n_vars``        – total number of reduced variables,
        ``n_pair``        – number of pair variables (cardinality 6),
        ``n_mismatch``    – number of mismatch variables (cardinality 16),
        ``n_trimismatch`` – number of trimismatch variables (cardinality 64),
        ``n_unpaired``    – number of individual unpaired variables (card. 4),
        ``cardinality``   – list of cardinalities in variable order.
    """
    counts: dict[str, int] = {
        "n_pair": 0,
        "n_mismatch": 0,
        "n_trimismatch": 0,
        "n_unpaired": 0,
    }
    for g in representation:
        counts[f"n_{g.kind}"] = counts.get(f"n_{g.kind}", 0) + 1

    return {
        "n_vars": len(representation),
        "n_pair": counts["n_pair"],
        "n_mismatch": counts["n_mismatch"],
        "n_trimismatch": counts["n_trimismatch"],
        "n_unpaired": counts["n_unpaired"],
        "cardinality": [g.cardinality for g in representation],
    }
