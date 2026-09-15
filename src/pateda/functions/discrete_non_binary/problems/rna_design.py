"""
RNA secondary-structure design as a discrete-EDA problem (Problem 6 of
``docs/Bioinformatics_Problems_Benchmark.md``).

This is a thin **pateda interface** over the reference RNA-design implementation
in ``docs/protein_problems/rna_design/`` (Santana et al., "Multi-valued
estimation of distribution algorithms for RNA design").  It exposes the
mixed-cardinality *reduced* representation and the ViennaRNA fitness through the
standard pateda contract -- ``cardinalities`` (an integer vector), ``n_variables``
and a population-aware ``fitness`` -- so that **any** pateda discrete EDA (UMDA,
TreeEDA, EBNA, MNFDA, ...) can solve it, instead of the bespoke EDA loop shipped
with the reference code.

Reduced representation (from ``rna_representation.build_reduced_representation``):
each target base pair -> one variable of cardinality **6** (``{CG,GC,AU,UA,GU,UG}``);
each 1x1 mismatch adjacent to a pair -> **16**; each 1xn asymmetric internal-loop
trimismatch -> **64**; each remaining unpaired position -> **4** (``{A,C,G,U}``).

Fitness metrics (ViennaRNA, maximized):
* ``"distance"``    -> ``-`` Hamming distance between the MFE structure and the
  target (optimum ``0``);
* ``"probability"`` -> Boltzmann probability of the target (optimum ``1``);
* ``"defect"``      -> ``-`` normalized ensemble defect (optimum ``0``).

Dependencies are **optional / lazy**: the reduced representation and cardinalities
need no external package, so instances can be built and sized without ViennaRNA;
only :meth:`RNADesignProblem.fitness` imports ViennaRNA (package ``RNA``).  The
reference sources are located relative to the repository by default, or via the
``PATEDA_RNA_DESIGN_SRC`` environment variable / the ``src_dir`` argument.
"""

import csv
import importlib
import os
import sys
from typing import Callable, List, Optional, Sequence, Tuple
import numpy as np


# --------------------------------------------------------------------------- #
# Locating and importing the reference RNA-design sources
# --------------------------------------------------------------------------- #
def _repo_root() -> str:
    here = os.path.abspath(os.path.dirname(__file__))
    return os.path.abspath(os.path.join(here, *([os.pardir] * 5)))


def default_rna_src_dir() -> str:
    """Default location of the reference ``rna_design/src`` package."""
    return os.environ.get(
        "PATEDA_RNA_DESIGN_SRC",
        os.path.join(_repo_root(), "docs", "protein_problems", "rna_design", "src"))


def default_eterna_path() -> str:
    """Default location of the bundled Eterna100 targets (one per line)."""
    return os.path.join(_repo_root(), "docs", "protein_problems", "rna_design",
                        "data", "eterna100.txt")


def _import_rna_module(name: str, src_dir: Optional[str] = None):
    """Import ``name`` from the reference ``rna_design/src`` package."""
    src_dir = src_dir or default_rna_src_dir()
    if not os.path.isdir(src_dir):
        raise FileNotFoundError(
            f"RNA-design sources not found at {src_dir!r}; set "
            f"PATEDA_RNA_DESIGN_SRC or pass src_dir=")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    return importlib.import_module(name)


# --------------------------------------------------------------------------- #
# Eterna100 target loading
# --------------------------------------------------------------------------- #
def load_eterna_targets(path: Optional[str] = None) -> List[Tuple[str, str]]:
    """Return ``[(name, dot_bracket), ...]`` from an Eterna100 file.

    Supports the plain ``eterna100.txt`` (one structure per line) and the
    ``eterna100.csv`` (columns ``Puzzle #, Puzzle Name, Eterna ID, Secondary
    Structure``)."""
    path = path or default_eterna_path()
    targets: List[Tuple[str, str]] = []
    if path.endswith(".csv"):
        with open(path, newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            for row in reader:
                if len(row) >= 4 and set(row[3]) <= set("().[]{}<>"):
                    targets.append((row[1] or f"puzzle{row[0]}", row[3]))
    else:
        with open(path) as fh:
            for k, ln in enumerate(l.strip() for l in fh if l.strip()):
                targets.append((f"eterna_{k + 1}", ln))
    return targets


# --------------------------------------------------------------------------- #
# Problem
# --------------------------------------------------------------------------- #
class RNADesignProblem:
    """RNA design over the reduced representation for a target dot-bracket
    structure, exposing the pateda interface.

    Attributes
    ----------
    target        : target secondary structure (dot-bracket)
    representation : list of reduced ``VarGroup`` objects
    cardinalities : integer array of per-variable cardinalities
    n_variables   : number of reduced variables
    metric        : ``"distance"`` | ``"probability"`` | ``"defect"``
    optimum       : best attainable objective value (0, 1, or 0 respectively)
    """

    def __init__(self, target: str, metric: str = "distance",
                 mismatch: bool = True, trimismatch: bool = True,
                 src_dir: Optional[str] = None, name: str = ""):
        rep_mod = _import_rna_module("rna_representation", src_dir)
        self._decode = rep_mod.decode_reduced
        self.target = target
        self.representation = rep_mod.build_reduced_representation(
            target, mismatch=mismatch, trimismatch=trimismatch)
        self.cardinalities = np.array([g.cardinality for g in self.representation],
                                      dtype=int)
        self.n_variables = len(self.representation)
        self.n_vars = self.n_variables
        self.cardinality = self.cardinalities            # mixed-cardinality vector
        if metric not in ("distance", "probability", "defect"):
            raise ValueError("metric must be 'distance', 'probability' or 'defect'")
        self.metric = metric
        self.optimum = 1.0 if metric == "probability" else 0.0
        self.name = name or f"rna_{metric}_L{len(target)}"
        self._src_dir = src_dir
        self._fit_mod = None                             # lazy ViennaRNA import

    def decode(self, x: Sequence[int]) -> str:
        """Decode a reduced integer vector into an RNA sequence string."""
        return self._decode([int(v) for v in np.asarray(x).ravel()],
                             self.representation)

    def _score(self, sequence: str) -> float:
        if self._fit_mod is None:                        # lazy ViennaRNA-backed import
            self._fit_mod = _import_rna_module("rna_fitness", self._src_dir)
        if self.metric == "distance":
            return -float(self._fit_mod.structure_distance(sequence, self.target))
        if self.metric == "probability":
            return float(self._fit_mod.boltzmann_probability(sequence, self.target))
        return -float(self._fit_mod.ensemble_defect(sequence, self.target))

    def fitness(self, x: Sequence[int]) -> float:
        """Objective (maximize): decode ``x`` to an RNA sequence and score it."""
        return self._score(self.decode(x))


def create_rna_design_objective_function(problem: RNADesignProblem
                                         ) -> Callable[[np.ndarray], np.ndarray]:
    """Population-aware objective (maximize) for an :class:`RNADesignProblem`."""
    def obj(pop: np.ndarray) -> np.ndarray:
        pop = np.asarray(pop)
        if pop.ndim == 1:
            return problem.fitness(pop)
        return np.array([problem.fitness(pop[i]) for i in range(pop.shape[0])])
    return obj


def load_eterna_instance(index: int, metric: str = "distance",
                         path: Optional[str] = None, src_dir: Optional[str] = None,
                         **kw) -> Tuple[RNADesignProblem, float]:
    """Load Eterna100 puzzle ``index`` (1-based) as an :class:`RNADesignProblem`.

    Returns ``(problem, optimum)``.  ``path`` overrides the Eterna file and
    ``src_dir`` the reference sources location."""
    targets = load_eterna_targets(path)
    if not (1 <= index <= len(targets)):
        raise IndexError(f"eterna index {index} out of range 1..{len(targets)}")
    name, target = targets[index - 1]
    prob = RNADesignProblem(target, metric=metric, src_dir=src_dir,
                            name=f"eterna{index}_{name}", **kw)
    return prob, prob.optimum
