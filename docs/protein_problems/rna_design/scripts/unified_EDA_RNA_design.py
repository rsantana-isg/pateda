#!/usr/bin/env python3
"""
unified_EDA_RNA_design.py
=========================
Evaluate Estimation of Distribution Algorithms (EDAs) for RNA inverse-folding
with support for both the original (full) 4-letter alphabet representation and
the reduced coupled-variable representation from:

  "Sampling-based Continuous Optimization with Coupled Variables for RNA Design"
  Tang et al., 2024

This script generalises discrete_EDA_RNA_design.py by adding:
  * Reduced-variable representation (selectable via positional argument).
  * Multiple population-initialisation strategies, including biased schemes
    suggested by Tang et al. (2024) and Boury et al. (2025).
  * Random-reset mutation adapted to variable-cardinality reduced spaces.

Usage
-----
python3 scripts/unified_EDA_RNA_design.py \\
    <seed> <obj_func_type> <instance_name> <pop_size> <n_gen> \\
    <alg> <alpha> <truncation_ratio> [benchmark_file] [representation] \\
    [init_strategy] [mismatch] [trimismatch]

Positional arguments
--------------------
seed             int   – Random seed for reproducibility.
obj_func_type    str   – Objective: 'distance', 'ned', 'probability', or
                         'multi' (multi-objective: minimises dist, ned, and
                         1-prob simultaneously using Pareto selection).
instance_name    str   – 1-based Eterna puzzle index or dot-bracket string.
pop_size         int   – Population size per generation.
n_gen            int   – Maximum number of generations.
alg              str   – EDA algorithm (see lists below).
alpha            float – Per-position mutation probability (0 = no mutation).
truncation_ratio float – Fraction kept by truncation selection.
benchmark_file   str   – (optional) Path to benchmark file; defaults to
                         the Eterna-100 file bundled with the repository.
representation   str   – (optional) 'full' or 'reduced'  (default: 'full').
init_strategy    str   – (optional) Initialisation strategy (default: 'uniform'):
                           'uniform'          uniform random over all valid alleles.
                           'pair_aware'       random valid WC pair at each paired
                                              position, uniform elsewhere (full only;
                                              equivalent to uniform for reduced since
                                              all reduced pair values are already WC).
                           'gc_bias'          bias toward G/C at paired positions
                                              (inspired by Cazenave 2025).
                           'targeted'         all unpaired → A; all pairs → CG or GC
                                              (Tang et al. 2024).
                           'epsilon_targeted' 80 % targeted + 20 % uniform
                                              (Tang et al. 2024).
mismatch         str   – (optional) 'true'/'false' – mismatch coupling in
                          reduced representation (default: 'true').
trimismatch      str   – (optional) 'true'/'false' – trimismatch coupling in
                          reduced representation (default: 'true').
elitism          int   – (optional) Elitism strategy (default: 1):
                           0  No elitism – each generation is sampled fresh.
                           1  Single-best elitism – the best individual found
                              so far is re-injected into position 0 of every
                              new population (standard EDA elitism).
                           2  Best-selected elitism – the full set of
                              truncation-selected individuals from the previous
                              generation is copied into the next population
                              before fresh sampling fills the remainder.

Supported algorithms
--------------------
Full representation (structure learned purely from sampled population):
  UMDA, TreeEDA, EBNA, MN-FDA, MN-FDAG, MK-EDA1, MK-EDA2, MK-EDA3

Full representation, RNA-knowledge-restricted (_r variants):
  TreeEDA_r, MN-FDA_r, MN-FDAG_r

Reduced representation:
  UMDA, TreeEDA, MK-EDA1, MK-EDA2, MK-EDA3

Mutation
--------
For the full representation the standard random-reset operator is applied
(multivalue generalisation of bit-flip, cardinality 4).

For the reduced representation the same operator is generalised to
variable cardinality: for each reduced variable j with cardinality c_j,
with probability alpha the current value is replaced by a uniformly random
*different* value in [0, c_j).

Initialisation strategies
--------------------------
uniform          – Independent uniform draw for every variable.
pair_aware       – (Full rep.) Paired positions receive a random valid WC
                   pair assignment; unpaired positions are uniform.
                   Guarantees that the first-generation population has no
                   invalid pairs — consistent coupled-variable values.
                   (Reduced rep.) Equivalent to 'uniform' since the reduced
                   alphabet already restricts pair variables to valid pairs.
gc_bias          – Pair variables are biased toward CG/GC (high-stability
                   Watson-Crick pairs). Motivated by GC-content biasing
                   reported in Cazenave (2025) "Eterna is Solved".
targeted         – Unpaired positions initialised to A; pair variables
                   initialised to CG or GC with equal probability.
                   From Tang et al. (2024): the 'targeted' initialisation
                   sets the marginals close to the neighbourhood of a good
                   solution, accelerating early convergence.
epsilon_targeted – 80 % of individuals drawn by the 'targeted' rule;
                   20 % drawn uniformly. Balances early bias with diversity.
                   From Tang et al. (2024).
"""

from __future__ import annotations

import os
import sys
import random
import time

import numpy as np

# ---------------------------------------------------------------------------
# Path setup: make src/ and external/pateda importable from any CWD.
# Mirrors the approach in discrete_EDA_RNA_design.py.
# ---------------------------------------------------------------------------
import importlib as _importlib
import importlib.abc as _importlib_abc
import importlib.machinery as _importlib_machinery

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.join(_SCRIPT_DIR, "..")
_PATEDA_DIR = os.path.join(_ROOT, "external", "pateda")
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, _PATEDA_DIR)


class _PatedaRedirectLoader(_importlib_abc.Loader):
    def __init__(self, fullname):
        self._fullname = fullname

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if self._fullname == "pateda":
            module.__path__ = [_PATEDA_DIR]
            module.__package__ = "pateda"
            sys.modules["pateda"] = module
            return
        direct = self._fullname[len("pateda."):]
        real = _importlib.import_module(direct)
        sys.modules[self._fullname] = real


class _PatedaRedirectFinder(_importlib_abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "pateda" or fullname.startswith("pateda."):
            if fullname == "pateda":
                is_pkg = True
            else:
                rel = fullname[len("pateda."):].replace(".", os.sep)
                is_pkg = os.path.isdir(os.path.join(_PATEDA_DIR, rel))
            return _importlib_machinery.ModuleSpec(
                fullname,
                _PatedaRedirectLoader(fullname),
                is_package=is_pkg,
            )
        return None


sys.meta_path.insert(0, _PatedaRedirectFinder())

# ---------------------------------------------------------------------------
# RNA alphabet
# ---------------------------------------------------------------------------
RNA_ALPHABET = ("A", "C", "G", "U")
N_ALLELES = 4
ALLELE_INDEX = {a: i for i, a in enumerate(RNA_ALPHABET)}

# Valid WC/wobble pairs: index 0=CG, 1=GC, 2=AU, 3=UA, 4=GU, 5=UG
PAIR_ALPHABET = ("CG", "GC", "AU", "UA", "GU", "UG")

# ---------------------------------------------------------------------------
# Default benchmark
# ---------------------------------------------------------------------------
DEFAULT_BENCHMARK = os.path.join(
    _ROOT,
    "other_rna_implementations",
    "RNA-Undesign-main",
    "data",
    "eterna100.txt",
)

# ---------------------------------------------------------------------------
# Algorithm lists
# ---------------------------------------------------------------------------
_STANDARD_FULL = [
    "UMDA", "TreeEDA", "EBNA", "MN-FDA", "MN-FDAG",
    "MK-EDA1", "MK-EDA2", "MK-EDA3",
]
_RESTRICTED_FULL = ["TreeEDA_r", "MN-FDA_r", "MN-FDAG_r"]
FULL_ALGORITHMS = _STANDARD_FULL + _RESTRICTED_FULL

REDUCED_ALGORITHMS = FULL_ALGORITHMS          # all 11 algorithms support reduced rep.

INIT_STRATEGIES = [
    "uniform", "pair_aware", "gc_bias", "targeted", "epsilon_targeted",
]

# Numerical tolerance for declaring the optimum found (fitness < _OPTIM_TOL).
_OPTIM_TOL = 1e-10

# ---------------------------------------------------------------------------
# patEDA imports
# ---------------------------------------------------------------------------
try:
    from core.models import FactorizedModel
    from learning.umda import LearnUMDA
    from learning.tree import LearnTreeModel
    from learning.ebna import LearnEBNA
    from learning.mnfda import LearnMNFDA
    from learning.mnfdag import LearnMNFDAG
    from learning.markov import LearnMarkovChain
    from sampling.fda import SampleFDA
    from sampling.bayesian_network import SampleBayesianNetwork
    from sampling.gibbs import SampleGibbs
    from learning.interaction_learning import find_matrix_interactions_RNA_design
    from learning.tree_r import LearnTreeModelR
    from learning.mnfda_r import LearnMNFDAR
    from learning.mnfdag_r import LearnMNFDAGR
    from selection.pareto_front import ParetoFrontSelection
    from selection.utils.pareto import find_pareto_set

    PATEDA_AVAILABLE = True
except ImportError:
    PATEDA_AVAILABLE = False

# ---------------------------------------------------------------------------
# RNA fitness and reduced-representation imports
# ---------------------------------------------------------------------------
from rna_fitness import (
    load_benchmark,
    structure_distance,
    ensemble_defect,
    boltzmann_probability,
)
from rna_representation import (
    build_reduced_representation,
    decode_reduced,
    representation_summary,
    VarGroup,
)


# ===========================================================================
# Dot-bracket parser
# ===========================================================================

def _parse_dot_bracket(structure: str) -> list[tuple[int, int]]:
    """Return list of (i, j) base-pair indices from a dot-bracket string."""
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


# ===========================================================================
# Mutation operators
# ===========================================================================

def random_reset_mutation(
    pop_int: np.ndarray,
    alpha: float,
    n_alleles: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Random-reset mutation for uniform-cardinality (full) population.

    Multivalue generalisation of bit-flip: for each position in each
    individual, with probability *alpha* the current allele is replaced by a
    uniformly random *different* allele.

    Parameters
    ----------
    pop_int : np.ndarray, shape (pop_size, n_vars)
    alpha   : float  – per-position mutation probability
    n_alleles : int  – alphabet size (4 for RNA)
    rng     : np.random.Generator
    """
    pop = pop_int.copy()
    if alpha <= 0.0:
        return pop
    mask = rng.random(pop.shape) < alpha
    n_mut = int(mask.sum())
    if n_mut == 0:
        return pop
    offsets = rng.integers(1, n_alleles, size=n_mut)
    pop[mask] = (pop[mask] + offsets) % n_alleles
    return pop


def random_reset_mutation_reduced(
    pop_int: np.ndarray,
    alpha: float,
    cardinality: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Random-reset mutation for variable-cardinality (reduced) population.

    Generalises the full-representation operator to heterogeneous cardinality:
    for each reduced variable j with cardinality c_j, with probability *alpha*
    the current value is replaced by a uniformly random *different* value in
    [0, c_j).  The offset trick (add a random nonzero offset mod c_j) is used
    so the new value is guaranteed to differ from the old one.

    Parameters
    ----------
    pop_int     : np.ndarray, shape (pop_size, m)
    alpha       : float
    cardinality : np.ndarray, shape (m,)
    rng         : np.random.Generator
    """
    pop = pop_int.copy()
    if alpha <= 0.0:
        return pop
    mask = rng.random(pop.shape) < alpha
    for j, card in enumerate(cardinality):
        if card <= 1:
            continue
        mut_rows = np.where(mask[:, j])[0]
        if len(mut_rows) == 0:
            continue
        offsets = rng.integers(1, int(card), size=len(mut_rows))
        pop[mut_rows, j] = (pop[mut_rows, j] + offsets) % int(card)
    return pop


# ===========================================================================
# Population initialisation strategies
# ===========================================================================

def _init_pop_full(
    target: str,
    pop_size: int,
    init_strategy: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate the initial population for the full (4-letter) representation.

    Parameters
    ----------
    target        : dot-bracket target structure
    pop_size      : number of individuals
    init_strategy : one of INIT_STRATEGIES
    rng           : NumPy random generator

    Returns
    -------
    np.ndarray, shape (pop_size, n)  –  integer allele indices in [0, 3]

    Notes on strategies
    -------------------
    pair_aware
        Each base-paired position pair (i, j) receives a uniformly random
        valid WC/wobble pair (CG, GC, AU, UA, GU, UG); unpaired positions
        receive a uniform random allele.  This guarantees that the first
        population has *consistent* coupled-variable values in the original
        representation — i.e. no position that should be paired contains a
        chemically invalid nucleotide combination.

    gc_bias
        Paired positions are biased toward C/G with P(C)=P(G)=0.45,
        P(A)=P(U)=0.05; the actual assignment is then snapped to the nearest
        valid WC pair (CG or GC).  Unpaired positions use P(C)=P(G)=0.35,
        P(A)=P(U)=0.15.  Motivated by the observation in Cazenave (2025) that
        high GC content correlates with successful design.

    targeted
        All unpaired positions are set to A (index 0); each base-pair gets
        CG or GC with equal probability.  This closely mimics the 'targeted'
        initialisation in Tang et al. (2024): it places the initial population
        near the subspace of CG/GC-rich structures which are thermodynamically
        stable and easy to refine.

    epsilon_targeted
        80 % of individuals are initialised by the 'targeted' rule; the
        remaining 20 % are drawn uniformly.  This provides the bias of
        'targeted' while retaining enough diversity to avoid premature
        convergence.  From Tang et al. (2024).
    """
    n = len(target)
    pairs = _parse_dot_bracket(target)
    pair_pos = {i for i, j in pairs} | {j for i, j in pairs}

    # All valid WC/wobble pairs as (left_allele_idx, right_allele_idx).
    WC_PAIRS = [
        (ALLELE_INDEX[p[0]], ALLELE_INDEX[p[1]]) for p in PAIR_ALPHABET
    ]
    # High-stability GC pairs only.
    GC_PAIRS = [
        (ALLELE_INDEX["C"], ALLELE_INDEX["G"]),
        (ALLELE_INDEX["G"], ALLELE_INDEX["C"]),
    ]

    def _uniform_ind() -> np.ndarray:
        return rng.integers(0, N_ALLELES, size=n)

    def _pair_aware_ind() -> np.ndarray:
        seq = rng.integers(0, N_ALLELES, size=n)
        for i, j in pairs:
            li, ri = WC_PAIRS[rng.integers(0, len(WC_PAIRS))]
            seq[i] = li
            seq[j] = ri
        return seq

    def _gc_bias_ind() -> np.ndarray:
        seq = np.zeros(n, dtype=int)
        for k in range(n):
            if k in pair_pos:
                seq[k] = rng.choice(4, p=[0.05, 0.45, 0.45, 0.05])
            else:
                seq[k] = rng.choice(4, p=[0.15, 0.35, 0.35, 0.15])
        # Snap each pair to the nearest GC pair to ensure WC validity.
        for i, j in pairs:
            li, ri = GC_PAIRS[rng.integers(0, len(GC_PAIRS))]
            seq[i] = li
            seq[j] = ri
        return seq

    def _targeted_ind() -> np.ndarray:
        seq = np.full(n, ALLELE_INDEX["A"], dtype=int)
        for i, j in pairs:
            if rng.random() < 0.5:
                seq[i] = ALLELE_INDEX["C"]
                seq[j] = ALLELE_INDEX["G"]
            else:
                seq[i] = ALLELE_INDEX["G"]
                seq[j] = ALLELE_INDEX["C"]
        return seq

    pop = np.zeros((pop_size, n), dtype=int)
    for idx in range(pop_size):
        if init_strategy == "uniform":
            pop[idx] = _uniform_ind()
        elif init_strategy == "pair_aware":
            pop[idx] = _pair_aware_ind()
        elif init_strategy == "gc_bias":
            pop[idx] = _gc_bias_ind()
        elif init_strategy == "targeted":
            pop[idx] = _targeted_ind()
        elif init_strategy == "epsilon_targeted":
            pop[idx] = _targeted_ind() if rng.random() < 0.8 else _uniform_ind()
        else:
            raise ValueError(f"Unknown init_strategy '{init_strategy}'")
    return pop


def _init_pop_reduced(
    representation: list[VarGroup],
    pop_size: int,
    init_strategy: str,
    rng: np.random.Generator,
) -> list[list[int]]:
    """Generate the initial population for the reduced representation.

    Parameters
    ----------
    representation : list of VarGroup (output of build_reduced_representation)
    pop_size       : number of individuals
    init_strategy  : one of INIT_STRATEGIES
    rng            : NumPy random generator

    Returns
    -------
    list of list[int]  –  reduced integer vectors of length m

    Notes on strategies
    -------------------
    pair_aware
        Equivalent to 'uniform' for the reduced representation: every pair
        variable already encodes a valid WC/wobble pair, so any value in
        [0, 6) is structurally valid.  The consistency guarantee of
        'pair_aware' is therefore inherent to the reduced alphabet.

    gc_bias
        Pair variables biased toward CG (index 0) and GC (index 1):
        P(CG)=0.35, P(GC)=0.35, P(AU)=0.10, P(UA)=0.10, P(GU)=0.05,
        P(UG)=0.05.  Unpaired variables biased toward C/G:
        P(A)=0.10, P(C)=0.40, P(G)=0.40, P(U)=0.10.

    targeted / epsilon_targeted
        Pair variables drawn uniformly from {CG, GC} (indices 0 and 1);
        unpaired variables set to A (index 0); mismatch/trimismatch variables
        drawn uniformly (no strong prior).
    """
    # PAIR_ALPHABET indices: CG=0, GC=1, AU=2, UA=3, GU=4, UG=5
    _GC_PROB = [0.35, 0.35, 0.10, 0.10, 0.05, 0.05]
    _UNPAIRED_GC_PROB = [0.10, 0.40, 0.40, 0.10]

    def _uniform_ind() -> list[int]:
        return [int(rng.integers(0, g.cardinality)) for g in representation]

    def _targeted_ind() -> list[int]:
        ind = []
        for g in representation:
            if g.kind == "pair":
                ind.append(int(rng.integers(0, 2)))  # CG or GC
            elif g.kind == "unpaired":
                ind.append(0)  # A
            else:
                ind.append(int(rng.integers(0, g.cardinality)))
        return ind

    def _gc_bias_ind() -> list[int]:
        ind = []
        for g in representation:
            if g.kind == "pair":
                ind.append(int(rng.choice(6, p=_GC_PROB)))
            elif g.kind == "unpaired":
                ind.append(int(rng.choice(4, p=_UNPAIRED_GC_PROB)))
            else:
                ind.append(int(rng.integers(0, g.cardinality)))
        return ind

    pop = []
    for _ in range(pop_size):
        if init_strategy in ("uniform", "pair_aware"):
            pop.append(_uniform_ind())
        elif init_strategy == "gc_bias":
            pop.append(_gc_bias_ind())
        elif init_strategy == "targeted":
            pop.append(_targeted_ind())
        elif init_strategy == "epsilon_targeted":
            pop.append(_targeted_ind() if rng.random() < 0.8 else _uniform_ind())
        else:
            raise ValueError(f"Unknown init_strategy '{init_strategy}'")
    return pop


# ===========================================================================
# patEDA model helpers
# ===========================================================================

def _init_uniform_model(n_vars: int, n_alleles: int) -> tuple:
    """Build a uniform FactorizedModel for uniform cardinality (full rep.)."""
    cliques = np.zeros((n_vars, 3), dtype=int)
    cliques[:, 0] = 0
    cliques[:, 1] = 1
    cliques[:, 2] = np.arange(n_vars)
    tables = [np.full(n_alleles, 1.0 / n_alleles) for _ in range(n_vars)]
    cardinality = np.full(n_vars, n_alleles, dtype=int)
    model = FactorizedModel(
        structure=cliques,
        parameters=tables,
        metadata={"model_type": "uniform_init"},
    )
    return model, cardinality


def _init_uniform_model_reduced(cardinality: np.ndarray) -> tuple:
    """Build a uniform FactorizedModel for variable cardinality (reduced rep.)."""
    n_vars = len(cardinality)
    cliques = np.zeros((n_vars, 3), dtype=int)
    cliques[:, 0] = 0
    cliques[:, 1] = 1
    cliques[:, 2] = np.arange(n_vars)
    tables = [np.full(int(c), 1.0 / int(c)) for c in cardinality]
    model = FactorizedModel(
        structure=cliques,
        parameters=tables,
        metadata={"model_type": "uniform_init_reduced"},
    )
    return model, cardinality


def _sanitize_tables(tables: list) -> list:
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


def _build_reduced_interaction_matrix(
    representation: list[VarGroup],
    target: str,
) -> np.ndarray:
    """Build an m×m interaction matrix for the reduced-variable representation.

    Two reduced variables i and j are considered to interact when any original
    position belonging to variable i is structurally coupled to any original
    position belonging to variable j.  Coupling is defined exactly as in
    ``find_matrix_interactions_RNA_design``:

    * **Base-pair interactions**: positions (p, q) that form a Watson-Crick or
      wobble pair in the target structure.
    * **Sequential interactions**: consecutive positions (p, p+1).

    Because pair variables already encode both ends of each base pair as a
    single variable, the resulting matrix captures *inter*-variable structural
    adjacency (e.g. a mismatch variable immediately flanking a pair variable,
    or two pair variables connected by a shared sequential neighbour).

    This implements Enhancement 4 from Further_Enhancement.md:
    "Structure-Restricted Model for the Reduced Representation".

    Parameters
    ----------
    representation : list of VarGroup
    target         : dot-bracket target structure

    Returns
    -------
    np.ndarray, shape (m, m), dtype bool
        Symmetric adjacency matrix; diagonal is False.
    """
    n = len(target)
    m = len(representation)

    # Build full n×n interaction matrix (same logic as patEDA's
    # find_matrix_interactions_RNA_design but reproduced here to avoid
    # depending on its exact return format).
    full = np.zeros((n, n), dtype=bool)
    for i, j in _parse_dot_bracket(target):
        full[i, j] = True
        full[j, i] = True
    for k in range(n - 1):
        full[k, k + 1] = True
        full[k + 1, k] = True

    # Map every original position to its reduced-variable index.
    pos_to_var = {}
    for var_idx, group in enumerate(representation):
        for pos in group.positions:
            pos_to_var[pos] = var_idx

    # Project full interactions onto the reduced variable pairs.
    reduced = np.zeros((m, m), dtype=bool)
    for vi, gi in enumerate(representation):
        for vj, gj in enumerate(representation):
            if vi == vj:
                continue
            for pi in gi.positions:
                for pj in gj.positions:
                    if full[pi, pj]:
                        reduced[vi, vj] = True
                        break
                if reduced[vi, vj]:
                    break

    return reduced


def _get_learner_sampler_full(
    alg: str,
    pop_size: int,
    laplace_alpha: float = 0.5,
    target: str | None = None,
    verbose: bool = False,
):
    """Return (learner, sampler) for full-representation algorithms."""
    if alg == "UMDA":
        return LearnUMDA(alpha=laplace_alpha), SampleFDA(n_samples=pop_size)
    if alg == "TreeEDA":
        return LearnTreeModel(alpha=laplace_alpha), SampleFDA(n_samples=pop_size)
    if alg == "EBNA":
        return LearnEBNA(alpha=laplace_alpha), SampleBayesianNetwork(n_samples=pop_size)
    if alg == "MN-FDA":
        return LearnMNFDA(), SampleGibbs(n_samples=pop_size)
    if alg == "MN-FDAG":
        return LearnMNFDAG(), SampleGibbs(n_samples=pop_size)
    if alg == "MK-EDA1":
        return LearnMarkovChain(k=1, alpha=laplace_alpha), SampleFDA(n_samples=pop_size)
    if alg == "MK-EDA2":
        return LearnMarkovChain(k=2, alpha=laplace_alpha), SampleFDA(n_samples=pop_size)
    if alg == "MK-EDA3":
        return LearnMarkovChain(k=3, alpha=laplace_alpha), SampleFDA(n_samples=pop_size)

    if alg in _RESTRICTED_FULL:
        if target is None:
            raise ValueError(f"Algorithm '{alg}' requires target structure.")
        interaction_matrix = find_matrix_interactions_RNA_design(target)
        if alg == "TreeEDA_r":
            return (
                LearnTreeModelR(interaction_matrix=interaction_matrix, alpha=laplace_alpha),
                SampleFDA(n_samples=pop_size),
            )
        if alg == "MN-FDA_r":
            return (
                LearnMNFDAR(interaction_matrix=interaction_matrix),
                SampleFDA(n_samples=pop_size),
            )
        if alg == "MN-FDAG_r":
            return (
                LearnMNFDAGR(interaction_matrix=interaction_matrix),
                SampleFDA(n_samples=pop_size),
            )

    raise ValueError(
        f"Unknown algorithm '{alg}' for full representation. "
        f"Choose from: {FULL_ALGORITHMS}"
    )


def _get_learner_sampler_reduced(
    alg: str,
    pop_size: int,
    laplace_alpha: float = 0.5,
    target: str | None = None,
    representation: list | None = None,
    verbose: bool = False,
):
    """Return (learner, sampler) for reduced-representation algorithms.

    All 11 EDA variants supported by the full representation are also
    supported here.  The only difference is that the cardinality vector is
    heterogeneous (6/16/64/4) instead of uniform-4.

    For the restricted variants (``*_r``), the interaction matrix is derived
    from the reduced representation rather than the original sequence positions.
    Two reduced variables are marked as interacting if any of their constituent
    original positions interact (base-pair or sequential neighbours) — see
    ``_build_reduced_interaction_matrix`` (Enhancement 4).

    Parameters
    ----------
    alg            : algorithm name from FULL_ALGORITHMS
    pop_size       : population size (configures sampler)
    laplace_alpha  : Laplace smoothing for learner
    target         : required for ``*_r`` algorithms
    representation : required for ``*_r`` algorithms (VarGroup list)
    verbose        : if True, enables diagnostic output for tree learners
    """
    # Standard (structure-agnostic) algorithms — same learner/sampler as in
    # the full representation; patEDA handles heterogeneous cardinality.
    if alg == "UMDA":
        return LearnUMDA(alpha=laplace_alpha), SampleFDA(n_samples=pop_size)
    if alg == "TreeEDA":
        return LearnTreeModel(alpha=laplace_alpha), SampleFDA(n_samples=pop_size)
    if alg == "EBNA":
        return LearnEBNA(alpha=laplace_alpha), SampleBayesianNetwork(n_samples=pop_size)
    if alg == "MN-FDA":
        return LearnMNFDA(), SampleGibbs(n_samples=pop_size)
    if alg == "MN-FDAG":
        return LearnMNFDAG(), SampleGibbs(n_samples=pop_size)
    if alg == "MK-EDA1":
        return LearnMarkovChain(k=1, alpha=laplace_alpha), SampleFDA(n_samples=pop_size)
    if alg == "MK-EDA2":
        return LearnMarkovChain(k=2, alpha=laplace_alpha), SampleFDA(n_samples=pop_size)
    if alg == "MK-EDA3":
        return LearnMarkovChain(k=3, alpha=laplace_alpha), SampleFDA(n_samples=pop_size)

    # Restricted algorithms — use the reduced interaction matrix (m×m) instead
    # of the full n×n one, so the learner's structural prior reflects the
    # grouped variable topology.
    if alg in _RESTRICTED_FULL:
        if target is None or representation is None:
            raise ValueError(
                f"Algorithm '{alg}' in reduced mode requires both "
                "'target' and 'representation'."
            )
        int_matrix = _build_reduced_interaction_matrix(representation, target)
        if alg == "TreeEDA_r":
            return (
                LearnTreeModelR(interaction_matrix=int_matrix, alpha=laplace_alpha),
                SampleFDA(n_samples=pop_size),
            )
        if alg == "MN-FDA_r":
            return (
                LearnMNFDAR(interaction_matrix=int_matrix),
                SampleFDA(n_samples=pop_size),
            )
        if alg == "MN-FDAG_r":
            return (
                LearnMNFDAGR(interaction_matrix=int_matrix),
                SampleFDA(n_samples=pop_size),
            )

    raise ValueError(
        f"Unknown algorithm '{alg}' for reduced representation. "
        f"Choose from: {REDUCED_ALGORITHMS}"
    )


# ===========================================================================
# Fitness functions
# ===========================================================================

def get_fitness_fn(obj_func_type: str):
    """Return (fitness_fn, label, optimal_fitness) for the objective."""
    if obj_func_type == "distance":
        return structure_distance, "structure_distance", 0.0
    if obj_func_type == "ned":
        return ensemble_defect, "ensemble_defect", 0.0
    if obj_func_type == "probability":
        def _neg_prob(seq: str, tgt: str) -> float:
            return 1.0 - boltzmann_probability(seq, tgt)
        return _neg_prob, "1-boltzmann_prob", 0.0
    raise ValueError(
        f"Unknown objective '{obj_func_type}'. "
        "Choose from: 'distance', 'ned', 'probability'."
    )


# ===========================================================================
# Multi-objective evaluation
# ===========================================================================

def _evaluate_multi_objective(seq: str, target: str) -> np.ndarray:
    """Evaluate all three objectives for one RNA sequence.

    Returns a length-3 array [dist, ned, 1-prob] where every element is to
    be *minimised*:

      - dist  : structure_distance  (Hamming between MFE struct and target)
      - ned   : ensemble_defect     (normalised ensemble defect, ∈ [0,1])
      - 1-prob: 1 - boltzmann_probability  (0 = target perfectly stable)

    NaN / Inf values are replaced by worst-case constants so that ill-formed
    sequences always get dominated by any valid sequence.
    """
    dist = float(structure_distance(seq, target))
    ned = ensemble_defect(seq, target)
    prob = boltzmann_probability(seq, target)
    if not np.isfinite(ned):
        ned = 1.0
    if not np.isfinite(prob):
        prob = 0.0
    return np.array([dist, ned, 1.0 - prob], dtype=float)


# ===========================================================================
# Benchmark loading
# ===========================================================================

def load_instance(instance_name: str, benchmark_file: str):
    """Load a single RNA design instance from the benchmark."""
    if all(c in ".()[]{}|<>" for c in str(instance_name)):
        return str(instance_name), str(instance_name)
    idx = int(instance_name) - 1
    records = load_benchmark(benchmark_file)
    if idx < 0 or idx >= len(records):
        raise IndexError(
            f"Instance index {instance_name} is out of range "
            f"[1, {len(records)}] for benchmark '{benchmark_file}'."
        )
    puzzle_id, target = records[idx]
    if not puzzle_id:
        puzzle_id = str(instance_name)
    return puzzle_id, target


# ===========================================================================
# EDA optimisation loops
# ===========================================================================

# ---------------------------------------------------------------------------
# Diagnostic helpers for TreeEDA forensic analysis
# ---------------------------------------------------------------------------

def _compute_empirical_bivariate(
    pop_int: np.ndarray,
    var_i: int,
    var_j: int,
    ci: int,
    cj: int,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Compute empirical bivariate marginal P(x_i, x_j) from a population.

    Uses Laplace smoothing with pseudo-count *alpha* so that no entry is zero.

    Returns ndarray of shape (ci, cj).
    """
    counts = np.full((ci, cj), alpha, dtype=float)
    for k in range(len(pop_int)):
        counts[int(pop_int[k, var_i]), int(pop_int[k, var_j])] += 1.0
    return counts / counts.sum()


def _tree_eda_post_sampling_diagnostics(
    gen: int,
    pop_int: np.ndarray,
    cardinality: np.ndarray,
    learner,
    n_print_edges: int = 3,
    alpha: float = 0.5,
) -> None:
    """
    Print forensic diagnostics for TreeEDA after sampling a new population.

    Outputs:
    * Population diversity (unique individuals, mean per-variable entropy).
    * For the first ``n_print_edges`` tree edges: comparison of the bivariate
      marginals *learned from the selected population* with the empirical
      bivariate marginals *computed from the freshly sampled population*.
    * Verification that Laplace smoothing was applied (min probability > 0).

    This helps diagnose premature convergence: if the sampled bivariate
    marginals diverge sharply from the learned ones, or if diversity
    collapses rapidly, the model or sampler has a bug.

    Parameters
    ----------
    gen : int
        Current generation number.
    pop_int : ndarray of shape (pop_size, n)
        Integer-encoded sampled population.
    cardinality : ndarray of shape (n,)
        Alphabet sizes.
    learner : LearnTreeModel or LearnTreeModelR
        Tree learner (must have been called at least once so that
        ``last_tree_edges``, ``last_p_biv``, and ``last_p_uni`` are set).
    n_print_edges : int
        Number of tree edges to compare.
    alpha : float
        Laplace pseudo-count used for empirical marginals.
    """
    tree_edges = getattr(learner, "last_tree_edges", [])
    p_biv_learned = getattr(learner, "last_p_biv", {})
    p_uni_learned = getattr(learner, "last_p_uni", [])
    if not tree_edges:
        return  # learner has not been called yet (e.g. gen 1)

    # ---- Diversity metrics from the sampled population -------------------
    n = pop_int.shape[1]
    n_unique = len(set(map(tuple, pop_int.tolist())))
    pop_size = len(pop_int)
    # Per-variable entropy from empirical marginals.
    entropies = []
    for i in range(n):
        ci = int(cardinality[i])
        counts = np.full(ci, alpha, dtype=float)
        np.add.at(counts, pop_int[:, i], 1.0)
        p = counts / counts.sum()
        h = float(-np.sum(p[p > 0] * np.log(p[p > 0])))
        entropies.append(h)
    mean_H = float(np.mean(entropies))
    min_H = float(np.min(entropies))

    print(
        f"\n[TreeEDA Post-Sampling Diagnostics] Generation {gen}",
        file=sys.stderr,
    )
    print(
        f"  Sampled population diversity:"
        f"  unique={n_unique}/{pop_size}"
        f"  mean_H={mean_H:.4f}"
        f"  min_H={min_H:.4f}",
        file=sys.stderr,
    )

    # ---- Bivariate comparison: learned vs sampled ------------------------
    edges_to_print = tree_edges[:n_print_edges]
    if not edges_to_print:
        return

    print(
        f"  Bivariate marginals: learned (from selected) vs."
        f" empirical (from sampled pop.):",
        file=sys.stderr,
    )
    for u, v in edges_to_print:
        key = (min(u, v), max(u, v))
        cu = int(cardinality[u])
        cv = int(cardinality[v])

        # Learned bivariate (shape: (c_key[0], c_key[1])).
        p_learned = p_biv_learned.get(key)
        # Empirical from sampled population.
        if key == (u, v):
            p_sampled = _compute_empirical_bivariate(
                pop_int, u, v, cu, cv, alpha
            )
        else:
            p_sampled = _compute_empirical_bivariate(
                pop_int, v, u, cv, cu, alpha
            )

        if p_learned is not None:
            # Check smoothing: min entry in learned bivariate.
            smoothing_ok = p_learned.min() > 0
            l_min = p_learned.min()
            l_max = p_learned.max()
            s_min = p_sampled.min()
            s_max = p_sampled.max()
            # Max absolute difference.
            if p_learned.shape == p_sampled.shape:
                max_diff = float(np.abs(p_learned - p_sampled).max())
            else:
                max_diff = float("nan")
            print(
                f"    edge ({u},{v})  card=({cu},{cv})  "
                f"learned[min={l_min:.4e}, max={l_max:.4f}]  "
                f"sampled[min={s_min:.4e}, max={s_max:.4f}]  "
                f"max_|diff|={max_diff:.4f}  "
                f"smoothing_applied={smoothing_ok}",
                file=sys.stderr,
            )
        else:
            print(
                f"    edge ({u},{v}): learned bivariate not available",
                file=sys.stderr,
            )


def run_eda_full(
    target: str,
    fitness_fn,
    pop_size: int,
    n_gen: int,
    alg: str,
    alpha: float,
    truncation_ratio: float,
    seed: int,
    init_strategy: str = "uniform",
    elitism: int = 1,
    laplace_alpha: float = 0.5,
    verbose_tree: bool = False,
) -> dict:
    """Run EDA with the full (4-letter alphabet) representation.

    Extends the loop in discrete_EDA_RNA_design.py with a configurable
    first-generation initialisation strategy.  For generation 1 the
    population is drawn using *init_strategy* rather than sampled from the
    probabilistic model (which starts uniform); from generation 2 onward the
    standard sample-mutate-evaluate-select-update loop is used.

    Parameters
    ----------
    target           : dot-bracket target structure
    fitness_fn       : fitness_fn(seq, target) -> float, lower is better
    pop_size         : population size
    n_gen            : maximum generations
    alg              : algorithm from FULL_ALGORITHMS
    alpha            : per-position mutation probability
    truncation_ratio : fraction kept by truncation selection
    seed             : random seed
    init_strategy    : initialisation strategy for generation 1
    elitism          : 0 = none; 1 = single-best; 2 = best-selected
    laplace_alpha    : Laplace smoothing for the learner

    Returns
    -------
    dict : best_sequence, best_fitness, n_generations, n_evaluations,
           elapsed_time, solved
    """
    n_vars = len(target)
    n_select = max(2, int(pop_size * truncation_ratio))

    rng = np.random.default_rng(seed)
    random.seed(seed)
    np.random.seed(seed)

    model, cardinality = _init_uniform_model(n_vars, N_ALLELES)
    learner, sampler = _get_learner_sampler_full(
        alg, pop_size, laplace_alpha, target=target, verbose=verbose_tree
    )

    best_fitness = float("inf")
    best_sequence: str | None = None
    best_int: np.ndarray | None = None        # elitism=1: best individual
    prev_selected_int: np.ndarray | None = None  # elitism=2: full selected set
    n_evaluations = 0
    start_time = time.time()
    gen = 0
    _is_tree_alg = alg in ("TreeEDA", "TreeEDA_r")

    for gen in range(1, n_gen + 1):

        # --- 1. Sample or initialise population ----------------------------
        if gen == 1:
            pop_int = _init_pop_full(target, pop_size, init_strategy, rng)
        else:
            pop_int = sampler.sample(n_vars, model, cardinality, rng=rng)
            if alpha > 0.0:
                pop_int = random_reset_mutation(pop_int, alpha, N_ALLELES, rng)
            if elitism == 1 and best_int is not None:
                # Single-best: re-inject the global best at position 0.
                pop_int[0] = best_int
            elif elitism == 2 and prev_selected_int is not None:
                # Best-selected: copy the full previous selected set into the
                # first n_select slots; fresh samples fill the remainder.
                pop_int[:n_select] = prev_selected_int
            # --- 1b. Post-sampling diagnostics (TreeEDA) -------------------
            # Limit diagnostics to the first 5 generations to avoid flooding output.
            _DIAG_GENS = 5
            if verbose_tree and _is_tree_alg and gen <= _DIAG_GENS:
                _tree_eda_post_sampling_diagnostics(
                    gen, pop_int, cardinality, learner,
                    n_print_edges=3, alpha=laplace_alpha,
                )

        # --- 2. Decode and evaluate ----------------------------------------
        population = [
            "".join(RNA_ALPHABET[v] for v in row) for row in pop_int
        ]
        fitnesses = [fitness_fn(seq, target) for seq in population]
        n_evaluations += pop_size

        # --- 3. Track global best ------------------------------------------
        gen_best_idx = int(np.argmin(fitnesses))
        gen_best_fit = fitnesses[gen_best_idx]
        if gen_best_fit < best_fitness:
            print(f"[Gen {gen:5d}] New best = {gen_best_fit}")
            best_fitness = gen_best_fit
            best_sequence = population[gen_best_idx]
            best_int = pop_int[gen_best_idx].copy()

        # --- 4. Truncation selection ---------------------------------------
        ranked = sorted(zip(fitnesses, range(pop_size)), key=lambda t: t[0])
        selected_idx = [i for _, i in ranked[:n_select]]
        selected_int = pop_int[selected_idx]
        if elitism == 2:
            prev_selected_int = selected_int.copy()

        # --- 5. Update probabilistic model ---------------------------------
        fitness_dummy = np.zeros((n_select, 1))
        model = learner.learn(gen, n_vars, cardinality, selected_int, fitness_dummy)

        if best_fitness < _OPTIM_TOL:
            break

    elapsed = time.time() - start_time
    return {
        "best_sequence": best_sequence,
        "best_fitness": best_fitness,
        "n_generations": gen,
        "n_evaluations": n_evaluations,
        "elapsed_time": elapsed,
        "solved": best_fitness < _OPTIM_TOL,
    }


def run_eda_reduced(
    target: str,
    fitness_fn,
    pop_size: int,
    n_gen: int,
    alg: str,
    alpha: float,
    truncation_ratio: float,
    seed: int,
    init_strategy: str = "uniform",
    mismatch: bool = True,
    trimismatch: bool = True,
    elitism: int = 1,
    laplace_alpha: float = 0.5,
    verbose_tree: bool = False,
) -> dict:
    """Run EDA with the reduced (coupled-variable) representation.

    Each base pair in the target structure is mapped to a single variable
    with 6 feasible values (valid WC/wobble pairs).  Adjacent mismatch and
    trimismatch positions are grouped according to rna_representation.py.
    All sampling, mutation, and model learning happen in this reduced space;
    decoding to full RNA strings is performed only for fitness evaluation.

    Parameters
    ----------
    target           : dot-bracket target structure
    fitness_fn       : fitness_fn(seq, target) -> float, lower is better
    pop_size         : population size
    n_gen            : maximum generations
    alg              : algorithm from REDUCED_ALGORITHMS (all 11 variants)
    alpha            : per-variable mutation probability in reduced space
    truncation_ratio : fraction kept by truncation selection
    seed             : random seed
    init_strategy    : initialisation strategy for generation 1
    mismatch         : group mismatch positions (default True)
    trimismatch      : group trimismatch positions (default True)
    elitism          : 0 = none; 1 = single-best; 2 = best-selected
    laplace_alpha    : Laplace smoothing for the learner

    Returns
    -------
    dict : best_sequence, best_fitness, n_generations, n_evaluations,
           elapsed_time, solved
    """
    representation = build_reduced_representation(
        target, mismatch=mismatch, trimismatch=trimismatch
    )
    m = len(representation)
    cardinality = np.array([g.cardinality for g in representation], dtype=int)

    n_select = max(2, int(pop_size * truncation_ratio))

    rng = np.random.default_rng(seed)
    random.seed(seed)
    np.random.seed(seed)

    model, _ = _init_uniform_model_reduced(cardinality)
    learner, sampler = _get_learner_sampler_reduced(
        alg, pop_size, laplace_alpha,
        target=target, representation=representation,
        verbose=verbose_tree,
    )

    best_fitness = float("inf")
    best_sequence: str | None = None
    best_int: np.ndarray | None = None           # elitism=1: best individual
    prev_selected_int: np.ndarray | None = None  # elitism=2: full selected set
    n_evaluations = 0
    start_time = time.time()
    gen = 0
    _is_tree_alg = alg in ("TreeEDA", "TreeEDA_r")

    for gen in range(1, n_gen + 1):

        # --- 1. Sample or initialise population (reduced integers) ---------
        if gen == 1:
            pop_list = _init_pop_reduced(representation, pop_size, init_strategy, rng)
            pop_int = np.array(pop_list, dtype=int)
        else:
            pop_int = sampler.sample(m, model, cardinality, rng=rng)
            if alpha > 0.0:
                pop_int = random_reset_mutation_reduced(
                    pop_int, alpha, cardinality, rng
                )
            if elitism == 1 and best_int is not None:
                # Single-best: re-inject the global best at position 0.
                pop_int[0] = best_int
            elif elitism == 2 and prev_selected_int is not None:
                # Best-selected: copy the full previous selected set into the
                # first n_select slots; fresh samples fill the remainder.
                pop_int[:n_select] = prev_selected_int
            # --- 1b. Post-sampling diagnostics (TreeEDA) -------------------
            # Limit diagnostics to the first 5 generations to avoid flooding output.
            _DIAG_GENS = 5
            if verbose_tree and _is_tree_alg and gen <= _DIAG_GENS:
                _tree_eda_post_sampling_diagnostics(
                    gen, pop_int, cardinality, learner,
                    n_print_edges=3, alpha=laplace_alpha,
                )

        # --- 2. Decode to RNA strings and evaluate -------------------------
        population = [decode_reduced(list(row), representation) for row in pop_int]
        fitnesses = [fitness_fn(seq, target) for seq in population]
        n_evaluations += pop_size

        # --- 3. Track global best ------------------------------------------
        gen_best_idx = int(np.argmin(fitnesses))
        gen_best_fit = fitnesses[gen_best_idx]
        if gen_best_fit < best_fitness:
            print(f"[Gen {gen:5d}] New best = {gen_best_fit}")
            best_fitness = gen_best_fit
            best_sequence = population[gen_best_idx]
            best_int = pop_int[gen_best_idx].copy()

        # --- 4. Truncation selection (in reduced space) --------------------
        ranked = sorted(zip(fitnesses, range(pop_size)), key=lambda t: t[0])
        selected_idx = [i for _, i in ranked[:n_select]]
        selected_int = pop_int[selected_idx]
        if elitism == 2:
            prev_selected_int = selected_int.copy()

        # --- 5. Update probabilistic model ---------------------------------
        fitness_dummy = np.zeros((n_select, 1))
        model = learner.learn(gen, m, cardinality, selected_int, fitness_dummy)

        # Sanitize probability tables to prevent NaN/Inf values that arise
        # when a variable value is absent from the selected population.
        # Required for tree-based models in the reduced space where
        # high-cardinality variables (16 or 64) can easily have unobserved
        # values in a small selected set.
        # Note: EBNA uses SampleBayesianNetwork which stores multi-dimensional
        # CPTs in a different format and handles normalisation internally.
        if alg in ("TreeEDA", "TreeEDA_r"):
            model.parameters = _sanitize_tables(model.parameters)

        if best_fitness < _OPTIM_TOL:
            break

    elapsed = time.time() - start_time
    return {
        "best_sequence": best_sequence,
        "best_fitness": best_fitness,
        "n_generations": gen,
        "n_evaluations": n_evaluations,
        "elapsed_time": elapsed,
        "solved": best_fitness < _OPTIM_TOL,
    }


# ===========================================================================
# Multi-objective EDA optimisation loops
# ===========================================================================

def _pareto_mask_unique(population: list[str], mo_fitness: np.ndarray) -> np.ndarray:
    """Return a Pareto-non-dominated mask that treats duplicate sequences as one.

    Each unique sequence contributes at most one representative to the Pareto
    front computation.  Only the *first* occurrence of each sequence is
    eligible to be marked as non-dominated; all later duplicates are excluded.
    This prevents repeated sequences (arising from elitism re-injection or
    model convergence) from inflating the apparent Pareto front size.

    Parameters
    ----------
    population : list[str]
        Decoded RNA sequences (one per individual).
    mo_fitness : np.ndarray, shape (pop_size, n_obj)
        Objective vectors (all minimised).

    Returns
    -------
    np.ndarray of bool, shape (pop_size,)
        True at index i iff individual i is (a) the first occurrence of its
        sequence in *population* and (b) that sequence is Pareto-non-dominated
        among all unique sequences.
    """
    first_seen: set[str] = set()
    unique_indices: list[int] = []
    for i, seq in enumerate(population):
        if seq not in first_seen:
            first_seen.add(seq)
            unique_indices.append(i)

    unique_idx = np.array(unique_indices)
    unique_pf_mask = find_pareto_set(
        mo_fitness[unique_idx], maximize=False, return_mask=True
    )

    mask = np.zeros(len(population), dtype=bool)
    mask[unique_idx[unique_pf_mask]] = True
    return mask


def run_moeda_full(
    target: str,
    pop_size: int,
    n_gen: int,
    alg: str,
    alpha: float,
    truncation_ratio: float,
    seed: int,
    init_strategy: str = "uniform",
    laplace_alpha: float = 0.5,
    verbose_tree: bool = False,
) -> dict:
    """Run multi-objective EDA with the full (4-letter alphabet) representation.

    Three objectives are *minimised* simultaneously:
      - Objective 0: structure distance   (lower is better)
      - Objective 1: normalised ensemble defect (lower is better)
      - Objective 2: 1 - Boltzmann probability  (lower is better)

    Selection uses ``ParetoFrontSelection`` (Pareto-rank ordering, NSGA-II
    style) combined with **best-selected elitism**: the full set of
    Pareto-selected individuals from generation t is copied into the first
    ``n_select`` slots of generation t+1 before fresh sampling fills the
    remainder.  This guarantees non-dominated solutions are never lost.

    The model-learning and sampling steps are identical to the single-
    objective ``run_eda_full`` function (same ``alg`` choices, same mutation).

    Parameters
    ----------
    target           : dot-bracket target structure
    pop_size         : population size
    n_gen            : maximum generations
    alg              : algorithm from FULL_ALGORITHMS
    alpha            : per-position mutation probability
    truncation_ratio : fraction of population kept by Pareto selection
    seed             : random seed
    init_strategy    : generation-1 initialisation strategy
    laplace_alpha    : Laplace smoothing for the learner
    verbose_tree     : TreeEDA post-sampling diagnostics (stderr)

    Returns
    -------
    dict with keys:
      pareto_solutions  – list of dicts {sequence, dist, ned, prob} for every
                          non-dominated solution in the *final* population
      n_generations, n_evaluations, elapsed_time
      solved            – True if any solution with dist==0 was found
    """
    n_vars = len(target)
    n_select = max(2, int(pop_size * truncation_ratio))

    rng = np.random.default_rng(seed)
    random.seed(seed)
    np.random.seed(seed)

    model, cardinality = _init_uniform_model(n_vars, N_ALLELES)
    learner, sampler = _get_learner_sampler_full(
        alg, pop_size, laplace_alpha, target=target, verbose=verbose_tree
    )
    pareto_selector = ParetoFrontSelection(n_select=n_select, maximize=False)

    prev_selected_int: np.ndarray | None = None
    n_evaluations = 0
    start_time = time.time()
    gen = 0
    solved = False
    population: list[str] = []
    mo_fitness = np.empty((pop_size, 3))
    _is_tree_alg = alg in ("TreeEDA", "TreeEDA_r")

    for gen in range(1, n_gen + 1):

        # --- 1. Sample / initialise population ----------------------------
        if gen == 1:
            pop_int = _init_pop_full(target, pop_size, init_strategy, rng)
        else:
            pop_int = sampler.sample(n_vars, model, cardinality, rng=rng)
            if alpha > 0.0:
                pop_int = random_reset_mutation(pop_int, alpha, N_ALLELES, rng)
            # Best-selected elitism: re-inject previous Pareto-selected set.
            if prev_selected_int is not None:
                pop_int[:n_select] = prev_selected_int
            _DIAG_GENS = 5
            if verbose_tree and _is_tree_alg and gen <= _DIAG_GENS:
                _tree_eda_post_sampling_diagnostics(
                    gen, pop_int, cardinality, learner,
                    n_print_edges=3, alpha=laplace_alpha,
                )

        # --- 2. Decode and evaluate all three objectives ------------------
        population = ["".join(RNA_ALPHABET[v] for v in row) for row in pop_int]
        mo_fitness = np.array(
            [_evaluate_multi_objective(seq, target) for seq in population]
        )
        n_evaluations += pop_size

        # --- 3. Log progress and check termination ------------------------
        best_dist = int(np.min(mo_fitness[:, 0]))
        best_ned  = float(np.min(mo_fitness[:, 1]))
        best_prob = float(np.max(1.0 - mo_fitness[:, 2]))
        pareto_mask = _pareto_mask_unique(population, mo_fitness)
        n_pareto = int(pareto_mask.sum())
        print(
            f"[Gen {gen:5d}] |PF|={n_pareto:4d}"
            f"  dist_min={best_dist:4d}"
            f"  ned_min={best_ned:.6f}"
            f"  boltz_max={best_prob:.6f}"
        )

        if np.any(np.all(mo_fitness < _OPTIM_TOL, axis=1)):
            solved = True
            break

        # --- 4. Pareto front selection ------------------------------------
        selected_int, _ = pareto_selector.select(pop_int, mo_fitness)
        prev_selected_int = selected_int.copy()

        # --- 5. Update probabilistic model --------------------------------
        fitness_dummy = np.zeros((len(selected_int), 1))
        model = learner.learn(gen, n_vars, cardinality, selected_int, fitness_dummy)

    elapsed = time.time() - start_time

    # Collect non-dominated solutions from the final population.
    # _pareto_mask_unique guarantees one entry per unique sequence.
    final_pareto_mask = _pareto_mask_unique(population, mo_fitness)
    pareto_solutions = [
        {
            "sequence": population[i],
            "dist":     int(mo_fitness[i, 0]),
            "ned":      float(mo_fitness[i, 1]),
            "prob":     float(1.0 - mo_fitness[i, 2]),
        }
        for i in np.where(final_pareto_mask)[0]
    ]

    return {
        "pareto_solutions": pareto_solutions,
        "n_generations":   gen,
        "n_evaluations":   n_evaluations,
        "elapsed_time":    elapsed,
        "solved":          solved,
    }


def run_moeda_reduced(
    target: str,
    pop_size: int,
    n_gen: int,
    alg: str,
    alpha: float,
    truncation_ratio: float,
    seed: int,
    init_strategy: str = "uniform",
    mismatch: bool = True,
    trimismatch: bool = True,
    laplace_alpha: float = 0.5,
    verbose_tree: bool = False,
) -> dict:
    """Run multi-objective EDA with the reduced (coupled-variable) representation.

    Minimises dist, ned, and 1-prob simultaneously.  Selection uses
    ``ParetoFrontSelection`` combined with best-selected elitism.  All
    sampling and model learning happen in the reduced variable space;
    decoding to full RNA strings is done only for fitness evaluation.

    Parameters mirror ``run_eda_reduced``; see ``run_moeda_full`` for the
    multi-objective-specific documentation.
    """
    representation = build_reduced_representation(
        target, mismatch=mismatch, trimismatch=trimismatch
    )
    m = len(representation)
    cardinality = np.array([g.cardinality for g in representation], dtype=int)

    n_select = max(2, int(pop_size * truncation_ratio))

    rng = np.random.default_rng(seed)
    random.seed(seed)
    np.random.seed(seed)

    model, _ = _init_uniform_model_reduced(cardinality)
    learner, sampler = _get_learner_sampler_reduced(
        alg, pop_size, laplace_alpha,
        target=target, representation=representation,
        verbose=verbose_tree,
    )
    pareto_selector = ParetoFrontSelection(n_select=n_select, maximize=False)

    prev_selected_int: np.ndarray | None = None
    n_evaluations = 0
    start_time = time.time()
    gen = 0
    solved = False
    population: list[str] = []
    mo_fitness = np.empty((pop_size, 3))
    _is_tree_alg = alg in ("TreeEDA", "TreeEDA_r")

    for gen in range(1, n_gen + 1):

        # --- 1. Sample / initialise population (reduced integers) ---------
        if gen == 1:
            pop_list = _init_pop_reduced(representation, pop_size, init_strategy, rng)
            pop_int = np.array(pop_list, dtype=int)
        else:
            pop_int = sampler.sample(m, model, cardinality, rng=rng)
            if alpha > 0.0:
                pop_int = random_reset_mutation_reduced(
                    pop_int, alpha, cardinality, rng
                )
            # Best-selected elitism: re-inject previous Pareto-selected set.
            if prev_selected_int is not None:
                pop_int[:n_select] = prev_selected_int
            _DIAG_GENS = 5
            if verbose_tree and _is_tree_alg and gen <= _DIAG_GENS:
                _tree_eda_post_sampling_diagnostics(
                    gen, pop_int, cardinality, learner,
                    n_print_edges=3, alpha=laplace_alpha,
                )

        # --- 2. Decode to RNA strings and evaluate ------------------------
        population = [decode_reduced(list(row), representation) for row in pop_int]
        mo_fitness = np.array(
            [_evaluate_multi_objective(seq, target) for seq in population]
        )
        n_evaluations += pop_size

        # --- 3. Log progress and check termination ------------------------
        best_dist = int(np.min(mo_fitness[:, 0]))
        best_ned  = float(np.min(mo_fitness[:, 1]))
        best_prob = float(np.max(1.0 - mo_fitness[:, 2]))
        pareto_mask = _pareto_mask_unique(population, mo_fitness)
        n_pareto = int(pareto_mask.sum())
        print(
            f"[Gen {gen:5d}] |PF|={n_pareto:4d}"
            f"  dist_min={best_dist:4d}"
            f"  ned_min={best_ned:.6f}"
            f"  boltz_max={best_prob:.6f}"
        )

        if np.any(np.all(mo_fitness < _OPTIM_TOL, axis=1)):
            solved = True
            break

        # --- 4. Pareto front selection ------------------------------------
        selected_int, _ = pareto_selector.select(pop_int, mo_fitness)
        prev_selected_int = selected_int.copy()

        # --- 5. Update probabilistic model --------------------------------
        fitness_dummy = np.zeros((len(selected_int), 1))
        model = learner.learn(gen, m, cardinality, selected_int, fitness_dummy)

        if alg in ("TreeEDA", "TreeEDA_r"):
            model.parameters = _sanitize_tables(model.parameters)

    elapsed = time.time() - start_time

    # Collect non-dominated solutions from the final population.
    # _pareto_mask_unique guarantees one entry per unique sequence.
    final_pareto_mask = _pareto_mask_unique(population, mo_fitness)
    pareto_solutions = [
        {
            "sequence": population[i],
            "dist":     int(mo_fitness[i, 0]),
            "ned":      float(mo_fitness[i, 1]),
            "prob":     float(1.0 - mo_fitness[i, 2]),
        }
        for i in np.where(final_pareto_mask)[0]
    ]

    return {
        "pareto_solutions": pareto_solutions,
        "n_generations":   gen,
        "n_evaluations":   n_evaluations,
        "elapsed_time":    elapsed,
        "solved":          solved,
    }


# ===========================================================================
# Entry point
# ===========================================================================

def main() -> None:
    """Parse positional arguments, run the EDA, and print results."""
    if len(sys.argv) < 9:
        print(
            "Usage: unified_EDA_RNA_design.py "
            "seed obj_func_type instance_name pop_size n_gen "
            "alg alpha truncation_ratio [benchmark_file] [representation] "
            "[init_strategy] [mismatch] [trimismatch] [elitism]"
        )
        print(f"Full-rep algorithms:    {FULL_ALGORITHMS}")
        print(f"Reduced-rep algorithms: {REDUCED_ALGORITHMS}")
        print(f"Init strategies:        {INIT_STRATEGIES}")
        print("obj_func_type choices:  distance | ned | probability | multi")
        sys.exit(1)

    if not PATEDA_AVAILABLE:
        print(
            "ERROR: pateda programs not available.  "
            "Run: git submodule update --init --recursive"
        )
        sys.exit(2)

    # ---- Parse positional arguments ----------------------------------------
    myseed           = int(sys.argv[1])
    obj_func_type    = sys.argv[2]
    instance_name    = sys.argv[3]
    pop_size         = int(sys.argv[4])
    n_gen            = int(sys.argv[5])
    alg              = sys.argv[6]
    alpha            = float(sys.argv[7])
    truncation_ratio = float(sys.argv[8])
    benchmark_file   = sys.argv[9]  if len(sys.argv) > 9  else DEFAULT_BENCHMARK
    representation   = sys.argv[10] if len(sys.argv) > 10 else "full"
    init_strategy    = sys.argv[11] if len(sys.argv) > 11 else "uniform"
    mismatch         = (
        sys.argv[12].lower() not in ("false", "0", "no")
        if len(sys.argv) > 12 else True
    )
    trimismatch      = (
        sys.argv[13].lower() not in ("false", "0", "no")
        if len(sys.argv) > 13 else True
    )
    elitism          = int(sys.argv[14]) if len(sys.argv) > 14 else 1
    verbose_tree     = (
        sys.argv[15].lower() not in ("false", "0", "no")
        if len(sys.argv) > 15 else False
    )

    # ---- Validate inputs ---------------------------------------------------
    _VALID_OBJ = ("distance", "ned", "probability", "multi")
    if obj_func_type not in _VALID_OBJ:
        print(
            f"ERROR: obj_func_type must be one of {_VALID_OBJ}, "
            f"got '{obj_func_type}'"
        )
        sys.exit(1)

    if representation not in ("full", "reduced"):
        print(
            f"ERROR: representation must be 'full' or 'reduced', "
            f"got '{representation}'"
        )
        sys.exit(1)

    if init_strategy not in INIT_STRATEGIES:
        print(
            f"ERROR: init_strategy must be one of {INIT_STRATEGIES}, "
            f"got '{init_strategy}'"
        )
        sys.exit(1)

    if obj_func_type != "multi" and elitism not in (0, 1, 2):
        print(f"ERROR: elitism must be 0, 1, or 2; got '{elitism}'")
        sys.exit(1)

    valid_algs = FULL_ALGORITHMS if representation == "full" else REDUCED_ALGORITHMS
    if alg not in valid_algs:
        print(
            f"ERROR: Unknown algorithm '{alg}' for {representation} representation.\n"
            f"Choose from: {valid_algs}"
        )
        sys.exit(1)

    # ---- Load RNA design instance -----------------------------------------
    puzzle_id, target = load_instance(instance_name, benchmark_file)
    n_vars = len(target)

    # ---- Print run parameters ----------------------------------------------
    print(f"Seed:             {myseed}")
    print(f"RNA Obj. Func:    {obj_func_type}")
    print(f"Instance:         {instance_name}")
    print(f"Variables:        {n_vars}")
    print(f"Population Size:  {pop_size}")
    print(f"Generations:      {n_gen}")
    print(f"Algorithm:        {alg}")
    print(f"Alpha (mutation): {alpha}")
    print(f"Truncation:       {truncation_ratio}")
    print(f"Representation:   {representation}")
    print(f"Init Strategy:    {init_strategy}")
    if obj_func_type == "multi":
        print(f"Elitism:          best-selected (Pareto mode – fixed)")
    else:
        _elitism_labels = {0: "none", 1: "single-best", 2: "best-selected"}
        print(f"Elitism:          {elitism}  ({_elitism_labels[elitism]})")
    if alg in ("TreeEDA", "TreeEDA_r") and verbose_tree:
        print(f"Verbose Tree:     True  (diagnostic output to stderr)")
    if representation == "reduced":
        print(f"Mismatch:         {mismatch}")
        print(f"Trimismatch:      {trimismatch}")
    print()
    print(f"Puzzle ID:        {puzzle_id}")
    print(f"Target structure: {target}")

    if representation == "reduced":
        rep = build_reduced_representation(
            target, mismatch=mismatch, trimismatch=trimismatch
        )
        summary = representation_summary(rep)
        orig_space = 4 ** n_vars
        red_space = 1
        for c in summary["cardinality"]:
            red_space *= c
        print()
        print(f"Reduced variables (m): {summary['n_vars']}")
        print(f"  Pairs:         {summary['n_pair']}  (cardinality 6)")
        print(f"  Mismatches:    {summary['n_mismatch']}  (cardinality 16)")
        print(f"  Trimismatches: {summary['n_trimismatch']}  (cardinality 64)")
        print(f"  Unpaired:      {summary['n_unpaired']}  (cardinality 4)")
        print(
            f"  Search space:  {orig_space:.2e} → {red_space:.2e} "
            f"({orig_space / red_space:.1f}× reduction)"
        )

    if alg in _RESTRICTED_FULL and representation == "full":
        int_matrix = find_matrix_interactions_RNA_design(target)
        n_pairs = int(int_matrix.sum() // 2)
        print(
            f"Interactions (_r): {n_pairs}  "
            "(base pairs + sequence neighbours)"
        )

    print()

    # Algorithm label encodes all configuration dimensions for CSV comparison.
    alg_label = f"{alg}_{representation}_{init_strategy}"

    # =========================================================================
    # MULTI-OBJECTIVE branch
    # =========================================================================
    if obj_func_type == "multi":
        if representation == "full":
            result = run_moeda_full(
                target=target,
                pop_size=pop_size,
                n_gen=n_gen,
                alg=alg,
                alpha=alpha,
                truncation_ratio=truncation_ratio,
                seed=myseed,
                init_strategy=init_strategy,
                verbose_tree=verbose_tree,
            )
        else:
            result = run_moeda_reduced(
                target=target,
                pop_size=pop_size,
                n_gen=n_gen,
                alg=alg,
                alpha=alpha,
                truncation_ratio=truncation_ratio,
                seed=myseed,
                init_strategy=init_strategy,
                mismatch=mismatch,
                trimismatch=trimismatch,
                verbose_tree=verbose_tree,
            )

        # ---- Print multi-objective summary ----------------------------------
        solved_str = "SOLVED" if result["solved"] else "NOT_SOLVED"
        pareto_solutions = result["pareto_solutions"]
        n_pf = len(pareto_solutions)

        print(f"Generations:      {result['n_generations']}")
        print(f"Evaluations:      {result['n_evaluations']}")
        print(f"Time (s):         {result['elapsed_time']:.4f}")
        print(f"Status:           {solved_str}")
        print(f"Pareto front size (final population): {n_pf}")

        # ---- Print METRIC_* lines for all non-dominated solutions ----------
        # Each solution occupies one block; METRIC_PARETO_IDX identifies it.
        print()
        print(f"METRIC_INSTANCE_ID: {puzzle_id}")
        print(f"METRIC_ALG_LABEL:   {alg_label}_multi")
        print(f"METRIC_PARETO_SIZE: {n_pf}")
        for k, sol in enumerate(pareto_solutions):
            print()
            print(f"METRIC_PARETO_IDX:  {k + 1}/{n_pf}")
            print(f"METRIC_NED:         {sol['ned']:.10f}")
            print(f"METRIC_DIST:        {sol['dist']}")
            print(f"METRIC_BOLTZMANN:   {sol['prob']:.10f}")
            print(f"METRIC_SEQ:         {sol['sequence']}")

        # For downstream parsers expecting a single best line: emit the
        # solution that minimises NED (a common primary metric) as the
        # canonical "best" entry.
        if pareto_solutions:
            best_sol = min(pareto_solutions, key=lambda s: (s["ned"], s["dist"]))
        else:
            best_sol = {"ned": float("inf"), "dist": -1, "prob": -1.0,
                        "sequence": None}
        print()
        print(f"METRIC_BEST_NED:        {best_sol['ned']:.10f}")
        print(f"METRIC_BEST_DIST:       {best_sol['dist']}")
        print(f"METRIC_BEST_BOLTZMANN:  {best_sol['prob']:.10f}")
        print(f"METRIC_BEST_SEQ:        {best_sol['sequence']}")

        return

    # =========================================================================
    # SINGLE-OBJECTIVE branch (existing behaviour – unchanged)
    # =========================================================================

    # ---- Fitness function --------------------------------------------------
    fitness_fn, fn_label, optimal_fitness = get_fitness_fn(obj_func_type)
    print(f"Optimal Fitness:  {optimal_fitness}")

    # ---- Run EDA -----------------------------------------------------------
    if representation == "full":
        result = run_eda_full(
            target=target,
            fitness_fn=fitness_fn,
            pop_size=pop_size,
            n_gen=n_gen,
            alg=alg,
            alpha=alpha,
            truncation_ratio=truncation_ratio,
            seed=myseed,
            init_strategy=init_strategy,
            elitism=elitism,
            verbose_tree=verbose_tree,
        )
    else:
        result = run_eda_reduced(
            target=target,
            fitness_fn=fitness_fn,
            pop_size=pop_size,
            n_gen=n_gen,
            alg=alg,
            alpha=alpha,
            truncation_ratio=truncation_ratio,
            seed=myseed,
            init_strategy=init_strategy,
            mismatch=mismatch,
            trimismatch=trimismatch,
            elitism=elitism,
            verbose_tree=verbose_tree,
        )

    # ---- Print results (parseable .dat format) -----------------------------
    solved_str = "SOLVED" if result["solved"] else "NOT_SOLVED"
    print(f"Best sequence:    {result['best_sequence']}")
    print(f"Best fitness:     {result['best_fitness']:.8f}  [{fn_label}]")
    print(f"Generations:      {result['n_generations']}")
    print(f"Evaluations:      {result['n_evaluations']}")
    print(f"Time (s):         {result['elapsed_time']:.4f}")
    print(f"Status:           {solved_str}")

    # ---- All-metrics evaluation for benchmark comparison -------------------
    # Compute the three standard metrics for the best sequence found, so that
    # results can be compared with results/benchmark_comparison.csv regardless
    # of which objective was used during optimisation.
    best_seq = result["best_sequence"]
    if best_seq:
        all_ned  = ensemble_defect(best_seq, target)
        all_dist = int(structure_distance(best_seq, target))
        all_prob = boltzmann_probability(best_seq, target)
    else:
        all_ned  = float("inf")
        all_dist = -1
        all_prob = -1.0

    print()
    print(f"METRIC_INSTANCE_ID: {puzzle_id}")
    print(f"METRIC_ALG_LABEL:   {alg_label}")
    print(f"METRIC_NED:         {all_ned:.10f}")
    print(f"METRIC_DIST:        {all_dist}")
    print(f"METRIC_BOLTZMANN:   {all_prob:.10f}")
    print(f"METRIC_SEQ:         {best_seq}")


if __name__ == "__main__":
    main()
