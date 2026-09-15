#!/usr/bin/env python3
"""
discrete_EDA_RNA_design.py
==========================
Evaluate Estimation of Distribution Algorithms (EDAs) for RNA inverse-folding
(design) on instances from the Eterna benchmark.

This script follows the structure of external/pateda/examples/discrete_EDA_RW.py
and is designed for cluster job submission via the accompanying SLURM scripts.
It accepts positional command-line arguments and writes all output to stdout
(redirect to a .dat file via the SLURM wrapper script).

Only EDA variants with full support for multivalue discrete problems are
included.  RNA sequences use a 4-letter alphabet {A, C, G, U}, so the
per-position cardinality is 4 — algorithms that assume binary variables are
excluded.

Usage
-----
python3 scripts/discrete_EDA_RNA_design.py \\
    <seed> <obj_func_type> <instance_name> <pop_size> <n_gen> \\
    <alg> <alpha> <truncation_ratio> [benchmark_file]

Positional arguments
--------------------
seed             int   – Random seed for reproducibility.
obj_func_type    str   – Objective function: 'distance', 'ned', or 'probability'.
instance_name    int   – 1-based index of the Eterna puzzle (1-100).
pop_size         int   – Population size.
n_gen            int   – Maximum number of generations.
alg              str   – EDA algorithm (see SUPPORTED_ALGORITHMS below).
alpha            float – Per-position mutation probability (0 = no mutation).
truncation_ratio float – Fraction of population kept by truncation selection.
benchmark_file   str   – (optional) Path to benchmark file; defaults to the
                         Eterna-100 file bundled with the repository.

Supported algorithms (all with full multivalue / non-binary support)
--------------------------------------------------------------------
Standard algorithms (structure learned purely from sampled population):
  UMDA       – Univariate Marginal Distribution Algorithm
  TreeEDA    – Tree-structured EDA (Chow-Liu maximum-spanning-tree model)
  EBNA       – Estimation of Bayesian Network Algorithm (general DAG, BIC/K2)
  MN-FDA     – Markov Network Factorized Distribution Algorithm (undirected)
  MN-FDAG    – MN-FDA with G-test of independence (alternative stat. test)
  MK-EDA1    – Markov-chain EDA, order k=1 (bigram model)
  MK-EDA2    – Markov-chain EDA, order k=2 (trigram model)
  MK-EDA3    – Markov-chain EDA, order k=3 (4-gram model)

Problem-knowledge-restricted algorithms (_r variants):
  TreeEDA_r  – Tree-EDA with Chow-Liu tree restricted to RNA structural
               interactions (base pairs + sequential neighbours).
               Uses find_matrix_interactions_RNA_design() to pre-compute
               the allowed-edge mask from the target structure.
  MN-FDA_r   – MN-FDA with Markov-network adjacency set directly from the
               RNA interaction matrix (no chi-square test on population).
  MN-FDAG_r  – MN-FDAG variant with same RNA-structure-derived adjacency
               (replaces the G-test with domain-knowledge graph).

Mutation
--------
The ``alpha`` parameter controls a *random-reset* mutation operator applied
after sampling but before fitness evaluation.  For each position in each
candidate sequence, with probability ``alpha`` the current nucleotide is
replaced by a uniformly random *different* nucleotide from {A, C, G, U}.

This operator is the standard non-binary generalisation of bit-flip mutation
and is appropriate for the 4-letter RNA alphabet.  See
external/pateda/mutation/ for the reference bit-flip and frequency-balance
implementations; the random-reset function in this script follows the same
interface.
"""

from __future__ import annotations

import os
import sys
import random
import time

import numpy as np

# ---------------------------------------------------------------------------
# Path setup: make src/ and external/pateda programs importable regardless
# of CWD.  pateda is accessed directly as a directory of programs, never as
# an installed package.  A meta-path finder is registered so that any
# internal "from pateda.X import ..." call inside pateda's own files is
# silently redirected to the already-loaded direct module "X", keeping class
# identity consistent (important for isinstance checks in samplers/learners).
# Package __init__.py files inside pateda are skipped entirely — they are
# re-export shims only and would otherwise trigger unwanted cascade imports.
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
    """Load a pateda.X module by importing its direct counterpart X."""

    def __init__(self, fullname):
        self._fullname = fullname

    def create_module(self, spec):
        return None  # use default object creation

    def exec_module(self, module):
        if self._fullname == "pateda":
            module.__path__ = [_PATEDA_DIR]
            module.__package__ = "pateda"
            sys.modules["pateda"] = module
            return
        direct = self._fullname[len("pateda."):]
        real = _importlib.import_module(direct)
        # Replace the alias entry with the real module object so that both
        # 'pateda.X' and 'X' point to the identical object in sys.modules;
        # this keeps isinstance checks consistent across the codebase.
        sys.modules[self._fullname] = real


class _PatedaRedirectFinder(_importlib_abc.MetaPathFinder):
    """Redirect every 'pateda.*' import to the matching direct module.

    pateda is never treated as a package.  For 'pateda.a.b.c' the real
    file 'a/b/c.py' is imported directly and registered under both names
    so isinstance checks remain consistent.  Sub-package __init__.py files
    are skipped — they are pure re-export shims.
    """

    def find_spec(self, fullname, path, target=None):
        if fullname == "pateda" or fullname.startswith("pateda."):
            # Determine is_package by checking whether the target path is a
            # directory (package) or a .py file (leaf module).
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

# ---------------------------------------------------------------------------
# Default benchmark path (Eterna-100, bundled with the repository)
# ---------------------------------------------------------------------------
DEFAULT_BENCHMARK = os.path.join(
    _ROOT,
    "other_rna_implementations",
    "RNA-Undesign-main",
    "data",
    "eterna100.txt",
)

# ---------------------------------------------------------------------------
# Algorithms with full multivalue support for the 4-letter RNA alphabet
# ---------------------------------------------------------------------------
# Standard: structure discovered purely from population statistics.
_STANDARD_ALGORITHMS = [
    "UMDA",
    "TreeEDA",
    "EBNA",
    "MN-FDA",
    "MN-FDAG",
    "MK-EDA1",
    "MK-EDA2",
    "MK-EDA3",
]

# Restricted (_r): structure seeded from RNA target via interaction matrix.
_RESTRICTED_ALGORITHMS = [
    "TreeEDA_r",
    "MN-FDA_r",
    "MN-FDAG_r",
]

SUPPORTED_ALGORITHMS = _STANDARD_ALGORITHMS + _RESTRICTED_ALGORITHMS

# ---------------------------------------------------------------------------
# patEDA programs (imported directly from external/pateda/, not as a package)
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

    # Restricted learners and the RNA interaction-matrix extractor.
    from learning.interaction_learning import find_matrix_interactions_RNA_design
    from learning.tree_r import LearnTreeModelR
    from learning.mnfda_r import LearnMNFDAR
    from learning.mnfdag_r import LearnMNFDAGR

    PATEDA_AVAILABLE = True
except ImportError as _pateda_err:  # noqa: F841
    PATEDA_AVAILABLE = False

# ---------------------------------------------------------------------------
# RNA fitness functions (src/rna_fitness.py)
# ---------------------------------------------------------------------------
from rna_fitness import (
    load_benchmark,
    structure_distance,
    ensemble_defect,
    boltzmann_probability,
)


# ===========================================================================
# Mutation – random-reset for multivalue discrete problems
# ===========================================================================

def random_reset_mutation(
    pop_int: np.ndarray,
    alpha: float,
    n_alleles: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply random-reset (uniform) mutation to an integer-encoded population.

    For each position in each individual, with probability ``alpha`` the
    current allele index is replaced by a uniformly random *different* allele.
    This is the multivalue generalisation of binary bit-flip mutation and is
    appropriate for the 4-letter RNA alphabet.

    Unlike binary bit-flip (which simply inverts 0↔1), random-reset draws a
    new allele uniformly from the remaining n_alleles-1 options.  This avoids
    the trivial cancellation that would occur if the same allele were re-drawn.
    The implementation follows the convention documented in
    ``external/pateda/mutation/`` for non-binary variables.

    Parameters
    ----------
    pop_int : np.ndarray, shape (pop_size, n_vars)
        Integer-encoded population (allele indices 0 … n_alleles-1).
    alpha : float
        Per-position mutation probability.  0 means no mutation.
    n_alleles : int
        Alphabet size (4 for RNA: A=0, C=1, G=2, U=3).
    rng : np.random.Generator
        NumPy random generator for reproducibility.

    Returns
    -------
    np.ndarray, shape (pop_size, n_vars)
        Mutated population (copy; original is not modified).
    """
    pop = pop_int.copy()
    if alpha <= 0.0:
        return pop

    # Boolean mask of positions to mutate.
    mask = rng.random(pop.shape) < alpha
    n_mut = int(mask.sum())
    if n_mut == 0:
        return pop

    # Choose a random offset in [1, n_alleles-1] so the new allele differs
    # from the current one, then wrap around with modulo.
    current = pop[mask]
    offsets = rng.integers(1, n_alleles, size=n_mut)
    pop[mask] = (current + offsets) % n_alleles
    return pop


# ===========================================================================
# Objective (fitness) functions
# ===========================================================================

def get_fitness_fn(obj_func_type: str):
    """Return ``(fitness_fn, label, optimal_fitness)`` for the objective.

    All returned functions have the signature
    ``fitness_fn(sequence: str, target: str) -> float`` and are
    *lower-is-better* (the EDA minimises the returned value).

    Parameters
    ----------
    obj_func_type : str
        One of ``'distance'``, ``'ned'``, or ``'probability'``.

    Returns
    -------
    callable, str, float
        Fitness function, short label, known optimal value (0.0 for all three).
    """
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
# Benchmark loading
# ===========================================================================

def load_instance(instance_name: str, benchmark_file: str):
    """Load a single RNA design instance from the Eterna benchmark.

    Parameters
    ----------
    instance_name : str
        1-based integer index into the benchmark file (e.g. ``'1'`` … ``'100'``).
        If the value contains only dot-bracket characters it is interpreted
        directly as the target structure string.
    benchmark_file : str
        Path to the benchmark file.

    Returns
    -------
    tuple[str, str]
        ``(puzzle_id, target_structure)``
    """
    # Allow passing the structure directly (for quick tests).
    if all(c in ".()[]{}|<>" for c in str(instance_name)):
        return str(instance_name), str(instance_name)

    idx = int(instance_name) - 1  # convert to 0-based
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
# patEDA model helpers
# ===========================================================================

def _init_uniform_model(n_vars: int, n_alleles: int) -> tuple:
    """Build a uniform FactorizedModel (UMDA-style) as the initial model.

    Returns
    -------
    tuple[FactorizedModel, np.ndarray]
        ``(model, cardinality)`` ready to pass to a patEDA sampler.
    """
    # Each clique contains a single variable (fully factorised / independent).
    cliques = np.zeros((n_vars, 3), dtype=int)
    cliques[:, 0] = 0                  # no shared (overlapping) variables
    cliques[:, 1] = 1                  # one new variable per clique
    cliques[:, 2] = np.arange(n_vars)  # variable index
    tables = [np.full(n_alleles, 1.0 / n_alleles) for _ in range(n_vars)]
    cardinality = np.full(n_vars, n_alleles, dtype=int)

    model = FactorizedModel(
        structure=cliques,
        parameters=tables,
        metadata={"model_type": "uniform_init"},
    )
    return model, cardinality


def _get_learner_sampler(
    alg: str,
    pop_size: int,
    laplace_alpha: float = 0.5,
    target: str | None = None,
):
    """Return ``(learner, sampler)`` for the requested EDA algorithm.

    All returned (learner, sampler) pairs fully support multivalue variables
    with cardinality > 2, as required for the 4-letter RNA alphabet.

    For the restricted algorithms (``*_r`` variants), the ``target`` RNA
    structure must be supplied.  The interaction matrix is derived via
    ``find_matrix_interactions_RNA_design(target)`` and used to constrain
    the graph structure that the learner builds.

    Parameters
    ----------
    alg : str
        Algorithm name from ``SUPPORTED_ALGORITHMS``.
    pop_size : int
        Population size used to configure the sampler.
    laplace_alpha : float
        Laplace (pseudo-count) smoothing parameter for the learner.
    target : str or None
        Target RNA structure in dot-bracket notation.  Required for
        ``TreeEDA_r``, ``MN-FDA_r``, and ``MN-FDAG_r``; ignored otherwise.

    Returns
    -------
    tuple[learner, sampler]
        Compatible (pateda learner, pateda sampler) pair.

    Raises
    ------
    ValueError
        If ``alg`` is a restricted variant and ``target`` is None, or if
        ``alg`` is not in ``SUPPORTED_ALGORITHMS``.
    """
    # ------------------------------------------------------------------ #
    # Standard algorithms: structure derived from population statistics   #
    # ------------------------------------------------------------------ #

    if alg == "UMDA":
        # Univariate marginals – per-position categorical distributions.
        # Full multivalue support: learns P(x_i = k) for k in {0,…,3}.
        return LearnUMDA(alpha=laplace_alpha), SampleFDA(n_samples=pop_size)

    if alg == "TreeEDA":
        # Chow-Liu maximum-spanning-tree: bivariate dependencies.
        # Full multivalue support: conditional tables P(x_i=k | parent=j).
        return LearnTreeModel(alpha=laplace_alpha), SampleFDA(n_samples=pop_size)

    if alg == "EBNA":
        # Estimation of Bayesian Network Algorithm: general DAG structure.
        # Full multivalue support via categorical CPDs at each node.
        return (
            LearnEBNA(alpha=laplace_alpha),
            SampleBayesianNetwork(n_samples=pop_size),
        )

    if alg == "MN-FDA":
        # Markov Network FDA: undirected graphical model, Gibbs sampling.
        # Full multivalue support via clique potential tables.
        return LearnMNFDA(), SampleGibbs(n_samples=pop_size)

    if alg == "MN-FDAG":
        # MN-FDA with G-test of independence (directed potentials).
        # Full multivalue support; Gibbs sampling is invariant to edge direction.
        return LearnMNFDAG(), SampleGibbs(n_samples=pop_size)

    if alg == "MK-EDA1":
        # First-order (bigram) Markov-chain EDA, position-specific tables.
        # Full multivalue support: P(x_i | x_{i-1}) for k in {0,…,3}.
        return (
            LearnMarkovChain(k=1, alpha=laplace_alpha),
            SampleFDA(n_samples=pop_size),
        )

    if alg == "MK-EDA2":
        # Second-order (trigram) Markov-chain EDA.
        return (
            LearnMarkovChain(k=2, alpha=laplace_alpha),
            SampleFDA(n_samples=pop_size),
        )

    if alg == "MK-EDA3":
        # Third-order (4-gram) Markov-chain EDA.
        return (
            LearnMarkovChain(k=3, alpha=laplace_alpha),
            SampleFDA(n_samples=pop_size),
        )

    # ------------------------------------------------------------------ #
    # Restricted algorithms: structure seeded from RNA interaction matrix #
    # ------------------------------------------------------------------ #

    if alg in _RESTRICTED_ALGORITHMS:
        if target is None:
            raise ValueError(
                f"Algorithm '{alg}' requires the target RNA structure to be "
                "supplied (target argument must not be None)."
            )

        # Derive the interaction matrix from the RNA target structure.
        # This is done once per instance and passed to the learner so that
        # every generation's model update is guided by the same prior graph.
        interaction_matrix = find_matrix_interactions_RNA_design(target)

        if alg == "TreeEDA_r":
            # Restricted Chow-Liu tree: only base-pair and sequential-neighbour
            # edges are eligible for the maximum-spanning-tree algorithm.
            # The MI matrix is masked by the RNA interaction matrix before the
            # spanning tree is built (see LearnTreeModelR.learn()).
            return (
                LearnTreeModelR(
                    interaction_matrix=interaction_matrix,
                    alpha=laplace_alpha,
                ),
                SampleFDA(n_samples=pop_size),
            )

        if alg == "MN-FDA_r":
            # Restricted MN-FDA: the Markov-network adjacency is taken directly
            # from the RNA interaction matrix instead of being discovered via
            # chi-square testing of the sampled population.
            return (
                LearnMNFDAR(interaction_matrix=interaction_matrix),
                SampleFDA(n_samples=pop_size),
            )

        if alg == "MN-FDAG_r":
            # Restricted MN-FDAG: same RNA-structure-derived adjacency, labelled
            # as the FDAG variant for experimental-design consistency.
            return (
                LearnMNFDAGR(interaction_matrix=interaction_matrix),
                SampleFDA(n_samples=pop_size),
            )

    raise ValueError(
        f"Unknown algorithm '{alg}'. "
        f"Choose from: {SUPPORTED_ALGORITHMS}"
    )


# ===========================================================================
# EDA optimisation loop
# ===========================================================================

def run_eda(
    target: str,
    fitness_fn,
    pop_size: int,
    n_gen: int,
    alg: str,
    alpha: float,
    truncation_ratio: float,
    seed: int,
    laplace_alpha: float = 0.5,
) -> dict:
    """Run the selected EDA with random-reset mutation for RNA design.

    The loop follows the structure of discrete_EDA_RW.py:
    for each generation:
      1. Sample population from current probabilistic model.
      2. Apply random-reset mutation (multivalue-appropriate operator).
      3. Evaluate fitness for each candidate sequence.
      4. Select the best individuals by truncation.
      5. Re-learn the probabilistic model from selected individuals.
      6. Track the best solution found so far.

    For the restricted algorithms (``TreeEDA_r``, ``MN-FDA_r``,
    ``MN-FDAG_r``), the interaction matrix is derived from ``target`` once
    at the start and then held fixed throughout all generations; only the
    probability tables are updated each generation.

    Parameters
    ----------
    target : str
        Target RNA secondary structure in dot-bracket notation.
    fitness_fn : callable
        ``fitness_fn(sequence, target) -> float`` – lower is better.
    pop_size : int
        Population size per generation.
    n_gen : int
        Maximum number of generations.
    alg : str
        EDA algorithm (must be in ``SUPPORTED_ALGORITHMS``).
    alpha : float
        Per-position mutation probability applied after sampling.
    truncation_ratio : float
        Fraction of population used to update the model (e.g. 0.1 = top 10%).
    seed : int
        Random seed for full reproducibility.
    laplace_alpha : float
        Laplace smoothing pseudo-count for the learner.

    Returns
    -------
    dict
        Keys: best_sequence, best_fitness, n_generations, n_evaluations,
        elapsed_time, solved (bool).
    """
    n_vars = len(target)
    n_select = max(2, int(pop_size * truncation_ratio))

    # Seed all random sources.
    rng = np.random.default_rng(seed)
    random.seed(seed)
    np.random.seed(seed)

    # Build initial uniform model and (learner, sampler) pair.
    # For restricted variants, target is forwarded so that the learner can
    # pre-compute the RNA interaction matrix at construction time.
    model, cardinality = _init_uniform_model(n_vars, N_ALLELES)
    learner, sampler = _get_learner_sampler(
        alg, pop_size, laplace_alpha, target=target
    )

    best_fitness = float("inf")
    best_sequence: str | None = None
    n_evaluations = 0
    start_time = time.time()
    gen = 0

    for gen in range(1, n_gen + 1):

        # --- 1. Sample population (integer-encoded) --------------------------
        pop_int = sampler.sample(n_vars, model, cardinality, rng=rng)

        # --- 2. Random-reset mutation (multivalue, non-binary) ---------------
        #   alpha=0 → no mutation (model sampling only)
        if alpha > 0.0:
            pop_int = random_reset_mutation(pop_int, alpha, N_ALLELES, rng)

        # --- 3. Decode to RNA strings and evaluate ---------------------------
        population = [
            "".join(RNA_ALPHABET[v] for v in row) for row in pop_int
        ]
        fitnesses = [fitness_fn(seq, target) for seq in population]
        n_evaluations += pop_size

        # --- 4. Track global best --------------------------------------------
        gen_best_idx = int(np.argmin(fitnesses))
        gen_best_fit = fitnesses[gen_best_idx]
        if gen_best_fit < best_fitness:
            print(f"[Gen    {gen} ] New best = {gen_best_fit}")

            best_fitness = gen_best_fit
            best_sequence = population[gen_best_idx]

        # --- 5. Truncation selection -----------------------------------------
        ranked_pairs = sorted(zip(fitnesses, range(pop_size)), key=lambda t: t[0])
        selected_idx = [idx for _, idx in ranked_pairs[:n_select]]
        selected_int = pop_int[selected_idx]

        # --- 6. Update probabilistic model -----------------------------------
        fitness_dummy = np.zeros((n_select, 1))
        model = learner.learn(
            gen, n_vars, cardinality, selected_int, fitness_dummy
        )

        # Early stopping: optimal solution found.
        if best_fitness == 0.0:
            break

    elapsed = time.time() - start_time
    return {
        "best_sequence": best_sequence,
        "best_fitness": best_fitness,
        "n_generations": gen,
        "n_evaluations": n_evaluations,
        "elapsed_time": elapsed,
        "solved": best_fitness == 0.0,
    }


# ===========================================================================
# Entry point
# ===========================================================================

def main() -> None:
    """Parse positional arguments, run the EDA, and print results."""
    if len(sys.argv) < 9:
        print(
            "Usage: discrete_EDA_RNA_design.py "
            "seed obj_func_type instance_name pop_size n_gen "
            "alg alpha truncation_ratio [benchmark_file]"
        )
        print(f"Supported algorithms: {SUPPORTED_ALGORITHMS}")
        sys.exit(1)

    if not PATEDA_AVAILABLE:
        print(
            "ERROR: The pateda programs are not available.  "
            "Initialise the submodule with:\n"
            "  git submodule update --init --recursive"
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
    benchmark_file   = sys.argv[9] if len(sys.argv) > 9 else DEFAULT_BENCHMARK

    benchmark_file = 'other_rna_implementations/RNA-Undesign-main/data/eterna100.txt'
    # ---- Validate algorithm -------------------------------------------------
    if alg not in SUPPORTED_ALGORITHMS:
        print(
            f"ERROR: Unknown algorithm '{alg}'.  "
            f"Choose from: {SUPPORTED_ALGORITHMS}"
        )
        sys.exit(1)

    # ---- Load RNA design instance from Eterna benchmark --------------------
    puzzle_id, target = load_instance(instance_name, benchmark_file)
    n_vars = len(target)

    # ---- Fitness function --------------------------------------------------
    fitness_fn, fn_label, optimal_fitness = get_fitness_fn(obj_func_type)

    # ---- Print run parameters (matches the patEDA discrete_EDA_RW style) ---
    print(f"Seed:             {myseed}")
    print(f"RNA Obj. Func:     {obj_func_type}")
    print(f"Instance:         {instance_name}")
    print(f"Variables:        {n_vars}")
    print(f"Optimal Fitness:  {optimal_fitness}")
    print(f"Population Size:  {pop_size}")
    print(f"Generations:      {n_gen}")
    print(f"Algorithm:        {alg}")
    print(f"Alpha (mutation): {alpha}")
    print(f"Truncation:       {truncation_ratio}")
    print()
    print(f"Puzzle ID:        {puzzle_id}")
    print(f"Target structure: {target}")

    # For restricted variants, show the number of interactions pre-loaded
    # from the RNA target so the user can verify the interaction matrix.
    if alg in _RESTRICTED_ALGORITHMS:
        int_matrix = find_matrix_interactions_RNA_design(target)
        n_pairs = int(int_matrix.sum() // 2)
        print(f"Interactions (_r): {n_pairs}  (base pairs + sequence neighbours)")
    print()

    # ---- Run EDA -----------------------------------------------------------
    result = run_eda(
        target=target,
        fitness_fn=fitness_fn,
        pop_size=pop_size,
        n_gen=n_gen,
        alg=alg,
        alpha=alpha,
        truncation_ratio=truncation_ratio,
        seed=myseed,
    )

    # ---- Print results (parseable .dat format) -----------------------------
    solved_str = "SOLVED" if result["solved"] else "NOT_SOLVED"
    print(f"Best sequence:    {result['best_sequence']}")
    print(f"Best fitness:     {result['best_fitness']:.8f}  [{fn_label}]")
    print(f"Generations:      {result['n_generations']}")
    print(f"Evaluations:      {result['n_evaluations']}")
    print(f"Time (s):         {result['elapsed_time']:.4f}")
    print(f"Status:           {solved_str}")


if __name__ == "__main__":
    main()
