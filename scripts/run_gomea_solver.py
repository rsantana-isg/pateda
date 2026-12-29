"""
GOMEA Solver Driver for Discrete Optimization Benchmarks.

Interfaces with the C++/Cython DiscreteGOMEA implementation from ``external_code/GOMEA-dev``.
Wraps P3/PATEDA benchmark problems as ``gomea.fitness.BBOFitnessFunctionDiscrete``
and runs GOMEA with various Linkage Model configurations:
  - gom_univ: Univariate Linkage Model (FOS = singletons)
  - gom_bmp : Block Marginal Product Model (disjoint blocks of size k)
  - gom_lt  : Linkage Tree with Mutual Information (standard LT-GOMEA)
  - gom_flt : Filtered Linkage Tree with Normalized MI (GOMEAbest)
  - gom_slt : Static Linkage Tree (precomputed from problem interaction graph)

Supports both parameterless Interleaved Multistart Scheme (IMS) and fixed population sizes.
"""

import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np

# Ensure root is in sys.path
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import gomea
from scripts.p3_benchmark_problems import P3BenchmarkProblem, get_p3_problem


class GOMEABBOProblem(gomea.fitness.BBOFitnessFunctionDiscrete):
    """
    Adapter exposing a P3BenchmarkProblem (or callable) as a GOMEA Discrete BBO fitness function.
    """

    def __new__(cls, prob: Union[P3BenchmarkProblem, Callable], length: int, value_to_reach: float = 1.0):
        instance = super().__new__(cls, length, value_to_reach=value_to_reach)
        instance.prob = prob
        instance._length = length
        instance._interaction_matrix = (
            prob.interaction_matrix if isinstance(prob, P3BenchmarkProblem) else None
        )
        return instance

    def objective_function(self, objective_index: int, variables: List[int]) -> float:
        """Evaluate discrete candidate solution."""
        arr = np.asarray(variables, dtype=np.int8).reshape(1, -1)
        return float(self.prob(arr)[0])

    def similarity_measure(self, var_a: int, var_b: int) -> float:
        """
        Pairwise variable similarity for StaticLinkageTree.
        Uses interaction matrix if available, otherwise inverse genotype distance.
        """
        if var_a == var_b:
            return 1.0
        if self._interaction_matrix is not None:
            val = float(self._interaction_matrix[var_a, var_b])
            if val > 0:
                return 1.0 + val
        # Genotype distance fallback (tight linkage)
        return 1.0 / (1.0 + abs(var_a - var_b))


GOMEA_ALGORITHM_MAP = {
    "gom_univ": "univariate",
    "gomea_univ": "univariate",
    "univariate": "univariate",
    "gom_bmp": "bmp",
    "gomea_bmp": "bmp",
    "bmp": "bmp",
    "gom_lt": "linkage_tree",
    "gomea_lt": "linkage_tree",
    "linkage_tree": "linkage_tree",
    "lt_gomea": "linkage_tree",
    "gom_flt": "filtered_lt",
    "gomea_flt": "filtered_lt",
    "filtered_lt": "filtered_lt",
    "gom_slt": "static_lt",
    "gomea_slt": "static_lt",
    "static_lt": "static_lt",
}


def build_linkage_model(
    model_type: str,
    length: int,
    problem_name: Optional[str] = None,
    block_size: Optional[int] = None,
) -> gomea.linkage.LinkageModel:
    """Instantiate the specified GOMEA LinkageModel."""
    m_type = model_type.lower()
    canonical = GOMEA_ALGORITHM_MAP.get(m_type, m_type)

    if canonical == "univariate":
        return gomea.linkage.Univariate()

    elif canonical == "bmp":
        if block_size is None:
            p_lower = (problem_name or "").lower()
            if "step" in p_lower:
                block_size = 7
            elif "trap" in p_lower:
                block_size = 5
            else:
                block_size = 5
        return gomea.linkage.BlockMarginalProduct(block_size=int(block_size))

    elif canonical == "linkage_tree":
        # Standard LT-GOMEA: Mutual Information, unfiltered
        return gomea.linkage.LinkageTree(similarity_measure="MI", filtered=False)

    elif canonical == "filtered_lt":
        # Filtered Linkage Tree with Normalized Mutual Information (GOMEAbest)
        return gomea.linkage.LinkageTree(similarity_measure="NMI", filtered=True)

    elif canonical == "static_lt":
        # Static Linkage Tree based on problem interaction graph / distance
        return gomea.linkage.StaticLinkageTree()

    else:
        raise ValueError(
            f"Unknown GOMEA linkage model '{model_type}'. "
            f"Supported: {list(GOMEA_ALGORITHM_MAP.keys())}"
        )


def run_gomea_solver(
    problem: Union[str, P3BenchmarkProblem],
    length: int,
    solver: str = "gom_lt",
    seed: int = 1,
    eval_limit: int = 100000,
    pop_size: Optional[Union[int, str]] = None,
    block_size: Optional[int] = None,
    base_population_size: int = 2,
    ims_subgeneration_factor: int = 4,
    max_number_of_populations: int = 25,
    gene_invariant: bool = False,
    time_limit_sec: float = -1.0,
) -> Dict[str, Any]:
    """
    Run GOMEA on a benchmark problem instance.

    Parameters:
        problem     : Problem name (e.g. 'Trap5', 'HIFF', 'Ising') or P3BenchmarkProblem instance.
        length      : Number of binary variables (dimension).
        solver      : GOMEA variant (gom_univ, gom_bmp, gom_lt, gom_flt, gom_slt).
        seed        : Random seed.
        eval_limit  : Maximum function evaluations budget.
        pop_size    : Fixed population size integer, or None/'auto' for parameterless IMS.
        block_size  : Block size for BlockMarginalProduct (defaults to problem trap size).
        base_population_size     : IMS base population size (default: 2).
        ims_subgeneration_factor : IMS subgeneration multiplier (default: 4).
        max_number_of_populations: IMS maximum concurrent populations (default: 25).
        gene_invariant           : Enable gene-invariant optimal mixing (default: False).
        time_limit_sec           : Maximum wall-clock runtime in seconds (-1 for no limit).

    Returns:
        Result dictionary with evaluations, best_fitness, success, elapsed_seconds, progression.
    """
    if isinstance(problem, str):
        prob_obj = get_p3_problem(name=problem, length=length, seed=seed)
        problem_name = problem
    else:
        prob_obj = problem
        problem_name = prob_obj.name

    solver_lower = solver.strip().lower()
    canonical_solver = GOMEA_ALGORITHM_MAP.get(solver_lower, solver_lower)

    linkage_model = build_linkage_model(
        model_type=canonical_solver,
        length=length,
        problem_name=problem_name,
        block_size=block_size,
    )

    f_gom = GOMEABBOProblem(prob=prob_obj, length=length, value_to_reach=1.0)

    # Determine population management mode
    use_ims = (pop_size is None or str(pop_size).lower() in ("auto", "none", "", "-1"))
    if use_ims:
        n_pops = max_number_of_populations
        base_pop = base_population_size
    else:
        n_pops = 1
        base_pop = int(pop_size)

    dgom = gomea.DiscreteGOMEA(
        fitness=f_gom,
        linkage_model=linkage_model,
        random_seed=seed,
        max_number_of_populations=n_pops,
        IMS_subgeneration_factor=ims_subgeneration_factor,
        base_population_size=base_pop,
        max_number_of_evaluations=eval_limit,
        max_number_of_seconds=time_limit_sec,
        gene_invariant=gene_invariant,
        generational_statistics=True,
    )

    t0 = time.perf_counter()
    output_stats = dgom.run()
    elapsed_sec = time.perf_counter() - t0

    final_stats = output_stats.getFinalStatistics()

    # Parse generational progression
    evals_history = output_stats["evaluations"] if "evaluations" in output_stats.generational_metrics else []
    best_obj_history = output_stats["best_obj_val"] if "best_obj_val" in output_stats.generational_metrics else []

    progression: List[Tuple[int, float]] = []
    best_fitness = 0.0
    evals_to_best = 0
    evals_total = 0

    for ev, fit in zip(evals_history, best_obj_history):
        ev_int = int(round(ev))
        fit_flt = float(fit)
        progression.append((ev_int, fit_flt))
        if fit_flt > best_fitness:
            best_fitness = fit_flt
            evals_to_best = ev_int
        evals_total = ev_int

    # Fallback to final_stats if progression empty
    if not progression:
        best_fitness = float(final_stats.get("best_obj_val", 0.0))
        evals_total = int(round(final_stats.get("evaluations", 0.0)))
        evals_to_best = evals_total

    success = bool(best_fitness >= (1.0 - 1e-6))
    evaluations_used = evals_to_best if success else evals_total

    return {
        "solver": solver_lower,
        "problem": problem_name,
        "length": length,
        "seed": seed,
        "eval_limit": eval_limit,
        "evaluations": evaluations_used,
        "evaluations_to_best": evals_to_best,
        "best_fitness": best_fitness,
        "success": success,
        "elapsed_seconds": float(elapsed_sec),
        "progression": progression,
        "final_pop_size": base_pop if not use_ims else "ims",
        "scheme": "ims" if use_ims else "single_population",
    }
