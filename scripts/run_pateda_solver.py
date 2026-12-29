"""
PATEDA EDA Solver Driver for Benchmark Comparison.

Runs selected PATEDA EDAs on the P3 benchmark problems:
- UMDA
- Tree-EDA
- MK-EDA (Markov Network / Kikuchi EDA)
- MN-FDA family (MNFDA, MNFDAG, MNFDAG-R with exact problem interaction matrix R)
- Bayesian EDAs (EBNA_K2, EBNA_BIC, Bounded-BN / JT_EBNA_K2)

Supports:
1. Automated doubling / parameterless scheme (default): runs increasing population
   sizes (20, 40, 80, 160, ...) until success or global eval_limit exhausted,
   mirroring parameterless P3 and Popless-hBOA.
2. Fixed population size (if pop_size is provided).
3. Optional FIHC local search (if use_fihc is True), with every local search
   evaluation charged against the shared evaluation budget.
"""

import time
from typing import Dict, Any, Optional, List, Tuple, Callable
import numpy as np

from scripts.p3_benchmark_problems import P3BenchmarkProblem, get_p3_problem
from pateda.algorithms.discrete import (
    UMDA,
    TreeEDA,
    MKEDA,
    MNFDA,
    MNFDAG,
    MNFDAGR,
    EBNA_K2,
    EBNA_BIC,
    JT_EBNA_K2,
)
from pateda.local_optimization.random_restart_hc import RandomRestartLocalOpt
from pateda.stop_conditions.max_evaluations import BudgetExhausted


class BudgetTrackingEvaluator:
    """
    Evaluation wrapper that tracks total evaluations across populations and local search,
    records fitness progression, enforces eval_limit, and signals success at optimum.
    """

    def __init__(
        self,
        base_eval_fn: Callable[[np.ndarray], np.ndarray],
        eval_limit: int = 100000,
        target_fitness: float = 1.0 - 1e-6,
    ):
        self.base_eval_fn = base_eval_fn
        self.eval_limit = int(eval_limit)
        self.target_fitness = float(target_fitness)

        self.n_evals = 0
        self.evals_to_best = 0
        self.best_fitness = -float("inf")
        self.best_solution: Optional[np.ndarray] = None
        self.reached_target = False
        self.progression: List[Tuple[int, float]] = []

    def __call__(self, x_or_pop: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_or_pop)
        single = arr.ndim == 1
        n_candidates = 1 if single else arr.shape[0]

        if self.n_evals >= self.eval_limit:
            raise BudgetExhausted(self.n_evals)

        # Allow partial evaluation up to remaining budget
        if self.n_evals + n_candidates > self.eval_limit:
            n_eval_now = self.eval_limit - self.n_evals
            if single:
                raise BudgetExhausted(self.n_evals)
            eval_input = arr[:n_eval_now]
        else:
            n_eval_now = n_candidates
            eval_input = arr

        raw_scores = self.base_eval_fn(eval_input)
        scores = np.atleast_1d(raw_scores)

        # Process evaluated candidates
        for i in range(n_eval_now):
            self.n_evals += 1
            f = float(scores[i])
            if f > self.best_fitness:
                self.best_fitness = f
                self.evals_to_best = self.n_evals
                self.best_solution = eval_input[i].copy() if not single else eval_input.copy()
                self.progression.append((self.n_evals, self.best_fitness))

            if f >= self.target_fitness:
                self.reached_target = True

        if n_eval_now < n_candidates:
            # Pad truncated entries and raise budget exhausted
            full_scores = np.full(n_candidates, self.best_fitness, dtype=np.float64)
            full_scores[:n_eval_now] = scores
            raise BudgetExhausted(self.n_evals)

        if self.reached_target:
            raise BudgetExhausted(self.n_evals)

        return scores[0] if single else scores


def create_pateda_eda_instance(
    algo: str,
    problem: P3BenchmarkProblem,
    pop_size: int,
    n_gen: int,
    seed: int,
    evaluator: BudgetTrackingEvaluator,
    use_fihc: bool = False,
    weighting: str = "proportional",
):
    """Instantiate the requested PATEDA EDA algorithm."""
    n_vars = problem.length
    local_opt = None
    if use_fihc:
        # 1 restart, per-solution budget capped to length
        local_opt = RandomRestartLocalOpt(restarts=0, per_solution_budget=n_vars)

    uname = algo.strip().lower()

    if uname == "umda":
        eda = UMDA(
            n_vars=n_vars,
            cardinality=2,
            fitness_func=evaluator,
            pop_size=pop_size,
            n_gen=n_gen,
            random_seed=seed,
        )
    elif uname in ("tree", "tree_eda"):
        eda = TreeEDA(
            n_vars=n_vars,
            cardinality=2,
            fitness_func=evaluator,
            pop_size=pop_size,
            n_gen=n_gen,
            random_seed=seed,
        )
    elif uname in ("mk_eda", "mkeda", "kikuchi"):
        eda = MKEDA(
            n_vars=n_vars,
            cardinality=2,
            fitness_func=evaluator,
            pop_size=pop_size,
            n_gen=n_gen,
            random_seed=seed,
        )
    elif uname == "mnfda":
        eda = MNFDA(
            n_vars=n_vars,
            cardinality=2,
            fitness_func=evaluator,
            pop_size=pop_size,
            n_gen=n_gen,
            max_clique_size=5,
            random_seed=seed,
        )
    elif uname == "mnfdag":
        eda = MNFDAG(
            n_vars=n_vars,
            cardinality=2,
            fitness_func=evaluator,
            pop_size=pop_size,
            n_gen=n_gen,
            max_clique_size=3,
            random_seed=seed,
        )
    elif uname in ("mnfdag_r", "mnfdagr"):
        matrix = problem.interaction_matrix
        if matrix is None:
            matrix = np.ones((n_vars, n_vars), dtype=np.int64)
        eda = MNFDAGR(
            n_vars=n_vars,
            cardinality=2,
            fitness_func=evaluator,
            interaction_matrix=matrix,
            pop_size=pop_size,
            n_gen=n_gen,
            max_clique_size=3,
            random_seed=seed,
        )
    elif uname in ("bounded_bn", "bounded_k2", "jt_ebna_k2"):
        eda = JT_EBNA_K2(
            n_vars=n_vars,
            cardinality=2,
            fitness_func=evaluator,
            pop_size=pop_size,
            n_gen=n_gen,
            k=4,
            random_seed=seed,
        )
    elif uname in ("k2", "ebna_k2"):
        eda = EBNA_K2(
            n_vars=n_vars,
            cardinality=2,
            fitness_func=evaluator,
            pop_size=pop_size,
            n_gen=n_gen,
            random_seed=seed,
        )
    elif uname in ("bic", "ebna_bic"):
        eda = EBNA_BIC(
            n_vars=n_vars,
            cardinality=2,
            fitness_func=evaluator,
            pop_size=pop_size,
            n_gen=n_gen,
            random_seed=seed,
        )
    else:
        raise ValueError(
            f"Unknown PATEDA EDA algorithm '{algo}'. Available: "
            "umda, tree, mk_eda, mnfda, mnfdag, mnfdag_r, bounded_bn, k2, bic"
        )

    if local_opt is not None and hasattr(eda, "_eda") and hasattr(eda._eda, "components"):
        eda._eda.components.local_opt = local_opt

    if hasattr(eda, "set_weighting"):
        eda.set_weighting(weighting)
    elif hasattr(eda, "_eda"):
        eda._eda.selection_weighting = weighting

    return eda


def run_pateda_eda(
    algorithm: str,
    problem: P3BenchmarkProblem,
    seed: int = 1,
    eval_limit: int = 100000,
    pop_size: Optional[int] = None,
    n_gen: int = 50,
    use_fihc: bool = False,
    weighting: str = "proportional",
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Run a PATEDA EDA on a P3 benchmark problem with exact evaluation accounting.

    If pop_size is None, uses the automated doubling / parameterless scheme:
    evaluates populations N in {20, 40, 80, 160, 320, ...} until target is reached
    or eval_limit is exhausted.

    Args:
        algorithm: Algorithm identifier (umda, tree, mk_eda, mnfda, mnfdag, mnfdag_r, bounded_bn, k2, bic)
        problem: P3BenchmarkProblem instance
        seed: Random seed
        eval_limit: Global evaluation budget
        pop_size: Optional fixed population size, or None for doubling schedule
        n_gen: Generations per population
        use_fihc: Whether to apply FIHC local search to sampled solutions
        weighting: Solution weighting for model learning ('proportional', 'uniform', 'boltzmann')
        verbose: Verbosity flag
    """
    tracker = BudgetTrackingEvaluator(
        base_eval_fn=problem.eval_fn,
        eval_limit=eval_limit,
        target_fitness=1.0 - 1e-6,
    )

    start_time = time.perf_counter()
    final_pop = pop_size

    if pop_size is not None:
        # Fixed population size
        final_pop = int(pop_size)
        try:
            eda = create_pateda_eda_instance(
                algo=algorithm,
                problem=problem,
                pop_size=final_pop,
                n_gen=n_gen,
                seed=seed,
                evaluator=tracker,
                use_fihc=use_fihc,
                weighting=weighting,
            )
            eda.run(verbose=verbose)
        except BudgetExhausted:
            pass
    else:
        # Parameterless doubling schedule
        cur_pop = 20
        stage = 0
        while tracker.n_evals < eval_limit and not tracker.reached_target:
            rem_evals = eval_limit - tracker.n_evals
            if rem_evals < cur_pop:
                break
            final_pop = cur_pop
            stage_gen = min(n_gen, rem_evals // cur_pop)
            stage_seed = seed + stage * 1000

            try:
                eda = create_pateda_eda_instance(
                    algo=algorithm,
                    problem=problem,
                    pop_size=cur_pop,
                    n_gen=stage_gen,
                    seed=stage_seed,
                    evaluator=tracker,
                    use_fihc=use_fihc,
                    weighting=weighting,
                )
                eda.run(verbose=verbose)
            except BudgetExhausted:
                break

            if tracker.reached_target:
                break

            cur_pop *= 2
            stage += 1

    elapsed_sec = time.perf_counter() - start_time
    success = bool(tracker.reached_target or tracker.best_fitness >= (1.0 - 1e-6))
    evaluations_used = tracker.evals_to_best if success else tracker.n_evals

    return {
        "solver": algorithm.lower(),
        "problem": problem.name,
        "length": problem.length,
        "seed": seed,
        "eval_limit": eval_limit,
        "evaluations": evaluations_used,
        "evaluations_to_best": tracker.evals_to_best,
        "best_fitness": float(tracker.best_fitness),
        "success": success,
        "elapsed_seconds": float(elapsed_sec),
        "progression": tracker.progression,
        "final_pop_size": final_pop,
        "use_fihc": bool(use_fihc),
        "weighting": weighting,
    }
