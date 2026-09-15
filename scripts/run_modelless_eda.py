"""
Runner script for Model-Less EDA with Local Optimizer.

Positional arguments interface:
  seed obj_func n_vars pop_size n_gen algorithm alpha truncation

Options:
  --max_evals: Maximum evaluation budget (MaxEvaluations stop condition).
  --local_opt: Local optimizer name (e.g. hill_climbing, discrete_greedy_search,
               discrete_simulated_annealing, variable_neighborhood_search,
               random_restart_hc, substructural_search, contiguous_block_opt,
               budgeted_search).
  --output: Path to output JSON file.
"""

import os
import sys
import json
import argparse
from typing import Callable, Union
import numpy as np

from pateda.algorithms.modelless import ModelLessEDA, get_binary_local_optimizer
from pateda.functions import onemax, deceptive3
from pateda.functions.discrete_binary.toy_functions.trap import create_trap_objective_function
from pateda.functions.discrete_binary.problems.nk_landscape import create_nk_objective_function


def get_objective_func(name: str, n_vars: int) -> Callable:
    """Resolve objective function by string name."""
    name_lower = name.lower().strip()
    if name_lower == "onemax":
        return onemax
    elif name_lower == "deceptive3":
        return deceptive3
    elif name_lower == "trap5":
        return create_trap_objective_function(n_trap=5)
    elif name_lower == "nk":
        return create_nk_objective_function(n_vars=n_vars, k=4, random_seed=42)
    else:
        raise ValueError(f"Unknown objective function: {name}")


def main():
    parser = argparse.ArgumentParser(
        description="Run Model-Less EDA with local optimizer."
    )
    # Standard positional arguments
    parser.add_argument("seed", type=int, help="Random seed")
    parser.add_argument("obj_func", type=str, help="Objective function (onemax, deceptive3, trap5, nk)")
    parser.add_argument("n_vars", type=int, help="Number of variables")
    parser.add_argument("pop_size", type=int, help="Population size")
    parser.add_argument("n_gen", type=int, help="Maximum generations")
    parser.add_argument("algorithm", type=str, nargs="?", default="modelless", help="Algorithm name")
    parser.add_argument("alpha", type=float, nargs="?", default=1.0, help="Smoothing / scaling alpha")
    parser.add_argument("truncation", type=float, nargs="?", default=0.5, help="Truncation selection ratio")

    # Keyword options
    parser.add_argument("--max_evals", type=int, default=10000, help="Max evaluation budget")
    parser.add_argument("--local_opt", type=str, default="hill_climbing", help="Local optimizer name")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file path")

    args = parser.parse_args()

    seed = args.seed
    obj_name = args.obj_func
    n_vars = args.n_vars
    pop_size = args.pop_size
    n_gen = args.n_gen
    truncation = args.truncation
    max_evals = args.max_evals
    opt_name = args.local_opt

    fitness_fn = get_objective_func(obj_name, n_vars)

    print(f"Running ModelLessEDA: seed={seed}, obj={obj_name}, n_vars={n_vars}, "
          f"pop_size={pop_size}, local_opt={opt_name}, max_evals={max_evals}")

    eda = ModelLessEDA(
        n_vars=n_vars,
        fitness_func=fitness_fn,
        cardinality=2,
        pop_size=pop_size,
        n_gen=n_gen,
        max_evaluations=max_evals,
        selection_ratio=truncation,
        local_opt=opt_name,
        random_seed=seed,
    )

    stats, cache = eda.run(verbose=False)

    best_fitness = float(stats.best_fitness_overall)
    evaluations_used = eda.n_evaluations

    result_data = {
        "seed": seed,
        "obj_func": obj_name,
        "n_vars": n_vars,
        "pop_size": pop_size,
        "n_gen": n_gen,
        "max_evals": max_evals,
        "local_opt": opt_name,
        "best_fitness": best_fitness,
        "best_individual": stats.best_individual.tolist() if stats.best_individual is not None else None,
        "evaluations_used": evaluations_used,
        "generations_run": eda.generation,
    }

    print(f"Result: best_fitness={best_fitness:.4f}, evals_used={evaluations_used}, gens={eda.generation}")

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(result_data, f, indent=2)
        print(f"Saved results to: {args.output}")


if __name__ == "__main__":
    main()
