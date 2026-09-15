#!/usr/bin/env python3
"""
run_eda_rna_design.py  (src/ variant with shuffled init and partial sampling)
==============================================================================
Variant of ``scripts/run_eda_rna_design.py`` that incorporates two
enhancements:

1. **Shuffled-pair initialisation** – :meth:`EDABase._init_population` already
   processes base pairs in a uniformly random order for each individual, so
   every member of the initial population explores a different assignment
   order.  This variant explicitly activates this behaviour and documents it.

2. **Partial sampling** – instead of sampling all positions from the learned
   probabilistic model at each generation, positions that already form valid
   Watson-Crick base pairs in the current best sequence are *fixed*, and only
   the remaining positions are drawn from the model.  This exploits structural
   knowledge about the RNA design problem: once a correct pair is found it is
   preserved while the search focuses on positions that still need improvement.

Supported algorithms
--------------------
* ``umda``    – Univariate Marginal Distribution Algorithm
* ``tree``    – Tree-EDA (Chow-Liu maximum-spanning-tree model)
* ``tree_r``  – Tree-EDA_r (restricted to RNA-structure interactions)
* ``mk``      – Mk-EDA (k-th-order Markov chain; default k=1)
* ``mn_fda``  – MN-FDA (Markov-network FDA, chi-square detection)
* ``mn_fdag`` – MN-FDAG (Markov-network FDA, G-test detection)

All algorithms support the ``--partial_fraction`` flag.  Set to 0 to
disable partial sampling and reproduce the behaviour of the original script.

Usage
-----
# Design a sequence for a single structure with UMDA and partial sampling:
python src/run_eda_rna_design.py --structure "(((...)))" --algo umda \\
    --partial_fraction 1.0

# Use MN-FDA:
python src/run_eda_rna_design.py --structure "(((...)))" --algo mn_fda \\
    --partial_fraction 1.0

# Use Tree-EDA_r:
python src/run_eda_rna_design.py --structure "(((...)))" --algo tree_r

# Run on benchmark:
python src/run_eda_rna_design.py \\
    --benchmark other_rna_implementations/RNA-Undesign-main/data/eterna100.txt \\
    --n_puzzles 5 --algo tree_r --pop_size 300 --n_select 75 --max_gen 300 \\
    --partial_fraction 1.0

# Specify a random seed for reproducibility:
python src/run_eda_rna_design.py --structure "((((.....))))" --algo mk \\
    --order 2 --seed 42 --partial_fraction 1.0
"""

import argparse
import sys
import os

# Ensure src/ is on the path when running from the project root.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rna_fitness import (
    structure_distance,
    ensemble_defect,
    boltzmann_probability,
    load_benchmark,
)
from umda import UMDA
from tree_eda import TreeEDA
from tree_eda_r import TreeEDAR
from mk_eda import MkEDA
from mn_fda import MNFDA
from mn_fdag import MNFDAG


# ---------------------------------------------------------------------------
# Fitness-function factory
# ---------------------------------------------------------------------------

def get_fitness_fn(metric: str):
    """
    Return a fitness function ``fn(sequence, target) -> float`` for the
    selected metric.  All returned functions are *lower-is-better*.

    Parameters
    ----------
    metric : str
        One of ``"distance"``, ``"ned"``, or ``"probability"``.

    Returns
    -------
    callable
        Fitness function compatible with the EDA ``fitness_fn`` parameter.
    str
        Short label used in progress and result output.
    """
    if metric == "distance":
        return structure_distance, "dist"
    if metric == "ned":
        return ensemble_defect, "ned"
    if metric == "probability":
        # Boltzmann probability is higher-is-better; negate so EDA minimises.
        # A value of 0 corresponds to Boltzmann probability = 1 (perfect).
        def _neg_prob(seq, tgt):
            return 1.0 - boltzmann_probability(seq, tgt)
        return _neg_prob, "1-prob"
    raise ValueError(
        f"Unknown metric '{metric}'. Use 'distance', 'ned', or 'probability'."
    )


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def make_eda(algo: str, target: str, fitness_fn, args: argparse.Namespace):
    """Instantiate the selected EDA with partial sampling support."""
    common = dict(
        target=target,
        fitness_fn=fitness_fn,
        pop_size=args.pop_size,
        n_select=args.n_select,
        max_generations=args.max_gen,
        seed=args.seed,
        verbose=args.verbose,
        partial_fraction=args.partial_fraction,
    )
    if algo == "umda":
        return UMDA(**common)
    if algo == "tree":
        return TreeEDA(**common)
    if algo == "tree_r":
        return TreeEDAR(**common)
    if algo == "mk":
        return MkEDA(order=args.order, **common)
    if algo == "mn_fda":
        return MNFDA(**common)
    if algo == "mn_fdag":
        return MNFDAG(**common)
    raise ValueError(f"Unknown algorithm: {algo}")


def run_on_target(
    target: str,
    algo: str,
    fitness_fn,
    args: argparse.Namespace,
) -> dict:
    """Run the EDA on a single target structure and return the result dict."""
    eda = make_eda(algo, target, fitness_fn, args)
    result = eda.run(track_improvements=True)
    return result


def print_result(
    puzzle_id: str,
    target: str,
    result: dict,
    metric_label: str,
) -> None:
    seq = result["best_sequence"]
    fit = result["best_fitness"]
    gens = result["n_generations"]
    evals = result["n_evaluations"]
    elapsed = result["elapsed_time"]
    solved = "✓" if fit < 1e-9 else "✗"
    print(f"  Puzzle : {puzzle_id or '—'}")
    print(f"  Target : {target}")
    print(f"  Best   : {seq}")
    print(f"  {metric_label:<6} : {fit:.6f}   {solved}")
    print(f"  Gens   : {gens}   Evals: {evals}   Time: {elapsed:.2f}s")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "EDA-based RNA design with shuffled-pair initialisation and "
            "partial sampling."
        )
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--structure", "-s",
        metavar="DOT_BRACKET",
        help="Single target secondary structure in dot-bracket notation.",
    )
    group.add_argument(
        "--benchmark", "-b",
        metavar="FILE",
        help="Path to a benchmark file (one structure per line or eterna format).",
    )
    parser.add_argument(
        "--algo", "-a",
        choices=["umda", "tree", "tree_r", "mk", "mn_fda", "mn_fdag"],
        default="umda",
        help="EDA variant to use (default: umda).",
    )
    parser.add_argument(
        "--metric", "-m",
        choices=["distance", "ned", "probability"],
        default="distance",
        help=(
            "Fitness metric to optimise (default: distance). "
            "'distance' = structure Hamming distance (minimise → 0), "
            "'ned' = normalised ensemble defect (minimise → 0), "
            "'probability' = 1 − Boltzmann probability (minimise → 0)."
        ),
    )
    parser.add_argument(
        "--order",
        type=int,
        default=1,
        help="Markov order for Mk-EDA (default: 1).",
    )
    parser.add_argument(
        "--partial_fraction",
        type=float,
        default=1.0,
        help=(
            "Partial-sampling fraction (default: 1.0). "
            "Positions in valid Watson-Crick base pairs of the best known "
            "sequence are fixed in the sampling template; the rest are "
            "drawn from the model.  Set to 0.0 to disable partial sampling "
            "(equivalent to standard full sampling)."
        ),
    )
    parser.add_argument("--pop_size", type=int, default=200,
                        help="Population size (default: 200).")
    parser.add_argument("--n_select", type=int, default=50,
                        help="Truncation-selection size (default: 50).")
    parser.add_argument("--max_gen", type=int, default=200,
                        help="Maximum generations (default: 200).")
    parser.add_argument("--n_puzzles", type=int, default=None,
                        help="Maximum number of benchmark puzzles to attempt.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility.")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Print per-generation statistics.")
    args = parser.parse_args()

    fitness_fn, metric_label = get_fitness_fn(args.metric)

    print(f"Algorithm        : {args.algo.upper()}")
    print(f"Metric           : {args.metric} (label: {metric_label})")
    print(f"Pop size         : {args.pop_size}   Select: {args.n_select}   Max gens: {args.max_gen}")
    print(f"Partial fraction : {args.partial_fraction}")
    if args.algo == "mk":
        print(f"Mk order         : {args.order}")
    print()

    if args.structure:
        # Single structure mode.
        result = run_on_target(args.structure, args.algo, fitness_fn, args)
        print_result("", args.structure, result, metric_label)
    else:
        # Benchmark mode.
        benchmarks = load_benchmark(args.benchmark)
        if args.n_puzzles is not None:
            benchmarks = benchmarks[: args.n_puzzles]

        n_solved = 0
        for puzzle_id, target in benchmarks:
            print(f"--- Puzzle {puzzle_id} (len={len(target)}) ---")
            result = run_on_target(target, args.algo, fitness_fn, args)
            print_result(puzzle_id, target, result, metric_label)
            if result["best_fitness"] < 1e-9:
                n_solved += 1

        n_total = len(benchmarks)
        print(f"Solved {n_solved}/{n_total} puzzles ({100*n_solved/n_total:.1f}%)")


if __name__ == "__main__":
    main()
