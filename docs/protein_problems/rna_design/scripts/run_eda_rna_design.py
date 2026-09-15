#!/usr/bin/env python3
"""
run_eda_rna_design.py
=====================
Demonstrate the use of Estimation of Distribution Algorithms (EDAs) for the
RNA inverse-folding (design) problem.

Given a target secondary structure in dot-bracket notation the script searches
for an RNA sequence whose minimum-free-energy (MFE) structure matches the
target.  Three EDA variants are supported:

  * umda   – Univariate Marginal Distribution Algorithm
  * tree   – Tree-EDA (Chow-Liu maximum-spanning-tree model)
  * mk     – Mk-EDA (k-th-order Markov chain; default k=1)

Three fitness metrics are supported via ``--metric``:

  * distance     – Hamming distance between MFE structure and target (default)
  * ned          – Normalised ensemble defect
  * probability  – 1 − Boltzmann probability of the target structure

Usage
-----
# Design a sequence for a single structure:
python scripts/run_eda_rna_design.py --structure "(((...)))" --algo umda

# Use the ensemble-defect metric:
python scripts/run_eda_rna_design.py --structure "(((...)))" --algo umda --metric ned

# Run on the first N structures of a benchmark file:
python scripts/run_eda_rna_design.py \\
    --benchmark other_rna_implementations/RNA-Undesign-main/data/eterna100.txt \\
    --n_puzzles 5 --algo tree --pop_size 300 --n_select 75 --max_gen 300

# Specify a random seed for reproducibility:
python scripts/run_eda_rna_design.py --structure "((((.....))))" --algo mk --order 2 --seed 42
"""

import argparse
import sys
import os

# Ensure src/ is on the path when running from the project root.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rna_fitness import (
    structure_distance,
    ensemble_defect,
    boltzmann_probability,
    load_benchmark,
)
from umda import UMDA
from tree_eda import TreeEDA
from mk_eda import MkEDA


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
    """Instantiate the selected EDA."""
    common = dict(
        target=target,
        fitness_fn=fitness_fn,
        pop_size=args.pop_size,
        n_select=args.n_select,
        max_generations=args.max_gen,
        seed=args.seed,
        verbose=args.verbose,
    )
    if algo == "umda":
        return UMDA(**common)
    if algo == "tree":
        return TreeEDA(**common)
    if algo == "mk":
        return MkEDA(order=args.order, **common)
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
        description="EDA-based RNA design."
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
        choices=["umda", "tree", "mk"],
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

    print(f"Algorithm : {args.algo.upper()}")
    print(f"Metric    : {args.metric} (label: {metric_label})")
    print(f"Pop size  : {args.pop_size}   Select: {args.n_select}   Max gens: {args.max_gen}")
    if args.algo == "mk":
        print(f"Mk order  : {args.order}")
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
