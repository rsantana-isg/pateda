#!/usr/bin/env python3
"""
scripts/test_reduced_eda_rna_design.py
======================================
Test script for the new RNA design EDAs that use the reduced variable
representation (coupled variables for base pairs and mismatches).

This script tests the reduced-representation EDAs on small RNA design
instances and compares the results with the standard (full) representation
EDAs to illustrate the reduction in search-space cardinality.

Usage
-----
python3 scripts/test_reduced_eda_rna_design.py

Optional arguments
------------------
--seed INT          Random seed (default: 42)
--pop_size INT      Population size (default: 50)
--n_select INT      Number of selected individuals (default: 10)
--max_gen INT       Maximum number of generations (default: 50)
--target STR        Dot-bracket target structure (default: small hairpin)
--metric STR        Fitness metric: distance|ned|probability (default: distance)
--mismatch          Enable mismatch coupling (default: True)
--no-mismatch       Disable mismatch coupling
--trimismatch       Enable trimismatch coupling (default: True)
--no-trimismatch    Disable trimismatch coupling
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.join(_SCRIPT_DIR, "..")
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "external", "pateda"))

import numpy as np

from rna_representation import build_reduced_representation, representation_summary
from rna_fitness import structure_distance, evaluate
from rna_fitness_reduced import evaluate_reduced, make_reduced_evaluator

from umda_rna_representation import UMDAReduced
from tree_eda_rna_representation import TreeEDAReduced
from mk_eda_rna_representation import MkEDAReduced

# Standard EDAs (full representation) for comparison.
from umda import UMDA
from tree_eda import TreeEDA
from mk_eda import MkEDA


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fitness_fn_for_metric(metric: str):
    """Return a fitness function compatible with the EDA base class."""
    def fn(seq: str, target: str) -> float:
        return evaluate(seq, target, metric=metric)
    fn.__name__ = f"evaluate_{metric}"
    return fn


def _print_section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print("=" * 60)


def _run_and_report(eda_name: str, eda, metric: str) -> dict:
    start = time.time()
    result = eda.run()
    elapsed = time.time() - start
    print(
        f"  {eda_name:20s}  best={result['best_fitness']:.4f}  "
        f"gen={result['n_generations']:3d}  "
        f"evals={result['n_evaluations']:5d}  "
        f"time={elapsed:.2f}s  "
        f"seq={result['best_sequence']}"
    )
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args: argparse.Namespace) -> None:
    target = args.target
    metric = args.metric
    seed = args.seed
    pop_size = args.pop_size
    n_select = args.n_select
    max_gen = args.max_gen
    mismatch = args.mismatch
    trimismatch = args.trimismatch

    fitness_fn = _fitness_fn_for_metric(metric)

    # ------------------------------------------------------------------
    # 1. Show the reduced representation
    # ------------------------------------------------------------------
    _print_section("Reduced Representation Analysis")
    print(f"  Target:        {target}")
    print(f"  Length (n):    {len(target)}")
    print(f"  Metric:        {metric}")
    print(f"  Mismatch:      {mismatch}")
    print(f"  Trimismatch:   {trimismatch}")

    rep = build_reduced_representation(target, mismatch=mismatch, trimismatch=trimismatch)
    summary = representation_summary(rep)
    print()
    print(f"  Reduced variables (m):  {summary['n_vars']}")
    print(f"    Pair variables:        {summary['n_pair']}  (cardinality 6 each)")
    print(f"    Mismatch variables:    {summary['n_mismatch']}  (cardinality 16 each)")
    print(f"    Trimismatch variables: {summary['n_trimismatch']}  (cardinality 64 each)")
    print(f"    Unpaired variables:    {summary['n_unpaired']}  (cardinality 4 each)")

    original_search_space = 4 ** len(target)
    reduced_search_space = 1
    for c in summary["cardinality"]:
        reduced_search_space *= c
    print()
    print(f"  Original search space:  4^{len(target)} = {original_search_space:.2e}")
    print(f"  Reduced search space:   {'×'.join(str(c) for c in summary['cardinality'][:5])}... "
          f"= {reduced_search_space:.2e}")
    reduction = original_search_space / reduced_search_space
    print(f"  Search space reduction: {reduction:.1f}x")

    print()
    print("  Variable groups:")
    for i, g in enumerate(rep):
        print(f"    [{i:3d}] {g.kind:12s}  positions={g.positions}  cardinality={g.cardinality}")

    # ------------------------------------------------------------------
    # 2. Run reduced-representation EDAs
    # ------------------------------------------------------------------
    _print_section(f"Reduced-Representation EDAs (metric={metric})")
    print(f"  pop_size={pop_size}, n_select={n_select}, max_gen={max_gen}, seed={seed}")
    print()
    print(f"  {'Algorithm':20s}  {'Best':>8}  {'Gen':>5}  {'Evals':>6}  {'Time':>6}  Best sequence")
    print("  " + "-" * 75)

    reduced_edas = [
        ("UMDA-Reduced",
         UMDAReduced(target=target, fitness_fn=fitness_fn,
                     pop_size=pop_size, n_select=n_select,
                     max_generations=max_gen, mismatch=mismatch,
                     trimismatch=trimismatch, seed=seed)),
        ("TreeEDA-Reduced",
         TreeEDAReduced(target=target, fitness_fn=fitness_fn,
                        pop_size=pop_size, n_select=n_select,
                        max_generations=max_gen, mismatch=mismatch,
                        trimismatch=trimismatch, seed=seed)),
        ("MkEDA1-Reduced",
         MkEDAReduced(target=target, fitness_fn=fitness_fn, order=1,
                      pop_size=pop_size, n_select=n_select,
                      max_generations=max_gen, mismatch=mismatch,
                      trimismatch=trimismatch, seed=seed)),
    ]

    for name, eda in reduced_edas:
        _run_and_report(name, eda, metric)

    # ------------------------------------------------------------------
    # 3. Run standard EDAs for comparison
    # ------------------------------------------------------------------
    _print_section(f"Standard EDAs (metric={metric}) – for comparison")
    print(f"  pop_size={pop_size}, n_select={n_select}, max_gen={max_gen}, seed={seed}")
    print()
    print(f"  {'Algorithm':20s}  {'Best':>8}  {'Gen':>5}  {'Evals':>6}  {'Time':>6}  Best sequence")
    print("  " + "-" * 75)

    standard_edas = [
        ("UMDA",
         UMDA(target=target, fitness_fn=fitness_fn,
              pop_size=pop_size, n_select=n_select,
              max_generations=max_gen, seed=seed)),
        ("TreeEDA",
         TreeEDA(target=target, fitness_fn=fitness_fn,
                 pop_size=pop_size, n_select=n_select,
                 max_generations=max_gen, seed=seed)),
        ("MkEDA1",
         MkEDA(target=target, fitness_fn=fitness_fn, order=1,
               pop_size=pop_size, n_select=n_select,
               max_generations=max_gen, seed=seed)),
    ]

    for name, eda in standard_edas:
        _run_and_report(name, eda, metric)

    # ------------------------------------------------------------------
    # 4. Direct evaluation from reduced vector
    # ------------------------------------------------------------------
    _print_section("Direct Evaluation from Reduced Vector")
    print("  Testing make_reduced_evaluator:")
    evaluator = make_reduced_evaluator(fitness_fn, rep)
    # Build a "good" seed vector: all-CG pairs, all-A unpaired.
    seed_vec = [0] * len(rep)
    score = evaluator(seed_vec, target)
    print(f"  All-zero reduced vector → decoded → score ({metric}): {score}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test reduced-variable EDAs for RNA design."
    )
    parser.add_argument(
        "--target",
        default="(((...)))",
        help="Target dot-bracket structure (default: '(((...)))')",
    )
    parser.add_argument(
        "--metric",
        default="distance",
        choices=["distance", "ned", "probability"],
        help="Fitness metric (default: distance)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pop_size", type=int, default=50)
    parser.add_argument("--n_select", type=int, default=10)
    parser.add_argument("--max_gen", type=int, default=50)
    parser.add_argument(
        "--mismatch",
        dest="mismatch",
        action="store_true",
        default=True,
        help="Enable mismatch coupling (default)",
    )
    parser.add_argument(
        "--no-mismatch",
        dest="mismatch",
        action="store_false",
        help="Disable mismatch coupling",
    )
    parser.add_argument(
        "--trimismatch",
        dest="trimismatch",
        action="store_true",
        default=True,
        help="Enable trimismatch coupling (default)",
    )
    parser.add_argument(
        "--no-trimismatch",
        dest="trimismatch",
        action="store_false",
        help="Disable trimismatch coupling",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
