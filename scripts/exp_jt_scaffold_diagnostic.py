"""
Diagnostic experiments for JT-EDA structure learning.

Experiment 1 — Scaffold-Direct vs K2/BIC:
    Build the k-tree scaffold and use ALL scaffold edges as the BN structure
    (no K2/BIC selection), compared to the normal two-stage approach.

Experiment 2 — MI-to-Structure Information Loss:
    On each generation, record: (a) raw MI matrix, (b) k-tree scaffold edges,
    (c) final BN edges after K2/BIC.  Report edge counts, coverage of the true
    interaction structure, and MI mass retained at each stage.

Experiment 3 — Reduced-Penalty Variants:
    Test whether relaxing K2/BIC penalties retains more scaffold edges and
    improves fitness.  Variants:
      - K2 with alpha=0.1 and 0.01 (weaker Dirichlet prior)
      - K2_pen with penalty="aic" (weaker explicit penalty)
      - K2_pen with penalty=0.1 (minimal explicit penalty)
      - AIC instead of BIC

Usage:
    python3 scripts/exp_jt_scaffold_diagnostic.py [problem] [dim] [seed] [pop_size] [n_gen] [k] [weighting]

    Defaults: Trap5 50 1 500 50 4 proportional
"""

import sys
import os
import time
import json

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
from scripts.p3_benchmark_problems import get_p3_problem

from pateda.core.eda import EDA
from pateda.core.components import EDAComponents, LearningMethod
from pateda.seeding.random_init import RandomInit
from pateda.selection.truncation import TruncationSelection
from pateda.replacement.niching import RestrictedTournamentReplacement
from pateda.stop_conditions.max_generations import MaxGenerations
from pateda.learning.bounded_bn import (
    build_mi_ktree, LearnBoundedBN, LearnScaffoldDirect,
)
from pateda.learning.utils.mutual_information import compute_mutual_information_matrix
from pateda.sampling.bayesian_network import SampleBayesianNetwork
from pateda.core.models import BayesianNetworkModel


# ═══════════════════════════════════════════════════════════════════════
# Instrumented learner that records MI/scaffold/BN edges per generation
# ═══════════════════════════════════════════════════════════════════════

class LearnBoundedBNInstrumented(LearningMethod):
    """Same as LearnBoundedBN but records diagnostic info each generation."""

    def __init__(self, method="k2_pen", k=4, max_parents=6, alpha=1.0,
                 **variant_kwargs):
        self.method = method
        self.k = int(k)
        self.max_parents = int(max_parents)
        self.alpha = float(alpha)
        self.variant_kwargs = variant_kwargs
        self.diagnostics = []

    def learn(self, generation, n_vars, cardinality, population, fitness,
              **params):
        from pateda.learning.utils.weights import normalize_probabilities
        from pateda.learning.bounded_bn import bounded_bn_learn

        data = np.asarray(population, dtype=int)
        card = np.asarray(cardinality, dtype=int)
        sw = normalize_probabilities(params.get("p"), data.shape[0])

        mi = np.asarray(
            compute_mutual_information_matrix(data, card, sw), dtype=float)
        ktree, order, candidate_parents = build_mi_ktree(mi, self.k)

        adj, cpds, _, _ = bounded_bn_learn(
            data, card, method=self.method, k=self.k,
            alpha=self.alpha, max_parents=self.max_parents,
            sample_weights=sw, **self.variant_kwargs)

        scaffold_edges = set()
        for i in range(n_vars):
            for j in range(i + 1, n_vars):
                if ktree[i, j] != 0:
                    scaffold_edges.add((i, j))

        bn_edges = set()
        bn_directed = 0
        for i in range(n_vars):
            for j in range(n_vars):
                if adj[i, j] != 0:
                    bn_directed += 1
                    bn_edges.add((min(i, j), max(i, j)))

        mi_total = float(mi.sum()) / 2.0
        mi_on_scaffold = sum(float(mi[i, j]) for i, j in scaffold_edges)
        mi_on_bn = sum(float(mi[i, j]) for i, j in bn_edges)

        diag = {
            "generation": generation,
            "n_scaffold_edges": len(scaffold_edges),
            "n_bn_edges": bn_directed,
            "n_bn_edges_undirected": len(bn_edges),
            "mi_total": round(mi_total, 6),
            "mi_on_scaffold": round(mi_on_scaffold, 6),
            "mi_on_bn": round(mi_on_bn, 6),
            "mi_frac_scaffold": round(mi_on_scaffold / mi_total, 4) if mi_total > 0 else 0,
            "mi_frac_bn": round(mi_on_bn / mi_total, 4) if mi_total > 0 else 0,
            "edges_retained_frac": round(len(bn_edges) / len(scaffold_edges), 4) if scaffold_edges else 0,
        }
        self.diagnostics.append(diag)

        return BayesianNetworkModel(
            structure=adj, parameters=cpds,
            metadata={
                "generation": generation,
                "model_type": "BoundedBN",
                "method": self.method,
                "treewidth_bound": self.k,
                "order": order,
                "ktree": ktree,
            })


# ═══════════════════════════════════════════════════════════════════════
# True interaction structure for known problems
# ═══════════════════════════════════════════════════════════════════════

def true_interaction_edges(problem_name, dim):
    """Return set of (i,j) pairs with i<j that are truly interacting."""
    name = problem_name.strip().lower()
    edges = set()
    if name in ("trap5", "deceptivetrap", "trap"):
        trap_size = 5
        for block_start in range(0, dim, trap_size):
            block = list(range(block_start, min(block_start + trap_size, dim)))
            for a in range(len(block)):
                for b in range(a + 1, len(block)):
                    edges.add((block[a], block[b]))
    elif name in ("deceptive3", "dec3"):
        trap_size = 3
        for block_start in range(0, dim, trap_size):
            block = list(range(block_start, min(block_start + trap_size, dim)))
            for a in range(len(block)):
                for b in range(a + 1, len(block)):
                    edges.add((block[a], block[b]))
    elif name in ("steptrap7", "deceptivesteptrap", "steptrap"):
        trap_size = 7
        for block_start in range(0, dim, trap_size):
            block = list(range(block_start, min(block_start + trap_size, dim)))
            for a in range(len(block)):
                for b in range(a + 1, len(block)):
                    edges.add((block[a], block[b]))
    elif name in ("hiff",):
        for level in range(1, int(np.log2(dim)) + 1):
            block_size = 2 ** level
            for block_start in range(0, dim, block_size):
                block = list(range(block_start, block_start + block_size))
                for a in range(len(block)):
                    for b in range(a + 1, len(block)):
                        edges.add((block[a], block[b]))
    else:
        return None
    return edges


def coverage_metrics(true_edges, detected_edges):
    """Precision, recall, F1 of detected edges vs true interaction."""
    if true_edges is None:
        return None
    tp = len(true_edges & detected_edges)
    fp = len(detected_edges - true_edges)
    fn = len(true_edges - detected_edges)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4)}


# ═══════════════════════════════════════════════════════════════════════
# EDA builder
# ═══════════════════════════════════════════════════════════════════════

class _SimpleProblem:
    """Lightweight wrapper matching P3BenchmarkProblem interface."""
    def __init__(self, name, length, eval_fn):
        self.name = name
        self.length = length
        self.eval_fn = eval_fn


def _get_problem(name, dim, seed):
    """Get a problem instance, extending p3_benchmark_problems with Deceptive3."""
    uname = name.strip().lower()
    if uname in ("deceptive3", "dec3"):
        from pateda.functions.discrete_binary.toy_functions.deceptive import deceptive3
        return _SimpleProblem("Deceptive3", dim, deceptive3)
    return get_p3_problem(name, length=dim, seed=seed)


def build_eda(learner, n_vars, fitness_func, pop_size, n_gen, seed,
              weighting="proportional"):
    card = np.full(n_vars, 2, dtype=int)
    sampler = SampleBayesianNetwork(n_samples=pop_size)
    components = EDAComponents(
        seeding=RandomInit(),
        selection=TruncationSelection(ratio=0.5),
        learning=learner,
        sampling=sampler,
        stop_condition=MaxGenerations(n_gen),
        replacement=RestrictedTournamentReplacement(window_size=20),
    )
    return EDA(pop_size, n_vars, fitness_func, card, components,
               random_seed=seed, selection_weighting=weighting)


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    problem_name = sys.argv[1] if len(sys.argv) > 1 else "Trap5"
    dim = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    pop_size = int(sys.argv[4]) if len(sys.argv) > 4 else 500
    n_gen = int(sys.argv[5]) if len(sys.argv) > 5 else 50
    k = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    weighting = sys.argv[7] if len(sys.argv) > 7 else "proportional"

    out_dir = os.path.join(_ROOT, "results", "jt_scaffold_diagnostic")
    os.makedirs(out_dir, exist_ok=True)

    prob = _get_problem(problem_name, dim, seed)
    true_edges = true_interaction_edges(problem_name, dim)

    print(f"=== JT Scaffold Diagnostic ===")
    print(f"  Problem:    {problem_name} (n={dim})")
    print(f"  Seed:       {seed}")
    print(f"  Pop size:   {pop_size}, Generations: {n_gen}, k: {k}")
    print(f"  Weighting:  {weighting}")
    if true_edges is not None:
        print(f"  True interaction edges: {len(true_edges)}")
    print()

    methods = {
        "scaffold_direct": LearnScaffoldDirect(k=k, alpha=1.0),
        "jt_k2":           LearnBoundedBNInstrumented(method="k2_pen", k=k, alpha=1.0),
        "jt_bic":          LearnBoundedBNInstrumented(method="bic", k=k, alpha=1.0),
        "jt_k2_alpha01":   LearnBoundedBNInstrumented(method="k2", k=k, alpha=0.1),
        "jt_k2_alpha001":  LearnBoundedBNInstrumented(method="k2", k=k, alpha=0.01),
        "jt_k2pen_aic":    LearnBoundedBNInstrumented(method="k2_pen", k=k, alpha=1.0,
                                                       penalty="aic"),
        "jt_k2pen_low":    LearnBoundedBNInstrumented(method="k2_pen", k=k, alpha=1.0,
                                                       penalty=0.1),
        "jt_aic":          LearnBoundedBNInstrumented(method="aic", k=k, alpha=0.0),
    }

    results = {}

    for method_name, learner in methods.items():
        print(f"--- Running {method_name} ---")
        eda = build_eda(learner, dim, prob.eval_fn, pop_size, n_gen, seed,
                        weighting=weighting)

        t0 = time.perf_counter()
        stats, _cache = eda.run()
        elapsed = time.perf_counter() - t0

        results[method_name] = {
            "best_fitness": float(stats.best_fitness_overall),
            "generation_found": int(stats.generation_found),
            "elapsed_seconds": round(elapsed, 3),
            "best_per_gen": [float(x) for x in stats.best_fitness],
            "mean_per_gen": [float(x) for x in stats.mean_fitness],
        }
        print(f"  Best: {stats.best_fitness_overall:.6f} "
              f"(gen {stats.generation_found}), {elapsed:.1f}s")

    # ───────────────────────────────────────────────────────────────
    # Summary tables
    # ───────────────────────────────────────────────────────────────

    all_method_names = list(methods.keys())
    instrumented_names = [n for n in all_method_names if n != "scaffold_direct"]

    print(f"\n{'='*80}")
    print(f"Summary: All Variants — k={k}, weighting={weighting}")
    print(f"{'='*80}")
    print(f"{'Method':<20} {'Best':>10} {'Gen Found':>10} {'Time(s)':>10} "
          f"{'Edges Ret%':>11} {'MI Ret%':>8}")
    print("-" * 80)
    for name in all_method_names:
        r = results[name]
        learner = methods[name]
        edge_pct = mi_pct = ""
        if hasattr(learner, "diagnostics") and learner.diagnostics:
            avg_ret = np.mean([d["edges_retained_frac"] for d in learner.diagnostics])
            avg_mi = np.mean([d["mi_frac_bn"] for d in learner.diagnostics])
            edge_pct = f"{avg_ret*100:10.1f}%"
            mi_pct = f"{avg_mi*100:7.1f}%"
        print(f"{name:<20} {r['best_fitness']:10.6f} {r['generation_found']:10d} "
              f"{r['elapsed_seconds']:10.1f} {edge_pct:>11} {mi_pct:>8}")

    # ───────────────────────────────────────────────────────────────
    # Experiment 2: Per-generation diagnostics (K2/BIC only)
    # ───────────────────────────────────────────────────────────────

    print(f"\n{'='*80}")
    print("MI-to-Structure Information Loss (per generation, selected methods)")
    print(f"{'='*80}")

    for method_name in ["jt_k2", "jt_bic"]:
        learner = methods[method_name]
        if not hasattr(learner, "diagnostics") or not learner.diagnostics:
            continue

        diags = learner.diagnostics
        print(f"\n--- {method_name} ---")
        print(f"{'Gen':>4} {'Scaffold':>9} {'BN edges':>9} {'Retained%':>10} "
              f"{'MI_scaff%':>10} {'MI_BN%':>10}")
        print("-" * 58)

        indices = sorted(set(
            list(range(min(5, len(diags)))) +
            list(range(0, len(diags), 10)) +
            [len(diags) - 1]
        ))
        for i in indices:
            d = diags[i]
            print(f"{d['generation']:4d} {d['n_scaffold_edges']:9d} "
                  f"{d['n_bn_edges']:9d} "
                  f"{d['edges_retained_frac']*100:9.1f}% "
                  f"{d['mi_frac_scaffold']*100:9.1f}% "
                  f"{d['mi_frac_bn']*100:9.1f}%")

        avg_retained = np.mean([d["edges_retained_frac"] for d in diags])
        avg_mi_scaff = np.mean([d["mi_frac_scaffold"] for d in diags])
        avg_mi_bn = np.mean([d["mi_frac_bn"] for d in diags])
        print(f"{'AVG':>4} {'':>9} {'':>9} "
              f"{avg_retained*100:9.1f}% {avg_mi_scaff*100:9.1f}% "
              f"{avg_mi_bn*100:9.1f}%")

    # ───────────────────────────────────────────────────────────────
    # Coverage of true interaction structure (from last-generation diagnostics)
    # ───────────────────────────────────────────────────────────────

    if true_edges is not None:
        print(f"\n{'='*80}")
        print(f"Coverage of True Interactions (last gen, k={k}, weighting={weighting})")
        print(f"{'='*80}")
        print(f"  True edges: {len(true_edges)}")

        for method_name in instrumented_names:
            learner = methods[method_name]
            if not hasattr(learner, "diagnostics") or not learner.diagnostics:
                continue
            last = learner.diagnostics[-1]
            n_bn = last["n_bn_edges_undirected"]
            n_scaff = last["n_scaffold_edges"]
            ret = last["edges_retained_frac"]
            print(f"  {method_name:<20} scaffold={n_scaff}, BN={n_bn}, "
                  f"retained={ret*100:.1f}%")

    # ───────────────────────────────────────────────────────────────
    # Save full results
    # ───────────────────────────────────────────────────────────────

    output = {
        "problem": problem_name, "dim": dim, "seed": seed,
        "pop_size": pop_size, "n_gen": n_gen, "k": k,
        "weighting": weighting,
        "results": {},
    }
    for name, r in results.items():
        output["results"][name] = {
            "best_fitness": r["best_fitness"],
            "generation_found": r["generation_found"],
            "elapsed_seconds": r["elapsed_seconds"],
        }

    for method_name in instrumented_names:
        learner = methods[method_name]
        if hasattr(learner, "diagnostics"):
            output["results"][method_name]["diagnostics"] = learner.diagnostics

    out_path = os.path.join(
        out_dir,
        f"diagnostic_{problem_name}_d{dim}_s{seed}_k{k}_w{weighting}.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nFull results saved to: {out_path}")


if __name__ == "__main__":
    main()
