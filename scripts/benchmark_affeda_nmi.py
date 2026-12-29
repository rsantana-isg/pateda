"""
Compare AffEDA-Sparse (raw MI) vs AffEDA-Sparse-NMI on Trap5 and Ising.

Measures wall-clock time, best fitness, and factorisation structure across
multiple seeds for statistical comparison.

Usage:
    python3 scripts/benchmark_affeda_nmi.py [n_seeds] [pop_size] [n_gen]
    defaults: n_seeds=10  pop_size=200  n_gen=30
"""

import os
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, os.pardir, "src"))

from pateda.functions.discrete_binary.toy_functions.trap import create_trap_objective_function
from pateda.functions.discrete_binary.problems.ising import load_ising, eval_ising
from pateda.selection.weighting import compute_selection_probabilities
from pateda.sampling.fda import SampleFDA
from pateda.learning.affinity import LearnAffinityFactorization
from pateda.learning.affinity_sparse import (
    LearnAffinitySparse,
    LearnAffinitySparseNMI,
)
from pateda.learning.affinity import _fast_clique_tables
from pateda.learning.utils.weights import count_weights_from_p


def run_eda(learner, n_vars, pop_size, n_gen, fitness_func, seed,
            selection_ratio=0.5):
    rng = np.random.default_rng(seed)
    card = 2 * np.ones(n_vars, dtype=int)
    sampler = SampleFDA(n_samples=pop_size)

    pop = rng.integers(0, 2, size=(pop_size, n_vars))
    fit = fitness_func(pop).ravel()
    best = float(np.max(fit))
    learn_times = []

    for g in range(n_gen):
        n_sel = max(2, int(pop_size * selection_ratio))
        order = np.argsort(-fit)
        sel = pop[order[:n_sel]]
        selfit = fit[order[:n_sel]]
        p = compute_selection_probabilities(
            selfit.reshape(-1, 1), mode="proportional", beta=1.0)

        t0 = time.perf_counter()
        model = learner.learn(g, n_vars, card, sel, selfit, p=p)
        learn_times.append(time.perf_counter() - t0)

        new_pop = sampler.sample(n_vars, model, card, rng=rng)
        new_fit = fitness_func(new_pop).ravel()
        all_pop = np.vstack([pop, new_pop])
        all_fit = np.concatenate([fit, new_fit])
        keep = np.argsort(-all_fit)[:pop_size]
        pop = all_pop[keep]
        fit = all_fit[keep]
        best = max(best, float(np.max(fit)))

    n_cliques = model.metadata.get("n_cliques", 0)
    max_sz = int(np.max(model.structure[:, 1])) if model.structure.shape[0] > 0 else 0
    n_sig = model.metadata.get("n_significant_edges", -1)
    pref = model.metadata.get("preference", 0.0)

    return {
        "best": best,
        "avg_learn_ms": np.mean(learn_times) * 1000,
        "total_s": sum(learn_times),
        "n_cliques": n_cliques,
        "max_sz": max_sz,
        "n_sig": n_sig,
        "pref": pref,
    }


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    pop_size = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    n_gen = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    seeds = list(range(42, 42 + n_seeds))

    print(f"AffEDA-Sparse vs AffEDA-Sparse-NMI Comparison")
    print(f"Seeds: {n_seeds}   Pop: {pop_size}   Gens: {n_gen}")
    print("=" * 95)

    problems = {}

    for n_vars in [50, 100, 250]:
        trap_func = create_trap_objective_function(n_trap=5)
        def trap_eval(pop, _f=trap_func):
            return _f(pop) if pop.ndim > 1 else np.array([_f(pop)])
        problems[f"Trap5_n{n_vars}"] = (n_vars, trap_eval)

    for n_ising in [64, 100]:
        try:
            lattice, inter = load_ising(n_ising, 1)
            def ising_eval(pop, _l=lattice, _i=inter):
                if pop.ndim == 1:
                    return np.array([eval_ising(pop, _l, _i)])
                return np.array([eval_ising(pop[j], _l, _i) for j in range(pop.shape[0])])
            problems[f"Ising_n{n_ising}"] = (n_ising, ising_eval)
        except FileNotFoundError:
            pass

    algorithms = {
        "AffEDA": lambda mcs: LearnAffinityFactorization(max_clique_size=mcs, alpha=1.0),
        "Sparse(MI)": lambda mcs: LearnAffinitySparse(
            max_clique_size=mcs, alpha=1.0, threshold=0.05, correction="fdr_bh"),
        "Sparse(NMI)": lambda mcs: LearnAffinitySparseNMI(
            max_clique_size=mcs, alpha=1.0, threshold=0.05, correction="fdr_bh"),
    }

    mcs = 5

    for prob_name, (n_vars, fitness_func) in problems.items():
        print(f"\n{'='*95}")
        print(f"  Problem: {prob_name}  (n_vars={n_vars})")
        print(f"{'='*95}")

        all_results = {alg: [] for alg in algorithms}

        for seed in seeds:
            for alg_name, make_learner in algorithms.items():
                np.random.seed(seed)
                learner = make_learner(mcs)
                r = run_eda(learner, n_vars, pop_size, n_gen, fitness_func, seed)
                all_results[alg_name].append(r)

        # Print per-seed detail
        print(f"\n  {'Seed':>6} | ", end="")
        for alg_name in algorithms:
            print(f" {alg_name:>14s}", end="")
        print()
        print(f"  {'-'*6}-+-", end="")
        for _ in algorithms:
            print(f"-{'-'*14}", end="")
        print()
        for i, seed in enumerate(seeds):
            print(f"  {seed:6d} | ", end="")
            for alg_name in algorithms:
                print(f" {all_results[alg_name][i]['best']:14.1f}", end="")
            print()

        # Print summary statistics
        print(f"\n  {'Statistic':20s} |", end="")
        for alg_name in algorithms:
            print(f" {alg_name:>14s}", end="")
        print()
        print(f"  {'-'*20}-+", end="")
        for _ in algorithms:
            print(f"-{'-'*14}", end="")
        print()

        for stat_name, key, fmt in [
            ("Best fitness (avg)", "best", ".2f"),
            ("Best fitness (std)", "best", ".2f"),
            ("Learn time/gen (ms)", "avg_learn_ms", ".1f"),
            ("Cliques (last gen)", "n_cliques", ".0f"),
            ("Max clique size", "max_sz", ".0f"),
            ("Signif. edges", "n_sig", ".0f"),
            ("Preference", "pref", ".4f"),
        ]:
            print(f"  {stat_name:20s} |", end="")
            for alg_name in algorithms:
                vals = [r[key] for r in all_results[alg_name]]
                if "std" in stat_name:
                    v = np.std(vals)
                else:
                    v = np.mean(vals)
                print(f" {v:{'>14'+fmt}}", end="")
            print()

        # Wilcoxon signed-rank test (Sparse MI vs NMI)
        from scipy.stats import wilcoxon
        mi_bests = [r["best"] for r in all_results["Sparse(MI)"]]
        nmi_bests = [r["best"] for r in all_results["Sparse(NMI)"]]
        diff = np.array(nmi_bests) - np.array(mi_bests)
        if np.any(diff != 0):
            stat, pval = wilcoxon(mi_bests, nmi_bests)
            print(f"\n  Wilcoxon (MI vs NMI fitness): p={pval:.4f}, "
                  f"NMI wins {sum(d > 0 for d in diff)}/{n_seeds}, "
                  f"MI wins {sum(d < 0 for d in diff)}/{n_seeds}, "
                  f"ties {sum(d == 0 for d in diff)}/{n_seeds}")
        else:
            print(f"\n  All seeds tied between MI and NMI.")

    print(f"\n{'='*95}")
    print("Benchmark complete.")


if __name__ == "__main__":
    main()
