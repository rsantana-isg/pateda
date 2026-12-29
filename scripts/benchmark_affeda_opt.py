"""
Benchmark AffEDA optimisations on Trap5 and Ising Model.

Compares the original AffEDA, AffEDA-Sparse, and the fully optimised AffEDAOpt.
Measures:
  - Wall-clock time per generation (total + per-component breakdown)
  - Best fitness achieved
  - Number of cliques / max clique size discovered

Also runs ablation: each optimisation toggled individually to measure its
isolated impact.

Usage:
    python3 scripts/benchmark_affeda_opt.py [seed] [pop_size] [n_gen]
    defaults: seed=42  pop_size=200  n_gen=20
"""

import os
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, os.pardir, "src"))

from pateda.functions.discrete_binary.toy_functions.trap import create_trap_objective_function
from pateda.functions.discrete_binary.problems.ising import (
    create_ising_objective_function, load_ising
)
from pateda.selection.weighting import compute_selection_probabilities
from pateda.sampling.fda import SampleFDA
from pateda.learning.affinity import (
    LearnAffinityFactorization,
    LearnAffinityFactorizationOpt,
    _fast_clique_tables,
)
from pateda.learning.affinity_sparse import LearnAffinitySparse
from pateda.learning.utils.mnfda_fast import compute_mi_matrix_fast
from pateda.learning.utils.weights import count_weights_from_p
from pateda.core.models import FactorizedModel


def run_eda_manual(learner, n_vars, pop_size, n_gen, fitness_func, seed,
                   selection_ratio=0.5):
    """Run an EDA loop manually, timing each component per generation."""
    rng = np.random.default_rng(seed)
    card = 2 * np.ones(n_vars, dtype=int)
    sampler = SampleFDA(n_samples=pop_size)

    pop = rng.integers(0, 2, size=(pop_size, n_vars))
    fit = fitness_func(pop).ravel()

    gen_times = []
    best_fitness_history = []
    best_overall = np.max(fit)
    n_cliques_last = 0
    max_size_last = 0
    delta_last = 0

    for g in range(n_gen):
        t_gen_start = time.perf_counter()

        # Selection
        n_sel = max(2, int(pop_size * selection_ratio))
        order = np.argsort(-fit)
        sel = pop[order[:n_sel]]
        selfit = fit[order[:n_sel]]
        p = compute_selection_probabilities(
            selfit.reshape(-1, 1), mode="proportional", beta=1.0)

        # Learning
        t_learn_start = time.perf_counter()
        model = learner.learn(g, n_vars, card, sel, selfit, p=p)
        t_learn = time.perf_counter() - t_learn_start

        # Sampling
        t_sample_start = time.perf_counter()
        new_pop = sampler.sample(n_vars, model, card, rng=rng)
        t_sample = time.perf_counter() - t_sample_start

        new_fit = fitness_func(new_pop).ravel()

        # Elitist replacement
        all_pop = np.vstack([pop, new_pop])
        all_fit = np.concatenate([fit, new_fit])
        keep = np.argsort(-all_fit)[:pop_size]
        pop = all_pop[keep]
        fit = all_fit[keep]

        best_overall = max(best_overall, np.max(fit))
        t_gen = time.perf_counter() - t_gen_start

        n_cliques_last = model.metadata.get("n_cliques", 0)
        delta_last = model.metadata.get("max_clique_size", 0)
        cliques = model.structure
        max_size_last = int(np.max(cliques[:, 1])) if cliques.shape[0] > 0 else 0

        gen_times.append({
            "gen": g,
            "total": t_gen,
            "learn": t_learn,
            "sample": t_sample,
            "best_fitness": best_overall,
        })
        best_fitness_history.append(best_overall)

    return {
        "gen_times": gen_times,
        "best_fitness": best_overall,
        "n_cliques": n_cliques_last,
        "max_size": max_size_last,
        "delta": delta_last,
        "avg_learn_time": np.mean([g["learn"] for g in gen_times]),
        "avg_total_time": np.mean([g["total"] for g in gen_times]),
        "total_time": sum(g["total"] for g in gen_times),
    }


def build_learner_configs(max_clique_size=5):
    """Build a dict of learner name -> (learner_instance, description)."""
    configs = {}

    # 1. Original AffEDA (baseline)
    configs["AffEDA"] = (
        LearnAffinityFactorization(max_clique_size=max_clique_size, alpha=1.0),
        "Baseline (sklearn AP, no CC, no PI, fixed delta)")

    # 2. AffEDA-Sparse (already implemented — the one we skip from new opts)
    configs["AffEDA-Sparse"] = (
        LearnAffinitySparse(max_clique_size=max_clique_size, alpha=1.0,
                            threshold=0.05, correction="fdr_bh"),
        "Significance-gated MI (G-test + FDR)")

    # 3. Full AffEDAOpt (all optimisations)
    configs["AffEDA-Opt"] = (
        LearnAffinityFactorizationOpt(
            max_clique_size=0, alpha=1.0, pi_max_iter=3,
            use_numpy_ap=True, damping_escalation=True, mi_cache_tol=0.0),
        "All opts: CC + PI + adaptive δ + damping esc + numpy AP")

    # --- Ablation: one optimisation at a time ---

    # 4. Only connected components
    configs["Opt:CC-only"] = (
        LearnAffinityFactorizationOpt(
            max_clique_size=max_clique_size, alpha=1.0, pi_max_iter=0,
            use_numpy_ap=False, damping_escalation=False),
        "Only connected-component pre-processing")

    # 5. Only partitioning improvement
    configs["Opt:PI-only"] = (
        LearnAffinityFactorizationOpt(
            max_clique_size=max_clique_size, alpha=1.0, pi_max_iter=3,
            use_numpy_ap=False, damping_escalation=False, cc_threshold=0.0),
        "Only partitioning improvement (Alg 3)")

    # 6. Only adaptive delta
    configs["Opt:AdaptDelta"] = (
        LearnAffinityFactorizationOpt(
            max_clique_size=0, alpha=1.0, pi_max_iter=0,
            use_numpy_ap=False, damping_escalation=False, cc_threshold=0.0),
        "Only adaptive δ = floor(log_r(N))")

    # 7. Only damping escalation
    configs["Opt:DampEsc"] = (
        LearnAffinityFactorizationOpt(
            max_clique_size=max_clique_size, alpha=1.0, pi_max_iter=0,
            use_numpy_ap=False, damping_escalation=True, cc_threshold=0.0),
        "Only damping escalation")

    # 8. Only numpy AP (no other opts)
    configs["Opt:NumpyAP"] = (
        LearnAffinityFactorizationOpt(
            max_clique_size=max_clique_size, alpha=1.0, pi_max_iter=0,
            use_numpy_ap=True, damping_escalation=False, cc_threshold=0.0),
        "Only custom numpy AP (sklearn replacement)")

    # 9. CC + numpy AP (the two main speed opts)
    configs["Opt:CC+NpAP"] = (
        LearnAffinityFactorizationOpt(
            max_clique_size=max_clique_size, alpha=1.0, pi_max_iter=0,
            use_numpy_ap=True, damping_escalation=False),
        "CC pre-processing + numpy AP")

    return configs


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    pop_size = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    n_gen = int(sys.argv[3]) if len(sys.argv) > 3 else 20

    print(f"AffEDA Optimisation Benchmark")
    print(f"Seed: {seed}   Pop: {pop_size}   Gens: {n_gen}")
    print("=" * 90)

    # -----------------------------------------------------------------------
    # Problem definitions
    # -----------------------------------------------------------------------
    problems = {}

    # Trap5 at different sizes
    for n_vars in [50, 100, 250, 500]:
        trap_func = create_trap_objective_function(n_trap=5)

        def trap_eval(pop, _f=trap_func):
            if pop.ndim == 1:
                return np.array([_f(pop)])
            return _f(pop)

        problems[f"Trap5_n{n_vars}"] = (n_vars, trap_eval)

    # Ising model instances
    for n_ising in [64, 100, 256]:
        inst = 1
        try:
            lattice, inter = load_ising(n_ising, inst)

            def ising_eval(pop, _l=lattice, _i=inter):
                from pateda.functions.discrete_binary.problems.ising import eval_ising
                if pop.ndim == 1:
                    return np.array([eval_ising(pop, _l, _i)])
                return np.array([eval_ising(pop[j], _l, _i) for j in range(pop.shape[0])])

            problems[f"Ising_n{n_ising}"] = (n_ising, ising_eval)
        except FileNotFoundError:
            print(f"  [skip] Ising SG_{n_ising}_1 not found")

    mcs = 5  # fixed max_clique_size for comparisons with baseline

    for prob_name, (n_vars, fitness_func) in problems.items():
        print(f"\n{'='*90}")
        print(f"  Problem: {prob_name}  (n_vars={n_vars})")
        print(f"{'='*90}")

        configs = build_learner_configs(max_clique_size=mcs)

        results = {}
        for cfg_name, (learner, desc) in configs.items():
            np.random.seed(seed)
            try:
                r = run_eda_manual(learner, n_vars, pop_size, n_gen,
                                   fitness_func, seed)
                results[cfg_name] = r
            except Exception as e:
                print(f"  {cfg_name:20s}: FAILED — {e}")
                continue

        # Print results table
        if not results:
            continue

        baseline_time = results.get("AffEDA", {}).get("avg_learn_time", 1.0)
        print(f"\n  {'Algorithm':20s} | {'Learn(ms)':>10s} | {'Total(ms)':>10s} | "
              f"{'Speedup':>8s} | {'Best':>10s} | {'Cliques':>7s} | {'MaxSz':>5s} | {'δ':>3s}")
        print(f"  {'-'*20}-+-{'-'*10}-+-{'-'*10}-+-{'-'*8}-+-{'-'*10}-+-{'-'*7}-+-{'-'*5}-+-{'-'*3}")

        for cfg_name in configs:
            if cfg_name not in results:
                continue
            r = results[cfg_name]
            speedup = baseline_time / r["avg_learn_time"] if r["avg_learn_time"] > 0 else float("inf")
            print(f"  {cfg_name:20s} | {r['avg_learn_time']*1000:10.1f} | "
                  f"{r['avg_total_time']*1000:10.1f} | "
                  f"{speedup:7.2f}x | {r['best_fitness']:10.2f} | "
                  f"{r['n_cliques']:7d} | {r['max_size']:5d} | {r['delta']:3d}")

        # Summary
        opt_r = results.get("AffEDA-Opt")
        base_r = results.get("AffEDA")
        if opt_r and base_r:
            sp = base_r["avg_learn_time"] / opt_r["avg_learn_time"] if opt_r["avg_learn_time"] > 0 else float("inf")
            print(f"\n  >>> Overall speedup (AffEDA-Opt vs AffEDA): {sp:.2f}x")
            fit_diff = opt_r["best_fitness"] - base_r["best_fitness"]
            print(f"  >>> Fitness difference (Opt - Base): {fit_diff:+.4f}")

    print(f"\n{'='*90}")
    print("Benchmark complete.")


if __name__ == "__main__":
    main()
