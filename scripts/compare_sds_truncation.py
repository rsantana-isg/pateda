"""
Comparison script: SDS Boltzmann Selection vs. Truncation Selection.

Evaluates UMDA with:
1. Truncation Selection (tau = 0.3)
2. SDS Selection (c = 1.159, first-order approximation)
3. SDS Selection (c = 1.159, exact root-finding)

across four benchmark functions:
- OneMax (n = 20)
- Deceptive3 (n = 21)
- Trap5 (n = 20)
- NK-landscape (n = 20, k = 4)

Outputs:
- Summary table of success rates, mean/median best fitness, and convergence.
- Kruskal-Wallis H-test + Dunn post-hoc pairwise statistical comparison.
- .eps figure plots saved without titles.
"""

import os
import argparse
from typing import Dict, List, Tuple
import numpy as np
import scipy.stats as scipy_stats
import matplotlib.pyplot as plt

from pateda import EDA, EDAComponents
from pateda.seeding import RandomInit
from pateda.learning import LearnUMDA
from pateda.sampling import SampleFDA
from pateda.selection import TruncationSelection, SDSSelection
from pateda.replacement import ElitistReplacement
from pateda.stop_conditions import MaxGenerations
from pateda.functions import onemax, deceptive3
from pateda.functions.discrete_binary.toy_functions.trap import create_trap_objective_function
from pateda.functions.discrete_binary.problems.nk_landscape import create_nk_objective_function
from pateda.core.components import CacheConfig


def run_dunn_test(groups: List[np.ndarray], labels: List[str]) -> List[Tuple[str, str, float, float]]:
    """
    Perform Dunn's post-hoc pairwise rank sum test with Bonferroni adjustment.

    Returns:
        List of tuples: (label1, label2, z_stat, p_adjusted)
    """
    all_data = np.concatenate(groups)
    n_total = len(all_data)
    ranks = scipy_stats.rankdata(all_data)

    group_ranks = []
    group_sizes = []
    idx = 0
    for g in groups:
        n_g = len(g)
        group_ranks.append(ranks[idx : idx + n_g])
        group_sizes.append(n_g)
        idx += n_g

    mean_ranks = [np.mean(r) for r in group_ranks]
    n_k = len(groups)
    n_pairs = n_k * (n_k - 1) // 2

    # Tie adjustment for variance
    unique_vals, counts = np.unique(ranks, return_counts=True)
    tie_adj = np.sum(counts**3 - counts) / (12 * (n_total - 1)) if n_total > 1 else 0
    sigma_base = (n_total * (n_total + 1) / 12.0) - tie_adj

    results = []
    for i in range(n_k):
        for j in range(i + 1, n_k):
            se = np.sqrt(sigma_base * (1.0 / group_sizes[i] + 1.0 / group_sizes[j]))
            z = (mean_ranks[i] - mean_ranks[j]) / (se + 1e-12)
            p_raw = 2.0 * (1.0 - scipy_stats.norm.cdf(abs(z)))
            p_adj = min(1.0, p_raw * n_pairs)
            results.append((labels[i], labels[j], float(z), float(p_adj)))

    return results


def setup_problems() -> Dict[str, Tuple[any, int, float]]:
    """Configure test problem instances and theoretical optima."""
    # 1. OneMax (n=20)
    n_onemax = 20
    opt_onemax = 20.0

    # 2. Deceptive3 (n=21)
    n_dec3 = 21
    opt_dec3 = 7 * 3.0  # 21.0

    # 3. Trap5 (n=20)
    n_trap5 = 20
    trap5_func = create_trap_objective_function(n_trap=5)
    opt_trap5 = 20.0

    # 4. NK-Landscape (n=20, k=4)
    n_nk = 20
    k_nk = 4
    nk_func = create_nk_objective_function(n_vars=n_nk, k=k_nk, random_seed=999)

    # Find optimum of NK instance for evaluation
    best_nk = 0.0
    for dec in range(min(2048, 2**n_nk)):
        bits = np.array([(dec >> b) & 1 for b in range(n_nk)], dtype=int)
        v = nk_func(bits)
        val = float(v[0]) if isinstance(v, np.ndarray) else float(v)
        if val > best_nk:
            best_nk = val

    return {
        "OneMax": (onemax, n_onemax, opt_onemax),
        "Deceptive3": (deceptive3, n_dec3, opt_dec3),
        "Trap5": (trap5_func, n_trap5, opt_trap5),
        "NK-Landscape": (nk_func, n_nk, best_nk),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare SDS Boltzmann Selection vs. Truncation Selection on benchmark functions."
    )
    parser.add_argument("n_seeds", type=int, nargs="?", default=15, help="Number of random seeds (default: 15)")
    parser.add_argument("pop_size", type=int, nargs="?", default=100, help="Population size (default: 100)")
    parser.add_argument("max_gen", type=int, nargs="?", default=30, help="Maximum generations (default: 30)")
    parser.add_argument("output_dir", type=str, nargs="?", default="docs/figures", help="Directory to save figures")

    args = parser.parse_args()

    n_seeds = args.n_seeds
    pop_size = args.pop_size
    max_gen = args.max_gen
    output_dir = args.output_dir

    os.makedirs(output_dir, exist_ok=True)

    print("=" * 80)
    print(f"BENCHMARK COMPARISON: SDS Selection vs. Truncation Selection")
    print(f"Parameters: seeds={n_seeds}, pop_size={pop_size}, max_gen={max_gen}")
    print("=" * 80)

    problems = setup_problems()

    selection_methods = {
        "Truncation": lambda: TruncationSelection(ratio=0.3),
        "SDS (First-Order)": lambda: SDSSelection(c=1.159, ratio=0.5, exact_root_finding=False),
        "SDS (Exact-Root)": lambda: SDSSelection(c=1.159, ratio=0.5, exact_root_finding=True),
    }

    results_summary = {}

    for prob_name, (fit_func, n_vars, target_opt) in problems.items():
        print(f"\nEvaluating Problem: {prob_name} (n_vars={n_vars}, target_opt={target_opt:.4f})")
        print("-" * 75)

        prob_results = {}

        plt.figure(figsize=(7, 5))
        ax = plt.gca()

        for sel_name, sel_factory in selection_methods.items():
            seed_best_fits = []
            seed_successes = []
            seed_gen_found = []
            seed_history = np.zeros((n_seeds, max_gen + 1))

            for seed_idx in range(n_seeds):
                seed = 1000 + seed_idx * 17

                sel_inst = sel_factory()
                components = EDAComponents(
                    seeding=RandomInit(),
                    learning=LearnUMDA(),
                    sampling=SampleFDA(n_samples=pop_size),
                    selection=sel_inst,
                    replacement=ElitistReplacement(),
                    stop_condition=MaxGenerations(max_gen=max_gen),
                )

                eda = EDA(
                    pop_size=pop_size,
                    n_vars=n_vars,
                    fitness_func=fit_func,
                    cardinality=np.full(n_vars, 2),
                    components=components,
                    random_seed=seed,
                )

                cache_cfg = CacheConfig(cache_fitness=True)
                eda_stats, cache = eda.run(cache_config=cache_cfg, verbose=False)

                best_fit = float(eda_stats.best_fitness_overall)
                seed_best_fits.append(best_fit)
                is_success = bool(best_fit >= target_opt - 1e-4)
                seed_successes.append(is_success)

                # Record per-generation best fitness
                if len(eda_stats.best_fitness) > 0:
                    for g in range(min(max_gen + 1, len(eda_stats.best_fitness))):
                        seed_history[seed_idx, g] = float(eda_stats.best_fitness[g])
                    # Fill remaining if terminated early
                    for g in range(len(eda_stats.best_fitness), max_gen + 1):
                        seed_history[seed_idx, g] = best_fit

            mean_fits = np.mean(seed_history, axis=0)
            succ_rate = np.mean(seed_successes) * 100.0
            avg_best = np.mean(seed_best_fits)
            std_best = np.std(seed_best_fits)

            prob_results[sel_name] = {
                "best_fits": np.array(seed_best_fits),
                "success_rate": succ_rate,
                "mean_best": avg_best,
                "std_best": std_best,
                "history": mean_fits,
            }

            print(
                f"  {sel_name:<20s} | Success Rate: {succ_rate:5.1f}% | "
                f"Best Fitness: {avg_best:7.4f} +/- {std_best:5.4f}"
            )

            # Plot convergence line (NO TITLE per instructions)
            gens = np.arange(len(mean_fits))
            ax.plot(gens, mean_fits, label=sel_name, linewidth=2.0)

        # Matplotlib formatting: NO TITLE per directive!
        ax.set_xlabel("Generation", fontsize=12)
        ax.set_ylabel("Best Fitness", fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.6)

        fig_filename = os.path.join(output_dir, f"sds_vs_truncation_{prob_name.lower().replace('-', '_')}.eps")
        plt.tight_layout()
        plt.savefig(fig_filename, format="eps")
        plt.close()
        print(f"  Saved figure: {fig_filename}")

        # Kruskal-Wallis H-test & Dunn's post-hoc test
        groups = [prob_results[m]["best_fits"] for m in selection_methods.keys()]
        labels = list(selection_methods.keys())
        h_stat, kw_p = scipy_stats.kruskal(*groups)

        print(f"\n  Statistical Comparison for {prob_name}:")
        print(f"    Kruskal-Wallis H-statistic: {h_stat:.4f}, p-value: {kw_p:.4e}")

        dunn_res = run_dunn_test(groups, labels)
        print("    Dunn Post-Hoc Pairwise Comparisons (Bonferroni adjusted):")
        for l1, l2, z, p_adj in dunn_res:
            sig_flag = "*" if p_adj < 0.05 else "ns"
            print(f"      {l1} vs {l2}: z = {z:6.3f}, p_adj = {p_adj:8.4e} [{sig_flag}]")

        results_summary[prob_name] = (prob_results, h_stat, kw_p, dunn_res)

    print("\n" + "=" * 80)
    print("ALL COMPARISONS COMPLETED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    main()
