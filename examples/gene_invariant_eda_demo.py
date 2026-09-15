"""
Demonstration of Gene-Invariant Seeding and Sampling in EDAs.

Based on:
- Culberson (1992). "Genetic Invariance: A New Paradigm for Genetic Algorithm Design."
- Bouter, Thierens & Bosman (2025). "The Pitfalls and Potentials of Adding
  Gene-invariance to Optimal Mixing." GECCO Companion.

This script demonstrates:
1. GeneInvariantInit (PC Sampling) generating exact 50/50 binary column allele counts.
2. SampleGeneInvariant preserving exact column allele counts generation-to-generation.
"""

import numpy as np
from pateda import EDA, EDAComponents
from pateda.core.components import CacheConfig
from pateda.seeding import GeneInvariantInit
from pateda.learning import LearnUMDA
from pateda.sampling import SampleFDA, SampleGeneInvariant
from pateda.selection import TruncationSelection
from pateda.stop_conditions import MaxGenerations
from pateda.functions.discrete_binary.toy_functions.trap import create_trap_objective_function


def run_demo():
    print("=" * 75)
    print("DEMO: Gene-Invariant EDA (GI-EDA)")
    print("=" * 75)

    n_vars = 20
    pop_size = 100
    max_gen = 10

    trap_func = create_trap_objective_function(n_trap=5)

    print(f"Problem: Concatenated Deceptive Trap (n={n_vars}, n_trap=5)")
    print(f"Population Size: {pop_size}")
    print(f"Generations: {max_gen}")

    components = EDAComponents(
        seeding=GeneInvariantInit(),  # Exact 50 zeros and 50 ones per column
        learning=LearnUMDA(),
        sampling=SampleGeneInvariant(base_sampler=SampleFDA(n_samples=pop_size)),
        selection=TruncationSelection(ratio=0.3),
        replacement=None,  # Generational replacement to maintain gene invariance
        stop_condition=MaxGenerations(max_gen=max_gen),
    )

    eda = EDA(
        pop_size=pop_size,
        n_vars=n_vars,
        fitness_func=trap_func,
        cardinality=np.full(n_vars, 2),
        components=components,
        random_seed=42,
    )

    cache_cfg = CacheConfig(cache_populations=True)
    stats, cache = eda.run(cache_config=cache_cfg, verbose=False)

    print("\n--- Verifying Gene Invariance Across Generations ---")
    pops_history = cache.populations

    for gen, pop in enumerate(pops_history):
        # Calculate min and max 1-counts across all variables
        ones_counts = [int(np.sum(pop[:, col] == 1)) for col in range(n_vars)]
        zeros_counts = [int(np.sum(pop[:, col] == 0)) for col in range(n_vars)]

        mean_fit = np.mean([trap_func(pop[i]) for i in range(pop_size)])
        best_fit = np.max([trap_func(pop[i]) for i in range(pop_size)])

        print(
            f"Gen {gen:2d} | Best Fit: {best_fit:5.1f} | Mean Fit: {mean_fit:5.2f} | "
            f"Col Ones Count (min/max): {min(ones_counts)}/{max(ones_counts)} | "
            f"Col Zeros Count (min/max): {min(zeros_counts)}/{max(zeros_counts)}"
        )

        # Assertion check for exact gene invariance
        assert all(c == 50 for c in ones_counts), f"Gene invariance violated at gen {gen}!"
        assert all(c == 50 for c in zeros_counts), f"Gene invariance violated at gen {gen}!"

    print("\n" + "=" * 75)
    print("SUCCESS: 100% Gene Invariance (exact 50/50 per variable) maintained!")
    print("=" * 75)


if __name__ == "__main__":
    run_demo()
