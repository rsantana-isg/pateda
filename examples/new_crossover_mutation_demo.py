"""
Demonstration of new crossover and mutation operators in pateda

This example demonstrates how to use the newly implemented crossover operators:
- One-Point Crossover (LearnOnePointCrossover / SampleOnePointCrossover)
- Uniform Crossover (LearnUniformCrossover / SampleUniformCrossover)
- N-Point Crossover (LearnNPointCrossover / SampleNPointCrossover)

And new mutation operators:
- Swap Mutation (SwapMutation)
- Inversion Mutation (InversionMutation)
- Scramble Mutation (ScrambleMutation)

inside EDA runs on the OneMax problem.
"""

import numpy as np
from pateda import EDA, EDAComponents
from pateda.seeding import RandomInit
from pateda.crossover import (
    LearnOnePointCrossover,
    SampleOnePointCrossover,
    LearnUniformCrossover,
    SampleUniformCrossover,
    LearnNPointCrossover,
    SampleNPointCrossover,
)
from pateda.mutation import (
    SwapMutation,
    InversionMutation,
    ScrambleMutation,
)
from pateda.selection import TruncationSelection
from pateda.replacement import ElitistReplacement
from pateda.stop_conditions import MaxGenerations
from pateda.functions import onemax


def run_demo():
    pop_size = 100
    n_vars = 30
    max_gen = 20
    cardinality = np.full(n_vars, 2)

    print("=" * 70)
    print("DEMO: New Crossover and Mutation Operators in PATEDA")
    print("=" * 70)

    configurations = [
        ("One-Point Crossover + Swap Mutation",
         LearnOnePointCrossover(n_offspring=pop_size),
         SampleOnePointCrossover(n_samples=pop_size),
         SwapMutation(mutation_prob=0.1, n_swaps=1)),

        ("Uniform Crossover + Inversion Mutation",
         LearnUniformCrossover(n_offspring=pop_size, p=0.5),
         SampleUniformCrossover(n_samples=pop_size),
         InversionMutation(mutation_prob=0.1)),

        ("3-Point Crossover + Scramble Mutation",
         LearnNPointCrossover(n_offspring=pop_size, k=3),
         SampleNPointCrossover(n_samples=pop_size, k=3),
         ScrambleMutation(mutation_prob=0.1)),
    ]

    for name, learner, sampler, mutator in configurations:
        print(f"\n--- Running EDA with {name} ---")
        components = EDAComponents(
            seeding=RandomInit(),
            learning=learner,
            sampling=sampler,
            selection=TruncationSelection(ratio=0.3),
            replacement=ElitistReplacement(),
            mutation=mutator,
            stop_condition=MaxGenerations(max_gen=max_gen),
        )

        eda = EDA(
            pop_size=pop_size,
            n_vars=n_vars,
            fitness_func=onemax,
            cardinality=cardinality,
            components=components,
            random_seed=42,
        )

        stats, _ = eda.run(verbose=False)
        print(f"  Best fitness found: {stats.best_fitness_overall:.2f} / {n_vars}")
        print(f"  Generation found: {stats.generation_found}")

    print("\n" + "=" * 70)
    print("Demo completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    run_demo()
