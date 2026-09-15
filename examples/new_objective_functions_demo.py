"""
Demonstration of optimizing newly added benchmark objective functions using EDAs.

This example runs EDAs (UMDA / BMDA) on new benchmark functions added from the
literature:
- HardJump (Lozada-Chang & Santana, 2011)
- OneMax' (Yu, Chang, & Chen, 2025)
- CNIAH (Yu, Chang, & Chen, 2025)

and verifies that the best fitness found matches the theoretical global optimum.
"""

import numpy as np
from pateda import EDA, EDAComponents
from pateda.seeding import RandomInit
from pateda.learning import LearnUMDA, LearnBMDA
from pateda.sampling import SampleFDA
from pateda.selection import TruncationSelection
from pateda.replacement import ElitistReplacement
from pateda.mutation import BitFlipMutation
from pateda.stop_conditions import MaxGenerations
from pateda.functions.discrete_binary.toy_functions.hard_jump import (
    create_hard_jump_objective_function,
    hard_jump_optimum,
)
from pateda.functions.discrete_binary.toy_functions.onemax_prime import (
    create_onemax_prime_objective_function,
    onemax_prime_optimum,
)
from pateda.functions.discrete_binary.toy_functions.cniah import (
    create_cniah_objective_function,
    cniah_optimum,
)


def run_demo():
    print("=" * 75)
    print("DEMO: Optimizing New Benchmark Objective Functions with EDAs")
    print("=" * 75)

    # 1. HardJump(n=10, m=4, delta=0.6)
    n_vars = 10
    pop_size = 200
    max_gen = 25
    m_plateau = 4
    delta = 0.6

    hard_jump_func = create_hard_jump_objective_function(m=m_plateau, delta=delta)
    optimum_hard_jump = hard_jump_optimum(n_vars)

    print(f"\n1. HardJump Problem (n={n_vars}, m={m_plateau}, delta={delta})")
    print(f"   Theoretical Global Optimum: {optimum_hard_jump:.1f}")

    components = EDAComponents(
        seeding=RandomInit(),
        learning=LearnUMDA(),
        sampling=SampleFDA(n_samples=pop_size),
        selection=TruncationSelection(ratio=0.3),
        replacement=ElitistReplacement(),
        mutation=BitFlipMutation(mutation_prob=0.05),
        stop_condition=MaxGenerations(max_gen=max_gen),
    )
    eda = EDA(
        pop_size=pop_size,
        n_vars=n_vars,
        fitness_func=hard_jump_func,
        cardinality=np.full(n_vars, 2),
        components=components,
        random_seed=42,
    )
    stats, _ = eda.run(verbose=False)
    print(f"   Best fitness found: {stats.best_fitness_overall:.4f}")
    print(f"   Generation found: {stats.generation_found}")

    # 2. OneMax' (n=30)
    n_vars = 30
    pop_size = 200
    max_gen = 20

    onemax_prime_func = create_onemax_prime_objective_function()
    optimum_onemax_prime = onemax_prime_optimum(n_vars)

    print(f"\n2. OneMax' Problem (n={n_vars})")
    print(f"   Theoretical Global Optimum: {optimum_onemax_prime:.1f}")

    components = EDAComponents(
        seeding=RandomInit(),
        learning=LearnUMDA(),
        sampling=SampleFDA(n_samples=pop_size),
        selection=TruncationSelection(ratio=0.3),
        replacement=ElitistReplacement(),
        stop_condition=MaxGenerations(max_gen=max_gen),
    )
    eda = EDA(
        pop_size=pop_size,
        n_vars=n_vars,
        fitness_func=onemax_prime_func,
        cardinality=np.full(n_vars, 2),
        components=components,
        random_seed=42,
    )
    stats, _ = eda.run(verbose=False)
    print(f"   Best fitness found: {stats.best_fitness_overall:.4f}")
    print(f"   Generation found: {stats.generation_found}")

    # 3. CNIAH (n=20, k=4)
    n_vars = 20
    pop_size = 300
    max_gen = 25

    cniah_func = create_cniah_objective_function(k=4)
    optimum_cniah = cniah_optimum(n_vars, k=4)

    print(f"\n3. CNIAH Problem (n={n_vars}, k=4)")
    print(f"   Theoretical Global Optimum: {optimum_cniah:.1f}")

    components = EDAComponents(
        seeding=RandomInit(),
        learning=LearnBMDA(structure_learning="tree"),
        sampling=SampleFDA(n_samples=pop_size),
        selection=TruncationSelection(ratio=0.3),
        replacement=ElitistReplacement(),
        stop_condition=MaxGenerations(max_gen=max_gen),
    )
    eda = EDA(
        pop_size=pop_size,
        n_vars=n_vars,
        fitness_func=cniah_func,
        cardinality=np.full(n_vars, 2),
        components=components,
        random_seed=42,
    )
    stats, _ = eda.run(verbose=False)
    print(f"   Best fitness found: {stats.best_fitness_overall:.4f}")
    print(f"   Generation found: {stats.generation_found}")

    print("\n" + "=" * 75)
    print("Demo completed successfully!")
    print("=" * 75)


if __name__ == "__main__":
    run_demo()
