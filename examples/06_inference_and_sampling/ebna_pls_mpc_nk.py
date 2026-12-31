"""
EBNA with Probabilistic Logic Sampling (PLS) versus PLS + Most Probable Configuration (MPC)
on an NK landscape.

Both variants learn the same Bayesian network (EBNA, BIC score).  The first samples the new
population by ancestral (probabilistic logic) sampling only.  The second wraps that sampler in
``SampleBNWithMPC``, which additionally inserts the most probable configuration of the learned
network (computed exactly by max-product on a junction tree) into every generation.

Usage (positional arguments, seed first)
-----------------------------------------
    python ebna_pls_mpc_nk.py SEED [N_VARS] [K] [POP_SIZE] [N_GEN]

References
----------
Etxeberria R., Larranaga P.  Global optimization using Bayesian networks.  Second Symposium on
Artificial Intelligence (CIMAF-99), 1999 (EBNA).
Santana R.  Estimation of distribution algorithms with Kikuchi approximations.  Evolutionary
Computation 13(1):67-97, 2005 (most probable configurations as an EDA component).
Kauffman S.  The Origins of Order, Oxford University Press, 1993 (NK landscapes).
"""
import sys

import numpy as np

from pateda import EBNA
from pateda.functions.discrete_binary.problems.nk_landscape import create_nk_objective_function
from pateda.sampling.bounded_bn_mpc import SampleBNWithMPC


def run(variant, seed, n_vars, k, pop_size, n_gen):
    fitness = create_nk_objective_function(n_vars, k, random_seed=1000)     # same landscape for all seeds
    alg = EBNA(n_vars=n_vars, cardinality=2, fitness_func=fitness, pop_size=pop_size,
               n_gen=n_gen, max_parents=3, random_seed=seed)
    if variant == "PLS+MPC":
        comps = alg._eda.components
        comps.sampling = SampleBNWithMPC(base_sampler=comps.sampling, n_samples=pop_size)
    stats, _ = alg.run()
    return float(stats.best_fitness_overall), int(stats.generation_found)


def main(argv):
    seed = int(argv[1])
    n_vars = int(argv[2]) if len(argv) > 2 else 30
    k = int(argv[3]) if len(argv) > 3 else 4
    pop_size = int(argv[4]) if len(argv) > 4 else 200
    n_gen = int(argv[5]) if len(argv) > 5 else 40
    print(f"Seed:             {seed}")
    print(f"Problem:          NK landscape, n={n_vars}, k={k}")
    print(f"Algorithm:        EBNA (max_parents=3)")
    print(f"Population Size:  {pop_size}")
    print(f"Generations:      {n_gen}")
    for variant in ("PLS", "PLS+MPC"):
        best, gen = run(variant, seed, n_vars, k, pop_size, n_gen)
        print(f"{variant:8s} best fitness {best:.4f} (found at generation {gen})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(1)
    main(sys.argv)
