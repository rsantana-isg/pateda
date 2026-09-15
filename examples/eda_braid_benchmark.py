"""
Run an EDA on the quantum-gate braid benchmark -- the same way Ising / MAX-SAT
benchmark instances are tested in pateda.

An instance is named by family:
  ICO_<index>_n<n>   icosahedral element 0..59  (X=ICO_30, Y=ICO_35, Z=ICO_25)
  GATE_<name>_n<n>   H, S, T, SX
  CUBIC_<index>_n<n> octahedral (cubic) rotation-group element 0..23
  RAND_<seed>_n<n>   Haar-random SU(2) target
  TQ_<name>_n<n>     two-qubit gate CNOT/CZ/SWAP/iSWAP (SU(4))
optionally suffixed  _g<generator_set>  to change the elementary basis, e.g.
  GATE_T_n30_gmeta_v3_131   (metaplectic-anyon EBMs)   GATE_H_n24_gising (Ising).

The **default objective is the prefix-minimum error** ``1/(1+min_i eps_i)``: the
sequence is scored on its best truncation, and ``best_prefix_length`` reports the
sub-braid that realises it (this differs from the ``lam>0`` length trade-off).

Usage (positional args, seed first)::

    python eda_braid_benchmark.py SEED [INSTANCE] [POP] [N_GEN]

    INSTANCE  e.g. ICO_37_n24 (default); or ALL_<FAMILY> (ICO/GATE/CUBIC/RAND/TQ)
              to sweep a whole family at n=24.
"""
import sys
import numpy as np

from pateda import UMDA
from pateda.functions.discrete_non_binary.problems import (
    load_braid_benchmark_instance, create_braid_benchmark_objective_function,
    list_braid_benchmark_instances, parse_braid_instance_name)

_FAMILY = {"ICO": "icosahedral", "GATE": "gate", "CUBIC": "cubic",
           "RAND": "random", "TQ": "twoqubit"}


def run_one(instance_name, pop, n_gen, seed, objective="min_error"):
    family, index, n, gs = parse_braid_instance_name(instance_name)
    problem, optimum = load_braid_benchmark_instance(instance_name)
    obj = create_braid_benchmark_objective_function(
        index, n, family=family, generator_set=gs, objective=objective,
        phase_invariant=True)
    alg = UMDA(n_vars=n, cardinality=problem.cardinality, fitness_func=obj,
               pop_size=pop, n_gen=n_gen, random_seed=seed)
    stats, _ = alg.run(verbose=False)
    best_f = stats.best_fitness_overall
    error = 1.0 / best_f - 1.0
    # a-posteriori truncation of the best solution found
    best_x = np.asarray(stats.best_individual).ravel()
    plen = problem.best_prefix_length(best_x, phase_invariant=True)
    return best_f, error, plen, optimum


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 111
    instance = sys.argv[2] if len(sys.argv) > 2 else "ICO_37_n24"
    pop = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    n_gen = int(sys.argv[4]) if len(sys.argv) > 4 else 40

    print("Quantum-gate braid benchmark -- EDA optimisation (prefix-min error)")
    print("=" * 66)
    print(f"Seed: {seed}   Algorithm: UMDA   Pop: {pop}   Generations: {n_gen}")

    if instance.startswith("ALL_"):
        family = _FAMILY[instance[4:]]
        n = 24
        names = list_braid_benchmark_instances(family, n)
        print(f"Family: {family}  ({len(names)} instances, n={n})\n")
        print(f"{'instance':>22}{'best fitness':>14}{'error':>10}{'prefix':>8}{'opt':>10}")
        print("-" * 64)
        errs = []
        for nm in names:
            bf, err, plen, opt = run_one(nm, pop, n_gen, seed)
            errs.append(err)
            print(f"{nm:>22}{bf:>14.4f}{err:>10.4f}{plen:>6}/{n}{str(opt):>10}")
        print("-" * 64)
        print(f"mean error over {len(names)} instances: {np.mean(errs):.4f}")
        return

    print(f"Instance: {instance}\n")
    bf, err, plen, opt = run_one(instance, pop, n_gen, seed)
    _, _, n, _ = parse_braid_instance_name(instance)
    print(f"best fitness = {bf:.5f}   error = {err:.5f}   known optimum = {opt}")
    print(f"best truncation: prefix length {plen}/{n} realises this error")
    print("(fitness bounded above by 1; error 0 = perfect approximation)")


if __name__ == "__main__":
    main()
