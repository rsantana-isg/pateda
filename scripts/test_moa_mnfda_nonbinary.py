#!/usr/bin/env python3
"""Test MOA, MN-FDA and MN-EDA on non-binary problems: a quantum (braid) + protein (HP).

Both problems are discrete but **non-binary** (cardinality > 2), which exercises the
cardinality-aware paths of the two Markov-network EDAs:
  * quantum: braid-word approximation of a quantum gate (``ICO_37_n24`` -> n=24,
    cardinality=4 generators), objective = prefix-minimum error (maximize);
  * protein: HP lattice folding of a Fibonacci HP sequence (fib(8) -> 32 move
    variables, moves 0/1/2 -> cardinality 3), objective = HP energy (maximize).

Runs are embarrassingly parallel (algorithm x problem x seed) and dispatched across
CPUs with a process pool. Objectives are rebuilt inside each worker (closures are not
picklable).

Usage (positional args, seed first)::

    python3 scripts/test_moa_mnfda_nonbinary.py SEED [N_SEEDS] [POP] [N_GEN] [WORKERS]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

BRAID_INSTANCE = "ICO_37_n24"
HP_FIB = 8                       # Fibonacci HP order (fib(8) -> 34 residues -> 32 vars)


def _build_problem(kind):
    """Return (n_vars, cardinality, objective) for ``kind`` in {'quantum','protein'}.
    Called inside each worker so the objective is process-local."""
    if kind == "quantum":
        from pateda.functions.discrete_non_binary.problems import (
            load_braid_benchmark_instance, create_braid_benchmark_objective_function,
            parse_braid_instance_name)
        fam, idx, n, gs = parse_braid_instance_name(BRAID_INSTANCE)
        prob, _ = load_braid_benchmark_instance(BRAID_INSTANCE)
        obj = create_braid_benchmark_objective_function(
            idx, n, family=fam, generator_set=gs, objective="min_error")
        return n, int(np.max(prob.cardinality)), obj
    else:  # protein
        from pateda.functions.discrete_non_binary.problems.hp_protein import (
            create_fibonacci_hp_sequence, create_hp_objective_function)
        seq = create_fibonacci_hp_sequence(HP_FIB)
        obj = create_hp_objective_function(seq)
        return len(seq) - 2, 3, obj


def _run_task(task):
    import time
    algo, kind, seed, pop, n_gen = task
    from pateda import MOA, MNFDA, MNEDA
    from pateda.sampling.gibbs import SampleGibbs
    n, card, obj = _build_problem(kind)
    cls = {"MOA": MOA, "MNFDA": MNFDA, "MN-EDA": MNEDA}[algo]
    alg = cls(n_vars=n, cardinality=card, fitness_func=obj, pop_size=pop,
              n_gen=n_gen, random_seed=seed)
    if algo == "MOA":
        # Use the exact vectorized Gibbs fast path (Problem P8) so MOA's sampling is
        # tractable at n>=21 -- same distribution, ~100x faster than the scalar loop.
        alg._eda.components.sampling = SampleGibbs(n_samples=pop, IT=2, vectorized=True)
    t0 = time.perf_counter()
    stats, _ = alg.run(verbose=False)
    elapsed = time.perf_counter() - t0
    return algo, kind, float(stats.best_fitness_overall), elapsed


def main():
    seed0 = int(sys.argv[1]) if len(sys.argv) > 1 else 111
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    pop = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    n_gen = int(sys.argv[4]) if len(sys.argv) > 4 else 30
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else min(os.cpu_count() or 1, 10)

    # report problem sizes up front
    nq, cq, _ = _build_problem("quantum")
    npr, cpr, _ = _build_problem("protein")
    print(f"Quantum (braid {BRAID_INSTANCE}): n_vars={nq}, cardinality={cq}")
    print(f"Protein (HP fib({HP_FIB})):        n_vars={npr}, cardinality={cpr}")
    print(f"Seeds: {n_seeds}   pop: {pop}   gens: {n_gen}   workers: {workers}\n")

    algos = ("MOA", "MNFDA", "MN-EDA")
    tasks = [(algo, kind, seed0 + s, pop, n_gen)
             for algo in algos
             for kind in ("quantum", "protein")
             for s in range(n_seeds)]

    best_res, time_res = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for algo, kind, best, elapsed in pool.map(_run_task, tasks):
            best_res.setdefault((algo, kind), []).append(best)
            time_res.setdefault((algo, kind), []).append(elapsed)

    print(f"{'algorithm':10s}{'problem':10s}{'mean best':>11s}{'std':>9s}"
          f"{'max best':>10s}{'mean t(s)':>11s}")
    for kind in ("quantum", "protein"):
        for algo in algos:
            v = np.asarray(best_res[(algo, kind)])
            t = np.asarray(time_res[(algo, kind)])
            print(f"{algo:10s}{kind:10s}{v.mean():11.4f}{v.std():9.4f}"
                  f"{v.max():10.4f}{t.mean():11.2f}")


if __name__ == "__main__":
    main()
