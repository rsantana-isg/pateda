"""
Generate NK-S1 benchmark instances (consecutively overlapping NK, shift 1).

NK-S1 (GOMEA suite; Bouter, Thierens & Bosman, GECCO Companion 2025) has
``n - k + 1`` subfunctions over ``k`` consecutive variables, each with an
independent table of ``2^k`` integer weights drawn uniformly from ``[0, 10^6)``.
Because the interaction graph is a chain, the exact global optimum is computed by
dynamic programming and stored alongside the instance.

Each instance is saved as a compressed ``.npz`` holding the factor ``structure``,
the value ``tables``, the ``cardinality``, the exact ``optimum`` and an
``optimum_solution``; reload with :meth:`NKLandscape.load_instance` (structure +
tables) or :func:`numpy.load`.

Follows pateda's cluster conventions: seed first, self-describing filenames, and
a printed configuration.

Usage:
    python3 generate_nk_s1_instances.py SEED N K N_INSTANCES [OUT_DIR]

    SEED         base RNG seed (per-instance seed = SEED + instance index)
    N            number of variables
    K            subfunction size (default GOMEA setting: 5)
    N_INSTANCES  how many instances to generate
    OUT_DIR      output directory (default: functions/GOMEA_Instances/nk_s1)
"""
import os
import sys

import numpy as np

_PKG_FUNCTIONS = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))

from pateda.functions.discrete_binary.problems.nk_landscape import generate_nk_s1


def main():
    if len(sys.argv) < 5:
        print(__doc__)
        raise SystemExit(1)
    seed = int(sys.argv[1])
    n = int(sys.argv[2])
    k = int(sys.argv[3])
    n_instances = int(sys.argv[4])
    out_dir = (sys.argv[5] if len(sys.argv) > 5
               else os.path.join(_PKG_FUNCTIONS, "GOMEA_Instances", "nk_s1"))
    os.makedirs(out_dir, exist_ok=True)

    print(f"Seed (base):      {seed}")
    print(f"N (variables):    {n}")
    print(f"K (subfn size):   {k}")
    print(f"N instances:      {n_instances}")
    print(f"Output dir:       {out_dir}")

    for i in range(n_instances):
        inst = generate_nk_s1(n, k, random_seed=seed + i, compute_optimum=True)
        path = os.path.join(out_dir, f"n{n:07d}k{k:02d}i{i:02d}.npz")
        np.savez_compressed(
            path,
            structure=np.array(inst.structure, dtype=object),
            tables=np.array(inst.tables, dtype=object),
            cardinality=inst.cardinality,
            optimum=inst.optimum,
            optimum_solution=inst.optimum_solution,
            n_vars=n, k=k, seed=seed + i)
        print(f"  wrote {os.path.relpath(path)}  optimum={inst.optimum:.0f}")


if __name__ == "__main__":
    main()
