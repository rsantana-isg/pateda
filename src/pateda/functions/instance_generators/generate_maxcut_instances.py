"""
Generate Max-Cut benchmark instances (MaxCut-Full / MaxCut-Geo).

Produces weighted-complete-graph Max-Cut instances in the standard text format
(``n_nodes n_edges`` header, then ``u v w`` with 1-indexed vertices), readable
by :func:`pateda.functions.graph_utils.read_max_cut_graph` and the GOMEA
``maxCut_t`` loader.  Two families from the GOMEA suite (Bouter, Thierens &
Bosman, GECCO Companion 2025):

* ``full`` -- Beta(100,1) weights scaled to [1, 5].
* ``geo``  -- floored Euclidean distances of points in a 1000 x 1000 square.

Follows pateda's cluster conventions: seed is the first positional argument,
output filenames are self-describing, and the configuration is printed at start.

Usage:
    python3 generate_maxcut_instances.py SEED KIND N N_INSTANCES [OUT_DIR]

    SEED         base RNG seed (per-instance seed = SEED + instance index)
    KIND         'full' or 'geo'
    N            number of vertices
    N_INSTANCES  how many instances to generate (i = 0 .. N_INSTANCES-1)
    OUT_DIR      output directory (default: functions/GOMEA_Instances/maxcut_<kind>)

Output per instance: ``n{N:07d}i{i:02d}.txt`` (graph).  Max-Cut optima are not
known in general, so no value-to-reach (.bkv) file is written; use a solver or
best-found-across-runs as the reference.
"""
import os
import sys

_PKG_FUNCTIONS = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))

from pateda.functions.discrete_binary.problems.max_cut import (
    generate_max_cut_full, generate_max_cut_geo, save_max_cut_instance)


def main():
    if len(sys.argv) < 5:
        print(__doc__)
        raise SystemExit(1)
    seed = int(sys.argv[1])
    kind = sys.argv[2].lower()
    n = int(sys.argv[3])
    n_instances = int(sys.argv[4])
    if kind not in ("full", "geo"):
        raise SystemExit("KIND must be 'full' or 'geo'")
    out_dir = (sys.argv[5] if len(sys.argv) > 5
               else os.path.join(_PKG_FUNCTIONS, "GOMEA_Instances",
                                 f"maxcut_{kind}"))
    os.makedirs(out_dir, exist_ok=True)

    print(f"Seed (base):      {seed}")
    print(f"Kind:             MaxCut-{kind}")
    print(f"N (vertices):     {n}")
    print(f"N instances:      {n_instances}")
    print(f"Output dir:       {out_dir}")

    gen = generate_max_cut_full if kind == "full" else generate_max_cut_geo
    for i in range(n_instances):
        inst = gen(n, seed=seed + i)
        path = os.path.join(out_dir, f"n{n:07d}i{i:02d}.txt")
        n_edges = save_max_cut_instance(inst, path)
        print(f"  wrote {os.path.relpath(path)} ({n_edges} edges)")


if __name__ == "__main__":
    main()
