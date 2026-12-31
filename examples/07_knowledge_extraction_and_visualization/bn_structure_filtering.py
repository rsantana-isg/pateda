"""
Filtering the Bayesian-network structures learned by an EDA by edge frequency.

An EDA relearns its model every generation and over repeated runs, so single structures are noisy.
This script runs EBNA several times on an NK landscape, collects the structure learned in every
generation, keeps only the edges that appear in at least ``MIN_COUNT`` structures, and compares
that filtered network with the true interaction graph of the problem (precision / recall).  It also
draws the MATEDA ``ViewPCStruct`` parallel-coordinate view of the generations at which the
retained edges are learned.

Usage (positional arguments, seed first)
-----------------------------------------
    python bn_structure_filtering.py SEED [N_VARS] [K] [N_RUNS] [N_GEN] [MIN_COUNT] [OUTPUT_PDF]

References
----------
Santana R., Larranaga P., Lozano J.A.  Protein folding in simplified models with estimation of
distribution algorithms.  IEEE Trans. Evol. Comput. 12(4):418-438, 2008 (structure analysis).
Inselberg A.  The plane with parallel coordinates.  The Visual Computer 1:69-91, 1985.
"""
import sys

import numpy as np

from pateda import EBNA
from pateda.core.components import CacheConfig
from pateda.functions.discrete_binary.problems.nk_landscape import NKLandscape
from pateda.knowledge_extraction import (
    edge_weight_matrix, model_to_adjacency, plot_pc_struct, select_edges_to_show, view_pc_struct,
)


def true_edges(structure, n_vars):
    """Undirected interaction edges implied by the NK neighbourhoods."""
    edges = set()
    for nb in structure:
        nb = [int(v) for v in np.asarray(nb)]
        for a in nb:
            for b in nb:
                if a < b:
                    edges.add((a, b))
    return edges


def main(argv):
    seed = int(argv[1])
    n_vars = int(argv[2]) if len(argv) > 2 else 20
    k = int(argv[3]) if len(argv) > 3 else 2
    n_runs = int(argv[4]) if len(argv) > 4 else 5
    n_gen = int(argv[5]) if len(argv) > 5 else 15
    min_count = int(argv[6]) if len(argv) > 6 else max(2, n_runs * n_gen // 3)
    out_pdf = argv[7] if len(argv) > 7 else None
    print(f"Seed:             {seed}")
    print(f"Problem:          NK landscape (circular neighbourhoods), n={n_vars}, k={k}")
    print(f"Algorithm:        EBNA, {n_runs} runs x {n_gen} generations")
    print(f"Edge filter:      keep edges present in >= {min_count} learned structures")

    nk = NKLandscape(n_vars, k, random_seed=seed)
    truth = true_edges(nk.structure, n_vars)

    run_structures, population_for_weights = [], None
    for r in range(n_runs):
        alg = EBNA(n_vars=n_vars, cardinality=2, fitness_func=lambda x: float(nk.evaluate(np.asarray(x))),
                   pop_size=300, n_gen=n_gen, max_parents=k + 1, random_seed=seed * 100 + r)
        _, cache = alg.run(cache_config=CacheConfig(cache_models=True, cache_populations=True))
        run_structures.append([model_to_adjacency(m, n_vars)[0] for m in cache.models])
        population_for_weights = cache.populations[len(cache.populations) // 3]   # before convergence

    kept = select_edges_to_show(run_structures, min_count=min_count)
    kept_set = {(min(i, j), max(i, j)) for i, j in kept}
    tp = len(kept_set & truth)
    precision = tp / len(kept_set) if kept_set else float("nan")
    recall = tp / len(truth)
    print(f"True interaction edges:      {len(truth)}")
    print(f"Edges kept by the filter:    {len(kept_set)}")
    print(f"Precision / recall:          {precision:.3f} / {recall:.3f}")

    W = edge_weight_matrix(population_for_weights, "mi")
    top = sorted(kept_set, key=lambda e: -W[e])[:5]
    print("Strongest kept edges (mutual information in an early-generation population, bits):")
    for e in top:
        print(f"  {e}  MI={W[e]:.3f}  {'true' if e in truth else 'spurious'}")

    if out_pdf and kept_set:
        view = view_pc_struct(run_structures, min_count=min_count, ordering="cluster")
        plot_pc_struct(view, fontsize=18, save_path=out_pdf)
        print(f"ViewPCStruct figure written to {out_pdf}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(1)
    main(sys.argv)
