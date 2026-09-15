"""Bounded-treewidth ("junction-tree") BN learning -- backward-compatibility shim.

The implementation now lives in the library:

* :mod:`pateda.learning.bounded_bn` -- ``build_mi_ktree``, ``treewidth_via_order``,
  ``bounded_bn_learn`` (alias ``bounded_hboa_learn``), ``LearnBoundedBN``,
  ``VARIANT_KW``, ``BN_EDA_KW``.
* :mod:`pateda.sampling.bounded_bn_mpc` -- ``mpc_from_bn``, ``SampleBNWithMPC``.

It was promoted out of this script so the bounded/junction-tree BN-EDAs can be
first-class algorithms (``JT_*`` in :mod:`pateda.algorithms.discrete`); see
``docs/BN_EDA_naming_analysis.md``.  This module simply re-exports the names the
benchmark scripts (``compare_bn_mnfda_pbo.py``, ``bench_hboa_phase2.py``,
``bench_bn_phase2_all.py``) already import, and keeps the treewidth-guarantee
self-test as ``__main__``.
"""
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from pateda.learning.bounded_bn import (   # noqa: E402  (re-export)
    build_mi_ktree,
    treewidth_via_order,
    bounded_bn_learn,
    bounded_hboa_learn,
    LearnBoundedBN,
    VARIANT_KW,
    BN_EDA_KW,
)
from pateda.sampling.bounded_bn_mpc import (   # noqa: E402  (re-export)
    mpc_from_bn,
    SampleBNWithMPC,
    _bn_family_factors,
    _bn_ancestral_argmax,
)

__all__ = [
    "build_mi_ktree", "treewidth_via_order", "bounded_bn_learn",
    "bounded_hboa_learn", "LearnBoundedBN", "VARIANT_KW", "BN_EDA_KW",
    "mpc_from_bn", "SampleBNWithMPC",
]


if __name__ == "__main__":
    # Self-test: prove the treewidth guarantee on a captured LABS population.
    import time, ioh
    import compare_bn_variants_pbo as C
    from bayes_nets.factorization import moralize, triangulate
    dim = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    ks = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [4, 8]
    prob = ioh.get_problem(18, instance=1, dimension=dim,
                           problem_class=ioh.ProblemClass.PBO)
    eda = C.build_configured_eda("EBNA_K2", "BZ", prob, 200, 3, 0.5, 7)
    cap = {}
    ol = eda.components.learning.learn

    def lw(g, nv, cd, pop, fit, **kw):
        m = ol(g, nv, cd, pop, fit, **kw)
        cap.update(pop=pop.copy(), card=np.asarray(cd)); return m
    eda.components.learning.learn = lw
    eda.run(verbose=False)
    data, card = cap["pop"], cap["card"]

    def tw_of(adj):
        _, _, cl = triangulate(moralize(adj), card, method="min-fill",
                               max_clique_width=None)
        return max((len(c) for c in cl), default=1)

    print(f"self-test on LABS f18 n={dim}, {data.shape[0]} rows")
    for lbl, kw in VARIANT_KW.items():
        for k in ks:
            t0 = time.perf_counter()
            adj, _, ktree, order = bounded_hboa_learn(data, card, k=k, alpha=1.0,
                                                      max_parents=6, **kw)
            dt = time.perf_counter() - t0
            tw = treewidth_via_order(adj, order)         # guaranteed witness
            twf = tw_of(adj)                             # min-fill heuristic
            ok = "OK" if tw <= k else "VIOLATION"
            print(f"  {lbl:8s} k={k:<2} learn={dt:6.2f}s  treewidth={tw:2d} "
                  f"(<= {k}? {ok})  [min-fill={twf}]  edges={int(adj.sum())}  "
                  f"fam={int(adj.sum(0).max())+1}")
