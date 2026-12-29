"""Original vs junction-tree (bounded-treewidth) BN-EDA — a side-by-side contrast.

Problem P1 keeps *both* families in pateda:

* the **original** score-and-search BN-EDAs (``EBNA_K2``, ``BOA``, ``LFDA``, ...),
  which bound only the per-variable in-degree (``max_parents``) and can grow a
  large moral-graph treewidth; and
* their **junction-tree** counterparts (``JT_EBNA_K2``, ``JT_BOA``, ...), whose
  MI k-tree scaffold guarantees the learned network's treewidth is <= ``k`` by
  construction (see docs/BN_EDA_naming_analysis.md).

This script runs an original learner and its JT counterpart on Deceptive-3, and
prints, for the JT learner, the *guaranteed* treewidth of the network it learns
(witnessed exactly by the scaffold elimination order) so the bound is visible.

Run::

    python3 examples/02_discrete_single_objective/bayesian_networks/jt_vs_original_bn_eda.py           # defaults: n=18, k=6
    python3 examples/02_discrete_single_objective/bayesian_networks/jt_vs_original_bn_eda.py 30 8       # n=30, treewidth bound 8
"""
import sys

import numpy as np

from pateda import EBNA_K2, JT_EBNA_K2
from pateda.learning.bounded_bn import bounded_bn_learn, treewidth_via_order


def deceptive3(x):
    """Concatenated 3-bit deceptive trap (maximum at all-ones)."""
    x = np.asarray(x, dtype=int)
    n = (len(x) // 3) * 3
    total = 0.0
    for i in range(0, n, 3):
        u = int(x[i:i + 3].sum())
        total += 1.0 if u == 3 else (0.9 - 0.3 * u)
    return total


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 18
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    pop_size, n_gen, seed = 200, 20, 42
    optimum = n // 3  # deceptive-3 optimum value (1.0 per block)

    print(f"Problem:          Deceptive-3")
    print(f"Variables:        {n}   (optimum fitness = {optimum})")
    print(f"Population Size:  {pop_size}")
    print(f"Generations:      {n_gen}")
    print(f"Treewidth bound:  k = {k}   (JT family only)")
    print(f"Seed:             {seed}\n")

    common = dict(n_vars=n, cardinality=2, fitness_func=deceptive3,
                  pop_size=pop_size, n_gen=n_gen, random_seed=seed)

    # --- original EBNA_K2 (unbounded score-and-search) ----------------------
    orig = EBNA_K2(**common)
    ostats, _ = orig.run()
    print(f"EBNA_K2 (original)   best = {ostats.best_fitness_overall:.3f}  "
          f"(gen {ostats.generation_found})")

    # --- junction-tree JT_EBNA_K2 (treewidth <= k by construction) ----------
    jt = JT_EBNA_K2(**common, k=k)
    jstats, _ = jt.run()
    print(f"JT_EBNA_K2 (bounded) best = {jstats.best_fitness_overall:.3f}  "
          f"(gen {jstats.generation_found})")

    # --- show the guaranteed treewidth of a JT-learned network --------------
    # Learn one bounded network from a *structured* selected population (strong
    # within-block dependencies, so the learner actually fills the scaffold) and
    # witness its treewidth via the scaffold elimination order.
    rng = np.random.default_rng(seed)
    n_blocks = n // 3
    data = np.zeros((pop_size, n), dtype=int)
    for b in range(n_blocks):
        anchor = rng.integers(0, 2, size=pop_size)          # shared block signal
        for j in range(3):
            flip = rng.random(pop_size) < 0.1               # 10% noise
            data[:, 3 * b + j] = np.where(flip, 1 - anchor, anchor)
    if n % 3:                                                # leftover columns
        data[:, n_blocks * 3:] = rng.integers(0, 2, size=(pop_size, n % 3))
    card = np.full(n, 2)
    adj, _, ktree, order = bounded_bn_learn(data, card, method="k2_pen", k=k,
                                            alpha=1.0, max_parents=6)
    tw = treewidth_via_order(adj, order)
    print(f"\nJT network treewidth = {tw}  (guaranteed <= k = {k}: "
          f"{'OK' if tw <= k else 'VIOLATION'}), edges = {int(adj.sum())}")
    print("The original EBNA_K2 offers no such guarantee: max_parents bounds the\n"
          "in-degree, not the moral-graph treewidth (see docs/BN_EDA_naming_analysis.md).")


if __name__ == "__main__":
    main()
