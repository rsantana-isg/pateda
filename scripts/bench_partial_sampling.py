#!/usr/bin/env python3
"""Per-generation sampler time of the partial / clique samplers, before and after.

"Before" is the legacy per-individual Python loop (kept here, verbatim in behaviour,
as the reference implementation used by the equivalence tests); "after" is the
batched implementation now used by ``SampleDifferentCliquePartial`` and
``SampleBlockPartial`` (``pateda.sampling._partial_vec``).

Usage (positional, seed first):
    python3 scripts/bench_partial_sampling.py SEED [N_VARS] [POP] [K_CLIQUE] [REPEATS] [OUT.json]

Defaults: n=25 Trap5-like blocks, population 256, k=4 BN scaffold, 5 repeats.
Prints the configuration, then one line per sampler with ``legacy``/``batched``
seconds per call and the speedup.
"""
import json
import os
import sys
import time

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from pateda.learning.utils.conversions import (  # noqa: E402
    find_acc_card, index_convert_card, num_convert_card,
)
from pateda.sampling.partial import (  # noqa: E402
    SampleBlockPartial, SampleDifferentCliquePartial, bn_clique_tables,
)


# --------------------------------------------------------------------------- #
# Legacy reference loops (the pre-vectorisation implementations)
# --------------------------------------------------------------------------- #
def legacy_sample_bn_different(sampler, pop, n_vars, model, cardinality, k_param, rng,
                               forbid_current=False, clique_selection="uniform"):
    n_samples = pop.shape[0]
    topo_order = model.metadata.get("topological_order") if isinstance(
        getattr(model, "metadata", None), dict) else None
    if topo_order is None:
        from pateda.sampling.bayesian_network import SampleBayesianNetwork
        topo_order = SampleBayesianNetwork(n_samples=1)._topological_sort(model.structure)
    topo_pos = {var: pos for pos, var in enumerate(topo_order)}
    cliques, clique_acc, clique_probs = bn_clique_tables(pop, n_vars, model, cardinality)
    sel = sampler._compute_clique_selection_probs(cliques, clique_probs, cardinality,
                                                  clique_selection)
    n_pool = n_vars
    for i in range(n_samples):
        k_i = sampler._draw_k(i, n_pool, k_param, rng)
        chosen = rng.choice(n_vars, size=k_i, replace=False, p=sel)
        chosen = sorted(chosen, key=lambda v: topo_pos[v])
        for v in chosen:
            cv, acc, probs = cliques[v], clique_acc[v], clique_probs[v]
            if forbid_current:
                idx_curr = num_convert_card(pop[i, cv], len(cv), acc)
                p = probs.copy()
                p[idx_curr] = 0.0
                tot = p.sum()
                if tot > 0:
                    p /= tot
                else:
                    p = np.ones(len(p))
                    p[idx_curr] = 0.0
                    p /= p.sum()
            else:
                p = probs
            pop[i, cv] = index_convert_card(int(rng.choice(len(p), p=p)), len(cv), acc)


def legacy_sample_block_bn(pop, n_vars, model, cardinality, k_param, rng):
    n_samples = pop.shape[0]
    cpds = model.parameters
    topo_order = model.metadata.get("topological_order") if isinstance(
        getattr(model, "metadata", None), dict) else None
    if topo_order is None:
        from pateda.sampling.bayesian_network import SampleBayesianNetwork
        topo_order = SampleBayesianNetwork(n_samples=1)._topological_sort(model.structure)
    topo_pos = {var: pos for pos, var in enumerate(topo_order)}
    for i in range(n_samples):
        if k_param == "random":
            k_i = int(rng.integers(1, n_vars + 1))
        elif k_param == "half_random":
            k_i = int(rng.integers(1, max(2, n_vars // 2 + 1)))
        elif isinstance(k_param, float):
            k_i = max(1, min(n_vars, int(round(k_param * n_vars))))
        else:
            k_i = max(1, min(n_vars, int(k_param)))
        chosen = sorted(rng.choice(n_vars, size=k_i, replace=False), key=lambda v: topo_pos[v])
        for v in chosen:
            info = cpds[v]
            parents = list(info["parents"])
            k_card = int(cardinality[v])
            if not parents:
                p = np.asarray(info["cpd"], dtype=float).ravel()
                p = p / p.sum() if p.sum() > 0 else np.ones(k_card) / k_card
                pop[i, v] = rng.choice(k_card, p=p)
            else:
                cpd = np.asarray(info["cpd"], dtype=float)
                if cpd.ndim == 1:
                    cpd = cpd.reshape(1, -1)
                mult = np.cumprod([1] + [int(cardinality[q]) for q in parents][:-1])
                cfg = int(np.sum(pop[i, parents] * mult))
                p = cpd[cfg, :].copy()
                p = p / p.sum() if p.sum() > 0 else np.ones(k_card) / k_card
                pop[i, v] = rng.choice(k_card, p=p)


# --------------------------------------------------------------------------- #
def build_trap_bn(seed, n_vars, pop_size, k_clique):
    """Learn a block-structured BN from a population of random-ish trap solutions."""
    from pateda.learning.bounded_bn import LearnBoundedBN
    rng = np.random.default_rng(seed)
    pop = rng.integers(0, 2, (pop_size, n_vars))
    # make the blocks of size 5 correlated so the learned structure is non-trivial
    for b in range(0, n_vars - 4, 5):
        flip = rng.random(pop_size) < 0.8
        pop[flip, b:b + 5] = pop[flip, b:b + 1]
    fit = pop.reshape(pop_size, -1, 5).sum(axis=2).sum(axis=1).astype(float)
    card = np.full(n_vars, 2)
    learner = LearnBoundedBN(method="k2_pen", k=k_clique, max_parents=k_clique)
    model = learner.learn(0, n_vars, card, pop, fit)
    return model, pop, card


def _time(fn, repeats):
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    seed = int(sys.argv[1])
    n_vars = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    pop_size = int(sys.argv[3]) if len(sys.argv) > 3 else 256
    k_clique = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    repeats = int(sys.argv[5]) if len(sys.argv) > 5 else 5
    out = sys.argv[6] if len(sys.argv) > 6 else None
    print(f"Seed:             {seed}")
    print(f"Variables:        {n_vars}")
    print(f"Population Size:  {pop_size}")
    print(f"BN scaffold k:    {k_clique}")
    print(f"Repeats:          {repeats}")

    model, pop, card = build_trap_bn(seed, n_vars, pop_size, k_clique)
    rows = {}
    for label, forbid, sel in (("different, uniform", False, "uniform"),
                               ("different, forbid_current+inv_entropy", True, "inverse_entropy")):
        s = SampleDifferentCliquePartial(n_samples=pop_size, k=1, forbid_current=forbid,
                                         clique_selection=sel)
        rng = np.random.default_rng(seed)
        t_new = _time(lambda: s.sample(n_vars, model, card, aux_pop=pop, rng=rng), repeats)
        t_old = _time(lambda: legacy_sample_bn_different(
            s, pop.copy(), n_vars, model, card, 1, rng, forbid, sel), repeats)
        rows[label] = (t_old, t_new)
    b = SampleBlockPartial(n_samples=pop_size, k=1)
    rng = np.random.default_rng(seed)
    t_new = _time(lambda: b.sample(n_vars, model, card, aux_pop=pop, rng=rng), repeats)
    t_old = _time(lambda: legacy_sample_block_bn(pop.copy(), n_vars, model, card, 1, rng), repeats)
    rows["block (conditional)"] = (t_old, t_new)

    print(f"\n{'sampler':45s} {'legacy [s]':>11s} {'batched [s]':>12s} {'speedup':>8s}")
    for k, (o, n) in rows.items():
        print(f"{k:45s} {o:11.4f} {n:12.4f} {o / n:7.1f}x")
    if out:
        with open(out, "w") as fh:
            json.dump({"seed": seed, "n_vars": n_vars, "pop_size": pop_size,
                       "k_clique": k_clique,
                       "rows": {k: {"legacy_s": o, "batched_s": n} for k, (o, n) in rows.items()}},
                      fh, indent=2)


if __name__ == "__main__":
    main()
