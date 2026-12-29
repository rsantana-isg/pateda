"""
check_tri_mpc.py -- checks of the MPC mode (M.tri) of the TriModel ensemble:
  1. mpc_from_bn is the exact MPC of the univariate, connected-tree and JT-scaffold models (brute force, n=10) and takes milliseconds at n=100;
  2. SampleTriModel(mpc=True) returns n rows, puts the new MPCs first in their model's slice, skips an MPC that is already in the population and an MPC that
     duplicates an earlier model's MPC, for full and hybrid sampling.
Usage: python3 scripts/check_tri_mpc.py
"""
import itertools
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from pateda.inference.model_logprob import model_logprob                      # noqa: E402
from pateda.learning.tri_model import LearnTriModel                           # noqa: E402
from pateda.sampling.bounded_bn_mpc import mpc_from_bn                        # noqa: E402
from pateda.sampling.tri_model import SampleTriModel, TriModelBridge          # noqa: E402

rng = np.random.default_rng(0)
n = 10
card = np.full(n, 2)
X = rng.integers(0, 2, (200, n))
X[:, 1] = X[:, 0]
X[:, 3] = 1 - X[:, 2]
X[:, 5] = X[:, 4] ^ X[:, 0]
f = X.sum(1) + rng.normal(0, .1, 200)
tri = LearnTriModel(k=4, alpha=1.0).learn(0, n, card, X, f)
allx = np.array(list(itertools.product([0, 1], repeat=n)))
subs = (("univariate", tri.univariate), ("tree", tri.tree), ("scaffold", tri.scaffold))
mp = {}
for name, bn in subs:
    lp = model_logprob(bn, allx, card)
    x = np.asarray(mpc_from_bn(n, bn, card)).astype(int)
    mp[name] = x
    ok = bool(np.isclose(model_logprob(bn, x[None], card)[0], lp.max()))
    print(f"[{'ok' if ok else 'FAIL'}] {name}: mpc_from_bn is the exact MPC (brute force over 2^{n})")
    assert ok

N = 30
for mode in ("full", "hyb"):
    for pop_case in ("none_in_pop", "uni_in_pop"):
        pop = rng.integers(0, 2, (N, n))
        pop[0] = mp["univariate"] if pop_case == "uni_in_pop" else pop[0]
        if pop_case == "none_in_pop":
            for x in mp.values():
                while (pop == x).all(1).any():
                    pop[rng.integers(0, N)] = rng.integers(0, 2, n)
        br = TriModelBridge()
        s = SampleTriModel(N, bridge=br, split_rule="uniform", members=(0, 1, 2), mode=mode, rho=0.5, mpc=True)
        out = s.sample(n, tri, card, aux_pop=pop, aux_fitness=pop.sum(1).astype(float), rng=np.random.default_rng(1))
        assert out.shape == (N, n), out.shape
        sl = br.last_slices
        distinct = []
        for x in mp.values():
            if not any((x == y).all() for y in distinct):
                distinct.append(x)
        exp_added = [0, 0, 0]
        seen = []
        for m, (name, _) in enumerate(subs):
            x = mp[name]
            if (pop == x).all(1).any():
                continue
            if any((x == y).all() for y in seen):
                continue
            seen.append(x)
            exp_added[m] = 1
        assert br.last_mpc_added == exp_added, (br.last_mpc_added, exp_added)
        for m, (name, _) in enumerate(subs):
            if exp_added[m]:
                assert (out[sl[m][0]] == mp[name]).all(), f"{name} MPC not first in its slice"
        print(f"[ok] mode={mode:4s} {pop_case}: {N} rows, added={br.last_mpc_added}, in_pop={br.last_mpc_inpop}, duplicate={br.last_mpc_dup}")

big = 100
cb = np.full(big, 2)
Xb = rng.integers(0, 2, (500, big))
tb = LearnTriModel(k=8, alpha=1.0).learn(0, big, cb, Xb, Xb.sum(1).astype(float))
for name, bn in (("univariate", tb.univariate), ("tree", tb.tree), ("scaffold", tb.scaffold)):
    t = time.time()
    mpc_from_bn(big, bn, cb)
    print(f"[ok] {name}: MPC at n=100 in {1000 * (time.time() - t):.1f} ms")

# all models share the same MPC: only the first (univariate) is added, the others are flagged as duplicates
Xc = np.tile(np.array([1, 0] * (n // 2)), (100, 1))
Xc[:5, 0] = 0
tc_ = LearnTriModel(k=4, alpha=1.0).learn(0, n, card, Xc, np.arange(100.0))
br = TriModelBridge()
s = SampleTriModel(N, bridge=br, split_rule="uniform", mpc=True)
out = s.sample(n, tc_, card, aux_pop=rng.integers(0, 2, (N, n)), aux_fitness=np.zeros(N), rng=np.random.default_rng(2))
assert br.last_mpc_added == [1, 0, 0] and br.last_mpc_dup == [0, 1, 1], (br.last_mpc_added, br.last_mpc_dup)
print(f"[ok] identical MPCs: added={br.last_mpc_added}, duplicate={br.last_mpc_dup}")
