#!/usr/bin/env python3
"""Exact structural characterization of the IOH PBO suite (f1..f25, instance 1) by full
enumeration at small n (default 16 and 20): Walsh spectrum by order, exact interaction graph,
visibility of pair squares, neutrality, local optima, symmetries, dummy variables.
Usage: characterize_pbo.py [n ...]   -> results/pom_cycle1/pbo_characterization_n{n}.csv + .json"""
import json
import os
import sys
import time

import ioh
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "pom_cycle1")


def enumerate_f(fid, n):
    p = ioh.get_problem(fid, instance=1, dimension=n, problem_class=ioh.ProblemClass.PBO)
    N = 1 << n
    bits = ((np.arange(N)[:, None] >> np.arange(n)[None, :]) & 1).astype(int)
    f = np.empty(N)
    for k in range(N):
        f[k] = p(bits[k])
    return p.meta_data.name, f


def wht(a):
    a = a.copy()
    h = 1
    N = len(a)
    while h < N:
        a = a.reshape(-1, 2, h)
        a = np.stack([a[:, 0] + a[:, 1], a[:, 0] - a[:, 1]], axis=1).reshape(-1)
        h *= 2
    return a


def characterize(fid, n):
    name, f = enumerate_f(fid, n)
    N = 1 << n
    idx = np.arange(N)
    pop = np.array([bin(i).count("1") for i in range(N)])
    finite = np.isfinite(f)
    if not finite.all():
        f = np.where(finite, f, np.nanmin(f[finite]))
    sc = max(1.0, np.abs(f).max())
    tol = 1e-9 * sc
    W = wht(f) / N                     # Walsh coefficients, index = subset mask
    nz = np.abs(W) > tol
    order = pop
    var = (W[1:] ** 2).sum()
    out = {"fid": fid, "name": name, "n": n, "distinct_values": int(len(np.unique(np.round(f, 9)))),
           "n_walsh_nonzero": int(nz.sum()), "max_order": int(order[nz].max()),
           "var": float(var)}
    for o in range(1, 6):
        out[f"energy_o{o}"] = float((W[(order == o)] ** 2).sum() / var) if var > 0 else 0.0
    out["energy_o6plus"] = float((W[(order >= 6)] ** 2).sum() / var) if var > 0 else 0.0
    # interaction graph from the spectrum (some nonzero coefficient containing i and j)
    A = np.zeros((n, n), dtype=bool)
    masks = idx[nz & (order >= 2)]
    for m in masks:
        vs = [b for b in range(n) if (m >> b) & 1]
        for a in vs:
            for b in vs:
                if a != b:
                    A[a, b] = True
    infl = np.array([(nz & ((idx >> i) & 1).astype(bool)).any() for i in range(n)])
    out["dummy_vars"] = int((~infl).sum())
    ne = int(A.sum() // 2)
    out["edges"] = ne
    out["density"] = ne / (n * (n - 1) / 2)
    deg = A.sum(1)
    out["deg_min"], out["deg_max"], out["deg_mean"] = int(deg.min()), int(deg.max()), float(deg.mean())
    # components
    seen, comps = set(), []
    for s in range(n):
        if s in seen or not infl[s]:
            continue
        st, c = [s], []
        while st:
            u = st.pop()
            if u in seen:
                continue
            seen.add(u)
            c.append(u)
            st += [v for v in range(n) if A[u, v] and v not in seen]
        comps.append(len(c))
    out["components"] = sorted(comps, reverse=True)[:8]
    iu = np.argwhere(np.triu(A, 1))
    out["bandwidth"] = int(max((abs(i - j) for i, j in iu), default=0))
    # visibility of pair squares: fraction of contexts with D != 0, per true-edge
    vis, vis0 = [], []
    for i, j in iu:
        a, b = 1 << int(i), 1 << int(j)
        base = idx[(idx & (a | b)) == 0]
        D = f[base] + f[base | a | b] - f[base | a] - f[base | b]
        vis.append(float((np.abs(D) > tol).mean()))
        vis0.append(float(abs(D[0]) > tol))
    out["pair_visibility_mean"] = float(np.mean(vis)) if vis else None
    out["pair_visibility_min"] = float(np.min(vis)) if vis else None
    out["pair_visible_at_zeros"] = float(np.mean(vis0)) if vis0 else None
    # neutrality / local optima
    nbr = np.stack([idx ^ (1 << i) for i in range(n)], axis=1)
    delta = f[nbr] - f[:, None]
    out["neutral_flip_frac"] = float((np.abs(delta) <= tol).mean())
    strict_lo = (delta < -tol).all(axis=1)
    weak_lo = (delta <= tol).all(axis=1)
    out["strict_local_optima"] = int(strict_lo.sum())
    out["weak_local_optima"] = int(weak_lo.sum())
    fmax = f.max()
    out["global_optima"] = int((f >= fmax - tol).sum())
    # sign-determined variables (flip effect never changes sign among nonzero effects)
    sd = 0
    for i in range(n):
        d = delta[:, i]
        d = d[np.abs(d) > tol]
        sd += int(len(d) > 0 and ((d > 0).all() or (d < 0).all()))
    out["sign_determined_vars"] = sd
    # symmetries
    out["sym_complement"] = float(np.mean(np.abs(f - f[(N - 1) ^ idx]) <= tol))
    rev = np.zeros(N, dtype=int)
    for i in range(n):
        rev |= ((idx >> i) & 1) << (n - 1 - i)
    out["sym_reversal"] = float(np.mean(np.abs(f - f[rev]) <= tol))
    # fitness-distance correlation to the (first) global optimum
    xo = int(np.argmax(f))
    dist = pop[idx ^ xo]
    out["fdc"] = float(np.corrcoef(f, dist)[0, 1]) if f.std() > 0 else 0.0
    # additive fit quality (linear model R^2) = energy in orders 0..1
    out["r2_additive"] = out["energy_o1"]
    return out, A.astype(int).tolist()


if __name__ == "__main__":
    ns = [int(a) for a in sys.argv[1:]] or [16]
    os.makedirs(OUT, exist_ok=True)
    for n in ns:
        rows, graphs = [], {}
        for fid in range(1, 26):
            t = time.time()
            try:
                r, A = characterize(fid, n)
            except Exception as e:
                print(f"f{fid} n={n}: {e}", flush=True)
                continue
            rows.append(r)
            graphs[fid] = A
            print(f"f{fid} {r['name']} n={n} {time.time()-t:.0f}s edges={r['edges']} maxord={r['max_order']}", flush=True)
        import pandas as pd
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f"pbo_characterization_n{n}.csv"), index=False)
        json.dump(graphs, open(os.path.join(OUT, f"pbo_graphs_n{n}.json"), "w"))
