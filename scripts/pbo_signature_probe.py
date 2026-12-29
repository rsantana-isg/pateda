"""Cheap-signature battery on the IOH PBO suite (f1..f25): ~4n+250 evaluations per replicate.

Usage: python3 scripts/pbo_signature_probe.py [N=64] [REPS=8] [INSTANCE=1] [MODE=full|cheap] [OUT_CSV]
Each feature is a quantity an optimizer could compute from its own first evaluations.
"""
import sys
import numpy as np
import ioh

N = int(sys.argv[1]) if len(sys.argv) > 1 else 64
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
INST = int(sys.argv[3]) if len(sys.argv) > 3 else 1
CHEAP = len(sys.argv) > 4 and sys.argv[4] == "cheap"
OUT = sys.argv[5] if len(sys.argv) > 5 else f"results/pom_cycle1/pbo_signatures_n{N}_i{INST}{'_cheap' if CHEAP else ''}.csv"


def pearson(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def signature(prob, n, rng, n_pairs=40, n_samp=30, cheap=False):
    if cheap:
        n_pairs, n_samp = 20, 12
    used = {}

    def f(x):
        k = x.tobytes()
        if k not in used:
            used[k] = float(prob(x.astype(int).tolist()))
        return used[k]

    def flips(x):
        fx = f(x)
        d = np.empty(n)
        for i in range(n):
            y = x.copy(); y[i] ^= 1
            d[i] = f(y) - fx
        return fx, d

    def square_frac(x, fx, d):
        nz = 0
        for _ in range(n_pairs):
            i, j = rng.choice(n, 2, replace=False)
            y = x.copy(); y[i] ^= 1; y[j] ^= 1
            D = f(y) + fx - (fx + d[i]) - (fx + d[j])
            nz += abs(D) > 1e-9
        return nz / n_pairs

    x0 = rng.integers(0, 2, n).astype(np.int8)
    x1 = rng.integers(0, 2, n).astype(np.int8)
    xz = np.zeros(n, dtype=np.int8)
    f0, d0 = flips(x0)
    if cheap:
        x1, f1, d1, xz, fz, dz = x0, f0, d0, x0, f0, d0
    else:
        f1, d1 = flips(x1)
        fz, dz = flips(xz)
    out = {}
    out["neutral_flip"] = float(np.mean(np.r_[d0, d1] == 0))
    out["neutral_flip_zeros"] = float(np.mean(dz == 0))
    both = (d0 != 0) & (d1 != 0)
    out["sign_consistency"] = float(np.mean(np.sign(d0[both]) == np.sign(d1[both]))) if both.any() else np.nan
    out["flip_corr"] = pearson(d0, d1)
    out["star_alphabet"] = 0.5 * (len(set(np.round(d0, 9))) + len(set(np.round(d1, 9))))
    out["dead_frac"] = float(np.mean((d0 == 0) & (d1 == 0) & (dz == 0)))
    out["sq_nz_random"] = 0.5 * (square_frac(x0, f0, d0) + square_frac(x1, f1, d1))
    out["sq_nz_zeros"] = square_frac(xz, fz, dz)
    X = rng.integers(0, 2, (n_samp, n)).astype(np.int8)
    fx = np.array([f(x) for x in X])
    pred = np.array([f0 + d0[x != x0].sum() for x in X])
    out["r2_additive"] = (pearson(pred, fx) ** 2) if np.ptp(fx) > 0 and np.ptp(pred) > 0 else np.nan
    same = []
    for x in X:
        y = x[rng.permutation(n)]
        same.append(abs(f(y) - f(x)) < 1e-9)
    out["perm_invariant"] = float(np.mean(same))
    out["compl_invariant"] = float(np.mean([abs(f((1 - x).astype(np.int8)) - f(x)) < 1e-9 for x in X]))
    out["rev_invariant"] = float(np.mean([abs(f(x[::-1].copy()) - f(x)) < 1e-9 for x in X]))
    pc = X.sum(axis=1)
    from scipy.stats import spearmanr
    out["fdc_count"] = float(spearmanr(pc, fx).correlation) if np.ptp(fx) > 0 else np.nan
    out["distinct_ratio"] = len(set(np.round(list(used.values()), 9))) / len(used)
    out["evals"] = len(used)
    return out


def main():
    print(f"N:      {N}\nREPS:   {REPS}\nINST:   {INST}\nCHEAP:  {CHEAP}\nOUT:    {OUT}")
    rows = []
    for fid in range(1, 26):
        for r in range(REPS):
            prob = ioh.get_problem(fid, instance=INST, dimension=N, problem_class=ioh.ProblemClass.PBO)
            s = signature(prob, N, np.random.default_rng(1000 * fid + r), cheap=CHEAP)
            s.update(fid=fid, name=prob.meta_data.name, rep=r)
            rows.append(s)
        print("done f%d %s" % (fid, prob.meta_data.name), flush=True)
    import pandas as pd
    d = pd.DataFrame(rows)
    d.to_csv(OUT.replace(".csv", "_raw.csv"), index=False)
    m = d.groupby(["fid", "name"]).mean(numeric_only=True).drop(columns=["rep"]).reset_index()
    m.to_csv(OUT, index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(m.round(2).to_string(index=False))


main()
