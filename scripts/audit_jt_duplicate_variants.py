#!/usr/bin/env python3
"""
Seed-controlled duplicate audit of the 19 legacy JT-scaffold variants (+ the canonical JTS learners).

Every variant runs with the SAME seed and instance; the fingerprint is the full ordered sequence of
fitness calls (hashed) plus the number of calls and the final best. Two variants are IDENTICAL iff
fingerprints match in every (fid, seed); NEAR-IDENTICAL if their call sequences agree up to a first
divergence at generation g (reported, min over cases). Learner-side evaluations (probes, ascent)
are part of the sequence, so they show up as divergence.

Usage (positional): python3 scripts/audit_jt_duplicate_variants.py strategy n fid pop n_gen seeds [out_dir]
    strategy: S0 (full sampling + elitist truncation) | S1 (partial k=1 + MPC + POR + proportional)
    fid:      comma list, e.g. 1,7,19,24      seeds: range "1-3" or list "1,2,3"
Example:    python3 scripts/audit_jt_duplicate_variants.py S1 32 1,7,19,24 320 15 1-3
Output:     <out_dir>/duplicate_audit_<strategy>.csv  and  duplicate_equivalence_<strategy>.txt
            (default out_dir results/pbo_jts_phase0)
"""
import csv
import hashlib
import os
import sys
import warnings

import numpy as np
import ioh

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
import pateda  # noqa: E402
from pateda.algorithms.jts import build_jts, JTSConfig, format_tag  # noqa: E402
from pateda.algorithms.jts_registry import CANONICAL  # noqa: E402

LEGACY = ["direct", "sparse_gtest", "accumbp", "accumbp_gtest", "nmi", "nmi_gtest", "lt", "flt",
          "active_probe", "active_probe_dyn", "accumbp_probe", "diag_clean", "epoch",
          "mpc_feedback", "mpc_probe", "accumnmi_gtest", "mpc_clique_gom",
          "mpc_diagnosed_accumbp", "omnibus"]


def parse_list(s):
    out = []
    for p in s.split(","):
        if "-" in p:
            lo, hi = p.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        elif p:
            out.append(int(p))
    return out


def legacy_cls(name):
    import importlib
    cls_name = {"direct": "JT_Scaffold_Direct"}.get(name)
    if cls_name is None:
        cls_name = "JT_Scaffold_" + "_".join(
            {"gtest": "GTest", "nmi": "NMI", "bp": "BP", "lt": "LT", "flt": "FLT", "gom": "GOM",
             "mpc": "MPC", "accumbp": "AccumBP", "accumnmi": "AccumNMI", "sparse": "Sparse"}.get(
                 t, t.capitalize()) for t in name.split("_"))
    return getattr(pateda, cls_name)


def run_variant(kind, name, strategy, n, fid, pop, n_gen, seed):
    problem = ioh.get_problem(fid, instance=1, dimension=n, problem_class=ioh.ProblemClass.PBO)
    calls, vals = [], []

    def fitness(x):
        x = np.asarray(x, dtype=int)
        v = float(problem(x))
        calls.append(x.tobytes())
        vals.append(v)
        return v

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "legacy":
            kw = {}
            if strategy == "S1":
                kw = dict(partial_sampling=1, mpc=True, replacement="parent_offspring",
                          selection_weighting="proportional", clique_selection="inverse_entropy",
                          forbid_current=True)
            alg = legacy_cls(name)(n_vars=n, cardinality=2, fitness_func=fitness, pop_size=pop,
                                   n_gen=n_gen, selection_ratio=0.5, random_seed=seed, **kw)
        else:
            if strategy == "S0":
                cfg = JTSConfig(learner=name, sampler="full", mpc="none", replacement="trunc",
                                weighting="uniform")
            else:
                cfg = JTSConfig(learner=name, sampler="part", mpc="single", replacement="por",
                                align=0, ascent=0.10)
            alg = build_jts(cfg, n, fitness, pop, n_gen=n_gen, seed=seed)
        alg.run(verbose=False)
    return calls, vals


def first_divergence(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


def main():
    if len(sys.argv) < 7:
        print(__doc__)
        sys.exit(1)
    strategy = sys.argv[1].upper()
    n = int(sys.argv[2])
    fids = parse_list(sys.argv[3])
    pop = int(sys.argv[4])
    n_gen = int(sys.argv[5])
    seeds = parse_list(sys.argv[6])
    out_dir = sys.argv[7] if len(sys.argv) > 7 else os.path.join(_ROOT, "results", "pbo_jts_phase0")
    os.makedirs(out_dir, exist_ok=True)
    assert strategy in ("S0", "S1")
    print(f"Strategy: {strategy}  n={n}  fids={fids}  pop={pop}  n_gen={n_gen}  seeds={seeds}")

    variants = [("legacy", v) for v in LEGACY] + [("jts", v) for v in CANONICAL]
    store = {}
    rows = []
    for fid in fids:
        for seed in seeds:
            for kind, v in variants:
                label = f"{kind}:{v}"
                try:
                    calls, vals = run_variant(kind, v, strategy, n, fid, pop, n_gen, seed)
                except Exception as exc:  # report, keep auditing
                    print(f"  [error] {label} f{fid} s{seed}: {exc!r}")
                    continue
                h = hashlib.sha1(b"".join(calls)).hexdigest()[:12]
                store[(label, fid, seed)] = calls
                rows.append(dict(strategy=strategy, fid=fid, seed=seed, variant=label,
                                 n_calls=len(calls), final_best=max(vals) if vals else None,
                                 seq_hash=h))
            print(f"  done f{fid} s{seed}", flush=True)

    csv_path = os.path.join(out_dir, f"duplicate_audit_{strategy}.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    labels = sorted({r["variant"] for r in rows})
    cases = sorted({(r["fid"], r["seed"]) for r in rows})
    sig = {l: tuple(next((r["seq_hash"] for r in rows
                          if r["variant"] == l and (r["fid"], r["seed"]) == c), None) for c in cases)
           for l in labels}
    classes = {}
    for l, s in sig.items():
        classes.setdefault(s, []).append(l)
    lines = [f"Duplicate audit {strategy}: n={n} pop={pop} n_gen={n_gen} fids={fids} seeds={seeds}",
             f"variants={len(labels)}  distinct fingerprints={len(classes)}", "",
             "Identical classes (same call sequence in every case):"]
    for k, (s, members) in enumerate(sorted(classes.items(), key=lambda kv: kv[1])):
        lines.append(f"  class {k + 1}: {', '.join(members)}")
    lines += ["", "Near-identical pairs across classes (earliest divergence generation, min over cases):"]
    reps = [m[0] for m in classes.values()]
    for i in range(len(reps)):
        for j in range(i + 1, len(reps)):
            divs = []
            for c in cases:
                a, b = store.get((reps[i],) + c), store.get((reps[j],) + c)
                if a is None or b is None:
                    continue
                d = first_divergence(a, b)
                divs.append(d if d is not None else 10 ** 9)
            if divs and min(divs) >= pop:
                lines.append(f"  {reps[i]} ~ {reps[j]}: first divergence at call {min(divs)} "
                             f"(generation {min(divs) // pop})")
    txt = "\n".join(lines)
    with open(os.path.join(out_dir, f"duplicate_equivalence_{strategy}.txt"), "w") as fh:
        fh.write(txt + "\n")
    print(txt)
    print(f"Wrote {csv_path}")
    print("Done.")


if __name__ == "__main__":
    main()
