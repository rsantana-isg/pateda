"""Rule-based structural-class detector over the cheap signatures (see docs/POM_sketch_function_mapping.md).

Usage: python3 scripts/classify_pbo_signatures.py  (reads results/pom_cycle1/pbo_signatures_*_raw.csv)
"""
import glob
import numpy as np
import pandas as pd

TRUTH = {**{f: "A" for f in (1, 3, 4, 5)}, **{f: "B" for f in (8, 9, 10)}, **{f: "C" for f in (6, 7, 24)},
         **{f: "D" for f in (2, 11, 12, 13, 14, 15, 16, 17)}, **{f: "E1" for f in (19, 20, 21)}, 25: "E2",
         **{f: "F" for f in (22, 23)}, 18: "G"}


def classify(r):
    if r.neutral_flip >= 0.85 and r.dead_frac >= 0.85:
        return "D"
    if r.sq_nz_random >= 0.2:
        return "B" if r.star_alphabet <= 2.5 else "G"
    if r.r2_additive >= 0.999:
        return "A"
    if r.compl_invariant >= 0.9:
        return "E1"
    if r.distinct_ratio >= 0.9:
        return "E2"
    if r.r2_additive >= 0.5 and r.neutral_flip < 0.05:
        return "F"
    return "C"


if __name__ == "__main__":
    tot = []
    for f in sorted(glob.glob("results/pom_cycle1/pbo_signatures_*_raw.csv")):
        d = pd.read_csv(f)
        d["pred"] = d.apply(classify, axis=1)
        d["true"] = d.fid.map(TRUTH)
        acc = (d.pred == d.true).mean()
        print(f.split("signatures_")[1][:-8], "accuracy %.3f" % acc)
        bad = d[d.pred != d.true].groupby(["fid", "name", "pred"]).size()
        if len(bad):
            print(bad.to_string())
        tot.append(acc)
    print("mean accuracy %.3f" % np.mean(tot))
