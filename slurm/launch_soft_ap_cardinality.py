#!/usr/bin/env python3
"""
Print the sbatch commands for the cardinality-scaling experiments: generalized 3-deceptive
function with 1-variable overlap between consecutive blocks, c = 2, 3, 4, 5 values per variable.
(runner: scripts/run_soft_ap_overlap.py, batch script: slurm/slurm_soft_ap_overlap.sh)

Positional arguments (all optional):

    python3 slurm/launch_soft_ap_cardinality.py [first] [count] [extra]

    first   index of the first job to print (default 0)
    count   number of jobs to print (default: all); use it to respect the cap of ~400
            simultaneous jobs, e.g. 0 400, 400 400, ...
    extra   "ktree" also adds the three k-tree-form soft-AP variants

The script only prints; pipe to bash to submit. Re-running is safe: finished jobs are skipped.

Settings kept from the binary experiments (slurm/launch_soft_ap_overlap.py): the same 7 algorithms,
20 seeds (111-130), 100 generations, proportional weighting, JT bound k=8. What changes is the
function (cardinality c) and the populations, which must grow with c: in the pilots
(n=21: 1k-100k, n=41: 2k-50k) the smallest population that solved the problem was
    c=2: <= 500 (all algorithms, both n)            c=3: 1k-5k (n=21), 10k-50k (n=41)
    c=4: 20k-50k (n=21), 50k (n=41)                  c=5: 50k (n=21), none up to 50k (n=41)
so one common population set per n is used, to read scaling off the same columns.

    n=21: populations 2000, 5000, 20000, 50000, 100000
    n=41: populations 10000, 50000, 100000
"""
import sys
from collections import Counter

SEEDS = range(111, 131)                        # 20 replicates
N_GEN = 100
WEIGHTING = "proportional"
K = 8
OUT_DIR = "results/soft_ap_cardinality"
SBATCH = "slurm/slurm_soft_ap_overlap.sh"

CARDINALITIES = (2, 3, 4, 5)
POPULATIONS = {21: (2000, 5000, 20000, 50000, 100000),
               41: (10000, 50000, 100000)}

ALGORITHMS = [
    "apsoft_graph", "apmargin_graph", "apknn_graph",     # soft AP (this paper)
    "affeda",                                            # hard AP (marginal product model)
    "umda", "tree", "ebna_bic",                          # classical baselines
]
KTREE_VARIANTS = ["apsoft_ktree", "apmargin_ktree", "apknn_ktree"]


def cells():
    """(problem, population) cells."""
    out = []
    for n, pops in POPULATIONS.items():
        for c in CARDINALITIES:
            out += [(f"gdecep3ov-{n}-c{c}", pop) for pop in pops]
    return out


def main():
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    count = int(sys.argv[2]) if len(sys.argv) > 2 else None
    algs = list(ALGORITHMS)
    if len(sys.argv) > 3 and sys.argv[3] == "ktree":
        algs += KTREE_VARIANTS

    jobs = []
    per_n = Counter()
    for seed in SEEDS:
        for problem, pop in cells():
            for alg in algs:
                jobs.append(f"sbatch {SBATCH} {seed} {problem} {pop} {N_GEN} {alg} "
                            f"{WEIGHTING} {K} {OUT_DIR}")
                per_n[problem.split("-")[1]] += 1
    sel = jobs[first:] if count is None else jobs[first:first + count]
    print(f"# {len(jobs)} jobs in total "
          f"({len(SEEDS)} seeds x {len(cells())} problem/population cells x {len(algs)} algorithms); "
          f"printing {len(sel)} (from index {first})", file=sys.stderr)
    print("# jobs per n: " + ", ".join(f"n={k}: {v}" for k, v in per_n.items()), file=sys.stderr)
    for line in sel:
        print(line)


if __name__ == "__main__":
    main()
