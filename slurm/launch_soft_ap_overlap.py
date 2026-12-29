#!/usr/bin/env python3
"""
Print the sbatch commands for the soft-AP optimization experiments
(runner: scripts/run_soft_ap_overlap.py, batch script: slurm/slurm_soft_ap_overlap.sh).

Positional arguments (all optional):

    python3 slurm/launch_soft_ap_overlap.py [first] [count] [extra]

    first   index of the first job to print (default 0)
    count   number of jobs to print (default: all); use it to respect the cap of
            ~400 simultaneous jobs, e.g. 0 400, 400 400, ...
    extra   "ktree" also adds the three k-tree-form soft-AP variants

The script only prints; pipe to bash to submit.  Re-running is safe: the batch script
skips runs whose output file already holds a RESULT line.

Grid (chosen from the pilots in docs / results; see the notes below)
    problem                population sizes                 reason
    ovtrap5-{21..101}      100n, 200n, 400n                 soft AP first solves it at 100n-200n
                                                            (n<=61) and 400n (n=81,101)
    trap5-{60,100}         50n, 100n, 200n                  non-overlapping control: soft AP and
                                                            Aff-EDA both solve it from 50n-100n
    ising-SG_100_{1,2}     1000, 2000, 5000                 targets are best-known values (136, 142);
                                                            success is rare, compare best fitness
    SAT is excluded (no algorithm reached the optimum in the pilot).
    Excluded algorithms: JT_Screen_Random, JT_Scaffold, MN-FDA-G.
"""
import sys
from collections import Counter

SEEDS = range(111, 131)                        # 20 replicates
N_GEN = 100
WEIGHTING = "proportional"
K = 8
OUT_DIR = "results/soft_ap_overlap"
SBATCH = "slurm/slurm_soft_ap_overlap.sh"

ALGORITHMS = [
    "apsoft_graph", "apmargin_graph", "apknn_graph",     # soft AP (this paper)
    "affeda",                                            # hard AP (marginal product model)
    "umda", "tree", "ebna_bic",                          # classical baselines
]
KTREE_VARIANTS = ["apsoft_ktree", "apmargin_ktree", "apknn_ktree"]


def problem_grid():
    """List of (problem, population size) cells."""
    cells = []
    for n in (21, 41, 61, 81, 101):
        cells += [(f"ovtrap5-{n}", f * n) for f in (100, 200, 400)]
    for n in (60, 100):
        cells += [(f"trap5-{n}", f * n) for f in (50, 100, 200)]
    for inst in ("SG_100_1", "SG_100_2"):
        cells += [(f"ising-{inst}", pop) for pop in (1000, 2000, 5000)]
    return cells


def main():
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    count = int(sys.argv[2]) if len(sys.argv) > 2 else None
    algs = list(ALGORITHMS)
    if len(sys.argv) > 3 and sys.argv[3] == "ktree":
        algs += KTREE_VARIANTS

    jobs = []
    per_problem = Counter()
    for seed in SEEDS:
        for problem, pop in problem_grid():
            for alg in algs:
                jobs.append(f"sbatch {SBATCH} {seed} {problem} {pop} {N_GEN} {alg} "
                            f"{WEIGHTING} {K} {OUT_DIR}")
                per_problem[problem.split("-")[0]] += 1
    sel = jobs[first:] if count is None else jobs[first:first + count]
    print(f"# {len(jobs)} jobs in total "
          f"({len(SEEDS)} seeds x {len(problem_grid())} problem/population cells x {len(algs)} algorithms); "
          f"printing {len(sel)} (from index {first})", file=sys.stderr)
    print("# jobs per function: " + ", ".join(f"{k}={v}" for k, v in per_problem.items()),
          file=sys.stderr)
    for line in sel:
        print(line)


if __name__ == "__main__":
    main()
