"""
Run ONE MN-FDA scaling variant on ONE PBO problem (single cluster process).

Tests four approaches to improving MN-FDA's MI estimation with limited
population size:

    MNFDA_ABP_a{AA}  — accumulated bivariate probability (EMA alpha=0.AA)
    MNFDA_AMI_a{AA}  — accumulated MI matrix           (EMA alpha=0.AA)
    MNFDA_ARC        — external archive (5×N), full model from archive
    MNFDA_ARCS       — archive structure, selected-pop parameters
    MNFDA_k9         — baseline MN-FDA (max_clique_size=9 => treewidth 8)

All variants use:
    - max_clique_size = 9  (treewidth 8)
    - fitness-proportional selection weighting
    - use_ess = True

Usage (positional, seed first)::

    python3 scripts/run_mnfda_scaling_pbo.py seed n_runs alg fid dim pop_size n_gen [sel_ratio]

Example::

    python3 scripts/run_mnfda_scaling_pbo.py 1 5 MNFDA_ABP_a80 18 64 200 50 0.5
    python3 scripts/run_mnfda_scaling_pbo.py 1 1 MNFDA_ARC     18 625 1000 100 0.5
"""

import os
import sys
import time

import ioh

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "src"))

from pateda import (                                             # noqa: E402
    MNFDA, MNFDAAccumBP, MNFDAAccumMI, MNFDAArchive, MNFDAArchiveStruct,
)

INSTANCE = 1
MAX_CLIQUE_SIZE = 9  # treewidth bound k=8

# ------------------------------------------------------------------
# Algorithm registry: identifier -> (class, extra kwargs)
# ------------------------------------------------------------------
ALGORITHM_BUILDERS = {}

# Baseline
ALGORITHM_BUILDERS["MNFDA_k9"] = (MNFDA, dict(max_clique_size=MAX_CLIQUE_SIZE))

# Method 1: accumulated bivariate probs (5 alpha values)
for _a in [20, 40, 50, 60, 80]:
    ALGORITHM_BUILDERS[f"MNFDA_ABP_a{_a}"] = (
        MNFDAAccumBP,
        dict(max_clique_size=MAX_CLIQUE_SIZE, ema_alpha=_a / 100.0),
    )

# Method 2: accumulated MI (5 alpha values)
for _a in [20, 40, 50, 60, 80]:
    ALGORITHM_BUILDERS[f"MNFDA_AMI_a{_a}"] = (
        MNFDAAccumMI,
        dict(max_clique_size=MAX_CLIQUE_SIZE, ema_alpha=_a / 100.0),
    )

# Method 3: external archive, full model from archive
ALGORITHM_BUILDERS["MNFDA_ARC"] = (
    MNFDAArchive,
    dict(max_clique_size=MAX_CLIQUE_SIZE, archive_multiplier=5,
         weighting_mode="proportional"),
)

# Method 4: archive structure, selected-pop parameters
ALGORITHM_BUILDERS["MNFDA_ARCS"] = (
    MNFDAArchiveStruct,
    dict(max_clique_size=MAX_CLIQUE_SIZE, archive_multiplier=5,
         weighting_mode="proportional"),
)

ALGORITHM_NAMES = list(ALGORITHM_BUILDERS)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_ROOT = os.path.abspath(
    os.path.join(SCRIPT_DIR, os.pardir, "results", "pbo_mnfda_scaling_data")
)


def build_configured_eda(alg, problem, pop_size, n_gen, sel_ratio, seed):
    """Build one MN-FDA scaling variant."""
    if alg not in ALGORITHM_BUILDERS:
        raise ValueError(f"Unknown algorithm '{alg}'. Known: {ALGORITHM_NAMES}")
    cls, extra = ALGORITHM_BUILDERS[alg]
    dim = problem.meta_data.n_variables

    def make_fitness(prob):
        def fn(x):
            return float(prob(x.astype(int).tolist()))
        return fn

    eda_obj = cls(
        n_vars=dim, cardinality=2, fitness_func=make_fitness(problem),
        pop_size=pop_size, n_gen=n_gen, selection_ratio=sel_ratio,
        use_ess=True, random_seed=seed, **extra,
    )
    # All variants use fitness-proportional selection weighting.
    eda_obj._eda.selection_weighting = "proportional"
    return eda_obj


def main():
    if len(sys.argv) < 8:
        print(__doc__)
        sys.exit(1)

    myseed = int(sys.argv[1])
    n_runs = int(sys.argv[2])
    alg = sys.argv[3]
    fid = int(sys.argv[4])
    dim = int(sys.argv[5])
    pop_size = int(sys.argv[6])
    n_gen = int(sys.argv[7])
    sel_ratio = float(sys.argv[8]) if len(sys.argv) > 8 else 0.5

    if alg not in ALGORITHM_NAMES:
        raise ValueError(f"Unknown algorithm '{alg}'. Known: {ALGORITHM_NAMES}")

    seeds = list(range(myseed, myseed + n_runs))
    tag = f"{alg}__FP"      # selection is always FP (fitness proportional)

    print(f"Seed:             {myseed}  (runs {seeds})")
    print(f"Algorithm:        {alg}")
    print(f"Selection method: FP (fitness proportional)")
    print(f"Function:         f{fid}   Dimension: {dim}   Instance: {INSTANCE}")
    print(f"Population Size:  {pop_size}   Generations: {n_gen}   Sel ratio: {sel_ratio}")

    proc_folder = f"{tag}_f{fid}_dim{dim}_s{myseed}"
    out_folder = os.path.join(OUTPUT_ROOT, proc_folder)
    if os.path.exists(out_folder):
        print(f"Output folder already exists, skipping: {out_folder}")
        return
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    print(f"Output folder:    {out_folder}")

    logger = ioh.logger.Analyzer(
        triggers=[ioh.logger.trigger.ON_IMPROVEMENT],
        root=OUTPUT_ROOT, folder_name=proc_folder, algorithm_name=tag,
        algorithm_info=(f"pateda pop={pop_size} gen={n_gen} sel={sel_ratio} "
                        f"method=FP"),
    )
    problem = ioh.get_problem(fid, instance=INSTANCE, dimension=dim,
                              problem_class=ioh.ProblemClass.PBO)
    problem.attach_logger(logger)

    for seed in seeds:
        eda = build_configured_eda(alg, problem, pop_size, n_gen,
                                   sel_ratio, seed)
        t0 = time.time()
        eda.run(verbose=False)
        elapsed = time.time() - t0
        print(f"seed={seed}  best={problem.state.current_best.y:.4f}  "
              f"evals={problem.state.evaluations}  time={elapsed:.2f}s")
        problem.reset()

    problem.detach_logger()
    logger.close()
    print("Done.")


if __name__ == "__main__":
    main()
