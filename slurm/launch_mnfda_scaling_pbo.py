"""
Generate sbatch commands for the MN-FDA scaling experiment on PBO.

Four approaches to improving MN-FDA's MI estimation with limited population:

    Method 1: Accumulated bivariate probs  (MNFDA_ABP_a{20,40,50,60,80})  — 5 variants
    Method 2: Accumulated MI matrix        (MNFDA_AMI_a{20,40,50,60,80})  — 5 variants
    Method 3: External archive, full model (MNFDA_ARC)                    — 1 variant
    Method 4: Archive struct, selected params (MNFDA_ARCS)                — 1 variant
    Baseline: Standard MN-FDA              (MNFDA_k9)                     — 1 variant

Total: 13 algorithms × 25 PBO functions × {16, 64, 625} dimensions.

All use:
    - max_clique_size=9 (treewidth bound k=8)
    - Fitness-proportional selection (FP only)
    - use_ess=True

Per-dimension configuration (matching launch_bn_mnfda_pbo.py):

    n = 16, 64 : pop=200,  n_gen=50,  n_runs=5 (5 seeds in one job)
    n = 625    : pop=1000, n_gen=100, n_runs=1 (5 seeds → 5 jobs)

Grid size: 13 × 25 × (1 + 1 + 5) = 2275 jobs.  Keep ≤ 400 in flight:

    python3 slurm/launch_mnfda_scaling_pbo.py | head -400 | bash
    python3 slurm/launch_mnfda_scaling_pbo.py | sed -n '401,800p' | bash
    ...

After the runs, analyse with::

    python3 scripts/analyze_weighted_pbo_results.py \\
        results/pbo_mnfda_scaling_data results/pbo_mnfda_scaling_analysis
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "scripts"))
from run_mnfda_scaling_pbo import ALGORITHM_NAMES                 # noqa: E402

# Per-dimension run configuration: (pop_size, n_gen, n_runs, seeds).
DIM_CONFIG = {
    16:  dict(pop=200,  n_gen=50,  n_runs=5, seeds=[1]),           # 1 job
    64:  dict(pop=200,  n_gen=50,  n_runs=5, seeds=[1]),           # 1 job
    625: dict(pop=1000, n_gen=100, n_runs=1, seeds=[1, 2, 3, 4, 5]),  # 5 jobs
}

SEL_RATIO = 0.5
FIDS = list(range(1, 26))       # 25 PBO functions
ALGORITHMS = ALGORITHM_NAMES    # 13 algorithms


if __name__ == "__main__":
    try:
        for dim, cfg in DIM_CONFIG.items():
            for fid in FIDS:
                for alg in ALGORITHMS:
                    for seed in cfg["seeds"]:
                        cmd = (f"sbatch slurm/slurm_mnfda_scaling.sh {seed} "
                               f"{cfg['n_runs']} {alg} {fid} {dim} "
                               f"{cfg['pop']} {cfg['n_gen']} {SEL_RATIO}")
                        print(cmd)
    except BrokenPipeError:
        pass
