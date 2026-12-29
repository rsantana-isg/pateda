"""
Run ONE JT Scaffold variant on ONE PBO problem with partial sampling + MPC +
parent-offspring replacement + proportional selection weighting + ONLINE UNIVARIATE SEEDING (alpha=0.8)
+ DYNAMIC G-TEST CLIQUES.

Settings hardcoded in this runner:
  - seeding = OnlineUnivariateInit(alpha=0.8, enforce_unique=True)
  - dynamic_cliques = True
  - dynamic_criterion = "gtest"
  - dynamic_alpha = 0.01
  - dynamic_linkage = "average"
  - partial_sampling = True (k=1 clique per individual)
  - mpc = True (MPC injected into offspring)
  - replacement = "parent_offspring" (1-to-1 tournament)
  - selection_weighting = "proportional"
  - forbid_current = True
  - clique_selection = "inverse_entropy"

Usage (positional arguments, seed first):
    python3 scripts/run_pbo_scaffold_partial_online_uv.py seed n_runs algorithm fid dim pop_size n_gen [sel_ratio] [out_root]

Example:
    python3 scripts/run_pbo_scaffold_partial_online_uv.py 1 5 jt_scaffold_accumbp_gtest 1 16 160 100 0.5
"""

import os
import sys
import time
import numpy as np
import ioh

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
if _ROOT not in sys.path:
    sys.path.insert(1, _ROOT)

from pateda import (
    JT_Scaffold_Direct,
    JT_Scaffold_Sparse_GTest,
    JT_Scaffold_AccumBP,
    JT_Scaffold_AccumBP_GTest,
    JT_Scaffold_NMI,
    JT_Scaffold_NMI_GTest,
    JT_Scaffold_LT,
    JT_Scaffold_FLT,
    JT_Scaffold_Active_Probe,
    JT_Scaffold_Active_Probe_Dyn,
    JT_Scaffold_AccumBP_Probe,
    JT_Scaffold_Diag_Clean,
    JT_Scaffold_Epoch,
    JT_Scaffold_MPC_Feedback,
    JT_Scaffold_MPC_Probe,
    JT_Scaffold_AccumNMI_GTest,
    JT_Scaffold_MPC_Clique_GOM,
    JT_Scaffold_MPC_Diagnosed_AccumBP,
    JT_Scaffold_Omnibus,
)
from pateda.seeding import OnlineUnivariateInit

SCAFFOLD_REGISTRY = {
    "jt_scaffold_direct":               JT_Scaffold_Direct,
    "jt_scaffold_sparse_gtest":         JT_Scaffold_Sparse_GTest,
    "jt_scaffold_accumbp":              JT_Scaffold_AccumBP,
    "jt_scaffold_accumbp_gtest":        JT_Scaffold_AccumBP_GTest,
    "jt_scaffold_nmi":                  JT_Scaffold_NMI,
    "jt_scaffold_nmi_gtest":            JT_Scaffold_NMI_GTest,
    "jt_scaffold_lt":                   JT_Scaffold_LT,
    "jt_scaffold_flt":                  JT_Scaffold_FLT,
    "jt_scaffold_active_probe":         JT_Scaffold_Active_Probe,
    "jt_scaffold_active_probe_dyn":     JT_Scaffold_Active_Probe_Dyn,
    "jt_scaffold_accumbp_probe":        JT_Scaffold_AccumBP_Probe,
    "jt_scaffold_diag_clean":           JT_Scaffold_Diag_Clean,
    "jt_scaffold_epoch":                JT_Scaffold_Epoch,
    "jt_scaffold_mpc_feedback":         JT_Scaffold_MPC_Feedback,
    "jt_scaffold_mpc_probe":            JT_Scaffold_MPC_Probe,
    "jt_scaffold_accumnmi_gtest":       JT_Scaffold_AccumNMI_GTest,
    "jt_scaffold_mpc_clique_gom":       JT_Scaffold_MPC_Clique_GOM,
    "jt_scaffold_mpc_diagnosed_accumbp": JT_Scaffold_MPC_Diagnosed_AccumBP,
    "jt_scaffold_omnibus":              JT_Scaffold_Omnibus,
}

INSTANCE = 1
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_ROOT = os.path.abspath(
    os.path.join(SCRIPT_DIR, os.pardir, "results", "pbo_scaffold_partial_online_uv_cluster")
)


def make_fitness(problem):
    def fitness(solution):
        return float(problem(np.asarray(solution, dtype=int)))
    return fitness


def main():
    if len(sys.argv) < 8:
        print(__doc__)
        sys.exit(1)

    myseed = int(sys.argv[1])
    n_runs = int(sys.argv[2])
    alg_arg = sys.argv[3].strip()
    fid = int(sys.argv[4])
    dim = int(sys.argv[5])
    pop_size = int(sys.argv[6])
    n_gen = int(sys.argv[7])
    sel_ratio = float(sys.argv[8]) if len(sys.argv) > 8 else 0.5
    output_root = sys.argv[9] if len(sys.argv) > 9 else DEFAULT_OUTPUT_ROOT

    alg_lower = alg_arg.lower()
    budget_per_run = pop_size * (n_gen + 1)
    seeds = list(range(myseed, myseed + n_runs))

    if alg_lower not in SCAFFOLD_REGISTRY:
        known = sorted(SCAFFOLD_REGISTRY.keys())
        raise ValueError(f"Unknown algorithm '{alg_arg}'. Known: {known}")

    canonical_alg_name = alg_lower

    print(f"=======================================================")
    print(f"PBO Scaffold Partial-Sampling (Online UV α=0.8 + Dynamic G-test): {canonical_alg_name}")
    print(f"Base Seed:            {myseed} (runs {seeds})")
    print(f"Function:             f{fid}")
    print(f"Dimension:            {dim}")
    print(f"Instance:             {INSTANCE}")
    print(f"Population Size:      {pop_size}")
    print(f"Generations:          {n_gen}")
    print(f"Selection Ratio:      {sel_ratio}")
    print(f"Budget per run:       {budget_per_run} evaluations")
    print(f"--- Settings ---")
    print(f"seeding:              OnlineUnivariateInit(alpha=0.8, enforce_unique=True)")
    print(f"dynamic_cliques:      True (criterion=gtest, alpha=0.01, linkage=average)")
    print(f"partial_sampling:     True (k=1)")
    print(f"mpc:                  True")
    print(f"replacement:          parent_offspring")
    print(f"selection_weighting:  proportional")
    print(f"clique_selection:     inverse_entropy")
    print(f"forbid_current:       True")
    print(f"=======================================================")

    folder_name = f"{canonical_alg_name}_f{fid}_dim{dim}_p{pop_size}_s{myseed}"
    out_folder = os.path.join(output_root, folder_name)
    if os.path.exists(out_folder):
        json_files = [f for f in os.listdir(out_folder)
                      if f.startswith("IOHprofiler_f") and f.endswith(".json")]
        if json_files:
            print(f"Output folder already exists and is complete, skipping: {out_folder}")
            return
        else:
            print(f"Removing incomplete/crashed previous folder: {out_folder}")
            import shutil
            shutil.rmtree(out_folder, ignore_errors=True)

    os.makedirs(output_root, exist_ok=True)
    print(f"Output folder:        {out_folder}")

    algorithm_tag = f"{canonical_alg_name}_ouv08_gtest_p{pop_size}"

    logger = ioh.logger.Analyzer(
        triggers=[ioh.logger.trigger.ON_IMPROVEMENT],
        root=output_root,
        folder_name=folder_name,
        algorithm_name=algorithm_tag,
        algorithm_info=(f"pop={pop_size} gen={n_gen} sel={sel_ratio} "
                        f"partial=k1 mpc=True POR proportional dynamic_cliques=gtest seeding=Online_UV_0.8"),
    )

    problem = ioh.get_problem(
        fid,
        instance=INSTANCE,
        dimension=dim,
        problem_class=ioh.ProblemClass.PBO,
    )
    problem.attach_logger(logger)

    alg_cls = SCAFFOLD_REGISTRY[alg_lower]

    for seed in seeds:
        t0 = time.time()
        seeding = OnlineUnivariateInit(alpha=0.8, enforce_unique=True)
        alg = alg_cls(
            n_vars=dim,
            cardinality=2,
            fitness_func=make_fitness(problem),
            pop_size=pop_size,
            n_gen=n_gen,
            selection_ratio=sel_ratio,
            random_seed=seed,
            partial_sampling=1,
            mpc=True,
            replacement="parent_offspring",
            selection_weighting="proportional",
            clique_selection="inverse_entropy",
            forbid_current=True,
            seeding=seeding,
            dynamic_cliques=True,
            dynamic_criterion="gtest",
            dynamic_alpha=0.01,
            dynamic_linkage="average",
        )
        alg.run(verbose=False)

        elapsed = time.time() - t0
        best_val = problem.state.current_best.y
        evals_used = problem.state.evaluations
        print(f"seed={seed:2d}  best={best_val:10.4f}  evals={evals_used:7d}  time={elapsed:6.2f}s")
        problem.reset()

    problem.detach_logger()
    logger.close()
    print("Done.")


if __name__ == "__main__":
    main()
