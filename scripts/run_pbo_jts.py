"""
Run ONE JTS configuration (tag) on ONE PBO problem for n_runs seeds.

The configuration tag fully determines the algorithm (see pateda.algorithms.jts):
    jts-L.sparse_gtest-A.0.01-S.hyb-K.1-M.single-R.por-W.prop-RHO.0.5
The evaluation cap is the only stop rule; every learner-side evaluation (diag_clean
ascent, probes) and the MPC rows are charged to it.

Usage (positional arguments, seed first):
    python3 scripts/run_pbo_jts.py seed n_runs tag fid dim pop_size cap_evals [instance] [out_root]

Example:
    python3 scripts/run_pbo_jts.py 1 5 jts-L.nmi-S.part-M.single-R.por-W.prop 19 64 640 64640
"""

import json
import os
import shutil
import sys
import time

import numpy as np
import ioh

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from pateda.algorithms.jts import build_jts, format_tag, parse_tag

DEFAULT_OUTPUT_ROOT = os.path.join(_ROOT, "results", "pbo_jts_cluster")


def make_fitness(problem):
    def fitness(solution):
        return float(problem(np.asarray(solution, dtype=int)))
    return fitness


def _complete(folder, n_runs):
    """A folder is complete iff its IOH JSON holds >= n_runs runs (killed jobs leave fewer)."""
    for f in os.listdir(folder):
        if f.startswith("IOHprofiler_f") and f.endswith(".json"):
            try:
                with open(os.path.join(folder, f)) as fh:
                    d = json.load(fh)
                return sum(len(sc.get("runs", [])) for sc in d.get("scenarios", [])) >= n_runs
            except (OSError, ValueError):
                return False
    return False


def main():
    if len(sys.argv) < 8:
        print(__doc__)
        sys.exit(1)

    myseed = int(sys.argv[1])
    n_runs = int(sys.argv[2])
    tag_arg = sys.argv[3].strip()
    fid = int(sys.argv[4])
    dim = int(sys.argv[5])
    pop_size = int(sys.argv[6])
    cap_evals = int(sys.argv[7])
    instance = int(sys.argv[8]) if len(sys.argv) > 8 else 1
    output_root = sys.argv[9] if len(sys.argv) > 9 else DEFAULT_OUTPUT_ROOT

    cfg = parse_tag(tag_arg)
    tag = format_tag(cfg)
    seeds = list(range(myseed, myseed + n_runs))

    print("=======================================================")
    print(f"PBO JTS worker:       {tag}")
    print(f"Seed:                 {myseed} (runs {seeds})")
    print(f"Function:             f{fid}")
    print(f"Dimension:            {dim}")
    print(f"Instance:             {instance}")
    print(f"Population Size:      {pop_size}")
    print(f"Evaluation cap:       {cap_evals}")
    print(f"Config:               {cfg}")
    print("=======================================================")

    folder_name = f"{tag}_f{fid}_dim{dim}_p{pop_size}_c{cap_evals}_i{instance}_s{myseed}"
    out_folder = os.path.join(output_root, folder_name)
    if os.path.exists(out_folder):
        if _complete(out_folder, n_runs):
            print(f"Output folder already exists and is complete, skipping: {out_folder}")
            print("Done.")
            return
        print(f"Removing incomplete/crashed previous folder: {out_folder}")
        shutil.rmtree(out_folder, ignore_errors=True)

    os.makedirs(output_root, exist_ok=True)
    print(f"Output folder:        {out_folder}")

    logger = ioh.logger.Analyzer(
        triggers=[ioh.logger.trigger.ON_IMPROVEMENT],
        root=output_root,
        folder_name=folder_name,
        algorithm_name=f"{tag}_p{pop_size}",
        algorithm_info=f"{tag} pop={pop_size} cap={cap_evals}",
    )
    problem = ioh.get_problem(fid, instance=instance, dimension=dim,
                              problem_class=ioh.ProblemClass.PBO)
    problem.attach_logger(logger)

    traces = {}
    for seed in seeds:
        t0 = time.time()
        alg = build_jts(cfg, dim, make_fitness(problem), pop_size,
                        cap_evals=cap_evals, seed=seed)
        stats, _ = alg.run(verbose=False)
        elapsed = time.time() - t0
        best_val = problem.state.current_best.y
        evals_used = problem.state.evaluations
        assert evals_used <= cap_evals, (evals_used, cap_evals)
        print(f"seed={seed:3d}  best={best_val:10.4f}  evals={evals_used:8d}  "
              f"gens={alg.generation:5d}  time={elapsed:7.2f}s")
        traces[str(seed)] = {"evals": evals_used, "best": best_val,
                             "generations": alg.generation,
                             "trace": alg.bridge.trace,
                             "learn_trace": alg.bridge.learn_trace,
                             "beta_history": stats.custom.get("beta_history", []),
                             "rho_history": stats.custom.get("rho_history", []),
                             "rtr_acc_history": stats.custom.get("rtr_acc_history", [])}
        problem.reset()

    problem.detach_logger()
    logger.close()
    try:
        with open(os.path.join(out_folder, "jts_trace.json"), "w") as fh:
            json.dump({"tag": tag, "fid": fid, "dim": dim, "pop": pop_size,
                       "cap": cap_evals, "instance": instance, "runs": traces},
                      fh, default=lambda o: None if o is None else float(o))
    except OSError as exc:
        print(f"[warn] could not write trace: {exc}")
    print("Done.")


if __name__ == "__main__":
    main()
