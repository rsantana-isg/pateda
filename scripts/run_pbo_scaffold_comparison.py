"""
Run ONE algorithm (JT Scaffold Variant, P3, or GOMEA) on ONE PBO problem (single cluster process).

Designed for SLURM: each process handles one (algorithm, function, dimension, pop_size)
combination and executes ``n_runs`` consecutive seeds (``seed, seed+1, ..., seed+n_runs-1``)
so that all runs of the same combination land in the same IOH data folder.

Every process writes to its OWN folder (the IOH ``Analyzer`` logger cannot share a
folder between concurrent processes)::

    results/pbo_scaffold_cluster/{ALG}_f{FID}_dim{DIM}_p{POP}_s{SEED}/

The algorithm name stored inside the IOH metadata is ``{ALG}_p{POP}``, so
``iohinspector`` (and ``analyze_pbo_results.py``) merges all folders of one
algorithm configuration automatically when analyzing jointly::

    python3 scripts/analyze_pbo_results.py results/pbo_scaffold_cluster

If the output folder already exists the process exits immediately (idempotent,
safe to re-launch).

Usage (positional arguments, seed first):
    python3 scripts/run_pbo_scaffold_comparison.py seed n_runs algorithm fid dim pop_size n_gen [sel_ratio] [out_root]

Example:
    python3 scripts/run_pbo_scaffold_comparison.py 1 5 jt_scaffold_accumbp_gtest 1 16 160 100 0.5
    python3 scripts/run_pbo_scaffold_comparison.py 1 5 gomea 1 16 160 100 0.5
    python3 scripts/run_pbo_scaffold_comparison.py 1 5 p3 1 16 160 100 0.5
"""

import os
import sys
import time
import ctypes
import subprocess
import numpy as np
import ioh

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
if _ROOT not in sys.path:
    sys.path.insert(1, _ROOT)

# Ensure external_code/GOMEA-dev is on sys.path
_GOMEA_DIR = os.path.join(_ROOT, "external_code", "GOMEA-dev")
if _GOMEA_DIR not in sys.path:
    sys.path.insert(0, _GOMEA_DIR)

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

# Registry of the 19 JT Scaffold algorithms
SCAFFOLD_REGISTRY = {
    # Baseline
    "jt_scaffold_direct":               JT_Scaffold_Direct,
    # Original 14 variants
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
    # 4 hybrid & advanced variants
    "jt_scaffold_accumnmi_gtest":       JT_Scaffold_AccumNMI_GTest,
    "jt_scaffold_mpc_clique_gom":       JT_Scaffold_MPC_Clique_GOM,
    "jt_scaffold_mpc_diagnosed_accumbp": JT_Scaffold_MPC_Diagnosed_AccumBP,
    "jt_scaffold_omnibus":              JT_Scaffold_Omnibus,
}

INSTANCE = 1
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_ROOT = os.path.abspath(
    os.path.join(SCRIPT_DIR, os.pardir, "results", "pbo_scaffold_cluster")
)


def make_fitness(problem):
    """Wrap an IOH problem as a callable fitness function (one call = one eval)."""
    def fitness(solution):
        return float(problem(np.asarray(solution, dtype=int)))
    return fitness


def get_target_optimum(problem):
    """Retrieve known target optimum fitness if available."""
    if hasattr(problem, "optimum") and problem.optimum is not None:
        opt_y = getattr(problem.optimum, "y", None)
        if opt_y is not None and not (np.isinf(opt_y) or np.isnan(opt_y)):
            return float(opt_y)
    return 1e9


# =====================================================================
# P3 C++ Bridge Setup
# =====================================================================
_LIBP3 = None
EVAL_CB = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p)

P3_BRIDGE_CPP_CODE = r"""#include "Configuration.h"
#include "Evaluation.h"
#include "MiddleLayer.h"
#include "Pyramid.h"
#include "Util.h"
#include <vector>
#include <memory>
#include <iostream>

using std::vector;
using std::shared_ptr;

class CallbackEvaluator : public Evaluator {
 public:
  typedef double (*EvalCallback)(const int* bits, int length, void* user_data);
  EvalCallback cb;
  void* user_data;
  int length;

  CallbackEvaluator(EvalCallback cb, void* user_data, int length)
      : cb(cb), user_data(user_data), length(length) {}

  float evaluate(const vector<bool>& solution) override {
    std::vector<int> bits(solution.size());
    for (size_t i = 0; i < solution.size(); ++i) {
      bits[i] = solution[i] ? 1 : 0;
    }
    return (float)cb(bits.data(), (int)bits.size(), user_data);
  }
};

extern "C" {
  void run_p3_callback(
      const char* default_cfg_path,
      const char* p3_cfg_path,
      int length,
      int seed,
      int eval_limit,
      double fitness_limit,
      double (*eval_cb)(const int* bits, int length, void* user_data),
      void* user_data,
      double* out_best_fitness,
      int* out_evaluations
  ) {
    Configuration config;
    if (default_cfg_path && default_cfg_path[0]) {
      config.parse((char*)default_cfg_path);
    }
    if (p3_cfg_path && p3_cfg_path[0]) {
      config.parse((char*)p3_cfg_path);
    }

    config.set<int>("length", length);
    config.set<int>("eval_limit", eval_limit);
    config.set<float>("fitness_limit", (float)fitness_limit);
    config.set<int>("seed", seed);

    Random rand(seed);
    shared_ptr<Evaluator> actual_problem = std::make_shared<CallbackEvaluator>(eval_cb, user_data, length);
    shared_ptr<Middle_Layer> recorder(new Middle_Layer(config, actual_problem));
    recorder->results.start_clock();
    auto optimizer = Pyramid::create(rand, std::static_pointer_cast<Evaluator>(recorder), config);

    bool improvement_possible = true;
    while (recorder->best_fitness < fitness_limit && recorder->evaluations < (size_t)eval_limit && improvement_possible) {
      improvement_possible = optimizer->iterate();
    }
    *out_best_fitness = recorder->best_fitness;
    *out_evaluations = (int)recorder->evaluations;
  }
}
"""


def ensure_p3_library() -> ctypes.CDLL:
    """Load or compile libp3.so on the fly."""
    global _LIBP3
    if _LIBP3 is not None:
        return _LIBP3

    p3_dir = os.path.join(_ROOT, "external_code", "P3_Code", "FastEfficientP3-master")
    so_path = os.path.join(p3_dir, "libp3.so")

    if not os.path.exists(so_path):
        print(f"Compiling libp3.so at {p3_dir}...")
        bridge_cpp = os.path.join(p3_dir, "src", "p3_bridge.cpp")
        if not os.path.exists(bridge_cpp):
            os.makedirs(os.path.dirname(bridge_cpp), exist_ok=True)
            with open(bridge_cpp, "w") as f:
                f.write(P3_BRIDGE_CPP_CODE)
        cpp_files = [
            "Configuration.cpp", "Evaluation.cpp", "Experiments.cpp", "HBOA.cpp",
            "HillCimb.cpp", "LTGA.cpp", "LambdaLambda.cpp", "MiddleLayer.cpp",
            "OptimizationCollection.cpp", "Popless.cpp", "Population.cpp",
            "Pyramid.cpp", "RandomRestartHC.cpp", "Record.cpp", "Util.cpp",
            "p3_bridge.cpp"
        ]
        cmd = [
            "g++", "-O3", "-fPIC", "-shared", "-std=c++11", "-Isrc"
        ] + [os.path.join("src", f) for f in cpp_files] + ["-o", "libp3.so"]
        subprocess.check_call(cmd, cwd=p3_dir)

    libp3 = ctypes.CDLL(so_path)
    libp3.run_p3_callback.argtypes = [
        ctypes.c_char_p,                 # default_cfg_path
        ctypes.c_char_p,                 # p3_cfg_path
        ctypes.c_int,                    # length
        ctypes.c_int,                    # seed
        ctypes.c_int,                    # eval_limit
        ctypes.c_double,                 # fitness_limit
        EVAL_CB,                         # eval_cb
        ctypes.c_void_p,                 # user_data
        ctypes.POINTER(ctypes.c_double), # out_best_fitness
        ctypes.POINTER(ctypes.c_int)     # out_evaluations
    ]
    libp3.run_p3_callback.restype = None
    _LIBP3 = libp3
    return _LIBP3


def run_p3(problem, dim: int, seed: int, eval_limit: int):
    """Run Brian Goldman's P3 solver on an IOH problem."""
    libp3 = ensure_p3_library()
    p3_dir = os.path.join(_ROOT, "external_code", "P3_Code", "FastEfficientP3-master")
    cfg_def = os.path.join(p3_dir, "config", "default.cfg").encode("utf-8")
    cfg_p3 = os.path.join(p3_dir, "config", "p3.cfg").encode("utf-8")

    def eval_py(bits_ptr, length, user_data):
        bits = [bits_ptr[i] for i in range(length)]
        return float(problem(bits))

    cb_func = EVAL_CB(eval_py)
    best_fit = ctypes.c_double(0.0)
    evals_used = ctypes.c_int(0)
    target = get_target_optimum(problem)

    libp3.run_p3_callback(
        cfg_def, cfg_p3, dim, seed, eval_limit, target,
        cb_func, None, ctypes.byref(best_fit), ctypes.byref(evals_used)
    )


# =====================================================================
# GOMEA Setup
# =====================================================================
def run_gomea(problem, dim: int, seed: int, pop_size: int, eval_limit: int, filtered: bool = False):
    """Run Discrete LT-GOMEA on an IOH problem."""
    import gomea

    class IOHGOMEAProblem(gomea.fitness.BBOFitnessFunctionDiscrete):
        def __new__(cls, ioh_prob, length, value_to_reach=1e9):
            inst = super().__new__(cls, length, value_to_reach=value_to_reach)
            inst.ioh_prob = ioh_prob
            return inst

        def objective_function(self, obj_index, variables):
            return float(self.ioh_prob([int(v) for v in variables]))

    target = get_target_optimum(problem)
    fit = IOHGOMEAProblem(problem, dim, value_to_reach=target)
    measure = "NMI" if filtered else "MI"
    lm = gomea.linkage.LinkageTree(similarity_measure=measure, filtered=filtered)

    dgom = gomea.DiscreteGOMEA(
        fitness=fit,
        linkage_model=lm,
        random_seed=seed,
        max_number_of_evaluations=eval_limit,
        base_population_size=pop_size,
        max_number_of_populations=1,
    )
    dgom.run()


# =====================================================================
# Main Process Entrypoint
# =====================================================================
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

    # Identify solver type
    is_p3 = alg_lower in ("p3", "pyramid")
    is_gomea = alg_lower in ("gomea", "gom_lt", "lt_gomea")
    is_gom_flt = alg_lower in ("gom_flt", "filtered_lt_gomea")
    is_scaffold = alg_lower in SCAFFOLD_REGISTRY

    if not (is_p3 or is_gomea or is_gom_flt or is_scaffold):
        known = sorted(list(SCAFFOLD_REGISTRY.keys()) + ["p3", "gomea", "gom_lt", "gom_flt"])
        raise ValueError(f"Unknown algorithm '{alg_arg}'. Known: {known}")

    canonical_alg_name = (
        "P3" if is_p3
        else "LT_GOMEA" if is_gomea
        else "FLT_GOMEA" if is_gom_flt
        else alg_lower
    )

    print(f"=======================================================")
    print(f"PBO Benchmark Worker: {canonical_alg_name}")
    print(f"Base Seed:            {myseed} (runs {seeds})")
    print(f"Function:             f{fid}")
    print(f"Dimension:            {dim}")
    print(f"Instance:             {INSTANCE}")
    print(f"Population Size:      {pop_size}")
    print(f"Generations:          {n_gen}")
    print(f"Selection Ratio:      {sel_ratio}")
    print(f"Budget per run:       {budget_per_run} evaluations")
    print(f"=======================================================")

    folder_name = f"{canonical_alg_name}_f{fid}_dim{dim}_p{pop_size}_s{myseed}"
    out_folder = os.path.join(output_root, folder_name)
    if os.path.exists(out_folder):
        json_files = [f for f in os.listdir(out_folder) if f.startswith("IOHprofiler_f") and f.endswith(".json")]
        if json_files:
            print(f"Output folder already exists and is complete, skipping: {out_folder}")
            return
        else:
            print(f"Removing incomplete/crashed previous folder: {out_folder}")
            import shutil
            shutil.rmtree(out_folder, ignore_errors=True)

    os.makedirs(output_root, exist_ok=True)
    print(f"Output folder:        {out_folder}")

    # Algorithm identifier in IOH metadata includes pop_size for joint multi-size analysis
    algorithm_tag = f"{canonical_alg_name}_p{pop_size}"

    logger = ioh.logger.Analyzer(
        triggers=[ioh.logger.trigger.ON_IMPROVEMENT],
        root=output_root,
        folder_name=folder_name,
        algorithm_name=algorithm_tag,
        algorithm_info=f"pop={pop_size} gen={n_gen} sel={sel_ratio} budget={budget_per_run}",
    )

    problem = ioh.get_problem(
        fid,
        instance=INSTANCE,
        dimension=dim,
        problem_class=ioh.ProblemClass.PBO,
    )
    problem.attach_logger(logger)

    for seed in seeds:
        t0 = time.time()
        if is_p3:
            run_p3(problem, dim=dim, seed=seed, eval_limit=budget_per_run)
        elif is_gomea:
            run_gomea(problem, dim=dim, seed=seed, pop_size=pop_size, eval_limit=budget_per_run, filtered=False)
        elif is_gom_flt:
            run_gomea(problem, dim=dim, seed=seed, pop_size=pop_size, eval_limit=budget_per_run, filtered=True)
        else:
            alg_cls = SCAFFOLD_REGISTRY[alg_lower]
            alg = alg_cls(
                n_vars=dim,
                cardinality=2,
                fitness_func=make_fitness(problem),
                pop_size=pop_size,
                n_gen=n_gen,
                selection_ratio=sel_ratio,
                random_seed=seed,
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
