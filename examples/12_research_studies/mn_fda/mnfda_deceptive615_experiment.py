"""Compare MN-FDA variants on deceptive3, n=615, N=10*n, 30 generations, with a
hill-climbing local optimizer (Cython-accelerated first-improvement descent).

Variants compared (all C-accelerated; see mnfda_cython_audit.py):
  * MNFDA test o0 -- MI + significance test, keep k strongest significant (order 0)
  * MNFDA test o1 -- MI + significance test, order-1 CI pruning
  * MNFDA kMI  o0 -- NEW: no test, keep the k highest-MI (order 0)
  * MNFDA kMI  o1 -- NEW: no test, keep 2k highest-MI then order-1 CI filter
  * MNFDA-P (MPC) -- MI + test + most-probable-configuration injection (order 0)

Reports mean best fitness over 5 seeds and mean wall-clock time per variant.
"""
import os, sys, time
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from joblib import Parallel, delayed
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))   # run without installation
from pateda.algorithms.discrete import MNFDA, MNFDAP
from pateda.local_optimization.hill_climbing import FirstImprovementHillClimber
from pateda.functions.discrete_binary.toy_functions.deceptive import deceptive3

N_VARS = int(sys.argv[1]) if len(sys.argv) > 1 else 615
POP    = int(sys.argv[2]) if len(sys.argv) > 2 else 10 * N_VARS
NGEN   = int(sys.argv[3]) if len(sys.argv) > 3 else 30
NSEEDS = int(sys.argv[4]) if len(sys.argv) > 4 else 5
HCBUD  = int(sys.argv[5]) if len(sys.argv) > 5 else 50
KCLIQ, KNBR = 4, 4
BASESEED = 111
OPT = float(deceptive3(np.ones(N_VARS, dtype=int)))

VARIANTS = ["test o0", "test o1", "kMI o0", "kMI o1", "MPC o0"]


def make(name, seed):
    lo = FirstImprovementHillClimber(subset_fraction=1.0, per_solution_budget=HCBUD)
    common = dict(n_vars=N_VARS, cardinality=2, fitness_func=deceptive3,
                  pop_size=POP, n_gen=NGEN, max_clique_size=KCLIQ,
                  max_neighborhood=KNBR, random_seed=seed, local_opt=lo)
    if name == "test o0": return MNFDA(**common, order=0, edge_test=True)
    if name == "test o1": return MNFDA(**common, order=1, edge_test=True)
    if name == "kMI o0":  return MNFDA(**common, order=0, edge_test=False)
    if name == "kMI o1":  return MNFDA(**common, order=1, edge_test=False)
    if name == "MPC o0":  return MNFDAP(**common, order=0, edge_test=True)
    raise ValueError(name)


def run(name, seed):
    t0 = time.perf_counter()
    stats, _ = make(name, seed).run(verbose=False)
    return name, float(stats.best_fitness_overall), time.perf_counter() - t0


if __name__ == "__main__":
    n_jobs = min(10, os.cpu_count() or 1)
    tasks = [(v, s) for v in VARIANTS for s in range(BASESEED, BASESEED + NSEEDS)]
    t0 = time.perf_counter()
    res = Parallel(n_jobs=n_jobs)(delayed(run)(v, s) for v, s in tasks)
    wall = time.perf_counter() - t0
    print(f"deceptive3  n={N_VARS}  N={POP}  gens={NGEN}  seeds={NSEEDS}  "
          f"HC(first-impr, budget={HCBUD})  clique={KCLIQ} k={KNBR}  "
          f"(opt={OPT:.0f}, n_jobs={n_jobs}, wall={wall:.0f}s)")
    print(f"{'variant':<12}{'best mean':>11}{'best std':>10}{'best max':>10}"
          f"{'time(s)':>10}")
    print("-" * 53)
    for v in VARIANTS:
        b = np.array([f for (n, f, _t) in res if n == v])
        t = np.array([tt for (n, _f, tt) in res if n == v])
        print(f"{v:<12}{b.mean():>11.2f}{b.std():>10.2f}{b.max():>10.2f}"
              f"{t.mean():>10.1f}")
