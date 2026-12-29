"""
Benchmark: MN-FDA order-0 vs order-1 (PC-style CI-pruned) parent restriction.

Thread B / bullet B1 of ``docs/pateda_research_reconstruction.md`` identifies
that pairwise MI cannot detect higher-order (3/5-way) trap deception, which
limits MN-FDA's scalability.  This script compares the two parent-restriction
variants of ``LearnMNFDA`` on the deceptive-3 and trap-5 functions:

  * order 0 -- keep the ``k`` strongest-MI significant neighbours (current);
  * order 1 -- additionally prune, among the ``2k`` strongest-MI candidates, any
    candidate that is conditionally independent of the variable given an
    already-selected parent (``X_i perp X_q | X_s``), with a shared cache of the
    conditional-independence tests.

For each (function, n) it reports the mean best fitness, the success rate
(fraction of runs that reach the optimum) and the wall-clock time, so the
quality gain of order 1 can be weighed against its extra cost.

Run:
    python3.11 examples/12_research_studies/mn_fda/mnfda_order1_ci_benchmark.py            # default sweep
    python3.11 examples/12_research_studies/mn_fda/mnfda_order1_ci_benchmark.py 30 8       # n=30, 8 seeds
"""

import os
import sys
import time

# Keep each parallel worker single-threaded so N_JOBS processes do not
# oversubscribe the BLAS/OpenMP thread pools (set before numpy is imported).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

try:
    from joblib import Parallel, delayed
    _HAVE_JOBLIB = True
except ImportError:  # pragma: no cover - joblib optional
    _HAVE_JOBLIB = False

from pateda.algorithms.discrete import MNFDA
from pateda.local_optimization.hill_climbing import (
    FirstImprovementHillClimber, StochasticHillClimber)
from pateda.functions.discrete_binary.toy_functions.deceptive import deceptive3
from pateda.functions.discrete_binary.toy_functions.trap import trap_n

# Climber selection: "first" (first-improvement, O(n) per step, best for small n)
# or "rmhc" (random-mutation hill climbing, O(1) per step, scales to large n).
HC_KIND = os.environ.get("HC_KIND", "first")


# --- problem definitions: (name, objective, block size, optimum-per-n) --------
def _optimum(objective, n_vars):
    """Global optimum value (all-ones is optimal for both trap and deceptive)."""
    return float(objective(np.ones(n_vars, dtype=int)))


PROBLEMS = {
    "deceptive3": (deceptive3, 3),
    "trap5": (lambda x: trap_n(x, n_trap=5), 5),
}


def run_variant(objective, n_vars, order, pop_size, n_gen, seed, hc_budget=0):
    """One MN-FDA run; returns (best_fitness, elapsed_seconds).

    ``hc_budget > 0`` attaches a first-improvement hill climber (that many
    fitness evaluations per solution) applied to the whole population each
    generation, concentrating it to strengthen the dependency signal.
    """
    local_opt = None
    if hc_budget > 0:
        climber = (StochasticHillClimber if HC_KIND == "rmhc"
                   else FirstImprovementHillClimber)
        local_opt = climber(subset_fraction=1.0, per_solution_budget=hc_budget)
    alg = MNFDA(
        n_vars=n_vars,
        cardinality=2,
        fitness_func=objective,
        pop_size=pop_size,
        n_gen=n_gen,
        selection_ratio=0.5,
        elitism=True,
        max_clique_size=6,
        max_neighborhood=6,
        order=order,
        random_seed=seed,
        local_opt=local_opt,
    )
    t0 = time.perf_counter()
    stats, _ = alg.run(verbose=False)
    elapsed = time.perf_counter() - t0
    return float(stats.best_fitness_overall), elapsed


def benchmark(n_vars, n_seeds, pop_size=None, n_gen=60, base_seed=111,
              n_jobs=None, hc_budget=0):
    if pop_size is None:
        pop_size = max(400, 20 * n_vars)
    if n_jobs is None:
        n_jobs = min(10, os.cpu_count() or 1)
    seeds = list(range(base_seed, base_seed + n_seeds))
    problems = [(name, obj, block) for name, (obj, block) in PROBLEMS.items()
                if n_vars % block == 0]

    # Flatten all (function, order, seed) runs so they parallelise across CPUs.
    tasks = [(name, obj, order, s)
             for (name, obj, _b) in problems
             for order in (0, 1)
             for s in seeds]

    def _one(name, obj, order, s):
        best, elapsed = run_variant(obj, n_vars, order, pop_size, n_gen, s,
                                    hc_budget=hc_budget)
        return name, order, best, elapsed

    t_wall = time.perf_counter()
    if _HAVE_JOBLIB and n_jobs > 1:
        results = Parallel(n_jobs=n_jobs)(
            delayed(_one)(*t) for t in tasks)
    else:
        results = [_one(*t) for t in tasks]
    t_wall = time.perf_counter() - t_wall

    hc_note = f"  HC={hc_budget}" if hc_budget else "  HC=off"
    print(f"\n{'='*74}")
    print(f"MN-FDA order-0 vs order-1  |  n={n_vars}  pop={pop_size}  "
          f"gen={n_gen}  seeds={n_seeds}{hc_note}  (n_jobs={n_jobs}, "
          f"wall={t_wall:.1f}s)")
    print(f"{'='*74}")
    header = (f"{'function':<12}{'order':>6}{'best mean':>12}{'best std':>10}"
              f"{'success':>10}{'time(s)':>10}")
    print(header)
    print("-" * len(header))

    for name, obj, block in problems:
        opt = _optimum(obj, n_vars)
        summary = {}
        for order in (0, 1):
            rows = [(b, e) for (nm, o, b, e) in results
                    if nm == name and o == order]
            bests = np.array([b for b, _ in rows])
            times = np.array([e for _, e in rows])
            success = float(np.mean(np.isclose(bests, opt)))
            summary[order] = (bests.mean(), bests.std(), success, times.mean())
            print(f"{name:<12}{order:>6}{bests.mean():>12.3f}{bests.std():>10.3f}"
                  f"{success:>10.2f}{times.mean():>10.3f}")
        d_fit = summary[1][0] - summary[0][0]
        d_time = summary[1][3] / summary[0][3] if summary[0][3] > 0 else float("nan")
        print(f"{'':<12}{'Δ(1-0)':>6}{d_fit:>12.3f}{'':>10}"
              f"{summary[1][2]-summary[0][2]:>10.2f}{d_time:>9.2f}x")
        print(f"{'':<12}(optimum = {opt:.1f})")
    print()


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        # args: n  n_seeds  [pop]  [n_gen]  [hc_budget]
        n = int(sys.argv[1])
        seeds = int(sys.argv[2])
        pop = int(sys.argv[3]) if len(sys.argv) >= 4 else None
        n_gen = int(sys.argv[4]) if len(sys.argv) >= 5 else 60
        hc = int(sys.argv[5]) if len(sys.argv) >= 6 else 0
        benchmark(n, seeds, pop_size=pop, n_gen=n_gen, hc_budget=hc)
    else:
        # default sweep: small (well within reach) and larger (deception bites)
        for n in (30, 60):
            benchmark(n, n_seeds=5, pop_size=1000, n_gen=50)
