"""
Pareto archive, non-dominated selection and hypervolume tracking (User Guide, Secs. 8.3-8.5)

A bi-objective EDA is assembled exactly like a single-objective one; only the selection (and
the bookkeeping of the best solutions) changes.  This example optimizes the classical
bi-objective LOTZ problem (maximize the number of leading ones *and* of trailing zeros of a
bit string; the Pareto front has n + 1 points) with a UMDA whose selection is

* ``NonDominatedSelection`` -- keeps the non-dominated individuals (completed with the next
  fronts up to a minimum selection size), and then reports

* the ``ParetoArchive`` that accumulates the non-dominated solutions found in *all*
  generations (an EDA population alone forgets them), and
* the ``MultiObjectiveTracker`` that records the hypervolume (and IGD, when a reference front is given) of every
  generation.

Run:
    python3 pareto_archive_and_tracker.py [n_vars]

References:
    K. Deb, A. Pratap, S. Agarwal, T. Meyarivan (2002). A fast and elitist multiobjective
        genetic algorithm: NSGA-II. IEEE Trans. Evol. Comput. 6(2).
    N. Khan, D. E. Goldberg, M. Pelikan (2002). Multi-objective Bayesian optimization
        algorithm. GECCO 2002.
    M. Laumanns, L. Thiele, E. Zitzler (2004). Running time analysis of multiobjective
        evolutionary algorithms on pseudo-Boolean functions (LOTZ). IEEE Trans. Evol. Comput. 8(2).
"""
import sys
import numpy as np

from pateda import EDA, EDAComponents
from pateda.core.components import CacheConfig
from pateda.seeding import RandomInit
from pateda.selection import NonDominatedSelection
from pateda.learning import LearnUMDA
from pateda.sampling import SampleFDA
from pateda.replacement import ElitistReplacement
from pateda.stop_conditions import MaxGenerations
from pateda.multiobjective import ParetoArchive, hypervolume
from pateda.statistics import MultiObjectiveTracker


def lotz(x):
    """Leading ones / trailing zeros (both maximized)."""
    n = len(x)
    lead = 0
    while lead < n and x[lead] == 1:
        lead += 1
    trail = 0
    while trail < n and x[n - 1 - trail] == 0:
        trail += 1
    return np.array([lead, trail], dtype=float)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    pop, n_gen = 300, 40

    comp = EDAComponents(
        seeding=RandomInit(),
        selection=NonDominatedSelection(maximize=True, min_select=pop // 2),
        learning=LearnUMDA(alpha=1.0),
        sampling=SampleFDA(n_samples=pop),
        replacement=ElitistReplacement(),
        stop_condition=MaxGenerations(n_gen),
    )
    eda = EDA(pop_size=pop, n_vars=n, fitness_func=lotz, cardinality=np.full(n, 2),
              components=comp, random_seed=11)
    _, cache = eda.run(cache_config=CacheConfig(cache_populations=True, cache_fitness=True))

    # Offline bookkeeping from the cached populations
    archive = ParetoArchive(maximize=True)
    tracker = MultiObjectiveTracker(reference_point=np.array([-1.0, -1.0]), maximize=True)
    hv = []
    for g, (P, F) in enumerate(zip(cache.populations, cache.fitness_values)):
        archive.add_population(P, F)
        hv.append(tracker.collect(g, P, F)["hypervolume"])   # metrics of this generation

    sols, objs = archive.get_front()
    print(f"LOTZ n = {n}: the true Pareto front has {n + 1} points")
    print(f"Archive after {len(cache.populations)} generations: {len(sols)} non-dominated solutions")
    print("Objective vectors found (leading ones, trailing zeros):")
    print("  " + " ".join(f"({int(a)},{int(b)})" for a, b in sorted(map(tuple, objs))))
    print("\ngen   hypervolume (reference point (-1, -1))")
    for g in range(0, len(hv), 8):
        print(f"{g:>3}   {hv[g]:.2f}")
    ref = np.array([-1.0, -1.0])
    print(f"\nHypervolume of the final population front : {hv[-1]:.2f}")
    print(f"Hypervolume of the archive (all generations): "
          f"{hypervolume(objs, ref, maximize=True):.2f}   "
          f"(the population alone loses diversity, the archive keeps the best trade-offs)")
