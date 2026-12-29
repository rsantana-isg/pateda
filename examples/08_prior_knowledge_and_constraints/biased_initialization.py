"""
Biased initialization: using a-priori knowledge to seed the population (User Guide, Sec. 10.3)

Domain knowledge about which values are plausible can be injected through the *seeding*
component.  pateda offers two biased seeders:

* ``BiasInit``          -- every binary variable is 1 with the same probability ``p``
                           (passed as ``seed(..., p=0.8)``), and
* ``ProbabilisticInit`` -- an arbitrary per-variable categorical prior (any cardinality).

The example optimizes a 60-bit "hidden pattern" problem under a *tight* budget (small
population, few generations).  The prior is a noisy hint about the pattern that is correct
for 80% of the first half of the variables and uninformative elsewhere.  We compare random
seeding with the two biased seeders, and report the quality of the initial population and
the best fitness found.

Run:
    python3 biased_initialization.py [n_runs]

References:
    P. Larranaga and J. A. Lozano (eds.) (2002). Estimation of Distribution Algorithms. A New
        Tool for Evolutionary Computation. Kluwer.
    R. Santana, P. Larranaga, J. A. Lozano (2007). The role of a priori information in the
        minimization of contact potentials by means of estimation of distribution
        algorithms. EvoBIO 2007.
"""
import sys
import numpy as np

from pateda import EDA, EDAComponents
from pateda.seeding import RandomInit, BiasInit, ProbabilisticInit
from pateda.selection import TruncationSelection
from pateda.learning import LearnUMDA
from pateda.sampling import SampleFDA
from pateda.replacement import ElitistReplacement
from pateda.stop_conditions import MaxGenerations

N_VARS, POP, N_GEN = 60, 40, 8


def make_problem(rng):
    pattern = rng.integers(0, 2, N_VARS)
    return pattern, (lambda x: float(np.sum(x == pattern)))


def noisy_prior(pattern, rng, accuracy=0.8, informed=N_VARS // 2):
    """Per-variable prior: points to the true value with prob. `accuracy` on informed vars."""
    probs = []
    for i in range(N_VARS):
        p1 = 0.5
        if i < informed:
            p1 = accuracy if pattern[i] == 1 else 1 - accuracy
        probs.append(np.array([1 - p1, p1]))
    return probs


def run(seeder, seeding_params, fitness, seed):
    comp = EDAComponents(
        seeding=seeder,
        seeding_params=seeding_params,       # forwarded to seeder.seed(..., **seeding_params)
        selection=TruncationSelection(ratio=0.5),
        learning=LearnUMDA(alpha=1.0),
        sampling=SampleFDA(n_samples=POP),
        replacement=ElitistReplacement(),
        stop_condition=MaxGenerations(N_GEN),
    )
    eda = EDA(pop_size=POP, n_vars=N_VARS, fitness_func=fitness,
              cardinality=np.full(N_VARS, 2), components=comp, random_seed=seed)
    stats, _ = eda.run(verbose=False)
    return stats.best_fitness[0], stats.best_fitness_overall


if __name__ == "__main__":
    n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    rows = {"RandomInit": [], "BiasInit (p=0.7)": [], "ProbabilisticInit (noisy hint)": []}
    for r in range(n_runs):
        rng = np.random.default_rng(1000 + r)
        pattern, fitness = make_problem(rng)
        configs = {
            "RandomInit": (RandomInit(), {}),
            # global bias: P(x_i = 1) = 0.7 for every variable
            "BiasInit (p=0.7)": (BiasInit(), {"p": 0.7}),
            # per-variable prior (here: a noisy hint about the hidden pattern)
            "ProbabilisticInit (noisy hint)": (ProbabilisticInit(), {"probs": noisy_prior(pattern, rng)}),
        }
        for name, (sd, sp) in configs.items():
            rows[name].append(run(sd, sp, fitness, 7000 + r))

    print(f"Hidden-pattern problem, n = {N_VARS}, population = {POP}, generations = {N_GEN}, "
          f"runs = {n_runs}\n")
    print(f"{'Seeding':<34}{'best at gen 0':>15}{'best final':>13}")
    print("-" * 62)
    for name, vals in rows.items():
        a = np.array(vals)
        print(f"{name:<34}{a[:, 0].mean():>15.2f}{a[:, 1].mean():>13.2f}")
