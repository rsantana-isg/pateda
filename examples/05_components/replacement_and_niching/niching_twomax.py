"""
Niching replacement and multimodal EDAs (User Guide, Sec. 6.3)

TwoMax has two global optima, the all-ones and the all-zeros strings, and a deceptive valley
between them.  Keeping *both* optima in the population needs two ingredients:

1. a replacement strategy that preserves diversity -- Restricted Tournament Replacement
   (RTR; Harik, 1995), Deterministic Crowding (Mahfoud, 1995) or clustering-based
   replacement -- instead of plain elitism; and
2. a probabilistic model that can represent several modes -- a single univariate model
   averages the two optima and sampling from it cannot keep them apart, whereas a mixture
   of trees (MT-EDA) has one component per mode.

The script crosses {UMDA, mixture of trees} with {elitist, RTR, deterministic crowding} and
counts the runs whose final population still contains individuals close to both optima.

Run:
    python3 niching_twomax.py [n_runs]

References:
    G. R. Harik (1995). Finding multimodal solutions using restricted tournament selection.
        ICGA 1995.
    S. W. Mahfoud (1995). Niching methods for genetic algorithms. PhD thesis, UIUC.
    R. Santana, A. Ochoa, M. R. Soto (2001). The mixture of trees factorized distribution
        algorithm. GECCO 2001.
    C. F. Lima et al. (2007). Influence of selection and replacement strategies on linkage
        learning in BOA. IEEE CEC 2007.
"""
import io
import sys
import contextlib
import warnings
import numpy as np

from pateda import EDA, EDAComponents
from pateda.core.components import CacheConfig
from pateda.seeding import RandomInit
from pateda.selection import TruncationSelection
from pateda.learning import LearnUMDA
from pateda.learning.mixture_trees import LearnMixtureTrees
from pateda.sampling import SampleFDA
from pateda.sampling.mixture_trees import SampleMixtureTrees
from pateda.replacement import (
    ElitistReplacement, RestrictedTournamentReplacement, DeterministicCrowdingReplacement,
)
from pateda.stop_conditions import MaxGenerations

warnings.filterwarnings("ignore")
N, POP, N_GEN = 30, 100, 30


def twomax(x):
    ones = int(np.sum(x))
    return float(max(ones, N - ones))


def run(model, replacement, seed):
    learning, sampling = ((LearnUMDA(), SampleFDA(n_samples=POP)) if model == "UMDA" else
                          (LearnMixtureTrees(n_components=2), SampleMixtureTrees(n_samples=POP)))
    comp = EDAComponents(seeding=RandomInit(), selection=TruncationSelection(ratio=0.5),
                         learning=learning, sampling=sampling, replacement=replacement,
                         stop_condition=MaxGenerations(N_GEN))
    eda = EDA(pop_size=POP, n_vars=N, fitness_func=twomax, cardinality=np.full(N, 2),
              components=comp, random_seed=seed)
    with contextlib.redirect_stdout(io.StringIO()):          # silence per-generation logging
        _, cache = eda.run(cache_config=CacheConfig(cache_populations=True))
    ones = cache.populations[-1].sum(axis=1)
    return int(np.sum(ones >= N - 3)), int(np.sum(ones <= 3))


if __name__ == "__main__":
    n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    replacements = {
        "elitist": ElitistReplacement,
        "RTR (window 30)": lambda: RestrictedTournamentReplacement(window_size=30),
        "deterministic crowding": DeterministicCrowdingReplacement,
    }
    print(f"TwoMax, n = {N}, population = {POP}, generations = {N_GEN}, runs = {n_runs}")
    print("A run 'keeps both optima' if the final population has individuals within 3 bits of")
    print("the all-ones string and of the all-zeros string.\n")
    print(f"{'Model':<20}{'Replacement':<26}{'both optima kept':>18}")
    print("-" * 64)
    for model in ("UMDA", "Mixture of trees"):
        for rname, rep in replacements.items():
            kept = sum(1 for r in range(n_runs)
                       if all(c > 0 for c in run(model, rep(), r)))
            print(f"{model:<20}{rname:<26}{kept:>14}/{n_runs}")
