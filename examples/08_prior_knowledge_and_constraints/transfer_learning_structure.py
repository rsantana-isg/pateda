"""
Transfer learning with EDAs: reusing structure and solutions from a source run (User Guide, Sec. 9.5)

The probabilistic models learned by an EDA contain knowledge about the problem that need not
be discarded when the run ends.  This example shows the two forms of transfer supported by
``pateda.knowledge_extraction.transfer``:

* Structural transfer -- the edges learned along a *source* run are aggregated into an
  edge-frequency matrix (``TransferredStructure.from_models``), saved to disk, reloaded, and
  thresholded into a binary ``interaction_matrix`` that restricts structure learning in a
  *target* run (TreeEDAR).
* Parametric transfer -- the best source solutions are used to warm-start the target
  population (``warm_start_population`` + ``SeedThisPop``).

Source problem: 10 concatenated deceptive-3 blocks.  Target problem: the same blocks (same
dependency structure), but the optimum of three of the blocks is flipped, so the source
solutions are only partially useful and the structure is fully reusable.

Run:
    python3 transfer_learning_structure.py [n_runs]

References:
    R. Santana, A. Mendiburu, J. A. Lozano (2012). Structural transfer using EDAs: an
        application to multi-marker tagging SNP selection. IEEE CEC 2012.
    M. W. Hauschild and M. Pelikan (2012). Transfer learning, soft distance-based bias, and
        the hierarchical BOA. PPSN XII.
"""
import os
import sys
import tempfile
import numpy as np

from pateda import EBNA, EDA, EDAComponents
from pateda.core.components import CacheConfig
from pateda.knowledge_extraction.transfer import TransferredStructure, warm_start_population
from pateda.learning import LearnTreeModelR, LearnTreeModel
from pateda.sampling import SampleFDA
from pateda.seeding import RandomInit, SeedThisPop
from pateda.selection import TruncationSelection
from pateda.replacement import ElitistReplacement
from pateda.stop_conditions import MaxGenerations
from pateda.functions.discrete_binary.toy_functions.additive_decomposable import decep3

N_VARS, POP, N_GEN = 30, 100, 25


def source_fitness(x):
    return decep3(x, overlap=False)


def make_target(flipped_blocks):
    """Same block structure; the optimum of the given blocks is 0-0-0 instead of 1-1-1."""
    mask = np.zeros(N_VARS, dtype=int)
    for b in flipped_blocks:
        mask[3 * b:3 * b + 3] = 1
    return lambda x: decep3(np.bitwise_xor(x, mask), overlap=False)


def learn_source_structure(path):
    """Run EBNA on the source problem, aggregate the learned networks and persist them."""
    alg = EBNA(n_vars=N_VARS, cardinality=2, fitness_func=source_fitness,
               pop_size=1000, n_gen=12, max_parents=2, random_seed=1)
    _, cache = alg.run(cache_config=CacheConfig(cache_models=True, cache_populations=True,
                                                cache_fitness=True))
    ts = TransferredStructure.from_models(cache.models, source="deceptive-3")
    ts.save(path)
    return cache


def run_target(fitness, seed, interaction_matrix=None, warm_pop=None):
    learner = (LearnTreeModelR(interaction_matrix=interaction_matrix)
               if interaction_matrix is not None else LearnTreeModel())
    comp = EDAComponents(
        seeding=SeedThisPop() if warm_pop is not None else RandomInit(),
        seeding_params={"initial_population": warm_pop} if warm_pop is not None else {},
        selection=TruncationSelection(ratio=0.5),
        learning=learner,
        sampling=SampleFDA(n_samples=POP),
        replacement=ElitistReplacement(),
        stop_condition=MaxGenerations(N_GEN),
    )
    eda = EDA(pop_size=POP, n_vars=N_VARS, fitness_func=fitness,
              cardinality=np.full(N_VARS, 2), components=comp, random_seed=seed)
    stats, _ = eda.run(verbose=False)
    return stats.best_fitness_overall


if __name__ == "__main__":
    n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    target = make_target(flipped_blocks=[1, 4, 7])
    optimum = N_VARS / 3

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "source_structure.npz")
        src_cache = learn_source_structure(path)
        ts = TransferredStructure.load(path)          # structure learned on problem A ...
        M = ts.interaction_matrix(threshold=0.3)      # ... becomes an a-priori matrix for B

    true = np.zeros((N_VARS, N_VARS), bool)
    for s in range(0, N_VARS, 3):
        true[s:s + 3, s:s + 3] = True
    np.fill_diagonal(true, False)
    Mb = M.astype(bool)
    print(f"Transferred interaction matrix: {Mb.sum() // 2} edges "
          f"({(Mb & true).sum() // 2} inside true blocks, {(Mb & ~true).sum() // 2} spurious)\n")

    warm = warm_start_population(src_cache.populations, src_cache.fitness_values,
                                 pop_size=POP, fraction=0.5, rng=np.random.default_rng(0))

    configs = {
        "Tree-EDA from scratch": dict(),
        "Structural transfer (TreeEDAR)": dict(interaction_matrix=M),
        "Parametric transfer (warm start)": dict(warm_pop=warm),
        "Structural + parametric": dict(interaction_matrix=M, warm_pop=warm),
    }
    print(f"Target: deceptive-3 with 3 of 10 blocks flipped, optimum = {optimum:.1f}, runs = {n_runs}\n")
    print(f"{'Setting':<36}{'mean best':>10}{'std':>8}")
    print("-" * 54)
    for name, kw in configs.items():
        best = np.array([run_target(target, 500 + r, **kw) for r in range(n_runs)])
        print(f"{name:<36}{best.mean():>10.2f}{best.std():>8.2f}")
