"""EDA.run keeps the batch ``evaluate_population`` fast path (it used to be hidden by the
evaluation tracker) without breaking evaluation counting or hard budgets."""
import numpy as np

from pateda.algorithms.discrete import UMDA
from pateda.core.components import EDAComponents
from pateda.core.eda import EDA
from pateda.learning.umda import LearnUMDA
from pateda.sampling.fda import SampleFDA
from pateda.seeding import RandomInit
from pateda.selection import TruncationSelection
from pateda.stop_conditions import MaxEvaluations


class CountingOneMax:
    """Per-individual callable that also offers a batch evaluator; records both uses."""
    def __init__(self):
        self.single_calls = 0
        self.batch_calls = 0

    def __call__(self, x):
        self.single_calls += 1
        return float(np.sum(x))

    def evaluate_population(self, pop):
        self.batch_calls += 1
        return np.sum(pop, axis=1).astype(float)


def _eda(f, stop, seed=3):
    comps = EDAComponents(seeding=RandomInit(), selection=TruncationSelection(ratio=0.5),
                          learning=LearnUMDA(), sampling=SampleFDA(n_samples=40),
                          stop_condition=stop)
    return EDA(40, 12, f, np.full(12, 2), comps, random_seed=seed)


def test_batch_path_is_used_inside_run_and_counts_evaluations():
    from pateda.stop_conditions import MaxGenerations
    f = CountingOneMax()
    eda = _eda(f, MaxGenerations(5))
    stats, _ = eda.run()
    assert f.batch_calls >= 5 and f.single_calls == 0
    assert eda.n_evaluations == 40 * 6                      # seed + 5 generations
    assert stats.best_fitness_overall == float(np.sum(eda.population[np.argmax(eda.fitness[:, 0])]))


def test_same_trajectory_as_per_individual_objective():
    from pateda.stop_conditions import MaxGenerations
    a = _eda(CountingOneMax(), MaxGenerations(6)).run()[0]
    b = _eda(lambda x: float(np.sum(x)), MaxGenerations(6)).run()[0]
    assert a.best_fitness == b.best_fitness and a.mean_fitness == b.mean_fitness


def test_hard_budget_is_exact_with_batch_objective():
    f = CountingOneMax()
    eda = _eda(f, MaxEvaluations(100))
    eda.run()
    assert eda.n_evaluations == 100                         # 2 full batches + 20 single calls
    assert f.single_calls == 20
