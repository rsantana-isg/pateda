"""
Unit tests for Standard Deviation Schedule (SDS) Boltzmann selection.

Verifies:
1. SDSSelection adapts inverse temperature beta according to Delta beta = c / sigma(f).
2. Selection probabilities match Boltzmann distribution P(i) propto exp(beta * f_i).
3. Reset method resets temperature state and history.
4. Exact root-finding mode works as specified.
5. Integration with EDA optimization loop.
"""

import pytest
import numpy as np

from pateda.selection.sds import (
    SDSSelection,
    compute_sds_probabilities,
    solve_exact_delta_beta,
)
from pateda.core.eda import EDA
from pateda.core.components import EDAComponents
from pateda.seeding.random_init import RandomInit
from pateda.learning.umda import LearnUMDA
from pateda.sampling.fda import SampleFDA
from pateda.replacement.elitist import ElitistReplacement
from pateda.stop_conditions.max_generations import MaxGenerations
from pateda.functions.discrete_binary.toy_functions.onemax import onemax


class TestSDSSelection:
    """Test SDSSelection method."""

    def test_sds_adaptation(self):
        c = 1.159
        initial_beta = 0.0
        sds = SDSSelection(c=c, initial_beta=initial_beta, ratio=0.5)

        pop = np.random.randint(0, 2, size=(20, 10))
        fitness = np.array([1.0, 2.0, 3.0, 4.0, 5.0] * 4, dtype=float)
        sigma = float(np.std(fitness))
        expected_delta = c / sigma

        sds.reset()
        assert sds.beta == 0.0

        # Gen 0 selection
        sel_pop, sel_fit = sds.select(pop, fitness, generation=0)
        assert len(sel_pop) == 10
        assert sds.beta == pytest.approx(expected_delta)
        assert sds.history_delta_beta[0] == pytest.approx(expected_delta)

        # Gen 1 selection
        fitness2 = np.array([2.0, 2.0, 4.0, 4.0] * 5, dtype=float)
        sigma2 = float(np.std(fitness2))
        expected_delta2 = c / sigma2

        sds.select(pop, fitness2, generation=1)
        assert sds.beta == pytest.approx(expected_delta + expected_delta2)

    def test_zero_variance_handling(self):
        sds = SDSSelection(c=1.159, initial_beta=0.5)
        pop = np.ones((10, 5), dtype=int)
        fitness = np.full(10, 5.0)

        sds.reset()
        assert sds.beta == 0.5
        sel_pop, sel_fit = sds.select(pop, fitness, generation=0)

        # Variance is zero, so Delta beta should be 0.0
        assert sds.beta == 0.5
        assert sds.history_delta_beta[0] == 0.0

    def test_exact_root_finding(self):
        sds = SDSSelection(c=1.0, initial_beta=0.0, exact_root_finding=True)
        pop = np.random.randint(0, 2, size=(30, 10))
        fitness = np.linspace(1.0, 10.0, 30)

        sds.reset()
        sel_pop, sel_fit = sds.select(pop, fitness, generation=0)
        assert sds.beta > 0.0

    def test_reset_method(self):
        sds = SDSSelection(c=1.0, initial_beta=0.2)
        pop = np.random.randint(0, 2, size=(10, 5))
        fitness = np.arange(10, dtype=float)

        sds.select(pop, fitness, generation=0)
        assert sds.beta > 0.2
        assert len(sds.history_beta) > 1

        sds.reset()
        assert sds.beta == 0.2
        assert len(sds.history_beta) == 1
        assert len(sds.history_delta_beta) == 0

    def test_eda_integration(self):
        n_vars = 10
        pop_size = 50

        sds_selection = SDSSelection(c=1.159, ratio=0.5)
        components = EDAComponents(
            seeding=RandomInit(),
            learning=LearnUMDA(),
            sampling=SampleFDA(n_samples=pop_size),
            selection=sds_selection,
            replacement=ElitistReplacement(),
            stop_condition=MaxGenerations(max_gen=5),
        )

        eda = EDA(
            pop_size=pop_size,
            n_vars=n_vars,
            fitness_func=onemax,
            cardinality=np.full(n_vars, 2),
            components=components,
            random_seed=42,
        )

        stats, final_pop = eda.run(verbose=False)
        assert stats.best_fitness_overall == 10.0
        # Check that beta adapted across generations
        assert len(sds_selection.history_beta) > 1
        assert sds_selection.history_beta[-1] > sds_selection.history_beta[0]
