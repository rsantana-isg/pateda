"""
Tests for new crossover and mutation operators in pateda.

Covers:
- One-Point Crossover
- Uniform Crossover
- N-Point Crossover
- Swap Mutation
- Inversion Mutation
- Scramble Mutation
- BitFlip Mutation component
"""

import pytest
import numpy as np

from pateda.crossover import (
    LearnOnePointCrossover,
    SampleOnePointCrossover,
    LearnUniformCrossover,
    SampleUniformCrossover,
    LearnNPointCrossover,
    SampleNPointCrossover,
)
from pateda.mutation import (
    swap_mutation,
    SwapMutation,
    LearnSwapMutation,
    SampleSwapMutation,
    inversion_mutation,
    InversionMutation,
    LearnInversionMutation,
    SampleInversionMutation,
    scramble_mutation,
    ScrambleMutation,
    LearnScrambleMutation,
    SampleScrambleMutation,
    BitFlipMutation,
)
from pateda.core.eda import EDA
from pateda.core.components import EDAComponents
from pateda.seeding import RandomInit
from pateda.selection import TruncationSelection
from pateda.replacement import ElitistReplacement
from pateda.stop_conditions import MaxGenerations
from pateda.functions.discrete_binary import onemax


class TestOnePointCrossover:
    """Test One-Point Crossover operator"""

    def test_learn_and_sample(self):
        np.random.seed(42)
        n_vars = 20
        pop_size = 30
        n_offspring = 50

        pop = np.random.randint(0, 2, (pop_size, n_vars))
        cardinality = np.full(n_vars, 2)
        fitness = np.sum(pop, axis=1)

        learner = LearnOnePointCrossover(n_offspring=n_offspring)
        model = learner.learn(0, n_vars, cardinality, pop, fitness)

        assert model.structure.shape == (n_offspring // 2, 2)
        assert len(model.parameters) == n_offspring // 2
        assert np.all(model.parameters >= 1)
        assert np.all(model.parameters < n_vars)

        sampler = SampleOnePointCrossover(n_samples=n_offspring)
        new_pop = sampler.sample(n_vars, model, cardinality, aux_pop=pop)

        assert new_pop.shape == (n_offspring, n_vars)
        assert np.all((new_pop == 0) | (new_pop == 1))

    def test_exact_crossover_structure(self):
        """Assert exact parent segment inheritance at point pt"""
        n_vars = 10
        p1 = np.zeros(n_vars, dtype=int)
        p2 = np.ones(n_vars, dtype=int)
        aux_pop = np.array([p1, p2])

        model_struct = np.array([[0, 1]])  # 1 pair
        point = 4
        model_params = np.array([point])

        from pateda.core.models import Model
        model = Model(structure=model_struct, parameters=model_params)

        sampler = SampleOnePointCrossover(n_samples=2)
        new_pop = sampler.sample(n_vars, model, np.full(n_vars, 2), aux_pop=aux_pop)

        # Offspring 1: P1[:4] (all 0s) + P2[4:] (all 1s)
        assert np.array_equal(new_pop[0], [0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
        # Offspring 2: P2[:4] (all 1s) + P1[4:] (all 0s)
        assert np.array_equal(new_pop[1], [1, 1, 1, 1, 0, 0, 0, 0, 0, 0])

    def test_eda_integration(self):
        n_vars = 15
        pop_size = 40
        components = EDAComponents(
            seeding=RandomInit(),
            learning=LearnOnePointCrossover(n_offspring=pop_size),
            sampling=SampleOnePointCrossover(n_samples=pop_size),
            selection=TruncationSelection(ratio=0.5),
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
        stats, _ = eda.run(verbose=False)
        assert stats.best_fitness_overall >= 0


class TestUniformCrossover:
    """Test Uniform Crossover operator"""

    def test_learn_and_sample(self):
        np.random.seed(42)
        n_vars = 20
        pop_size = 30
        n_offspring = 50

        pop = np.random.randint(0, 2, (pop_size, n_vars))
        cardinality = np.full(n_vars, 2)
        fitness = np.sum(pop, axis=1)

        learner = LearnUniformCrossover(n_offspring=n_offspring, p=0.5)
        model = learner.learn(0, n_vars, cardinality, pop, fitness)

        assert model.structure.shape == (n_offspring // 2, 2)
        masks = model.parameters["masks"]
        assert masks.shape == (n_offspring // 2, n_vars)

        sampler = SampleUniformCrossover(n_samples=n_offspring)
        new_pop = sampler.sample(n_vars, model, cardinality, aux_pop=pop)

        assert new_pop.shape == (n_offspring, n_vars)

    def test_exact_crossover_structure(self):
        """Assert exact parent gene mixing according to mask"""
        n_vars = 6
        p1 = np.array([0, 0, 0, 0, 0, 0])
        p2 = np.array([1, 1, 1, 1, 1, 1])
        aux_pop = np.array([p1, p2])

        model_struct = np.array([[0, 1]])
        mask = np.array([[0, 1, 0, 1, 0, 1]])  # 1 = take P2 for child 1

        from pateda.core.models import Model
        model = Model(structure=model_struct, parameters={"masks": mask, "p": 0.5})

        sampler = SampleUniformCrossover(n_samples=2)
        new_pop = sampler.sample(n_vars, model, np.full(n_vars, 2), aux_pop=aux_pop)

        # Offspring 1: P2 where mask==1 else P1 -> [0, 1, 0, 1, 0, 1]
        assert np.array_equal(new_pop[0], [0, 1, 0, 1, 0, 1])
        # Offspring 2: P1 where mask==1 else P2 -> [1, 0, 1, 0, 1, 0]
        assert np.array_equal(new_pop[1], [1, 0, 1, 0, 1, 0])

    def test_eda_integration(self):
        n_vars = 15
        pop_size = 40
        components = EDAComponents(
            seeding=RandomInit(),
            learning=LearnUniformCrossover(n_offspring=pop_size),
            sampling=SampleUniformCrossover(n_samples=pop_size),
            selection=TruncationSelection(ratio=0.5),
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
        stats, _ = eda.run(verbose=False)
        assert stats.best_fitness_overall >= 0


class TestNPointCrossover:
    """Test N-Point (k-point) Crossover operator"""

    def test_learn_and_sample(self):
        np.random.seed(42)
        n_vars = 20
        pop_size = 30
        n_offspring = 50

        pop = np.random.randint(0, 2, (pop_size, n_vars))
        cardinality = np.full(n_vars, 2)
        fitness = np.sum(pop, axis=1)

        learner = LearnNPointCrossover(n_offspring=n_offspring, k=3)
        model = learner.learn(0, n_vars, cardinality, pop, fitness)

        assert model.structure.shape == (n_offspring // 2, 2)
        assert model.parameters.shape == (n_offspring // 2, 3)

        sampler = SampleNPointCrossover(n_samples=n_offspring, k=3)
        new_pop = sampler.sample(n_vars, model, cardinality, aux_pop=pop)

        assert new_pop.shape == (n_offspring, n_vars)

    def test_exact_3point_structure(self):
        """Assert exact multi-segment inheritance at 3 points"""
        n_vars = 10
        p1 = np.zeros(n_vars, dtype=int)
        p2 = np.ones(n_vars, dtype=int)
        aux_pop = np.array([p1, p2])

        model_struct = np.array([[0, 1]])
        points = np.array([[2, 5, 8]])  # Segments: [0:2], [2:5], [5:8], [8:10]

        from pateda.core.models import Model
        model = Model(structure=model_struct, parameters=points)

        sampler = SampleNPointCrossover(n_samples=2, k=3)
        new_pop = sampler.sample(n_vars, model, np.full(n_vars, 2), aux_pop=aux_pop)

        # Offspring 1: P1[0:2], P2[2:5], P1[5:8], P2[8:10]
        # -> [0,0, 1,1,1, 0,0,0, 1,1]
        assert np.array_equal(new_pop[0], [0, 0, 1, 1, 1, 0, 0, 0, 1, 1])
        # Offspring 2: P2[0:2], P1[2:5], P2[5:8], P1[8:10]
        # -> [1,1, 0,0,0, 1,1,1, 0,0]
        assert np.array_equal(new_pop[1], [1, 1, 0, 0, 0, 1, 1, 1, 0, 0])


class TestSwapMutation:
    """Test Swap Mutation operator"""

    def test_function_and_component(self):
        np.random.seed(42)
        n_vars = 10
        cardinality = np.full(n_vars, 2)
        pop = np.array([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1]])

        # Force mutation
        mutated = swap_mutation(n_vars, cardinality, pop, {"mutation_prob": 1.0, "n_swaps": 1})
        assert mutated.shape == pop.shape
        # Count of 1s and 0s must remain unchanged (multiset preservation)
        assert np.sum(mutated) == np.sum(pop)

        comp = SwapMutation(mutation_prob=1.0, n_swaps=1)
        mutated_comp = comp.mutate(n_vars, cardinality, pop)
        assert np.sum(mutated_comp) == np.sum(pop)

    def test_learn_and_sample(self):
        np.random.seed(42)
        n_vars = 10
        pop = np.tile(np.arange(n_vars), (5, 1))
        cardinality = np.full(n_vars, 10)

        learner = LearnSwapMutation(n_offspring=5, mutation_prob=1.0, n_swaps=1)
        model = learner.learn(0, n_vars, cardinality, pop, np.zeros(5))

        sampler = SampleSwapMutation(n_samples=5)
        new_pop = sampler.sample(n_vars, model, cardinality, aux_pop=pop)

        for i in range(5):
            # Check multiset preservation (permutation of 0..n_vars-1)
            assert np.array_equal(np.sort(new_pop[i]), np.arange(n_vars))


class TestInversionMutation:
    """Test Inversion Mutation operator"""

    def test_function_and_component(self):
        np.random.seed(42)
        n_vars = 10
        cardinality = np.full(n_vars, 10)
        pop = np.array([np.arange(n_vars)])  # [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

        mutated = inversion_mutation(n_vars, cardinality, pop, {"mutation_prob": 1.0})
        assert mutated.shape == pop.shape
        assert np.array_equal(np.sort(mutated[0]), np.arange(n_vars))

        comp = InversionMutation(mutation_prob=1.0)
        mutated_comp = comp.mutate(n_vars, cardinality, pop)
        assert np.array_equal(np.sort(mutated_comp[0]), np.arange(n_vars))

    def test_exact_inversion_segment(self):
        """Assert exact inversion of a segment"""
        n_vars = 6
        pop = np.array([[0, 1, 2, 3, 4, 5]])
        cardinality = np.full(n_vars, 6)

        from pateda.core.models import Model
        # Inversion plan for 1 individual: segment [1:5] -> indices 1..4 reversed
        model = Model(structure=np.array([0]), parameters=[(1, 5)])

        sampler = SampleInversionMutation(n_samples=1)
        new_pop = sampler.sample(n_vars, model, cardinality, aux_pop=pop)

        # [0, 1, 2, 3, 4, 5] with segment [1:5] reversed -> [0, 4, 3, 2, 1, 5]
        assert np.array_equal(new_pop[0], [0, 4, 3, 2, 1, 5])


class TestScrambleMutation:
    """Test Scramble Mutation operator"""

    def test_function_and_component(self):
        np.random.seed(42)
        n_vars = 10
        cardinality = np.full(n_vars, 10)
        pop = np.array([np.arange(n_vars)])

        mutated = scramble_mutation(n_vars, cardinality, pop, {"mutation_prob": 1.0})
        assert mutated.shape == pop.shape
        assert np.array_equal(np.sort(mutated[0]), np.arange(n_vars))

        comp = ScrambleMutation(mutation_prob=1.0)
        mutated_comp = comp.mutate(n_vars, cardinality, pop)
        assert np.array_equal(np.sort(mutated_comp[0]), np.arange(n_vars))

    def test_exact_scramble_segment(self):
        """Assert exact permutation applied to segment"""
        n_vars = 6
        pop = np.array([[0, 10, 20, 30, 40, 50]])
        cardinality = np.full(n_vars, 100)

        from pateda.core.models import Model
        # Segment [1:5] with permutation [3, 0, 2, 1] applied to [10, 20, 30, 40]
        # -> [40, 10, 30, 20]
        perm = [3, 0, 2, 1]
        model = Model(structure=np.array([0]), parameters=[(1, 5, perm)])

        sampler = SampleScrambleMutation(n_samples=1)
        new_pop = sampler.sample(n_vars, model, cardinality, aux_pop=pop)

        assert np.array_equal(new_pop[0], [0, 40, 10, 30, 20, 50])


class TestBitFlipMutationComponent:
    """Test BitFlipMutation component class"""

    def test_component(self):
        np.random.seed(42)
        n_vars = 10
        cardinality = np.full(n_vars, 2)
        pop = np.zeros((5, n_vars), dtype=int)

        comp = BitFlipMutation(mutation_prob=1.0)
        mutated = comp.mutate(n_vars, cardinality, pop)
        assert np.all(mutated == 1)
