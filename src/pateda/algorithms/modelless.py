"""
Model-Less Estimation of Distribution Algorithm (ModelLessEDA).

An EDA variant that uses NO probabilistic model. Each generation:
1. Applies local optimization to every individual in the population.
2. Selects top individuals (e.g. truncation selection).
3. Generates the next population by sampling from selected solutions + random mutation.
4. Uses elitist replacement (k=1).
5. Uses evaluation budget (MaxEvaluations) as stopping condition.
"""

from typing import Any, Callable, Optional, Union
import numpy as np

from pateda.core.eda import EDA
from pateda.core.components import (
    EDAComponents,
    LearningMethod,
    SamplingMethod,
    LocalOptMethod,
)
from pateda.seeding.random_init import RandomInit
from pateda.selection.truncation import TruncationSelection
from pateda.mutation.bitflip import BitFlipMutation
from pateda.replacement.elitist import ElitistReplacement
from pateda.stop_conditions.max_evaluations import MaxEvaluations
from pateda.stop_conditions.max_generations import MaxGenerations
from pateda.algorithms.base import _BaseEDA

from pateda.local_optimization import (
    DiscreteGreedySearch,
    DiscreteSimulatedAnnealing,
    FirstImprovementHillClimber,
    DeterministicHillClimber,
    StochasticHillClimber,
    SimulatedAnnealing,
    VariableNeighborhoodSearch,
    ReducedVariableNeighborhoodSearch,
    SubstructuralLocalSearch,
    ContiguousBlockOptimizer,
    RandomRestartLocalOpt,
)


def _to_cardinality(cardinality: Union[int, np.ndarray], n_vars: int) -> np.ndarray:
    """Convert int or array-like cardinality to a 1-D numpy array."""
    if isinstance(cardinality, (int, float, np.integer)):
        return np.full(n_vars, int(cardinality), dtype=int)
    return np.asarray(cardinality, dtype=int)


class ModelLessLearning(LearningMethod):
    """
    Model-less learning: does not build a probability model.
    Passes selected population directly to sampling.
    """

    def learn(
        self,
        generation: int,
        n_vars: int,
        cardinality: np.ndarray,
        population: np.ndarray,
        fitness: np.ndarray,
        **params: Any,
    ) -> Any:
        return population.copy()


class ModelLessSampling(SamplingMethod):
    """
    Model-less sampling: draws N individuals uniformly at random from selected population.
    """

    def sample(
        self,
        n_vars: int,
        model: Any,
        cardinality: np.ndarray,
        aux_pop: Optional[np.ndarray] = None,
        aux_fitness: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()

        selected_pop = model
        n_selected = len(selected_pop)
        n_samples = params.get("n_samples", len(aux_pop) if aux_pop is not None else n_selected)

        indices = rng.choice(n_selected, size=n_samples, replace=True)
        return selected_pop[indices].copy()


def get_binary_local_optimizer(
    name: Union[str, LocalOptMethod], **kwargs: Any
) -> Optional[LocalOptMethod]:
    """
    Factory function to retrieve a binary local optimizer by string name or instance.

    Supported string names:
    - 'hill_climbing' / 'first_improvement_hc' -> FirstImprovementHillClimber
    - 'deterministic_hc' -> DeterministicHillClimber
    - 'stochastic_hc' -> StochasticHillClimber
    - 'discrete_greedy_search' -> DiscreteGreedySearch
    - 'discrete_simulated_annealing' -> DiscreteSimulatedAnnealing
    - 'simulated_annealing' -> SimulatedAnnealing
    - 'variable_neighborhood_search' / 'vns' -> VariableNeighborhoodSearch
    - 'reduced_vns' -> ReducedVariableNeighborhoodSearch
    - 'random_restart_hc' -> RandomRestartLocalOpt
    - 'substructural_search' -> SubstructuralLocalSearch
    - 'contiguous_block_opt' -> ContiguousBlockOptimizer
    """
    if name is None or isinstance(name, LocalOptMethod):
        return name

    name_lower = str(name).lower().strip()

    if name_lower in ("hill_climbing", "first_improvement_hc", "fihc"):
        budget = kwargs.get("evaluation_budget", 50)
        return FirstImprovementHillClimber(evaluation_budget=budget)

    elif name_lower in ("deterministic_hc", "dhc"):
        budget = kwargs.get("evaluation_budget", 50)
        return DeterministicHillClimber(evaluation_budget=budget)

    elif name_lower in ("stochastic_hc", "shc"):
        budget = kwargs.get("evaluation_budget", 50)
        return StochasticHillClimber(evaluation_budget=budget)

    elif name_lower == "discrete_greedy_search":
        trials = kwargs.get("trials", 50)
        return DiscreteGreedySearch(trials=trials)

    elif name_lower == "discrete_simulated_annealing":
        iters = kwargs.get("iterations_per_temp", 20)
        return DiscreteSimulatedAnnealing(iterations_per_temp=iters)

    elif name_lower == "simulated_annealing":
        budget = kwargs.get("evaluation_budget", 50)
        return SimulatedAnnealing(evaluation_budget=budget)

    elif name_lower in ("variable_neighborhood_search", "vns"):
        budget = kwargs.get("evaluation_budget", 50)
        return VariableNeighborhoodSearch(evaluation_budget=budget)

    elif name_lower == "reduced_vns":
        budget = kwargs.get("evaluation_budget", 50)
        return ReducedVariableNeighborhoodSearch(evaluation_budget=budget)

    elif name_lower in ("random_restart_hc", "rr_hc"):
        budget = kwargs.get("per_solution_budget", 50)
        return RandomRestartLocalOpt(per_solution_budget=budget)

    elif name_lower == "substructural_search":
        budget = kwargs.get("evaluation_budget", 50)
        return SubstructuralLocalSearch(evaluation_budget=budget)

    elif name_lower == "contiguous_block_opt":
        iters = kwargs.get("max_iterations", 5)
        return ContiguousBlockOptimizer(max_iterations=iters)

    else:
        raise ValueError(f"Unknown binary local optimizer: {name}")


class ModelLessEDA(_BaseEDA):
    """
    Model-Less Estimation of Distribution Algorithm.

    Replaces probabilistic model learning with selection + random mutation + local search.
    """

    def __init__(
        self,
        n_vars: int,
        fitness_func: Callable[[np.ndarray], Union[float, np.ndarray]],
        cardinality: Union[int, np.ndarray] = 2,
        pop_size: int = 100,
        n_gen: int = 50,
        max_evaluations: Optional[int] = None,
        selection_ratio: float = 0.5,
        mutation_rate: Optional[float] = None,
        local_opt: Optional[Union[str, LocalOptMethod]] = "first_improvement_hc",
        random_seed: Optional[int] = None,
        **local_opt_kwargs: Any,
    ):
        local_optimizer = get_binary_local_optimizer(local_opt, **local_opt_kwargs)

        if max_evaluations is not None:
            stop_condition = MaxEvaluations(max_evaluations=max_evaluations)
        else:
            stop_condition = MaxGenerations(max_gen=n_gen)

        p_mut = mutation_rate if mutation_rate is not None else 1.0 / float(n_vars)
        card = _to_cardinality(cardinality, n_vars)

        components = EDAComponents(
            seeding=RandomInit(),
            selection=TruncationSelection(ratio=selection_ratio),
            learning=ModelLessLearning(),
            sampling=ModelLessSampling(),
            mutation=BitFlipMutation(mutation_prob=p_mut),
            local_opt=local_optimizer,
            replacement=ElitistReplacement(n_elite=1),  # k=1 elitism
            stop_condition=stop_condition,
        )

        eda = EDA(
            pop_size=pop_size,
            n_vars=n_vars,
            fitness_func=fitness_func,
            cardinality=card,
            components=components,
            random_seed=random_seed,
        )

        super().__init__(eda)
