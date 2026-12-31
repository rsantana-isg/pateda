"""
Simulated Annealing for discrete optimization problems

Implements a simple variant of simulated annealing with exponential
cooling schedule for discrete combinatorial optimization.
"""

import math
from typing import Any, Callable, Optional, Tuple
import numpy as np

from pateda.core.components import LocalOptMethod


def _scalar_fitness(val: Any) -> float:
    if np.isscalar(val):
        return float(val)
    return float(np.asarray(val, dtype=float).ravel()[0])


def _select_indices(fitness_1d: np.ndarray, subset_fraction: float) -> np.ndarray:
    n = len(fitness_1d)
    if subset_fraction >= 1.0 or n == 0:
        return np.arange(n, dtype=int)
    k = max(1, min(n, int(round(subset_fraction * n))))
    return np.argsort(-fitness_1d, kind="stable")[:k]


class DiscreteSimulatedAnnealing(LocalOptMethod):
    """
    Simulated Annealing for discrete optimization problems

    Simulated Annealing (SA) is a probabilistic metaheuristic that accepts
    worse solutions with a temperature-dependent probability, allowing escape
    from local optima. The temperature decreases over time according to a
    cooling schedule, gradually transitioning from exploration to exploitation.

    The algorithm follows the classic Metropolis criterion:
    - Accept improvements immediately
    - Accept worse solutions with probability exp(ΔE / T)
    - Decrease temperature T over time

    This implementation uses:
    - Exponential cooling schedule: T(t) = T0 * alpha^t
    - Random neighborhood exploration (flip random variables)
    - Optional ``subset_fraction`` and ``evaluation_budget`` controls matching
      :class:`~pateda.local_optimization.budgeted_search.BudgetedLocalSearch`.

    Attributes:
        initial_temp: Initial temperature T0 (default: 1.0)
        final_temp: Final temperature, stopping criterion (default: 0.01)
        alpha: Cooling rate, must be in (0, 1) (default: 0.95)
        iterations_per_temp: Number of iterations at each temperature (default: 100)
        num_flips: Number of variables to flip simultaneously (default: 1)
        subset_fraction: Fraction of top individuals to optimize (default: 1.0)
        evaluation_budget: Optional cap on total fitness evaluations per ``optimize`` call.
    """

    accepts_rng = True

    def __init__(
        self,
        initial_temp: float = 1.0,
        final_temp: float = 0.01,
        alpha: float = 0.95,
        iterations_per_temp: int = 100,
        num_flips: int = 1,
        subset_fraction: float = 1.0,
        evaluation_budget: Optional[int] = None,
    ):
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if initial_temp <= final_temp:
            raise ValueError(
                f"initial_temp ({initial_temp}) must be > final_temp ({final_temp})"
            )
        if not 0.0 < float(subset_fraction) <= 1.0:
            raise ValueError(f"subset_fraction must be in (0, 1], got {subset_fraction}")
        if evaluation_budget is not None and int(evaluation_budget) < 1:
            raise ValueError(f"evaluation_budget must be >= 1, got {evaluation_budget}")

        self.initial_temp = float(initial_temp)
        self.final_temp = float(final_temp)
        self.alpha = float(alpha)
        self.iterations_per_temp = int(iterations_per_temp)
        self.num_flips = int(num_flips)
        self.subset_fraction = float(subset_fraction)
        self.evaluation_budget = None if evaluation_budget is None else int(evaluation_budget)

    def optimize(
        self,
        population: np.ndarray,
        fitness: np.ndarray,
        fitness_func: Callable,
        cardinality: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply Simulated Annealing to a discrete population."""
        n_individuals, n_vars = population.shape
        if n_individuals == 0 or n_vars == 0:
            return population.copy(), np.asarray(fitness).copy()

        initial_temp = float(params.get('initial_temp', self.initial_temp))
        final_temp = float(params.get('final_temp', self.final_temp))
        alpha = float(params.get('alpha', self.alpha))
        iterations_per_temp = int(params.get('iterations_per_temp', self.iterations_per_temp))
        num_flips = int(params.get('num_flips', self.num_flips))
        subset_fraction = float(params.get('subset_fraction', self.subset_fraction))
        evaluation_budget = params.get('evaluation_budget', self.evaluation_budget)
        if evaluation_budget is not None:
            evaluation_budget = int(evaluation_budget)

        rng = rng if rng is not None else np.random.default_rng()

        card = np.asarray(cardinality)
        if card.ndim == 2:
            card = card[1, :] - card[0, :]
        card = card.astype(int, copy=False)

        new_pop = population.copy()
        fit_arr = np.asarray(fitness, dtype=float)
        fit_1d = fit_arr.reshape(n_individuals, -1)[:, 0].copy()

        indices = _select_indices(fit_1d, subset_fraction)
        k_flips = min(max(1, num_flips), n_vars)
        n_default_levels = max(1, int(math.ceil(math.log(final_temp / initial_temp) / math.log(alpha))))
        default_evals_per_ind = n_default_levels * iterations_per_temp
        total_evals = 0

        for pos, i in enumerate(indices):
            if evaluation_budget is not None and total_evals >= evaluation_budget:
                break
            per_ind_budget: Optional[int] = None
            if evaluation_budget is not None:
                rem = evaluation_budget - total_evals
                rem_inds = len(indices) - pos
                per_ind_budget = max(1, rem // rem_inds)

            current_x = new_pop[i, :].astype(int, copy=True)
            current_fitness = float(fit_1d[i])
            best_x = current_x.copy()
            best_fitness = current_fitness

            # When a tight evaluation_budget is active, stretch geometric cooling across
            # the available per-individual steps instead of stalling at high temperature.
            if per_ind_budget is not None and per_ind_budget < default_evals_per_ind:
                n_steps = per_ind_budget
                step_alpha = (final_temp / initial_temp) ** (1.0 / max(1, n_steps - 1))
                temp = initial_temp
                for _ in range(n_steps):
                    if k_flips == 1:
                        idx = int(rng.integers(0, n_vars))
                        c_v = int(card[idx])
                        old_v = int(current_x[idx])
                        if c_v == 2:
                            current_x[idx] = 1 - old_v
                        elif c_v > 2:
                            current_x[idx] = (old_v + 1 + int(rng.integers(0, c_v - 1))) % c_v
                        neighbor_fitness = _scalar_fitness(fitness_func(current_x))
                        total_evals += 1
                        delta_fitness = neighbor_fitness - current_fitness
                        if delta_fitness > 0.0 or (
                            delta_fitness > -700.0 * temp and rng.random() < math.exp(delta_fitness / temp)
                        ):
                            current_fitness = neighbor_fitness
                            if current_fitness > best_fitness:
                                best_x = current_x.copy()
                                best_fitness = current_fitness
                        else:
                            current_x[idx] = old_v
                    else:
                        flip_indices = rng.choice(n_vars, size=k_flips, replace=False)
                        old_vals = current_x[flip_indices].copy()
                        for idx in flip_indices:
                            c_v = int(card[idx])
                            if c_v == 2:
                                current_x[idx] = 1 - current_x[idx]
                            elif c_v > 2:
                                current_x[idx] = (int(current_x[idx]) + 1 + int(rng.integers(0, c_v - 1))) % c_v
                        neighbor_fitness = _scalar_fitness(fitness_func(current_x))
                        total_evals += 1
                        delta_fitness = neighbor_fitness - current_fitness
                        if delta_fitness > 0.0 or (
                            delta_fitness > -700.0 * temp and rng.random() < math.exp(delta_fitness / temp)
                        ):
                            current_fitness = neighbor_fitness
                            if current_fitness > best_fitness:
                                best_x = current_x.copy()
                                best_fitness = current_fitness
                        else:
                            current_x[flip_indices] = old_vals
                    temp *= step_alpha
            else:
                temp = initial_temp
                ind_evals = 0
                while temp > final_temp:
                    for _ in range(iterations_per_temp):
                        if per_ind_budget is not None and ind_evals >= per_ind_budget:
                            break
                        if k_flips == 1:
                            idx = int(rng.integers(0, n_vars))
                            c_v = int(card[idx])
                            old_v = int(current_x[idx])
                            if c_v == 2:
                                current_x[idx] = 1 - old_v
                            elif c_v > 2:
                                current_x[idx] = (old_v + 1 + int(rng.integers(0, c_v - 1))) % c_v
                            neighbor_fitness = _scalar_fitness(fitness_func(current_x))
                            ind_evals += 1
                            total_evals += 1
                            delta_fitness = neighbor_fitness - current_fitness
                            if delta_fitness > 0.0 or (
                                delta_fitness > -700.0 * temp and rng.random() < math.exp(delta_fitness / temp)
                            ):
                                current_fitness = neighbor_fitness
                                if current_fitness > best_fitness:
                                    best_x = current_x.copy()
                                    best_fitness = current_fitness
                            else:
                                current_x[idx] = old_v
                        else:
                            flip_indices = rng.choice(n_vars, size=k_flips, replace=False)
                            old_vals = current_x[flip_indices].copy()
                            for idx in flip_indices:
                                c_v = int(card[idx])
                                if c_v == 2:
                                    current_x[idx] = 1 - current_x[idx]
                                elif c_v > 2:
                                    current_x[idx] = (int(current_x[idx]) + 1 + int(rng.integers(0, c_v - 1))) % c_v
                            neighbor_fitness = _scalar_fitness(fitness_func(current_x))
                            ind_evals += 1
                            total_evals += 1
                            delta_fitness = neighbor_fitness - current_fitness
                            if delta_fitness > 0.0 or (
                                delta_fitness > -700.0 * temp and rng.random() < math.exp(delta_fitness / temp)
                            ):
                                current_fitness = neighbor_fitness
                                if current_fitness > best_fitness:
                                    best_x = current_x.copy()
                                    best_fitness = current_fitness
                            else:
                                current_x[flip_indices] = old_vals
                    if per_ind_budget is not None and ind_evals >= per_ind_budget:
                        break
                    temp *= alpha

            new_pop[i, :] = best_x
            fit_1d[i] = best_fitness

        return new_pop, fit_1d.reshape(fit_arr.shape)


class DiscreteSimulatedAnnealingLinear(LocalOptMethod):
    """
    Simulated Annealing with linear cooling schedule

    An alternative SA implementation using linear cooling: T(t) = T0 - t * (T0 - Tf) / max_iter
    This provides a simpler, more predictable cooling schedule.
    """

    accepts_rng = True

    def __init__(
        self,
        initial_temp: float = 1.0,
        final_temp: float = 0.01,
        max_iterations: int = 1000,
        num_flips: int = 1,
        subset_fraction: float = 1.0,
        evaluation_budget: Optional[int] = None,
    ):
        if initial_temp <= final_temp:
            raise ValueError(
                f"initial_temp ({initial_temp}) must be > final_temp ({final_temp})"
            )
        if not 0.0 < float(subset_fraction) <= 1.0:
            raise ValueError(f"subset_fraction must be in (0, 1], got {subset_fraction}")
        if evaluation_budget is not None and int(evaluation_budget) < 1:
            raise ValueError(f"evaluation_budget must be >= 1, got {evaluation_budget}")

        self.initial_temp = float(initial_temp)
        self.final_temp = float(final_temp)
        self.max_iterations = int(max_iterations)
        self.num_flips = int(num_flips)
        self.subset_fraction = float(subset_fraction)
        self.evaluation_budget = None if evaluation_budget is None else int(evaluation_budget)

    def optimize(
        self,
        population: np.ndarray,
        fitness: np.ndarray,
        fitness_func: Callable,
        cardinality: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply Simulated Annealing with linear cooling to a discrete population."""
        n_individuals, n_vars = population.shape
        if n_individuals == 0 or n_vars == 0:
            return population.copy(), np.asarray(fitness).copy()

        initial_temp = float(params.get('initial_temp', self.initial_temp))
        final_temp = float(params.get('final_temp', self.final_temp))
        max_iterations = int(params.get('max_iterations', self.max_iterations))
        num_flips = int(params.get('num_flips', self.num_flips))
        subset_fraction = float(params.get('subset_fraction', self.subset_fraction))
        evaluation_budget = params.get('evaluation_budget', self.evaluation_budget)
        if evaluation_budget is not None:
            evaluation_budget = int(evaluation_budget)

        rng = rng if rng is not None else np.random.default_rng()

        card = np.asarray(cardinality)
        if card.ndim == 2:
            card = card[1, :] - card[0, :]
        card = card.astype(int, copy=False)

        new_pop = population.copy()
        fit_arr = np.asarray(fitness, dtype=float)
        fit_1d = fit_arr.reshape(n_individuals, -1)[:, 0].copy()

        indices = _select_indices(fit_1d, subset_fraction)
        k_flips = min(max(1, num_flips), n_vars)
        total_evals = 0

        for pos, i in enumerate(indices):
            if evaluation_budget is not None and total_evals >= evaluation_budget:
                break
            n_iters = max_iterations
            if evaluation_budget is not None:
                rem = evaluation_budget - total_evals
                n_iters = min(max_iterations, max(1, rem // (len(indices) - pos)))

            current_x = new_pop[i, :].astype(int, copy=True)
            current_fitness = float(fit_1d[i])
            best_x = current_x.copy()
            best_fitness = current_fitness

            temp_step = (initial_temp - final_temp) / max(1, n_iters)

            for iteration in range(n_iters):
                temp = max(initial_temp - iteration * temp_step, 1e-10)
                if k_flips == 1:
                    idx = int(rng.integers(0, n_vars))
                    c_v = int(card[idx])
                    old_v = int(current_x[idx])
                    if c_v == 2:
                        current_x[idx] = 1 - old_v
                    elif c_v > 2:
                        current_x[idx] = (old_v + 1 + int(rng.integers(0, c_v - 1))) % c_v
                    neighbor_fitness = _scalar_fitness(fitness_func(current_x))
                    total_evals += 1
                    delta_fitness = neighbor_fitness - current_fitness
                    if delta_fitness > 0.0 or (
                        delta_fitness > -700.0 * temp and rng.random() < math.exp(delta_fitness / temp)
                    ):
                        current_fitness = neighbor_fitness
                        if current_fitness > best_fitness:
                            best_x = current_x.copy()
                            best_fitness = current_fitness
                    else:
                        current_x[idx] = old_v
                else:
                    flip_indices = rng.choice(n_vars, size=k_flips, replace=False)
                    old_vals = current_x[flip_indices].copy()
                    for idx in flip_indices:
                        c_v = int(card[idx])
                        if c_v == 2:
                            current_x[idx] = 1 - current_x[idx]
                        elif c_v > 2:
                            current_x[idx] = (int(current_x[idx]) + 1 + int(rng.integers(0, c_v - 1))) % c_v
                    neighbor_fitness = _scalar_fitness(fitness_func(current_x))
                    total_evals += 1
                    delta_fitness = neighbor_fitness - current_fitness
                    if delta_fitness > 0.0 or (
                        delta_fitness > -700.0 * temp and rng.random() < math.exp(delta_fitness / temp)
                    ):
                        current_fitness = neighbor_fitness
                        if current_fitness > best_fitness:
                            best_x = current_x.copy()
                            best_fitness = current_fitness
                    else:
                        current_x[flip_indices] = old_vals

            new_pop[i, :] = best_x
            fit_1d[i] = best_fitness

        return new_pop, fit_1d.reshape(fit_arr.shape)
