"""
Standard Deviation Schedule (SDS) Boltzmann selection.

SDS is an adaptive annealing schedule for Boltzmann selection proposed by
Mühlenbein & Mahnig (2001). It adapts the inverse temperature beta_t at each
generation based on the standard deviation of the population fitness sigma(f),
keeping selection intensity controlled:

    Delta beta_t = c / sigma_f(t)
    beta_{t+1}  = beta_t + Delta beta_t

where c is the selection intensity parameter (default c = 1.159, corresponding
to truncation threshold tau = 0.3 where c approx I_tau).

Selection probabilities follow a Boltzmann distribution:
    P(i) propto exp(beta_t * f_i)

Key Properties:
- Invariant under positive linear transformations of the objective function.
- Dynamically adjusts selection pressure: when population variance is high,
  temperature changes slowly; as variance decreases, temperature drops faster.
- Solves the manual annealing schedule problem of classical Boltzmann selection.

References
----------
- Thilo Mahnig and Heinz Mühlenbein (2001). "A New Adaptive Boltzmann Selection
  Schedule SDS." In Proceedings of the 2001 Congress on Evolutionary Computation (CEC 2001).
- Thilo Mahnig and Heinz Mühlenbein (2001). "Comparing the adaptive Boltzmann
  selection schedule SDS to truncation selection." Technical Report.
"""

from typing import Any, List, Optional, Tuple, Union
import numpy as np

from pateda.core.components import SelectionMethod


def compute_sds_probabilities(fitness: np.ndarray, beta: float) -> np.ndarray:
    """
    Compute Boltzmann selection probabilities for a given inverse temperature beta.

    P(i) = exp(beta * f_i) / sum_j exp(beta * f_j)

    Uses log-sum-exp trick for numerical stability.

    Args:
        fitness: 1D array of fitness values.
        beta: Current inverse temperature parameter.

    Returns:
        1D array of probabilities summing to 1.0.
    """
    if fitness.size == 0:
        return np.array([], dtype=float)

    # Shift fitness to center around 0
    f_shifted = fitness - np.max(fitness)
    log_probs = beta * f_shifted
    log_probs = log_probs - np.max(log_probs)
    probs = np.exp(log_probs)
    total = np.sum(probs)

    if total <= 0 or not np.isfinite(total):
        # Fallback to uniform if overflow/underflow occurs
        return np.full(len(fitness), 1.0 / len(fitness))

    return probs / total


def solve_exact_delta_beta(
    fitness: np.ndarray,
    beta_current: float,
    target_increase: float,
    max_iter: int = 20,
    tol: float = 1e-6,
) -> float:
    """
    Solve for exact Delta beta such that W_f(beta + Delta beta) - W_f(beta) = target_increase
    using Newton-Raphson root finding.

    Args:
        fitness: 1D array of fitness values.
        beta_current: Current inverse temperature beta_t.
        target_increase: Target fitness increase c * sigma_f.
        max_iter: Maximum Newton-Raphson iterations.
        tol: Convergence tolerance.

    Returns:
        Solved Delta beta value.
    """
    sigma = float(np.std(fitness))
    if sigma <= 1e-12:
        return 0.0

    # Initial guess: 1st order Taylor approximation Delta beta = c / sigma
    delta_beta = target_increase / (sigma**2 + 1e-12)

    w_current = float(np.sum(compute_sds_probabilities(fitness, beta_current) * fitness))
    target_w = w_current + target_increase

    for _ in range(max_iter):
        b_trial = beta_current + delta_beta
        p_trial = compute_sds_probabilities(fitness, b_trial)
        w_trial = float(np.sum(p_trial * fitness))

        # Derivative dW/d(beta) = Var_beta(f)
        var_trial = float(np.sum(p_trial * (fitness - w_trial) ** 2))

        diff = w_trial - target_w
        if abs(diff) < tol:
            break

        if var_trial <= 1e-12:
            break

        step = diff / var_trial
        delta_beta -= step
        if delta_beta <= 0:
            delta_beta = 1e-6
            break

    return max(0.0, delta_beta)


class SDSSelection(SelectionMethod):
    """
    Standard Deviation Schedule (SDS) Boltzmann Selection.

    Adapts inverse temperature beta each generation proportional to 1/sigma(f).

    Attributes:
        c: Selection intensity constant (default: 1.159).
        initial_beta: Starting inverse temperature beta_0 (default: 0.0).
        n_select: Number of individuals to select (None = use ratio).
        ratio: Fraction of population to select (default: 0.5).
        replacement: Whether to sample with replacement (default: True).
        exact_root_finding: Whether to use Newton-Raphson exact root-finding.
    """

    def __init__(
        self,
        c: float = 1.159,
        initial_beta: float = 0.0,
        n_select: Optional[int] = None,
        ratio: float = 0.5,
        replacement: bool = True,
        exact_root_finding: bool = False,
    ):
        self.c = c
        self.initial_beta = initial_beta
        self.n_select = n_select
        self.ratio = ratio
        self.replacement = replacement
        self.exact_root_finding = exact_root_finding

        self.beta = initial_beta
        self.history_beta: List[float] = [initial_beta]
        self.history_delta_beta: List[float] = []

    def reset(self) -> None:
        """Reset internal temperature state for a new run."""
        self.beta = self.initial_beta
        self.history_beta = [self.initial_beta]
        self.history_delta_beta = []

    def select(
        self,
        population: np.ndarray,
        fitness: np.ndarray,
        n_select: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Select individuals using SDS Boltzmann selection.

        Args:
            population: Population matrix of shape (pop_size, n_vars).
            fitness: Fitness array of shape (pop_size,) or (pop_size, n_objectives).
            n_select: Number of individuals to select (overrides instance n_select).
            rng: Random number generator (None = default_rng).
            **params: Additional parameters (e.g. c, ratio, replacement, generation).

        Returns:
            Tuple of (selected_population, selected_fitness).
        """
        if rng is None:
            rng = np.random.default_rng()

        pop_size = population.shape[0]

        # Reset state on generation 0 if running in EDA loop
        generation = params.get("generation", None)
        if generation == 0:
            self.reset()

        # Determine number to select
        if n_select is None:
            n_select = self.n_select

        if n_select is None:
            ratio = params.get("ratio", self.ratio)
            n_select = max(1, int(pop_size * ratio))

        replacement = params.get("replacement", self.replacement)
        if not replacement:
            n_select = min(n_select, pop_size)

        # Handle 2D fitness by taking mean across objectives
        if fitness.ndim == 2 and fitness.shape[1] > 1:
            fitness_for_selection = np.mean(fitness, axis=1)
        elif fitness.ndim == 2:
            fitness_for_selection = fitness[:, 0]
        else:
            fitness_for_selection = fitness.astype(float)

        c_val = params.get("c", self.c)
        sigma = float(np.std(fitness_for_selection))

        # Compute Delta beta update
        if sigma > 1e-12:
            if self.exact_root_finding:
                delta_beta = solve_exact_delta_beta(
                    fitness_for_selection, self.beta, c_val * sigma
                )
            else:
                delta_beta = c_val / sigma
        else:
            delta_beta = 0.0

        # Calculate selection probabilities with current beta
        probabilities = compute_sds_probabilities(fitness_for_selection, self.beta)

        # Advance beta for next generation
        self.beta += delta_beta
        self.history_delta_beta.append(delta_beta)
        self.history_beta.append(self.beta)

        # Draw selected indices according to probabilities
        selected_indices = rng.choice(
            pop_size, size=n_select, replace=replacement, p=probabilities
        )

        selected_pop = population[selected_indices]
        selected_fitness = fitness[selected_indices]

        return selected_pop, selected_fitness
