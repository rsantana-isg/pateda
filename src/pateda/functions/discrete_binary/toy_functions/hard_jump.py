"""
HardJump function for optimization benchmarking.

HardJump is a parametric unitation function with an isolated global optimum and
a controlled suboptimum plateau at unitation m with fitness delta.

Definition:
-----------
For a binary vector x of length n with unitation U(x) = sum(x_i):
    HardJump(n, m, delta)(x) = 1.0    if U(x) == n
                             = delta  if U(x) == m
                             = 0.0    otherwise

where 0 < delta < 1 and 0 <= m < n.

References
----------
- Li-Vang Lozada-Chang and Roberto Santana (2011). "Univariate marginal
  distribution algorithm dynamics for a class of parametric functions with
  unitation constraints." Information Sciences, 181(12):2340-2355. Definition 4.
"""

from typing import Callable
import numpy as np

try:
    from pateda._accelerated import has_c_problems, c_problems
except ImportError:
    has_c_problems = lambda: False
    c_problems = None


def hard_jump(vector: np.ndarray, m: int, delta: float = 0.5) -> float:
    """
    Evaluate the HardJump function for a single binary solution vector.

    Args:
        vector: Binary solution vector (1D array; 2D input is flattened).
        m: Unitation value for the suboptimum plateau (0 <= m < len(vector)).
        delta: Fitness value for the suboptimum plateau (0 < delta < 1).

    Returns:
        Fitness value (1.0 for all-ones, delta for unitation m, 0.0 otherwise).
    """
    if vector.ndim == 2:
        vector = vector.flatten()

    if has_c_problems():
        v_c = np.ascontiguousarray(vector, dtype=np.int64)
        return float(c_problems.c_evaluate_hard_jump_single(v_c, int(m), float(delta)))

    n = len(vector)
    u = int(np.sum(vector))

    if u == n:
        return 1.0
    elif u == m:
        return float(delta)
    else:
        return 0.0


def hard_jump_optimum(n_vars: int) -> float:
    """Global optimum value for HardJump function."""
    return 1.0


def create_hard_jump_objective_function(m: int, delta: float = 0.5) -> Callable:
    """
    Create a HardJump objective function for use with an EDA.

    Args:
        m: Unitation value for the suboptimum plateau.
        delta: Fitness value for the suboptimum plateau (default: 0.5).

    Returns:
        Objective function accepting 1D vector or 2D population array.
    """
    def objective(population: np.ndarray) -> np.ndarray:
        if population.ndim == 1:
            return np.array([hard_jump(population, m, delta)])

        pop_size = population.shape[0]
        if has_c_problems():
            pop_c = np.ascontiguousarray(population, dtype=np.int64)
            out = np.empty(pop_size, dtype=np.float64)
            c_problems.c_evaluate_hard_jump_population(pop_c, int(m), float(delta), out)
            return out

        # Vectorized unitation computation
        u = np.sum(population, axis=1)
        n_vars = population.shape[1]

        fitness = np.zeros(pop_size, dtype=float)
        fitness[u == n_vars] = 1.0
        fitness[u == m] = float(delta)

        return fitness

    objective.evaluate_population = objective
    return objective
