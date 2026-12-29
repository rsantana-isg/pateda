"""Online Univariate Evaluated Seeding for EDAs.

Implements an iterative population initialization strategy that maintains an internal
univariate model for each (discrete/integer) variable. The model is updated online
after every single fitness evaluation during population generation, creating a rapid
reinforcement loop that guides subsequent initial samples toward promising regions.
"""

from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union
import numpy as np

from pateda.core.components import SeedingMethod


class OnlineUnivariateInit(SeedingMethod):
    """Online Univariate Evaluated Seeding.

    Generates the initial population sequentially while maintaining an internal
    univariate model for each variable:
    1. A random first solution x_1 is generated and evaluated: f_1 = f(x_1).
    2. The internal univariate model UV is initialized with f_1 in all cells:
       UV[i, v] = f_1 for all variables i and values v in {0, ..., c_i - 1}.
    3. For each subsequent solution x_k (k = 2, ..., N):
       a. Sample x_k from UV by normalizing current values of each variable into probabilities.
       b. (Optional, default True) Enforce uniqueness so that no duplicate solutions are evaluated.
       c. Evaluate x_k: f_k = f(x_k).
       d. Update UV for the chosen assignments:
          UV[i, x_k[i]] <- alpha * UV[i, x_k[i]] + (1 - alpha) * f_k
    4. The evaluated fitnesses are cached in `self.pop_fitness` to prevent redundant
       re-evaluations in Generation 0.

    Parameters
    ----------
    alpha : float, default=0.5
        Memory retention coefficient in [0, 1]. alpha=0.5 provides rapid learning;
        higher values (e.g. 0.8, 0.9) provide more conservative updates.
    fitness_func : callable, optional
        Objective function f(x) -> float. Can also be supplied in `seed(...)` or
        via `seeding_params`.
    eps_floor : float, default=0.01
        Minimum probability floor per allele to prevent premature loss of diversity
        during initialization.
    enforce_unique : bool, default=True
        If True, rejects duplicate configurations during initialization so that every
        individual in the initial population is strictly unique and no evaluation budget
        is wasted on duplicate genotypes.
    max_retries : int, default=100
        Maximum rejection sampling attempts before applying random perturbation fallback
        to guarantee uniqueness.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        fitness_func: Optional[Callable[[np.ndarray], float]] = None,
        eps_floor: float = 0.01,
        enforce_unique: bool = True,
        max_retries: int = 100,
    ):
        self.alpha = float(alpha)
        self.fitness_func = fitness_func
        self.eps_floor = float(eps_floor)
        self.enforce_unique = bool(enforce_unique)
        self.max_retries = int(max_retries)
        self.pop_fitness: Optional[np.ndarray] = None
        self.last_uv_model: Optional[List[np.ndarray]] = None

    def seed(
        self,
        n_vars: int,
        pop_size: int,
        cardinality: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        fitness_func: Optional[Callable[[np.ndarray], float]] = None,
        enforce_unique: Optional[bool] = None,
        **params: Any,
    ) -> np.ndarray:
        """Generate initial population with online univariate updates.

        Parameters
        ----------
        n_vars : int
            Number of variables.
        pop_size : int
            Population size N.
        cardinality : ndarray of shape (n_vars,)
            Domain size for each variable.
        rng : np.random.Generator, optional
            Random number generator.
        fitness_func : callable, optional
            Evaluation function f(x) -> float.
        enforce_unique : bool, optional
            Override the instance enforce_unique setting.

        Returns
        -------
        population : ndarray of shape (pop_size, n_vars)
            The generated initial population.
        """
        if rng is None:
            rng = np.random.default_rng()

        f_func = fitness_func or self.fitness_func or params.get("fitness_func")
        if f_func is None:
            raise ValueError(
                "OnlineUnivariateInit requires a fitness_func to evaluate solutions online."
            )

        unique_flag = self.enforce_unique if enforce_unique is None else bool(enforce_unique)

        card = np.asarray(cardinality, dtype=int).ravel()
        if len(card) == 1 and n_vars > 1:
            card = np.full(n_vars, card[0], dtype=int)

        pop = np.empty((pop_size, n_vars), dtype=int)
        fitnesses = np.empty((pop_size, 1), dtype=np.float64)
        seen: Set[Tuple[int, ...]] = set()

        # -------------------------------------------------------------
        # Step 1: Generate and evaluate first solution x_1
        # -------------------------------------------------------------
        x_1 = np.empty(n_vars, dtype=int)
        for i in range(n_vars):
            x_1[i] = rng.integers(0, card[i])

        f_1 = float(f_func(x_1))
        pop[0] = x_1
        fitnesses[0, 0] = f_1
        if unique_flag:
            seen.add(tuple(x_1))

        # -------------------------------------------------------------
        # Step 2: Initialize internal univariate model with f_1
        # -------------------------------------------------------------
        uv: List[np.ndarray] = [
            np.full(card[i], f_1, dtype=np.float64) for i in range(n_vars)
        ]

        # -------------------------------------------------------------
        # Step 3: Iteratively sample, evaluate, and update
        # -------------------------------------------------------------
        for k in range(1, pop_size):
            # Compute normalized probabilities for each variable
            var_probs = []
            for i in range(n_vars):
                c_i = card[i]
                vals = uv[i]
                min_v = float(np.min(vals))
                max_v = float(np.max(vals))

                if max_v == min_v:
                    probs = np.full(c_i, 1.0 / c_i, dtype=np.float64)
                else:
                    shifted = vals - min_v if min_v < 0 else vals.copy()
                    total = float(np.sum(shifted))
                    if total > 1e-12:
                        probs = shifted / total
                    else:
                        probs = np.full(c_i, 1.0 / c_i, dtype=np.float64)

                # Apply probability floor to maintain exploration diversity
                if self.eps_floor > 0 and c_i > 1:
                    floor = min(self.eps_floor, 0.5 / c_i)
                    probs = (1.0 - c_i * floor) * probs + floor

                probs = probs / np.sum(probs)
                var_probs.append(probs)

            # Sample candidate, enforcing uniqueness if requested
            candidate = None
            cand = np.empty(n_vars, dtype=int)
            max_try = self.max_retries if unique_flag else 1

            for _ in range(max_try):
                for i in range(n_vars):
                    cand[i] = rng.choice(card[i], p=var_probs[i])
                cand_key = tuple(cand)
                if not unique_flag or cand_key not in seen:
                    candidate = cand
                    if unique_flag:
                        seen.add(cand_key)
                    break

            # Fallback if probability model is extremely concentrated
            if candidate is None:
                candidate = cand.copy()
                for _ in range(n_vars * 2):
                    flip_idx = rng.integers(0, n_vars)
                    c_f = card[flip_idx]
                    candidate[flip_idx] = (candidate[flip_idx] + rng.integers(1, c_f)) % c_f
                    cand_key = tuple(candidate)
                    if cand_key not in seen:
                        seen.add(cand_key)
                        break
                else:
                    seen.add(tuple(candidate))

            x_k = candidate
            f_k = float(f_func(x_k))
            pop[k] = x_k
            fitnesses[k, 0] = f_k

            # Online update for each chosen allele:
            # UV[i, x_k[i]] <- alpha * UV[i, x_k[i]] + (1 - alpha) * f_k
            a = self.alpha
            for i in range(n_vars):
                val_idx = x_k[i]
                uv[i][val_idx] = a * uv[i][val_idx] + (1.0 - a) * f_k

        self.pop_fitness = fitnesses
        self.last_uv_model = uv
        return pop
