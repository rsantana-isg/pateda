"""
Overlapped Chains Problem (OCP) for optimization benchmarking.

The Overlapped Chains Problem (OCP) introduces overlapping sub-problems where the
bits of each sub-problem in the overlapped parts used for calculating fitness vary
depending on the bit pattern of a candidate solution.

Definition:
-----------
Given problem size n_vars, N_c chains of length L_c:
- Chain C_i specifies variable indices (c_{i,0}, ..., c_{i, L_c-1})
- Target binary string B_i specifies target alleles (b_{i,0}, ..., b_{i, L_c-1})

For chain i, elements are checked in order j = 0...L_c-1. If x[c_{i,j}] != b_{i,j}
first occurs at position j = m, chain fitness f_i = m. If no mismatch occurs, f_i = L_c.
Total fitness F(x) = sum_{i=0}^{N_c-1} f_i.

References
----------
- Kei Ohnishi, Shota Ikeda, and Tian-Li Yu (2020). "A Test Problem with Difficulty
  in Decomposing into Sub-problems for Model-based Genetic Algorithms."
  In Proceedings of the Genetic and Evolutionary Computation Conference Companion
  (GECCO '20 Companion), pp. 221-222.
"""

from typing import List, Tuple, Callable, Optional
import numpy as np

try:
    from pateda._accelerated import has_c_problems, c_problems
except ImportError:
    has_c_problems = lambda: False
    c_problems = None


def _pack_chains_targets(chains: List[np.ndarray], targets: List[np.ndarray]):
    n_chains = len(chains)
    lengths = np.array([len(c) for c in chains], dtype=np.int64)
    offsets = np.empty(n_chains, dtype=np.int64)
    curr = 0
    for idx, length in enumerate(lengths):
        offsets[idx] = curr
        curr += length
    chain_vars = np.concatenate([np.asarray(c, dtype=np.int64) for c in chains])
    targets_arr = np.concatenate([np.asarray(t, dtype=np.int64) for t in targets])
    return (
        np.ascontiguousarray(chain_vars, dtype=np.int64),
        np.ascontiguousarray(targets_arr, dtype=np.int64),
        np.ascontiguousarray(offsets, dtype=np.int64),
        np.ascontiguousarray(lengths, dtype=np.int64)
    )


def evaluate_chain(vector: np.ndarray, chain: np.ndarray, target: np.ndarray) -> float:
    """
    Evaluate a single chain for a solution vector.

    Args:
        vector: Binary solution vector (1D array).
        chain: Variable indices for the chain (1D int array).
        target: Target binary alleles for the chain (1D int array).

    Returns:
        Score for this chain (0 to len(chain)).
    """
    length = len(chain)
    for j in range(length):
        if vector[chain[j]] != target[j]:
            return float(j)
    return float(length)


def overlapped_chains(
    vector: np.ndarray,
    chains: List[np.ndarray],
    targets: List[np.ndarray],
) -> float:
    """
    Evaluate the Overlapped Chains Problem (OCP).

    Args:
        vector: Binary solution vector.
        chains: List of chain variable index arrays.
        targets: List of target binary string arrays.

    Returns:
        Total fitness value across all chains.
    """
    if vector.ndim == 2:
        vector = vector.flatten()

    if has_c_problems() and chains:
        c_vars, c_targets, c_offsets, c_lengths = _pack_chains_targets(chains, targets)
        v_c = np.ascontiguousarray(vector, dtype=np.int64)
        return float(c_problems.c_evaluate_overlapped_chains_single(
            v_c, c_vars, c_targets, c_offsets, c_lengths
        ))

    total_fitness = 0.0
    for chain, target in zip(chains, targets):
        total_fitness += evaluate_chain(vector, chain, target)

    return total_fitness


def overlapped_chains_optimum(chains: List[np.ndarray]) -> float:
    """Global optimum fitness value for Overlapped Chains Problem."""
    return float(sum(len(c) for c in chains))


def generate_random_overlapped_chains(
    n_vars: int,
    n_chains: int = 25,
    chain_length: int = 20,
    seed: Optional[int] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Generate a random instance of the Overlapped Chains Problem (OCP).

    Args:
        n_vars: Total number of variables.
        n_chains: Number of chains N_c.
        chain_length: Length of each chain L_c.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (chains, targets).
    """
    rng = np.random.default_rng(seed)
    chains = []
    targets = []

    for _ in range(n_chains):
        chain_vars = rng.choice(n_vars, size=chain_length, replace=False)
        target_bits = rng.integers(0, 2, size=chain_length)
        chains.append(chain_vars)
        targets.append(target_bits)

    return chains, targets


def create_overlapped_chains_objective_function(
    chains: List[np.ndarray],
    targets: List[np.ndarray],
) -> Callable:
    """
    Create an Overlapped Chains Problem objective function for use with an EDA.

    Args:
        chains: List of chain variable index arrays.
        targets: List of target binary string arrays.

    Returns:
        Objective function accepting 1D vector or 2D population array.
    """
    c_packed = _pack_chains_targets(chains, targets) if (has_c_problems() and chains) else None

    def objective(population: np.ndarray) -> np.ndarray:
        if population.ndim == 1:
            return np.array([overlapped_chains(population, chains, targets)])

        pop_size = population.shape[0]
        if c_packed is not None:
            c_vars, c_targets, c_offsets, c_lengths = c_packed
            pop_c = np.ascontiguousarray(population, dtype=np.int64)
            out = np.empty(pop_size, dtype=np.float64)
            c_problems.c_evaluate_overlapped_chains_population(
                pop_c, c_vars, c_targets, c_offsets, c_lengths, out
            )
            return out

        fitness = np.zeros(pop_size, dtype=float)
        for i in range(pop_size):
            fitness[i] = overlapped_chains(population[i], chains, targets)

        return fitness

    objective.evaluate_population = objective
    return objective
