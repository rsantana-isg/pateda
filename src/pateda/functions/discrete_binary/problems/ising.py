"""
Ising Model evaluation functions

Equivalent to MATEDA's EvalIsing.m and LoadIsing.m
The Ising model is a spin glass optimization problem used to test EDAs.
"""

import numpy as np
from typing import Optional, Tuple
from pathlib import Path


ISING_KNOWN_OPTIMA = {
    "SG_100_1": 136,
    "SG_100_2": 142,
    "SG_100_3": 142,
    "SG_100_4": 138,
}


def _default_ising_instances_dir() -> Path:
    """Return the packaged directory containing Ising benchmark instances."""
    return Path(__file__).resolve().parent.parent.parent / "Ising_Instances"


def _parse_ising_instance_name(instance_name: str) -> Tuple[int, int]:
    """Parse ``SG_<n>_<inst>`` benchmark names."""
    parts = instance_name.replace(".txt", "").split("_")
    if len(parts) != 3 or parts[0] != "SG":
        raise ValueError(
            "Invalid Ising instance name format: "
            f"{instance_name}. Parsed parts={parts!r}. Expected format: SG_<n>_<inst> "
            "where <n> is the number of variables and <inst> is the instance number."
        )
    return int(parts[1]), int(parts[2])


def load_ising(n: int, inst: int, instances_dir: str = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load an Ising model instance from file

    Equivalent to MATEDA's LoadIsing.m

    Args:
        n: Number of variables
        inst: Instance number
        instances_dir: Directory containing instance files. If None, uses default.

    Returns:
        Tuple of (lattice, inter):
            - lattice: Structure representing the J matrix (neighbors for each node)
                      Shape: (num_vars, max_neighbors + 1)
                      lattice[i, 0] = number of neighbors for variable i
                      lattice[i, 1:] = indices of neighbors (1-indexed)
            - inter: Interaction values between spins
                    Shape: (num_vars, max_neighbors)
                    inter[i, j] = interaction value between variable i and its j-th neighbor
    """
    if instances_dir is None:
        instances_dir = _default_ising_instances_dir()
    else:
        instances_dir = Path(instances_dir)

    instance_file = instances_dir / f"SG_{n}_{inst}.txt"

    if not instance_file.exists():
        raise FileNotFoundError(f"Ising instance file not found: {instance_file}")

    with open(instance_file, 'r') as fp:
        num_vars = int(fp.readline().strip())
        dim = int(fp.readline().strip())
        neigh = int(fp.readline().strip())
        _ = int(fp.readline().strip())

        # Initialize lattice and inter
        neighbor = int(2**neigh * dim)
        lattice = np.zeros((num_vars, neighbor + 1), dtype=int)
        inter = np.zeros((num_vars, neighbor), dtype=float)

        if num_vars != n:
            raise ValueError(
                f"Instance SG_{n}_{inst} file declares {num_vars} variables but {n} were expected"
            )

        # Load the structures from file
        for i in range(num_vars):
            line = fp.readline().strip().split()
            lattice[i, 0] = int(line[0])

            if lattice[i, 0] > 0:
                n_neighbors = int(lattice[i, 0])
                for j in range(n_neighbors):
                    lattice[i, j + 1] = int(line[1 + j]) + 1

                for j in range(n_neighbors):
                    inter[i, j] = float(line[1 + n_neighbors + j])

    return lattice, inter


def load_ising_benchmark_instance(
    instance_name: str,
    instances_dir: Optional[str] = None,
) -> Tuple[int, np.ndarray, np.ndarray, object]:
    """
    Load a packaged Ising benchmark instance by name.

    Returns ``(n_vars, lattice, inter, optimal_fitness)``.
    """
    n_vars, inst = _parse_ising_instance_name(instance_name)
    lattice, inter = load_ising(n_vars, inst, instances_dir)

    instance_base = instance_name.replace(".txt", "")
    optimal_fitness = ISING_KNOWN_OPTIMA.get(instance_base, "Unknown")

    return n_vars, lattice, inter, optimal_fitness


def build_ising_interaction_matrix(lattice: np.ndarray) -> np.ndarray:
    """Build a binary interaction matrix from the Ising lattice neighborhood structure."""
    n_vars = lattice.shape[0]
    interaction_matrix = np.eye(n_vars, dtype=int)

    for i in range(n_vars):
        for j in range(1, int(lattice[i, 0]) + 1):
            neighbor_idx = int(lattice[i, j]) - 1
            interaction_matrix[i, neighbor_idx] = 1
            interaction_matrix[neighbor_idx, i] = 1

    return interaction_matrix


from collections import defaultdict
from pateda._accelerated import has_c_problems, c_problems

_ISING_CACHE = {}


def _prepare_ising_c_data(lattice: np.ndarray, inter: np.ndarray):
    """Build and cache C-compatible contiguous arrays for an Ising instance."""
    cache_key = (id(lattice), id(inter))
    if cache_key in _ISING_CACHE:
        return _ISING_CACHE[cache_key]

    n_vars = lattice.shape[0]
    edge_i_list = []
    edge_j_list = []
    weights_list = []

    adj = [defaultdict(float) for _ in range(n_vars)]

    for i in range(n_vars):
        n_neigh = int(lattice[i, 0])
        for j in range(n_neigh):
            neigh = int(lattice[i, j + 1]) - 1
            w = float(inter[i, j])
            adj[i][neigh] += w
            if i < neigh:
                edge_i_list.append(i)
                edge_j_list.append(neigh)
                weights_list.append(w)

    edge_i = np.array(edge_i_list, dtype=np.int64)
    edge_j = np.array(edge_j_list, dtype=np.int64)
    weights = np.array(weights_list, dtype=np.float64)

    adj_offsets = np.zeros(n_vars, dtype=np.int64)
    adj_degrees = np.zeros(n_vars, dtype=np.int64)
    neigh_list = []
    w_list = []
    for k in range(n_vars):
        adj_offsets[k] = len(neigh_list)
        adj_degrees[k] = len(adj[k])
        for neigh, w in sorted(adj[k].items()):
            neigh_list.append(neigh)
            w_list.append(w)

    adj_neighbors = np.array(neigh_list, dtype=np.int64)
    adj_weights = np.array(w_list, dtype=np.float64)

    data = (edge_i, edge_j, weights, adj_offsets, adj_degrees, adj_neighbors, adj_weights)
    _ISING_CACHE[cache_key] = data
    return data


def eval_ising(ind: np.ndarray, lattice: np.ndarray, inter: np.ndarray) -> float:
    """
    Evaluate the Ising model for a binary vector configuration

    Equivalent to MATEDA's EvalIsing.m

    The Ising model computes the energy of a spin configuration. The goal is typically
    to minimize the energy (or maximize the negative energy).

    Args:
        ind: Binary individual/solution (vector of 0s and 1s representing spin configuration)
        lattice: Lattice structure from load_ising (neighbor information)
        inter: Interaction values from load_ising

    Returns:
        Energy value (negative of the sum of matching spin interactions)

    Note:
        The function returns the negative of the raw score, so minimizing this
        value corresponds to finding the optimal spin configuration.
    """
    if has_c_problems():
        edge_i, edge_j, weights = _prepare_ising_c_data(lattice, inter)[:3]
        ind_arr = np.ascontiguousarray(ind, dtype=np.int64)
        if ind_arr.ndim == 1:
            return float(c_problems.c_evaluate_ising_single(ind_arr, edge_i, edge_j, weights))
        else:
            out = np.zeros(ind_arr.shape[0], dtype=np.float64)
            c_problems.c_evaluate_ising_population(ind_arr, edge_i, edge_j, weights, out)
            return out

    # Reference Python fallback
    if ind.ndim == 2:
        return np.array([eval_ising(x, lattice, inter) for x in ind])

    r = 0.0
    n_vars = lattice.shape[0]

    for i in range(n_vars):
        if lattice[i, 0] > 0:
            for j in range(1, int(lattice[i, 0]) + 1):
                neighbor_idx = int(lattice[i, j]) - 1  # Convert to 0-indexed

                # Only count each interaction once (i < neighbor)
                if i < neighbor_idx:
                    # Check if spins match: 1 if match, -1 if differ
                    auxr = 2 * int(ind[i] == ind[neighbor_idx]) - 1
                    r += auxr * inter[i, j - 1]

    # Return negative (MATLAB version returns -1*r)
    return -r


def eval_ising_delta(ind: np.ndarray, k: int, lattice: np.ndarray, inter: np.ndarray) -> float:
    """Compute fitness change Delta f when flipping spin k (0 <= k < n_vars)."""
    if has_c_problems():
        _, _, _, adj_offsets, adj_degrees, adj_neighbors, adj_weights = _prepare_ising_c_data(lattice, inter)
        ind_arr = np.ascontiguousarray(ind, dtype=np.int64)
        return float(c_problems.c_ising_delta(
            ind_arr, k, adj_offsets, adj_degrees, adj_neighbors, adj_weights
        ))

    # Reference fallback
    flipped = ind.copy()
    flipped[k] = 1 - flipped[k]
    return float(eval_ising(flipped, lattice, inter) - eval_ising(ind, lattice, inter))


def create_ising_objective_function(n: int, inst: int, instances_dir: str = None):
    """
    Create an objective function for the Ising model

    Args:
        n: Number of variables
        inst: Instance number
        instances_dir: Directory containing instance files

    Returns:
        Objective function that takes a solution and returns fitness value

    Example:
        >>> ising_func = create_ising_objective_function(16, 1)
        >>> solution = np.random.randint(0, 2, 16)
        >>> fitness = ising_func(solution)
    """
    lattice, inter = load_ising(n, inst, instances_dir)

    def objective_function(solution: np.ndarray) -> float:
        return eval_ising(solution, lattice, inter)

    objective_function.evaluate_population = objective_function

    def fused_spec():
        """Compiled-objective description for the fused local search."""
        if not has_c_problems():
            return None
        edge_i, edge_j, weights = _prepare_ising_c_data(lattice, inter)[:3]
        return ("ising", (edge_i, edge_j, weights))

    objective_function.fused_spec = fused_spec
    return objective_function
