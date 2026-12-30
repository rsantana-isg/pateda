"""
Unconstrained Binary Quadratic Programming (uBQP) Functions

This module provides functions for evaluating and loading uBQP problems,
including multi-objective variants.
"""

import numpy as np
from typing import List, Tuple, Optional
from pathlib import Path


from collections import defaultdict
from pateda._accelerated import has_c_problems, c_problems


UBQP_BENCHMARK_KNOWN_OPTIMA = {
    "bqp100": 3955,
}


class UBQPInstance:
    """
    Represents an unconstrained Binary Quadratic Programming problem.

    A uBQP problem has the form:
    maximize sum_{(i,j)} w_{ij} * x_i * x_j

    For multi-objective problems, we have multiple objective functions,
    each with its own set of interaction weights.
    """

    def __init__(self, n_vars: int, n_objectives: int = 1):
        """
        Initialize a uBQP instance.

        Parameters
        ----------
        n_vars : int
            Number of binary variables
        n_objectives : int
            Number of objectives
        """
        self.n_vars = n_vars
        self.n_objectives = n_objectives
        # Each objective stores interactions as list of (i, j, weight) tuples
        self.objectives = [[] for _ in range(n_objectives)]
        self._c_data = None
        self._csr_mats = None

    def add_interaction(self, obj_idx: int, i: int, j: int, weight: float):
        """
        Add an interaction term to an objective.

        Parameters
        ----------
        obj_idx : int
            Objective index (0-based)
        i : int
            First variable index (1-based)
        j : int
            Second variable index (1-based)
        weight : float
            Interaction weight
        """
        self.objectives[obj_idx].append((i, j, weight))
        self._c_data = None
        self._csr_mats = None

    def _ensure_c_data(self):
        """Build and cache contiguous C arrays and CSR adjacency representation."""
        if self._c_data is not None:
            return

        c_data = []
        for obj_idx in range(self.n_objectives):
            interactions = self.objectives[obj_idx]
            edge_i = np.array([u - 1 for u, v, w in interactions], dtype=np.int64)
            edge_j = np.array([v - 1 for u, v, w in interactions], dtype=np.int64)
            weights = np.array([w for u, v, w in interactions], dtype=np.float64)

            diag = np.zeros(self.n_vars, dtype=np.float64)
            adj = [defaultdict(float) for _ in range(self.n_vars)]

            for u, v, w in interactions:
                u_0, v_0 = u - 1, v - 1
                if u_0 == v_0:
                    diag[u_0] += w
                else:
                    adj[u_0][v_0] += w
                    adj[v_0][u_0] += w

            adj_offsets = np.zeros(self.n_vars, dtype=np.int64)
            adj_degrees = np.zeros(self.n_vars, dtype=np.int64)
            neigh_list = []
            w_list = []

            for k in range(self.n_vars):
                adj_offsets[k] = len(neigh_list)
                adj_degrees[k] = len(adj[k])
                for neigh, w in sorted(adj[k].items()):
                    neigh_list.append(neigh)
                    w_list.append(w)

            adj_neighbors = np.array(neigh_list, dtype=np.int64)
            adj_weights = np.array(w_list, dtype=np.float64)

            c_data.append((
                edge_i, edge_j, weights,
                diag, adj_offsets, adj_degrees, adj_neighbors, adj_weights
            ))

        self._c_data = c_data

    def fused_spec(self):
        """Compiled-objective description for the fused local search (single objective only)."""
        if self.n_objectives != 1 or not has_c_problems():
            return None
        self._ensure_c_data()
        edge_i, edge_j, weights = self._c_data[0][:3]
        return ("ubqp", (edge_i, edge_j, weights))

    def _ensure_csr_mats(self):
        """Build and cache sparse CSR weight matrices for vectorized batch evaluation."""
        if self._csr_mats is not None:
            return
        from scipy.sparse import csr_matrix
        mats = []
        for interactions in self.objectives:
            if interactions:
                u = np.fromiter((e[0] - 1 for e in interactions), dtype=np.int64, count=len(interactions))
                v = np.fromiter((e[1] - 1 for e in interactions), dtype=np.int64, count=len(interactions))
                w = np.fromiter((e[2] for e in interactions), dtype=np.float64, count=len(interactions))
                mats.append(csr_matrix((w, (u, v)), shape=(self.n_vars, self.n_vars)))
            else:
                mats.append(csr_matrix((self.n_vars, self.n_vars), dtype=np.float64))
        self._csr_mats = mats

    def evaluate(self, solution: np.ndarray) -> np.ndarray:
        """
        Evaluate a solution or population on all objectives.

        Parameters
        ----------
        solution : np.ndarray
            Binary vector or matrix (pop_size, n_vars)

        Returns
        -------
        np.ndarray
            Objective values (single value or vector for each solution)
        """
        sol = np.asarray(solution)
        if sol.ndim == 2:
            # Sparse CSR matmul is exact (sum_{(i,j)} w_ij x_i x_j) and faster
            # than both the pure-Python loop (~900x) and the edge-list OpenMP
            # kernel (~3-4x on bqp250) without thread-barrier overhead.
            self._ensure_csr_mats()
            Xf = np.ascontiguousarray(sol, dtype=np.float64)
            pop_size = Xf.shape[0]
            results = np.empty((pop_size, self.n_objectives), dtype=np.float64)
            for obj_idx, Q in enumerate(self._csr_mats):
                results[:, obj_idx] = np.einsum("ij,ij->i", Xf @ Q, Xf)
            return results

        if has_c_problems():
            self._ensure_c_data()
            sol_arr = np.ascontiguousarray(sol, dtype=np.int64)
            results = np.zeros(self.n_objectives, dtype=np.float64)
            for obj_idx in range(self.n_objectives):
                edge_i, edge_j, weights = self._c_data[obj_idx][:3]
                results[obj_idx] = c_problems.c_evaluate_ubqp_single(
                    sol_arr, edge_i, edge_j, weights
                )
            return results

        # Reference Python fallback (single 1-D solution)
        return self._evaluate_single(sol)

    evaluate_population = evaluate

    def delta_evaluate(self, solution: np.ndarray, k: int, obj_idx: int = 0) -> float:
        """
        Compute fitness change Delta f when flipping bit k (0 <= k < n_vars).

        Parameters
        ----------
        solution : np.ndarray
            Binary vector (n_vars,)
        k : int
            0-based index of variable to flip
        obj_idx : int
            Objective index (default: 0)

        Returns
        -------
        float
            Change in fitness (f_new - f_old)
        """
        if has_c_problems():
            self._ensure_c_data()
            sol_arr = np.ascontiguousarray(solution, dtype=np.int64)
            (
                _, _, _,
                diag, adj_offsets, adj_degrees, adj_neighbors, adj_weights
            ) = self._c_data[obj_idx]
            return float(c_problems.c_ubqp_delta(
                sol_arr, k, diag[k], adj_offsets, adj_degrees, adj_neighbors, adj_weights
            ))

        # Fallback
        sol_flipped = solution.copy()
        sol_flipped[k] = 1 - sol_flipped[k]
        return float(self.evaluate(sol_flipped)[obj_idx] - self.evaluate(solution)[obj_idx])

    def _evaluate_single(self, solution: np.ndarray) -> np.ndarray:
        """
        Evaluate a single solution.

        Parameters
        ----------
        solution : np.ndarray
            Binary vector

        Returns
        -------
        np.ndarray
            Vector of objective values
        """
        results = np.zeros(self.n_objectives)

        for obj_idx, interactions in enumerate(self.objectives):
            value = 0.0
            for i, j, weight in interactions:
                # Convert from 1-based to 0-based indexing
                value += solution[i - 1] * solution[j - 1] * weight
            results[obj_idx] = value

        return results


def _default_ubqp_instances_dir() -> Path:
    """Return the packaged directory containing UBQP benchmark instances."""
    return Path(__file__).resolve().parent.parent.parent / "UBQP_Instances"


def evaluate_ubqp(solution: np.ndarray, ubqp_instance: UBQPInstance) -> np.ndarray:
    """
    Evaluate a solution or population on a uBQP instance.

    This is a wrapper function that can be used as a fitness function.

    Parameters
    ----------
    solution : np.ndarray
        Binary vector or matrix (pop_size, n_vars)
    ubqp_instance : UBQPInstance
        The uBQP problem instance

    Returns
    -------
    np.ndarray
        Objective values
    """
    return ubqp_instance.evaluate(solution)


def load_ubqp_benchmark_instance(
    instance_name: str,
    instances_dir: Optional[str] = None,
) -> Tuple[UBQPInstance, object]:
    """
    Load a packaged single-objective UBQP benchmark instance.

    Parameters
    ----------
    instance_name : str
        Benchmark name such as ``bqp50`` or ``bqp50.txt``.
    instances_dir : str, optional
        Directory containing benchmark files. When omitted, the packaged
        ``UBQP_Instances`` directory is used.
    """
    instances_path = Path(instances_dir) if instances_dir is not None else _default_ubqp_instances_dir()
    filename = instance_name if instance_name.endswith(".txt") else f"{instance_name}.txt"
    instance_file = instances_path / filename

    if not instance_file.exists():
        raise FileNotFoundError(f"UBQP instance file not found: {instance_file}")

    with instance_file.open("r", encoding="utf-8") as handle:
        handle.readline()  # Seed (unused)
        header = handle.readline().strip().split()
        n_vars = int(header[0])
        n_edges = int(header[1])
        instance = UBQPInstance(n_vars, n_objectives=1)

        for _ in range(n_edges):
            i_str, j_str, weight_str = handle.readline().strip().split()
            instance.add_interaction(0, int(i_str), int(j_str), float(weight_str))

    optimal_fitness = UBQP_BENCHMARK_KNOWN_OPTIMA.get(instance_file.stem, "Unknown")
    return instance, optimal_fitness


def build_ubqp_interaction_matrix(
    ubqp_instance: UBQPInstance,
    threshold_ratio: float = 0.0,
) -> np.ndarray:
    """
    Build a binary interaction matrix from UBQP edge strengths.

    Only off-diagonal interactions with ``abs(weight) >= max_abs_weight *
    threshold_ratio`` are retained.
    """
    if not 0.0 <= threshold_ratio <= 1.0:
        raise ValueError(
            f"threshold_ratio must be between 0.0 and 1.0, got {threshold_ratio}"
        )

    interaction_matrix = np.eye(ubqp_instance.n_vars, dtype=int)
    interactions = ubqp_instance.objectives[0]
    max_abs_weight = max((abs(weight) for _, _, weight in interactions), default=0.0)
    cutoff = max_abs_weight * threshold_ratio

    for i, j, weight in interactions:
        if i == j or abs(weight) < cutoff:
            continue

        left = i - 1
        right = j - 1
        interaction_matrix[left, right] = 1
        interaction_matrix[right, left] = 1

    return interaction_matrix


def load_ubqp_instance(filename: str, n_vars: int, n_objectives: int) -> UBQPInstance:
    """
    Load a uBQP instance from a file.

    Expected file format:
    - First line: seed (integer)
    - For each objective:
      - Line: objective_index n_edges
      - Following n_edges lines: i j weight

    Parameters
    ----------
    filename : str
        Path to the file
    n_vars : int
        Number of variables
    n_objectives : int
        Number of objectives

    Returns
    -------
    UBQPInstance
        The loaded uBQP instance
    """
    instance = UBQPInstance(n_vars, n_objectives)

    with open(filename, 'r') as f:
        # Read seed (not used)
        _ = int(f.readline().strip())

        for obj_idx in range(n_objectives):
            # Read objective header
            line = f.readline().strip().split()
            _, n_edges = int(line[0]), int(line[1])

            # Read edges
            for _ in range(n_edges):
                parts = f.readline().strip().split()
                i, j, weight = int(parts[0]), int(parts[1]), float(parts[2])
                instance.add_interaction(obj_idx, i, j, weight)

    return instance


def generate_random_ubqp(
    n_vars: int,
    density: float = 0.1,
    n_objectives: int = 1,
    weight_range: Tuple[float, float] = (-1.0, 1.0),
    seed: Optional[int] = None
) -> UBQPInstance:
    """
    Generate a random uBQP instance.

    Parameters
    ----------
    n_vars : int
        Number of variables
    density : float
        Density of non-zero interactions (0 to 1)
    n_objectives : int
        Number of objectives
    weight_range : tuple
        (min, max) range for interaction weights
    seed : int, optional
        Random seed for reproducibility

    Returns
    -------
    UBQPInstance
        The generated uBQP instance
    """
    if seed is not None:
        np.random.seed(seed)

    instance = UBQPInstance(n_vars, n_objectives)

    # Total possible interactions (including diagonal)
    n_possible = n_vars * n_vars
    n_interactions = int(n_possible * density)

    for obj_idx in range(n_objectives):
        # Generate random interactions
        for _ in range(n_interactions):
            i = np.random.randint(1, n_vars + 1)
            j = np.random.randint(1, n_vars + 1)
            weight = np.random.uniform(weight_range[0], weight_range[1])
            instance.add_interaction(obj_idx, i, j, weight)

    return instance


def save_ubqp_instance(instance: UBQPInstance, filename: str, seed: int = 0):
    """
    Save a uBQP instance to a file.

    Parameters
    ----------
    instance : UBQPInstance
        The uBQP instance to save
    filename : str
        Path to the output file
    seed : int
        Seed value to write (for compatibility)
    """
    with open(filename, 'w') as f:
        # Write seed
        f.write(f"{seed}\n")

        # Write each objective
        for obj_idx, interactions in enumerate(instance.objectives):
            f.write(f"{obj_idx + 1} {len(interactions)}\n")
            for i, j, weight in interactions:
                f.write(f"{i} {j} {weight}\n")


def create_max_cut_ubqp(adjacency_matrix: np.ndarray) -> UBQPInstance:
    """
    Create a uBQP instance from a Max-Cut problem.

    In Max-Cut, we want to partition graph vertices to maximize
    the number of edges between partitions.

    Parameters
    ----------
    adjacency_matrix : np.ndarray
        Adjacency matrix of the graph (symmetric)

    Returns
    -------
    UBQPInstance
        uBQP instance representing the Max-Cut problem
    """
    n_vars = adjacency_matrix.shape[0]
    instance = UBQPInstance(n_vars, n_objectives=1)

    # Add interactions for each edge
    # Max-Cut: maximize sum of w_ij * (x_i * (1-x_j) + (1-x_i) * x_j)
    # This can be reformulated as a uBQP problem
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if adjacency_matrix[i, j] != 0:
                weight = adjacency_matrix[i, j]
                # The reformulation leads to: w_ij - 2*w_ij*x_i*x_j
                # We only model the quadratic part here
                instance.add_interaction(0, i + 1, j + 1, -2 * weight)

    return instance


def create_set_packing_ubqp(sets: List[List[int]], weights: Optional[np.ndarray] = None) -> UBQPInstance:
    """
    Create a uBQP instance from a Set Packing problem.

    In Set Packing, we want to select a maximum weight collection
    of disjoint sets.

    Parameters
    ----------
    sets : list of lists
        Each inner list contains element indices
    weights : np.ndarray, optional
        Weight for each set (default: all 1.0)

    Returns
    -------
    UBQPInstance
        uBQP instance representing the Set Packing problem
    """
    n_sets = len(sets)
    instance = UBQPInstance(n_sets, n_objectives=1)

    if weights is None:
        weights = np.ones(n_sets)

    # Add linear terms (weights for selecting sets)
    for i in range(n_sets):
        instance.add_interaction(0, i + 1, i + 1, weights[i])

    # Add penalty terms for overlapping sets
    # Large negative weight for selecting both sets that share elements
    penalty = -2 * np.max(weights)
    for i in range(n_sets):
        for j in range(i + 1, n_sets):
            # Check if sets i and j overlap
            if set(sets[i]).intersection(set(sets[j])):
                instance.add_interaction(0, i + 1, j + 1, penalty)

    return instance
