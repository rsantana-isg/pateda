"""
Dominating Set problem for graph optimization benchmarking

Codification: Binary vector, one variable for each node.
1 means the node is in the dominating set, 0 otherwise.
Goal: Minimize dominating set size subject to the constraint that every node is dominated.
"""

import numpy as np
from pateda.functions.graph_utils import read_dimacs_graph

try:
    from pateda._accelerated import has_c_problems, c_problems
except ImportError:
    has_c_problems = lambda: False
    c_problems = None


class DominatingSetInstance:
    """
    Represents an instance of the Dominating Set problem.
    """
    def __init__(self, n_nodes: int, adj_matrix: np.ndarray):
        self.n_nodes = n_nodes
        self.adj_matrix = adj_matrix
        offsets = [0]
        neighbors = []
        degrees = []
        for i in range(n_nodes):
            neigh_i = np.where(adj_matrix[i] != 0)[0]
            degrees.append(len(neigh_i))
            neighbors.extend(neigh_i)
            offsets.append(len(neighbors))
        self.adj_offsets = np.ascontiguousarray(offsets[:-1], dtype=np.int64)
        self.adj_degrees = np.ascontiguousarray(degrees, dtype=np.int64)
        self.adj_neighbors = np.ascontiguousarray(neighbors, dtype=np.int64)

    @classmethod
    def from_file(cls, filepath: str):
        """Load instance from a DIMACS file."""
        n_nodes, adj_matrix = read_dimacs_graph(filepath)
        return cls(n_nodes, adj_matrix)


def eval_dominating_set(x: np.ndarray, instance: DominatingSetInstance, penalty: float = None) -> float:
    """
    Evaluate the Dominating Set objective function for a binary vector.

    Args:
        x: Binary vector representing node selection.
        instance: The DominatingSetInstance.
        penalty: Penalty coefficient for undominated nodes. Defaults to n_nodes + 1.

    Returns:
        Fitness value (n_nodes - set_size - penalty * undominated_nodes).
    """
    if x.ndim == 2:
        x = x.flatten()

    if len(x) != instance.n_nodes:
        raise ValueError(f"Solution length ({len(x)}) does not match graph size ({instance.n_nodes})")

    if penalty is None:
        penalty = float(instance.n_nodes + 1)

    if has_c_problems() and hasattr(instance, "adj_offsets"):
        x_c = np.ascontiguousarray(x, dtype=np.int64)
        return float(c_problems.c_evaluate_dominating_set_single(
            x_c, instance.adj_offsets, instance.adj_degrees, instance.adj_neighbors, instance.n_nodes, float(penalty)
        ))

    set_size = np.sum(x)

    # A node is dominated if it is in the dominating set or has an active neighbor
    # We can compute this using matrix-vector multiplication
    dominated = (x == 1) | (instance.adj_matrix @ x > 0)
    undominated_count = instance.n_nodes - np.sum(dominated)

    # Maximize fitness: start with n_nodes, subtract set size and penalty for violations
    fitness = instance.n_nodes - set_size - penalty * undominated_count
    return float(fitness)


def create_dominating_set_objective_function(instance: DominatingSetInstance, penalty: float = None):
    """
    Create a Dominating Set objective function for use with EDAs.

    Args:
        instance: The DominatingSetInstance.
        penalty: Penalty coefficient.

    Returns:
        Objective function that takes a population array and returns fitness values.
    """
    pen = float(instance.n_nodes + 1) if penalty is None else float(penalty)

    def objective(population: np.ndarray) -> np.ndarray:
        if population.ndim == 1:
            return np.array([eval_dominating_set(population, instance, pen)])

        pop_size = population.shape[0]
        if has_c_problems() and hasattr(instance, "adj_offsets"):
            pop_c = np.ascontiguousarray(population, dtype=np.int64)
            out = np.empty(pop_size, dtype=np.float64)
            c_problems.c_evaluate_dominating_set_population(
                pop_c, instance.adj_offsets, instance.adj_degrees, instance.adj_neighbors, instance.n_nodes, pen, out
            )
            return out

        fitness = np.zeros(pop_size)
        for i in range(pop_size):
            fitness[i] = eval_dominating_set(population[i], instance, pen)

        return fitness

    objective.evaluate_population = objective
    return objective
