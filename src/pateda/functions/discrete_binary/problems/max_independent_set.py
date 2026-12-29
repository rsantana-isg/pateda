"""
Maximum Independent Set problem for graph optimization benchmarking

Codification: Binary vector, one variable for each node.
1 means the node is in the independent set, 0 otherwise.
Goal: Maximize set size subject to the constraint that no two selected nodes are adjacent.
"""

import numpy as np
from pateda.functions.graph_utils import read_dimacs_graph

try:
    from pateda._accelerated import has_c_problems, c_problems
except ImportError:
    has_c_problems = lambda: False
    c_problems = None


class MaxIndependentSetInstance:
    """
    Represents an instance of the Maximum Independent Set problem.
    """
    def __init__(self, n_nodes: int, adj_matrix: np.ndarray):
        self.n_nodes = n_nodes
        self.adj_matrix = adj_matrix
        rows, cols = np.triu_indices(n_nodes, k=1)
        mask = (adj_matrix[rows, cols] != 0)
        self.edge_i = np.ascontiguousarray(rows[mask], dtype=np.int64)
        self.edge_j = np.ascontiguousarray(cols[mask], dtype=np.int64)

    @classmethod
    def from_file(cls, filepath: str):
        """Load instance from a DIMACS .clq or .col file."""
        n_nodes, adj_matrix = read_dimacs_graph(filepath)
        return cls(n_nodes, adj_matrix)


def eval_max_independent_set(x: np.ndarray, instance: MaxIndependentSetInstance, penalty: float = None) -> float:
    """
    Evaluate the Maximum Independent Set objective function for a binary vector.

    Args:
        x: Binary vector representing node selection.
        instance: The MaxIndependentSetInstance.
        penalty: Penalty coefficient for edge violations. Defaults to n_nodes + 1.

    Returns:
        Fitness value (set size minus penalty for adjacent pairs).
    """
    if x.ndim == 2:
        x = x.flatten()

    if len(x) != instance.n_nodes:
        raise ValueError(f"Solution length ({len(x)}) does not match graph size ({instance.n_nodes})")

    if penalty is None:
        penalty = float(instance.n_nodes + 1)

    if has_c_problems() and hasattr(instance, "edge_i"):
        x_c = np.ascontiguousarray(x, dtype=np.int64)
        return float(c_problems.c_evaluate_max_independent_set_single(x_c, instance.edge_i, instance.edge_j, instance.n_nodes, float(penalty)))

    size = np.sum(x)
    selected = np.where(x == 1)[0]
    k = len(selected)

    if k <= 1:
        return float(size)

    # Sub-adjacency matrix of selected vertices
    sub_adj = instance.adj_matrix[selected][:, selected]
    violations = np.sum(sub_adj) // 2

    fitness = size - penalty * violations
    return float(fitness)


def create_max_independent_set_objective_function(instance: MaxIndependentSetInstance, penalty: float = None):
    """
    Create a Maximum Independent Set objective function for use with EDAs.

    Args:
        instance: The MaxIndependentSetInstance.
        penalty: Penalty coefficient.

    Returns:
        Objective function that takes a population array and returns fitness values.
    """
    pen = float(instance.n_nodes + 1) if penalty is None else float(penalty)

    def objective(population: np.ndarray) -> np.ndarray:
        if population.ndim == 1:
            return np.array([eval_max_independent_set(population, instance, pen)])

        pop_size = population.shape[0]
        if has_c_problems() and hasattr(instance, "edge_i"):
            pop_c = np.ascontiguousarray(population, dtype=np.int64)
            out = np.empty(pop_size, dtype=np.float64)
            c_problems.c_evaluate_max_independent_set_population(pop_c, instance.edge_i, instance.edge_j, instance.n_nodes, pen, out)
            return out

        fitness = np.zeros(pop_size)
        for i in range(pop_size):
            fitness[i] = eval_max_independent_set(population[i], instance, pen)

        return fitness

    objective.evaluate_population = objective
    return objective
