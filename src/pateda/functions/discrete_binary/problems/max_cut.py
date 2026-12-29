"""
Max-Cut problem for graph optimization benchmarking

Codification: Binary vector, one variable for each node.
1 means the node is in partition S, 0 means it is in partition V\\S.
Goal: Maximize the sum of weights of edges crossing the cut.

Besides loading Max-Cut instances from file, this module provides generators for
the two weighted-complete-graph Max-Cut families used by the GOMEA benchmark
suite (Bouter, Thierens & Bosman, "The Pitfalls and Potentials of Adding
Gene-invariance to Optimal Mixing", GECCO Companion 2025):

* **MaxCut-Full** -- fully connected graph, edge weights drawn from a
  ``Beta(alpha=100, beta=1)`` distribution scaled to ``[1, 5]``.
* **MaxCut-Geo**  -- ``n`` points placed uniformly at random in a
  ``1000 x 1000`` square; edge weight = floored Euclidean distance between the
  two endpoints.

Generated instances are written in the standard Max-Cut text format
(``n_nodes n_edges`` header, then ``u v w`` with 1-indexed vertices), which is
read by both :func:`pateda.functions.graph_utils.read_max_cut_graph` and the
GOMEA ``maxCut_t`` loader.

References
----------
- F. Barahona, M. Grotschel, M. Junger and G. Reinelt (1988). "An application of
  combinatorial optimization to statistical physics and circuit layout design."
  Operations Research 36(3). (Max-Cut)
- A. Bouter, D. Thierens and P. A. N. Bosman (2025). "The Pitfalls and
  Potentials of Adding Gene-invariance to Optimal Mixing." GECCO Companion.
  (MaxCut-Full and MaxCut-Geo instance generation.)
"""

import numpy as np
from pateda.functions.graph_utils import read_max_cut_graph

try:
    from pateda._accelerated import has_c_problems, c_problems
except ImportError:
    has_c_problems = lambda: False
    c_problems = None


class MaxCutInstance:
    """
    Represents an instance of the Max-Cut problem.
    """
    def __init__(self, n_nodes: int, adj_matrix: np.ndarray, weights: np.ndarray):
        self.n_nodes = n_nodes
        self.adj_matrix = adj_matrix
        self.weights = weights
        rows, cols = np.triu_indices(n_nodes, k=1)
        mask = (weights[rows, cols] != 0) | (adj_matrix[rows, cols] != 0)
        self.edge_i = np.ascontiguousarray(rows[mask], dtype=np.int64)
        self.edge_j = np.ascontiguousarray(cols[mask], dtype=np.int64)
        self.edge_w = np.ascontiguousarray(weights[rows[mask], cols[mask]], dtype=np.float64)

    @classmethod
    def from_file(cls, filepath: str):
        """Load instance from a Max-Cut file."""
        n_nodes, adj_matrix, weights = read_max_cut_graph(filepath)
        return cls(n_nodes, adj_matrix, weights)


def eval_max_cut(x: np.ndarray, instance: MaxCutInstance) -> float:
    """
    Evaluate the Max-Cut objective function for a binary vector.

    Args:
        x: Binary vector representing node partition.
        instance: The MaxCutInstance.

    Returns:
        Fitness value (sum of weights of edges crossing the cut).
    """
    if x.ndim == 2:
        x = x.flatten()

    if len(x) != instance.n_nodes:
        raise ValueError(f"Solution length ({len(x)}) does not match graph size ({instance.n_nodes})")

    if has_c_problems() and hasattr(instance, "edge_i"):
        x_c = np.ascontiguousarray(x, dtype=np.int64)
        return float(c_problems.c_evaluate_max_cut_single(x_c, instance.edge_i, instance.edge_j, instance.edge_w))

    # Fast vectorized cut calculation:
    # outer_diff[u, v] is 1 if x[u] != x[v], 0 otherwise
    outer_diff = np.abs(np.subtract.outer(x, x))

    # Sum of weights of crossing edges (each crossing edge is counted twice: u->v and v->u)
    total_cut_weight = 0.5 * np.sum(instance.weights * outer_diff)

    return float(total_cut_weight)


def create_max_cut_objective_function(instance: MaxCutInstance):
    """
    Create a Max-Cut objective function for use with EDAs.

    Args:
        instance: The MaxCutInstance.

    Returns:
        Objective function that takes a population array and returns fitness values.
    """
    def objective(population: np.ndarray) -> np.ndarray:
        """
        Evaluate Max-Cut for a population

        Args:
            population: 2D array of shape (pop_size, n_vars) or 1D array of shape (n_vars,)

        Returns:
            1D array of fitness values of shape (pop_size,) or shape (1,)
        """
        if population.ndim == 1:
            return np.array([eval_max_cut(population, instance)])

        pop_size = population.shape[0]
        if has_c_problems() and hasattr(instance, "edge_i"):
            pop_c = np.ascontiguousarray(population, dtype=np.int64)
            out = np.empty(pop_size, dtype=np.float64)
            c_problems.c_evaluate_max_cut_population(pop_c, instance.edge_i, instance.edge_j, instance.edge_w, out)
            return out

        fitness = np.zeros(pop_size)
        for i in range(pop_size):
            fitness[i] = eval_max_cut(population[i], instance)

        return fitness

    objective.evaluate_population = objective
    return objective


# ---------------------------------------------------------------------------
# Instance generators (weighted complete graphs): MaxCut-Full / MaxCut-Geo
# ---------------------------------------------------------------------------
def _instance_from_weight_matrix(weights: np.ndarray) -> "MaxCutInstance":
    """Build a fully-connected MaxCutInstance from a symmetric weight matrix."""
    n = weights.shape[0]
    weights = np.asarray(weights, dtype=float)
    np.fill_diagonal(weights, 0.0)
    adj = np.ones((n, n), dtype=bool)
    np.fill_diagonal(adj, False)
    return MaxCutInstance(n, adj, weights)


def generate_max_cut_full(n_nodes: int, seed=None,
                          weight_range=(1.0, 5.0)) -> "MaxCutInstance":
    """Generate a MaxCut-Full instance (complete graph, Beta(100,1) weights).

    Edge weights are drawn i.i.d.\\ from a ``Beta(alpha=100, beta=1)``
    distribution and linearly scaled to ``weight_range`` (``[1, 5]`` in the
    GOMEA paper), giving weights tightly concentrated near the top of the range.

    Args:
        n_nodes: Number of vertices.
        seed: RNG seed for reproducibility.
        weight_range: ``(lo, hi)`` the Beta samples are scaled into.

    Returns:
        A fully-connected :class:`MaxCutInstance`.
    """
    rng = np.random.default_rng(seed)
    lo, hi = weight_range
    w = np.zeros((n_nodes, n_nodes), dtype=float)
    iu = np.triu_indices(n_nodes, k=1)
    samples = lo + (hi - lo) * rng.beta(100.0, 1.0, size=iu[0].shape[0])
    w[iu] = samples
    w = w + w.T
    return _instance_from_weight_matrix(w)


def generate_max_cut_geo(n_nodes: int, seed=None, grid: float = 1000.0,
                         integer_coords: bool = True) -> "MaxCutInstance":
    """Generate a MaxCut-Geo instance (Euclidean-distance weighted complete graph).

    ``n_nodes`` points are placed uniformly at random in a ``grid x grid`` square
    and the weight of each edge is the floored Euclidean distance between its
    endpoints (satisfying the triangle inequality).

    Args:
        n_nodes: Number of vertices/points.
        seed: RNG seed for reproducibility.
        grid: Side length of the square the points are drawn in (default 1000).
        integer_coords: If True, points are integer coordinates in ``[0, grid)``.

    Returns:
        A fully-connected :class:`MaxCutInstance`; ``instance.points`` holds the
        generated coordinates.
    """
    rng = np.random.default_rng(seed)
    if integer_coords:
        pts = rng.integers(0, int(grid), size=(n_nodes, 2)).astype(float)
    else:
        pts = rng.random((n_nodes, 2)) * grid
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.floor(np.sqrt((diff ** 2).sum(axis=2)))
    inst = _instance_from_weight_matrix(dist)
    inst.points = pts
    return inst


def save_max_cut_instance(instance: "MaxCutInstance", filepath: str) -> int:
    """Write a MaxCutInstance to the standard Max-Cut text format.

    Format: first line ``n_nodes n_edges``; then one line ``u v w`` per edge with
    **1-indexed** vertices (``u < v``).  Compatible with
    :func:`pateda.functions.graph_utils.read_max_cut_graph` and the GOMEA
    ``maxCut_t`` loader.

    Args:
        instance: The instance to write.
        filepath: Output path.

    Returns:
        The number of edges written.
    """
    n = instance.n_nodes
    adj = np.asarray(instance.adj_matrix)
    w = np.asarray(instance.weights, dtype=float)
    iu = np.triu_indices(n, k=1)
    mask = adj[iu] if adj.dtype == bool else (adj[iu] != 0)
    us, vs = iu[0][mask], iu[1][mask]
    ws = w[iu][mask]
    with open(filepath, "w") as fh:
        fh.write(f"{n} {len(us)}\n")
        for u, v, ww in zip(us, vs, ws):
            wv = int(ww) if float(ww).is_integer() else ww
            fh.write(f"{u + 1} {v + 1} {wv}\n")
    return int(len(us))
