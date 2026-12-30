"""
NK Landscape problem for optimization benchmarking

NK landscapes are a family of tunably rugged fitness landscapes used for
studying optimization in the presence of epistasis (variable interactions).

Two topologies are supported:

* ``circular`` -- each variable depends on ``k`` neighbours in a wrap-around
  ring (the classic MATEDA-2.0 structure).
* ``adjacent`` -- each subfunction spans ``k`` *consecutive* variables and the
  starting index shifts by one.  With ``wrap=False`` this is the **NK-S1**
  benchmark (consecutively overlapping NK landscape with shift 1) used by the
  GOMEA suite, which has ``n - k + 1`` subfunctions.  Because NK-S1 has a chain
  (bounded-treewidth) interaction graph, its global optimum can be computed
  exactly by dynamic programming (:func:`nk_chain_optimum`).

References
----------
- S. A. Kauffman (1993). "The Origins of Order." Oxford University Press. (NK)
- A. H. Wright, R. K. Thompson and J. Zhang (2000). "The computational
  complexity of N-K fitness functions." IEEE TEC 4(4). (exact optimum by DP)
- A. Bouter, D. Thierens and P. A. N. Bosman (2025). "The Pitfalls and
  Potentials of Adding Gene-invariance to Optimal Mixing." GECCO Companion.
  (NK-S1: subfunctions of size 5, shift 1, weights uniform in ``[0, 10^6)``.)

Based on MATEDA-2.0 NK landscape implementation.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict


def create_circular_nk_structure(n_vars: int, k: int) -> List[np.ndarray]:
    """
    Create circular NK landscape structure

    Each variable depends on its k/2 previous and k/2 subsequent neighbors
    in a circular (wrap-around) fashion.

    Args:
        n_vars: Number of variables
        k: Number of neighbors (0 < k < n_vars, should be even)

    Returns:
        List where each element i contains [i, neighbors...] indicating
        the variables that influence variable i

    Example:
        >>> structure = create_circular_nk_structure(5, 2)
        >>> # Variable 0 depends on itself and neighbors [4, 1]
    """
    structure = []

    for i in range(n_vars):
        # Calculate neighbors
        half_k = k // 2
        neighbors = list(range(i - half_k, i)) + list(range(i + 1, i + half_k + 1))

        # Handle wrap-around
        neighbors = [(n if n >= 0 else n + n_vars) for n in neighbors]
        neighbors = [(n if n < n_vars else n - n_vars) for n in neighbors]

        # Include the variable itself
        factor = [i] + neighbors
        structure.append(np.array(factor, dtype=int))

    return structure


def create_adjacent_nk_structure(n_vars: int, k: int,
                                 wrap: bool = False) -> List[np.ndarray]:
    """
    Create a consecutive ("adjacent") NK landscape structure.

    Each subfunction spans ``k`` consecutive variables and the starting index
    shifts by one.  With ``wrap=False`` (the NK-S1 setting) there are
    ``n_vars - k + 1`` subfunctions over indices ``[i, i+1, ..., i+k-1]`` for
    ``i = 0 .. n_vars-k``; with ``wrap=True`` there are ``n_vars`` subfunctions,
    wrapping around the end.

    Args:
        n_vars: Number of variables.
        k: Number of consecutive variables per subfunction (subfunction arity).
        wrap: Whether the neighbourhoods wrap around (default: False -> NK-S1).

    Returns:
        List of factor index arrays (each of length ``k``).
    """
    if k < 1 or k > n_vars:
        raise ValueError(f"require 1 <= k <= n_vars, got k={k}, n_vars={n_vars}")
    if wrap:
        return [np.array([(i + j) % n_vars for j in range(k)], dtype=int)
                for i in range(n_vars)]
    return [np.array([i + j for j in range(k)], dtype=int)
            for i in range(n_vars - k + 1)]


def create_random_nk_tables(
    structure: List[np.ndarray],
    cardinality: np.ndarray,
    random_seed: Optional[int] = None,
    weight_dist: str = "uniform",
    weight_scale: float = 1_000_000.0,
    legacy_rng: bool = True,
) -> List[np.ndarray]:
    """
    Create random lookup tables for NK landscape

    Args:
        structure: List of factor definitions (from ``create_*_nk_structure``).
        cardinality: Array of variable cardinalities (typically all 2 for binary).
        random_seed: Random seed for reproducibility.
        weight_dist: ``"uniform"`` -> floats in ``[0, 1)`` (default, classic NK);
            ``"uniform_int"`` -> integers in ``[0, weight_scale)`` (the NK-S1
            convention of the GOMEA suite, with ``weight_scale = 10^6``).
        weight_scale: Upper bound used by ``"uniform_int"``.
        legacy_rng: When ``True`` (default) draw the tables from the legacy
            global MT19937 generator (``np.random.seed`` + ``np.random.random``),
            reproducing the seeded output of releases <= 0.3.0 so that previously
            saved instances and published benchmark results stay reproducible from
            the same ``random_seed``. Set ``False`` to use the modern PCG64
            generator (``np.random.default_rng``); the same seed then yields a
            *different* landscape.

    Returns:
        List of random value tables, one for each factor.

    Note:
        Each table assigns a random value to each possible configuration
        of the variables in that factor.
    """
    if legacy_rng:
        # Legacy MT19937 path (matches releases <= 0.3.0).
        if random_seed is not None:
            np.random.seed(random_seed)

        def _draw_uniform(size):
            return np.random.random(size)

        def _draw_int(size):
            return np.random.randint(0, int(weight_scale), size=size).astype(float)
    else:
        rng = np.random.default_rng(random_seed)

        def _draw_uniform(size):
            return rng.random(size)

        def _draw_int(size):
            return rng.integers(0, int(weight_scale), size=size).astype(float)

    tables = []

    for factor in structure:
        # Calculate table size: product of cardinalities
        table_size = 1
        for var_idx in factor:
            table_size *= int(cardinality[var_idx])

        # Generate random values for this factor
        if weight_dist == "uniform_int":
            table = _draw_int(table_size)
        elif weight_dist == "uniform":
            table = _draw_uniform(table_size)
        else:
            raise ValueError(f"unknown weight_dist {weight_dist!r}")
        tables.append(table)

    return tables


from pateda._accelerated import has_c_problems, c_problems

_NK_CACHE = {}


def _prepare_nk_c_data(structure: List[np.ndarray], tables: List[np.ndarray], cardinality: np.ndarray):
    """Build and cache contiguous C arrays for an NK-landscape."""
    cache_key = (id(structure), id(tables))
    if cache_key in _NK_CACHE:
        return _NK_CACHE[cache_key]

    factor_flat = []
    factor_offsets = []
    factor_lengths = []
    for f in structure:
        factor_offsets.append(len(factor_flat))
        factor_lengths.append(len(f))
        factor_flat.extend(f)

    factor_flat = np.array(factor_flat, dtype=np.int64)
    factor_offsets = np.array(factor_offsets, dtype=np.int64)
    factor_lengths = np.array(factor_lengths, dtype=np.int64)

    tables_flat = []
    table_offsets = []
    for t in tables:
        table_offsets.append(len(tables_flat))
        tables_flat.extend(t)

    tables_flat = np.array(tables_flat, dtype=np.float64)
    table_offsets = np.array(table_offsets, dtype=np.int64)
    card_arr = np.ascontiguousarray(cardinality, dtype=np.int64)

    data = (factor_flat, factor_offsets, factor_lengths, tables_flat, table_offsets, card_arr)
    _NK_CACHE[cache_key] = data
    return data


def evaluate_nk_landscape(
    solution: np.ndarray,
    structure: List[np.ndarray],
    tables: List[np.ndarray],
    cardinality: np.ndarray
) -> float:
    """
    Evaluate a solution on NK landscape

    Args:
        solution: Binary (or discrete) solution vector
        structure: List of factor definitions
        tables: List of value tables
        cardinality: Variable cardinalities

    Returns:
        Sum of values from all factors (to be maximized)
    """
    if solution.ndim == 2:
        solution = solution.flatten()

    if has_c_problems():
        ff, fo, fl, tf, to, card = _prepare_nk_c_data(structure, tables, cardinality)
        sol_arr = np.ascontiguousarray(solution, dtype=np.int64)
        return float(c_problems.c_evaluate_nk_single(sol_arr, ff, fo, fl, tf, to, card))

    # Reference Python fallback
    total_value = 0.0

    for i, (factor, table) in enumerate(zip(structure, tables)):
        # Get values for variables in this factor
        factor_values = solution[factor]

        # Convert to index in the lookup table
        index = 0
        multiplier = 1
        for j in range(len(factor) - 1, -1, -1):
            var_idx = factor[j]
            val = int(factor_values[j])
            index += val * multiplier
            multiplier *= int(cardinality[var_idx])

        # Add value from table
        total_value += table[index]

    return total_value


class NKLandscape:
    """
    NK Landscape optimization problem

    Attributes:
        n_vars: Number of variables
        k: Number of neighbors per variable
        structure: Factor structure
        tables: Value tables for each factor
        cardinality: Variable cardinalities
    """

    def __init__(
        self,
        n_vars: int,
        k: int,
        cardinality: Optional[np.ndarray] = None,
        random_seed: Optional[int] = None,
        legacy_rng: bool = True
    ):
        """
        Initialize NK Landscape

        Args:
            n_vars: Number of variables
            k: Number of neighbors (epistasis level)
            cardinality: Variable cardinalities (default: all binary)
            random_seed: Random seed for generating tables
            legacy_rng: Draw the tables from the legacy MT19937 generator
                (default ``True``) so the same ``random_seed`` reproduces the
                landscapes of releases <= 0.3.0; set ``False`` for PCG64.
        """
        self.n_vars = n_vars
        self.k = k

        if cardinality is None:
            self.cardinality = 2 * np.ones(n_vars, dtype=int)
        else:
            self.cardinality = cardinality

        # Create circular structure
        self.structure = create_circular_nk_structure(n_vars, k)

        # Generate random tables
        self.tables = create_random_nk_tables(
            self.structure, self.cardinality, random_seed, legacy_rng=legacy_rng
        )

    def evaluate(self, solution: np.ndarray) -> float:
        """
        Evaluate a single solution

        Args:
            solution: Solution vector

        Returns:
            Fitness value (sum of factor values)
        """
        return evaluate_nk_landscape(
            solution, self.structure, self.tables, self.cardinality
        )

    def fused_spec(self):
        """Compiled-objective description for the fused local search (built from current state)."""
        if not has_c_problems():
            return None
        factor_flat = (
            np.concatenate([np.asarray(f, dtype=np.int64) for f in self.structure])
            if self.structure else np.zeros(0, dtype=np.int64)
        )
        factor_lengths = np.array([len(f) for f in self.structure], dtype=np.int64)
        factor_offsets = np.zeros(len(self.structure), dtype=np.int64)
        if len(factor_lengths) > 1:
            np.cumsum(factor_lengths[:-1], out=factor_offsets[1:])
        tables_flat = (
            np.concatenate([np.asarray(t, dtype=np.float64).ravel() for t in self.tables])
            if self.tables else np.zeros(0, dtype=np.float64)
        )
        table_lengths = np.array([len(t) for t in self.tables], dtype=np.int64)
        table_offsets = np.zeros(len(self.tables), dtype=np.int64)
        if len(table_lengths) > 1:
            np.cumsum(table_lengths[:-1], out=table_offsets[1:])
        card_arr = np.ascontiguousarray(self.cardinality, dtype=np.int64)
        return ("nk", (factor_flat, factor_offsets, factor_lengths, tables_flat, table_offsets, card_arr))

    def evaluate_population(self, population: np.ndarray) -> np.ndarray:
        """
        Evaluate a population of solutions

        Args:
            population: 2D array of shape (pop_size, n_vars)

        Returns:
            1D array of fitness values
        """
        if has_c_problems():
            ff, fo, fl, tf, to, card = _prepare_nk_c_data(self.structure, self.tables, self.cardinality)
            pop_arr = np.ascontiguousarray(population, dtype=np.int64)
            if pop_arr.ndim == 1:
                return np.array([float(c_problems.c_evaluate_nk_single(pop_arr, ff, fo, fl, tf, to, card))])
            out = np.zeros(pop_arr.shape[0], dtype=np.float64)
            c_problems.c_evaluate_nk_population(pop_arr, ff, fo, fl, tf, to, card, out)
            return out

        if population.ndim == 1:
            return np.array([self.evaluate(population)])

        pop_size = population.shape[0]
        fitness = np.zeros(pop_size)

        for i in range(pop_size):
            fitness[i] = self.evaluate(population[i])

        return fitness

    def save_instance(self, structure_file: str, tables_file: str):
        """
        Save NK landscape instance to files

        Args:
            structure_file: Path to save structure
            tables_file: Path to save tables
        """
        # Save structure
        np.savez(structure_file, structure=[s for s in self.structure])

        # Save tables
        np.savez(tables_file, tables=self.tables, cardinality=self.cardinality)

    @classmethod
    def load_instance(cls, structure_file: str, tables_file: str) -> 'NKLandscape':
        """
        Load NK landscape instance from files

        Args:
            structure_file: Path to structure file
            tables_file: Path to tables file

        Returns:
            NKLandscape instance
        """
        # Load files
        structure_data = np.load(structure_file, allow_pickle=True)
        tables_data = np.load(tables_file, allow_pickle=True)

        structure = structure_data['structure']
        tables = tables_data['tables']
        cardinality = tables_data['cardinality']

        # Create instance
        n_vars = len(structure)
        k = len(structure[0]) - 1  # Subtract the variable itself

        instance = cls.__new__(cls)
        instance.n_vars = n_vars
        instance.k = k
        instance.structure = list(structure)
        instance.tables = list(tables)
        instance.cardinality = cardinality

        return instance


def create_nk_objective_function(
    n_vars: int,
    k: int,
    random_seed: Optional[int] = None
):
    """
    Create an NK landscape objective function for use with EDA

    Args:
        n_vars: Number of variables
        k: Epistasis level (number of neighbors)
        random_seed: Random seed for reproducibility

    Returns:
        Objective function compatible with EDA framework

    Example:
        >>> nk_func = create_nk_objective_function(n_vars=50, k=4, random_seed=42)
        >>> population = np.random.randint(0, 2, (100, 50))
        >>> fitness = nk_func(population)
    """
    nk_landscape = NKLandscape(n_vars, k, random_seed=random_seed)

    def objective(population: np.ndarray) -> np.ndarray:
        return nk_landscape.evaluate_population(population)

    # Attach landscape for access to structure and tables
    objective.nk_landscape = nk_landscape

    return objective


# ---------------------------------------------------------------------------
# NK-S1 (consecutively overlapping NK landscape, shift 1) -- generation + exact
# optimum by dynamic programming over the chain interaction graph.
# ---------------------------------------------------------------------------
def nk_chain_optimum(structure: List[np.ndarray], tables: List[np.ndarray],
                     cardinality: np.ndarray) -> Tuple[float, np.ndarray]:
    """Exact global optimum of a consecutive (NK-S1) binary NK landscape by DP.

    Assumes the structure produced by ``create_adjacent_nk_structure(n, k,
    wrap=False)``: subfunction ``i`` spans consecutive variables
    ``[i, ..., i+k-1]`` and tables are indexed MSB-first (variable ``i`` is the
    most significant bit), exactly as :func:`evaluate_nk_landscape` reads them.
    The interaction graph is a chain of treewidth ``k-1``, so the maximum is
    found in ``O((n-k+1) 2^k)`` time.

    Args:
        structure: Consecutive factor definitions (each of length ``k``).
        tables: Value tables (one per subfunction), MSB-first indexed.
        cardinality: Variable cardinalities (must be all 2 -- binary).

    Returns:
        ``(best_value, best_solution)`` maximising the sum of subfunctions.
    """
    n = int(max(int(idx) for f in structure for idx in f)) + 1
    k = len(structure[0])
    if not np.all(np.asarray(cardinality) == 2):
        raise ValueError("nk_chain_optimum supports binary variables only")
    n_sub = len(structure)
    if n_sub != n - k + 1:
        raise ValueError("nk_chain_optimum requires a non-wrapping consecutive "
                         "(NK-S1) structure with n-k+1 subfunctions")
    mask = (1 << (k - 1)) - 1 if k > 1 else 0

    # dp[state] = (best_value, chosen_bits_list) for the first placed positions,
    # state = last (k-1) bits (MSB = oldest of the window), integer in [0, 2^(k-1)).
    if k == 1:
        best_val = 0.0
        sol = []
        for i in range(n):
            b0, b1 = tables[i][0], tables[i][1]
            sol.append(1 if b1 >= b0 else 0)
            best_val += max(b0, b1)
        return float(best_val), np.array(sol, dtype=int)

    dp = {}
    for pref in range(1 << (k - 1)):
        bits = [(pref >> (k - 2 - j)) & 1 for j in range(k - 1)]
        dp[pref] = (0.0, bits)

    for pos in range(k - 1, n):
        si = pos - k + 1
        ndp = {}
        for prev, (val, bits) in dp.items():
            for b in (0, 1):
                index = (prev << 1) | b            # k-bit window, var si is MSB
                new_val = val + float(tables[si][index])
                new_state = index & mask           # drop oldest bit -> last k-1
                cand = (new_val, bits + [b])
                if new_state not in ndp or cand[0] > ndp[new_state][0]:
                    ndp[new_state] = cand
        dp = ndp

    best_state = max(dp, key=lambda s: dp[s][0])
    best_val, best_bits = dp[best_state]
    return float(best_val), np.array(best_bits, dtype=int)


def generate_nk_s1(n_vars: int, k: int = 5, random_seed: Optional[int] = None,
                   weight_scale: float = 1_000_000.0,
                   compute_optimum: bool = True,
                   legacy_rng: bool = False):
    """Generate an NK-S1 instance (consecutive NK landscape, shift 1).

    Matches the GOMEA benchmark definition: ``n_vars - k + 1`` subfunctions of
    ``k`` consecutive variables, each with an independent table of ``2^k``
    integer weights drawn uniformly from ``[0, weight_scale)``.

    Args:
        n_vars: Number of binary variables.
        k: Subfunction size (default 5, the NK-S1 setting).
        random_seed: Seed for the weight tables.
        weight_scale: Upper bound of the integer weights (default ``10^6``).
        compute_optimum: If True, also return the exact optimum (chain DP).
        legacy_rng: Use the legacy MT19937 generator for the weight tables. This
            is a modern benchmark generator so it defaults to ``False`` (PCG64);
            set ``True`` only to reproduce output drawn from the global RNG.

    Returns:
        An :class:`NKLandscape` with ``.topology == "adjacent"``; if
        ``compute_optimum`` it also carries ``.optimum`` and ``.optimum_solution``.
    """
    cardinality = 2 * np.ones(n_vars, dtype=int)
    structure = create_adjacent_nk_structure(n_vars, k, wrap=False)
    tables = create_random_nk_tables(structure, cardinality, random_seed,
                                     weight_dist="uniform_int",
                                     weight_scale=weight_scale,
                                     legacy_rng=legacy_rng)
    inst = NKLandscape.__new__(NKLandscape)
    inst.n_vars = n_vars
    inst.k = k
    inst.cardinality = cardinality
    inst.structure = structure
    inst.tables = tables
    inst.topology = "adjacent"
    if compute_optimum:
        inst.optimum, inst.optimum_solution = nk_chain_optimum(
            structure, tables, cardinality)
    return inst
