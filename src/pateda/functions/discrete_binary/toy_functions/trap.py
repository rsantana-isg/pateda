"""
Trap functions for optimization benchmarking.

The trap function is a classic deceptive benchmark in evolutionary computation:
the genome is split into non-overlapping blocks of ``k`` variables, and within
each block the fitness slope leads search towards the deceptive attractor
(all-zeros) and away from the block optimum (all-ones).

This module provides four members of the family, matching the definitions used
by the GOMEA benchmark suite (Bouter, Thierens & Bosman, "The Pitfalls and
Potentials of Adding Gene-invariance to Optimal Mixing", GECCO Companion 2025):

* ``trap_n``            -- concatenated deceptive trap (TrapK).
* ``bimodal_trap_n``    -- bimodal / folded deceptive trap (BimTrapK), two optima.
* ``asymmetric_trap_n`` -- asymmetric deceptive trap (AsymTrapK); optimum and
                           deceptive attractor are NOT complements.
* ``step_trap_n``       -- deceptive step trap (P3 papers), plateaus of size ``s``.

References
----------
- K. Deb and D. E. Goldberg (1993). "Analyzing deception in trap functions."
  FOGA 2. (concatenated deceptive trap)
- D. E. Goldberg, K. Deb and J. Horn (1992). "Massive multimodality, deception
  and genetic algorithms." PPSN II. (bimodal / folded trap)
- A. Bouter, D. Thierens and P. A. N. Bosman (2025). "The Pitfalls and
  Potentials of Adding Gene-invariance to Optimal Mixing." GECCO Companion.
  Eqs. 1, 3, 4 (TrapK, BimTrapK, AsymTrapK).  The asymmetric trap is introduced
  in that paper.
- B. W. Goldman and W. F. Punch (2014). "Parameter-less Population Pyramid."
  GECCO. (deceptive step trap; see ``step_trap_n``)

Also based on MATEDA-2.0 ``evalfunctrapn.m`` / ``Trapn.m``.
"""

import numpy as np
from typing import Union

try:
    from pateda._accelerated import has_c_problems, c_problems
except ImportError:
    has_c_problems = lambda: False
    c_problems = None



def trap_partition(vector: np.ndarray, n_trap: int) -> float:
    """
    Evaluate a single partition of the trap function

    Args:
        vector: Binary vector for this partition
        n_trap: Number of variables in the trap partition

    Returns:
        Fitness value for this partition

    Note:
        - If all bits are 1, returns n_trap (global optimum)
        - Otherwise, returns n_trap - 1 - sum(vector) (deceptive local optima)
    """
    s = np.sum(vector)
    if s == n_trap:
        return float(n_trap)
    else:
        return float(n_trap - 1 - s)


def trap_n(vector: np.ndarray, n_trap: int = 5) -> float:
    """
    Evaluate the non-overlapping trap function

    The function is decomposed into non-overlapping partitions of size n_trap.
    f(x) = f_d(x_0,...,x_{k-1}) + ... + f_d(x_{n-k},...,x_{n-1})

    where f_d is the deceptive trap function for each partition.

    Args:
        vector: Binary solution vector (1D array)
        n_trap: Number of variables in each trap partition (default: 5)

    Returns:
        Sum of trap values over all partitions

    Example:
        >>> x = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
        >>> trap_n(x, n_trap=5)
        9.0  # First partition: 5, second partition: 4
    """
    if vector.ndim == 2:
        vector = vector.flatten()

    if has_c_problems():
        v_arr = np.ascontiguousarray(vector, dtype=np.int64)
        return float(c_problems.c_evaluate_trap_n_single(v_arr, int(n_trap)))

    n_vars = len(vector)
    val = 0.0

    # Evaluate each partition
    for i in range(0, n_vars, n_trap):
        partition = vector[i:i + n_trap]
        val += trap_partition(partition, n_trap)

    return val


def step_trap_partition(vector: np.ndarray, k: int = 7, s: int = 2) -> float:
    """
    Evaluate a single partition of the deceptive step-trap function.

    The step-trap (Goldman & Punch, "Parameter-less Population Pyramid",
    GECCO 2014, Eq. 4) adds fitness plateaus of size ``s`` on top of the
    order-``k`` deceptive trap (Eq. 3)::

        trap(t)      = k        if t == k        (global optimum: all ones)
                     = k - 1 - t if t < k        (deceptive attractor: all zeros)
        step_trap(t) = floor( ((k - s) mod s + trap(t)) / s )

    where ``t`` is the number of ones in the partition.  The plateaus make the
    linkage between the block variables far harder to detect than in the plain
    trap, since neighbouring configurations share the same fitness.

    Args:
        vector: Binary vector for this partition.
        k: Number of variables in the trap partition (default: 7).
        s: Plateau (step) size (default: 2).

    Returns:
        Fitness value for this partition (higher is better).
    """
    t = int(np.sum(vector))
    if t == k:
        trap = k
    else:
        trap = k - 1 - t
    offset = (k - s) % s
    return float((offset + trap) // s)


def step_trap_n(vector: np.ndarray, k: int = 7, s: int = 2) -> float:
    """
    Evaluate the non-overlapping deceptive step-trap function.

    The genome is split into non-overlapping partitions of size ``k`` and the
    per-partition ``step_trap`` values are summed.  The global optimum is the
    all-ones string; the deceptive attractor is the all-zeros string.

    Args:
        vector: Binary solution vector (1D array; 2D input is flattened).
        k: Number of variables in each trap partition (default: 7).
        s: Plateau (step) size (default: 2).

    Returns:
        Sum of step-trap values over all partitions.

    Example:
        >>> x = np.ones(14, dtype=int)
        >>> step_trap_n(x, k=7, s=2)
        8.0  # two full blocks, each contributing floor((1 + 7) / 2) = 4
    """
    if vector.ndim == 2:
        vector = vector.flatten()

    if has_c_problems():
        v_arr = np.ascontiguousarray(vector, dtype=np.int64)
        return float(c_problems.c_evaluate_step_trap_single(v_arr, int(k), int(s)))

    n_vars = len(vector)
    val = 0.0

    for i in range(0, n_vars, k):
        val += step_trap_partition(vector[i:i + k], k, s)

    return val


def step_trap_optimum(n_vars: int, k: int = 7, s: int = 2) -> float:
    """
    Global-optimum fitness of :func:`step_trap_n` (reached at the all-ones string).

    Args:
        n_vars: Number of binary variables (should be a multiple of ``k``).
        k: Number of variables in each trap partition (default: 7).
        s: Plateau (step) size (default: 2).

    Returns:
        The maximum attainable fitness, ``(n_vars // k) * floor((k - s) mod s + k) / s)``.
    """
    per_block = ((k - s) % s + k) // s
    return float((n_vars // k) * per_block)


def create_step_trap_objective_function(k: int = 7, s: int = 2):
    """
    Create a deceptive step-trap objective function for use with an EDA.

    Args:
        k: Number of variables in each trap partition (default: 7).
        s: Plateau (step) size (default: 2).

    Returns:
        Objective function that takes a 2D population array (or 1D vector) and
        returns a 1D array of fitness values.

    Example:
        >>> step_func = create_step_trap_objective_function(k=7, s=2)
        >>> population = np.array([[1]*7 + [0]*7, [1]*14])
        >>> fitness = step_func(population)
    """
    def objective(population: np.ndarray) -> np.ndarray:
        """
        Evaluate the step-trap function for a population.

        Args:
            population: 2D array of shape (pop_size, n_vars) or 1D array (n_vars,).

        Returns:
            1D array of fitness values of shape (pop_size,) or shape (1,).
        """
        if population.ndim == 1:
            return np.array([step_trap_n(population, k, s)])

        pop_size = population.shape[0]
        if has_c_problems():
            pop_c = np.ascontiguousarray(population, dtype=np.int64)
            out = np.empty(pop_size, dtype=np.float64)
            c_problems.c_evaluate_step_trap_population(pop_c, int(k), int(s), out)
            return out

        fitness = np.zeros(pop_size)
        for i in range(pop_size):
            fitness[i] = step_trap_n(population[i], k, s)

        return fitness

    objective.evaluate_population = objective
    return objective


def create_trap_objective_function(n_trap: int = 5):
    """
    Create a trap function objective for use with EDA

    Args:
        n_trap: Number of variables in each trap partition

    Returns:
        Objective function that takes a 2D population array and returns fitness values

    Example:
        >>> trap_func = create_trap_objective_function(n_trap=5)
        >>> population = np.array([[1,1,1,1,1], [0,0,0,0,0]])
        >>> fitness = trap_func(population)
    """
    def objective(population: np.ndarray) -> np.ndarray:
        """
        Evaluate trap function for a population

        Args:
            population: 2D array of shape (pop_size, n_vars)

        Returns:
            1D array of fitness values of shape (pop_size,)
        """
        if population.ndim == 1:
            return np.array([trap_n(population, n_trap)])

        pop_size = population.shape[0]
        if has_c_problems():
            pop_c = np.ascontiguousarray(population, dtype=np.int64)
            out = np.empty(pop_size, dtype=np.float64)
            c_problems.c_evaluate_trap_n_population(pop_c, int(n_trap), out)
            return out

        fitness = np.zeros(pop_size)
        for i in range(pop_size):
            fitness[i] = trap_n(population[i], n_trap)

        return fitness

    objective.evaluate_population = objective
    return objective


# ---------------------------------------------------------------------------
# Bimodal (folded) deceptive trap -- BimTrapK
# ---------------------------------------------------------------------------
def bimodal_trap_partition(vector: np.ndarray, k: int = 6) -> float:
    """Evaluate a single block of the bimodal (folded) deceptive trap.

    Two optima per block: all-zeros and all-ones (both score ``k``); the
    deceptive attractor is at half ones.  Definition (GOMEA BimTrapK, Eq. 3;
    raw/unnormalised form as in the GOMEA C++ ``bimodalDeceptiveTrapBBO_t``)::

        g(x) = k                        if u(x) == 0 or u(x) == k
             = k - |2 u(x) - k| - 2     otherwise

    where ``u(x)`` is the number of ones.  ``k`` must be even and >= 4.
    """
    u = int(np.sum(vector))
    if u == 0 or u == k:
        return float(k)
    return float(k - abs(2 * u - k) - 2)


def bimodal_trap_n(vector: np.ndarray, k: int = 6) -> float:
    """Concatenated bimodal deceptive trap over non-overlapping blocks of size ``k``.

    Every block has two optima (all-zeros / all-ones), so the whole function has
    ``2^{n/k}`` global optima, all with fitness ``n`` (each block contributes
    ``k``).  ``k`` must be even and >= 4 (GOMEA constraint).

    Args:
        vector: Binary solution vector (2D input is flattened).
        k: Block size (even, >= 4; default 6).

    Returns:
        Sum of per-block bimodal-trap values.
    """
    if vector.ndim == 2:
        vector = vector.flatten()
    if k % 2 != 0 or k < 4:
        raise ValueError("bimodal trap requires an even block size k >= 4")
    if has_c_problems():
        v_arr = np.ascontiguousarray(vector, dtype=np.int64)
        return float(c_problems.c_evaluate_bimodal_trap_single(v_arr, int(k)))
    n = len(vector)
    return float(sum(bimodal_trap_partition(vector[i:i + k], k)
                     for i in range(0, n, k)))


def bimodal_trap_optimum(n_vars: int, k: int = 6) -> float:
    """Global-optimum fitness of :func:`bimodal_trap_n` (``n_vars``)."""
    return float((n_vars // k) * k)


def create_bimodal_trap_objective_function(k: int = 6):
    """Create a bimodal deceptive-trap objective (BimTrapK) for use with an EDA."""
    def objective(population: np.ndarray) -> np.ndarray:
        if population.ndim == 1:
            return np.array([bimodal_trap_n(population, k)])
        if has_c_problems():
            pop_c = np.ascontiguousarray(population, dtype=np.int64)
            out = np.empty(population.shape[0], dtype=np.float64)
            c_problems.c_evaluate_bimodal_trap_population(pop_c, int(k), out)
            return out
        return np.array([bimodal_trap_n(population[i], k)
                         for i in range(population.shape[0])])
    objective.evaluate_population = objective
    return objective


# ---------------------------------------------------------------------------
# Asymmetric deceptive trap -- AsymTrapK
# ---------------------------------------------------------------------------
def asymmetric_trap_partition(vector: np.ndarray, k: int = 5) -> float:
    """Evaluate a single block of the asymmetric deceptive trap.

    The block optimum is a single 0 in the first position and ones elsewhere
    (``u == k-1`` with ``x[0] == 0``); it is NOT the complement of the deceptive
    attractor (all-zeros).  Definition (GOMEA AsymTrapK, Eq. 4; raw form as in
    the GOMEA C++ gray-box ``asymmetricDeceptiveTrap_t``)::

        g(x) = k                        if u(x) == k-1 and x[0] == 0
             = k * (k - u(x)) / (k + 1) otherwise

    so the former all-ones optimum scores 0 and the all-zeros attractor scores
    ``k*k/(k+1)``.  ``k`` must be >= 4 (GOMEA constraint).

    Note: the GOMEA *black-box* ``asymmetricDeceptiveTrapBBO_t`` contains a bug
    (it ``return``s inside the block loop and therefore scores only the first
    block); the correct, summed behaviour implemented here matches the GOMEA
    gray-box subfunction version and its declared value-to-reach (``vtr = n``).
    """
    u = int(np.sum(vector))
    if u == k - 1 and int(vector[0]) == 0:
        return float(k)
    return float(k * (k - u) / (k + 1))


def asymmetric_trap_n(vector: np.ndarray, k: int = 5) -> float:
    """Concatenated asymmetric deceptive trap over non-overlapping blocks of size ``k``.

    Args:
        vector: Binary solution vector (2D input is flattened).
        k: Block size (>= 4; default 5).

    Returns:
        Sum of per-block asymmetric-trap values.  The global optimum is the
        string of blocks ``[0,1,...,1]`` with fitness ``n`` (each block ``k``).
    """
    if vector.ndim == 2:
        vector = vector.flatten()
    if k < 4:
        raise ValueError("asymmetric trap requires a block size k >= 4")
    if has_c_problems():
        v_arr = np.ascontiguousarray(vector, dtype=np.int64)
        return float(c_problems.c_evaluate_asym_trap_single(v_arr, int(k)))
    n = len(vector)
    return float(sum(asymmetric_trap_partition(vector[i:i + k], k)
                     for i in range(0, n, k)))


def asymmetric_trap_optimum(n_vars: int, k: int = 5) -> float:
    """Global-optimum fitness of :func:`asymmetric_trap_n` (``n_vars``)."""
    return float((n_vars // k) * k)


def create_asymmetric_trap_objective_function(k: int = 5):
    """Create an asymmetric deceptive-trap objective (AsymTrapK) for use with an EDA."""
    def objective(population: np.ndarray) -> np.ndarray:
        if population.ndim == 1:
            return np.array([asymmetric_trap_n(population, k)])
        if has_c_problems():
            pop_c = np.ascontiguousarray(population, dtype=np.int64)
            out = np.empty(population.shape[0], dtype=np.float64)
            c_problems.c_evaluate_asym_trap_population(pop_c, int(k), out)
            return out
        return np.array([asymmetric_trap_n(population[i], k)
                         for i in range(population.shape[0])])
    objective.evaluate_population = objective
    return objective
