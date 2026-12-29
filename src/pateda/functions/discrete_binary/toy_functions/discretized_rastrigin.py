"""
Discretized Rastrigin function for optimization benchmarking.

This is the binary-encoded Rastrigin problem used by Goldman & Punch in
"Parameter-less Population Pyramid" (GECCO 2014, Eq. 5) as a single-instance
benchmark with a knowable global optimum.  The standard Rastrigin function::

    f(z) = A * n + sum_i ( z_i^2 - A * cos(2 * pi * z_i) ),   z_i in [-5.12, 5.12]

is highly multimodal, completely separable, and has a single global minimum at
z = 0.  To apply a binary EDA to it, each of the ``n`` real variables is encoded
with ``bits_per_var`` bits (10 in the paper) using Gray coding, mapped evenly
onto the range ``[-5.12, 5.12]``.  A binary solution therefore has
``n * bits_per_var`` bits.

Following the pateda convention that fitness is *maximized* (see the user guide,
Section 3.6, and ``problems/ising.py`` which returns negated energy), the
objective returned here is the *negated* Rastrigin value, so that higher is
better and the (discretized) optimum is the maximum.
"""

import numpy as np


DEFAULT_LO = -5.12
DEFAULT_HI = 5.12
DEFAULT_A = 10.0


def decode_binary_to_real(x: np.ndarray, bits_per_var: int = 10,
                          lo: float = DEFAULT_LO, hi: float = DEFAULT_HI,
                          encoding: str = 'gray') -> np.ndarray:
    """
    Decode a binary vector into a vector of real numbers.

    Each variable is represented by ``bits_per_var`` bits (MSB first) and mapped
    uniformly onto ``[lo, hi]`` using ``2**bits_per_var`` evenly spaced levels.

    Args:
        x: Binary vector of length ``n_vars * bits_per_var``.
        bits_per_var: Number of bits per real variable (default: 10).
        lo: Lower bound of the real range (default: -5.12).
        hi: Upper bound of the real range (default: 5.12).
        encoding: 'gray' for Gray coding (default) or 'binary' for standard binary.

    Returns:
        1D array of decoded real variables.
    """
    n_bits = len(x)
    if n_bits % bits_per_var != 0:
        raise ValueError(
            f"Vector length ({n_bits}) must be a multiple of "
            f"bits_per_var ({bits_per_var})")

    n_params = n_bits // bits_per_var
    z = np.zeros(n_params)
    max_val = (1 << bits_per_var) - 1
    spacing = (hi - lo) / max_val

    for i in range(n_params):
        block = np.asarray(x[i * bits_per_var:(i + 1) * bits_per_var], dtype=int)

        if encoding == 'gray':
            # Decode Gray code to standard binary (cumulative XOR, MSB first).
            bin_block = np.zeros_like(block)
            bin_block[0] = block[0]
            for j in range(1, len(block)):
                bin_block[j] = bin_block[j - 1] ^ block[j]
            block = bin_block

        # Convert binary block (MSB first) to integer.
        val = 0
        for j, bit in enumerate(block):
            val += int(bit) * (1 << (bits_per_var - 1 - j))

        z[i] = lo + val * spacing

    return z


def rastrigin_real(z: np.ndarray, A: float = DEFAULT_A) -> float:
    """
    Evaluate the (minimization) Rastrigin function on real-valued variables.

    ``f(z) = A * n + sum_i ( z_i^2 - A * cos(2 * pi * z_i) )``, global minimum
    ``f(0) = 0``.  Returned as-is (lower is better); the binary objective negates
    it for maximization.

    Args:
        z: 1D array of real variables.
        A: Rastrigin amplitude constant (default: 10.0).

    Returns:
        Rastrigin function value.
    """
    z = np.asarray(z, dtype=float)
    n = len(z)
    return float(A * n + np.sum(z ** 2 - A * np.cos(2 * np.pi * z)))


def discretized_rastrigin(x: np.ndarray, bits_per_var: int = 10,
                          A: float = DEFAULT_A, lo: float = DEFAULT_LO,
                          hi: float = DEFAULT_HI, encoding: str = 'gray') -> float:
    """
    Evaluate the discretized Rastrigin function on a binary vector (maximization).

    The binary vector is decoded to reals (:func:`decode_binary_to_real`) and the
    Rastrigin value is negated so that higher is better, consistent with pateda's
    maximize convention.

    Args:
        x: Binary vector of length ``n_vars * bits_per_var`` (2D input is flattened).
        bits_per_var: Number of bits per real variable (default: 10).
        A: Rastrigin amplitude constant (default: 10.0).
        lo: Lower bound of the real range (default: -5.12).
        hi: Upper bound of the real range (default: 5.12).
        encoding: 'gray' (default) or 'binary'.

    Returns:
        Negated Rastrigin fitness value (higher is better).
    """
    if x.ndim == 2:
        x = x.flatten()

    z = decode_binary_to_real(x, bits_per_var, lo, hi, encoding)
    return -rastrigin_real(z, A)


def discretized_rastrigin_optimum(n_vars: int, bits_per_var: int = 10,
                                  A: float = DEFAULT_A, lo: float = DEFAULT_LO,
                                  hi: float = DEFAULT_HI) -> float:
    """
    Global-optimum fitness of :func:`discretized_rastrigin`.

    Because the function is separable and the real range is discretized, the
    optimum is attained when every variable takes the grid value closest to the
    Rastrigin minimizer (0).  That single-variable optimum is found by scanning
    all ``2**bits_per_var`` grid levels; the total optimum is ``n_vars`` times it
    (negated, so that it matches the maximized objective).

    Args:
        n_vars: Number of real variables (i.e. binary length / ``bits_per_var``).
        bits_per_var: Number of bits per real variable (default: 10).
        A: Rastrigin amplitude constant (default: 10.0).
        lo: Lower bound of the real range (default: -5.12).
        hi: Upper bound of the real range (default: 5.12).

    Returns:
        Maximum attainable fitness (negated per-grid minimum times ``n_vars``).
    """
    levels = np.linspace(lo, hi, 1 << bits_per_var)
    per_var = np.min(levels ** 2 - A * np.cos(2 * np.pi * levels)) + A
    return float(-(n_vars * per_var))


def create_discretized_rastrigin_objective_function(bits_per_var: int = 10,
                                                    A: float = DEFAULT_A,
                                                    lo: float = DEFAULT_LO,
                                                    hi: float = DEFAULT_HI,
                                                    encoding: str = 'gray'):
    """
    Create a discretized Rastrigin objective function for use with an EDA.

    Args:
        bits_per_var: Number of bits per real variable (default: 10).
        A: Rastrigin amplitude constant (default: 10.0).
        lo: Lower bound of the real range (default: -5.12).
        hi: Upper bound of the real range (default: 5.12).
        encoding: 'gray' (default) or 'binary'.

    Returns:
        Objective function that takes a 2D population array (or 1D vector) and
        returns a 1D array of fitness values (higher is better).

    Example:
        >>> f = create_discretized_rastrigin_objective_function()
        >>> population = np.random.randint(0, 2, size=(5, 30))  # 3 vars x 10 bits
        >>> fitness = f(population)
    """
    def objective(population: np.ndarray) -> np.ndarray:
        """
        Evaluate the discretized Rastrigin function for a population.

        Args:
            population: 2D array of shape (pop_size, n_vars) or 1D array (n_vars,).

        Returns:
            1D array of fitness values of shape (pop_size,) or shape (1,).
        """
        if population.ndim == 1:
            return np.array([discretized_rastrigin(
                population, bits_per_var, A, lo, hi, encoding)])

        pop_size = population.shape[0]
        fitness = np.zeros(pop_size)

        for i in range(pop_size):
            fitness[i] = discretized_rastrigin(
                population[i], bits_per_var, A, lo, hi, encoding)

        return fitness

    objective.evaluate_population = objective
    return objective
