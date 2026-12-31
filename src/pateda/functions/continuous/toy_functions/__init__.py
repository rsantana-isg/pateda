"""Continuous toy functions.

Standard real-valued benchmark functions (sphere, Rastrigin, Rosenbrock,
Ackley, Griewank, Schwefel, Levy, Michalewicz, Zakharov, sum of powers,
Dixon-Price, Styblinski-Tang, ...).
"""

from pateda.functions.continuous.toy_functions.benchmarks import (
    sphere, rastrigin, rosenbrock, ackley, griewank,
    schwefel, levy, michalewicz, zakharov, sum_function,
    sum_of_powers, dixon_price, dixon_price_optimum, styblinski_tang,
    STYBLINSKI_TANG_ARGMIN, STYBLINSKI_TANG_MIN_PER_DIM,
    get_function, CONTINUOUS_FUNCTIONS,
)

__all__ = [
    'sphere', 'rastrigin', 'rosenbrock', 'ackley', 'griewank',
    'schwefel', 'levy', 'michalewicz', 'zakharov', 'sum_function',
    'sum_of_powers', 'dixon_price', 'dixon_price_optimum', 'styblinski_tang',
    'STYBLINSKI_TANG_ARGMIN', 'STYBLINSKI_TANG_MIN_PER_DIM',
    'get_function', 'CONTINUOUS_FUNCTIONS',
]
