"""Test functions for optimization.

Functions are organized by representation and by kind:

``discrete_binary/``      binary-string functions
    ``toy_functions/``    pseudo-boolean academic benchmarks
    ``problems/``         binary combinatorial optimization problems
``discrete_non_binary/``  integer / categorical functions
    ``toy_functions/``    integer benchmark functions
    ``problems/``         non-binary combinatorial problems
``continuous/``           real-valued functions
    ``toy_functions/``    real-valued benchmark functions
    ``problems/``         continuous problems

``graph_utils`` holds shared readers for graph instance files and is used by
both the binary graph problems and the non-binary graph problems.
"""

from typing import Callable

from pateda.functions import discrete_binary
from pateda.functions import discrete_non_binary
from pateda.functions import continuous
from pateda.functions import graph_utils

# Commonly used callables re-exported at the top level for convenience.
from pateda.functions.discrete_binary.toy_functions.onemax import onemax
from pateda.functions.discrete_binary.toy_functions.deceptive import deceptive3
from pateda.functions.discrete_binary.toy_functions.trap import (
    trap_n,
    step_trap_n,
    bimodal_trap_n,
    asymmetric_trap_n,
)
from pateda.functions.discrete_binary.toy_functions.bimodal_noised_trap import (
    bimodal_noised_trap_n,
)
from pateda.functions.discrete_binary.toy_functions.hard_jump import hard_jump
from pateda.functions.discrete_binary.toy_functions.parity_modular import parity_modular
from pateda.functions.discrete_binary.toy_functions.cniah import cniah_n
from pateda.functions.discrete_binary.toy_functions.leading_traps import leading_traps_n
from pateda.functions.discrete_binary.toy_functions.onemax_prime import onemax_prime
from pateda.functions.discrete_binary.toy_functions.hierarchical_functions import (
    hiff,
    hierarchical_trap,
    asymmetric_hierarchical_trap,
)
from pateda.functions.discrete_binary.toy_functions.hierarchical_functions.htop import htop
from pateda.functions.discrete_binary.toy_functions.discretized_rastrigin import (
    discretized_rastrigin,
)
from pateda.functions.discrete_binary.toy_functions.contiguous_block import (
    contiguous_block,
    contiguous_block_with_penalty,
    create_contiguous_block_function,
)
from pateda.functions.discrete_binary.problems.overlapped_chains import overlapped_chains


def get_function(name: str) -> Callable:
    """
    Get a simple scalar test function by name.

    Args:
        name: Function name (case-insensitive). MATEDA aliases are supported.

    Returns:
        Function callable.

    Raises:
        ValueError: If function name is unknown.
    """
    functions = {
        "onemax": onemax,
        "sum": onemax,  # MATEDA alias
        "deceptive3": deceptive3,
        "evalfuncdec3": deceptive3,  # MATEDA alias
        "trap": trap_n,
        "trap_n": trap_n,
        "step_trap": step_trap_n,
        "bimodal_trap": bimodal_trap_n,
        "asymmetric_trap": asymmetric_trap_n,
        "bimodal_noised_trap": bimodal_noised_trap_n,
        "hard_jump": hard_jump,
        "parity_modular": parity_modular,
        "mcparity": parity_modular,
        "cniah": cniah_n,
        "leading_traps": leading_traps_n,
        "onemax_prime": onemax_prime,
        "hiff": hiff,
        "hierarchical_trap": hierarchical_trap,
        "htrap": hierarchical_trap,  # alias
        "asymmetric_hierarchical_trap": asymmetric_hierarchical_trap,
        "asymmetric_htrap": asymmetric_hierarchical_trap,  # alias
        "htop": htop,
        "discretized_rastrigin": discretized_rastrigin,
        "contiguous_block": contiguous_block,
        "overlapped_chains": overlapped_chains,
    }

    if name.lower() in functions:
        return functions[name.lower()]
    else:
        raise ValueError(f"Unknown function: {name}")


__all__ = [
    "discrete_binary",
    "discrete_non_binary",
    "continuous",
    "graph_utils",
    "onemax",
    "deceptive3",
    "trap_n",
    "step_trap_n",
    "bimodal_trap_n",
    "asymmetric_trap_n",
    "bimodal_noised_trap_n",
    "hard_jump",
    "parity_modular",
    "cniah_n",
    "leading_traps_n",
    "onemax_prime",
    "hiff",
    "hierarchical_trap",
    "asymmetric_hierarchical_trap",
    "htop",
    "discretized_rastrigin",
    "contiguous_block",
    "contiguous_block_with_penalty",
    "create_contiguous_block_function",
    "overlapped_chains",
    "get_function",
]
