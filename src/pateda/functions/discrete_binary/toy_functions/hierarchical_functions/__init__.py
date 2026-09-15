"""Hierarchical binary toy functions.

Benchmarks with a balanced-tree (multi-scale) structure, where building blocks
must be assembled correctly at every level:

* :mod:`hiff`             -- Hierarchical If-and-only-If (Watson et al., 1998).
* :mod:`htrap`            -- Hierarchical deceptive trap (HTrapK).
* :mod:`asymmetric_htrap` -- Asymmetric hierarchical deceptive trap (AsymHTrapK).

Definitions and references follow the GOMEA benchmark suite (Bouter, Thierens &
Bosman, "The Pitfalls and Potentials of Adding Gene-invariance to Optimal
Mixing", GECCO Companion 2025); see each module for the original sources.
"""

from pateda.functions.discrete_binary.toy_functions.hierarchical_functions.hiff import (
    hiff,
    hiff_optimum,
    create_hiff_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.hierarchical_functions.htrap import (
    hierarchical_trap,
    hierarchical_trap_optimum,
    create_hierarchical_trap_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.hierarchical_functions.asymmetric_htrap import (
    asymmetric_hierarchical_trap,
    asymmetric_hierarchical_trap_optimum,
    create_asymmetric_hierarchical_trap_objective_function,
)

__all__ = [
    "hiff",
    "hiff_optimum",
    "create_hiff_objective_function",
    "hierarchical_trap",
    "hierarchical_trap_optimum",
    "create_hierarchical_trap_objective_function",
    "asymmetric_hierarchical_trap",
    "asymmetric_hierarchical_trap_optimum",
    "create_asymmetric_hierarchical_trap_objective_function",
]
