"""Discrete binary toy functions.

Classic pseudo-boolean benchmark functions evaluated directly on a binary
string: OneMax, deceptive/trap families, additively decomposable functions,
contiguous-block functions, hierarchical functions, and the bit-pattern benchmarks
from Baluja & Davies (1997).
"""

from pateda.functions.discrete_binary.toy_functions.onemax import onemax
from pateda.functions.discrete_binary.toy_functions.deceptive import deceptive3
from pateda.functions.discrete_binary.toy_functions.trap import (
    trap_n,
    trap_partition,
    create_trap_objective_function,
    step_trap_partition,
    step_trap_n,
    step_trap_optimum,
    create_step_trap_objective_function,
    bimodal_trap_partition,
    bimodal_trap_n,
    bimodal_trap_optimum,
    create_bimodal_trap_objective_function,
    asymmetric_trap_partition,
    asymmetric_trap_n,
    asymmetric_trap_optimum,
    create_asymmetric_trap_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.bimodal_noised_trap import (
    bimodal_noised_trap_n,
    bimodal_noised_trap_partition,
    bimodal_noised_trap_optimum,
    create_bimodal_noised_trap_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.hard_jump import (
    hard_jump,
    hard_jump_optimum,
    create_hard_jump_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.parity_modular import (
    parity_modular,
    parity_modular_optimum,
    create_parity_modular_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.cniah import (
    cniah_n,
    cniah_optimum,
    create_cniah_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.leading_traps import (
    leading_traps_n,
    leading_traps_optimum,
    create_leading_traps_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.onemax_prime import (
    onemax_prime,
    onemax_prime_optimum,
    create_onemax_prime_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.hierarchical_functions import (
    hiff,
    hiff_optimum,
    create_hiff_objective_function,
    hierarchical_trap,
    hierarchical_trap_optimum,
    create_hierarchical_trap_objective_function,
    asymmetric_hierarchical_trap,
    asymmetric_hierarchical_trap_optimum,
    create_asymmetric_hierarchical_trap_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.hierarchical_functions.htop import (
    htop,
    htop_optimum,
    create_htop_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.discretized_rastrigin import (
    decode_binary_to_real as decode_binary_to_real_rastrigin,
    rastrigin_real,
    discretized_rastrigin,
    discretized_rastrigin_optimum,
    create_discretized_rastrigin_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.contiguous_block import (
    contiguous_block,
    contiguous_block_with_penalty,
    create_contiguous_block_function,
)
from pateda.functions.discrete_binary.toy_functions.additive_decomposable import (
    k_deceptive,
    gen_k_decep,
    gen_k_decep_overlap,
    decep3,
    decep_marta3,
    decep_marta3_new,
    decep3_mh,
    two_peaks_decep3,
    decep_venturini,
    hard_decep5,
    fhtrap1,
    first_polytree3_ochoa,
    first_polytree5_ochoa,
    fc2,
    fc3,
    fc4,
    fc5,
    create_k_deceptive_function,
    create_hiff_function,
    create_decep3_function,
    create_polytree3_function,
)
from pateda.functions.discrete_binary.toy_functions.tree_max import (
    TreeMaxInstance,
    generate_random_tree_max,
    eval_tree_max,
    create_tree_max_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.four_peaks import (
    head,
    tail,
    four_peaks,
    create_four_peaks_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.six_peaks import (
    six_peaks,
    create_six_peaks_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.continuous_peaks import (
    max_run,
    continuous_peaks,
    create_continuous_peaks_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.plateau import (
    plateau,
    create_plateau_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.checkerboard import (
    checkerboard,
    create_checkerboard_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.summation_cancellation import (
    decode_binary_to_real,
    summation_cancellation_real,
    summation_cancellation,
    create_summation_cancellation_objective_function,
)

__all__ = [
    "onemax",
    "deceptive3",
    "trap_n",
    "trap_partition",
    "create_trap_objective_function",
    "step_trap_partition",
    "step_trap_n",
    "step_trap_optimum",
    "create_step_trap_objective_function",
    "bimodal_trap_partition",
    "bimodal_trap_n",
    "bimodal_trap_optimum",
    "create_bimodal_trap_objective_function",
    "asymmetric_trap_partition",
    "asymmetric_trap_n",
    "asymmetric_trap_optimum",
    "create_asymmetric_trap_objective_function",
    "bimodal_noised_trap_n",
    "bimodal_noised_trap_partition",
    "bimodal_noised_trap_optimum",
    "create_bimodal_noised_trap_objective_function",
    "hard_jump",
    "hard_jump_optimum",
    "create_hard_jump_objective_function",
    "parity_modular",
    "parity_modular_optimum",
    "create_parity_modular_objective_function",
    "cniah_n",
    "cniah_optimum",
    "create_cniah_objective_function",
    "leading_traps_n",
    "leading_traps_optimum",
    "create_leading_traps_objective_function",
    "onemax_prime",
    "onemax_prime_optimum",
    "create_onemax_prime_objective_function",
    "hiff_optimum",
    "create_hiff_objective_function",
    "hierarchical_trap",
    "hierarchical_trap_optimum",
    "create_hierarchical_trap_objective_function",
    "asymmetric_hierarchical_trap",
    "asymmetric_hierarchical_trap_optimum",
    "create_asymmetric_hierarchical_trap_objective_function",
    "htop",
    "htop_optimum",
    "create_htop_objective_function",
    "decode_binary_to_real_rastrigin",
    "rastrigin_real",
    "discretized_rastrigin",
    "discretized_rastrigin_optimum",
    "create_discretized_rastrigin_objective_function",
    "contiguous_block",
    "contiguous_block_with_penalty",
    "create_contiguous_block_function",
    "k_deceptive",
    "gen_k_decep",
    "gen_k_decep_overlap",
    "decep3",
    "decep_marta3",
    "decep_marta3_new",
    "decep3_mh",
    "two_peaks_decep3",
    "decep_venturini",
    "hard_decep5",
    "hiff",
    "fhtrap1",
    "first_polytree3_ochoa",
    "first_polytree5_ochoa",
    "fc2",
    "fc3",
    "fc4",
    "fc5",
    "create_k_deceptive_function",
    "create_hiff_function",
    "create_decep3_function",
    "create_polytree3_function",
    "TreeMaxInstance",
    "generate_random_tree_max",
    "eval_tree_max",
    "create_tree_max_objective_function",
    "head",
    "tail",
    "four_peaks",
    "create_four_peaks_objective_function",
    "six_peaks",
    "create_six_peaks_objective_function",
    "max_run",
    "continuous_peaks",
    "create_continuous_peaks_objective_function",
    "plateau",
    "create_plateau_objective_function",
    "checkerboard",
    "create_checkerboard_objective_function",
    "decode_binary_to_real",
    "summation_cancellation_real",
    "summation_cancellation",
    "create_summation_cancellation_objective_function",
]
