"""
Tests for new benchmark objective functions in pateda.

Covers:
- HardJump
- OverlappedChains
- HTOP
- ParityModularConstraint (MCparity)
- DeceptiveStepTrap
- BimodalDeceptiveTrap
- BimodalNoisedDeceptiveTrap
- CNIAH
- LeadingTraps
- OneMaxPrime
"""

import pytest
import numpy as np

from pateda.functions import get_function
from pateda.functions.discrete_binary.toy_functions.hard_jump import (
    hard_jump,
    hard_jump_optimum,
    create_hard_jump_objective_function,
)
from pateda.functions.discrete_binary.problems.overlapped_chains import (
    overlapped_chains,
    overlapped_chains_optimum,
    generate_random_overlapped_chains,
    create_overlapped_chains_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.hierarchical_functions.htop import (
    htop,
    htop_optimum,
    create_htop_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.parity_modular import (
    parity_modular,
    parity_modular_optimum,
    create_parity_modular_objective_function,
)
from pateda.functions.discrete_binary.toy_functions.trap import (
    step_trap_n,
    step_trap_optimum,
    bimodal_trap_n,
    bimodal_trap_optimum,
)
from pateda.functions.discrete_binary.toy_functions.bimodal_noised_trap import (
    bimodal_noised_trap_n,
    bimodal_noised_trap_optimum,
    create_bimodal_noised_trap_objective_function,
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


class TestHardJump:
    """Test HardJump function (Lozada-Chang & Santana, 2011)"""

    def test_values(self):
        n = 10
        m = 4
        delta = 0.6

        all_ones = np.ones(n, dtype=int)
        subopt = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
        other = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])

        assert hard_jump(all_ones, m, delta) == 1.0
        assert hard_jump(subopt, m, delta) == 0.6
        assert hard_jump(other, m, delta) == 0.0
        assert hard_jump_optimum(n) == 1.0

    def test_objective_creation_and_vectorization(self):
        obj = create_hard_jump_objective_function(m=4, delta=0.6)
        pop = np.array([
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],  # optimum -> 1.0
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0],  # unitation 4 -> 0.6
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # unitation 0 -> 0.0
        ])
        fit = obj(pop)
        assert np.array_equal(fit, [1.0, 0.6, 0.0])

    def test_registry_lookup(self):
        fn = get_function("hard_jump")
        assert fn(np.ones(10), 4, 0.5) == 1.0


class TestOverlappedChains:
    """Test OverlappedChains Problem (Ohnishi et al., 2020)"""

    def test_values(self):
        chains = [np.array([0, 1, 2]), np.array([1, 2, 3])]
        targets = [np.array([1, 1, 1]), np.array([1, 1, 1])]

        vec_opt = np.array([1, 1, 1, 1])
        score = overlapped_chains(vec_opt, chains, targets)
        assert score == 6.0  # 3 + 3
        assert overlapped_chains_optimum(chains) == 6.0

        vec_mismatch = np.array([0, 0, 0, 0])
        # Chain 0: vec[0]=0 != target[0]=1 -> mismatch at j=0 -> score 0
        # Chain 1: vec[1]=0 != target[0]=1 -> mismatch at j=0 -> score 0
        assert overlapped_chains(vec_mismatch, chains, targets) == 0.0

    def test_random_generator_and_eda_obj(self):
        chains, targets = generate_random_overlapped_chains(n_vars=20, n_chains=5, chain_length=4, seed=42)
        obj = create_overlapped_chains_objective_function(chains, targets)
        pop = np.zeros((3, 20), dtype=int)
        fit = obj(pop)
        assert len(fit) == 3


class TestHTOP:
    """Test HTOP function (Caldwell et al., 2018)"""

    def test_values(self):
        p = 2  # N = 16
        # Level 1: 4 one-hot blocks -> 4 * 1 = 4 points.
        # Block 0: 0010 -> 10
        # Block 1: 1000 -> 00
        # Block 2: 0100 -> 01
        # Block 3: 1000 -> 00
        # Level 1 output string of 8 bits: [1,0, 0,0, 0,1, 0,0]
        # Level 2 Block 0: 1000 -> 00 (score 1)
        # Level 2 Block 1: 0100 -> 01 (score 1)
        # Total = 4 + 2 = 6.0
        vec_opt = np.array([
            0, 0, 1, 0,
            1, 0, 0, 0,
            0, 1, 0, 0,
            1, 0, 0, 0,
        ])
        assert htop(vec_opt, p=2) == 6.0
        assert htop_optimum(p=2) == 6.0

        vec_zeros = np.zeros(16, dtype=int)
        assert htop(vec_zeros, p=2) == 0.0

    def test_objective_function(self):
        obj = create_htop_objective_function(p=1)  # N = 4
        vec_onehot = np.array([1, 0, 0, 0])
        fit = obj(vec_onehot)
        assert fit[0] == 1.0


class TestParityModular:
    """Test MCparity function (Caldwell et al., 2018)"""

    def test_values_table2_match(self):
        # Table 2 from Caldwell et al. 2018: m=4 modules of n=4 bits
        # All 4 modules = 1000: within-module = 4, between-module = 0.0001 * 4^2 = 0.0016
        sol_4_1000 = np.array([
            1, 0, 0, 0,
            1, 0, 0, 0,
            1, 0, 0, 0,
            1, 0, 0, 0,
        ])
        assert abs(parity_modular(sol_4_1000, n_modules=4, module_size=4, p_weight=0.0001) - 4.0016) < 1e-6
        assert abs(parity_modular_optimum(n_modules=4, module_size=4, p_weight=0.0001) - 4.0016) < 1e-6

        # Mixed modules: 3 x 1000, 1 x 0100 -> within = 4, between = 0.0001 * (3^2 + 1^2) = 0.0010
        sol_mixed = np.array([
            1, 0, 0, 0,
            1, 0, 0, 0,
            1, 0, 0, 0,
            0, 1, 0, 0,
        ])
        assert abs(parity_modular(sol_mixed, n_modules=4, module_size=4, p_weight=0.0001) - 4.0010) < 1e-6


class TestStepAndBimodalTraps:
    """Test Step Trap and Bimodal Trap variants"""

    def test_step_trap(self):
        x_ones = np.ones(14, dtype=int)
        assert step_trap_n(x_ones, k=7, s=2) == 8.0
        assert step_trap_optimum(14, k=7, s=2) == 8.0

    def test_bimodal_trap(self):
        x_ones = np.ones(12, dtype=int)
        x_zeros = np.zeros(12, dtype=int)
        assert bimodal_trap_n(x_ones, k=6) == 12.0
        assert bimodal_trap_n(x_zeros, k=6) == 12.0
        assert bimodal_trap_optimum(12, k=6) == 12.0

    def test_bimodal_noised_trap(self):
        x_ones = np.ones(20, dtype=int)
        x_zeros = np.zeros(20, dtype=int)
        assert bimodal_noised_trap_n(x_ones) == 8.0
        assert bimodal_noised_trap_n(x_zeros) == 8.0
        assert bimodal_noised_trap_optimum(20) == 8.0


class TestCNIAH:
    """Test CNIAH function (Yu et al., 2025)"""

    def test_values(self):
        x_ones = np.ones(12, dtype=int)
        assert cniah_n(x_ones, k=4) == 12.0
        assert cniah_optimum(12, k=4) == 12.0

        x_partial = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
        assert cniah_n(x_partial, k=4) == 4.0


class TestLeadingTraps:
    """Test LeadingTraps function (Yu et al., 2025)"""

    def test_values(self):
        # 3 blocks of size 4 (n=12)
        # Block 0 all ones (trap=4), Block 1 3 ones (trap=0), Block 2 all ones (trap=4, but blocked!)
        vec = np.array([
            1, 1, 1, 1,  # block 0: 4
            1, 1, 1, 0,  # block 1: 0 (not optimal -> breaks chain!)
            1, 1, 1, 1,  # block 2: blocked (0 contribution)
        ])
        assert leading_traps_n(vec, k=4) == 4.0
        assert leading_traps_optimum(12, k=4) == 12.0


class TestOneMaxPrime:
    """Test OneMax' function (Yu et al., 2025)"""

    def test_values(self):
        vec_zeros = np.zeros(10, dtype=int)
        vec_ones = np.ones(10, dtype=int)
        vec_two = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])

        assert onemax_prime(vec_zeros) == 1.5
        assert onemax_prime(vec_ones) == 10.0
        assert onemax_prime(vec_two) == 2.0
        assert onemax_prime_optimum(10) == 10.0
