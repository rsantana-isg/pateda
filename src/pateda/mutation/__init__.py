"""
Mutation operators for EDAs

This module implements mutation operators that can be applied after crossover
or sampling operations in EDAs.

Mutation in EDAs:
-----------------
While traditional EDAs rely primarily on probabilistic sampling, hybrid approaches
can incorporate mutation operators to maintain diversity and improve exploration.
Mutation can be applied:
- After crossover operations
- After probabilistic sampling
- As a standalone variation operator

Available Mutation Operators:
------------------------------
- Bit-Flip Mutation: Flips binary values with a specified probability
- Random-Reset Mutation: Resets discrete variables to uniform random values
- Frequency-Balance Mutation: Maintains balanced allele frequencies
- Swap Mutation: Swaps values at two positions in an individual
- Inversion Mutation: Reverses the sequence of genes in a contiguous segment
- Scramble Mutation: Randomly permutes genes in a contiguous segment

References:
-----------
- MATEDA-2.0 User Guide
- Larrañaga, P., & Lozano, J. A. (Eds.). (2002). "Estimation of Distribution
  Algorithms: A New Tool for Evolutionary Computation."
"""

from pateda.mutation.bitflip import bit_flip_mutation, BitFlipMutation
from pateda.mutation.random_reset import random_reset_mutation, RandomResetMutation
from pateda.mutation.frequency_balance import frequency_balance_mutation
from pateda.mutation.frequency_balance_component import FrequencyBalanceMutation
from pateda.mutation.frequency_balance_multivalue import (
    frequency_balance_multivalue_mutation,
)
from pateda.mutation.frequency_balance_multivalue_component import (
    FrequencyBalanceMultivalueMutation,
)
from pateda.mutation.swap import (
    swap_mutation,
    SwapMutation,
    LearnSwapMutation,
    SampleSwapMutation,
)
from pateda.mutation.inversion import (
    inversion_mutation,
    InversionMutation,
    LearnInversionMutation,
    SampleInversionMutation,
)
from pateda.mutation.scramble import (
    scramble_mutation,
    ScrambleMutation,
    LearnScrambleMutation,
    SampleScrambleMutation,
)

from pateda.mutation.novelty import NoveltyMutation

__all__ = [
    "NoveltyMutation",
    "bit_flip_mutation",
    "BitFlipMutation",
    "random_reset_mutation",
    "RandomResetMutation",
    "frequency_balance_mutation",
    "FrequencyBalanceMutation",
    "frequency_balance_multivalue_mutation",
    "FrequencyBalanceMultivalueMutation",
    "swap_mutation",
    "SwapMutation",
    "LearnSwapMutation",
    "SampleSwapMutation",
    "inversion_mutation",
    "InversionMutation",
    "LearnInversionMutation",
    "SampleInversionMutation",
    "scramble_mutation",
    "ScrambleMutation",
    "LearnScrambleMutation",
    "SampleScrambleMutation",
]
