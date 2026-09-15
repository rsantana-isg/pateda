"""
Inference methods for probabilistic graphical models.

This module provides inference capabilities for:
- MAP (Maximum A Posteriori) computation
- k-MAP (k most probable configurations)
- Belief propagation
- Junction tree inference
- KMPC (K Most Probable Configurations) via Nilsson's partition scheme
"""

from pateda.inference.map_inference import (
    compute_map,
    compute_k_map,
    compute_map_decimation,
    MAPInference
)

from pateda.inference.kmpc import (
    KMPCResult,
    KMPCUnivariate,
    KMPCTree,
    KMPCJunctionTree,
    KMPCBayesianNetwork,
    compute_kmpc,
)

from pateda.inference.max_product_mpc import (
    max_product_mpc,
    MPCIntractable,
)

from pateda.inference.model_mpc import (
    compute_model_mpc,
    compute_mpc_markov_chain,
    compute_mpc_mixture,
    mixture_components,
    mixture_config_logprob,
    factorized_config_logprob,
)

__all__ = [
    'compute_map',
    'compute_k_map',
    'compute_map_decimation',
    'MAPInference',
    # exact MPC via junction-tree max-product
    'max_product_mpc',
    'MPCIntractable',
    # MPC for more model families (Markov chain: exact; mixtures: approximate)
    'compute_model_mpc',
    'compute_mpc_markov_chain',
    'compute_mpc_mixture',
    'mixture_components',
    'mixture_config_logprob',
    'factorized_config_logprob',
    # KMPC
    'KMPCResult',
    'KMPCUnivariate',
    'KMPCTree',
    'KMPCJunctionTree',
    'KMPCBayesianNetwork',
    'compute_kmpc',
]
