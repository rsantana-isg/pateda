"""Most-probable-configuration (MPC/MAP) sampling for bounded-treewidth BNs.

Companion to :mod:`pateda.learning.bounded_bn`.  Because the junction-tree family
(``JT_*``) learns a BN whose treewidth is bounded by construction, its exact MPC
can be computed by junction-tree max-product in tractable time.  :class:`SampleBNWithMPC`
inserts that MPC as one individual (the BN analogue of MN-FDA-P's
:class:`~pateda.sampling.fda_mpc.SampleFDAWithMPC`), drawing the rest from a wrapped
base sampler.

Promoted from ``scripts/hboa_bounded_tw.py`` (which re-exports these for backward
compatibility) so the ``JT_*_MPC`` EDAs can be first-class algorithms.
"""
import numpy as np

from pateda.core.components import SamplingMethod


def _bn_family_factors(n_vars, model, cardinality):
    """Represent a BayesianNetworkModel as (cliques, tables): one factor per
    variable over its family {parents, var}, the dense CPD reshaped to a C-order
    joint potential.  The product of these factors is the BN joint, so
    max-product over them yields the exact MPC."""
    card = np.asarray(cardinality)
    cpds = model.parameters
    cliques, tables = [], []
    for v in range(n_vars):
        info = cpds[v]
        pa = [int(p) for p in info["parents"]]
        cpd = np.asarray(info["cpd"], dtype=float)
        if not pa:
            cliques.append([v])
            tables.append(cpd.ravel())                       # marginal p(v)
        else:
            m = len(pa)
            k = int(card[v])
            pcard = [int(card[p]) for p in pa]
            # CPD (config, v) with config mixed-radix first-parent-fastest ->
            # tensor over [pa0..pa{m-1}, v] in C-order (validated build).
            T = cpd.reshape((*reversed(pcard), k))
            T = np.transpose(T, list(range(m))[::-1] + [m])
            cliques.append(pa + [v])
            tables.append(T)
    return cliques, tables


def _bn_ancestral_argmax(n_vars, model, cardinality):
    """Greedy fallback: assign each variable (topological order) the argmax of
    its CPD given the already-assigned parents.  Used only if exact max-product
    ever reports intractable (never for a treewidth-bounded model)."""
    from pateda.sampling.bayesian_network import SampleBayesianNetwork
    card = np.asarray(cardinality)
    order = SampleBayesianNetwork(n_samples=1)._topological_sort(model.structure)
    cpds = model.parameters
    x = -np.ones(n_vars, dtype=int)
    for v in order:
        info = cpds[int(v)]
        pa = [int(p) for p in info["parents"]]
        cpd = np.asarray(info["cpd"], dtype=float)
        if not pa:
            x[v] = int(np.argmax(cpd.ravel()))
        else:
            pcard = [int(card[p]) for p in pa]
            cfg, mult = 0, 1
            for j, p in enumerate(pa):
                cfg += int(x[p]) * mult
                mult *= pcard[j]
            x[v] = int(np.argmax(cpd[cfg, :]))
    return x


def mpc_from_bn(n_vars, model, cardinality, order_method="min_degree"):
    """Exact most-probable configuration of a (bounded-treewidth) BN, by
    junction-tree max-product over the CPD family factors.  Falls back to the
    greedy ancestral argmax only if the model is reported intractable."""
    from pateda.inference.max_product_mpc import (
        max_product_mpc_cliques, MPCIntractable)
    cliques, tables = _bn_family_factors(n_vars, model, np.asarray(cardinality))
    for order in (order_method, "min_fill"):
        try:
            x, _ = max_product_mpc_cliques(cliques, tables,
                                           np.asarray(cardinality), order_method=order)
            return x
        except MPCIntractable:
            continue
    return _bn_ancestral_argmax(n_vars, model, np.asarray(cardinality))


class SampleBNWithMPC(SamplingMethod):
    """Bounded-treewidth BN sampling with the most-probable configuration
    inserted -- the BN analogue of :class:`~pateda.sampling.fda_mpc.SampleFDAWithMPC`
    (MN-FDA-P).

    The first individual is the exact MPC of the learned BN (junction-tree
    max-product; tractable because the treewidth is bounded by construction), the
    remaining ``n_samples - 1`` are drawn by the wrapped base sampler
    (:class:`~pateda.sampling.bayesian_network.SampleLocalStructureBN` for
    decision-graph EDAs, :class:`~pateda.sampling.bayesian_network.SampleBayesianNetwork`
    for the tabular ones)."""

    def __init__(self, base_sampler, n_samples, mpc_order="min_degree"):
        self.base = base_sampler
        self.n_samples = n_samples
        self.mpc_order = mpc_order

    def sample(self, n_vars, model, cardinality, aux_pop=None,
               aux_fitness=None, rng=None, **params):
        if rng is None:
            rng = np.random.default_rng()
        n = params.get("n_samples", self.n_samples)
        mpc = mpc_from_bn(n_vars, model, cardinality, self.mpc_order)
        if n <= 1:
            return mpc.reshape(1, n_vars)
        rest = self.base.sample(n_vars, model, cardinality, aux_pop=aux_pop,
                                aux_fitness=aux_fitness, rng=rng,
                                n_samples=n - 1)
        return np.vstack([mpc.reshape(1, n_vars), rest.astype(int)])
