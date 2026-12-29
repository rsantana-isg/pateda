"""Log-probability (log-score) of solutions under any discrete pateda model.

``model_logprob(model, X, cardinality)`` returns ``log P(x)`` for every row of ``X``.
It is built on a common *factor-graph view* of the model (:func:`build_factor_graph`)
that is also what :mod:`pateda.inference.clique_moves` uses to compute changes in
probability when a clique is changed.  See ``docs/model_probability_predictors_assessment.md``.

What the returned number means depends on the model (``model_score_info``):

=============================================  ===========================================
model                                          score
=============================================  ===========================================
FactorizedModel / TreeModel (UMDA, Tree,       exact normalized ``log P`` (product of
MIMIC, BMDA, Markov chain, FDA, MN-FDA/G)      the conditional tables)
BayesianNetworkModel (EBNA, BOA, LFDA,         exact normalized ``log P`` (tabular CPDs or
hBOA decision graphs, JT-bounded BN)           decision trees / graphs)
MixtureModel of the above                      exact ``log sum_k w_k P_k(x)``
MarkovNetworkModel, Kikuchi (MN-EDA)           UNNORMALIZED ``sum_R c_R log p_R(x_R)``
MarkovNetworkModel, MOA                        pseudo-log-likelihood ``sum_i log P(x_i|N_i)``
=============================================  ===========================================

Unnormalized scores and pseudo-likelihoods are exact for *ranking* solutions and for
*differences* between solutions (the partition function cancels) but not as absolute
log-probabilities.  Continuous Gaussian / GMRF / vine-copula / Gaussian-mixture models
are handled by :mod:`pateda.inference.continuous_logprob` (exact ``log pdf``);
neural-network models are not supported (``NotImplementedError``).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from pateda.core.models import (
    BayesianNetworkModel,
    FactorizedModel,
    MarkovNetworkModel,
    MixtureModel,
    Model,
    TreeModel,
)

_TINY = 1e-300


# --------------------------------------------------------------------------- #
# Factors
# --------------------------------------------------------------------------- #
class TableFactor:
    """Dense log-factor: ``log`` has one axis per variable of ``scope`` (in that
    order); the factor contributes ``weight * log[x[scope]]``."""

    __slots__ = ("scope", "log", "weight", "_scope_set")

    def __init__(self, scope: Sequence[int], log_table: np.ndarray, weight: float = 1.0):
        self.scope = tuple(int(v) for v in scope)
        self.log = np.asarray(log_table, dtype=float)
        self.weight = float(weight)
        self._scope_set = frozenset(self.scope)

    def log_at(self, X: np.ndarray) -> np.ndarray:
        """Contribution of the factor for every row of ``X`` -> ``(m,)``."""
        if not self.scope:
            return np.full(X.shape[0], self.weight * float(self.log))
        return self.weight * self.log[tuple(X[:, v] for v in self.scope)]

    def dense(self, card: np.ndarray) -> Tuple[Tuple[int, ...], np.ndarray]:
        """``(sorted scope, weighted log table with axes in sorted-scope order)``."""
        order = np.argsort(self.scope)
        return (tuple(self.scope[i] for i in order),
                self.weight * np.transpose(self.log, order))

    def contrib(self, X: np.ndarray, S: Tuple[int, ...], card: np.ndarray) -> np.ndarray:
        """Contribution when the variables ``S`` (sorted) take *every* configuration
        and the others stay as in each row of ``X``.  Returned with shape
        ``(m, *[card[v] if v in scope else 1 for v in S])`` (broadcastable against
        the full ``(m, *card[S])`` tensor)."""
        free = [v for v in S if v in self._scope_set]
        fixed = [v for v in self.scope if v not in S]
        axes = [self.scope.index(v) for v in fixed] + [self.scope.index(v) for v in free]
        fcards = [int(card[v]) for v in fixed]
        Lt = np.transpose(self.log, axes).reshape(
            int(np.prod(fcards)) if fcards else 1, *[int(card[v]) for v in free])
        flat = np.zeros(X.shape[0], dtype=np.int64)
        for v, c in zip(fixed, fcards):
            flat = flat * c + X[:, v]
        sub = Lt[flat]
        shape = (X.shape[0],) + tuple(int(card[v]) if v in self._scope_set else 1 for v in S)
        return self.weight * sub.reshape(shape)


class LocalStructureFactor:
    """Factor ``P(v | parents)`` given by a decision tree / graph CPD
    (``bayes_nets.local_structure.LocalStructureCPD``); never expanded to a table."""

    def __init__(self, var: int, local):
        self.var = int(var)
        self.local = local
        self.parents = tuple(int(p) for p in local.parents)
        self.scope = self.parents + (self.var,)
        self._scope_set = frozenset(self.scope)
        self.weight = 1.0

    def log_at(self, X: np.ndarray) -> np.ndarray:
        if self.parents:
            P = self.local.prob_matrix(X[:, list(self.parents)])
        else:
            P = np.broadcast_to(self.local.leaf_probs[self.local.root.dist],
                                (X.shape[0], self.local.var_card))
        return np.log(np.maximum(P[np.arange(X.shape[0]), X[:, self.var]], _TINY))

    def dense(self, card: np.ndarray) -> Tuple[Tuple[int, ...], np.ndarray]:
        """Expand the decision tree / graph to a dense log table (sorted scope)."""
        sv = tuple(sorted(self.scope))
        cards = [int(card[v]) for v in sv]
        cfgs = np.stack([a.ravel() for a in np.indices(cards)], axis=1)
        X = np.zeros((cfgs.shape[0], len(card)), dtype=np.int64)
        X[:, list(sv)] = cfgs
        return sv, self.log_at(X).reshape(cards)

    def contrib(self, X: np.ndarray, S: Tuple[int, ...], card: np.ndarray) -> np.ndarray:
        free = [v for v in S if v in self._scope_set]
        fcards = [int(card[v]) for v in free]
        n_cfg = int(np.prod(fcards))
        cfgs = np.stack([a.ravel() for a in np.indices(fcards)], axis=1)  # C-order
        out = np.empty((X.shape[0], n_cfg))
        Xc = X.copy()
        for j in range(n_cfg):
            Xc[:, free] = cfgs[j]
            out[:, j] = self.log_at(Xc)
        shape = (X.shape[0],) + tuple(int(card[v]) if v in self._scope_set else 1 for v in S)
        return out.reshape(shape)


Factor = Union[TableFactor, LocalStructureFactor]


# --------------------------------------------------------------------------- #
# Factor graph
# --------------------------------------------------------------------------- #
@dataclass
class CliqueScope:
    """A clique, as the variable sets a move can change: ``new`` are the variables
    the clique "owns" (the child of a BN family, the ``n_new`` variables of an FDA
    clique) and ``all`` the whole clique (parents / overlap included)."""

    new: Tuple[int, ...]
    all: Tuple[int, ...]
    component: int = 0


class FactorGraph:
    """A model as a list of log-factors; ``logprob(X) = sum_f factor.log_at(X)``."""

    def __init__(self, cardinality, factors: List[Factor], scopes: List[CliqueScope],
                 normalized: bool, kind: str):
        self.cardinality = np.asarray(cardinality, dtype=int)
        self.n_vars = len(self.cardinality)
        self.factors = factors
        self.scopes = scopes
        self.normalized = normalized
        self.kind = kind
        self.touching: List[List[int]] = [[] for _ in range(self.n_vars)]
        for k, f in enumerate(factors):
            for v in f.scope:
                self.touching[v].append(k)

    def logprob(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros(X.shape[0])
        for f in self.factors:
            out += f.log_at(X)
        return out

    def touching_factors(self, S: Sequence[int]) -> List[Factor]:
        idx = sorted({k for v in S for k in self.touching[v]})
        return [self.factors[k] for k in idx]


class MixtureGraph:
    """Mixture ``sum_k w_k P_k(x)`` of factor graphs (scores combined by logsumexp)."""

    def __init__(self, components: List[FactorGraph], weights: np.ndarray):
        self.components = components
        w = np.asarray(weights, dtype=float)
        self.log_weights = np.log(np.maximum(w / w.sum(), _TINY))
        self.cardinality = components[0].cardinality
        self.n_vars = components[0].n_vars
        self.normalized = all(c.normalized for c in components)
        self.kind = components[0].kind if len({c.kind for c in components}) == 1 else "mixed"
        self.scopes: List[CliqueScope] = []
        for j, c in enumerate(components):
            for s in c.scopes:
                self.scopes.append(CliqueScope(s.new, s.all, j))

    def component_logprobs(self, X: np.ndarray) -> np.ndarray:
        """``(m, K)`` matrix ``log w_k + log P_k(x)``."""
        return np.stack([lw + c.logprob(X)
                         for lw, c in zip(self.log_weights, self.components)], axis=1)

    def logprob(self, X: np.ndarray) -> np.ndarray:
        T = self.component_logprobs(X)
        m = T.max(axis=1)
        return m + np.log(np.exp(T - m[:, None]).sum(axis=1))


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def _log(T):
    return np.log(np.maximum(np.asarray(T, dtype=float), _TINY))


def _fda_row_factor(row, table, card) -> Tuple[TableFactor, CliqueScope]:
    """FDA clique ``[n_overlap, n_new, overlap..., new...]`` with table
    ``p(new | overlap)`` indexed ``[overlap_cfg, new_cfg]`` (mixed radix, first
    variable fastest) -> dense factor with axes ``(rev(overlap), rev(new))``."""
    no, nn = int(row[0]), int(row[1])
    ov = [int(v) for v in row[2:2 + no]]
    nw = [int(v) for v in row[2 + no:2 + no + nn]]
    shape = [int(card[v]) for v in reversed(ov)] + [int(card[v]) for v in reversed(nw)]
    T = np.asarray(table, dtype=float).reshape(shape)
    scope = list(reversed(ov)) + list(reversed(nw))
    return (TableFactor(scope, _log(T)),
            CliqueScope(new=tuple(sorted(nw)), all=tuple(sorted(ov + nw))))


def _fda_graph(structure, tables, card, normalized=True, kind="exact") -> FactorGraph:
    structure = np.asarray(structure)
    if structure.ndim != 2:
        raise ValueError("FDA-format structure must be a 2-D clique matrix")
    facs, scopes = [], []
    for c in range(structure.shape[0]):
        f, s = _fda_row_factor(structure[c], tables[c], card)
        facs.append(f)
        scopes.append(s)
    return FactorGraph(card, facs, scopes, normalized, kind)


def _bn_graph(model: BayesianNetworkModel, card) -> FactorGraph:
    facs, scopes = [], []
    for v in range(len(card)):
        info = model.parameters[v]
        local = info.get("local") if isinstance(info, dict) else None
        pa = [int(p) for p in info["parents"]]
        if local is not None:
            f = LocalStructureFactor(v, local)
            pa = list(f.parents)
        else:
            cpd = np.asarray(info["cpd"], dtype=float)
            shape = [int(card[p]) for p in reversed(pa)] + [int(card[v])]
            f = TableFactor(list(reversed(pa)) + [v], _log(cpd.reshape(shape)))
        facs.append(f)
        scopes.append(CliqueScope(new=(v,), all=tuple(sorted(pa + [v]))))
    return FactorGraph(card, facs, scopes, True, "exact")


def _kikuchi_graph(model: MarkovNetworkModel, card) -> FactorGraph:
    counts = model.metadata["counting_numbers"]
    facs, scopes = [], []
    for r, R in enumerate(model.structure):
        R = [int(v) for v in np.asarray(R)]
        shape = [int(card[v]) for v in reversed(R)]
        T = np.asarray(model.parameters[r], dtype=float).reshape(shape)
        facs.append(TableFactor(list(reversed(R)), _log(T), weight=float(counts[r])))
        s = tuple(sorted(R))
        scopes.append(CliqueScope(new=s, all=s))
    return FactorGraph(card, facs, scopes, False, "unnormalized")


def _moa_graph(model: MarkovNetworkModel, card) -> FactorGraph:
    """MOA cliques ``[x_i, neighbours...]`` with tables ``P(x_i | neighbours)``;
    the score is the pseudo-log-likelihood ``sum_i log P(x_i | N_i)``."""
    facs, scopes = [], []
    for c, cl in enumerate(model.structure):
        cl = [int(v) for v in np.asarray(cl)]
        row = np.array([len(cl) - 1, 1] + cl[1:] + [cl[0]])
        f, s = _fda_row_factor(row, model.parameters[c], card)
        facs.append(f)
        scopes.append(s)
    return FactorGraph(card, facs, scopes, False, "pseudo_likelihood")


def _resolve_cardinality(model, cardinality) -> np.ndarray:
    if cardinality is not None:
        return np.asarray(cardinality, dtype=int)
    md = getattr(model, "metadata", None) or {}
    if md.get("cardinality") is not None:
        return np.asarray(md["cardinality"], dtype=int)
    if isinstance(model, BayesianNetworkModel):
        return np.array([np.asarray(model.parameters[v]["cpd"]).shape[-1]
                         for v in range(len(model.parameters))], dtype=int)
    raise ValueError("cardinality is required for this model")


def build_factor_graph(model: Model, cardinality: Optional[np.ndarray] = None):
    """Factor-graph view of ``model`` (:class:`FactorGraph` or :class:`MixtureGraph`).

    Raises ``NotImplementedError`` for Gaussian, vine-copula, neural and other models
    that are not products of discrete local factors.
    """
    card = _resolve_cardinality(model, cardinality)
    if isinstance(model, MixtureModel):
        comps = model.parameters["components"]
        graphs = []
        for j, comp in enumerate(comps):
            if isinstance(comp, Model):
                graphs.append(build_factor_graph(comp, card))
            else:
                st = np.asarray(model.structure[j])
                if st.ndim != 2 or not np.issubdtype(st.dtype, np.integer):
                    raise NotImplementedError(
                        "mixture components are not discrete factorized models")
                graphs.append(_fda_graph(st, comp, card))
        return MixtureGraph(graphs, np.asarray(model.parameters["weights"], dtype=float))
    if isinstance(model, BayesianNetworkModel):
        return _bn_graph(model, card)
    if isinstance(model, MarkovNetworkModel):
        md = model.metadata or {}
        if md.get("counting_numbers") is not None:
            return _kikuchi_graph(model, card)
        if md.get("model_type") == "MOA" or "neighbors" in md:
            return _moa_graph(model, card)
        if md.get("fda_structure") is not None:
            # MN-FDA family in undirected form: the exact (normalized) FDA
            # factorization is kept in metadata next to the clique potentials.
            return _fda_graph(md["fda_structure"], md["fda_tables"], card)
        return _fda_graph(model.structure, model.parameters, card)
    if isinstance(model, (FactorizedModel, TreeModel)):
        return _fda_graph(model.structure, model.parameters, card)
    raise NotImplementedError(
        f"No log-probability for model type {type(model).__name__}; supported: "
        "FactorizedModel, TreeModel, BayesianNetworkModel (tabular / decision-graph), "
        "MarkovNetworkModel (Kikuchi, MOA, FDA-format) and MixtureModel of those.")


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def model_score_info(model: Model, cardinality: Optional[np.ndarray] = None) -> Dict[str, object]:
    """``{"kind": "exact" | "unnormalized" | "pseudo_likelihood" | "mixed",
    "normalized": bool}`` for the score returned by :func:`model_logprob`."""
    from pateda.inference.continuous_logprob import is_continuous_model
    if is_continuous_model(model):
        return {"kind": "exact", "normalized": True}
    g = build_factor_graph(model, cardinality)
    return {"kind": g.kind, "normalized": g.normalized}


def model_logprob(model: Model, X: np.ndarray, cardinality: Optional[np.ndarray] = None,
                  graph=None, normalize: bool = False):
    """``log P(x)`` of each solution (row) of ``X`` under ``model``.

    Returns a float for a 1-D ``x`` and an ``(m,)`` array for an ``(m, n)`` matrix.
    The meaning of the number (normalized, unnormalized, pseudo-likelihood) is given
    by :func:`model_score_info`; ranks and differences are always valid.  Pass a
    pre-built ``graph`` (from :func:`build_factor_graph`) to avoid rebuilding the
    factors when scoring repeatedly with the same model.

    ``normalize=True`` turns the score of an unnormalized model (Kikuchi, Markov
    network potentials) into a true log-probability by subtracting ``log Z`` computed
    exactly on a junction tree (``JunctionTreeIntractable`` if the treewidth is too
    high).  For a mixture every component is normalized separately.  MOA's
    pseudo-likelihood is normalized as the Markov network defined by the product of
    its conditional tables (not the distribution its Gibbs sampler converges to).
    """
    from pateda.inference.continuous_logprob import continuous_logprob, is_continuous_model
    if is_continuous_model(model):
        return continuous_logprob(model, X)
    X = np.asarray(X)
    single = X.ndim == 1
    X = np.atleast_2d(X).astype(np.int64, copy=False)
    g = graph if graph is not None else build_factor_graph(model, cardinality)
    if normalize and not g.normalized:
        from pateda.inference.junction_tree import normalized_logprob
        out = normalized_logprob(g, X)
    else:
        out = g.logprob(X)
    return float(out[0]) if single else out
