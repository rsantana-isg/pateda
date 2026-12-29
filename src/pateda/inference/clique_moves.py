"""Change in the model's log-probability when a clique of a solution is changed.

For a solution ``x`` and a variable set ``S`` (a clique) the *exact* change is

    Delta(s) = log P(x[S := s]) - log P(x)
             = sum_{factors f touching S} [ log f(x[S := s]) - log f(x) ]

(the *block full conditional* used by Gibbs / ICM).  Only the factors that share a
variable with ``S`` are re-evaluated, the partition function cancels, so this is
exact for **any** factorization -- normalized (FDA, BN, JT) or not (Kikuchi, MOA) --
and needs no inference.  For a BN family the factors of the children of the changed
variables are included automatically.  :func:`clique_deltas` evaluates it for **every
clique in one sweep** (cost ~ sum_c deg_c * 2^|c|), for a whole population at once.

The returned "best alternative" of a clique is the configuration different from the
current one chosen by ``selection``:

* ``"delta"`` (default): the largest ``Delta`` (best single move, rest fixed);
* ``"marginal"``: the highest marginal probability.  Marginals are supplied by the
  caller, estimated from a reference population, or -- by default -- computed
  *exactly* by a calibrated junction tree (:mod:`pateda.inference.junction_tree`);
* ``"max_marginal"``: the highest max-marginal, i.e. the configuration whose best
  completion has the highest score (needs the junction tree; not for mixtures).

``delta`` is always the exact change with the rest of the solution fixed.  With
``"max_marginal"`` the result also carries ``completion_gain`` = (score of the best
completion of the chosen configuration) - (score of ``x``), the improvement a
re-optimization of the other variables could reach.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from pateda.core.models import Model
from pateda.inference.model_logprob import (
    CliqueScope,
    FactorGraph,
    MixtureGraph,
    build_factor_graph,
)

Scope = Union[str, Sequence[Sequence[int]]]


@dataclass
class CliqueDeltas:
    """Result of :func:`clique_deltas` for ``m`` solutions and ``C`` cliques.

    ``delta[r, c]`` is ``log P(x_r') - log P(x_r)`` where ``x_r'`` is solution ``r``
    with the variables ``variables[c]`` set to ``best[c][r]`` (``nan`` if the clique
    was skipped, ``-inf`` if it has no alternative configuration).
    """

    variables: List[Tuple[int, ...]]
    component: np.ndarray
    current: List[np.ndarray]
    best: List[np.ndarray]
    delta: np.ndarray
    logprob: np.ndarray
    selection: str
    normalized: bool
    tables: Optional[List[np.ndarray]] = None
    completion_gain: Optional[np.ndarray] = None
    marginal_source: Optional[str] = None

    def ranking(self, row: int = 0) -> np.ndarray:
        """Clique indices of solution ``row`` sorted by decreasing gain."""
        d = np.where(np.isnan(self.delta[row]), -np.inf, self.delta[row])
        return np.argsort(-d, kind="stable")

    def best_move(self, row: int = 0) -> Tuple[int, Tuple[int, ...], np.ndarray, float]:
        """``(clique, variables, new_values, delta)`` of the single best move."""
        c = int(self.ranking(row)[0])
        return c, self.variables[c], self.best[c][row], float(self.delta[row, c])

    def apply(self, X: np.ndarray, row: int, clique: int) -> np.ndarray:
        """Copy of solution ``X[row]`` with clique ``clique`` set to its best alternative."""
        x = np.array(np.atleast_2d(X)[row], copy=True)
        x[list(self.variables[clique])] = self.best[clique][row]
        return x


def _resolve_scopes(graph, scope: Scope) -> List[CliqueScope]:
    n = graph.n_vars
    if isinstance(scope, str):
        if scope == "new":
            return [CliqueScope(s.new, s.new, s.component) for s in graph.scopes]
        if scope == "all":
            return [CliqueScope(s.all, s.all, s.component) for s in graph.scopes]
        if scope == "variables":
            return [CliqueScope((v,), (v,), 0) for v in range(n)]
        raise ValueError("scope must be 'new', 'all', 'variables' or a list of variable lists")
    return [CliqueScope(tuple(sorted(int(v) for v in S)), tuple(sorted(int(v) for v in S)), 0)
            for S in scope]


def _empirical_marginal(X_ref, S, card, weights, laplace) -> np.ndarray:
    cards = [int(card[v]) for v in S]
    idx = np.zeros(X_ref.shape[0], dtype=np.int64)
    for v, c in zip(S, cards):
        idx = idx * c + X_ref[:, v]
    cnt = np.bincount(idx, weights=weights, minlength=int(np.prod(cards))).astype(float)
    cnt += laplace
    return (cnt / cnt.sum()).reshape(cards)


def _delta_table(graph: FactorGraph, X: np.ndarray, S: Tuple[int, ...],
                 cur_cache: dict) -> np.ndarray:
    """``(m, *card[S])`` tensor of ``log P_graph(x[S:=s]) - log P_graph(x)``."""
    card = graph.cardinality
    shape = (X.shape[0],) + tuple(int(card[v]) for v in S)
    D = np.zeros(shape)
    for f in graph.touching_factors(S):
        key = id(f)
        if key not in cur_cache:
            cur_cache[key] = f.log_at(X)
        D = D + f.contrib(X, S, card)
        D = D - cur_cache[key].reshape((-1,) + (1,) * len(S))
    return D


def clique_deltas(
    model: Model,
    X: np.ndarray,
    cardinality: Optional[np.ndarray] = None,
    scope: Scope = "new",
    selection: str = "delta",
    reference_population: Optional[np.ndarray] = None,
    reference_weights: Optional[np.ndarray] = None,
    marginals: Optional[Sequence[np.ndarray]] = None,
    laplace: float = 1.0,
    return_tables: bool = False,
    max_configs: int = 1 << 16,
    graph=None,
    marginal_source: str = "auto",
    junction_tree=None,
) -> CliqueDeltas:
    """Change in ``log P`` of each solution when each clique takes its best alternative.

    Parameters
    ----------
    model, X, cardinality
        Model and solution(s); ``X`` is ``(n,)`` or ``(m, n)``.
    scope
        Which variables a move changes: ``"new"`` (default) the variables the clique
        owns (BN child / FDA ``new`` variables); ``"all"`` the whole clique (parents or
        overlap included); ``"variables"`` every single variable (one move per
        variable); or an explicit list of variable lists.
    selection
        ``"delta"``: the alternative with the largest ``Delta``.  ``"marginal"``: the
        alternative with the highest marginal probability over the clique variables.
        ``"max_marginal"``: the alternative whose best completion scores highest.
        ``delta`` is always the exact change of the chosen alternative.
    marginal_source
        Where ``"marginal"`` takes its marginals from: ``"auto"`` (``marginals`` if
        given, else ``reference_population`` if given, else exact), ``"exact"``
        (calibrated junction tree; for unnormalized models, the marginals of the
        normalized Gibbs distribution ``exp(score)/Z``) or ``"population"`` (empirical
        marginals, Laplace-smoothed, of ``reference_population``, e.g. the selected set;
        or the explicit ``marginals``, one array per clique shaped ``card[S]`` in
        increasing variable order).
    junction_tree
        Pre-built :class:`~pateda.inference.junction_tree.JunctionTree` to reuse; it
        must contain every queried clique in one of its clusters.
    return_tables
        Also return the full delta tensors ``(m, *card[S])`` per clique.
    max_configs
        Cliques with more than this many configurations are skipped (``nan``).
    graph
        Pre-built factor graph (:func:`~pateda.inference.model_logprob.build_factor_graph`)
        to reuse across calls.

    Returns
    -------
    CliqueDeltas
        With unnormalized models (Kikuchi, MOA) the deltas are exact for the model's
        score (partition function cancels).  For mixtures the delta is that of the
        mixture, ``log sum_k w_k P_k(x') - log sum_k w_k P_k(x)``, over the cliques
        of every component.
    """
    X = np.asarray(X)
    X = np.atleast_2d(X).astype(np.int64, copy=False)
    g = graph if graph is not None else build_factor_graph(model, cardinality)
    card = g.cardinality
    if selection not in ("delta", "marginal", "max_marginal"):
        raise ValueError("selection must be 'delta', 'marginal' or 'max_marginal'")
    if marginal_source not in ("auto", "exact", "population"):
        raise ValueError("marginal_source must be 'auto', 'exact' or 'population'")
    scopes = _resolve_scopes(g, scope)
    if marginals is not None and len(marginals) != len(scopes):
        raise ValueError("`marginals` must have one array per clique")

    source = None
    if selection == "marginal":
        if marginal_source == "auto":
            source = ("population" if (marginals is not None or reference_population is not None)
                      else "exact")
        else:
            source = marginal_source
        if source == "population" and marginals is None and reference_population is None:
            raise ValueError("marginal_source='population' needs `marginals` or `reference_population`")
    elif selection == "max_marginal":
        source = "exact"
    jt = None
    if source == "exact":
        from pateda.inference.junction_tree import build_junction_tree
        jt = junction_tree if junction_tree is not None else build_junction_tree(
            g, query_scopes=[sc.new for sc in scopes])
        if selection == "max_marginal" and isinstance(g, MixtureGraph):
            raise NotImplementedError("max_marginal selection is not available for mixtures")

    is_mix = isinstance(g, MixtureGraph)
    comps = g.components if is_mix else [g]
    m = X.shape[0]
    comp_cur = [dict() for _ in comps]
    if is_mix:
        base = g.component_logprobs(X)                       # (m, K) log w_k + log P_k
        mx = base.max(axis=1)
        logp = mx + np.log(np.exp(base - mx[:, None]).sum(axis=1))
    else:
        base = None
        logp = g.logprob(X)
    Xref = None if reference_population is None else np.asarray(reference_population, dtype=np.int64)

    variables, currents, bests, tables = [], [], [], []
    delta = np.full((m, len(scopes)), np.nan)
    gain = np.full((m, len(scopes)), np.nan) if selection == "max_marginal" else None

    for c, sc in enumerate(scopes):
        S = tuple(sorted(sc.new))
        cards = [int(card[v]) for v in S]
        n_cfg = int(np.prod(cards))
        variables.append(S)
        cur = X[:, list(S)]
        currents.append(cur.copy())
        if n_cfg > max_configs or n_cfg < 1:
            bests.append(cur.copy())
            tables.append(None)
            continue

        if is_mix:
            terms = []
            for k, comp in enumerate(comps):
                Dk = _delta_table(comp, X, S, comp_cur[k])            # (m, *cards)
                lp_k = base[:, k].reshape((-1,) + (1,) * len(S)) + Dk
                terms.append(lp_k)
            T = np.stack(terms, axis=0)
            mxk = T.max(axis=0)
            D = mxk + np.log(np.exp(T - mxk).sum(axis=0)) - logp.reshape((-1,) + (1,) * len(S))
        else:
            D = _delta_table(g, X, S, comp_cur[0])
        if return_tables:
            tables.append(D)

        flat = D.reshape(m, n_cfg)
        cur_idx = np.zeros(m, dtype=np.int64)
        for j, v in enumerate(S):
            cur_idx = cur_idx * cards[j] + cur[:, j]
        rows = np.arange(m)
        if selection == "delta":
            crit = flat.copy()
        elif selection == "max_marginal":
            MM = jt.max_marginal(S).reshape(1, n_cfg)
            crit = np.broadcast_to(MM, (m, n_cfg)).copy()
        else:
            if source == "exact":
                M = jt.marginal(S)
            elif marginals is not None:
                M = marginals[c]
            else:
                M = _empirical_marginal(Xref, S, card, reference_weights, laplace)
            crit = np.broadcast_to(np.asarray(M, dtype=float).reshape(1, n_cfg), (m, n_cfg)).copy()
        if n_cfg == 1:
            bests.append(cur.copy())
            delta[:, c] = -np.inf
            continue
        crit[rows, cur_idx] = -np.inf
        pick = crit.argmax(axis=1)
        delta[:, c] = flat[rows, pick]
        if gain is not None:
            gain[:, c] = crit[rows, pick] - logp
        bests.append(np.stack(np.unravel_index(pick, cards), axis=1))

    if not return_tables:
        tables = None
    return CliqueDeltas(
        variables=variables,
        component=np.array([s.component for s in scopes], dtype=int),
        current=currents, best=bests, delta=delta, logprob=logp,
        selection=selection, normalized=g.normalized, tables=tables,
        completion_gain=gain, marginal_source=source)
