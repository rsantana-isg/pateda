"""
Discrepancy-guided (targeted) mutation as a standalone sampling method.

Promoted from the POM R1/Q1 sketches (``pateda.pom.r1``).  The model is used as a
*critic* of the current population rather than as a generator:

1. every solution of the auxiliary population is scored by the exact model
   log-probability (:func:`pateda.inference.model_logprob`);
2. the signed rank discrepancy ``pct(score) - pct(fitness)``
   (:func:`pateda.inference.rank_discrepancy`) flags

   * ``> 0``  solutions the model likes but whose fitness is poor
     (the model is *overconfident*: fix their cliques),
   * ``< 0``  fit solutions the model finds improbable
     (a *blind spot*: do not destroy them, mutate them least);

3. a source solution is picked with probability proportional to ``|discrepancy|``
   (restricted by ``focus``), and the clique whose change gives the largest exact gain in
   ``log P`` (:func:`pateda.inference.clique_deltas`) is set to its best alternative.

Needs the previous population and its fitness, which the ``EDA`` passes as
``aux_pop`` / ``aux_fitness``.  Works with every model that has a factor-graph view
(FDA, trees, Bayesian networks, MOA / Kikuchi Markov networks, mixtures).
"""
from typing import Any, List, Optional, Tuple

import numpy as np

from pateda.core.components import SamplingMethod
from pateda.core.models import Model
from pateda.inference.clique_moves import clique_deltas
from pateda.inference.model_logprob import build_factor_graph, model_logprob
from pateda.inference.model_quality import rank_discrepancy


class SampleTargetedMutation(SamplingMethod):
    """Mutate population members by the model's best clique moves (see module doc).

    Args:
        n_samples: Number of mutants to return.
        max_cliques: Maximum number of variable-disjoint cliques changed per mutant
            (1 = a single, exactly scored move; larger values stack the best
            disjoint moves, whose gains add only if no factor touches two of them).
        focus: ``"both"`` (default), ``"overconfident"`` (only positive discrepancy)
            or ``"blind"`` (only negative discrepancy) selects the source rows.
        scope: ``"all"`` (default, whole clique) or ``"new"`` clique variables to move.
        fallback: What a source with no positive-gain move becomes:
            ``"flip"`` (one random variable set to a random other value, default) or
            ``"copy"`` (unchanged).
        maximize: Fitness direction (pateda maximizes).
        min_gain: Minimum exact ``log P`` gain for a move to be applied.
    """

    def __init__(self, n_samples: int, max_cliques: int = 1, focus: str = "both",
                 scope: str = "all", fallback: str = "flip", maximize: bool = True,
                 min_gain: float = 1e-9):
        if focus not in ("both", "overconfident", "blind"):
            raise ValueError("focus must be 'both', 'overconfident' or 'blind'")
        if fallback not in ("flip", "copy"):
            raise ValueError("fallback must be 'flip' or 'copy'")
        if max_cliques < 1:
            raise ValueError("max_cliques must be >= 1")
        if not (scope in ("all", "new", "variables") or isinstance(scope, (list, tuple))):
            raise ValueError("scope must be 'all', 'new', 'variables' or a sequence of variable lists")
        self.n_samples = n_samples
        self.max_cliques = max_cliques
        self.focus = focus
        self.scope = scope
        self.fallback = fallback
        self.maximize = maximize
        self.min_gain = min_gain

    # ------------------------------------------------------------------ helpers
    def source_probabilities(self, disc: np.ndarray) -> np.ndarray:
        """Selection probability of each archive row from its signed discrepancy."""
        w = np.abs(disc)
        if self.focus == "overconfident":
            w = np.where(disc > 0, w, 0.0)
        elif self.focus == "blind":
            w = np.where(disc < 0, w, 0.0)
        if w.sum() <= 0:                      # no discrepancy at all: uniform
            w = np.ones_like(w)
        return w / w.sum()

    def _moves(self, cd, row: int) -> List[Tuple[Tuple[int, ...], np.ndarray, float]]:
        """Positive-gain ``(vars, values, delta)`` moves of one row, best first."""
        out = []
        for c, vs in enumerate(cd.variables):
            d = cd.delta[row, c]
            if np.isfinite(d) and d > self.min_gain:
                out.append((vs, np.asarray(cd.best[c][row], dtype=int).reshape(-1), float(d)))
        out.sort(key=lambda t: -t[2])
        return out

    # ------------------------------------------------------------------ API
    def sample(
        self,
        n_vars: int,
        model: Model,
        cardinality: np.ndarray,
        aux_pop: Optional[np.ndarray] = None,
        aux_fitness: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> np.ndarray:
        if aux_pop is None or aux_fitness is None:
            raise ValueError("SampleTargetedMutation needs aux_pop and aux_fitness "
                             "(the previous population and its fitness)")
        if rng is None:
            rng = np.random.default_rng()
        n_samples = params.get("n_samples", self.n_samples)
        card = np.asarray(cardinality, dtype=int)
        pop = np.asarray(aux_pop).astype(np.int64)
        fit = np.asarray(aux_fitness, dtype=float)
        if fit.ndim == 2:
            fit = fit.mean(axis=1)

        graph = build_factor_graph(model, card)
        lp = model_logprob(model, pop, card, graph=graph)
        disc = rank_discrepancy(lp, fit, self.maximize)
        rows = rng.choice(pop.shape[0], size=n_samples, replace=True,
                          p=self.source_probabilities(disc))

        uniq, inv = np.unique(rows, return_inverse=True)
        cd = clique_deltas(model, pop[uniq], card, scope=self.scope,
                           selection="delta", graph=graph)

        # Map each variable to the factor indices that depend on it so stacked
        # moves (max_cliques > 1) are factor-disjoint and their log P gains add
        # exactly (never cancelling through a shared coupling factor).
        var_to_factors: dict = {}
        if hasattr(graph, "factors"):
            for fi, fac in enumerate(graph.factors):
                for v in getattr(fac, "scope", ()):
                    var_to_factors.setdefault(int(v), set()).add(fi)
        elif hasattr(graph, "components"):
            # MixtureGraph: different components couple all variables via logsumexp
            all_vars = set(range(n_vars))
            for v in all_vars:
                var_to_factors[v] = {0}

        out = np.empty((n_samples, n_vars), dtype=int)
        for k in range(n_samples):
            x = pop[rows[k]].copy()
            moves = self._moves(cd, int(inv[k]))
            used: set = set()
            touched_factors: set = set()
            applied = 0
            for vs, vals, _ in moves:
                if applied >= self.max_cliques:
                    break
                if used.intersection(vs):
                    continue
                fset: set = set()
                for v in vs:
                    fset.update(var_to_factors.get(int(v), ()))
                if applied > 0 and touched_factors.intersection(fset):
                    continue
                x[list(vs)] = vals
                used.update(vs)
                touched_factors.update(fset)
                applied += 1
            if applied == 0 and self.fallback == "flip":
                v = int(rng.integers(n_vars))
                if card[v] > 1:
                    alt = int(rng.integers(card[v] - 1))
                    x[v] = alt if alt < x[v] else alt + 1
            out[k] = x
        return out
