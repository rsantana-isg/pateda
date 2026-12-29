"""Model-informed blocked hill climbing (BHC) and evaluation-budget sharing.

``ModelBHC`` is a hill climber whose moves are *blocks of variables chosen by the model*:
a move picks one family ``{Pa(v), v}`` of the Bayesian network uniformly at random (only
families not contained in another one, i.e. the maximal cliques of the model), draws a
configuration of that family from its joint probability table **different from the
configuration the solution currently has**, writes it into a copy of the solution,
evaluates the copy (one evaluation) and keeps it only if its fitness is *strictly* better.
Otherwise the climb goes on from the previous state.  It is the partial sampler with
k = 1 turned into a local search: same clique tables, same ``forbid_current`` rule.

``allocate_budget`` shares an integer evaluation budget among solutions with one of the
eight rules used in the E16 study (see :data:`BUDGET_RULES`).
"""
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata

from pateda.core.models import BayesianNetworkModel
from pateda.learning.utils.conversions import find_acc_card, index_convert_card
from pateda.sampling.partial import SampleDifferentCliquePartial, bn_clique_tables
from pateda.stop_conditions.max_evaluations import BudgetExhausted

# --------------------------------------------------------------------------- budget sharing
BUDGET_RULES = {
    "uni": "uniform: every solution gets the same budget",
    "fit": "proportional to fitness (better fitness, more evaluations)",
    "ifit": "inversely proportional to fitness (worse fitness, more evaluations)",
    "prob": "proportional to the model probability (higher probability, more evaluations)",
    "iprob": "inversely proportional to the model probability (higher probability, fewer evaluations)",
    "rd": "proportional to |rank by fitness - rank by model probability|",
    "hd": "proportional to the Hamming distance to the MPC (farther, more evaluations)",
    "ihd": "inversely proportional to the Hamming distance to the MPC (farther, fewer evaluations)",
}


def _scalar(f) -> np.ndarray:
    f = np.asarray(f, dtype=float)
    return f.mean(axis=1) if f.ndim == 2 else f.reshape(-1)


def _shift(x: np.ndarray, eps: float = 1e-3) -> Optional[np.ndarray]:
    """``x - min(x) + eps * range``: non-negative weights that preserve the scale of ``x``
    (the worst solution keeps a tiny positive weight).  ``None`` when ``x`` is constant."""
    r = float(x.max() - x.min())
    if not np.isfinite(r) or r <= 0.0:
        return None
    return x - x.min() + eps * r


def _reverse(w: np.ndarray) -> np.ndarray:
    """Mirror the weights inside their own range (``max + min - w``): the largest becomes the
    smallest and vice versa, preserving the linear scale."""
    return w.max() + w.min() - w


def bn_log_prob(model: BayesianNetworkModel, X: np.ndarray, cardinality) -> np.ndarray:
    """Log-probability of every row of ``X`` under the Bayesian network ``model``."""
    X = np.atleast_2d(np.asarray(X, dtype=int))
    card = np.asarray(cardinality, dtype=int)
    out = np.zeros(X.shape[0])
    for v, info in model.parameters.items() if isinstance(model.parameters, dict) else enumerate(model.parameters):
        parents = [int(p) for p in info["parents"]]
        cpd = np.asarray(info["cpd"], dtype=float)
        if parents:
            acc = find_acc_card(len(parents), card[parents])
            cfg = (X[:, parents] * acc).sum(axis=1)
            p = cpd[cfg, X[:, v]]
        else:
            p = cpd.ravel()[X[:, v]]
        out += np.log(np.maximum(p, 1e-300))
    return out


def budget_weights(rule: str, fitness, logp=None, dist=None, floor: float = 0.0) -> np.ndarray:
    """Non-negative sharing weights of ``rule`` (``ones`` when the criterion is degenerate)."""
    if rule not in BUDGET_RULES:
        raise ValueError(f"unknown budget rule {rule!r}; choose from {sorted(BUDGET_RULES)}")
    f = _scalar(fitness)
    n = len(f)
    w: Optional[np.ndarray]
    if rule == "uni":
        w = None
    elif rule in ("fit", "ifit"):
        w = _shift(f)
        if w is not None and rule == "ifit":
            w = _reverse(w)
    elif rule in ("prob", "iprob"):
        if logp is None:
            raise ValueError(f"rule {rule!r} needs the model log-probabilities")
        w = _shift(np.asarray(logp, dtype=float))
        if w is not None and rule == "iprob":
            w = _reverse(w)
    elif rule == "rd":
        if logp is None:
            raise ValueError("rule 'rd' needs the model log-probabilities")
        rf = rankdata(-f, method="average")                          # rank 1 = best fitness
        rp = rankdata(-np.asarray(logp, dtype=float), method="average")   # rank 1 = most probable
        w = np.abs(rf - rp)
        if floor > 0:
            w = w + float(floor)
        if not w.any():
            w = None
    else:                                   # hd / ihd
        if dist is None:
            raise ValueError(f"rule {rule!r} needs the Hamming distances to the MPC")
        w = np.asarray(dist, dtype=float) + 1.0
        if rule == "ihd":
            w = _reverse(w)
    if w is None or not np.all(np.isfinite(w)) or w.sum() <= 0:
        return np.ones(n)
    return w


def allocate_budget(rule: str, total: int, fitness, logp=None, dist=None,
                    rng: Optional[np.random.Generator] = None,
                    floor: float = 0.0) -> np.ndarray:
    """Split ``total`` evaluations among the solutions: integer budgets, sum exactly ``total``.

    ``floor(total * w / sum(w))`` plus the remaining units to the largest fractional
    parts (ties broken at random)."""
    rng = rng if rng is not None else np.random.default_rng()
    w = budget_weights(rule, fitness, logp, dist, floor=floor)
    n = len(w)
    total = int(total)
    if n == 0 or total <= 0:
        return np.zeros(n, dtype=int)
    q = total * w / w.sum()
    b = np.floor(q).astype(int)
    rem = total - int(b.sum())
    if rem > 0:
        frac = q - b
        order = rng.permutation(n)
        order = order[np.argsort(-frac[order], kind="stable")]
        b[order[:rem]] += 1
    return b


# --------------------------------------------------------------------------- the climber
class ModelBHC:
    """Blocked hill climbing over the maximal families of a Bayesian-network model.

    ``prepare(pop, model, cardinality)`` builds the clique tables once per generation
    (``pop`` is the population from which the Pa(v) marginals are estimated, as in the partial
    sampler); ``climb`` then improves one solution with a given budget of evaluations.
    """

    def __init__(self, maximal_only: bool = True, allow_equal: bool = False,
                 clique_selection: str = "uniform"):
        self.maximal_only = bool(maximal_only)
        self.allow_equal = bool(allow_equal)
        self.clique_selection = str(clique_selection)
        self.cliques: List[List[int]] = []
        self._cv: List[np.ndarray] = []
        self._acc: List[np.ndarray] = []
        self._p: List[np.ndarray] = []
        self._cdf: List[np.ndarray] = []
        self._vals: Dict[int, np.ndarray] = {}
        self.pool = np.empty(0, dtype=int)
        self._clique_weights: Optional[np.ndarray] = None
        self.exhausted = False      # set when the global evaluation cap interrupted a climb

    def prepare(self, pop: np.ndarray, model: BayesianNetworkModel, cardinality) -> "ModelBHC":
        if not isinstance(model, BayesianNetworkModel):
            raise TypeError(f"ModelBHC needs a BayesianNetworkModel, got {type(model)}")
        card = np.asarray(cardinality, dtype=int)
        pop = np.asarray(pop, dtype=int)
        n_vars = len(card)
        cliques, acc, probs = bn_clique_tables(pop, n_vars, model, card)
        self.cliques = cliques
        self._cv = [np.asarray(c, dtype=int) for c in cliques]
        self._acc = [np.asarray(a, dtype=np.int64) for a in acc]
        self._p = probs
        self._cdf = [np.cumsum(p) for p in probs]
        self._vals = {}
        if self.maximal_only:
            self.pool = np.flatnonzero(SampleDifferentCliquePartial._maximal_mask(cliques))
        else:
            self.pool = np.arange(n_vars)
        if self.clique_selection not in ("uniform", "none", ""):
            cprobs = SampleDifferentCliquePartial._compute_clique_selection_probs(
                self.cliques, self._p, card, self.clique_selection
            )
            if cprobs is not None:
                pool_probs = cprobs[self.pool]
                s = pool_probs.sum()
                if s > 0:
                    self._clique_weights = pool_probs / s
                else:
                    self._clique_weights = np.ones(len(self.pool)) / len(self.pool)
            else:
                self._clique_weights = None
        else:
            self._clique_weights = None
        return self

    def _decode(self, j: int) -> np.ndarray:
        """Values of every configuration index of family ``j`` (cached)."""
        t = self._vals.get(j)
        if t is None:
            acc = self._acc[j]
            n_cfg = len(self._p[j])
            t = np.array([index_convert_card(i, len(acc), acc) for i in range(n_cfg)], dtype=int)
            self._vals[j] = t
        return t

    def propose(self, x: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, int]:
        """One move: a copy of ``x`` whose randomly chosen family has a *different* configuration
        drawn from that family's joint table.  Returns ``(candidate, family index)``."""
        if self._clique_weights is not None and len(self.pool) > 0:
            idx = int(rng.choice(len(self.pool), p=self._clique_weights))
            j = int(self.pool[idx])
        else:
            j = int(self.pool[int(rng.integers(len(self.pool)))])
        cv, acc, p, cdf = self._cv[j], self._acc[j], self._p[j], self._cdf[j]
        cur = int(np.dot(x[cv], acc))
        pc = float(p[cur])
        tot = 1.0 - pc
        if len(p) < 2:
            new = cur
        elif tot <= 1e-12:                                  # all mass on the current configuration
            new = int(rng.integers(len(p) - 1))
            new += int(new >= cur)
        else:
            u = float(rng.random()) * tot
            if u >= cdf[cur] - pc:                          # skip the current configuration's slice
                u += pc
            new = min(int(np.searchsorted(cdf, u, side="right")), len(p) - 1)
            if new == cur:                                  # numerical edge: step to a neighbour
                new = (cur + 1) % len(p)
        cand = x.copy()
        cand[cv] = self._decode(j)[new]
        return cand, j

    def climb(self, x: np.ndarray, fx: float, budget: int, eval_fn: Callable,
              rng: np.random.Generator, on_eval: Optional[Callable] = None,
              allow_equal: Optional[bool] = None
              ) -> Tuple[np.ndarray, float, int, int]:
        """Hill-climb ``x`` (fitness ``fx``) with at most ``budget`` evaluations.

        Returns ``(x, fx, evaluations_used, accepted_moves)``.  A move is kept when
        its fitness is strictly higher (or equal if allow_equal=True); ``x`` itself is
        not modified.  If the global evaluation cap raises ``BudgetExhausted`` the climb
        stops and ``self.exhausted`` is set."""
        cur = np.asarray(x, dtype=int).copy()
        fcur = float(fx)
        used = acc = 0
        allow_eq = self.allow_equal if allow_equal is None else bool(allow_equal)
        for _ in range(int(budget)):
            cand, _j = self.propose(cur, rng)
            try:
                fc = float(np.ravel(eval_fn(cand))[0])
            except BudgetExhausted:                         # the hard cap was reached: keep what we have
                self.exhausted = True
                break
            used += 1
            if on_eval is not None:
                on_eval(cand, fc)
            accept = (fc >= fcur) if allow_eq else (fc > fcur)
            if accept:
                cur, fcur = cand, fc
                acc += 1
        return cur, fcur, used, acc
