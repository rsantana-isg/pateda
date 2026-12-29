"""Model-quality diagnostics from the rank agreement of model probability and fitness.

Every evaluated solution has a fitness and (via
:func:`~pateda.inference.model_logprob.model_logprob`) a model score.  Ranking the
solutions by both gives

* a **model accuracy** measure: the rank correlation (Spearman / Kendall) between
  score and fitness -- high and positive when the model assigns high probability to
  good solutions, low or negative when it does not (e.g. a univariate model on a
  deceptive function);
* a per-solution **uncertainty** signal: the *rank discrepancy*, how differently the
  model and the fitness rank a solution.

Ranks are expressed as percentiles in ``[0, 1]`` with 1 = best (highest fitness when
``maximize``, highest score), ties averaged.  Only ranks are used, so unnormalized
scores (Kikuchi, MOA pseudo-likelihood) are valid.

Caveat: models are fitted to the *selected* solutions, so the correlation on selected
solutions is optimistic; use the ``mask`` split of :func:`model_quality_report` to
look at the non-selected ones separately.
"""

from typing import Dict, Optional, Sequence

import numpy as np
from scipy import stats

from pateda.core.models import Model
from pateda.inference.model_logprob import build_factor_graph, model_logprob


def rank_percentile(values: np.ndarray, higher_is_better: bool = True) -> np.ndarray:
    """Percentile rank in ``[0, 1]`` (1 = best), average ranks for ties."""
    v = np.asarray(values, dtype=float)
    r = stats.rankdata(v if higher_is_better else -v, method="average")
    return (r - 1.0) / max(len(v) - 1, 1)


def rank_correlation(score: np.ndarray, fitness: np.ndarray, method: str = "spearman",
                     maximize: bool = True) -> float:
    """Rank correlation between model ``score`` and ``fitness`` (``nan`` if constant).

    The sign is oriented so that ``+1`` means the model ranks solutions as the
    fitness does (for minimization the fitness sign is flipped).
    """
    s = np.asarray(score, dtype=float)
    f = np.asarray(fitness, dtype=float)
    if not maximize:
        f = -f
    if len(s) < 3 or np.ptp(s) == 0 or np.ptp(f) == 0:
        return float("nan")
    if method == "spearman":
        return float(stats.spearmanr(s, f)[0])
    if method == "kendall":
        return float(stats.kendalltau(s, f)[0])
    raise ValueError("method must be 'spearman' or 'kendall'")


def rank_discrepancy(score: np.ndarray, fitness: np.ndarray, maximize: bool = True) -> np.ndarray:
    """Signed rank discrepancy ``pct(score) - pct(fitness)`` per solution, in ``[-1, 1]``.

    Positive: the model rates the solution better than its fitness warrants
    (overconfident); negative: the model undervalues a good solution (blind spot).
    ``abs`` of it is the modelling uncertainty of the solution.
    """
    return rank_percentile(score) - rank_percentile(fitness, higher_is_better=maximize)


def model_rank_correlation(model: Model, X: np.ndarray, fitness: np.ndarray,
                           cardinality: Optional[np.ndarray] = None,
                           method: str = "spearman", maximize: bool = True,
                           graph=None) -> float:
    """Single number usable as a model / structure selection score: rank correlation
    between ``model_logprob`` and fitness over the solutions ``X``."""
    lp = model_logprob(model, X, cardinality, graph=graph)
    return rank_correlation(lp, fitness, method, maximize)


def _top_overlap(score, fitness, q, maximize):
    k = max(1, int(round(q * len(score))))
    f = np.asarray(fitness, float)
    top_f = set(np.argsort(-f if maximize else f, kind="stable")[:k])
    top_s = set(np.argsort(-np.asarray(score, float), kind="stable")[:k])
    return len(top_f & top_s) / k


def model_quality_report(model: Model, X: np.ndarray, fitness: np.ndarray,
                         cardinality: Optional[np.ndarray] = None,
                         mask: Optional[np.ndarray] = None, maximize: bool = True,
                         top_fraction: float = 0.1) -> Dict[str, object]:
    """Rank-agreement report of ``model`` on the evaluated solutions ``X``.

    ``mask`` (boolean, e.g. "was selected to fit the model") adds the correlations
    restricted to ``mask`` and ``~mask``.  Returns a dict with ``logprob``,
    ``discrepancy`` (signed) and ``uncertainty`` (absolute) per solution, ``spearman``,
    ``kendall``, ``top_overlap`` (fraction of the best ``top_fraction`` by fitness that
    are also in the model's top ``top_fraction``) and the score kind.
    """
    g = build_factor_graph(model, cardinality)
    lp = g.logprob(np.asarray(X, dtype=np.int64))
    f = np.asarray(fitness, dtype=float)
    disc = rank_discrepancy(lp, f, maximize)
    rep: Dict[str, object] = {
        "n": len(lp),
        "logprob": lp,
        "discrepancy": disc,
        "uncertainty": np.abs(disc),
        "spearman": rank_correlation(lp, f, "spearman", maximize),
        "kendall": rank_correlation(lp, f, "kendall", maximize),
        "top_overlap": _top_overlap(lp, f, top_fraction, maximize),
        "score_kind": g.kind,
        "normalized": g.normalized,
    }
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        for name, mk in (("selected", mask), ("not_selected", ~mask)):
            rep[f"spearman_{name}"] = rank_correlation(lp[mk], f[mk], "spearman", maximize)
            rep[f"kendall_{name}"] = rank_correlation(lp[mk], f[mk], "kendall", maximize)
    return rep
