"""
Analysis utilities for a pipeline meta-search (change request M6)

All functions take the evaluated pipelines of a search -- a :class:`MetaResult`, a list of
:class:`PipelineIndividual` or the path of a JSON-lines log written by
``PipelineMetaOptimizer(log_path=...)`` -- and answer *why* some pipelines win:

* :func:`terminal_enrichment` -- which terminals are over-represented among the best
  pipelines (log-odds ratio and a permutation test);
* :func:`terminal_cooccurrence` -- which pairs of terminals appear together among the best
  pipelines more often than chance (lift);
* :func:`parameter_importance` -- which parameters θ explain the score (random-forest
  importance and an fANOVA-style marginal-variance fraction);
* :func:`leave_one_out_ablation` -- the score change when one component of a pipeline is
  removed or reset to its default, evaluated with the optimizer's own protocol.

"Best" always means the best ``top_frac`` of the feasible pipelines on ``metric``
(``quality`` / ``success`` / ``evals`` / ``time``), respecting each metric's direction.
"""

import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from pateda.pipelines.grammar import TERMINALS, PipelineSpec
from pateda.pipelines.meta_optimizer import METRICS, MetaResult, PipelineIndividual

Source = Union[MetaResult, Sequence[PipelineIndividual], str]


def pipelines_of(source: Source) -> List[PipelineIndividual]:
    """Normalise ``source`` to a list of evaluated :class:`PipelineIndividual` (for a log
    file, the last record of every distinct pipeline wins)."""
    if isinstance(source, MetaResult):
        return list(source.evaluated)
    if isinstance(source, (str, bytes)) or hasattr(source, "__fspath__"):
        last: Dict[str, PipelineIndividual] = {}
        with open(source) as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    ind = PipelineIndividual(PipelineSpec.from_dict(r["spec"]))
                    ind.feasible = bool(r["feasible"])
                    ind.quality = float(r["quality"]) if r["quality"] is not None else float("-inf")
                    ind.runtime = float(r["runtime"]) if r["runtime"] is not None else float("inf")
                    ind.metrics = dict(r.get("metrics") or {})
                    key = r["id"]
                except Exception:
                    continue
                last[key] = ind
        return list(last.values())
    return list(source)


def _scored(source: Source, metric: str) -> Tuple[List[PipelineIndividual], np.ndarray]:
    """Feasible pipelines with a finite ``metric``, and the metric turned into a score to
    *maximise*."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; metrics: {sorted(METRICS)}")
    inds = [i for i in pipelines_of(source) if i.feasible and np.isfinite(i.metric(metric))]
    sign = 1.0 if METRICS[metric] == "max" else -1.0
    return inds, sign * np.array([i.metric(metric) for i in inds], dtype=float)


def _top_mask(score: np.ndarray, top_frac: float) -> np.ndarray:
    if not (0.0 < float(top_frac) <= 1.0):
        raise ValueError(f"top_frac must be in (0, 1], got {top_frac!r}")
    if len(score) == 0:
        return np.zeros(0, bool)
    k = max(1, int(round(top_frac * len(score))))
    mask = np.zeros(len(score), bool)
    mask[np.argsort(-score, kind="stable")[:k]] = True
    return mask


def _terminal_matrix(inds: Sequence[PipelineIndividual]) -> Tuple[List[str], np.ndarray]:
    names = sorted({t for i in inds for t in i.spec.active_terminals()
                    if TERMINALS[t].role != "noop"})
    col = {t: j for j, t in enumerate(names)}
    X = np.zeros((len(inds), len(names)), bool)
    for r, i in enumerate(inds):
        for t in i.spec.active_terminals():
            if t in col:
                X[r, col[t]] = True
    return names, X


def _log_odds(top_cnt, n_top, rest_cnt, n_rest):
    return (np.log((top_cnt + 0.5) / (n_top - top_cnt + 0.5))
            - np.log((rest_cnt + 0.5) / (n_rest - rest_cnt + 0.5)))


def terminal_enrichment(source: Source, metric: str = "quality", top_frac: float = 0.2,
                        n_perm: int = 2000, min_count: int = 3,
                        seed: Optional[int] = 0) -> List[Dict[str, Any]]:
    """Terminals over/under-represented among the best pipelines.

    For every terminal: ``log_odds`` = log odds of appearing in the top group minus log odds
    in the rest (0.5 pseudo-counts), and a two-sided permutation ``p_value`` (the top-group
    labels are shuffled ``n_perm`` times).  Terminals used by fewer than ``min_count``
    pipelines, and those used by every pipeline (no contrast), are skipped.  Rows are sorted by decreasing ``|log_odds|``.
    """
    if int(n_perm) < 0:
        raise ValueError(f"n_perm must be >= 0, got {n_perm!r}")
    inds, score = _scored(source, metric)
    if len(inds) < 4:
        return []
    names, X = _terminal_matrix(inds)
    top = _top_mask(score, top_frac)
    n_top, n_rest = int(top.sum()), int((~top).sum())
    if n_rest == 0:
        return []
    lo = _log_odds(X[top].sum(0), n_top, X[~top].sum(0), n_rest)
    rng = np.random.default_rng(seed)
    ge = np.zeros(len(names))
    Xf = X.astype(np.int32)
    for _ in range(n_perm):
        idx = rng.permutation(len(inds))[:n_top]
        t_cnt = Xf[idx].sum(0)
        lop = _log_odds(t_cnt, n_top, Xf.sum(0) - t_cnt, n_rest)
        ge += np.abs(lop) >= np.abs(lo) - 1e-12
    rows = [{"terminal": t, "role": TERMINALS[t].role, "n_top": int(X[top, j].sum()),
             "n_all": int(X[:, j].sum()), "log_odds": float(lo[j]),
             "p_value": float((1 + ge[j]) / (n_perm + 1))}
            for j, t in enumerate(names) if min_count <= X[:, j].sum() < len(inds)]
    return sorted(rows, key=lambda r: -abs(r["log_odds"]))


def terminal_cooccurrence(source: Source, metric: str = "quality", top_frac: float = 0.2,
                          min_count: int = 2) -> Dict[str, Any]:
    """Pairwise co-occurrence of terminals among the best pipelines.

    Returns ``{"terminals", "count", "lift"}``: ``count[a, b]`` is the number of top
    pipelines using both terminals, ``lift[a, b] = P(a, b) / (P(a) P(b))`` within the top
    group (``nan`` where a terminal appears fewer than ``min_count`` times).
    """
    inds, score = _scored(source, metric)
    names, X = _terminal_matrix(inds)
    top = X[_top_mask(score, top_frac)].astype(float)
    n = max(1, len(top))
    count = top.T @ top
    p = np.diag(count) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = (count / n) / np.outer(p, p)
    bad = np.diag(count) < min_count
    lift[bad, :] = np.nan
    lift[:, bad] = np.nan
    return {"terminals": names, "count": count.astype(int), "lift": lift}


def _theta_matrix(inds: Sequence[PipelineIndividual]) -> Tuple[List[str], np.ndarray]:
    """Resolved θ of every pipeline as a numeric matrix (categories coded by their index,
    parameters a pipeline does not have are ``nan``)."""
    from pateda.pipelines.grammar import GLOBAL_PARAMS
    schema: Dict[str, Any] = {}
    for i in inds:
        for p in i.spec.param_schema():
            schema.setdefault(p.name, p)
    names = sorted(n for n in schema if n not in {g.name for g in GLOBAL_PARAMS}
                   or any(n in i.spec.theta for i in inds))
    X = np.full((len(inds), len(names)), np.nan)
    for r, i in enumerate(inds):
        res = i.spec.resolved_theta()
        for j, n in enumerate(names):
            v = res.get(n)
            if v is None:
                continue
            p = schema[n]
            X[r, j] = p.choices.index(v) if p.type == "cat" else float(v)
    return names, X


def parameter_importance(source: Source, metric: str = "quality", n_trees: int = 200,
                         seed: Optional[int] = 0, n_grid: int = 12) -> List[Dict[str, Any]]:
    """Importance of every parameter θ for ``metric`` over the evaluated pipelines.

    A random forest is fitted on the resolved parameters (missing ones are coded ``-1``);
    ``rf_importance`` is its impurity importance and ``fanova`` the share of the variance of
    the forest's prediction explained by the parameter alone (fANOVA-style marginal: the
    prediction averaged over the data while the parameter sweeps ``n_grid`` quantile values).
    Rows are sorted by decreasing ``fanova``.  Needs scikit-learn.
    """
    from sklearn.ensemble import RandomForestRegressor
    inds, score = _scored(source, metric)
    names, X = _theta_matrix(inds)
    if len(inds) < 8 or not names:
        return []
    # Only fit on parameters that actually vary among pipelines where they are active,
    # so unvaried terminal parameters do not act as proxies for terminal presence.
    varied = [j for j in range(len(names))
              if np.unique(X[~np.isnan(X[:, j]), j]).size >= 2]
    rows = []
    if varied:
        Xf = np.where(np.isnan(X[:, varied]), -1.0, X[:, varied])
        rf = RandomForestRegressor(n_estimators=n_trees, random_state=seed, n_jobs=1).fit(Xf, score)
        base = rf.predict(Xf)
        total = float(np.var(base))
        for col_idx, orig_j in enumerate(varied):
            col = Xf[:, col_idx]
            vals, counts = np.unique(col, return_counts=True)
            if len(vals) <= n_grid:
                grid = vals
                weights = counts.astype(float) / counts.sum()
            else:
                q_probs = np.linspace(0.5 / n_grid, 1.0 - 0.5 / n_grid, n_grid)
                grid = np.quantile(col, q_probs)
                weights = np.full(len(grid), 1.0 / len(grid))
            marg = np.empty(len(grid), dtype=float)
            for gi, g in enumerate(grid):
                Z = Xf.copy()
                Z[:, col_idx] = g
                marg[gi] = rf.predict(Z).mean()
            mean_m = float(np.dot(weights, marg))
            var_m = float(np.dot(weights, (marg - mean_m) ** 2))
            fanova = float(np.clip(var_m / total, 0.0, 1.0)) if total > 0.0 else 0.0
            rows.append({"parameter": names[orig_j],
                         "rf_importance": float(rf.feature_importances_[col_idx]),
                         "fanova": fanova})
    varied_set = set(varied)
    for j, n in enumerate(names):
        if j not in varied_set:
            rows.append({"parameter": n, "rf_importance": 0.0, "fanova": 0.0})
    return sorted(rows, key=lambda r: -r["fanova"])


def leave_one_out_ablation(optimizer, spec: PipelineSpec,
                           metrics: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """Score change when one component of ``spec`` is removed or reset.

    Ablations: local search -> none, mutation -> none, each model operator removed,
    selection -> ``Truncation``, replacement -> ``Elitist``, every non-default θ entry ->
    its default.  Each ablated pipeline is evaluated with ``optimizer``'s protocol (its
    problems, seeds, budget and cache), so the numbers are comparable with the search's.
    Rows: ``component``, ``ablated`` (the pipeline string), the metrics of the full and of
    the ablated pipeline and ``delta_<metric>`` = ablated - full.
    """
    from dataclasses import replace
    metrics = list(metrics or optimizer.objectives)
    bad = [m for m in metrics if m not in METRICS]
    if bad:
        raise ValueError(f"unknown metric(s) {bad}; metrics: {sorted(METRICS)}")
    full = PipelineIndividual(spec)
    variants: List[Tuple[str, PipelineSpec]] = []
    if spec.seeding and spec.seeding != "RandomInit":
        variants.append((f"seeding={spec.seeding}", replace(spec, seeding="RandomInit")))
    if spec.local_opt:
        variants.append((f"local_opt={spec.local_opt}", replace(spec, local_opt=None)))
    if spec.mutation:
        variants.append((f"mutation={spec.mutation}", replace(spec, mutation=None)))
    for op in spec.operators:
        variants.append((f"operator={op}",
                         replace(spec, operators=[o for o in spec.operators if o != op])))
    if spec.selection != "Truncation":
        variants.append((f"selection={spec.selection}", replace(spec, selection="Truncation")))
    if spec.replacement != "Elitist":
        variants.append((f"replacement={spec.replacement}", replace(spec, replacement="Elitist")))
    for k in spec.theta:
        variants.append((f"theta:{k}={spec.theta[k]}",
                         replace(spec, theta={t: v for t, v in spec.theta.items() if t != k})))
    inds = [PipelineIndividual(v) for _, v in variants]
    # Evaluate every ablation on the full seed count (never race ablations against each other)
    # and ignore partial-seed cached entries from earlier racing rungs.
    saved_racing = optimizer.racing
    optimizer.racing = False
    try:
        for ind in [full] + inds:
            sig = ind.signature()
            cached = optimizer._cache.get(sig)
            if cached is not None and cached[2]:
                cached_seeds = cached[3].get("n_seeds")
                if cached_seeds is not None and cached_seeds < optimizer.n_eval_seeds:
                    optimizer._cache.pop(sig, None)
        optimizer._evaluate_many([full] + inds)
    finally:
        optimizer.racing = saved_racing
    rows = []
    for (label, v), ind in zip(variants, inds):
        row: Dict[str, Any] = {"component": label, "ablated": v.to_string(),
                               "feasible": bool(ind.feasible)}
        for m in metrics:
            row[m] = ind.metric(m)
            row[f"full_{m}"] = full.metric(m)
            row[f"delta_{m}"] = ind.metric(m) - full.metric(m)
        rows.append(row)
    return rows
