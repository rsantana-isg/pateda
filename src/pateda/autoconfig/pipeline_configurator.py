"""Auto-configurator adapter for the pipeline meta-search (Problem P10).

Thin wrapper that presents :class:`pateda.pipelines.meta_optimizer.PipelineMetaOptimizer`
through the :class:`~pateda.autoconfig.base.AutoConfigurator` interface. It does not
change the meta-search — it only adapts its calling convention (``configure`` ->
run the NSGA-II meta-GA, ``step``/``best_configuration`` -> the best pipeline spec,
``report`` -> a summary of the Pareto front).
"""

from typing import Any, Dict, Optional

from pateda.autoconfig.base import AutoConfigurator
import numpy as np

from pateda.pipelines.meta_optimizer import (
    METRICS, PipelineMetaOptimizer, MetaProblem, MetaResult,
)


class PipelineAutoConfigurator(AutoConfigurator):
    """Static auto-configuration by grammar-based pipeline meta-search.

    Wraps :class:`PipelineMetaOptimizer`. This is a *static* configurator: it
    searches offline for the best combination of EDA components and returns a single
    fixed pipeline specification.
    """

    name = "pipeline"
    kind = "static"
    description = ("Grammar-based NSGA-II meta-search over EDA component pipelines "
                  "(pateda.pipelines).")

    def __init__(self, problem=None, *, budget: Optional[int] = None,
                 objectives="legacy", racing: bool = False, staged: bool = False,
                 vocabulary: str = "base", log_path: Optional[str] = None,
                 resume: bool = False, **meta_kwargs):
        """``problem`` is a :class:`MetaProblem` (or a list of them) to tune for (may also
        be passed to :meth:`configure`).  The named options expose the evaluation protocol of
        :class:`PipelineMetaOptimizer`: ``budget`` (unique evaluations per inner run),
        ``objectives`` (``"legacy"``, ``"success"``, ``"evals_given_success"``,
        ``"success_evals"`` or a tuple such as ``("quality", "evals", "time")``), ``racing``
        (successive halving across seeds), ``staged`` (success first, then evaluations),
        ``vocabulary`` (``"base"`` / ``"extended"``), ``log_path`` / ``resume`` (JSON-lines
        log and restart).  ``meta_kwargs`` are forwarded as well (meta_pop, meta_gens,
        inner_pop, n_eval_seeds, n_jobs, ...)."""
        self.problem = problem
        self.meta_kwargs = dict(meta_kwargs, budget=budget, objectives=objectives,
                                racing=racing, staged=staged, vocabulary=vocabulary,
                                log_path=log_path, resume=resume)
        self._optimizer: Optional[PipelineMetaOptimizer] = None
        self._result: Optional[MetaResult] = None
        self._refined = None

    def configure(self, problem=None, verbose: bool = False,
                  **meta_kwargs) -> "PipelineAutoConfigurator":
        """Run the meta-search. ``problem`` overrides the constructor's problem;
        ``meta_kwargs`` override the constructor's options."""
        prob = problem if problem is not None else self.problem
        if prob is None:
            raise ValueError("PipelineAutoConfigurator needs a MetaProblem "
                             "(pass it to __init__ or configure()).")
        kwargs = {**self.meta_kwargs, **meta_kwargs}
        self._optimizer = PipelineMetaOptimizer(prob, **kwargs)
        self._result = self._optimizer.optimize(verbose=verbose)
        self._refined = None
        return self

    def refine(self, metric: Optional[str] = None, n_init: int = 5, n_iter: int = 15,
               names=None, include_global: bool = False, seed: Optional[int] = None,
               verbose: bool = False):
        """Continuous refinement of the best pipeline's parameters θ by Bayesian
        optimisation over the θ schema of the grammar (``BayesianAutoConfigurator``), scored
        with the search's own protocol on ``metric`` (default: the first objective).  Returns
        the refined :class:`PipelineSpec`; the :class:`BayesianAutoConfigurator` is kept in
        :attr:`refiner`."""
        from pateda.autoconfig.bayesian_configurator import BayesianAutoConfigurator
        r = self._require_configured()
        metric = metric or self._optimizer.objectives[0]
        best = r.best_by(metric).spec
        theta_obj = self._optimizer.theta_objective(best, metric)
        cfg = BayesianAutoConfigurator.from_pipeline_spec(
            best, theta_obj, names=names, include_global=include_global, seed=seed)
        cfg.configure(n_init=n_init, n_iter=n_iter, seed=seed, verbose=verbose)
        self._refined = cfg
        return cfg.refined_spec()

    @property
    def refiner(self):
        """The :class:`BayesianAutoConfigurator` of the last :meth:`refine` (or ``None``)."""
        return self._refined

    def _require_configured(self) -> MetaResult:
        if self._result is None:
            raise RuntimeError("call configure() before step()/report().")
        return self._result

    def step(self, observation: Optional[Any] = None, **kwargs):
        """Return the best pipeline specification (static: ``observation`` ignored)."""
        r = self._require_configured()
        if not r.pareto_front:
            raise RuntimeError("no feasible pipeline was found during configure()")
        return r.best_quality.spec

    def best_configuration(self):
        """The best pipeline :class:`~pateda.pipelines.grammar.PipelineSpec`."""
        return self.step(None)

    @property
    def result(self) -> Optional[MetaResult]:
        """The raw :class:`MetaResult` (Pareto front + all evaluated pipelines)."""
        return self._result

    def report(self) -> Dict[str, Any]:
        r = self._require_configured()
        best = r.best_quality if r.pareto_front else None
        return {
            "name": self.name,
            "kind": self.kind,
            "n_evaluated": len(r.evaluated),
            "pareto_size": len(r.pareto_front),
            "best_quality": float(best.quality) if best is not None else None,
            "best_runtime": float(best.runtime) if best is not None else None,
            "best_spec": best.signature() if best is not None else None,
            "best_pipeline": best.spec.to_string() if best is not None else None,
            "objectives": list(r.objectives),
            "best_by_metric": {m: r.best_by(m).spec.to_string() for m in METRICS
                               if any(i.feasible and np.isfinite(i.metric(m))
                                      for i in r.evaluated)},
        }
