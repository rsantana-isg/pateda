"""Auto-configurator adapter for the pipeline meta-search (Problem P10).

Thin wrapper that presents :class:`pateda.pipelines.meta_optimizer.PipelineMetaOptimizer`
through the :class:`~pateda.autoconfig.base.AutoConfigurator` interface. It does not
change the meta-search — it only adapts its calling convention (``configure`` ->
run the NSGA-II meta-GA, ``step``/``best_configuration`` -> the best pipeline spec,
``report`` -> a summary of the Pareto front).
"""

from typing import Any, Dict, Optional

from pateda.autoconfig.base import AutoConfigurator
from pateda.pipelines.meta_optimizer import (
    PipelineMetaOptimizer, MetaProblem, MetaResult,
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

    def __init__(self, problem: Optional[MetaProblem] = None, **meta_kwargs):
        """``problem`` is the :class:`MetaProblem` to tune for (may also be passed
        to :meth:`configure`); ``meta_kwargs`` are forwarded to
        :class:`PipelineMetaOptimizer` (meta_pop, meta_gens, inner_pop, ...)."""
        self.problem = problem
        self.meta_kwargs = dict(meta_kwargs)
        self._optimizer: Optional[PipelineMetaOptimizer] = None
        self._result: Optional[MetaResult] = None

    def configure(self, problem: Optional[MetaProblem] = None,
                  verbose: bool = False, **meta_kwargs) -> "PipelineAutoConfigurator":
        """Run the meta-search. ``problem`` overrides the constructor's problem;
        ``meta_kwargs`` override the constructor's meta-GA settings."""
        prob = problem if problem is not None else self.problem
        if prob is None:
            raise ValueError("PipelineAutoConfigurator needs a MetaProblem "
                             "(pass it to __init__ or configure()).")
        kwargs = {**self.meta_kwargs, **meta_kwargs}
        self._optimizer = PipelineMetaOptimizer(prob, **kwargs)
        self._result = self._optimizer.optimize(verbose=verbose)
        return self

    def _require_configured(self) -> MetaResult:
        if self._result is None:
            raise RuntimeError("call configure() before step()/report().")
        return self._result

    def step(self, observation: Optional[Any] = None, **kwargs):
        """Return the best pipeline specification (static: ``observation`` ignored)."""
        return self._require_configured().best_quality.spec

    def best_configuration(self):
        """The best pipeline :class:`~pateda.pipelines.grammar.PipelineSpec`."""
        return self.step(None)

    @property
    def result(self) -> Optional[MetaResult]:
        """The raw :class:`MetaResult` (Pareto front + all evaluated pipelines)."""
        return self._result

    def report(self) -> Dict[str, Any]:
        r = self._require_configured()
        best = r.best_quality
        return {
            "name": self.name,
            "kind": self.kind,
            "n_evaluated": len(r.evaluated),
            "pareto_size": len(r.pareto_front),
            "best_quality": float(best.quality),
            "best_runtime": float(best.runtime),
            "best_spec": best.signature(),
        }
