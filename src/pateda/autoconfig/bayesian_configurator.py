"""Bayesian-optimisation auto-configurator (static, offline).

Tunes the hyper-parameters of an EDA with a Gaussian-process surrogate and the expected-
improvement acquisition (Snoek, Larochelle, Adams, NIPS 2012; Jones, Schonlau, Welch 1998).
Typical use: tune ``pop_size``, ``selection_ratio``, ``alpha`` or the model order of an EDA
for a family of problems, with the expensive part (running the EDA) hidden in ``objective``.

Search space: ``{name: spec}`` where ``spec`` is

* ``("float", low, high)``                  uniform real parameter
* ``("log", low, high)``                    log-uniform real parameter (``low > 0``)
* ``("int", low, high)``                    integer parameter (inclusive)
* ``("choice", [v0, v1, ...])``             categorical parameter

Only NumPy / SciPy / scikit-learn (all core pateda dependencies) are used.
"""
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import norm

from pateda.autoconfig.base import AutoConfigurator


class SearchSpace:
    """Maps configurations to/from the unit cube."""

    def __init__(self, space: Dict[str, Tuple]):
        if not space:
            raise ValueError("the search space is empty")
        self.names = list(space)
        self.specs = []
        for n, spec in space.items():
            kind = spec[0]
            if kind in ("float", "int", "log", "log_int"):
                if len(spec) != 3 or not spec[1] < spec[2]:
                    raise ValueError(f"{n}: need ({kind!r}, low, high) with low < high")
                if kind in ("log", "log_int") and spec[1] <= 0:
                    raise ValueError(f"{n}: log parameters need low > 0")
            elif kind == "choice":
                if len(spec) != 2 or len(spec[1]) < 1:
                    raise ValueError(f"{n}: need ('choice', [values...])")
            else:
                raise ValueError(f"{n}: unknown parameter kind {kind!r}")
            self.specs.append(spec)
        self.dim = len(self.names)

    def decode(self, u: np.ndarray) -> Dict[str, Any]:
        out = {}
        for name, spec, t in zip(self.names, self.specs, np.clip(u, 0.0, 1.0)):
            kind = spec[0]
            if kind == "float":
                out[name] = float(spec[1] + t * (spec[2] - spec[1]))
            elif kind == "log":
                out[name] = float(np.exp(np.log(spec[1]) + t * (np.log(spec[2]) - np.log(spec[1]))))
            elif kind == "log_int":
                val = np.exp(np.log(spec[1]) + t * (np.log(spec[2]) - np.log(spec[1])))
                out[name] = int(np.clip(np.round(val), spec[1], spec[2]))
            elif kind == "int":
                out[name] = int(np.clip(np.floor(spec[1] + t * (spec[2] - spec[1] + 1)), spec[1], spec[2]))
            else:
                vals = spec[1]
                out[name] = vals[min(int(t * len(vals)), len(vals) - 1)]
        return out

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return rng.random((n, self.dim))


class BayesianAutoConfigurator(AutoConfigurator):
    """Static auto-configuration by GP-based Bayesian optimisation (maximises ``objective``)."""

    name = "bayesian"
    kind = "static"
    description = ("Gaussian-process Bayesian optimisation (expected improvement) of EDA "
                   "hyper-parameters; offline.")

    def __init__(self, space: Optional[Dict[str, Tuple]] = None,
                 objective: Optional[Callable[[Dict[str, Any]], float]] = None,
                 seed: Optional[int] = None):
        self.space = SearchSpace(space) if space is not None else None
        self.objective = objective
        self.seed = seed
        self.history: List[Tuple[Dict[str, Any], float]] = []
        self._U: List[np.ndarray] = []

    # ------------------------------------------------- search space from a pipeline
    @staticmethod
    def space_from_spec(spec, names: Optional[List[str]] = None,
                        include_global: bool = False) -> Dict[str, Tuple]:
        """The search space of the parameters θ of a :class:`~pateda.pipelines.PipelineSpec`
        (its ``param_schema()``): float/int ranges (log-scaled where the schema says so),
        categorical choices.  ``names`` restricts the parameters; the pipeline-level
        ``pop_size`` / ``n_gen`` are left out unless ``include_global``."""
        from pateda.pipelines.grammar import GLOBAL_PARAMS
        glob = {g.name for g in GLOBAL_PARAMS}
        space: Dict[str, Tuple] = {}
        for p in spec.param_schema():
            if names is not None and p.name not in names:
                continue
            if names is None and p.name in glob and not include_global:
                continue
            if p.type in ("cat",):
                space[p.name] = ("choice", list(p.choices))
            elif p.type == "bool":
                space[p.name] = ("choice", [False, True])
            elif p.log:
                space[p.name] = ("log_int" if p.type == "int" else "log", p.low, p.high)
            else:
                space[p.name] = (p.type if p.type == "int" else "float", p.low, p.high)
        return space

    @classmethod
    def from_pipeline_spec(cls, spec, evaluate: Callable[[Any], float],
                           names: Optional[List[str]] = None, include_global: bool = False,
                           seed: Optional[int] = None) -> "BayesianAutoConfigurator":
        """Bayesian refinement of the parameters θ of a pipeline found by the structure search.

        ``evaluate(spec) -> float`` scores a :class:`~pateda.pipelines.PipelineSpec` (to
        maximise); it receives ``spec`` with the candidate θ applied (values clipped and
        coerced by the schema).  ``PipelineMetaOptimizer.theta_objective`` builds an
        ``evaluate`` over theta dicts directly; see :meth:`configure` for the run options.
        The best θ is ``step()``; ``refined_spec()`` returns the spec carrying it.
        """
        space = cls.space_from_spec(spec, names, include_global)
        if not space:
            raise ValueError("the pipeline has no tunable parameters")
        by_name = {p.name: p for p in spec.param_schema()}

        def objective(cfg):
            theta = {k: by_name[k].coerce(v) for k, v in cfg.items()}
            return evaluate(spec.with_theta(**theta))

        self = cls(space, objective, seed=seed)
        self._base_spec = spec
        self._by_name = by_name
        return self

    def refined_spec(self):
        """The pipeline spec with the best θ found (after :meth:`configure`)."""
        if not hasattr(self, "_base_spec"):
            raise RuntimeError("refined_spec() requires a configurator created with from_pipeline_spec()")
        self._require()
        best = self.step()
        return self._base_spec.with_theta(**{k: self._by_name[k].coerce(v)
                                             for k, v in best.items()})

    # ------------------------------------------------------------------ GP / EI
    @staticmethod
    def _expected_improvement(gp, cand: np.ndarray, y_best: float, xi: float) -> np.ndarray:
        mu, sd = gp.predict(cand, return_std=True)
        sd = np.maximum(sd, 1e-12)
        z = (mu - y_best - xi) / sd
        return (mu - y_best - xi) * norm.cdf(z) + sd * norm.pdf(z)

    def _fit_gp(self, U: np.ndarray, y: np.ndarray):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=np.full(U.shape[1], 0.3),
                                                           length_scale_bounds=(1e-2, 1e1), nu=2.5) \
            + WhiteKernel(1e-3, (1e-8, 1e-1))
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2,
                                      random_state=int(self._rng.integers(0, 2**31 - 1)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")        # sklearn convergence chatter on tiny samples
            gp.fit(U, y)
        return gp

    # ---------------------------------------------------------------- interface
    def configure(self, objective: Optional[Callable[[Dict[str, Any]], float]] = None,
                  space: Optional[Dict[str, Tuple]] = None, n_init: int = 5, n_iter: int = 20,
                  n_candidates: int = 2000, xi: float = 0.01, seed: Optional[int] = None,
                  verbose: bool = False) -> "BayesianAutoConfigurator":
        """Run the optimisation: ``n_init`` random evaluations, then ``n_iter`` EI steps."""
        if space is not None:
            self.space = SearchSpace(space)
        if objective is not None:
            self.objective = objective
        if self.space is None or self.objective is None:
            raise ValueError("need both a search space and an objective")
        if n_init < 2 or n_iter < 0:
            raise ValueError("n_init must be >= 2 and n_iter >= 0")
        self._rng = np.random.default_rng(seed if seed is not None else self.seed)
        self.history, self._U = [], []
        for u in self.space.sample(self._rng, n_init):
            self._evaluate(u, verbose)
        for _ in range(n_iter):
            U = np.array(self._U)
            y = np.array([h[1] for h in self.history])
            gp = self._fit_gp(U, y)
            cand = self.space.sample(self._rng, n_candidates)
            ei = self._expected_improvement(gp, cand, float(y.max()), xi)
            self._evaluate(cand[int(np.argmax(ei))], verbose)
        return self

    def _evaluate(self, u: np.ndarray, verbose: bool) -> None:
        cfg = self.space.decode(u)
        val = float(self.objective(cfg))
        if not np.isfinite(val):
            raise ValueError(f"objective returned a non-finite value for {cfg}")
        self._U.append(np.asarray(u, dtype=float))
        self.history.append((cfg, val))
        if verbose:
            print(f"[bayesian] eval {len(self.history):3d}: {val:.6g}  {cfg}")

    def _require(self):
        if not self.history:
            raise RuntimeError("call configure() before step()/report()")

    def step(self, observation: Optional[Any] = None, **kwargs) -> Dict[str, Any]:
        """Best configuration found (static: ``observation`` is ignored)."""
        self._require()
        return dict(max(self.history, key=lambda h: h[1])[0])

    def report(self) -> Dict[str, Any]:
        self._require()
        vals = [h[1] for h in self.history]
        best = int(np.argmax(vals))
        return {"name": self.name, "kind": self.kind, "n_evaluations": len(vals),
                "best_value": float(vals[best]), "best_configuration": dict(self.history[best][0]),
                "best_so_far": np.maximum.accumulate(vals).tolist()}
