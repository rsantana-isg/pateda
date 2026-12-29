"""Algorithm-agnostic population sizing (GOMEA "Pitfalls" protocol, §4.4.1).

Finds, for any optimizer that can be run with a fixed population size, the smallest
population that reliably reaches the optimum, and reports the *corrected* number of
function evaluations at that size.  The same driver serves pateda EDAs, GOMEA and P3
(wrap them as a ``run_fn``), so the comparison is made with **identical sizing effort**.

Protocol (``docs/GOMEA_variants_analysis.md`` §9):

1. **Coarse scan.**  Try ``n`` in ``sizes`` (powers of two); ``n_est`` is the smallest size that
   reaches the optimum in at least ``required_success`` of ``n_runs`` runs within the
   ``eval_budget`` (default 49 of 50, 10^7 evaluations).  None -> unsuccessful.
2. **Bisection** in ``[0.5 n_est, 2 n_est]`` for the smallest size that still satisfies the
   success criterion.
3. Steps 1-2 are **repeated** ``n_repeats`` times (independent seeds) and the results
   averaged -> ``n_opt``.
4. **Final** ``final_runs`` runs at ``n_opt``.
5. Report the **corrected FEV** = mean evaluations-to-optimum of the successful runs divided
   by the success rate, with the median and the interdecile range.

A run is any callable ``run_fn(pop_size, seed, eval_budget) -> RunResult`` -- ``eda_run_fn`` and
``config_run_fn`` adapt pateda EDAs.  Seeds are derived deterministically from ``seed``
(``numpy.random.SeedSequence``), so a sizing study is exactly reproducible.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["RunResult", "PopulationSizingResult", "find_optimal_population_size",
           "eda_run_fn", "config_run_fn"]

DEFAULT_SIZES = tuple(2 ** k for k in range(5, 14))      # 32 ... 8192


@dataclass
class RunResult:
    success: bool
    evaluations: int                  # evaluations until the optimum was first reached
                                      # (if success), else the evaluations spent


@dataclass
class PopulationSizingResult:
    successful: bool                  # a population size meeting the criterion was found
    n_opt: Optional[int]
    n_est: List[Optional[int]]        # coarse estimate of every repeat
    n_opt_repeats: List[Optional[int]]
    success_rate: float               # of the final runs at n_opt
    corrected_fev: float              # mean FEV of successes / success rate
    mean_fev: float
    median_fev: float
    interdecile_fev: Tuple[float, float]
    final_evaluations: List[int] = field(default_factory=list)
    final_successes: List[bool] = field(default_factory=list)
    log: List[Dict[str, Any]] = field(default_factory=list)   # every (phase, n, successes, runs)
    n_runs_total: int = 0
    wall_seconds: float = 0.0

    def summary(self) -> str:
        if not self.successful:
            return "unsuccessful: no population size in range reached the optimum reliably"
        return (f"n_opt={self.n_opt}  success={self.success_rate:.2f}  "
                f"corrected FEV={self.corrected_fev:.1f}  median={self.median_fev:.1f}  "
                f"interdecile=({self.interdecile_fev[0]:.1f}, {self.interdecile_fev[1]:.1f})")

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["interdecile_fev"] = list(self.interdecile_fev)
        return d


def _seed(base: int, *key: int) -> int:
    return int(np.random.SeedSequence([int(base), *[int(k) for k in key]]).generate_state(1)[0])


def _meets(results: Sequence[RunResult], n_runs: int, required: int) -> bool:
    return sum(r.success for r in results) >= required


def _evaluate_size(run_fn, pop: int, phase: int, repeat: int, base_seed: int, n_runs: int,
                   required: int, eval_budget: int, map_fn, log, label: str):
    """Run ``n_runs`` independent runs; stops early once the criterion cannot be met any more."""
    max_fail = n_runs - required
    seeds = [_seed(base_seed, repeat, phase, pop, i) for i in range(n_runs)]
    results: List[RunResult] = []
    if map_fn is None:
        fails = 0
        for s in seeds:
            r = run_fn(pop, s, eval_budget)
            results.append(r)
            fails += (not r.success)
            if fails > max_fail:
                break
    else:
        results = list(map_fn(lambda s: run_fn(pop, s, eval_budget), seeds))
    ok = _meets(results, n_runs, required)
    log.append({"phase": label, "repeat": repeat, "pop_size": int(pop),
                "successes": int(sum(r.success for r in results)), "runs": len(results),
                "meets": bool(ok)})
    return ok, results


def find_optimal_population_size(
    run_fn: Callable[[int, int, int], RunResult],
    n_runs: int = 50,
    required_success: int = 49,
    eval_budget: int = 10 ** 7,
    sizes: Sequence[int] = DEFAULT_SIZES,
    n_repeats: int = 5,
    final_runs: int = 50,
    seed: int = 0,
    bisection_tol: float = 0.02,
    map_fn: Optional[Callable] = None,
) -> PopulationSizingResult:
    """Run the sizing protocol for ``run_fn`` (see the module docstring).

    Args:
        run_fn: ``(pop_size, seed, eval_budget) -> RunResult``.
        n_runs / required_success: a size is acceptable when ``required_success`` of ``n_runs``
            runs reach the optimum within ``eval_budget`` evaluations.
        sizes: ascending population sizes of the coarse scan.
        n_repeats: independent repetitions of scan + bisection (their ``n_opt`` are averaged).
        final_runs: runs at ``n_opt`` used for the reported statistics.
        bisection_tol: stop bisecting when ``hi - lo <= max(2, bisection_tol * hi)``.
        map_fn: optional parallel ``map`` (e.g. ``multiprocessing.Pool().map``); with it the
            early stop inside one size is disabled.
    """
    if not 1 <= required_success <= n_runs:
        raise ValueError("need 1 <= required_success <= n_runs")
    sizes = sorted(int(s) for s in sizes)
    t0 = time.time()
    log: List[Dict[str, Any]] = []
    n_est: List[Optional[int]] = []
    n_opts: List[Optional[int]] = []
    for rep in range(n_repeats):
        est = None
        for n in sizes:                                             # 1. coarse scan
            ok, _ = _evaluate_size(run_fn, n, 0, rep, seed, n_runs, required_success,
                                   eval_budget, map_fn, log, "scan")
            if ok:
                est = n
                break
        n_est.append(est)
        if est is None:
            n_opts.append(None)
            continue
        lo, hi = max(1, est // 2), 2 * est                          # 2. bisection
        while hi - lo > max(2, bisection_tol * hi):
            mid = (lo + hi) // 2
            ok, _ = _evaluate_size(run_fn, mid, 1, rep, seed, n_runs, required_success,
                                   eval_budget, map_fn, log, "bisect")
            if ok:
                hi = mid
            else:
                lo = mid
        n_opts.append(int(hi))
    valid = [n for n in n_opts if n is not None]
    if not valid:
        n_total = sum(entry["runs"] for entry in log)
        return PopulationSizingResult(False, None, n_est, n_opts, 0.0, float("inf"), float("nan"),
                                      float("nan"), (float("nan"), float("nan")), log=log,
                                      n_runs_total=n_total, wall_seconds=time.time() - t0)
    n_opt = int(round(float(np.mean(valid))))                       # 3. average
    final_seeds = [_seed(seed, n_repeats, 2, n_opt, i) for i in range(final_runs)]
    if map_fn is None:
        final = [run_fn(n_opt, s, eval_budget) for s in final_seeds]
    else:
        final = list(map_fn(lambda s: run_fn(n_opt, s, eval_budget), final_seeds))
    log.append({"phase": "final", "repeat": n_repeats, "pop_size": n_opt,
                "successes": int(sum(r.success for r in final)), "runs": len(final),
                "meets": None})
    succ = [r for r in final if r.success]
    rate = len(succ) / max(1, len(final))
    fev = np.array([r.evaluations for r in succ], dtype=float)
    if fev.size:
        mean_fev = float(fev.mean())
        corrected = mean_fev / rate                                  # 5. corrected FEV
        med = float(np.median(fev))
        dec = (float(np.percentile(fev, 10)), float(np.percentile(fev, 90)))
    else:
        mean_fev = med = float("nan")
        corrected = float("inf")
        dec = (float("nan"), float("nan"))
    n_total = sum(entry["runs"] for entry in log)
    return PopulationSizingResult(True, n_opt, n_est, n_opts, rate, corrected, mean_fev, med, dec,
                                  [r.evaluations for r in final], [r.success for r in final],
                                  log, n_total, time.time() - t0)


# --------------------------------------------------------------------------- #
# Adapters for pateda
# --------------------------------------------------------------------------- #
def eda_run_fn(factory: Callable[[int, int, int], Any], optimum: float,
               tol: float = 1e-9) -> Callable[[int, int, int], RunResult]:
    """``run_fn`` from ``factory(pop_size, seed, eval_budget) -> algorithm``.

    The factory builds a pateda algorithm (a plug-and-play class or an ``EDA``) that stops
    by itself (generations derived from ``eval_budget // pop_size``, or a ``MaxEvaluations``
    stop).  A run succeeds when its best fitness reaches ``optimum - tol``; the evaluations
    counted are those *until the optimum was first evaluated* (exact, from the evaluation
    tracker).
    """
    def run(pop_size: int, seed: int, eval_budget: int) -> RunResult:
        alg = factory(int(pop_size), int(seed), int(eval_budget))
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            stats, _ = alg.run(verbose=False) if _accepts_verbose(alg) else alg.run()
        eda = getattr(alg, "_eda", alg)
        ok = float(stats.best_fitness_overall) >= optimum - tol
        tracker = getattr(eda, "_eval_tracker", None)
        if ok and tracker is not None and tracker.best_eval is not None:
            evals = int(tracker.best_eval)
        elif ok:
            evals = int((stats.generation_found + 1) * pop_size)
        else:
            evals = int(getattr(eda, "n_evaluations", 0) or pop_size * len(stats.best_fitness))
        return RunResult(bool(ok), evals)
    return run


def _accepts_verbose(alg) -> bool:
    import inspect
    try:
        return "verbose" in inspect.signature(alg.run).parameters
    except (TypeError, ValueError):
        return False


def config_run_fn(config: Dict[str, Any], optimum: float, tol: float = 1e-9):
    """``run_fn`` from a pateda ``algorithm`` configuration (see :mod:`pateda.config`):
    ``pop_size`` and ``random_seed`` are overridden per run and ``n_gen`` is set to the
    generations that fit the evaluation budget."""
    import copy
    from pateda.config import build_algorithm

    def factory(pop_size: int, seed: int, eval_budget: int):
        cfg = copy.deepcopy(config)
        p = cfg["algorithm"].get("params")
        if p is None:
            p = {}
            cfg["algorithm"]["params"] = p
        p["pop_size"] = pop_size
        p["random_seed"] = seed
        p["n_gen"] = max(1, eval_budget // pop_size)
        return build_algorithm(cfg)

    return eda_run_fn(factory, optimum, tol)
