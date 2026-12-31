"""
A multi-objective (NSGA-II) meta-optimizer over EDA pipelines

The grammar in :mod:`pateda.pipelines.grammar` generates *feasible* EDA
pipelines; this module searches that space.  Each candidate is a whole EDA
pipeline (a :class:`~pateda.pipelines.grammar.PipelineSpec`), evaluated by
building it and running it on a target problem at a *fixed inner budget*
(population size and number of generations).  A candidate has two conflicting
objectives:

- **objective value** -- the best fitness the pipeline reaches (to *maximize*);
- **running time** -- the wall-clock time it spends (to *minimize*).

The meta-optimizer is a grammar-guided genetic algorithm with NSGA-II
selection, so instead of a single "best" pipeline it returns the **Pareto set**:
the pipelines that are not dominated on the (quality, time) trade-off -- from the
cheapest-but-weaker to the strongest-but-slower.  This mirrors the two-objective
search over pipelines discussed in the AutoML grammar literature (RECIPE uses an
NSGA-II selection over accuracy and pipeline size).

Evaluation protocol
-------------------
Each pipeline is run ``n_eval_seeds`` times on every :class:`MetaProblem`.  By default
(*legacy mode*) a run lasts ``inner_gen`` generations and the pipeline is scored by
``quality`` (mean ``best / optimum``) and ``runtime``.  Two options generalise this:

- **evaluation budget** (``budget=`` or ``MetaProblem.budget``): a run is capped by
  ``MaxEvaluations(B)`` counted in *unique* evaluations (the inner EDA memoises repeated
  solutions), stops as soon as the optimum is reached, and ``inner_gen`` becomes a
  safety cap;
- **objective sets** (``objectives=``): the metrics ``success`` (fraction of runs that
  reach the optimum), ``evals`` (median unique evaluations to the optimum over the
  successful runs, ``inf`` if none), ``quality`` and ``time`` can be combined freely,
  e.g. ``"success"``, ``"evals_given_success"`` or ``("quality", "evals", "time")``.

Genetic operators respect the grammar:

- **crossover** swaps whole slots between two parents -- selection, replacement,
  local search, mutation, and the *model block* (learner + model operators +
  sampler) as a unit -- so every child stays type-consistent (a learner is never
  paired with an incompatible sampler);
- **mutation** re-derives one slot from the grammar (e.g. a new model block, or a
  different local searcher).

Evaluations are cached by genotype signature, and infeasible pipelines are
dominated by every feasible one, so they are quickly discarded.

References
----------
- de Sa, A. et al. (2017). "RECIPE: A Grammar-based Framework..." EuroGP 2017.
- Deb, K. et al. (2002). "A fast and elitist multiobjective genetic algorithm:
  NSGA-II." IEEE TEC 6(2).
"""

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import time
import numpy as np

from pateda import EDA
from pateda.pipelines.grammar import (
    TERMINALS, sample_derivation, parse_derivation, build_components, PipelineSpec,
)
from pateda.stop_conditions import CompositeStop, MaxEvaluations
from pateda.core.components import StopCondition


# Metrics a pipeline is scored on, with the direction each one is optimised in.
METRICS = {"quality": "max", "success": "max", "evals": "min", "time": "min"}

# Named objective sets (a tuple of metric names is accepted as well).
OBJECTIVE_SETS = {
    "legacy": ("quality", "time"),
    "quality_time": ("quality", "time"),
    "success": ("success",),
    "evals_given_success": ("evals",),
    "success_evals": ("success", "evals"),
}


def resolve_objectives(objectives) -> Tuple[str, ...]:
    """Turn ``objectives`` (a set name or a sequence of metric names) into a tuple of
    metric names, validating them."""
    names = OBJECTIVE_SETS[objectives] if isinstance(objectives, str) \
        and objectives in OBJECTIVE_SETS else objectives
    if isinstance(names, str):
        raise ValueError(f"unknown objective set {objectives!r}; sets: "
                         f"{sorted(OBJECTIVE_SETS)}, metrics: {sorted(METRICS)}")
    names = tuple(names)
    bad = [n for n in names if n not in METRICS]
    if not names or bad:
        raise ValueError(f"unknown metric(s) {bad or names}; metrics: {sorted(METRICS)}")
    return names


class _StopAtOptimum(StopCondition):
    """Stop once the best fitness of the current population reaches ``optimum``."""

    def __init__(self, optimum: float, tol: float):
        self.threshold = float(optimum) - float(tol)

    def should_stop(self, generation, population, fitness, **params) -> bool:
        f = np.asarray(fitness, dtype=float)
        return bool(f.size and np.max(f[:, 0] if f.ndim > 1 else f) >= self.threshold)

    def reset(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Module-level evaluation worker (picklable -> usable in worker processes)
# ---------------------------------------------------------------------------

class _BatchFitness:
    """``fitness`` plus a vectorized ``evaluate_population`` so the inner EDA evaluates
    each generation in one call (13x faster on UBQP bqp250 than one call per individual).
    Picklable as long as both callables are."""

    def __init__(self, fitness, fitness_population):
        self.fitness = fitness
        self.fitness_population = fitness_population

    def __call__(self, x):
        return self.fitness(x)

    def evaluate_population(self, population):
        out = np.asarray(self.fitness_population(np.asarray(population)), dtype=float)
        return out if out.ndim == 1 else out.reshape(out.shape[0], -1)[:, 0]


_PIN_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _pin_worker_threads() -> None:
    """Limit a worker process to one BLAS/OpenMP thread, so ``n_jobs`` concurrent
    pipelines do not each spawn ``n_cpus`` threads (oversubscription).  The pateda OpenMP
    kernels read ``OMP_NUM_THREADS`` once per process (cache reset below); already-initialized BLAS pools are
    capped through ``threadpoolctl`` when it is installed."""
    import os
    for var in _PIN_THREAD_VARS:
        os.environ[var] = "1"
    # the compiled kernels cache the environment cap per process (a forked worker
    # inherits the parent's cached value), so drop it after changing the variables
    from pateda._accelerated._threads import reset_thread_cache
    reset_thread_cache()
    try:                                           # optional
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except Exception:
        pass

def _run_one(spec, prob, seed, inner_pop, inner_gen, cfg):
    """One inner EDA run of ``spec`` on one problem; returns a dict of raw results."""
    fitness = prob["fitness"]
    if prob["fitness_population"] is not None:
        fitness = _BatchFitness(fitness, prob["fitness_population"])
    components = build_components(spec, inner_pop, inner_gen)
    budget = prob["budget"] if prob["budget"] is not None else cfg["budget"]
    optimum, tol = prob["optimum"], prob["success_tol"]
    conds = [components.stop_condition]
    if budget is not None:                     # evaluation-budget mode
        conds.insert(0, MaxEvaluations(budget))
    if cfg["stop_at_optimum"] and optimum is not None:
        conds.append(_StopAtOptimum(optimum, tol))
    if len(conds) > 1:
        components.stop_condition = CompositeStop(conds, mode="any")
    eda = EDA(pop_size=int(spec.theta.get("pop_size", inner_pop)), n_vars=prob["n_vars"],
              fitness_func=fitness, cardinality=prob["cardinality"], components=components,
              random_seed=seed, cache_evaluations=cfg["cache_evaluations"])
    t0 = time.perf_counter()
    stats, _ = eda.run(verbose=False)
    dt = time.perf_counter() - t0
    best = float(stats.best_fitness_overall)
    success = optimum is not None and best >= float(optimum) - tol
    if optimum:
        quality = 1.0 + (best - float(optimum)) / abs(float(optimum))
    else:
        quality = best
    return dict(best=best, time=dt, success=bool(success),
                quality=quality,
                evals=stats.evaluations_at_best if success else None,
                n_evals=stats.n_evaluations, dup=stats.duplicate_fraction or 0.0)


def _aggregate(per_problem, weights):
    """Combine per-problem results into the pipeline's metrics (weighted by problem)."""
    w = np.asarray(weights, dtype=float)
    w_sum = float(w.sum())
    if not (np.all(np.isfinite(w)) and np.all(w >= 0.0) and w_sum > 0.0):
        raise ValueError("problem weights must be finite, non-negative and have positive sum")
    w = w / w_sum
    quality = float(np.dot(w, [np.mean([r["quality"] for r in runs]) for runs in per_problem]))
    wtime = float(np.dot(w, [np.mean([r["time"] for r in runs]) for runs in per_problem]))
    succ_p = [float(np.mean([r["success"] for r in runs])) for runs in per_problem]
    evals_p = [float(np.median([r["evals"] for r in runs if r["success"]]))
               if any(r["success"] for r in runs) else float("inf") for runs in per_problem]
    evals_arr = np.asarray(evals_p, dtype=float)
    pos = w > 0.0
    evals = float(np.dot(w[pos], evals_arr[pos])) if np.all(np.isfinite(evals_arr[pos])) \
        else float("inf")
    metrics = {
        "quality": quality, "time": wtime, "success": float(np.dot(w, succ_p)),
        "evals": evals,
        "n_evals": float(np.dot(w, [np.mean([r["n_evals"] for r in runs])
                                    for runs in per_problem])),
        "duplicate_fraction": float(np.dot(w, [np.mean([r["dup"] for r in runs])
                                               for runs in per_problem])),
        "success_per_problem": succ_p, "evals_per_problem": evals_p,
    }
    return metrics


def _evaluate_spec_worker(payload):
    """Build and run one pipeline on every problem; return
    ``(quality, runtime, feasible, metrics)``.

    Defined at module level so it (and its arguments) can be sent to a worker
    process.  The problems' ``fitness`` must be picklable when parallel evaluation
    (``n_jobs > 1``) is used -- a module-level function or a :func:`functools.partial`
    of one, not a lambda / local closure.  ``payload`` is
    ``(spec, problems, inner_pop, inner_gen, n_seeds, cfg)``; an infeasible pipeline
    (any run raising) yields ``(-inf, inf, False, {})``.
    """
    import os
    spec, problems, inner_pop, inner_gen, n_seeds, cfg = payload
    a, b = cfg.get("seed_range") or (0, n_seeds)
    t0 = time.perf_counter()
    try:
        per_problem = [[_run_one(spec, prob, 1000 + s, inner_pop, inner_gen, cfg)
                        for s in range(a, b)] for prob in problems]
        m = _aggregate(per_problem, [p["weight"] for p in problems])
        m["runs"] = per_problem                     # raw runs: racing merges them across rungs
        m["wall_time"] = time.perf_counter() - t0
        m["worker"] = os.getpid()
        m["n_seeds"] = b - a
        return m["quality"], m["time"], True, m
    except Exception:
        return float("-inf"), float("inf"), False, {"wall_time": time.perf_counter() - t0,
                                                    "worker": os.getpid()}


def _worker_send(idx, payload, conn):
    """Worker entry: evaluate one pipeline and send ``(idx, result)`` over ``conn``."""
    try:
        _pin_worker_threads()
        conn.send((idx, _evaluate_spec_worker(payload)))
    finally:
        conn.close()


def _parallel_evaluate(payloads, n_jobs, timeout, straggler_factor=None,
                       straggler_min_done=0.5, straggler_floor=1.0):
    """
    Evaluate many pipelines across up to ``n_jobs`` CPUs (one pipeline per CPU).

    Uses one process per pipeline with *bounded concurrency* and a *per-task
    timeout*: a pipeline that exceeds ``timeout`` seconds is terminated and
    reported as infeasible (it is too slow to be useful, and would otherwise
    keep a whole generation waiting on a single CPU).  This keeps all workers
    busy and prevents a slow / hanging pipeline from stalling the search.

    ``straggler_factor`` (adaptive timeout): once at least ``straggler_min_done`` of the
    batch has finished, a task still running after ``straggler_factor`` x the median
    wall-time of the finished feasible ones (and at least ``straggler_floor`` seconds) is
    terminated and reported infeasible.

    Returns a list of ``(quality, runtime, feasible, metrics)`` aligned with ``payloads``.
    """
    import multiprocessing as mp
    from multiprocessing.connection import wait as mp_wait

    methods = mp.get_all_start_methods()
    ctx = mp.get_context("fork" if "fork" in methods else methods[0])
    n = len(payloads)
    results: Dict[int, Tuple[float, float, bool, Dict[str, Any]]] = {}
    running: Dict[int, Tuple[Any, Any, float]] = {}
    next_idx = 0

    def _finish_worker(idx: int, proc, recv_c, res) -> None:
        results[idx] = res
        running.pop(idx, None)
        try:
            recv_c.close()
        except Exception:
            pass
        proc.join(0.1)

    while len(results) < n:
        # Launch new tasks up to the concurrency limit.
        while len(running) < n_jobs and next_idx < n:
            recv_c, send_c = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=_worker_send, args=(next_idx, payloads[next_idx], send_c))
            proc.daemon = True
            proc.start()
            send_c.close()
            running[next_idx] = (proc, recv_c, time.time())
            next_idx += 1

        # Wait for any worker pipe to become ready.
        conns = {rc: idx for idx, (_, rc, _) in running.items()}
        ready = mp_wait(list(conns), timeout=0.05) if conns else []
        for rc in ready:
            idx = conns[rc]
            if idx not in running:
                continue
            proc, _, start = running[idx]
            try:
                _, res = rc.recv()
            except (EOFError, OSError):
                res = (float("-inf"), time.time() - start, False, {})
            _finish_worker(idx, proc, rc, res)

        # Reap workers that exited without writing (e.g. SIGKILL / segfault).
        for idx, (proc, rc, start) in list(running.items()):
            if not proc.is_alive():
                try:
                    _, res = rc.recv() if rc.poll() else (idx, (float("-inf"), time.time() - start, False, {}))
                except (EOFError, OSError):
                    res = (float("-inf"), time.time() - start, False, {})
                _finish_worker(idx, proc, rc, res)

        # Terminate tasks that overran the per-task timeout (fixed and/or adaptive).
        now = time.time()
        limit_adapt = None
        if straggler_factor:
            done = []
            for r in results.values():
                if r[2]:
                    wt = r[3].get("wall_time", r[1]) if (len(r) > 3 and isinstance(r[3], dict)) else r[1]
                    if wt is not None and np.isfinite(wt):
                        done.append(float(wt))
            if len(done) >= max(1, int(straggler_min_done * n)):
                limit_adapt = max(float(straggler_floor), float(straggler_factor) * float(np.median(done)))
        if timeout or limit_adapt is not None:
            limit = min(x for x in (timeout, limit_adapt) if x)
            for idx, (proc, rc, start) in list(running.items()):
                if now - start > limit and idx not in results:
                    proc.terminate()
                    proc.join(0.5)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(0.5)
                    _finish_worker(idx, proc, rc, (float("-inf"), float(limit), False, {}))
    return [results[i] for i in range(n)]


# ---------------------------------------------------------------------------
# Problem specification
# ---------------------------------------------------------------------------

@dataclass
class MetaProblem:
    """The target problem the meta-optimizer tunes pipelines for."""
    fitness: Callable[[np.ndarray], float]
    n_vars: int
    cardinality: np.ndarray
    optimum: Optional[float] = None            # for quality normalization to [0,1]
    name: str = "problem"
    # Optional vectorized objective (m, n) -> (m,) / (m, k): the inner EDAs then evaluate
    # a whole generation per call instead of one individual per call.
    fitness_population: Optional[Callable[[np.ndarray], np.ndarray]] = None
    # Evaluation budget of one inner run on this problem, in unique evaluations
    # (``None`` -> the optimizer's ``budget``; both ``None`` -> generation-capped runs).
    budget: Optional[int] = None
    # Weight of this problem when several problems (cells x instances) are aggregated.
    weight: float = 1.0
    # A run succeeds when ``best >= optimum - success_tol``.
    success_tol: float = 1e-9


# ---------------------------------------------------------------------------
# A pipeline individual (genotype + evaluation)
# ---------------------------------------------------------------------------

@dataclass
class PipelineIndividual:
    spec: PipelineSpec
    quality: float = -np.inf                   # objective value (maximize)
    runtime: float = np.inf                    # seconds (minimize)
    feasible: bool = False
    rank: int = 0
    crowd: float = 0.0
    # All metrics of the last evaluation (quality, time, success, evals, n_evals,
    # duplicate_fraction, per-problem lists); empty for an infeasible pipeline.
    metrics: Dict[str, Any] = field(default_factory=dict)

    def signature(self) -> Tuple:
        s = self.spec
        return (s.seeding, s.selection, s.learner, tuple(s.operators), s.sampler,
                s.replacement, s.local_opt, s.mutation, s.stop, tuple(sorted(s.theta.items())))

    def metric(self, name: str) -> float:
        """Value of metric ``name`` (``quality`` / ``time`` mirror the legacy fields)."""
        if name == "quality":
            return self.quality
        if name == "time":
            return self.runtime
        return float(self.metrics.get(name, float("nan")))

    def costs(self, objectives: Sequence[str]) -> np.ndarray:
        """Objective vector to *minimise* (maximised metrics negated); an infeasible or
        undefined value is ``+inf`` so every feasible pipeline dominates it."""
        if not self.feasible:
            return np.full(len(objectives), np.inf)
        c = np.array([-self.metric(n) if METRICS[n] == "max" else self.metric(n)
                      for n in objectives], dtype=float)
        return np.where(np.isnan(c), np.inf, c)


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class MetaResult:
    pareto_front: List[PipelineIndividual]     # non-dominated pipelines
    evaluated: List[PipelineIndividual]        # every distinct pipeline evaluated
    history: List[Dict[str, Any]] = field(default_factory=list)
    objectives: Tuple[str, ...] = ("quality", "time")

    def best_by(self, metric: str) -> PipelineIndividual:
        """The feasible evaluated pipeline that is best on ``metric``
        (``quality`` / ``success`` / ``evals`` / ``time``)."""
        pool = [i for i in self.evaluated if i.feasible and not np.isnan(i.metric(metric))]
        max_seeds = max((i.metrics.get("n_seeds") or 0 for i in pool), default=0)
        if max_seeds > 0:
            full = [i for i in pool if (i.metrics.get("n_seeds") or 0) == max_seeds]
            if full:
                pool = full
        sign = 1.0 if METRICS[metric] == "max" else -1.0
        return max(pool, key=lambda i: sign * i.metric(metric))

    @property
    def best_quality(self) -> PipelineIndividual:
        return max(self.pareto_front, key=lambda ind: (ind.quality, -ind.runtime))

    @property
    def fastest(self) -> PipelineIndividual:
        return min(self.pareto_front, key=lambda ind: (ind.runtime, -ind.quality))


# ---------------------------------------------------------------------------
# Meta-optimizer
# ---------------------------------------------------------------------------

class PipelineMetaOptimizer:
    """
    NSGA-II search over EDA pipelines (maximize quality, minimize time).
    """

    def __init__(
        self,
        problem: Union[MetaProblem, Sequence[MetaProblem]],
        inner_pop: int = 100,
        inner_gen: int = 15,
        meta_pop: int = 20,
        meta_gens: int = 8,
        n_eval_seeds: int = 1,
        tournament_size: int = 2,
        crossover_prob: float = 0.8,
        mutation_prob: float = 0.4,
        n_jobs: int = 1,
        eval_timeout: Optional[float] = 30.0,
        seed: Optional[int] = None,
        straggler_factor: Optional[float] = None,
        budget: Optional[int] = None,
        objectives: Union[str, Sequence[str]] = "legacy",
        cache_evaluations: Optional[bool] = None,
        stop_at_optimum: Optional[bool] = None,
        vocabulary: str = "base",
        racing: bool = False,
        racing_eta: int = 2,
        log_path: Optional[str] = None,
        resume: bool = False,
        staged: bool = False,
        stage1_frac: float = 0.5,
        stage_margin: float = 0.05,
    ):
        """
        Args:
            problem: The :class:`MetaProblem` to tune pipelines for, or a sequence of
                them (cells x instances); metrics are averaged over problems and seeds
                with the problems' ``weight``.  Each problem may carry its own ``budget``.
            inner_pop, inner_gen: The *fixed inner budget* each pipeline runs at.  With an
                evaluation budget ``inner_gen`` is only a safety cap on the generations.
            meta_pop, meta_gens: Meta-GA population size and number of generations.
            n_eval_seeds: Inner runs averaged per pipeline evaluation.
            tournament_size: Meta-GA tournament size (NSGA-II binary tournament
                by default).
            crossover_prob, mutation_prob: Meta-GA operator probabilities.
            n_jobs: Number of worker processes for *parallel* pipeline evaluation
                (each pipeline runs on its own CPU).  ``1`` evaluates
                sequentially.  With ``n_jobs > 1`` the problem's ``fitness`` must
                be picklable (a module-level function or a ``functools.partial``,
                not a lambda).
            eval_timeout: Per-pipeline wall-time cap in seconds (parallel mode);
                a pipeline exceeding it is terminated and marked infeasible, so a
                slow / hanging pipeline never stalls a whole generation on one
                CPU.  ``None`` disables the cap.
            seed: Random seed for the meta search.
            straggler_factor: Adaptive timeout for ``n_jobs > 1``: terminate a pipeline
                that runs longer than this multiple of the median runtime of the
                already finished ones of the same batch (see ``_parallel_evaluate``).
                ``None`` (default) keeps only the fixed ``eval_timeout``.
            budget: Default evaluation budget of an inner run (unique evaluations, used
                when a problem has no ``budget`` of its own).  ``None`` keeps the legacy
                generation-capped runs.
            objectives: Metrics the NSGA-II optimises: a set name (``"legacy"`` =
                maximise quality / minimise time, ``"success"``, ``"evals_given_success"``,
                ``"success_evals"``) or a tuple of metric names from ``quality``,
                ``success``, ``evals``, ``time``, e.g. ``("quality", "evals", "time")``.
                ``success`` and ``evals`` need every problem to have an ``optimum``.
            cache_evaluations: Memoise repeated solutions inside each inner run so the
                budget counts unique evaluations.  Default: on exactly when a budget is used.
            stop_at_optimum: Stop an inner run once the optimum is reached (needs the
                optimum).  Default: on exactly when a budget is used.
            vocabulary: ``"base"`` (the historical grammar) or ``"extended"`` (adds the
                junction-tree, mixture-of-trees, hBOA-Light, GuidedHC, NoveltyMutation,
                ArchiveLearning, ... terminals of ``pateda.pipelines.vocabulary``).
            racing: Successive halving across seeds: every new pipeline is first run on
                one seed, then the best ``1/racing_eta`` of the batch (NSGA-II rank and
                crowding on ``objectives``) get twice as many, and so on up to
                ``n_eval_seeds``.  Eliminated pipelines keep their partial estimate
                (``metrics["n_seeds"]`` tells how many seeds it rests on).  Needs
                ``n_eval_seeds > 1`` to have an effect.
            log_path: JSON-lines file; every evaluated pipeline (and every racing rung) is
                appended with the pipeline string, its parameters theta, all metrics and
                objectives, wall time, worker (process) id and the evaluation config hash.
            resume: Load the records of ``log_path`` whose config hash equals the current
                evaluation config into the evaluation cache, so a restarted search does not
                re-evaluate pipelines (the persisted signature cache).
            staged: Two-stage search (needs ``optimum``): stage 1 maximises ``success`` for
                ``stage1_frac`` of the meta-generations; stage 2 continues with
                ``objectives`` among the pipelines whose success is within ``stage_margin``
                of the best one found.
        """
        if vocabulary not in ("base", "extended"):
            raise ValueError("vocabulary must be 'base' or 'extended'")
        self.vocabulary = vocabulary
        if vocabulary == "extended":
            from pateda.pipelines.vocabulary import extended_rules
            self.rules = extended_rules()
        else:
            self.rules = None
        self.racing = bool(racing)
        self.racing_eta = max(2, int(racing_eta))
        self.log_path = log_path
        self.staged = bool(staged)
        self.stage1_frac = float(stage1_frac)
        self.stage_margin = float(stage_margin)
        if not (0.0 <= self.stage1_frac <= 1.0):
            raise ValueError("stage1_frac must be in [0, 1]")
        if self.stage_margin < 0.0:
            raise ValueError("stage_margin must be >= 0")
        self.problems: List[MetaProblem] = ([problem] if isinstance(problem, MetaProblem)
                                            else list(problem))
        if not self.problems:
            raise ValueError("at least one MetaProblem is required")
        weights = np.asarray([p.weight for p in self.problems], dtype=float)
        if not (np.all(np.isfinite(weights)) and np.all(weights >= 0.0) and float(weights.sum()) > 0.0):
            raise ValueError("MetaProblem.weight must be finite, non-negative and have positive sum")
        self.problem = self.problems[0]
        self.budget = None if budget is None else int(budget)
        self.objectives = resolve_objectives(objectives)
        if any(m in ("success", "evals") for m in self.objectives) and \
                any(p.optimum is None for p in self.problems):
            raise ValueError("objectives 'success' / 'evals' need MetaProblem.optimum")
        budgeted = self.budget is not None or any(p.budget is not None for p in self.problems)
        self.cache_evaluations = budgeted if cache_evaluations is None else bool(cache_evaluations)
        self.stop_at_optimum = budgeted if stop_at_optimum is None else bool(stop_at_optimum)
        if self.staged and any(p.optimum is None for p in self.problems):
            raise ValueError("staged search needs MetaProblem.optimum")
        self.inner_pop = inner_pop
        self.inner_gen = inner_gen
        self.meta_pop = meta_pop
        self.meta_gens = meta_gens
        self.n_eval_seeds = n_eval_seeds
        self.tournament_size = tournament_size
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.n_jobs = max(1, int(n_jobs))
        self.eval_timeout = eval_timeout
        self.straggler_factor = straggler_factor
        self.rng = np.random.default_rng(seed)
        self._cache: Dict[Tuple, Tuple[float, float, bool, Dict[str, Any]]] = {}
        self._all: Dict[Tuple, PipelineIndividual] = {}   # every distinct pipeline
        self._t0_eval = time.time()
        if resume and log_path:
            self._load_log()

    # -- genotype construction / variation ------------------------------
    def _random_spec(self) -> PipelineSpec:
        return parse_derivation(sample_derivation(self.rng, rules=self.rules))

    def _random_model_block(self):
        terms = sample_derivation(self.rng, start="ModelBlock", rules=self.rules)
        learner, sampler, ops = None, None, []
        for t in terms:
            role = TERMINALS[t].role
            if role == "learner":
                learner = t
            elif role == "sampler":
                sampler = t
            elif role == "modop":
                ops.append(t)
        return learner, ops, sampler

    def _random_slot(self, nonterminal: str, role: str) -> str:
        for t in sample_derivation(self.rng, start=nonterminal, rules=self.rules):
            if TERMINALS[t].role == role:
                return t
        return None                            # e.g. no_local_opt / no_mutation

    def _mutate(self, spec: PipelineSpec) -> PipelineSpec:
        slots = ["selection", "model", "replacement", "local_opt", "mutation"]
        if self.rules and len(self.rules.get("Seeding", [])) > 1:
            slots.append("seeding")
        slot = self.rng.choice(slots)
        if slot == "seeding":
            return replace(spec, seeding=self._random_slot("Seeding", "seeding"))
        if slot == "model":
            learner, ops, sampler = self._random_model_block()
            return replace(spec, learner=learner, operators=ops, sampler=sampler)
        if slot == "selection":
            return replace(spec, selection=self._random_slot("Selection", "selection"))
        if slot == "replacement":
            return replace(spec, replacement=self._random_slot("Replacement", "replacement"))
        if slot == "local_opt":
            return replace(spec, local_opt=self._random_slot("LocalOptOpt", "local_opt"))
        return replace(spec, mutation=self._random_slot("MutationOpt", "mutation"))

    def _crossover(self, a: PipelineSpec, b: PipelineSpec) -> PipelineSpec:
        pick = lambda x, y: x if self.rng.random() < 0.5 else y
        take_model_from_a = self.rng.random() < 0.5
        model_src = a if take_model_from_a else b
        return PipelineSpec(
            seeding=a.seeding if a.seeding == b.seeding else pick(a.seeding, b.seeding),
            selection=pick(a.selection, b.selection),
            learner=model_src.learner,
            operators=list(model_src.operators),
            sampler=model_src.sampler,
            replacement=pick(a.replacement, b.replacement),
            local_opt=pick(a.local_opt, b.local_opt),
            mutation=pick(a.mutation, b.mutation),
            stop=a.stop,
            theta={k: (a.theta.get(k) if (k in a.theta and (k not in b.theta
                                                            or self.rng.random() < 0.5))
                       else b.theta.get(k))
                   for k in sorted(set(a.theta) | set(b.theta))},
        )

    # -- evaluation -----------------------------------------------------
    def _payload(self, spec: PipelineSpec, seed_range: Optional[Tuple[int, int]] = None):
        probs = [dict(fitness=p.fitness, n_vars=p.n_vars, cardinality=p.cardinality,
                      optimum=p.optimum, fitness_population=p.fitness_population,
                      budget=p.budget, weight=p.weight, success_tol=p.success_tol)
                 for p in self.problems]
        cfg = dict(budget=self.budget, cache_evaluations=self.cache_evaluations,
                   stop_at_optimum=self.stop_at_optimum, seed_range=seed_range)
        return (spec, probs, self.inner_pop, self.inner_gen, self.n_eval_seeds, cfg)

    def _evaluate(self, ind: PipelineIndividual) -> None:
        """Evaluate a single pipeline (sequential; used for tests / n_jobs=1)."""
        self._evaluate_many([ind])

    def _config_hash(self) -> str:
        """Hash of everything that changes a pipeline's score: problems, inner budget,
        seeds, evaluation options (not the meta-search settings)."""
        import hashlib, json
        cfg = dict(
            problems=[[p.name, p.n_vars, np.asarray(p.cardinality).tolist(),
                       getattr(p.fitness, "__qualname__",
                               getattr(p.fitness, "__name__", type(p.fitness).__name__)),
                       p.optimum, p.budget, p.weight, p.success_tol]
                      for p in self.problems],
            inner_pop=self.inner_pop, inner_gen=self.inner_gen, seeds=self.n_eval_seeds,
            budget=self.budget, cache=self.cache_evaluations, stop=self.stop_at_optimum)
        return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]

    def _log(self, ind: PipelineIndividual, rung: int) -> None:
        if not self.log_path:
            return
        import json
        m = {k: v for k, v in ind.metrics.items() if k != "runs"}
        rec = {"id": ind.spec.to_string(), "spec": ind.spec.to_dict(), "theta": ind.spec.theta,
               "feasible": bool(ind.feasible), "quality": ind.quality, "runtime": ind.runtime,
               "objectives": {n: ind.metric(n) for n in METRICS},
               "rung": rung, "wall_time": ind.metrics.get("wall_time"),
               "worker": ind.metrics.get("worker"), "n_seeds": ind.metrics.get("n_seeds"),
               "metrics": m, "config": self._config_hash(), "t": time.time()}
        with open(self.log_path, "a") as fh:
            fh.write(json.dumps(rec, default=lambda o: o.item() if hasattr(o, "item") else str(o))
                     + "\n")

    def _load_log(self) -> int:
        """Load the evaluation cache from ``log_path`` (records with the current config)."""
        import json, os
        if not os.path.exists(self.log_path):
            return 0
        cfg, n = self._config_hash(), 0
        best: Dict[Tuple, Tuple[Tuple[int, int], PipelineSpec, tuple]] = {}
        with open(self.log_path) as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    if r.get("config") != cfg:
                        continue
                    spec = PipelineSpec.from_dict(r["spec"])
                    ind = PipelineIndividual(spec)
                    q = float(r["quality"]) if r["quality"] is not None else float("-inf")
                    rt = float(r["runtime"]) if r["runtime"] is not None else float("inf")
                    feas = bool(r["feasible"])
                    metrics = dict(r.get("metrics") or {})
                    rung = int(r.get("rung", -1))
                    n_seeds = int(r.get("n_seeds") or metrics.get("n_seeds") or 0)
                except Exception:
                    continue
                entry = (q, rt, feas, metrics)
                sig = ind.signature()
                key = (rung, n_seeds)
                if sig not in best or key >= best[sig][0]:
                    best[sig] = (key, spec, entry)
        for sig, ((_, n_seeds), spec, entry) in best.items():
            # When resuming without racing, ignore feasible partial-seed racing records
            if not self.racing and entry[2] and 0 < n_seeds < self.n_eval_seeds:
                continue
            self._cache[sig] = entry
            ind = PipelineIndividual(spec, quality=entry[0], runtime=entry[1],
                                     feasible=entry[2], metrics=entry[3])
            self._all.setdefault(sig, ind)
            n += 1
        return n

    def _run_payloads(self, payloads):
        if self.n_jobs > 1 and (len(payloads) > 1 or self.eval_timeout is not None):
            return _parallel_evaluate(payloads, self.n_jobs, self.eval_timeout,
                                      straggler_factor=self.straggler_factor)
        return [_evaluate_spec_worker(pl) for pl in payloads]

    @staticmethod
    def _unpack(res):
        q, t, feas = res[:3]
        return q, t, feas, (res[3] if len(res) > 3 else {})

    def _rung_schedule(self) -> List[int]:
        """Cumulative seed counts of the racing rungs (1, eta, eta^2, ... n_eval_seeds)."""
        if not self.racing or self.n_eval_seeds <= 1:
            return [self.n_eval_seeds]
        rungs, c = [], 1
        while c < self.n_eval_seeds:
            rungs.append(c)
            c *= self.racing_eta
        rungs.append(self.n_eval_seeds)
        return rungs

    def _evaluate_many(self, inds: List[PipelineIndividual]) -> None:
        """Evaluate a batch of pipelines, reusing the cache and running the
        *uncached* ones in parallel (when ``n_jobs > 1``); with ``racing`` the seeds are
        spent by successive halving."""
        todo: Dict[Tuple, List[PipelineIndividual]] = {}
        for ind in inds:
            sig = ind.signature()
            if sig in self._cache:
                ind.quality, ind.runtime, ind.feasible, ind.metrics = self._cache[sig]
                self._all.setdefault(sig, ind)
            else:
                self._all.setdefault(sig, ind)   # register this distinct pipeline
                todo.setdefault(sig, []).append(ind)
        if not todo:
            return
        reps = [group[0] for group in todo.values()]          # one evaluation per distinct pipeline
        rungs = self._rung_schedule()
        alive, done = list(reps), 0
        runs = {id(i): [[] for _ in self.problems] for i in reps}
        for r, cum in enumerate(rungs):
            results = self._run_payloads([self._payload(i.spec, (done, cum)) for i in alive])
            nxt = []
            for ind, res in zip(alive, results):
                q, t, feas, m = self._unpack(res)
                if not feas:
                    fail_m = dict(m)
                    fail_m["wall_time"] = (fail_m.get("wall_time") or 0.0) + ind.metrics.get("wall_time", 0.0)
                    fail_m["n_seeds"] = cum
                    ind.quality, ind.runtime, ind.feasible, ind.metrics = q, t, False, fail_m
                    self._log(ind, r)
                    continue
                if "runs" in m:
                    for acc, new in zip(runs[id(ind)], m["runs"]):
                        acc.extend(new)
                    agg = _aggregate(runs[id(ind)], [p.weight for p in self.problems])
                    agg.update(runs=runs[id(ind)],
                               wall_time=m.get("wall_time", 0.0) + ind.metrics.get("wall_time", 0.0),
                               worker=m.get("worker"), n_seeds=cum)
                    ind.quality, ind.runtime, ind.feasible, ind.metrics = agg["quality"], agg["time"], True, agg
                else:
                    out_m = dict(m)
                    out_m.setdefault("n_seeds", cum)
                    ind.quality, ind.runtime, ind.feasible, ind.metrics = q, t, True, out_m
                self._log(ind, r)
                nxt.append(ind)
            done, alive = cum, nxt
            if r < len(rungs) - 1 and len(alive) > 1:
                keep = max(1, -(-len(alive) // self.racing_eta))
                alive = self._best_of(alive, keep)
            if not alive:
                break
        for sig, group in todo.items():
            lead = group[0]
            self._cache[sig] = (lead.quality, lead.runtime, lead.feasible, lead.metrics)
            for ind in group[1:]:
                ind.quality, ind.runtime, ind.feasible, ind.metrics = self._cache[sig]

    def _best_of(self, pop: List[PipelineIndividual], k: int) -> List[PipelineIndividual]:
        """The ``k`` best of ``pop`` by NSGA-II rank, then crowding distance."""
        fronts = self._non_dominated_sort(pop)
        out: List[PipelineIndividual] = []
        for fr in fronts:
            self._crowding(pop, fr)
            fr = sorted(fr, key=lambda i: pop[i].crowd, reverse=True)
            out.extend(pop[i] for i in fr)
            if len(out) >= k:
                break
        return out[:k]

    def theta_objective(self, spec: PipelineSpec, metric: Optional[str] = None
                        ) -> Callable[[Union[PipelineSpec, Dict[str, Any]]], float]:
        """An objective ``theta_or_spec -> score`` (to *maximise*) over the parameters of
        ``spec``, evaluated with this optimizer's protocol and cache: the continuous
        refinement of a pipeline found by the structure search (see
        :meth:`BayesianAutoConfigurator.from_pipeline_spec`).  ``metric`` defaults to the
        first objective; a metric that is minimised (``evals``, ``time``) is negated."""
        metric = metric or self.objectives[0]
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}; metrics: {sorted(METRICS)}")
        if metric in ("success", "evals") and any(p.optimum is None for p in self.problems):
            raise ValueError(f"metric {metric!r} needs MetaProblem.optimum")
        sign = 1.0 if METRICS[metric] == "max" else -1.0

        def objective(theta_or_spec: Union[PipelineSpec, Dict[str, Any]]) -> float:
            cand_spec = (theta_or_spec if isinstance(theta_or_spec, PipelineSpec)
                         else spec.with_theta(**theta_or_spec))
            ind = PipelineIndividual(cand_spec)
            self._evaluate_many([ind])
            v = ind.metric(metric)
            if not ind.feasible or not np.isfinite(v):
                return -1e9                         # finite floor: the GP stays well-defined
            return sign * float(v)
        return objective

    # -- NSGA-II machinery ---------------------------------------------
    def _dominates(self, a: PipelineIndividual, b: PipelineIndividual) -> bool:
        """``a`` dominates ``b``: no worse on every objective, better on one
        (objectives: ``self.objectives``; infeasible pipelines are dominated)."""
        if a.feasible != b.feasible:
            return a.feasible
        if not a.feasible:
            return False
        if self.racing and self.n_eval_seeds > 1:
            sa = a.metrics.get("n_seeds", self.n_eval_seeds)
            sb = b.metrics.get("n_seeds", self.n_eval_seeds)
            a_full = sa >= self.n_eval_seeds
            b_full = sb >= self.n_eval_seeds
            if a_full != b_full:
                return a_full
        ca, cb = a.costs(self.objectives), b.costs(self.objectives)
        return bool(np.all(ca <= cb) and np.any(ca < cb))

    def _non_dominated_sort(self, pop: List[PipelineIndividual]) -> List[List[int]]:
        n = len(pop)
        dominated: List[List[int]] = [[] for _ in range(n)]
        n_dom = [0] * n
        fronts: List[List[int]] = [[]]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if self._dominates(pop[i], pop[j]):
                    dominated[i].append(j)
                elif self._dominates(pop[j], pop[i]):
                    n_dom[i] += 1
            if n_dom[i] == 0:
                pop[i].rank = 0
                fronts[0].append(i)
        f = 0
        while fronts[f]:
            nxt = []
            for i in fronts[f]:
                for j in dominated[i]:
                    n_dom[j] -= 1
                    if n_dom[j] == 0:
                        pop[j].rank = f + 1
                        nxt.append(j)
            f += 1
            fronts.append(nxt)
        return [fr for fr in fronts if fr]

    def _crowding(self, pop: List[PipelineIndividual], front: List[int]) -> None:
        """NSGA-II crowding distance of ``front`` over ``self.objectives``."""
        if not front:
            return
        for i in front:
            pop[i].crowd = 0.0
        costs = np.array([pop[i].costs(self.objectives) for i in front], dtype=float)
        for m in range(costs.shape[1]):
            vals = costs[:, m]
            finite_idx = [k for k in range(len(front)) if np.isfinite(vals[k])]
            if len(finite_idx) < 2:
                continue
            order = sorted(finite_idx, key=lambda k: vals[k])
            span = float(vals[order[-1]] - vals[order[0]])
            if span <= 0.0:
                continue
            pop[front[order[0]]].crowd = np.inf
            pop[front[order[-1]]].crowd = np.inf
            for k in range(1, len(order) - 1):
                prev_v, next_v = vals[order[k - 1]], vals[order[k + 1]]
                pop[front[order[k]]].crowd += abs(next_v - prev_v) / span

    def _tournament(self, pop: List[PipelineIndividual]) -> PipelineIndividual:
        idx = self.rng.integers(0, len(pop), size=self.tournament_size)
        best = pop[idx[0]]
        for k in idx[1:]:
            c = pop[k]
            if (c.rank < best.rank) or (c.rank == best.rank and c.crowd > best.crowd):
                best = c
        return best

    # -- Pareto over all evaluated pipelines ---------------------------
    def _current_pareto(self) -> List[PipelineIndividual]:
        """Feasible non-dominated pipelines over *every* distinct pipeline
        evaluated so far, sorted by increasing runtime."""
        distinct = list(self._all.values())
        fronts = self._non_dominated_sort(distinct)
        for fr in fronts:
            self._crowding(distinct, fr)
        pareto = [distinct[i] for i in (fronts[0] if fronts else [])
                  if distinct[i].feasible]
        pareto.sort(key=lambda ind: ind.runtime)
        return pareto

    def _progress(self, gen, t_start) -> Dict[str, Any]:
        pareto = self._current_pareto()
        feasible = [i for i in self._all.values() if i.feasible]
        first = self.objectives[0]
        vals = [i.metric(first) for i in feasible if np.isfinite(i.metric(first))]
        best = (max(vals) if METRICS[first] == "max" else min(vals)) if vals else float("nan")
        return {
            "generation": gen,
            "elapsed": time.time() - t_start,
            "n_evaluated": len(self._all),
            "n_feasible": len(feasible),
            "best_objective": best,
            "pareto_size": len(pareto),
            "pareto_front": pareto,
        }

    # -- main loop ------------------------------------------------------
    def optimize(self, verbose: bool = True, callback: Optional[Callable] = None) -> MetaResult:
        """
        Run the meta-search.

        Args:
            verbose: Print a progress line after each meta-generation.
            callback: Optional ``callback(stats)`` invoked after every generation
                (and the initial one, ``generation = -1``).  ``stats`` is a dict
                with ``generation``, ``elapsed``, ``n_evaluated``, ``n_feasible``,
                ``best_objective``, ``pareto_size`` and ``pareto_front`` (the list
                of non-dominated :class:`PipelineIndividual` s over everything
                evaluated so far) -- handy for live logging or checkpointing.
        """
        t_start = time.time()
        if verbose and self.n_jobs > 1:
            print(f"  evaluating pipelines on up to {self.n_jobs} CPUs in parallel "
                  f"(per-pipeline timeout {self.eval_timeout}s)", flush=True)
        final_objectives = self.objectives
        if self.staged:
            n1 = int(round(self.stage1_frac * self.meta_gens))
            stages = [(("success",), n1), (final_objectives, self.meta_gens - n1)]
        else:
            stages = [(final_objectives, self.meta_gens)]
        self.objectives = stages[0][0]
        try:
            population = [PipelineIndividual(self._random_spec()) for _ in range(self.meta_pop)]
            self._evaluate_many(population)
            fronts = self._non_dominated_sort(population)
            for fr in fronts:
                self._crowding(population, fr)

            history = []
            init_stats = self._progress(-1, t_start)
            if verbose:
                self._print_progress(init_stats, "init")
            if callback:
                callback(init_stats)

            gen = 0
            for si, (objs, n_gens) in enumerate(stages):
                if si > 0:
                    self.objectives = objs
                    if n_gens <= 0:
                        continue
                    population = self._enter_stage2(population)
                for _ in range(n_gens):
                    population = self._generation(population)
                    stats = self._progress(gen, t_start)
                    history.append({k: v for k, v in stats.items() if k != "pareto_front"})
                    if verbose:
                        self._print_progress(stats, f"gen {gen + 1}/{self.meta_gens}")
                    if callback:
                        callback(stats)
                    gen += 1
            pareto = self._current_pareto()
        finally:
            self.objectives = final_objectives
        # Final Pareto front over EVERY distinct pipeline evaluated (feasible ones).
        return MetaResult(pareto_front=pareto, evaluated=list(self._all.values()),
                          history=history, objectives=final_objectives)

    def _generation(self, population: List[PipelineIndividual]) -> List[PipelineIndividual]:
        """One (mu + lambda) NSGA-II generation: grammar-aware variation + survival."""
        offspring = []
        while len(offspring) < self.meta_pop:
            pa, pb = self._tournament(population), self._tournament(population)
            child_spec = (self._crossover(pa.spec, pb.spec)
                          if self.rng.random() < self.crossover_prob
                          else replace(pa.spec, operators=list(pa.spec.operators)))
            if self.rng.random() < self.mutation_prob:
                child_spec = self._mutate(child_spec)
            offspring.append(PipelineIndividual(child_spec))
        self._evaluate_many(offspring)                      # in parallel when enabled

        combined = population + offspring
        fronts = self._non_dominated_sort(combined)
        new_pop: List[PipelineIndividual] = []
        for fr in fronts:
            self._crowding(combined, fr)
            if len(new_pop) + len(fr) <= self.meta_pop:
                new_pop.extend(combined[i] for i in fr)
            else:
                remaining = self.meta_pop - len(new_pop)
                fr_sorted = sorted(fr, key=lambda i: combined[i].crowd, reverse=True)
                new_pop.extend(combined[i] for i in fr_sorted[:remaining])
                break
        fronts = self._non_dominated_sort(new_pop)
        for fr in fronts:
            self._crowding(new_pop, fr)
        return new_pop

    def _enter_stage2(self, population: List[PipelineIndividual]) -> List[PipelineIndividual]:
        """Stage 2 of a staged search: restart the meta-population from the evaluated
        pipelines whose success is within ``stage_margin`` of the best one (padded with
        mutated copies when there are fewer than ``meta_pop``), ranked on the new objectives."""
        pool = [i for i in self._all.values() if i.feasible and np.isfinite(i.metric("success"))]
        if not pool:
            return population
        top = max(i.metric("success") for i in pool)
        near = [i for i in pool if i.metric("success") >= top - self.stage_margin]
        if not near:
            return population
        near = self._best_of(near, self.meta_pop) if len(near) > self.meta_pop else list(near)
        if len(near) < self.meta_pop:
            base_near = list(near)
            padding = []
            for _ in range(self.meta_pop - len(near)):
                src = base_near[int(self.rng.integers(0, len(base_near)))]
                padding.append(PipelineIndividual(self._mutate(replace(
                    src.spec, operators=list(src.spec.operators)))))
            self._evaluate_many(padding)
            near.extend(padding)
        fronts = self._non_dominated_sort(near)
        for fr in fronts:
            self._crowding(near, fr)
        return near

    @staticmethod
    def _print_progress(stats: Dict[str, Any], tag: str) -> None:
        best = stats["best_objective"]
        best_s = f"{best:.3f}" if np.isfinite(best) else "n/a"
        pf = stats["pareto_front"]
        obj_lo = min((i.quality for i in pf), default=float("nan"))
        obj_hi = max((i.quality for i in pf), default=float("nan"))
        t_lo = min((i.runtime for i in pf), default=float("nan"))
        t_hi = max((i.runtime for i in pf), default=float("nan"))
        print(f"  [{tag:>12}] best obj={best_s}  Pareto={stats['pareto_size']:2d} "
              f"(obj {obj_lo:.1f}..{obj_hi:.1f}, time {t_lo:.1f}..{t_hi:.1f}s)  "
              f"feasible={stats['n_feasible']}/{stats['n_evaluated']}  "
              f"elapsed={stats['elapsed']:.0f}s", flush=True)
