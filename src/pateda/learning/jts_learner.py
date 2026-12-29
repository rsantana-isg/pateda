"""Scaffold learner for the JTS family (counted ascent, soft pruning, controls).

``LearnScaffoldJTS`` extends :class:`~pateda.learning.scaffold_variants.LearnScaffoldAdaptive`
through its three extension hooks, without altering its behaviour when no new option is used.

Additions
---------
* ``bridge``: MPC solution / fitness of the previous generation are injected as
  ``mpc_solution`` / ``mpc_fitness`` so the (formerly inert) ``*_mpc_feedback`` and
  ``mpc_probe`` modes work.  ``mpc_feedback`` freezes the scaffold while the MPC fitness
  keeps improving and refreshes it after >=2 stagnant generations; ``mpc_probe`` uses the
  MPC and its fitness as probe baseline.
* Every learner-side evaluation goes through ``eval_fn`` (the EDA's counting wrapper),
  so IOH evaluations never exceed the cap; ``BudgetExhausted`` raised inside ``learn`` is
  caught and the last model is returned.
* ``diag_clean``: ``ascent_budget_frac * pop_size`` evaluations per generation are spent
  on 1-bit steepest ascent of the best selected individuals; the ascended clones replace
  their originals in the sample used for the mutual-information matrix.
* ``min_degree_floor``: each variable keeps at least that many strongest scaffold parents
  even if the G-test rejects them (soft pruning; scaffold edges only, so treewidth holds).
* ``random_scaffold``: control, replaces the association matrix by noise (random k-tree).
* ``order_prior``: diagnostic, adds a bonus to the association of variables closer than
  ``order_prior`` positions (uses benchmark layout; never a candidate method).
"""
from typing import Any, Callable, Optional

import numpy as np

from pateda.learning.scaffold_variants import LearnScaffoldAdaptive
from pateda.sampling.jts_mpc import JTSBridge
from pateda.stop_conditions.max_evaluations import BudgetExhausted


class LearnScaffoldJTS(LearnScaffoldAdaptive):
    def __init__(self, *, bridge: Optional[JTSBridge] = None, pop_size: int = 100,
                 ascent_budget_frac: float = 0.10, min_degree_floor: int = 0,
                 order_prior: int = 0, random_scaffold: bool = False,
                 scaffold_seed: Optional[int] = None, **kw):
        self._eval_fn: Optional[Callable] = None
        self.bridge = bridge
        self.pop_size = int(pop_size)
        self.ascent_budget_frac = float(ascent_budget_frac)
        self.min_degree_floor = int(min_degree_floor)
        self.order_prior = int(order_prior)
        self.random_scaffold = bool(random_scaffold)
        self._scaffold_rng = np.random.default_rng(scaffold_seed)
        self.ascent_evals = 0
        self.ascent_total_evals = 0
        self._ascent_off = False
        kw.setdefault("fitness_func", self._call_eval)
        super().__init__(**kw)

    def _call_eval(self, x):
        if self._eval_fn is None:
            raise RuntimeError("LearnScaffoldJTS: eval_fn is not bound")
        return self._eval_fn(x)

    def bind_eval(self, fn: Callable) -> None:
        self._eval_fn = fn

    # -- hooks ---------------------------------------------------------------
    def _prepare_params(self, generation, params):
        b = self.bridge
        if b is not None and params.get("mpc_solution") is None and b.mpc_solution is not None:
            params = dict(params)
            params["mpc_solution"] = b.mpc_solution
            params["mpc_fitness"] = b.mpc_fitness
        return params

    def _adjust_association(self, mi, sim_matrix, n_samples):
        n = mi.shape[0]
        if self.random_scaffold:
            r = self._scaffold_rng.random((n, n))
            r = (r + r.T) / 2.0
            np.fill_diagonal(r, 0.0)
            return r, (r.copy() if sim_matrix is not None else sim_matrix)
        if self.order_prior > 0:
            idx = np.arange(n)
            band = (np.abs(idx[:, None] - idx[None, :]) <= self.order_prior) & (
                idx[:, None] != idx[None, :])
            bonus = 0.25 * float(np.max(mi))
            mi = np.where(band, mi + bonus, mi)
            if sim_matrix is not None:
                sim_matrix = np.where(band, sim_matrix + 0.25 * float(np.max(sim_matrix)),
                                      sim_matrix)
        return mi, sim_matrix

    def _post_prune(self, adj, mi, candidate_parents, n_eff):
        m = self.min_degree_floor
        if m <= 0:
            return adj
        for v in range(adj.shape[0]):
            have = int(adj[:, v].sum())
            if have >= m:
                continue
            cands = [p for p in candidate_parents[v] if not adj[p, v]]
            cands.sort(key=lambda p: -mi[p, v])
            for p in cands[: m - have]:
                adj[p, v] = 1
        return adj

    def _diagnostic_local_search(self, population, n_clones: int = 5):
        if self._ascent_off or self._eval_fn is None or self.ascent_budget_frac <= 0:
            return population
        N, n = population.shape
        c = max(1, int(round(self.ascent_budget_frac * self.pop_size / (n + 1))))
        c = min(c, N)
        out = population.copy()
        for i in range(c):
            sol = out[i].copy()
            known = self._eval_cache.get(tuple(population[i]))
            if known is None:
                known = float(self._call_eval(sol))
                self.ascent_evals += 1
            cur = float(known)
            for bit in range(n):
                sol[bit] = 1 - sol[bit]
                f = float(self._call_eval(sol))
                self.ascent_evals += 1
                if f > cur:
                    cur = f
                else:
                    sol[bit] = 1 - sol[bit]
            out[i] = sol
        return out

    # -- learn ---------------------------------------------------------------
    def learn(self, generation, n_vars, cardinality, population, fitness, **params):
        prev = self._last_structure
        before = self.ascent_evals
        try:
            model = super().learn(generation, n_vars, cardinality, population, fitness,
                                  **params)
        except BudgetExhausted:
            if self._last_model is not None:
                self.ascent_total_evals += self.ascent_evals - before
                if self.bridge is not None:
                    self.bridge.model_ref = self._last_model
                    if population is not None:
                        self.bridge.sel_pop = np.asarray(population).copy()
                return self._last_model
            self._ascent_off = True
            self.probe_tracker = None
            model = super().learn(generation, n_vars, cardinality, population, fitness,
                                  **params)
        self.ascent_total_evals += self.ascent_evals - before
        if self.bridge is not None:
            self.bridge.model_ref = model
            if population is not None:
                self.bridge.sel_pop = np.asarray(population).copy()
            adj = self._last_structure
            rec = {"gen": generation, "reused": adj is prev, "ascent_evals": self.ascent_evals - before}
            if adj is not None:
                ii, jj = np.nonzero(adj)
                d = np.abs(ii - jj)
                rec["n_edges"] = int(len(ii))
                rec["band2"] = float(np.mean(d <= 2)) if len(d) else None
                rec["band8"] = float(np.mean(d <= 8)) if len(d) else None
            self.bridge.learn_trace.append(rec)
        self.ascent_evals = 0
        return model
