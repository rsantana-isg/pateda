"""Replacement wrappers for the JTS family.

``BridgeReplacement`` delegates to an inner replacement and, with no extra
evaluation, publishes to the shared :class:`~pateda.sampling.jts_mpc.JTSBridge`
(a) the fitness of the MPC row (row 0 of the offspring), (b) stagnation counters
used by the k / rho schedules and the learner, (c) a per-generation trace
(acceptance rate of MPC / partial / full rows, best, mean).

``HybridReplacement`` handles hybrid offspring: ``por`` pairs every row with its
parent; ``trunc`` pairs non-full rows with their parent (POR) and sends the full
rows to a truncation of ``population U full rows``.
"""
from typing import Any, Optional, Tuple

import numpy as np

from pateda.core.components import ReplacementMethod
from pateda.local_optimization.model_bhc import ModelBHC, allocate_budget, bn_log_prob
from pateda.replacement.niching import ParentOffspringReplacement, _scalar
from pateda.sampling.jts_mpc import JTSBridge


class HybridReplacement(ReplacementMethod):
    def __init__(self, bridge: JTSBridge, mode: str = "por", window_size: int = 1,
                 allow_equal: bool = False):
        if mode not in ("por", "trunc"):
            raise ValueError(f"unknown hybrid replacement {mode!r}")
        self.bridge = bridge
        self.mode = mode
        self.por = ParentOffspringReplacement(window_size=window_size, allow_equal=allow_equal)

    def replace(self, old_pop, old_fitness, new_pop, new_fitness, rng=None, **params):
        if self.mode == "por" or self.bridge.full_idx is None or len(self.bridge.full_idx) == 0:
            return self.por.replace(old_pop, old_fitness, new_pop, new_fitness,
                                    rng=rng, **params)
        n = old_pop.shape[0]
        full = np.asarray(self.bridge.full_idx, dtype=int)
        full = full[full < new_pop.shape[0]]
        part = np.setdiff1d(np.arange(min(n, new_pop.shape[0])), full)
        pop = old_pop.copy()
        fit = old_fitness.copy()
        s_old = _scalar(fit)
        s_new = _scalar(new_fitness)
        allow_eq = bool(params.get("allow_equal", self.por.allow_equal))
        better = part[s_new[part] >= s_old[part]] if allow_eq else part[s_new[part] > s_old[part]]
        pop[better] = new_pop[better]
        fit[better] = new_fitness[better]
        union_pop = np.vstack([pop, new_pop[full]])
        union_fit = np.vstack([np.asarray(fit).reshape(n, -1),
                               np.asarray(new_fitness).reshape(new_pop.shape[0], -1)[full]])
        s_union = _scalar(union_fit)
        keep = np.argsort(-s_union, kind="stable")[:n]
        return union_pop[keep], union_fit[keep].reshape(old_fitness.shape)


class BHCReplacement(ReplacementMethod):
    """Restricted-tournament replacement combined with model-informed blocked hill climbing.

    Each generation ``m`` offspring are sampled (and evaluated by the EDA) and the remaining
    ``pop - m`` evaluations of the generation are spent by :class:`ModelBHC`, so that one
    generation costs exactly ``pop`` evaluations as in the other JTS variants.

    * ``method='A'``: the budget is shared among *all* ``m`` offspring, each is hill-climbed,
      and then the inner replacement (RTR) merges them into the population.
    * ``method='B'``: the inner replacement runs first; the budget is shared among the
      offspring that *entered* the population and these are hill-climbed in place.  If no
      offspring entered, the budget of that generation is not spent.

    ``share`` is one of ``model_bhc.BUDGET_RULES``.  Fitness, model log-probability and the
    Hamming distance to the MPC (``bridge.mpc_solution``) are computed from the offspring
    that share the budget, with no extra evaluation.  Per-generation statistics go to
    ``bridge.bhc_rec`` (merged into the trace by :class:`BridgeReplacement`).
    """

    def __init__(self, inner: ReplacementMethod, bridge: JTSBridge, cardinality,
                 method: str = "A", share: str = "uni", eval_fn=None,
                 allow_equal: bool = False, clique_selection: str = "uniform",
                 floor: float = 0.0, climber=None, split=None, split_quantile: float = 0.0):
        if method not in ("A", "B"):
            raise ValueError("method must be 'A' or 'B'")
        self.inner = inner
        self.bridge = bridge
        self.card = np.asarray(cardinality, dtype=int)
        self.method = method
        self.share = share
        self.eval_fn = eval_fn
        self.allow_equal = bool(allow_equal)
        self.clique_selection = str(clique_selection)
        self.floor = float(floor)
        # ``climber``: a ModelBHC-like object (e.g. KikuchiBHC for MN-EDA models); default: the Bayesian-network ModelBHC
        self.bhc = climber if climber is not None else ModelBHC(allow_equal=self.allow_equal,
                                                                 clique_selection=self.clique_selection)
        # ``split``: OperatorSplit (adaptive full / partial / BHC split); the replacement then counts, for every operator, the
        # offspring that beat the worst fitness of the previous population (BHC: every evaluated candidate)
        self.split = split
        self.split_quantile = float(split_quantile)      # 0 = the worst fitness of P_{t-1} (the scheme as specified); 0.5 = its median
        self._worst = -np.inf
        self._bhc_eval = 0
        self._bhc_beat = 0

    def _on_eval(self, cand, fc):
        self._bhc_eval += 1
        if fc > self._worst:
            self._bhc_beat += 1

    def bind_eval(self, fn) -> None:
        self.eval_fn = fn

    def _climb_all(self, X, F, budgets, rng):
        """Hill-climb every row of ``X`` (fitness ``F``, shape (k,) or (k,1)) with its budget."""
        X = np.array(X, dtype=int, copy=True)
        F = np.array(F, dtype=float, copy=True)
        used = moves = n_imp = 0
        gain = 0.0
        self.bhc.exhausted = False
        for i in range(X.shape[0]):
            b = int(budgets[i])
            if b <= 0:
                continue
            f0 = float(np.ravel(F[i])[0])
            x, f, u, a = self.bhc.climb(X[i], f0, b, self.eval_fn, rng, on_eval=self._on_eval if self.split is not None else None)
            used += u
            moves += a
            if f > f0:
                n_imp += 1
                gain += f - f0
                X[i] = x
                F[i] = f
            elif self.allow_equal and f == f0 and (x != X[i]).any():
                X[i] = x
            if self.bhc.exhausted:
                break
        return X, F, used, moves, n_imp, gain

    def _budgets(self, X, F, total, rng):
        model = self.bridge.model_ref
        logp = None
        if self.share in ("prob", "iprob", "rd"):
            if hasattr(model, "metadata") and isinstance(model.metadata, dict) and "counting_numbers" in model.metadata:
                from pateda.local_optimization.kikuchi_bhc import kikuchi_log_prob     # Kikuchi approximation (MN-EDA)
                logp = kikuchi_log_prob(model, X, self.card)
            else:
                logp = bn_log_prob(model, X, self.card)
        dist = None
        if self.share in ("hd", "ihd"):
            mpc = self.bridge.mpc_solution
            if mpc is None:
                raise ValueError("budget rules 'hd'/'ihd' need an MPC (mpc != none)")
            dist = (np.asarray(X) != np.asarray(mpc)[None, :]).sum(axis=1)
        return allocate_budget(self.share, total, _scalar(F), logp=logp, dist=dist, rng=rng, floor=self.floor)

    def replace(self, old_pop, old_fitness, new_pop, new_fitness, rng=None, **params):
        if rng is None:
            rng = np.random.default_rng()
        if self.eval_fn is None:
            raise RuntimeError("BHCReplacement: eval_fn is not bound")
        b = self.bridge
        P, m = old_pop.shape[0], new_pop.shape[0]
        total = max(0, P - m)
        if self.split is not None:
            f_old = _scalar(old_fitness)                            # P_{t-1}, before the replacement of this generation
            self._worst = float(np.min(f_old) if self.split_quantile <= 0.0 else np.quantile(f_old, self.split_quantile))
            self._bhc_eval = self._bhc_beat = 0
        if b.model_ref is None:
            raise RuntimeError("BHCReplacement needs bridge.model_ref (use SampleSubsetParents)")
        prep_pop = b.sel_pop if (b.sel_pop is not None and len(b.sel_pop) > 0) else old_pop
        self.bhc.prepare(prep_pop, b.model_ref, self.card)
        rec = {"bhc_budget": int(total), "n_new": int(m)}
        if self.method == "A":
            f_before = _scalar(new_fitness)
            bud = self._budgets(new_pop, new_fitness, total, rng)
            X, F, used, moves, n_imp, gain = self._climb_all(new_pop, new_fitness, bud, rng)
            pop, fit = self.inner.replace(old_pop, old_fitness, X, F.reshape(np.shape(new_fitness)),
                                          rng=rng, **params)
            rec["n_inserted"] = int((pop != old_pop).any(axis=1).sum())
        else:
            pop, fit = self.inner.replace(old_pop, old_fitness, new_pop, new_fitness, rng=rng, **params)
            idx = np.flatnonzero((pop != old_pop).any(axis=1))
            rec["n_inserted"] = int(len(idx))
            rec["bhc_fallback"] = 0
            used = moves = n_imp = 0
            gain = 0.0
            if len(idx) == 0 and total > 0:
                # nobody survived the tournament: hill-climb the best offspring of the generation
                # (inserted in place of the population member it competed with, if it ends up better)
                # so that the generation still spends exactly pop evaluations
                rec["bhc_fallback"] = 1
                bi = int(np.argmax(_scalar(new_fitness)))
                X, F, used, moves, n_imp, gain = self._climb_all(
                    new_pop[bi:bi + 1], np.asarray(new_fitness)[bi:bi + 1], np.array([total]), rng)
                bud = np.array([total])
                if n_imp or (self.allow_equal and moves > 0):
                    pop, fit = self.inner.replace(pop, fit, X, F, rng=rng, **params)
            elif len(idx):
                bud = self._budgets(pop[idx], fit[idx], total, rng)
                X, F, used, moves, n_imp, gain = self._climb_all(pop[idx], fit[idx], bud, rng)
                pop = pop.copy()
                fit = np.array(fit, copy=True)
                pop[idx] = X
                fit[idx] = F.reshape(fit[idx].shape)
            else:
                bud = np.zeros(0, dtype=int)
        rec.update(bhc_used=int(used), bhc_moves=int(moves), bhc_improved=int(n_imp), bhc_gain=float(gain),
                   bhc_max_b=int(bud.max()) if len(bud) else 0, bhc_n=int((bud > 0).sum()))
        if self.split is not None:
            s_new = _scalar(new_fitness)
            full = np.zeros(len(s_new), dtype=bool)
            if b.full_idx is not None and len(b.full_idx):
                fi = np.asarray(b.full_idx, dtype=int)
                full[fi[fi < len(full)]] = True
            full[: min(int(b.n_mpc), len(full))] = True          # the MPC row counts as a full-sampling offspring
            beat = s_new > self._worst
            ns = [int(full.sum()), int((~full).sum()), int(self._bhc_eval)]
            ni = [int((beat & full).sum()), int((beat & ~full).sum()), int(self._bhc_beat)]
            alloc = list(self.split.last_alloc) if self.split.last_alloc else None
            fb = self.split.fallback
            rates = None if self.split.last_rates is None else [float(x) for x in self.split.last_rates]
            self.split.observe(ns, ni)
            rec.update(split_alloc=alloc, split_sampled=ns, split_improved=ni, split_fallback=int(fb), split_rates=rates)
        b.bhc_rec = rec
        return pop, fit


class BridgeReplacement(ReplacementMethod):
    def __init__(self, inner: ReplacementMethod, bridge: JTSBridge,
                 row_aligned: bool = True, tol: float = 1e-12):
        self.inner = inner
        self.bridge = bridge
        self.row_aligned = bool(row_aligned)
        self.tol = float(tol)

    def replace(self, old_pop, old_fitness, new_pop, new_fitness, rng=None, **params):
        b = self.bridge
        s_old = _scalar(old_fitness)
        s_new = _scalar(new_fitness)
        if b.best_so_far is None:
            b.best_so_far = float(np.max(s_old))
        if b.n_mpc > 0 and len(s_new) > 0:
            b.mpc_fitness = float(s_new[0])
        if b.mpc_row is not None and b.mpc_row < len(s_new):
            b.mpc_fitness = float(s_new[b.mpc_row])        # worst-slot MPC rule

        pop, fit = self.inner.replace(old_pop, old_fitness, new_pop, new_fitness,
                                      rng=rng, **params)

        s_out = _scalar(fit)
        best = float(np.max(s_out))
        b.improved = best > b.best_so_far + self.tol
        if b.improved:
            b.best_so_far = best
            b.stagnant = 0
        else:
            b.stagnant += 1
        rec = {"gen": b.generation, "best": best, "mean": float(np.mean(s_out)),
               "k": b.k_used, "rho": b.rho_used, "n_mpc": b.n_mpc,
               "mpc_fit": b.mpc_fitness}
        if self.row_aligned:
            n = min(len(s_old), len(s_new))
            allow_eq = getattr(self.inner, "allow_equal", False) or getattr(
                getattr(self.inner, "por", None), "allow_equal", False
            )
            acc = (s_new[:n] >= s_old[:n]) if allow_eq else (s_new[:n] > s_old[:n])
            kind = np.zeros(n, dtype=int)
            if b.full_idx is not None and len(b.full_idx):
                fi = np.asarray(b.full_idx, dtype=int)
                kind[fi[fi < n]] = 2
            kind[: min(b.n_mpc, n)] = 1
            if b.mpc_row is not None and b.mpc_row < n:
                kind[b.mpc_row] = 1
            for code, name in ((0, "partial"), (1, "mpc"), (2, "full")):
                sel = kind == code
                rec[f"acc_{name}"] = float(acc[sel].mean()) if sel.any() else None
                rec[f"n_{name}"] = int(sel.sum())
        if b.bhc_rec:
            rec.update(b.bhc_rec)
            b.bhc_rec = None
        b.trace.append(rec)
        b.generation += 1
        return pop, fit
