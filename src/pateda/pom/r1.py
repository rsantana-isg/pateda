"""R1-R7 -- the antipodal committee family (see docs/POM_antipodal_model_family.md).

Common skeleton (class :class:`R1`):

* start: ``x`` random, ``z = 1 - x``, then all single flips of both (``2(n+1)`` evaluations);
* every ``cfg.refresh`` evaluations a k-tree model is re-learned from the fitness-weighted archive
  (weighted pairwise MI -> MI k-tree -> tables), stored in a pool whose ``cfg.committee`` best
  members (by out-of-sample rank correlation between probability and fitness) form the committee;
* the archive is ranked by model probability; the rank discrepancy ``pct(prob) - pct(fitness)``
  selects the solutions to mutate (positive: probable but unfit, negative: fit but improbable);
  a mutation sets cliques to their best alternative (``clique_deltas``, exact log-probability
  gain); several cliques are changed at once when no model factor touches two of them, so their
  gains add exactly;
* every refresh the model's most probable configuration (MPC) is evaluated and compared with the
  committee's probability of earlier solutions.

R2..R7 change what the committee is used for (see the document).
"""
from collections import Counter
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as sstats
from scipy.stats import rankdata

from pateda.inference.clique_moves import clique_deltas
from pateda.inference.model_logprob import build_factor_graph
from pateda.inference.model_quality import rank_correlation, rank_discrepancy
from pateda.learning.bounded_bn import build_mi_ktree

from .infotools import pair_mi
from .model import POMModel
from .optimizer import POMOptimizer

CHI2_PRUNE = 6.63          # 1% chi-square(1) threshold on 2*ESS*MI for the pruned (sp) kind
CONFIRMED = 1e3            # strength offset of probe-confirmed edges (never dropped first)


# ---------------------------------------------------------------------------------------
class Member:
    """A stored model with its cached log-probabilities of the archive rows."""

    def __init__(self, model: POMModel, born: int, label: str = ""):
        self.model, self.born, self.label = model, born, label
        self.lp = np.zeros(0)
        self.graph = None

    def scores(self, store) -> np.ndarray:
        if len(self.lp) < store.m:
            new = self.model.logprob_batch(store.X[len(self.lp): store.m].astype(int))
            self.lp = np.concatenate([self.lp, new])
        return self.lp[: store.m]

    def oos_rho(self, store, min_rows: int = 6) -> Optional[float]:
        """Rank correlation of probability and fitness on the rows evaluated after the model was born."""
        if store.m - self.born < min_rows:
            return None
        r = rank_correlation(self.scores(store)[self.born:], store.F[self.born: store.m])
        return None if np.isnan(r) else float(r)

    def clique_graph(self):
        if self.graph is None:
            self.graph = build_factor_graph(self.model.fdm, self.model.card)
        return self.graph


def independent_cliques(model: POMModel, plan: Sequence[Tuple[tuple, np.ndarray, float]], kmax: int):
    """Greedy (by gain) subset of ``plan = [(vars, values, delta)]`` such that no model factor
    touches two chosen cliques: the log-probability gains of such cliques add exactly."""
    fam: Dict[int, set] = {}
    for r, v in enumerate(model.order):
        for u in [v] + list(model.parents[v]):
            fam.setdefault(u, set()).add(r)
    used: set = set()
    out = []
    for vs, vals, d in sorted(plan, key=lambda t: -t[2]):
        touch = set().union(*(fam.get(u, set()) for u in vs))
        if touch & used:
            continue
        used |= touch
        out.append((vs, vals, d))
        if len(out) >= kmax:
            break
    return out


def apply_cliques(x: np.ndarray, cliques) -> np.ndarray:
    y = np.array(x, dtype=int, copy=True)
    for vs, vals, _ in cliques:
        y[list(vs)] = vals
    return y


# ---------------------------------------------------------------------------------------
class R1(POMOptimizer):
    """Base sketch: antipodal start, k-tree refresh, committee bookkeeping, discrepancy
    mutations (both signs, alternating), model MPC at every refresh."""

    N_ROWS = 64           # discrepant solutions examined per step and sign
    KMAX_STACK = 4        # cliques stacked per mutation (R7: 8)

    # -- start ----------------------------------------------------------------------
    def start(self) -> None:
        st, cfg, n = self.store, self.cfg, self.n
        x = self.random_point()
        z = 1 - x
        st.evaluate(x, op="seed", tags="S")
        st.evaluate(z, op="seed", tags="S")
        for base in (x, z):
            for i in self.rng.permutation(n):
                y = base.copy()
                y[i] ^= 1
                st.evaluate(y, op="seed", tags="S")
        self.x0 = x
        self.excluded: set = set(range(st.m))
        self.pool: List[Member] = []
        self.cur: Optional[Member] = None
        self.last_refresh = -10 ** 9
        self.cnt: Counter = Counter()
        self.sign_toggle = 1
        self.rho_hist: List[Tuple[int, Optional[float]]] = []
        self.mpc_log: List[Dict] = []
        self.last_gen: List[Member] = []

    # -- model learning -------------------------------------------------------------
    def archive(self) -> Tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        return self.store.weighted_archive(cfg.weight, cfg.beta, cfg.frac)

    def struct_mask(self, m: int, rows=None) -> np.ndarray:
        """Which of the ``m`` rows (archive indices ``rows``, default ``0..m-1``) may feed the
        structure learner.  The antipodal seed rows (and any later antipodal rows) are pairwise
        perfectly (anti)correlated by construction, so their MI is an artefact: they are excluded
        unless ``cfg.mi_seed``."""
        idx = np.arange(m) if rows is None else np.asarray(rows)
        if self.cfg.mi_seed:
            return np.ones(len(idx), dtype=bool)
        return ~np.isin(idx, np.fromiter(self.excluded, dtype=int, count=len(self.excluded)))

    def edge_ok(self, i: int, j: int) -> bool:
        return True

    def fit_model(self, X: np.ndarray, w: np.ndarray, kind: Optional[str] = None,
                  k: Optional[int] = None, extra_edges=None, rows=None,
                  struct_edges: Optional[Dict[Tuple[int, int], float]] = None) -> POMModel:
        """Fit tables on all rows; structure = ``struct_edges`` if given, else the MI k-tree of the
        rows allowed by :meth:`struct_mask`; probe-confirmed edges are always added."""
        cfg, n = self.cfg, self.n
        kind = cfg.model_kind if kind is None else kind
        k = cfg.ktree_k if k is None else k
        edges: Dict[Tuple[int, int], float] = {}
        if struct_edges is not None:
            edges.update(struct_edges)
        else:
            keep = self.struct_mask(len(X), rows)
            Xs, ws = X[keep], w[keep]
            if k > 0 and len(Xs) >= self.min_struct_rows():
                mi = pair_mi(Xs, ws)
                kt, _, _ = build_mi_ktree(mi, min(k, n - 1))
                ess = float(ws.sum() ** 2 / max((ws ** 2).sum(), 1e-300))
                for i in range(n):
                    for j in range(i + 1, n):
                        if kt[i, j] and self.edge_ok(i, j):
                            if kind == "sp" and 2.0 * ess * mi[i, j] < CHI2_PRUNE:
                                continue
                            edges[(i, j)] = float(mi[i, j])
        for i, j, s in (self.store.edges() if extra_edges is None else extra_edges):
            edges[(min(i, j), max(i, j))] = CONFIRMED + float(s)
        return POMModel.fit(n, [(i, j, s) for (i, j), s in edges.items()], X, w,
                            cfg.max_parents, cfg.alpha)

    def min_struct_rows(self) -> int:
        return 2 * self.n

    def build_members(self) -> List[Member]:
        X, w = self.archive()
        return [Member(self.fit_model(X, w), self.store.m, "full")]

    def refresh(self) -> None:
        st = self.store
        gen = self.build_members()
        for mem in gen:
            mem.scores(st)
        self.last_gen = gen
        self.cur = gen[0]
        self.pool.extend(gen)
        cap = 4 * self.cfg.committee + len(gen)
        if len(self.pool) > cap:
            keep = set(id(m) for m in gen)
            ranked = sorted((m for m in self.pool if id(m) not in keep), key=self._member_key, reverse=True)
            survivors = set(id(m) for m in ranked[: cap - len(gen)]) | keep
            self.pool = [m for m in self.pool if id(m) in survivors]
        self.last_refresh = st.m
        rhos = [m.oos_rho(st) for m in self.committee()]
        rhos = [r for r in rhos if r is not None]
        self.rho_hist.append((st.m, float(np.mean(rhos)) if rhos else None))
        self.cnt["refresh"] += 1

    def _member_key(self, mem: Member) -> float:
        r = mem.oos_rho(self.store)
        return 0.0 if r is None else r

    def committee(self) -> List[Member]:
        ranked = sorted(self.pool, key=self._member_key, reverse=True)
        top = ranked[: self.cfg.committee]
        if self.cur is not None and self.cur not in top:
            top = top[:-1] + [self.cur] if len(top) >= self.cfg.committee else top + [self.cur]
        return top

    def committee_rho(self) -> float:
        r = [self.rho_hist[-1][1]] if self.rho_hist and self.rho_hist[-1][1] is not None else []
        return float(r[0]) if r else 0.0

    # -- committee predictions -------------------------------------------------------
    def predict(self, Xc: np.ndarray, members: Optional[List[Member]] = None):
        """Committee mean/std of the percentile of each candidate's log-probability within the
        member's own archive scores, and the mean log-probability."""
        st = self.store
        members = self.committee() if members is None else members
        pcts, lps = [], []
        for mem in members:
            a = np.sort(mem.scores(st))
            lp = mem.model.logprob_batch(Xc)
            r = (np.searchsorted(a, lp, "left") + np.searchsorted(a, lp, "right")) / 2.0
            pcts.append(r / max(len(a), 1))
            lps.append(lp)
        P, L = np.array(pcts), np.array(lps)
        return P.mean(axis=0), P.std(axis=0), L.mean(axis=0)

    def archive_scores(self) -> np.ndarray:
        return self.cur.scores(self.store)

    # -- mutations -------------------------------------------------------------------
    def clique_ok(self, mem: Member, vs: tuple) -> bool:
        return True

    def plan_rows(self, mem: Member, rows: np.ndarray):
        """``clique_deltas`` of the given archive rows -> per row the list of positive-gain
        ``(vars, values, delta)`` moves."""
        st = self.store
        X = st.X[rows].astype(int)
        cd = clique_deltas(mem.model.fdm, X, mem.model.card, scope="all", selection="delta",
                           graph=mem.clique_graph())
        plans = []
        for r in range(len(rows)):
            pl = []
            for c, vs in enumerate(cd.variables):
                d = cd.delta[r, c]
                if np.isfinite(d) and d > 1e-9 and self.clique_ok(mem, vs):
                    pl.append((vs, np.array(cd.best[c][r], dtype=int).reshape(-1), float(d)))
            plans.append(pl)
        return plans

    def source_rows(self, scores: np.ndarray) -> List[Tuple[int, int]]:
        """Archive rows with the largest rank discrepancy, as ``(row, sign)`` alternating signs
        (``+1``: probable but unfit; ``-1``: fit but improbable)."""
        st = self.store
        d = rank_discrepancy(scores, st.F[: st.m])
        jit = 0.02 * self.rng.random(len(d))
        pos = [(int(r), 1) for r in np.argsort(-(d + jit)) if d[r] > 0][: self.N_ROWS]
        neg = [(int(r), -1) for r in np.argsort(d - jit) if d[r] < 0][: self.N_ROWS]
        a, b = (pos, neg) if self.sign_toggle > 0 else (neg, pos)
        out: List[Tuple[int, int]] = []
        for i in range(max(len(a), len(b))):
            if i < len(a):
                out.append(a[i])
            if i < len(b):
                out.append(b[i])
        return out

    def mutants(self, mem: Member, plans, row: int, plan, kmax: int, singles: int = 0):
        """Unseen mutants of one source: the stacked independent set, then single cliques."""
        st = self.store
        x = st.X[row].astype(int)
        out = []
        ind = independent_cliques(mem.model, plan, kmax)
        cands = []
        if ind:
            cands.append(ind)
        for sub in range(len(ind) - 1, 1, -1):
            cands.append(ind[:sub])
        for c in sorted(plan, key=lambda t: -t[2])[: singles if singles else 6]:
            cands.append([c])
        seen = set()
        for cl in cands:
            y = apply_cliques(x, cl)
            k = y.astype(np.int8).tobytes()
            if k in seen or st.contains(y):
                continue
            seen.add(k)
            out.append((y, cl))
        return out

    def eval_mutant(self, y: np.ndarray, row: int, sign: int, ncl: int) -> float:
        st = self.store
        fsrc = float(st.F[row])
        f = st.evaluate(y, op="mut+" if sign > 0 else "mut-", tags="P", pred=self.cur.model.logprob(y))
        key = "hi" if sign > 0 else "lo"
        self.cnt["mut_" + key] += 1
        self.cnt["cliques"] += ncl
        if f > fsrc:
            self.cnt["mut_" + key + "_imp"] += 1
        return f

    def propose(self) -> bool:
        """One mutation evaluation; returns False when nothing unseen was found."""
        mem = self.cur
        scores = self.archive_scores()
        order = self.source_rows(scores)
        if not order:
            return False
        rows = np.array([r for r, _ in order])
        plans = self.plan_rows(mem, rows)
        kmax = self.KMAX_STACK
        for (row, sign), plan in zip(order, plans):
            if not plan:
                continue
            cands = self.mutants(mem, plans, row, plan, kmax)
            if cands:
                y, cl = cands[0]
                self.eval_mutant(y, row, sign, len(cl))
                self.sign_toggle = -sign
                return True
        return False

    def fallback(self) -> None:
        st = self.store
        mem = self.cur
        y = None
        for c in mem.model.sample(self.rng, 8):
            if not st.contains(c):
                y = np.asarray(c, dtype=int)
                break
        if y is None:
            y = self.random_unseen_flip(st.incumbent)
        if y is None:
            y = self.fresh_random()
        st.evaluate(y, op="fallback", tags="P", pred=mem.model.logprob(y))
        self.cnt["fallback"] += 1

    # -- MPC -------------------------------------------------------------------------
    def mpc_candidate(self, mem: Member) -> Optional[np.ndarray]:
        st = self.store
        try:
            x = mem.model.mpc()
        except Exception:
            return None
        if not st.contains(x):
            return x
        try:
            for c in mem.model.kmpc(4):
                if not st.contains(c):
                    return np.asarray(c, dtype=int)
        except Exception:
            pass
        return None

    def mpc_step(self) -> None:
        st = self.store
        x = self.mpc_candidate(self.cur)
        if x is None:
            self.cnt["mpc_none"] += 1
            return
        self.eval_mpc(x)

    def eval_mpc(self, x: np.ndarray) -> float:
        st = self.store
        prev = st.best_f
        pct, sd, lp = self.predict(x.reshape(1, -1))
        inc_pct = self.predict(st.incumbent.reshape(1, -1))[0][0]
        f = st.evaluate(x, op="mpc", tags="M", pred=self.cur.model.logprob(x))
        self.cnt["mpc_eval"] += 1
        if f > prev:
            self.cnt["mpc_imp"] += 1
        self.mpc_log.append({"m": st.m, "f": f, "prev_best": prev, "pct": float(pct[0]),
                             "sd": float(sd[0]), "inc_pct": float(inc_pct)})
        return f

    # -- loop ------------------------------------------------------------------------
    def step(self) -> None:
        st = self.store
        if self.cur is None or st.m - self.last_refresh >= self.cfg.refresh:
            self.refresh()
            self.post_refresh()
            self.mpc_step()
            return
        before = st.m
        ok = self.propose()
        if not ok and st.m == before:
            self.fallback()

    def post_refresh(self) -> None:
        pass

    def model_edge_quality(self) -> Dict:
        true = self.problem.true_edges
        if self.cur is None or not true:
            return {}
        m = self.cur.model
        found = {(min(v, p), max(v, p)) for v in range(self.n) for p in m.parents[v]}
        tp = len(found & true)
        return {"model_edges": len(found), "model_edge_recall": tp / len(true),
                "model_edge_precision": (tp / len(found)) if found else 0.0}

    def extra(self) -> Dict:
        c = self.cnt
        rhos = [r for _, r in self.rho_hist if r is not None]
        return {**self.model_edge_quality(),"refreshes": c["refresh"], "mpc_evals": c["mpc_eval"], "mpc_improved": c["mpc_imp"],
                "mpc_skipped": c["mpc_skip"] + c["mpc_none"], "mut_hi": c["mut_hi"],
                "mut_hi_imp": c["mut_hi_imp"], "mut_lo": c["mut_lo"], "mut_lo_imp": c["mut_lo_imp"],
                "fallbacks": c["fallback"], "screened": c["screened"],
                "committee_rho": float(np.mean(rhos[-5:])) if rhos else None,
                "pool_size": len(self.pool), "probe_evals": c["probe_evals"],
                "group_evals": c["group_evals"], "group_gain": c["group_gain"],
                "block_evals": c["block_evals"], "blocks_done": c["blocks_done"],
                "disc_blocks": c["disc_blocks"], "disc_edges": c["disc_edges"],
                "accepted_edges": c["accepted_edges"], "anti_evals": c["anti_evals"],
                "anti_triggers": c["anti_trig"]}


# ---------------------------------------------------------------------------------------
class R2(R1):
    """Committee-screened pool: many candidate mutants (stacked/single cliques of the most
    discrepant and the best solutions, model samples) are scored by the committee's predicted
    fitness percentile; only the argmax is evaluated."""

    def lam(self) -> float:
        return 0.0

    def pool_candidates(self):
        st, cfg = self.store, self.cfg
        mem = self.cur
        scores = self.archive_scores()
        order = self.source_rows(scores)
        top = [(int(r), 0) for r in np.argsort(-st.F[: st.m])[:5]]
        order = order[: cfg.n_pool // 2] + top
        rows = np.array([r for r, _ in order])
        plans = self.plan_rows(mem, rows)
        kmax = self.KMAX_STACK
        cands, meta, seen = [], [], set()
        for (row, sign), plan in zip(order, plans):
            if not plan:
                continue
            for y, cl in self.mutants(mem, plans, row, plan, kmax, singles=3):
                k = y.astype(np.int8).tobytes()
                if k not in seen:
                    seen.add(k)
                    cands.append(y)
                    meta.append((row, sign, len(cl)))
            if len(cands) >= cfg.n_pool:
                break
        for c in mem.model.sample(self.rng, max(4, cfg.n_pool // 6)):
            k = np.asarray(c, dtype=np.int8).tobytes()
            if k not in seen and not st.contains(c):
                seen.add(k)
                cands.append(np.asarray(c, dtype=int))
                meta.append((-1, 0, 0))
        return cands, meta

    def propose(self) -> bool:
        st = self.store
        cands, meta = self.pool_candidates()
        if not cands:
            return False
        C = np.array(cands)
        pct, sd, _ = self.predict(C)
        acq = pct + self.lam() * sd
        self.cnt["screened"] += len(cands)
        j = int(np.argmax(acq))
        y, (row, sign, ncl) = C[j], meta[j]
        if row >= 0:
            self.eval_mutant(y, row, sign if sign else 1, ncl)
        else:
            st.evaluate(y, op="sample", tags="P", pred=self.cur.model.logprob(y))
        return True


class R3(R2):
    """Query-by-committee: acquisition = predicted percentile + lambda * disagreement, with
    lambda = lam_unc * (1 - committee rho): explore the members' disagreement while the
    committee is inaccurate, exploit its consensus once it ranks well."""

    def lam(self) -> float:
        return self.cfg.lam_unc * 2.0 * (1.0 - float(np.clip(self.committee_rho(), 0.0, 1.0)))


class R4(R1):
    """Committee MPC with contrast gate: the MPCs of the committee members are scored by the
    committee; the consensus MPC is evaluated only if the committee rates it above the
    incumbent (and the best of the recent MPC history), otherwise the evaluation is saved."""

    def mpc_step(self) -> None:
        st = self.store
        cands, seen = [], set()
        for mem in self.committee():
            x = self.mpc_candidate(mem)
            if x is not None:
                k = x.astype(np.int8).tobytes()
                if k not in seen:
                    seen.add(k)
                    cands.append(x)
        if not cands:
            self.cnt["mpc_none"] += 1
            return
        C = np.array(cands)
        pct, sd, _ = self.predict(C)
        inc = self.predict(st.incumbent.reshape(1, -1))[0][0]
        j = int(np.argmax(pct - sd))
        if pct[j] < inc:
            self.cnt["mpc_skip"] += 1
            return
        self.eval_mpc(C[j])


class R5(R1):
    """Stability-gated mutation: the committee is a bag of bootstrap k-trees; mutations touch
    only cliques whose edges appear in at least ``STAB`` of the bag; at each refresh the most
    unstable (but informative) pair is probed with a square around the incumbent."""

    STAB = 0.5

    def build_members(self) -> List[Member]:
        st = self.store
        X, w = self.archive()
        gen = [Member(self.fit_model(X, w), st.m, "full")]
        B = max(1, self.cfg.committee - 1)
        self.edge_votes: Counter = Counter()
        for _ in range(B):
            idx = np.sort(self.rng.integers(0, len(X), len(X)))
            gen.append(Member(self.fit_model(X[idx], w[idx], rows=idx), st.m, "boot"))
        for mem in gen:
            for v in range(self.n):
                for p in mem.model.parents[v]:
                    self.edge_votes[(min(v, p), max(v, p))] += 1
        self.n_gen = len(gen)
        return gen

    def stability(self, i: int, j: int) -> float:
        return self.edge_votes.get((min(i, j), max(i, j)), 0) / max(self.n_gen, 1)

    def clique_ok(self, mem: Member, vs: tuple) -> bool:
        for v in vs:
            for p in mem.model.parents[v]:
                if self.stability(v, p) < self.STAB:
                    return False
        return True

    def post_refresh(self) -> None:
        st = self.store
        b = st.incumbent
        cand = [((i, j), c / self.n_gen) for (i, j), c in self.edge_votes.items()
                if 0.0 < c / self.n_gen < 0.9]
        cand.sort(key=lambda t: -t[1])
        for (i, j), _ in cand[:12]:
            ps = st.pair_stat(i, j)
            if ps is not None and (ps.n_nonzero > 0 or ps.n_ctx >= self.cfg.maxctx):
                continue
            c = st.unresolved_corners(b, i, j)
            if c == 0 or st.remaining < c + 1:
                continue
            before = st.m
            st.probe_pair(b, i, j, op="probe")
            self.cnt["probe_evals"] += st.m - before
            break


class R6(R1):
    """Correlation-driven model selection: at every refresh the candidate model classes
    (UMDA, 1-tree, pruned/full 2- and 3-trees) are fitted on the older 70% of the archive and
    ranked by the rank correlation between probability and fitness on the newer 30%; the winner
    (simplest within 0.02 of the best) is refitted on the full archive."""

    CLASSES = (("kt", 0), ("kt", 1), ("sp", 2), ("kt", 2), ("sp", 3), ("kt", 3))

    def build_members(self) -> List[Member]:
        st = self.store
        X, w = self.archive()
        m = len(X)
        cut = int(0.7 * m)
        best, best_r = None, -2.0
        scores = {}
        for kind, k in self.CLASSES:
            mod = self.fit_model(X[:cut], w[:cut], kind, k, extra_edges=[])
            lp = mod.logprob_batch(X[cut:])
            r = rank_correlation(lp, st.F[cut:m])
            r = -1.0 if np.isnan(r) else float(r)
            scores[(kind, k)] = r
            if r > best_r + 0.02:
                best, best_r = (kind, k), r
        self.chosen = best
        self.cnt["sel_%s%d" % best] += 1
        return [Member(self.fit_model(X, w, best[0], best[1]), st.m, "%s%d" % best)]

    def extra(self) -> Dict:
        d = super().extra()
        d["classes"] = {k: v for k, v in self.cnt.items() if k.startswith("sel_")}
        return d


class R7(R1):
    """Group-testing mutation: for the most discrepant solution, *all* positive-gain cliques
    that are conditionally independent are applied at once; if the stack does not improve on its
    source it is bisected (halves evaluated, failing halves recursed), and improving parts are
    merged.  Exploits the exact additivity of the model gains to evaluate many cliques per
    evaluation."""

    KMAX_STACK = 8

    def propose(self) -> bool:
        st = self.store
        mem = self.cur
        order = self.source_rows(self.archive_scores())
        if not order:
            return False
        rows = np.array([r for r, _ in order])
        plans = self.plan_rows(mem, rows)
        for (row, sign), plan in zip(order, plans):
            if not plan:
                continue
            ind = independent_cliques(mem.model, plan, self.KMAX_STACK)
            if not ind:
                continue
            x = st.X[row].astype(int)
            if st.contains(apply_cliques(x, ind)) and len(ind) == 1:
                continue
            self.sign_toggle = -sign
            if self.group_test(row, x, ind, sign):
                return True
        return False

    def _ev(self, row: int, y: np.ndarray, ncl: int, sign: int) -> float:
        st = self.store
        if st.contains(y):
            return float(st.get(y))
        before = st.m
        f = self.eval_mutant(y, row, sign, ncl)
        self.cnt["group_evals"] += st.m - before
        return f

    def group_test(self, row: int, x: np.ndarray, plan, sign: int) -> bool:
        st = self.store
        f0 = float(st.F[row])
        queue = [list(plan)]
        good: List[list] = []
        budget = 2 * int(np.ceil(np.log2(max(len(plan), 2)))) + 3
        used = 0
        spent = False
        while queue and used < budget and not st.reached:
            grp = queue.pop(0)
            y = apply_cliques(x, grp)
            fresh = not st.contains(y)
            fy = self._ev(row, y, len(grp), sign)
            spent |= fresh
            used += int(fresh)
            if fy > f0 + 1e-12:
                good.append(grp)
                self.cnt["group_gain"] += int(fresh)
            elif len(grp) > 1:
                h = len(grp) // 2
                queue.extend([grp[:h], grp[h:]])
        if len(good) > 1 and used < budget + 1:
            union = [c for g in good for c in g]
            y = apply_cliques(x, union)
            if not st.contains(y):
                self._ev(row, y, len(union), sign)
                spent = True
        return spent


class R8(R1):
    """Structure -> exact block enumeration (the P7/Q5 exploitation fed by the committee).

    * *discovery*: the candidate edges are the pairs in the committee's graphs, scored by the
      fraction of members that contain them (plus a small weighted-MI term, minus a hub penalty for
      variables with failed probes).  The best untested candidate is probed with the squares
      ``{b, b^i, b^j, b^ij}`` at both baselines (``x`` and its antipode ``z`` of the start, where the two flips are already evaluated, so a square
      costs one evaluation; the two contexts are complementary, which matters for deceptive blocks
      whose interaction vanishes in some contexts): a nonzero interaction makes it a *certain*
      edge, repeated zeros a null pair, which is removed from the model's structure.  Discovery stops
      after ``DROUGHT`` consecutive failed probes (additive problems);
    * *exploitation*: connected components of the certain edges (chunks of <= ``max_block_size``)
      are enumerated completely in the incumbent's context (<= 2^|B|-1 evaluations) in rotation:
      coordinate ascent with exact block optimisation; single flips of the incumbent come last;
    * every fourth step is an R1 mutation; refresh and MPC are as in R1."""

    NULL_CTX = 3
    DROUGHT = 12
    HUB = 0.15

    def start(self) -> None:
        super().start()
        self.step_idx = 0
        self.block_idx = 0
        self.drought = 0
        self.z0 = 1 - self.x0
        self.mi = None
        self.fails: Counter = Counter()

    def pair_status(self, i: int, j: int) -> str:
        ps = self.store.pair_stat(i, j)
        if ps is None:
            return "unknown"
        if ps.n_nonzero > 0:
            return "edge"
        return "null" if ps.n_ctx >= self.NULL_CTX else "unknown"

    def edge_ok(self, i: int, j: int) -> bool:
        return self.pair_status(i, j) != "null"

    def post_refresh(self) -> None:
        X, w = self.archive()
        keep = self.struct_mask(len(X))
        self.mi = pair_mi(X[keep], w[keep]) if keep.sum() >= self.min_struct_rows() else None

    def _cells(self, block: Sequence[int], inc: np.ndarray) -> List[np.ndarray]:
        out = []
        for c in range(1 << len(block)):
            y = inc.copy()
            for b, v in enumerate(block):
                y[v] = (c >> b) & 1
            if not self.store.contains(y):
                out.append(y)
        return out

    def _enumerate(self, cells: List[np.ndarray]) -> None:
        st = self.store
        for y in cells:
            if st.remaining < 1 or st.reached:
                break
            st.evaluate(y, op="block_enum", tags="S", pred=self.cur.model.logprob(y))
            self.cnt["block_evals"] += 1
        self.cnt["blocks_done"] += 1

    def exploit_blocks(self) -> List[List[int]]:
        n = self.n
        adj: List[set] = [set() for _ in range(n)]
        for i, j, _ in self.store.edges():
            adj[i].add(j)
            adj[j].add(i)
        seen = [False] * n
        blocks: List[List[int]] = []
        mbs = int(self.cfg.max_block_size)
        for i in range(n):
            if seen[i] or not adj[i]:
                continue
            comp, queue = [], [i]
            seen[i] = True
            while queue:
                u = queue.pop(0)
                comp.append(u)
                for v in sorted(adj[u]):
                    if not seen[v]:
                        seen[v] = True
                        queue.append(v)
            for s0 in range(0, len(comp), mbs):
                blocks.append(sorted(comp[s0: s0 + mbs]))
        blocks.sort(key=lambda b: -len(b))
        return blocks

    def probe_candidate(self) -> Optional[Tuple[int, int]]:
        st = self.store
        members = self.committee()
        votes: Counter = Counter()
        for mem in members:
            for v in range(self.n):
                for p in mem.model.parents[v]:
                    votes[(min(v, p), max(v, p))] += 1
        mx = float(self.mi.max()) if self.mi is not None and self.mi.max() > 0 else 1.0
        best, best_s = None, -1.0
        for (i, j), c in votes.items():
            if self.pair_status(i, j) != "unknown":
                continue
            cost = sum(st.unresolved_corners(b, i, j) for b in (self.x0, self.z0))
            if cost == 0 or st.remaining < cost:
                continue
            sc = c / len(members) + (0.5 * self.mi[i, j] / mx if self.mi is not None else 0.0) \
                + 1e-3 * self.rng.random() - self.HUB * (self.fails[i] + self.fails[j])
            if sc > best_s:
                best, best_s = (i, j), sc
        return best

    def block_step(self) -> bool:
        st = self.store
        inc = st.incumbent
        blocks = self.exploit_blocks()
        nb = len(blocks)
        for off in range(nb):
            b = (self.block_idx + off) % nb
            cells = self._cells(blocks[b], inc)
            if cells:
                self.block_idx = b + 1
                self._enumerate(cells)
                return True
        if self.drought < self.DROUGHT:
            cand = self.probe_candidate()
            if cand is not None:
                i, j = cand
                e0, m0 = len(st.edges()), st.m
                for base in (self.x0, self.z0):
                    st.probe_pair(base, i, j, op="probe")
                self.cnt["disc_blocks"] += 1
                self.cnt["probe_evals"] += st.m - m0
                found = len(st.edges()) - e0
                self.cnt["disc_edges"] += found
                if found == 0:
                    self.fails[i] += 1
                    self.fails[j] += 1
                self.drought = 0 if found > 0 else self.drought + 1
                return True
        for i in self.rng.permutation(self.n):
            y = inc.copy()
            y[i] ^= 1
            if not st.contains(y):
                self._enumerate([y])
                return True
        return False

    def step(self) -> None:
        st = self.store
        if self.cur is None or st.m - self.last_refresh >= self.cfg.refresh:
            self.refresh()
            self.post_refresh()
            self.mpc_step()
            return
        self.step_idx += 1
        before = st.m
        if self.step_idx % 4 != 3 and self.block_step():
            return
        if not self.propose() and st.m == before:
            self.fallback()


# ---------------------------------------------------------------------------------------
class R9(R1):
    """Hold-out edge acceptance with a bagged committee: an edge enters the model only if adding
    it to the independent (UMDA) model raises the *out-of-sample* rank correlation between
    probability and fitness, consistently over ``SPLITS`` random 70/30 splits of the post-seed
    rows.  Every pair is screened (vectorised; no refit: the log-probability change of adding the
    pair is ``log P(xi,xj) - log P(xi) - log P(xj)``).  The committee is the full model plus bootstrap
    refits on the accepted edge set."""

    SPLITS = 20
    TRAIN = 0.7
    EPS = 0.02      # ~4 sd of the gain on a no-interaction problem (OneMax): 0 false positives there
    VOTE = 1.0

    def edge_gains(self, X: np.ndarray, w: np.ndarray) -> Optional[np.ndarray]:
        """``(SPLITS, n_pairs)`` held-out rho gains of each pair over the independent model."""
        n, m = self.n, len(X)
        rows = np.flatnonzero(self.struct_mask(m))
        if len(rows) < self.min_struct_rows():
            return None
        F = self.store.F[:m]
        iu, ju = np.triu_indices(n, 1)
        a = self.cfg.alpha
        P = len(iu)
        out = np.zeros((self.SPLITS, P))
        for b in range(self.SPLITS):
            perm = self.rng.permutation(rows)
            ntr = max(8, int(self.TRAIN * len(perm)))
            tr, te = perm[:ntr], perm[ntr:]
            if len(te) < 6:
                return None
            wt = w[tr]
            ess = float(wt.sum() ** 2 / max((wt ** 2).sum(), 1e-300))
            wn = wt / wt.sum() * ess
            Xt = X[tr].astype(float)
            n1 = wn @ Xt
            p1 = (n1 + a / 2) / (ess + a)
            n11 = Xt.T @ (wn[:, None] * Xt)
            ni, nj = n1[iu], n1[ju]
            n11p = n11[iu, ju]
            cells = np.stack([ess - ni - nj + n11p, nj - n11p, ni - n11p, n11p])   # c = 2*xi + xj
            logJ = np.log((cells + a / 4) / (ess + a))
            Xe = X[te].astype(int)
            lm = Xe * np.log(p1) + (1 - Xe) * np.log(1 - p1)
            lp0 = lm.sum(axis=1)
            c = 2 * Xe[:, iu] + Xe[:, ju]
            delta = logJ[c, np.arange(P)[None, :]] - lm[:, iu] - lm[:, ju]
            Fe = F[te]
            rF = rankdata(Fe)
            rF = rF - rF.mean()
            def rho(S):
                R = rankdata(S, axis=0)
                R = R - R.mean(axis=0)
                den = np.sqrt((R ** 2).sum(axis=0) * (rF ** 2).sum())
                return (R * (rF[:, None] if R.ndim == 2 else rF)).sum(axis=0) / np.where(den > 0, den, np.inf)
            out[b] = rho(lp0[:, None] + delta) - float(rho(lp0))
        return out

    def accepted_edges(self, X: np.ndarray, w: np.ndarray) -> Dict[Tuple[int, int], float]:
        g = self.edge_gains(X, w)
        if g is None:
            return {}
        n = self.n
        iu, ju = np.triu_indices(n, 1)
        mean = g.mean(axis=0)
        ok = (mean > self.EPS) & ((g > 0).mean(axis=0) >= self.VOTE)
        idx = np.flatnonzero(ok)
        idx = [p for p in idx[np.argsort(-mean[idx])] if self.edge_ok(int(iu[p]), int(ju[p]))][: 2 * n]
        return {(int(iu[p]), int(ju[p])): float(mean[p]) for p in idx}

    def build_members(self) -> List[Member]:
        st = self.store
        X, w = self.archive()
        E = self.accepted_edges(X, w)
        self.cnt["accepted_edges"] = len(E)
        gen = [Member(self.fit_model(X, w, struct_edges=E), st.m, "full")]
        for _ in range(max(1, self.cfg.committee - 1)):
            idx = np.sort(self.rng.integers(0, len(X), len(X)))
            gen.append(Member(self.fit_model(X[idx], w[idx], struct_edges=E, rows=idx), st.m, "boot"))
        return gen


# ---------------------------------------------------------------------------------------
class R10(R1):
    """Re-antipoding: when the committee's out-of-sample rho stays below ``RHO_LOW`` for
    ``PATIENCE`` consecutive refreshes, the incumbent's antipode ``1 - x*`` and ``n/2`` of its
    single flips are evaluated (a partial star), re-balancing the marginals near the incumbent.
    These rows are excluded from the structure learner (they are pairwise complementary
    artefacts, as the seed is) but enter the tables.  At most ``MAX_TRIGGERS`` times, with a
    cooldown of ``COOLDOWN`` refreshes."""

    RHO_LOW = 0.2
    PATIENCE = 3
    MAX_TRIGGERS = 2
    COOLDOWN = 10

    def start(self) -> None:
        super().start()
        self.anti_queue: List[np.ndarray] = []
        self.last_anti = -10 ** 9

    def post_refresh(self) -> None:
        st = self.store
        h = [r for _, r in self.rho_hist[-self.PATIENCE:]]
        low = len(h) == self.PATIENCE and all(r is None or r < self.RHO_LOW for r in h)
        if (low and self.cnt["anti_trig"] < self.MAX_TRIGGERS
                and self.cnt["refresh"] - self.last_anti >= self.COOLDOWN
                and st.remaining > 4 * self.n):
            z = 1 - st.incumbent
            q = [z]
            for i in self.rng.permutation(self.n)[: max(1, self.n // 2)]:
                y = z.copy()
                y[i] ^= 1
                q.append(y)
            self.anti_queue = q
            self.cnt["anti_trig"] += 1
            self.last_anti = self.cnt["refresh"]

    def step(self) -> None:
        st = self.store
        while self.anti_queue:
            y = self.anti_queue.pop(0)
            if not st.contains(y):
                st.evaluate(y, op="anti", tags="S", pred=self.cur.model.logprob(y))
                self.excluded.add(st.m - 1)
                self.cnt["anti_evals"] += 1
                return
        super().step()


# ---------------------------------------------------------------------------------------
class R11(R8, R9):
    """R9's hold-out-accepted structure feeding R8's exact probing and block enumeration: tests
    whether structure quality is what limits R8 (MRO: R8's loop, R9's committee)."""
