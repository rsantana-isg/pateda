"""M1-M10 -- antipodal-start sketches built on sequence-defined Markov-k (MK) models
(see docs/POM_mk_model_family.md).

Common skeleton (class :class:`MKBase`):

* start: the antipodal start of R1 (``x``, ``z = 1 - x`` and all their flips, ``2(n+1)`` evaluations);
* five MK models, ``k = 0..cfg.mk_kmax``.  A *sequence* of the variables defines the structure of
  model ``k``: each variable depends on the ``k`` variables before it in the sequence.  The first
  variable is drawn among those with the highest mutual information with the fitness, each next one
  is the unused variable with the highest MI to the last ``k`` variables of the sequence (the first
  ``k`` variables of every sequence are the prefix of the ``k = 1`` sequence);
* the accuracy of a model is the 3-fold cross-validated rank correlation between the probability it
  assigns to archived solutions and their fitness;
* every ``cfg.refresh`` evaluations the marginals (tables) of all models are refitted on the
  fitness-weighted archive (``refresh``); the sequences are remade (all, or only a segment) on a
  longer schedule that is the main difference between the variants;
* the models are used to propose solutions by (a) the exact most probable configuration (list-
  Viterbi over the sequence, so the top-K configurations are exact too) of all models, of the most
  accurate model or of their weighted vote, and (b) mutation of an elite solution by resampling a
  window of its sequence from the conditionals of a model, the model drawn with a probability that
  follows its accuracy, the improvement it produced over the best solution, or the mean fitness of
  what it generated.
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pateda.inference.model_quality import rank_correlation

from .infotools import fitness_mi, pair_mi
from .model import POMModel
from .r1 import R1, Member


# ---------------------------------------------------------------------------------------
# sequences and MK models
def greedy_extend(seq: Sequence[int], mi: np.ndarray, k: int, rng: np.random.Generator,
                  until: Optional[int] = None) -> List[int]:
    """Extend ``seq`` greedily: the next variable is the unused one with the largest total MI to
    the last ``max(k, 1)`` variables of the sequence (random tie-break)."""
    n = mi.shape[0]
    out = list(seq)
    used = np.zeros(n, dtype=bool)
    used[out] = True
    until = n if until is None else until
    w = max(k, 1)
    while len(out) < until:
        score = mi[out[-w:]].sum(axis=0) + 1e-12 * rng.random(n)
        score[used] = -np.inf
        v = int(np.argmax(score))
        out.append(v)
        used[v] = True
    return out


def build_sequences(mi: np.ndarray, fmi: np.ndarray, kmax: int, rng: np.random.Generator,
                    top: int = 3) -> Dict[int, List[int]]:
    """Sequences of the models ``k = 0..kmax``.  ``k = 0`` reuses the ``k = 1`` sequence (its
    order is irrelevant for a univariate model)."""
    first = int(rng.choice(np.argsort(-fmi)[:top]))
    seq1 = greedy_extend([first], mi, 1, rng)
    seqs = {0: list(seq1), 1: seq1}
    for k in range(2, kmax + 1):
        seqs[k] = greedy_extend(seq1[:k], mi, k, rng)
    return seqs


def random_sequences(n: int, kmax: int, rng: np.random.Generator) -> Dict[int, List[int]]:
    s = [int(v) for v in rng.permutation(n)]
    return {k: list(s) for k in range(kmax + 1)}


def seq_parents(seq: Sequence[int], k: int) -> List[List[int]]:
    """``parents[v]``: the (up to ``k``) variables before ``v`` in ``seq``, sorted."""
    par: List[List[int]] = [[] for _ in seq]
    for pos, v in enumerate(seq):
        par[v] = sorted(seq[max(0, pos - k): pos])
    return par


def fit_mk(n: int, seq: Sequence[int], k: int, X, w, alpha: float = 1.0) -> POMModel:
    return POMModel.from_dag(n, list(seq), seq_parents(seq, k), X, w, alpha)


def top_configs(model: POMModel, k: int, K: int = 4) -> List[Tuple[float, np.ndarray]]:
    """Exact ``K`` most probable configurations of a sequence-defined MK model (list Viterbi:
    state = values of the last ``k`` variables of the sequence)."""
    seq = model.order
    n = model.n
    pos_of = {v: p for p, v in enumerate(seq)}
    layer: Dict[tuple, List[Tuple[float, tuple]]] = {(): [(0.0, ())]}
    for pos, v in enumerate(seq):
        m = min(k, pos)
        pa = model.parents[v]
        offs = [pos_of[u] - (pos - m) for u in pa]
        tab = np.log(np.asarray(model.fdm.parameters[pos]))
        nxt: Dict[tuple, List[Tuple[float, tuple]]] = {}
        for state, lst in layer.items():
            idx = sum(state[o] << j for j, o in enumerate(offs))
            for b in (0, 1):
                ns = (state + (b,))[-min(k, pos + 1):] if k > 0 else ()
                bucket = nxt.setdefault(ns, [])
                for sc, vals in lst:
                    bucket.append((sc + float(tab[idx, b]), vals + (b,)))
        layer = {s: sorted(l, key=lambda t: -t[0])[:K] for s, l in nxt.items()}
    allc = sorted((t for l in layer.values() for t in l), key=lambda t: -t[0])[:K]
    out = []
    for sc, vals in allc:
        x = np.zeros(n, dtype=int)
        x[list(seq)] = vals
        out.append((sc, x))
    return out


def sample_window(model: POMModel, x: np.ndarray, a: int, length: int,
                  rng: np.random.Generator) -> np.ndarray:
    """Resample positions ``a..a+length-1`` of the model's sequence ancestrally from the
    conditionals given the (already updated) earlier variables; the rest of ``x`` is kept."""
    y = np.array(x, dtype=int, copy=True)
    for pos in range(a, min(a + length, model.n)):
        v = model.order[pos]
        pa = model.parents[v]
        idx = sum(int(y[u]) << j for j, u in enumerate(pa))
        p1 = float(np.asarray(model.fdm.parameters[pos])[idx, 1])
        y[v] = int(rng.random() < p1)
    return y


class MKMember(Member):
    def __init__(self, model: POMModel, born: int, k: int, seq: Sequence[int], rho: float):
        super().__init__(model, born, f"mk{k}")
        self.k, self.seq, self.rho = k, list(seq), rho


# ---------------------------------------------------------------------------------------
class MKBase(R1):
    """Skeleton of the family; the subclasses fix the strategy flags below."""

    MPC = "best"          # all | best | vote | none : which model MPCs are evaluated at a refresh
    CHOICE = "imp"        # corr | imp | avg | mpcfit : how the mutating model is drawn
    UPD = "full"          # full | stag | marg | partial : how the sequences are remade
    RESHUF = "greedy"     # greedy (MI-biased shuffle) | random : partial reshuffle of a segment
    GATE = False          # accept a partial reshuffle only if the CV correlation does not drop
    LINEAR = False        # identity sequence (variable index order) instead of MI sequences
    TOP = 3               # first variable among this many highest fitness-MI variables
    WIN_MAX = 4           # maximum window length of the mutation
    EMA = 0.4             # weight of the newest outcome in the model credits
    STAG = 3              # 'stag': refreshes without a new best before the sequences are remade
    FULL_EVERY = 8        # 'partial': refreshes between full remakes
    FOLDS = 3
    KMPC = 4              # configurations per model kept by the exact DP

    # -- start ----------------------------------------------------------------------
    def start(self) -> None:
        super().start()
        n, kmax = self.n, self.cfg.mk_kmax
        self.kset = list(range(kmax + 1))
        self.seqs: Dict[int, List[int]] = {}
        self.ready = False
        self.models: Dict[int, MKMember] = {}
        self.tops: Dict[int, List[Tuple[float, np.ndarray]]] = {}
        self.imp = np.zeros(kmax + 1)
        self.avg = np.full(kmax + 1, 0.5)
        self.mpcfit = np.full(kmax + 1, 0.5)
        self.use = np.zeros(kmax + 1, dtype=int)
        self.refresh_n = 0
        self.stag = 0
        self.last_best = self.store.best_f
        if self.LINEAR:
            self.seqs = {k: list(range(n)) for k in self.kset}
            self.ready = True

    # -- structure --------------------------------------------------------------------
    def min_struct_rows(self) -> int:
        return self.n

    def mi_matrix(self, X, w):
        keep = self.struct_mask(len(X))
        if keep.sum() < self.min_struct_rows():
            return None
        return pair_mi(X[keep], w[keep])

    def remake_structure(self, X, w, F) -> None:
        n, rng = self.n, self.rng
        mi = self.mi_matrix(X, w)
        if mi is None:
            self.seqs = random_sequences(n, self.cfg.mk_kmax, rng)
            self.ready = False
            return
        keep = self.struct_mask(len(X))
        fmi = fitness_mi(X[keep], F[keep])
        self.seqs = build_sequences(mi, fmi, self.cfg.mk_kmax, rng, self.TOP)
        self.ready = True
        self.cnt["remakes"] += 1

    def structure_due(self) -> bool:
        if self.LINEAR:
            return False
        if not self.ready:
            return True
        if self.UPD == "full":
            return (self.refresh_n - 1) % self.cfg.struct_every == 0
        if self.UPD == "stag":
            return self.stag >= self.STAG
        if self.UPD == "partial":
            return self.refresh_n % self.FULL_EVERY == 0
        return False

    def segment(self, dis: List[int], k: int, cap: int) -> Optional[Tuple[int, int]]:
        """Cluster the disagreeing positions (gaps <= k), take the cluster with most members and
        return the half-open segment ``[a, b)`` around it (at least 3 long, at most ``cap``)."""
        if not dis:
            return None
        clusters, cur = [], [dis[0]]
        for p in dis[1:]:
            if p - cur[-1] <= max(k, 1):
                cur.append(p)
            else:
                clusters.append(cur)
                cur = [p]
        clusters.append(cur)
        best = max(clusters, key=len)
        a, b = best[0], best[-1] + 1
        while b - a < 3:
            if a > 0:
                a -= 1
            if b - a < 3 and b < self.n:
                b += 1
            if a == 0 and b == self.n:
                break
        if b - a > cap:
            pos = np.zeros(self.n, dtype=int)
            pos[best] = 1
            starts = range(a, b - cap + 1)
            a = max(starts, key=lambda s: pos[s: s + cap].sum())
            b = a + cap
        return a, b

    def reshuffle(self, seq: List[int], seg: Tuple[int, int], mi: Optional[np.ndarray], k: int) -> List[int]:
        """Reorder the variables of ``seq[a:b]``; the rest of the sequence is untouched."""
        a, b = seg
        rest = list(seq[a:b])
        if self.RESHUF == "random" or mi is None:
            perm = self.rng.permutation(len(rest))
            return list(seq[:a]) + [rest[i] for i in perm] + list(seq[b:])
        out = list(seq[:a])
        remaining = list(rest)
        w = max(k, 1)
        while remaining:
            if out:
                score = mi[np.ix_(out[-w:], remaining)].sum(axis=0) + 1e-3
            else:
                score = np.ones(len(remaining))
            j = int(self.rng.choice(len(remaining), p=score / score.sum()))
            out.append(remaining.pop(j))
        return out + list(seq[b:])

    def partial_update(self, X, w, F) -> None:
        """Reshuffle, in every sequence, the segment where the MPC of the model disagrees most with
        the best solution."""
        inc = self.store.incumbent
        mi = self.mi_matrix(X, w)
        cap = max(4, self.n // 4)
        folds = self.make_folds(len(X))
        for k in self.kset:
            if k == 0 or k not in self.tops:
                continue
            seq = self.seqs[k]
            mpc = self.tops[k][0][1]
            dis = [p for p, v in enumerate(seq) if mpc[v] != inc[v]]
            seg = self.segment(dis, k, cap)
            if seg is None:
                continue
            new = self.reshuffle(seq, seg, mi, k)
            self.cnt["partial_try"] += 1
            if new == seq:
                continue
            if self.GATE:
                old = self.cv_rho(seq, k, X, w, F, folds)
                nw = self.cv_rho(new, k, X, w, F, folds)
                if nw < old - 1e-9:
                    self.cnt["partial_rej"] += 1
                    continue
            self.seqs[k] = new
            self.cnt["partial_acc"] += 1

    # -- models and their accuracy ------------------------------------------------------
    def make_folds(self, m: int) -> np.ndarray:
        return self.rng.integers(0, self.FOLDS, m)

    def cv_rho(self, seq, k, X, w, F, folds) -> float:
        rs = []
        for f in range(self.FOLDS):
            te = folds == f
            tr = ~te
            if te.sum() < 6 or tr.sum() < 6:
                continue
            mdl = fit_mk(self.n, seq, k, X[tr], w[tr], self.cfg.alpha)
            r = rank_correlation(mdl.logprob_batch(X[te]), F[te])
            if not np.isnan(r):
                rs.append(r)
        return float(np.mean(rs)) if rs else 0.0

    def fit_all(self, X, w, F) -> None:
        st = self.store
        folds = self.make_folds(len(X))
        self.models = {}
        for k in self.kset:
            seq = self.seqs[k]
            mdl = fit_mk(self.n, seq, k, X, w, self.cfg.alpha)
            rho = self.cv_rho(seq, k, X, w, F, folds)
            mem = MKMember(mdl, st.m, k, seq, rho)
            mem.scores(st)
            self.models[k] = mem
            self.tops[k] = top_configs(mdl, k, self.KMPC)
        best = max(self.kset, key=lambda k: (self.models[k].rho, -k))
        self.cur = self.models[best]

    def committee(self):
        return [self.cur] if self.cur is not None else []

    # -- credits ---------------------------------------------------------------------------
    def credit(self, k: int, f: float, best_before: float, kind: str) -> None:
        st = self.store
        F = st.F[: st.m]
        scale = max(float(F.max() - F.min()), 1e-12)
        a = self.EMA
        self.imp[k] = (1 - a) * self.imp[k] + a * max(0.0, f - best_before) / scale
        self.avg[k] = (1 - a) * self.avg[k] + a * float((f - F.min()) / scale)
        if kind == "mpc":
            self.mpcfit[k] = (1 - a) * self.mpcfit[k] + a * float((f - F.min()) / scale)

    def choose_model(self) -> MKMember:
        if self.CHOICE == "corr":
            return self.cur
        if self.CHOICE == "mpcfit":
            k = int(np.argmax(self.mpcfit + 1e-9 * self.rng.random(len(self.kset))))
            return self.models[k]
        if self.CHOICE == "imp":
            v = self.imp + 0.2 * max(float(self.imp.max()), 1e-3)
        else:
            v = self.avg + 1e-3
        return self.models[int(self.rng.choice(len(v), p=v / v.sum()))]

    # -- MPC actions -------------------------------------------------------------------------
    def eval_cfg(self, x: np.ndarray, k: int, op: str, tag: str) -> float:
        st = self.store
        before = st.best_f
        f = st.evaluate(x, op=op, tags=tag, pred=self.models[k].model.logprob(x))
        self.credit(k, f, before, "mpc" if op == "mpc" else "mut")
        self.use[k] += 1
        return f

    def first_unseen(self, k: int) -> Optional[np.ndarray]:
        for _, x in self.tops[k]:
            if not self.store.contains(x):
                return x
        return None

    def mpc_action(self) -> None:
        st = self.store
        if self.MPC == "none":
            return
        if self.MPC == "all":
            seen = set()
            for k in self.kset:
                x = self.tops[k][0][1]
                key = x.astype(np.int8).tobytes()
                if key in seen:
                    continue
                seen.add(key)
                if st.contains(x):
                    self.credit(k, float(st.get(x)), st.best_f, "mpc")
                    continue
                if st.remaining <= 0:
                    return
                self.cnt["mpc_eval"] += 1
                before = st.best_f
                if self.eval_cfg(x, k, "mpc", "M") > before:
                    self.cnt["mpc_imp"] += 1
            return
        if self.MPC == "vote":
            wts = np.array([max(self.models[k].rho, 0.0) + 0.05 for k in self.kset])
            V = np.array([self.tops[k][0][1] for k in self.kset])
            x = (wts @ V > 0.5 * wts.sum()).astype(int)
            k = self.cur.k
            if st.contains(x):
                x = self.first_unseen(k)
        else:
            k = self.cur.k
            x = self.first_unseen(k)
        if x is None:
            self.cnt["mpc_none"] += 1
            return
        self.cnt["mpc_eval"] += 1
        before = st.best_f
        if self.eval_cfg(x, k, "mpc", "M") > before:
            self.cnt["mpc_imp"] += 1

    # -- mutation ------------------------------------------------------------------------------
    def elite_source(self) -> np.ndarray:
        st = self.store
        if self.rng.random() < 0.5:
            return st.incumbent
        top = np.argsort(-st.F[: st.m])[: max(3, st.m // 10)]
        return st.X[int(self.rng.choice(top))].astype(int)

    def window_mutant(self, mem: MKMember) -> Optional[np.ndarray]:
        st = self.store
        n = self.n
        for _ in range(12):
            x = self.elite_source()
            length = min(n, self.WIN_MAX, int(self.rng.geometric(0.5)))
            a = int(self.rng.integers(0, n - length + 1))
            for _ in range(6):
                y = sample_window(mem.model, x, a, length, self.rng)
                if not np.array_equal(y, x) and not st.contains(y):
                    return y
        return None

    def mutate_step(self) -> bool:
        st = self.store
        mem = self.choose_model()
        y = self.window_mutant(mem)
        if y is None:
            for other in self.models.values():
                y = self.window_mutant(other)
                if y is not None:
                    mem = other
                    break
        if y is None:
            return False
        self.cnt["mut_eval"] += 1
        before = st.best_f
        if self.eval_cfg(y, mem.k, "mut", "P") > before:
            self.cnt["mut_imp"] += 1
        return True

    # -- loop ---------------------------------------------------------------------------------------
    def refresh(self) -> None:
        st = self.store
        X, w = self.archive()
        F = st.F[: st.m]
        self.refresh_n += 1
        if st.best_f > self.last_best + 1e-12:
            self.stag = 0
        else:
            self.stag += 1
        self.last_best = st.best_f
        if self.structure_due() or not self.seqs:
            self.remake_structure(X, w, F)
            self.stag = 0
        elif self.UPD == "partial" and self.ready and self.tops:
            self.partial_update(X, w, F)
        self.fit_all(X, w, F)
        self.last_refresh = st.m
        self.rho_hist.append((st.m, float(self.cur.rho)))
        self.cnt["refresh"] += 1

    def step(self) -> None:
        st = self.store
        if self.cur is None or st.m - self.last_refresh >= self.cfg.refresh:
            self.refresh()
            self.mpc_action()
            return
        before = st.m
        if not self.mutate_step() and st.m == before:
            self.fallback()

    # -- reporting --------------------------------------------------------------------------------------
    def chain_precision(self) -> Optional[float]:
        true = self.problem.true_edges
        if not true or 1 not in self.seqs or not self.ready:
            return None
        s = self.seqs[1]
        pairs = [(min(a, b), max(a, b)) for a, b in zip(s[:-1], s[1:])]
        return sum(p in true for p in pairs) / len(pairs)

    def extra(self) -> Dict:
        out = super().extra()
        c = self.cnt
        out.update({"remakes": c["remakes"], "partial_try": c["partial_try"],
                    "partial_acc": c["partial_acc"], "partial_rej": c["partial_rej"],
                    "mut_evals": c["mut_eval"], "mut_improved": c["mut_imp"],
                    "chain_precision": self.chain_precision(),
                    "best_k": None if self.cur is None else self.cur.k,
                    "mk_rho": None if not self.models else [round(self.models[k].rho, 3) for k in self.kset],
                    "model_use": [int(u) for u in self.use]})
        return out


# ---------------------------------------------------------------------------------------
class M1(MKBase):
    """MPC of every model is evaluated at each refresh and the fitness scores the models: the
    model whose MPC has the best fitness (EMA) is the one that mutates; full remake of the
    sequences every ``struct_every`` refreshes."""
    MPC, CHOICE, UPD = "all", "mpcfit", "full"


class M2(MKBase):
    """Only the MPC of the most accurate (cross-validated correlation) model is evaluated, and the
    same model mutates; full remake every ``struct_every`` refreshes."""
    MPC, CHOICE, UPD = "best", "corr", "full"


class M3(MKBase):
    """Best-model MPC at each refresh; mutation with the model drawn with probability
    proportional to the improvement it produced over the best solution."""
    MPC, CHOICE, UPD = "best", "imp", "full"


class M4(MKBase):
    """As M3 but the model is drawn proportionally to the average (normalised) fitness of the
    solutions it generated."""
    MPC, CHOICE, UPD = "best", "avg", "full"


class M5(MKBase):
    """As M3, but the sequences are remade only after ``STAG`` refreshes without a new best
    solution: marginals are updated every refresh, structure only when the search stalls."""
    MPC, CHOICE, UPD = "best", "imp", "stag"


class M6(MKBase):
    """As M3, with partial structure changes: at each refresh the segment of every sequence where
    the model MPC disagrees with the best solution is reshuffled (MI-biased shuffle), the rest of
    the sequence (and its high-order marginals) stays; full remake every ``FULL_EVERY``."""
    MPC, CHOICE, UPD, RESHUF = "best", "imp", "partial", "greedy"


class M7(M6):
    """As M6 with a uniformly random reshuffle of the disagreeing segment (pure exploration of
    the dependencies, no MI bias)."""
    RESHUF = "random"


class M8(M6):
    """As M6 but a reshuffle is kept only if the cross-validated correlation of the model does not
    decrease (hold-out gate)."""
    GATE = True


class M9(MKBase):
    """Linear coding control: sequence = variable index order for all k, no MI at all (the old
    MK-model setting); M3 strategy.  Benefits from any locality of the problem coding."""
    MPC, CHOICE, UPD, LINEAR = "best", "imp", "marg", True


class M10(M8):
    """M8 with the weighted vote of the five MPCs (weights: model accuracy) instead of the best
    model's MPC."""
    MPC = "vote"


class M11(MKBase):
    """M11: exact-block enumeration over the learned Markov-k windows, with structure remakes
    from an **unbiased** random archive.

    * Structure: the first ``rand_mult * n`` evaluations after the antipodal start are random
      points (capped at a quarter of the budget); every sequence remake (MI between variables,
      fitness MI for the first variable) uses only these rows, not the biased fitness-weighted
      archive -- the selection-bias fix of the Q-series (docs/POM_model_heavy_sketches.md, 4.2).
      Marginals still use the weighted archive.
    * Exploitation: every ``ENUM_EVERY``-th step the sequence of the most accurate model (Markov
      order ``k``, at least 1) is tiled by windows of ``k + 1`` consecutive variables (two tilings,
      the second shifted by half a window), and the next window that still has unevaluated cells
      is enumerated: all ``2^(k+1) - 1`` other settings of its variables in the incumbent's
      context (P7's subcube enumeration, applied to model windows instead of connected
      components of mined edges).
    """

    MPC, CHOICE, UPD = "best", "imp", "full"
    ENUM_EVERY = 3

    def start(self) -> None:
        self.u_idx: List[int] = []
        self.step_n = 0
        self.win_idx = 0
        self.win_tiling = 0
        self.windows_done = 0
        self.block_evals = 0
        super().start()
        st, n = self.store, self.n
        cap_u = int(min(float(self.cfg.rand_mult) * n, 0.25 * st.cap))
        cap_u = min(cap_u, max(0, (1 << min(n, 30)) - st.m))
        fails = 0
        while len(self.u_idx) < cap_u and st.remaining > 1 and not st.reached and fails < 2000:
            x = self.random_point()
            if st.contains(x):
                fails += 1
                continue
            fails = 0
            self.u_idx.append(st.m)
            st.evaluate(x, op="rand", tags="S")

    # -- unbiased structure remakes ----------------------------------------------------
    def remake_structure(self, X, w, F) -> None:
        st, rng = self.store, self.rng
        idx = np.asarray(self.u_idx, dtype=int)
        if len(idx) < self.min_struct_rows():
            return super().remake_structure(X, w, F)
        Xu, Fu = st.X[idx].astype(int), st.F[idx]
        mi = pair_mi(Xu, np.ones(len(idx)))
        fmi = fitness_mi(Xu, Fu)
        self.seqs = build_sequences(mi, fmi, self.cfg.mk_kmax, rng, self.TOP)
        self.ready = True
        self.cnt["remakes"] += 1

    # -- exact block enumeration ---------------------------------------------------------
    def windows(self) -> List[List[int]]:
        """Tiling of the best model's sequence by windows of ``k + 1`` variables."""
        mem = self.cur
        k = max(1, mem.k)
        L = k + 1
        seq = list(mem.seq)
        off = (L // 2) if self.win_tiling % 2 else 0
        return [sorted(seq[a:a + L]) for a in range(off, len(seq) - L + 1, L)]

    def enumerate_window_step(self) -> bool:
        """Enumerate the next window with unevaluated cells in the incumbent's context.
        Returns False when both tilings are exhausted in this context."""
        st = self.store
        inc = st.incumbent
        for _ in range(2):                                   # at most both tilings
            wins = self.windows()
            nw = len(wins)
            for off in range(nw):
                j = (self.win_idx + off) % nw
                block = wins[j]
                cells = []
                for code in range(1 << len(block)):
                    y = inc.copy()
                    for b, v in enumerate(block):
                        y[v] = (code >> b) & 1
                    if not st.contains(y):
                        cells.append(y)
                if not cells:
                    continue
                self.win_idx = j + 1
                for y in cells:
                    if st.remaining < 1 or st.reached:
                        break
                    st.evaluate(y, op="mk_block", tags="S")
                    self.block_evals += 1
                self.windows_done += 1
                return True
            self.win_tiling += 1
            self.win_idx = 0
        return False

    def step(self) -> None:
        self.step_n += 1
        if (self.cur is not None and self.step_n % self.ENUM_EVERY == 0
                and self.enumerate_window_step()):
            return
        super().step()

    def extra(self) -> Dict:
        out = super().extra()
        out.update({"windows_done": self.windows_done, "block_evals": self.block_evals,
                    "n_unbiased": len(self.u_idx)})
        return out
