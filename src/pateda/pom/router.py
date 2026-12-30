"""POMRouter -- signature-battery router that dispatches to the specialist POM sketches.

The cheap structural signature of ``scripts/pbo_signature_probe.py`` (cheap mode) is computed
from the router's own first evaluations (about ``n + 65`` of them: one star, 40 random pair
squares, 12 random points with their complements); the rule list of
``scripts/classify_pbo_signatures.py`` (docs/POM_sketch_function_mapping.md, section 6.1) turns
it into one of the classes A, B, C, D, E1, E2, F, G, and the class selects an ordered *plan* of
specialists.  Because neighbouring classes are the usual confusions (section 6.1), routing is
*soft*: the first specialist of the plan gets ``route_share`` of the remaining budget (at most ``PRIMARY_CAP_MULT[alg] * n`` for the
specialists whose documented cost is a small multiple of ``n``) and, if the optimum was not
reached, the second one gets the rest.

Evidence is shared: every point evaluated by the router or by an earlier specialist is served
for free to the later ones (``SharedFitness``), and the first baseline a specialist draws is the
router's own ``x0``, whose single-flip star is already in the cache.  ``n_evals`` of the result
counts *real* fitness calls only.

Class -> plan (see ``PLANS``): A (additive) C1; B (count profile) P12 then C1; C (small
deceptive blocks) P15 then Q5; D (prefix-sequential) P13 then C0; E1 (regular pairwise) P14
then P11a; E2 (unstructured pairwise) P1 then Q5; F (penalised) P14 then P1; G (dense) P11a
then C0.

Honest limits (docs section 6.1): the rules were fitted on the 25 PBO functions (in-sample); on
unseen families the class can be wrong, which the second specialist only partly absorbs.  If the
budget is too small for the signature (< ``min_budget_mult * n``) the router skips detection and
runs C1.
"""
import time
from dataclasses import replace
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .config import format_tag
from .optimizer import POMOptimizer
from .problems import Problem
from .store import BudgetExhausted, EvalStore

PLANS: Dict[str, Tuple[str, ...]] = {
    "A": ("c1",),
    "B": ("p12", "c1"),
    "C": ("p15", "q5"),
    "D": ("p13", "c0"),
    "E1": ("p14", "p11a"),
    "E2": ("p1", "q5"),
    "F": ("p14", "p1"),
    "G": ("p11a", "c0"),
}


# Specialists that either solve their class cheaply or not at all (docs/POM_sketch_function_mapping.md,
# section 4.3.2: P12 <= 3n-2, P13 2-6.3n, P14 2.5-5.5n, P15 n+2..7n): their budget as the *first*
# specialist is capped at this many multiples of n, the rest flows on to the second one.
PRIMARY_CAP_MULT: Dict[str, float] = {"p12": 6.0, "p13": 8.0, "p14": 8.0, "p15": 8.0}


def classify_signature(s: Dict[str, float]) -> str:
    """The rule list of ``scripts/classify_pbo_signatures.py`` (in-sample thresholds)."""
    g = lambda k: s.get(k, float("nan"))
    if g("neutral_flip") >= 0.85 and g("dead_frac") >= 0.85:
        return "D"
    if g("sq_nz_random") >= 0.2:
        return "B" if g("star_alphabet") <= 2.5 else "G"
    if g("r2_additive") >= 0.999:
        return "A"
    if g("compl_invariant") >= 0.9:
        return "E1"
    if g("distinct_ratio") >= 0.9:
        return "E2"
    if g("r2_additive") >= 0.5 and g("neutral_flip") < 0.05:
        return "F"
    return "C"


class SharedFitness:
    """Fitness wrapper shared by the router and its specialists.

    Points already evaluated (by anyone) are served from a cache and cost nothing; every new
    point is a real call, counted against ``limit`` (``BudgetExhausted`` beyond it)."""

    def __init__(self, fitness: Callable, limit: int, target: Optional[float] = None):
        self._fitness = fitness
        self.limit = int(limit)
        self.target = target
        self.known: Dict[bytes, float] = {}
        self.points: List[np.ndarray] = []
        self.calls = 0
        self.best_f = -np.inf
        self.first_hit = 0
        self.stage_limit = int(limit)             # calls allowed until the end of the current stage

    def __call__(self, x) -> float:
        x = np.asarray(x)
        k = x.astype(np.int8).tobytes()
        f = self.known.get(k)
        if f is not None:
            return f
        if self.calls >= min(self.limit, self.stage_limit):
            raise BudgetExhausted(f"shared budget {min(self.limit, self.stage_limit)} reached")
        f = float(self._fitness(x))
        self.calls += 1
        self.known[k] = f
        self.points.append(x.astype(np.int8).copy())
        if f > self.best_f:
            self.best_f, self.first_hit = f, self.calls
        return f

    @property
    def remaining(self) -> int:
        return self.limit - self.calls


class POMRouter(POMOptimizer):
    """Signature -> class -> plan of specialists, with soft (two-specialist) routing."""

    PLANS = PLANS
    N_SQUARES = 40
    N_SAMPLES = 12

    def __init__(self, cfg, problem: Problem, cap_evals: int, seed: int):
        self.shared = SharedFitness(problem.fitness, cap_evals, target=problem.optimum)
        shared_problem = replace(problem, fitness=self.shared)
        super().__init__(cfg, shared_problem, cap_evals, seed)
        self._orig_problem = problem
        self.signature: Dict[str, float] = {}
        self.cls: Optional[str] = None
        self.plan: Tuple[str, ...] = ()
        self.routed: List[Dict] = []

    # -- signature -----------------------------------------------------------------
    def compute_signature(self) -> Dict[str, float]:
        st, n, rng = self.store, self.n, self.rng
        used: Dict[bytes, float] = {}

        def f(x) -> float:
            arr = np.asarray(x, dtype=np.int8)
            v = st.evaluate(arr, op="sig", tags="S")
            used[arr.tobytes()] = v
            return v

        x0 = self.random_point().astype(np.int8)
        f0 = f(x0)
        d = np.empty(n)
        for i in rng.permutation(n):
            y = x0.copy()
            y[i] ^= 1
            d[i] = f(y) - f0
        nz = 0
        if n >= 2:
            for _ in range(self.N_SQUARES):
                i, j = rng.choice(n, 2, replace=False)
                y = x0.copy()
                y[i] ^= 1
                y[j] ^= 1
                D = f(y) + f0 - (f0 + d[i]) - (f0 + d[j])
                nz += abs(D) > 1e-9
        X = rng.integers(0, 2, (self.N_SAMPLES, n)).astype(np.int8)
        fx = np.array([f(x) for x in X])
        pred = np.array([f0 + d[x != x0].sum() for x in X])
        compl = np.mean([abs(f((1 - x).astype(np.int8)) - float(fx[idx])) < 1e-9 for idx, x in enumerate(X)])

        def pearson(a, b):
            return float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan

        r = pearson(pred, fx)
        sig = {
            "neutral_flip": float(np.mean(d == 0)),
            "dead_frac": float(np.mean(d == 0)),          # single star: the dead set is the neutral set
            "star_alphabet": float(len(set(np.round(d, 9)))),
            "sq_nz_random": float(nz / self.N_SQUARES) if n >= 2 else 0.0,
            "r2_additive": (r * r) if not np.isnan(r) else np.nan,
            "compl_invariant": float(compl),
            "distinct_ratio": len(set(np.round(list(used.values()), 9))) / max(1, len(used)),
            "evals": float(self.shared.calls),
        }
        self.x_sig = x0.astype(int)
        return sig

    # -- running -------------------------------------------------------------------
    def _run_specialist(self, alg: str, budget: int, seed: int) -> Dict:
        from .config import POMConfig
        from .factory import build_pom
        sh = self.shared
        sh.stage_limit = sh.calls + max(0, int(budget))
        cap = len(sh.known) + max(0, int(budget)) + 8      # its own store may also re-touch known points
        spec = build_pom(POMConfig(alg=alg), replace(self.problem, fitness=sh), cap, seed)
        x0 = getattr(self, "x_sig", None)                    # None when detection was skipped
        if x0 is not None:
            first = [True]
            orig = spec.random_point

            def warm_start():                                # first baseline = the router's x0 (star is cached)
                if first[0]:
                    first[0] = False
                    return x0.copy()
                return orig()

            spec.random_point = warm_start
        before = sh.calls
        try:
            res = spec.run()
        finally:
            sh.stage_limit = sh.limit
        return {"alg": alg, "budget": int(budget), "calls": sh.calls - before,
                "best_f": float(spec.store.best_f), "extra": res}

    def run(self) -> Dict:
        t = time.time()
        sh, n = self.shared, self.n
        opt = self.problem.optimum
        min_budget = int(getattr(self.cfg, "route_min_mult", 4.0) * n)
        try:
            if sh.limit < min_budget:
                self.cls, self.plan = "unrouted", ("c1",)
            else:
                self.signature = self.compute_signature()
                self.cls = classify_signature(self.signature)
                self.plan = PLANS[self.cls]
            share = float(getattr(self.cfg, "route_share", 0.6))
            for pos, alg in enumerate(self.plan):
                if sh.best_f >= opt - 1e-9 * max(1.0, abs(opt)) or sh.remaining <= 0:
                    break
                last = pos == len(self.plan) - 1
                budget = sh.remaining if last else int(share * sh.remaining)
                if not last and alg in PRIMARY_CAP_MULT:
                    budget = min(budget, int(PRIMARY_CAP_MULT[alg] * n))
                if not last and budget <= 0:
                    continue
                self.routed.append(self._run_specialist(alg, budget, self.seed + 31 * (pos + 1)))
        except BudgetExhausted:
            pass
        self.t_run = time.time() - t
        return self.result()

    def result(self) -> Dict:
        sh, opt = self.shared, self.problem.optimum
        success = bool(sh.best_f >= opt - 1e-9 * max(1.0, abs(opt)))
        used = [r for r in self.routed if r["best_f"] == sh.best_f]
        return {
            "tag": format_tag(self.cfg), "problem": self.problem.name, "n": self.n, "seed": self.seed,
            "cap": sh.limit, "n_evals": sh.calls, "best_f": sh.best_f, "optimum": opt,
            "gap_ratio": (sh.best_f / opt) if opt else None,
            "success": success, "first_hit": sh.first_hit if success else None,
            "time_s": round(self.t_run, 3),
            "class": self.cls, "plan": list(self.plan),
            "routed": [{k: v for k, v in r.items() if k != "extra"} for r in self.routed],
            "winner": used[0]["alg"] if used else None,
            "signature": {k: (None if (isinstance(v, float) and np.isnan(v)) else v)
                          for k, v in self.signature.items()},
        }
