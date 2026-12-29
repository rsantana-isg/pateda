"""P13: Frontier agent for prefix-sequential landscapes (Class D specialist).

Hypothesis: f = h(prefix length of x along an unknown order pi, measured against a hidden target string s)
(LeadingOnes, optionally with dummy variables and a value remap h).  No layout assumption: variables are flipped
(not set to 1), so any hidden target (PBO instances >= 2) works, and any affine rescaling of f.

Sign mode (h increasing: f2, f11, f12).  Base point x* with value f*, candidates U.  For S a subset of U the value
of x* xor S reveals the decisive variable of S: the lowest-rank variable among the prefix members and the frontier
variable c (the first mismatched one):  f > f*  S contains c and no prefix member;  f = f*  S contains neither;
f < f*  S contains a prefix member (rank f+1 is the decisive one).  Bisecting U finds c in ~log2|U| evaluations;
prefix members met on the way (bits that matched by luck) are located by a second bisection and dropped from U.

Equality mode (injective but non-monotone h: f16, f17).  Same min-rank rule, but only "changed / unchanged" and
value equality are used: group testing finds every relevant variable (prefix members + c) outside the known prefix,
and a pairwise tournament (value of x* xor {a,b} equals the single-flip value of the lower-ranked one) picks the
frontier.  The agent starts in sign mode and switches to equality mode the first time sign mode is contradicted.

Cost O(n log n) in both modes (about 3-4.5 n at n=100 on PBO f2/f11/f12/f16/f17).  Not handled (hypothesis flagged
refuted, agent degrades to random single flips): neutrality (f13), epistasis (f14) and plateau ruggedness (f15),
where a flip of the frontier is invisible or maps to an unrelated block state.
"""
from typing import Dict, Generator, List
import numpy as np

from .optimizer import POMOptimizer


class P13(POMOptimizer):
    KMAX = 8
    START_MODE = "sign"

    def start(self) -> None:
        st = self.store
        self.x0 = self.random_point()
        self.base = self.x0.copy()
        self.fbase = st.evaluate(self.x0, op="seed", tags="S")
        self.U: List[int] = list(range(self.n))
        self.frontier_evals = 0
        self.frontier_advances = 0
        self.purged = 0
        self.hypothesis_ok = True
        self.mode = self.START_MODE
        self.mode_switches = 0
        self._gen = self._run()

    def _eq(self, a: float, b: float) -> bool:
        return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))

    def _test(self, subset: List[int], op: str) -> float:
        y = self.base.copy()
        y[subset] ^= 1
        known = self.store.contains(y)
        f = self.store.evaluate(y, op=op, tags="S")
        if not known:
            self.frontier_evals += 1
        return f

    def _locate(self, subset: List[int], fy: float) -> Generator[None, None, int]:
        """Bisect ``subset`` (known to contain a prefix member) for its decisive member: the half whose value
        equals ``fy`` contains it."""
        T = list(subset)
        while len(T) > 1:
            h = (len(T) + 1) // 2
            f = self._test(T[:h], "group_locate")
            yield
            T = T[:h] if self._eq(f, fy) else T[h:]
        return T[0]


    # -- equality mode: only "changed / unchanged" and the min-rank rule are used ---------------------
    def _relevant(self, subset: List[int], op: str = "group_relevant") -> bool:
        return not self._eq(self._test(subset, op), self.fbase)

    def _find_all(self, S: List[int], known: bool) -> Generator[None, None, List[int]]:
        """All relevant variables of S (adaptive group testing); ``known``: S is known to contain one."""
        if not known:
            r = self._relevant(S)
            yield
            if not r:
                return []
        if len(S) == 1:
            return list(S)
        h = (len(S) + 1) // 2
        S1, S2 = S[:h], S[h:]
        r1 = self._relevant(S1)
        yield
        left: List[int] = []
        if r1:
            left = yield from self._find_all(S1, True)
        right = yield from self._find_all(S2, not r1)
        return left + right

    def _frontier_of(self, N: List[int]) -> Generator[None, None, int]:
        """The relevant variable of highest rank (the frontier) by pairwise min-rank tournament: the value of
        x* xor {a, b} equals the single-flip value of the lower-ranked one."""
        if len(N) == 1:
            return N[0]
        lab = {}
        for a in N:
            lab[a] = self._test([a], "label")
            yield
        m = N[0]
        for b in N[1:]:
            z = self._test([m, b], "rank_cmp")
            yield
            if self._eq(lab[m], lab[b]):
                raise ValueError("labels collide")
            if self._eq(z, lab[m]):
                m = b
            elif not self._eq(z, lab[b]):
                raise ValueError("min-rank rule violated")
        return m

    def _run_eq(self) -> Generator[None, None, None]:
        st = self.store
        known: set = set()
        while True:
            cand = [i for i in range(self.n) if i not in known]
            if not cand:
                break
            N = yield from self._find_all(cand, False)
            if not N:
                break
            try:
                c = yield from self._frontier_of(N)
            except ValueError:
                break
            y = self.base.copy()
            y[c] ^= 1
            known_pt = st.contains(y)
            f = st.evaluate(y, op="frontier_bit", tags="S")
            if not known_pt:
                self.frontier_evals += 1
            yield
            self.base, self.fbase = y, f
            self.frontier_advances += 1
            known.update(N)
        self.hypothesis_ok = False

    def _run(self) -> Generator[None, None, None]:
        if self.START_MODE == "sign":
            yield from self._run_sign()
            self.mode = "eq"
            self.mode_switches += 1
        yield from self._run_eq()

    def _run_sign(self) -> Generator[None, None, None]:
        st = self.store
        while self.U:
            S = list(self.U)
            while len(S) > 1:
                h = (len(S) + 1) // 2
                S1, S2 = S[:h], S[h:]
                f = self._test(S1, "group_bisect")
                yield
                if self._eq(f, self.fbase):
                    S = S2
                elif f > self.fbase:
                    S = S1
                else:
                    p = yield from self._locate(S1, f)
                    self.U.remove(p)
                    self.purged += 1
                    S = [i for i in S if i != p]
            if not S:
                break
            c = S[0]
            y = self.base.copy()
            y[c] ^= 1
            known = st.contains(y)
            f = st.evaluate(y, op="frontier_bit", tags="S")
            if not known:
                self.frontier_evals += 1
            yield
            self.U.remove(c)
            if f > self.fbase and not self._eq(f, self.fbase):
                self.base, self.fbase = y, f
                self.frontier_advances += 1
            else:
                break

    def step(self) -> None:
        st = self.store
        m0 = st.m
        if self.hypothesis_ok:
            for _ in range(10000):
                try:
                    next(self._gen)
                except StopIteration:
                    break
                if st.m != m0:
                    return
            if st.m != m0:
                return
        cand = self.random_unseen_flip(st.incumbent)
        if cand is None:
            cand = self.fresh_random()
        st.evaluate(cand, op="fallback", tags="P")

    def extra(self) -> Dict:
        return {
            "frontier_evals": self.frontier_evals,
            "frontier_advances": self.frontier_advances,
            "purged": self.purged,
            "mode": self.mode,
            "mode_switches": self.mode_switches,
            "hypothesis_ok": self.hypothesis_ok,
        }
