"""Controls: C0 random-restart first-improvement hill climbing, C1 steepest ascent with
additive jumps (star -> apply all improving flips at once) and restarts."""
import numpy as np

from .optimizer import POMOptimizer


class C0(POMOptimizer):
    def start(self) -> None:
        self.x = self.random_point()
        self.fx = self.store.evaluate(self.x, op="c0", tags="X")

    def step(self) -> None:
        st = self.store
        for i in self.rng.permutation(self.n):
            y = self.x.copy()
            y[i] ^= 1
            fy = st.evaluate(y, op="c0")
            if fy > self.fx:
                self.x, self.fx = y, fy
                return
        self.x = self.fresh_random()
        self.fx = st.evaluate(self.x, op="c0")


class C1(POMOptimizer):
    def start(self) -> None:
        self.x = self.random_point()
        self.fx = self.store.evaluate(self.x, op="c1")

    def step(self) -> None:
        st = self.store
        deltas = np.empty(self.n)
        ys = []
        for i in self.rng.permutation(self.n):
            y = self.x.copy()
            y[i] ^= 1
            deltas[i] = st.evaluate(y, op="c1") - self.fx
            ys.append((i, y))
        imp = np.flatnonzero(deltas > 0)
        if len(imp) == 0:
            self.x = self.fresh_random()
            self.fx = st.evaluate(self.x, op="c1")
            return
        ib = int(np.argmax(deltas))
        best_y, best_f = self.x.copy(), self.fx + deltas[ib]
        best_y[ib] ^= 1
        if len(imp) > 1:
            z = self.x.copy()
            z[imp] ^= 1
            if not st.contains(z):
                fz = st.evaluate(z, op="c1-add")
                if fz > best_f:
                    best_y, best_f = z, fz
            else:
                fz = st.get(z)
                if fz > best_f:
                    best_y, best_f = z, fz
        self.x, self.fx = best_y, best_f
