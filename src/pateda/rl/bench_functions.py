"""pateda-native benchmark functions for the RL-EDA policy test (binary, maximise).

Deceptive3  -- concatenated 3-bit deceptive blocks; optimum = n/3 at all-ones.
Trap5       -- concatenated 5-bit traps; optimum = n at all-ones.
Ising       -- spin-glass (SG_n_1); optimum unknown -> best-found reference.
UBQP        -- Beasley bqp100 (n=100) / a fixed generated instance (n=64);
               optimum treated as unknown -> best-found reference.

Each function is wrapped in an IOH-like adapter (callable, ``meta_data.n_variables``,
``optimum.y`` finite/NaN, ``reset``) so it plugs into pateda.rl.env.EDAEnv via a
``problem_factory``.
"""
from types import SimpleNamespace
import numpy as np

from pateda.functions.discrete_binary.toy_functions.deceptive import deceptive3
from pateda.functions.discrete_binary.toy_functions.trap import trap_n
from pateda.functions.discrete_binary.problems.ising import load_ising, eval_ising
from pateda.functions.discrete_binary.problems.ubqp import (
    load_ubqp_benchmark_instance, generate_random_ubqp)

# function -> dimensions to test
BENCH = {
    "Deceptive3": [21, 60, 90],
    "Trap5": [20, 60, 100],
    "Ising": [64, 100],
    "UBQP": [64, 100],
}
KNOWN_OPT = {"Deceptive3", "Trap5"}   # the rest use a best-found reference


class PatedaProblem:
    def __init__(self, name, dim, fitness, opt):
        self._f = fitness
        self.meta_data = SimpleNamespace(n_variables=int(dim), name=name)
        self.optimum = SimpleNamespace(y=float(opt))
        self.state = SimpleNamespace(current_best=SimpleNamespace(y=-np.inf))

    def __call__(self, x):
        return float(self._f(np.asarray(x, dtype=int)))

    def reset(self):
        pass


def build_bench_problem(name, dim):
    """problem_factory(name, dim) -> PatedaProblem (instance fixed across seeds)."""
    if name == "Deceptive3":
        return PatedaProblem(name, dim, lambda x: deceptive3(x), dim / 3.0)
    if name == "Trap5":
        return PatedaProblem(name, dim, lambda x: trap_n(x, 5), float(dim))
    if name == "Ising":
        lat, inter = load_ising(int(dim), 1)
        return PatedaProblem(name, dim, lambda x: eval_ising(x, lat, inter), float("nan"))
    if name == "UBQP":
        if int(dim) == 100:
            inst, _ = load_ubqp_benchmark_instance("bqp100")
        else:
            inst = generate_random_ubqp(int(dim), density=0.25, seed=42)
        return PatedaProblem(name, dim,
                             lambda x: float(np.ravel(inst.evaluate(x))[0]), float("nan"))
    raise ValueError(f"unknown bench function {name}")
