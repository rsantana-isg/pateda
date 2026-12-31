"""PBO instance handling for the RL-EDA environment.

All PBO functions are binary maximisation.  Training focuses on functions with a
*finite known optimum* (so the closeness-to-optimum reward is well defined); the
optimum is used only in the reward at training time, never in the state.
"""
from typing import List, Tuple
import numpy as np


def _ioh():
    """Import ``ioh`` lazily so that ``import pateda.rl`` works without it."""
    try:
        import ioh
    except ImportError as err:                      # pragma: no cover - environment dependent
        raise ImportError("pateda.rl.problems needs the PBO suite from IOHexperimenter: "
                          "pip install ioh  (or pip install 'pateda[rl]')") from err
    return ioh


def make_problem(fid: int, dim: int, instance: int = 1):
    ioh = _ioh()
    return ioh.get_problem(fid, instance=instance, dimension=dim, problem_class=ioh.ProblemClass.PBO)


def make_fitness(problem):
    """One call == one evaluation (increments the IOH evaluation counter)."""
    def fitness(x):
        return float(problem(np.asarray(x, dtype=int)))
    return fitness


def problem_optimum(problem) -> float:
    """Finite optimal objective value, or NaN if IOH does not provide it."""
    try:
        y = float(problem.optimum.y)
        return y if np.isfinite(y) else float("nan")
    except Exception:
        return float("nan")


def known_optimum_fids(dim: int = 16) -> List[int]:
    """PBO function ids (1..25) whose optimum is finite/known at ``dim``."""
    out = []
    for f in range(1, 26):
        try:
            if np.isfinite(problem_optimum(make_problem(f, dim))):
                out.append(f)
        except Exception:
            pass
    return out


# Curriculum-friendly split (known-optimum functions).  Training now includes
# genuinely *non-unitation* (interaction-structured) problems so the agent learns
# when a structured model helps: the OneMax / LeadingOnes families (f1-f17,
# smooth-to-rugged, incl. the epistasis variants f7/f14) PLUS Ising-ring (f19),
# Ising-torus (f20) and Concatenated-Trap (f24).  Held out for transfer are the
# remaining structured problems -- Ising-triangular (f21), MIS (f22), N-Queens
# (f23) -- so the transfer test still probes unseen interaction topologies.
DEFAULT_TRAIN_FIDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
                      19, 20, 24]
DEFAULT_TEST_FIDS = [21, 22, 23]


_VALID_CACHE = {}


def is_valid(fid: int, dim: int) -> bool:
    """Whether (fid, dim) can be built AND evaluated (some PBO functions
    constrain the dimension, e.g. N-Queens f23 needs a perfect square)."""
    key = (int(fid), int(dim))
    if key not in _VALID_CACHE:
        try:
            p = make_problem(fid, dim)
            _ = float(p(np.zeros(dim, dtype=int)))
            _VALID_CACHE[key] = True
        except Exception:
            _VALID_CACHE[key] = False
    return _VALID_CACHE[key]


def valid_instances(fids: List[int], dims: List[int], seeds) -> List[Tuple[int, int, int]]:
    """Build the (fid, dim, 1000+seed) list, skipping invalid (fid, dim) pairs."""
    out = []
    for f in fids:
        for d in dims:
            if is_valid(f, d):
                out += [(f, d, 1000 + s) for s in seeds]
    return out


class InstanceSampler:
    """Samples valid (fid, dim, seed) instances -- domain randomisation."""

    def __init__(self, fids: List[int], dims: List[int], seed: int = 0):
        self.fids = list(fids)
        self.dims = list(dims)
        self.rng = np.random.default_rng(seed)

    def sample(self) -> Tuple[int, int, int]:
        for _ in range(64):
            fid = int(self.rng.choice(self.fids))
            dim = int(self.rng.choice(self.dims))
            if is_valid(fid, dim):
                return fid, dim, int(self.rng.integers(1, 1 << 30))
        # fallback: first valid pair
        for fid in self.fids:
            for dim in self.dims:
                if is_valid(fid, dim):
                    return fid, dim, int(self.rng.integers(1, 1 << 30))
        raise RuntimeError("no valid (fid, dim) instance")


# Benchmark suite for RL training / held-out evaluation (change request R3): see pateda.rl.suite.
from pateda.rl.suite import (  # noqa: E402,F401
    SUITE_NAMES, SuiteProblem, SuiteProblemFactory, SuiteSampler, make_suite_problem,
    suite_env_kwargs, family_of,
)
