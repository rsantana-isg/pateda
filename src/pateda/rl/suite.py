"""Benchmark suite for training and evaluating RL operator control (change request R3).

Seven binary-maximisation families with a **known (or best-known) optimum**, at several
sizes and with random instances, so a policy can be trained with domain randomisation and
tested on held-out sizes and instances.  The optimum enters only the reward, never the
state.

==========  ==================================================================  ===========
family      definition                                                          optimum
==========  ==================================================================  ===========
trap5       concatenated 5-bit deceptive traps (n multiple of 5)                n
steptrap7   concatenated 7-bit step traps, step 2 (n multiple of 7)             pateda's
hiff        hierarchical if-and-only-if (n a power of two)                      n (log2 n + 1)
ising       2-D torus ferromagnet, hidden gauge (n a perfect square)            2n
nk          nearest-neighbour NK, K = 4, open chain, random tables              exact (DP)
qubo        random dense QUBO, N(0, 1) entries                                  best known
pod         planted-optimum decomposable (tile / random blocks, trap / step)    planted
==========  ==================================================================  ===========

``ising`` is gauge-transformed (couplings ``s_i s_j`` for a hidden spin vector ``s``), so the
ground state is not the all-ones string.  ``qubo`` has no known exact optimum: the value
reported is the best of a deterministic multi-start one-flip descent (``optimum_is_exact``
is ``False``).  ``pod`` follows the planted-optimum decomposable family of the EDA-vs-P3
campaign: ``f(x) = sum_s W_s T(match_s(x)) / sum_s W_s T(k)`` with a hidden planted
assignment, so the optimum is exactly 1.

A problem object is IOH-like (``__call__``, ``meta_data.n_variables``, ``optimum.y``,
``reset``) and plugs into :class:`pateda.rl.env.EDAEnv` through ``problem_factory`` and
``sampler`` (see :func:`suite_env_kwargs`).  Instances are split by seed
(``seed % 5 == 0`` is held out) and sizes may be held out as well.
"""
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SUITE_NAMES = ["trap5", "steptrap7", "hiff", "ising", "nk", "qubo", "pod"]
SUITE_FAMILY = {n: i + 1 for i, n in enumerate(SUITE_NAMES)}     # name -> integer id (fid)
_FID2NAME = {v: k for k, v in SUITE_FAMILY.items()}
HELDOUT_MOD = 5                     # instance seeds with seed % 5 == 0 are held out


def valid_dim(name: str, d: int) -> int:
    """The valid size of family ``name`` closest to ``d``."""
    d = max(int(d), 10)
    if name == "trap5":
        return max(10, int(round(d / 5)) * 5)
    if name == "steptrap7":
        return max(14, int(round(d / 7)) * 7)
    if name == "hiff":
        return 2 ** max(3, int(round(np.log2(d))))
    if name == "ising":
        return max(9, int(round(np.sqrt(d))) ** 2)
    return max(d, 12)


class SuiteProblem:
    """A suite instance (IOH-like interface)."""

    def __init__(self, name: str, n: int, fn, optimum: float, exact: bool = True,
                 instance_seed: int = 0, info: Optional[dict] = None):
        self.name = name
        self.fn = fn
        self.meta_data = SimpleNamespace(n_variables=int(n), name=f"{name}_{n}")
        self.optimum = SimpleNamespace(y=float(optimum))
        self.optimum_is_exact = bool(exact)
        self.instance_seed = int(instance_seed)
        self.info = info or {}

    def __call__(self, x) -> float:
        return float(self.fn(np.asarray(x, dtype=np.int64)))

    def reset(self) -> None:           # IOH interface: nothing to reset
        pass


# ---------------------------------------------------------------- families
def _trap5(n):
    if n < 5 or n % 5:
        raise ValueError("trap5 needs n >= 5 and n % 5 == 0")
    return lambda x: float(np.where((u := x.reshape(-1, 5).sum(1)) == 5, 5, 4 - u).sum()), float(n), {}


def _steptrap7(n):
    from pateda.functions.discrete_binary.toy_functions.trap import step_trap_n, step_trap_optimum
    if n < 7 or n % 7:
        raise ValueError("steptrap7 needs n >= 7 and n % 7 == 0")
    return (lambda x: float(step_trap_n(x))), float(step_trap_optimum(n)), {}


def _hiff(n):
    from pateda.functions.discrete_binary.toy_functions.additive_decomposable import hiff
    if n < 1 or (n & (n - 1)):
        raise ValueError("hiff needs n a positive power of two")
    return (lambda x: float(hiff(x))), float(n * (np.log2(n) + 1)), {}


def _ising(n, rng):
    L = int(round(np.sqrt(n)))
    if L * L != n or L < 3:
        raise ValueError("ising needs n a perfect square >= 9")
    s = rng.integers(0, 2, n)                              # hidden gauge
    idx = np.arange(n).reshape(L, L)
    a = np.concatenate([idx.ravel(), idx.ravel()])
    b = np.concatenate([np.roll(idx, -1, 1).ravel(), np.roll(idx, -1, 0).ravel()])

    def f(x):
        y = x ^ s
        return float((y[a] == y[b]).sum())
    return f, float(2 * n), {"gauge": s}


def _nk(n, rng, K=4):
    m = n - K                                              # open chain: windows i..i+K
    T = rng.random((m, 2 ** (K + 1)))
    pw = 2 ** np.arange(K, -1, -1)

    def f(x):
        W = np.lib.stride_tricks.sliding_window_view(x, K + 1)[:m]
        return float(T[np.arange(m), W @ pw].sum())
    # exact optimum by dynamic programming over the last K bits
    S = 2 ** K
    best = np.full(S, -np.inf)                             # best prefix value per last-K-bits state
    for st in range(S):                                    # bits 0..K-1 free
        for b in (0, 1):
            nxt = ((st << 1) | b) & (S - 1)
            best[nxt] = max(best[nxt], T[0][(st << 1) | b])
    for i in range(1, m):
        new = np.full(S, -np.inf)
        for st in range(S):
            if best[st] == -np.inf:
                continue
            for b in (0, 1):
                nxt = ((st << 1) | b) & (S - 1)
                new[nxt] = max(new[nxt], best[st] + T[i][(st << 1) | b])
        best = new
    return f, float(best.max()), {"K": K}


def _qubo(n, rng):
    Q = rng.normal(size=(n, n))
    Q = np.triu(Q) + np.triu(Q, 1).T                       # symmetric
    f = lambda x: float(x @ Q @ x)
    best = -np.inf
    for r in range(8):                                     # deterministic multi-start 1-flip descent
        x = rng.integers(0, 2, n)
        cur = f(x)
        improved, sweeps = True, 0
        while improved and sweeps < 10 * n:
            improved, sweeps = False, sweeps + 1
            for i in rng.permutation(n):
                # gain of flipping i: x' = x with bit i flipped
                d = 1 - 2 * x[i]
                gain = 2 * d * (Q[i] @ x) + Q[i, i]          # exact change of x'Qx (d*d = 1)
                if gain > 1e-12:
                    x[i] ^= 1
                    cur += gain
                    improved = True
        best = max(best, cur)
    return f, float(best), {}


def _pod(n, rng):
    k = int(rng.choice([4, 5, 6]))
    topo = str(rng.choice(["tile", "rnd"]))
    kind = str(rng.choice(["trap", "step"]))
    cv = float(rng.choice([0.0, 1.0]))
    xstar = rng.integers(0, 2, n)
    if topo == "tile":
        perm = rng.permutation(n)
        m = n // k
        V = perm[: m * k].reshape(m, k)
    else:
        m = int(round(2.0 * n / k))                        # coverage d = 2
        V = np.stack([rng.choice(n, size=k, replace=False) for _ in range(m)])
    W = np.exp(cv * rng.normal(size=m) - cv * cv / 2) if cv > 0 else np.ones(m)

    def T(u):                                              # u = matches with the planted pattern
        if kind == "trap":
            return np.where(u == k, k, k - 1 - u)
        return np.where(u == k, k, k - 3 - 2 * (u // 2))   # step trap, step 2

    best = float((W * T(np.full(m, k))).sum())

    def f(x):
        u = (x[V] == xstar[V]).sum(1)
        return float((W * T(u)).sum()) / best
    return f, 1.0, {"k": k, "topology": topo, "type": kind, "weight_cv": cv, "n_blocks": m}


def make_suite_problem(name: str, n: int, instance_seed: int = 1) -> SuiteProblem:
    """Instance ``instance_seed`` of family ``name`` at size ``n`` (must be a valid size)."""
    if name not in SUITE_NAMES:
        raise ValueError(f"unknown family {name!r}; families: {SUITE_NAMES}")
    n = int(n)
    rng = np.random.default_rng([int(instance_seed), SUITE_FAMILY[name], n])
    exact = name != "qubo"
    if name == "trap5":
        f, opt, info = _trap5(n)
    elif name == "steptrap7":
        f, opt, info = _steptrap7(n)
    elif name == "hiff":
        f, opt, info = _hiff(n)
    elif name == "ising":
        f, opt, info = _ising(n, rng)
    elif name == "nk":
        f, opt, info = _nk(n, rng)
    elif name == "qubo":
        f, opt, info = _qubo(n, rng)
    else:
        f, opt, info = _pod(n, rng)
    return SuiteProblem(name, n, f, opt, exact, instance_seed, info)


class SuiteProblemFactory:
    """``problem_factory`` of :class:`EDAEnv`: ``(family id, size, instance seed) -> problem``."""
    accepts_seed = True

    def __call__(self, fid: int, dim: int, seed: int = 1) -> SuiteProblem:
        name = _FID2NAME[int(fid)]
        return make_suite_problem(name, valid_dim(name, dim), seed)


class SuiteSampler:
    """Domain-randomising instance sampler with the interface of
    :class:`pateda.rl.problems.InstanceSampler`: ``sample() -> (family id, size, instance seed)``.

    Parameters
    ----------
    names : families to draw from.  dims : sizes (adapted to each family's valid sizes).
    split : ``"train"`` (instance seeds with ``seed % 5 != 0``), ``"heldout"`` (``seed % 5 == 0``)
        or ``"all"``.
    """

    def __init__(self, names: Sequence[str] = tuple(SUITE_NAMES), dims: Sequence[int] = (20, 40, 64),
                 seed: int = 0, split: str = "train"):
        for n in names:
            if n not in SUITE_NAMES:
                raise ValueError(f"unknown family {n!r}")
        if split not in ("train", "heldout", "all"):
            raise ValueError("split must be 'train', 'heldout' or 'all'")
        self.names, self.dims, self.split = list(names), list(dims), split
        self.rng = np.random.default_rng(seed)

    def _draw_seed(self) -> int:
        while True:
            s = int(self.rng.integers(1, 1 << 30))
            if self.split == "all" or (s % HELDOUT_MOD == 0) == (self.split == "heldout"):
                return s

    def sample(self) -> Tuple[int, int, int]:
        name = str(self.rng.choice(self.names))
        dim = valid_dim(name, int(self.rng.choice(self.dims)))
        return SUITE_FAMILY[name], dim, self._draw_seed()


def suite_env_kwargs(names: Sequence[str] = tuple(SUITE_NAMES), dims: Sequence[int] = (20, 40, 64),
                     split: str = "train", seed: int = 0) -> dict:
    """Keyword arguments that point an :class:`EDAEnv` (or subclass) at the suite:
    ``EDAEnv(**suite_env_kwargs(...), pop_size=..., ...)``."""
    return {"problem_factory": SuiteProblemFactory(),
            "sampler": SuiteSampler(names, dims, seed, split)}


def family_of(fid: int) -> str:
    """Family name of a suite family id."""
    return _FID2NAME[int(fid)]
