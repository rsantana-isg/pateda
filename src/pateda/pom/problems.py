"""Benchmarks with a known interaction graph and a known optimum, for POM optimizers.

``make_problem(name, n, seed)`` returns a :class:`Problem`.  Names: ``onemax``, ``trap3``,
``trap5`` (non-overlapping deceptive traps, pateda ``trap_n``), ``nk3``/``nk5`` (NK-S1
consecutive landscapes with exact chain-DP optimum), ``ising`` (2D open-boundary +-J
spin glass on a ``L x L`` lattice, ``n = L*L``, exact row-DP optimum).  All are maximized.
"""
from dataclasses import dataclass, field
from typing import Callable, Optional, Set, Tuple

import numpy as np


@dataclass
class Problem:
    name: str
    n: int
    fitness: Callable[[np.ndarray], float]
    optimum: float
    true_edges: Set[Tuple[int, int]] = field(default_factory=set)
    opt_solution: Optional[np.ndarray] = None
    instance_seed: Optional[int] = None


def _block_edges(n: int, k: int) -> Set[Tuple[int, int]]:
    return {(i, j) for b in range(0, n, k) for i in range(b, min(b + k, n))
            for j in range(i + 1, min(b + k, n))}


def _onemax(n):
    return Problem("onemax", n, lambda x: float(np.sum(x)), float(n))


def _trap(n, k):
    if n % k:
        raise ValueError(f"n={n} must be a multiple of {k}")
    from pateda.functions.discrete_binary.toy_functions.trap import trap_n

    def f(x):
        return float(trap_n(np.asarray(x, dtype=int), k))
    return Problem(f"trap{k}", n, f, float(n), _block_edges(n, k), np.ones(n, dtype=int))


def _dtrap(n, k, seed):
    """Blocks of ``k`` variables with a random attractor ``a`` (value ``k-1``, slope ``-1`` per bit of
    Hamming distance to ``a``) and a random isolated optimum ``o`` (value ``k``) at distance 2..k-1 from
    ``a``: unlike the trap, the optimum is not the antipode of the attractor."""
    if n % k:
        raise ValueError(f"n={n} must be a multiple of {k}")
    rng = np.random.default_rng(seed)
    nb = n // k
    A = rng.integers(0, 2, (nb, k))
    O = A.copy()
    for b in range(nb):
        d = int(rng.integers(2, k))
        O[b, rng.choice(k, d, replace=False)] ^= 1

    def f(x):
        X = np.asarray(x, dtype=int).reshape(nb, k)
        da = (X != A).sum(axis=1)
        v = (k - 1 - da).astype(float)
        v[(X == O).all(axis=1)] = k
        return float(v.sum())
    return Problem(f"dtrap{k}", n, f, float(n), _block_edges(n, k), O.reshape(-1).astype(int), seed)


def _nk(n, k, seed):
    from pateda.functions.discrete_binary.problems.nk_landscape import generate_nk_s1
    inst = generate_nk_s1(n, k, random_seed=seed, weight_scale=1000.0)

    def f(x):
        return float(inst.evaluate(np.asarray(x, dtype=int)))
    edges = {(i, j) for i in range(n) for j in range(i + 1, min(n, i + k))}
    return Problem(f"nk{k}", n, f, float(inst.optimum), edges,
                   np.asarray(inst.optimum_solution, dtype=int), seed)


def _ising(n, seed):
    L = int(round(np.sqrt(n)))
    if L * L != n:
        raise ValueError("ising needs n = L*L")
    rng = np.random.default_rng(seed)
    Jh = rng.choice([-1.0, 1.0], size=(L, L - 1))   # (r, c)-(r, c+1)
    Jv = rng.choice([-1.0, 1.0], size=(L - 1, L))   # (r, c)-(r+1, c)

    def f(x):
        s = 2.0 * np.asarray(x, dtype=float).reshape(L, L) - 1.0
        return float((Jh * s[:, :-1] * s[:, 1:]).sum() + (Jv * s[:-1, :] * s[1:, :]).sum())

    states = ((np.arange(1 << L)[:, None] >> np.arange(L)[None, :]) & 1) * 2.0 - 1.0  # (2^L, L)
    hor = [(states[:, :-1] * states[:, 1:] * Jh[r]).sum(axis=1) for r in range(L)]
    dp = hor[0].copy()
    back = []
    for r in range(1, L):
        V = (states * Jv[r - 1]) @ states.T                  # V[prev, cur]
        tot = dp[:, None] + V
        arg = tot.argmax(axis=0)
        dp = tot[arg, np.arange(1 << L)] + hor[r]
        back.append(arg)
    cur = int(dp.argmax())
    opt = float(dp[cur])
    rows = [cur]
    for arg in reversed(back):
        cur = int(arg[cur])
        rows.append(cur)
    rows = rows[::-1]
    sol = np.array([[(st >> c) & 1 for c in range(L)] for st in rows], dtype=int).reshape(-1)
    assert abs(f(sol) - opt) < 1e-9
    edges = set()
    for r in range(L):
        for c in range(L):
            i = r * L + c
            if c + 1 < L:
                edges.add((i, i + 1))
            if r + 1 < L:
                edges.add((i, i + L))
    return Problem("ising", n, f, opt, edges, sol, seed)


def _pbo(fid: int, n: int, instance: int = 1):
    """IOH PBO function ``fid`` (1..25) at dimension ``n``; maximized, optimum from IOH
    (``None``-like ``inf`` for LABS is replaced by ``nan``: success is then undefined)."""
    import ioh
    prob = ioh.get_problem(fid, instance, n, ioh.ProblemClass.PBO)
    opt = float(prob.optimum.y)
    if not np.isfinite(opt):
        opt = float("nan")

    def f(x):
        return float(prob(np.asarray(x, dtype=int).tolist()))
    return Problem(f"pbo{fid}" + (f"i{instance}" if instance != 1 else ""), n, f, opt,
                   set(), None, instance)


PROBLEM_NAMES = ("onemax", "trap3", "trap5", "dtrap5", "nk3", "nk5", "ising", "pbo<fid>[i<instance>]", "<name>~p", "<name>~x")


def permuted(p: Problem, seed: int) -> Problem:
    """Same landscape with the variable positions randomly permuted (new variable ``i`` is old
    variable ``perm[i]``): removes any benefit of a sequence/linear coding of the variables."""
    perm = np.random.default_rng(10_000 + seed).permutation(p.n)
    inv = np.argsort(perm)

    def f(x):
        xo = np.empty(p.n, dtype=int)
        xo[perm] = np.asarray(x, dtype=int)
        return p.fitness(xo)
    edges = {(min(int(inv[a]), int(inv[b])), max(int(inv[a]), int(inv[b]))) for a, b in p.true_edges}
    sol = None if p.opt_solution is None else np.asarray(p.opt_solution)[perm]
    return Problem(p.name + "~p", p.n, f, p.optimum, edges, sol, p.instance_seed)


def xored(p: Problem, seed: int) -> Problem:
    """Same landscape with a random subset of the variables recoded (``x_i -> 1 - x_i``): the optimum is
    a random string, so symmetric starts (all-zeros / all-ones, antipodal pairs) get no free hit."""
    mask = np.random.default_rng(20_000 + seed).integers(0, 2, p.n)

    def f(x):
        return p.fitness(np.asarray(x, dtype=int) ^ mask)
    sol = None if p.opt_solution is None else np.asarray(p.opt_solution) ^ mask
    return Problem(p.name + "~x", p.n, f, p.optimum, set(p.true_edges), sol, p.instance_seed)


def make_problem(name: str, n: int, seed: int = 0) -> Problem:
    """``name`` may end in ``~p`` (randomly permuted variable positions) and/or ``~x`` (random recoding
    of the variable values)."""
    name = name.lower()
    if name.endswith("~x"):
        return xored(make_problem(name[:-2], n, seed), seed)
    if name.endswith("~p"):
        return permuted(make_problem(name[:-2], n, seed), seed)
    if name == "onemax":
        return _onemax(n)
    if name.startswith("dtrap"):
        return _dtrap(n, int(name[5:]), seed)
    if name.startswith("trap"):
        return _trap(n, int(name[4:]))
    if name.startswith("nk"):
        return _nk(n, int(name[2:]), seed)
    if name == "ising":
        return _ising(n, seed)
    if name.startswith("pbo"):
        body = name[3:]
        fid, _, inst = body.partition("i")
        return _pbo(int(fid), n, int(inst) if inst else 1)
    raise ValueError(f"unknown problem {name!r}; known: {PROBLEM_NAMES}")
