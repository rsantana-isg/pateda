"""Readers for the instance files of the P3 / LTGA / hBOA code (instance parity).

These loaders let pateda EDAs and the external P3 / GOMEA programs be compared on
**identical instances** (``ROADMAP`` §6.4).  They are *readers only*: no P3 instance file is
bundled with pateda (the 5000 Ising files, the NK tables ...) -- point the functions at
the files of your own copy of the P3 code (``FastEfficientP3-master/problem_files/``).

Formats (from ``src/Evaluation.cpp`` of FastEfficientP3):

``IsingSpinGlass_pm_<n>_<seed>.txt``  (2-D toroidal +-1 grid)::

    <min_energy> <optimal bitstring>
    <number of coupling edges>
    <i> <j> <w>                       # one line per edge

``NearestNeighborNK_<n>_<k>_<seed>.txt``::

    <minimum> <worst bitstring> <maximum> <best bitstring>
    n rows of 2^(k+1) table values      # row i = contribution of variable i

MAX-3SAT: P3 builds a random *satisfiable* 3-CNF from a C++ ``mt19937`` +
``std::uniform_int_distribution`` stream; that stream is implementation-defined and cannot be
reproduced bit-for-bit from Python.  :func:`generate_satisfiable_3sat` therefore draws the same
*kind* of instance (planted solution, ratio 4.27, P3's sign-option scheme) from a numpy
generator, deterministically from ``(n, ratio, seed)``; to run the **same** clauses in P3,
export the P3 instance as DIMACS and read it with :func:`read_dimacs` (``scripts/p3_maxsat_export``).

Fitness of all three is P3's normalised value in ``[0, 1]`` (1 = optimum), so evaluation
counts and success thresholds are directly comparable.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

__all__ = ["P3Ising", "P3NK", "P3MaxSat", "read_p3_ising", "read_p3_nk", "write_p3_nk",
           "generate_satisfiable_3sat", "read_dimacs", "write_dimacs"]


# --------------------------------------------------------------------------- #
# Ising spin glass
# --------------------------------------------------------------------------- #
@dataclass
class P3Ising:
    n_vars: int
    edge_i: np.ndarray
    edge_j: np.ndarray
    weights: np.ndarray
    min_energy: float
    optimal_solution: np.ndarray
    name: str = "ising"
    precision: Optional[int] = None
    optimum: float = 1.0

    @property
    def n_edges(self) -> int:
        return int(self.edge_i.size)

    def energy(self, population: np.ndarray) -> np.ndarray:
        """``-sum w_ij s_i s_j`` with ``s = 2x - 1`` (P3's convention)."""
        P = np.atleast_2d(np.asarray(population, dtype=np.int64))
        s = 2 * P - 1
        return -np.sum(s[:, self.edge_i] * s[:, self.edge_j] * self.weights, axis=1)

    def evaluate_population(self, population: np.ndarray) -> np.ndarray:
        """P3's normalised fitness ``1 - (E - E_min) / (n_edges - E_min)``."""
        span = float(self.n_edges - self.min_energy)
        f = 1.0 - (self.energy(population) - self.min_energy) / span
        return np.round(f, self.precision) if self.precision is not None else f

    def __call__(self, x: np.ndarray) -> float:
        return float(self.evaluate_population(np.asarray(x))[0])

    def interaction_matrix(self) -> np.ndarray:
        R = np.eye(self.n_vars, dtype=np.int64)
        R[self.edge_i, self.edge_j] = 1
        R[self.edge_j, self.edge_i] = 1
        return R


def read_p3_ising(path: str, n_vars: Optional[int] = None,
                  precision: Optional[int] = None, check: bool = True) -> P3Ising:
    """Read an ``IsingSpinGlass_pm_<n>_<seed>.txt`` file.

    ``n_vars`` defaults to the length of the stored optimal bitstring.  With ``check`` the
    stored optimum must evaluate to fitness 1 (the same sanity check P3 performs).
    """
    with open(path, "r") as fh:
        tok = fh.read().split()
    min_energy = float(tok[0])
    bits = tok[1]
    n = int(n_vars) if n_vars is not None else len(bits)
    n_edges = int(tok[2])
    if len(tok) < 3 + 3 * n_edges:
        raise ValueError(f"{path}: truncated (expected {n_edges} edges)")
    body = np.array(tok[3:3 + 3 * n_edges], dtype=float).reshape(n_edges, 3)
    inst = P3Ising(
        n_vars=n, edge_i=body[:, 0].astype(np.int64), edge_j=body[:, 1].astype(np.int64),
        weights=body[:, 2], min_energy=min_energy,
        optimal_solution=np.array([int(c) for c in bits[:n]], dtype=np.int64),
        name=os.path.splitext(os.path.basename(path))[0], precision=precision)
    if inst.edge_i.max(initial=-1) >= n or inst.edge_j.max(initial=-1) >= n:
        raise ValueError(f"{path}: edge index outside 0..{n - 1}")
    if check and abs(inst.evaluate_population(inst.optimal_solution)[0] - 1.0) > 1e-9:
        raise ValueError(f"{path}: stored optimum does not evaluate to 1 (inconsistent file)")
    return inst


# --------------------------------------------------------------------------- #
# Nearest-neighbour NK
# --------------------------------------------------------------------------- #
@dataclass
class P3NK:
    n_vars: int
    k: int
    table: np.ndarray            # (n_vars, 2^(k+1))
    minimum: float
    maximum: float
    worst_solution: np.ndarray
    best_solution: np.ndarray
    name: str = "nk"
    precision: Optional[int] = None
    optimum: float = 1.0

    def raw(self, population: np.ndarray) -> np.ndarray:
        """Sum over variables of ``table[i][bits of (x_i .. x_{i+k}) mod n]`` (MSB first)."""
        P = np.atleast_2d(np.asarray(population, dtype=np.int64))
        n, k = self.n_vars, self.k
        idx = np.zeros((P.shape[0], n), dtype=np.int64)
        for t in range(k + 1):
            idx = (idx << 1) | P[:, (np.arange(n) + t) % n]
        return self.table[np.arange(n)[None, :], idx].sum(axis=1)

    def evaluate_population(self, population: np.ndarray) -> np.ndarray:
        f = (self.raw(population) - self.minimum) / (self.maximum - self.minimum)
        return np.round(f, self.precision) if self.precision is not None else f

    def __call__(self, x: np.ndarray) -> float:
        return float(self.evaluate_population(np.asarray(x))[0])


def read_p3_nk(path: str, n_vars: int, k: int, precision: Optional[int] = None) -> P3NK:
    """Read a ``NearestNeighborNK_<n>_<k>_<seed>.txt`` table file (``n_vars``, ``k`` given
    by the file name)."""
    with open(path, "r") as fh:
        tok = fh.read().split()
    minimum, worst, maximum, best = float(tok[0]), tok[1], float(tok[2]), tok[3]
    width = 2 << k
    vals = np.array(tok[4:4 + n_vars * width], dtype=float)
    if vals.size != n_vars * width:
        raise ValueError(f"{path}: expected {n_vars}x{width} table values, found {vals.size}")
    return P3NK(n_vars=n_vars, k=k, table=vals.reshape(n_vars, width), minimum=minimum,
                maximum=maximum,
                worst_solution=np.array([int(c) for c in worst[:n_vars]], dtype=np.int64),
                best_solution=np.array([int(c) for c in best[:n_vars]], dtype=np.int64),
                name=os.path.splitext(os.path.basename(path))[0], precision=precision)


def write_p3_nk(inst: P3NK, path: str) -> None:
    """Write a P3-format NK file (used for round-trip tests and to hand pateda-made tables
    to P3)."""
    with open(path, "w") as fh:
        fh.write(f"{inst.minimum} {''.join(map(str, inst.worst_solution))} "
                 f"{inst.maximum} {''.join(map(str, inst.best_solution))}\n")
        for row in inst.table:
            fh.write(" ".join(repr(float(v)) for v in row) + " \n")


# --------------------------------------------------------------------------- #
# Satisfiable MAX-3SAT
# --------------------------------------------------------------------------- #
#: P3's ``sign_options`` (``Evaluation.h``): which literals of a clause are negated
_SIGN_OPTIONS = ((0, 0, 1), (0, 1, 0), (1, 0, 0), (1, 0, 0), (0, 1, 1), (1, 1, 1))


@dataclass
class P3MaxSat:
    n_vars: int
    clauses: np.ndarray                 # (m, 3) 0-based variable indices
    signs: np.ndarray                   # (m, 3) bool: literal is true when x[var] == sign
    planted: Optional[np.ndarray] = None
    name: str = "maxsat"
    optimum: float = 1.0

    @property
    def n_clauses(self) -> int:
        return int(self.clauses.shape[0])

    def evaluate_population(self, population: np.ndarray) -> np.ndarray:
        """Fraction of satisfied clauses (P3's value; 1.0 = all satisfied)."""
        P = np.atleast_2d(np.asarray(population, dtype=np.int64))
        lit = P[:, self.clauses] == self.signs.astype(np.int64)[None, :, :]
        return lit.any(axis=2).mean(axis=1)

    def __call__(self, x: np.ndarray) -> float:
        return float(self.evaluate_population(np.asarray(x))[0])

    def to_pateda_sat(self):
        """The same clauses as a :class:`pateda.functions.discrete_binary.SATInstance`
        (clause = ``(v1, v2, v3, neg1, neg2, neg3)``, 1-based, ``neg=0`` means negated)."""
        from pateda.functions.discrete_binary.problems.sat import SATInstance
        inst = SATInstance()
        inst.n_vars = self.n_vars
        inst.add_formula([tuple(int(v) + 1 for v in c) + tuple(int(s) for s in sg)
                          for c, sg in zip(self.clauses, self.signs)])
        return inst


def generate_satisfiable_3sat(n_vars: int, clause_ratio: float = 4.27,
                              seed: int = 0) -> P3MaxSat:
    """Deterministic planted (always satisfiable) random 3-CNF, P3's scheme (see module doc)."""
    rng = np.random.default_rng(seed)
    n_clauses = int(round(clause_ratio * n_vars))
    planted = rng.integers(0, 2, n_vars)
    options = np.arange(n_vars)
    clauses = np.zeros((n_clauses, 3), dtype=np.int64)
    signs = np.zeros((n_clauses, 3), dtype=bool)
    for i in range(n_clauses):
        sel = _SIGN_OPTIONS[int(rng.integers(len(_SIGN_OPTIONS)))]
        for c in range(3):
            j = int(rng.integers(c, n_vars))             # partial Fisher-Yates: distinct variables
            options[c], options[j] = options[j], options[c]
            clauses[i, c] = options[c]
            signs[i, c] = sel[c] == planted[options[c]]
    return P3MaxSat(n_vars, clauses, signs, planted, name=f"maxsat_{n_vars}_{seed}")


def read_dimacs(path: str) -> P3MaxSat:
    """Read a 3-CNF DIMACS file (e.g. the one exported from P3's generator)."""
    clauses, signs, n = [], [], 0
    with open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line or line[0] in "c%0":
                continue
            if line[0] == "p":
                n = int(line.split()[2])
                continue
            lits = [int(t) for t in line.split() if t != "0"]
            if len(lits) != 3:
                raise ValueError(f"{path}: only 3-CNF is supported, got clause {lits}")
            clauses.append([abs(l) - 1 for l in lits])
            signs.append([l > 0 for l in lits])
    return P3MaxSat(n, np.array(clauses, dtype=np.int64), np.array(signs, dtype=bool),
                    name=os.path.splitext(os.path.basename(path))[0])


def write_dimacs(inst: P3MaxSat, path: str) -> None:
    with open(path, "w") as fh:
        fh.write(f"p cnf {inst.n_vars} {inst.n_clauses}\n")
        for c, s in zip(inst.clauses, inst.signs):
            fh.write(" ".join(str((int(v) + 1) * (1 if sg else -1)) for v, sg in zip(c, s)) + " 0\n")
