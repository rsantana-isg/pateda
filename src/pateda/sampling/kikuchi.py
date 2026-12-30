"""Gibbs sampling from a Kikuchi approximation (MN-EDA sampling step).

Implements §5 of

    R. Santana, "Estimation of Distribution Algorithms with Kikuchi
    Approximations", Evolutionary Computation 13(1):67-97, 2005.
    (docs/papers_for_PROBLEMS/Kikuchi/LastKikuchiLast.pdf)

The Kikuchi approximation ``k(x) = prod_R p(x_R)**c_R`` (Eq. 3) is **not** a
normalized probability distribution and its partition function is intractable, so
the paper samples from the normalized ``p~(x) = k(x)/Z`` with the **Gibbs sampler**,
exploiting the local Markov property that ``k`` satisfies (Theorem 4): each variable
is independent of the rest given its closure. The Gibbs full conditional (Theorem 3,
Eq. 15) depends only on the regions that contain ``X_i``:

    k(x_i | x_{-i})  proportional to  prod_{R : i in R} p(x_R) ** c_R ,

normalized over the domain of ``X_i``. Because the counting numbers ``c_R`` can be
negative, this is computed in log space and turned into probabilities by a softmax.

This is therefore an **approximate sampler** (MCMC): it draws from ``p~(x)`` in the
limit of long chains, not exactly. The implementation reuses the MOA fast-Gibbs
lesson (Problem P8): all ``n_samples`` chains are advanced **in parallel** with
numpy, one variable at a time. See ``docs/kikuchi_implementation_notes.md``.
"""

from typing import Any, Optional

import numpy as np

from pateda.core.components import SamplingMethod
from pateda.core.models import Model, MarkovNetworkModel
from pateda.learning.utils.conversions import find_acc_card

try:
    from pateda._accelerated import has_c_gibbs, c_gibbs
except ImportError:                                         # pragma: no cover
    has_c_gibbs = lambda: False
    c_gibbs = None

_TINY = 1e-12


def _flatten_regions(model: MarkovNetworkModel, cardinality: np.ndarray):
    """Flat arrays for the compiled Gibbs kernel (``c_gibbs.c_kikuchi_gibbs``): region variable
    lists and accumulated cardinalities, ``log(table + tiny)``, counting numbers and, per
    variable, the regions containing it with the variable's position inside each."""
    cardinality = np.asarray(cardinality, dtype=np.int64)
    regions = [np.asarray(r, dtype=np.int64) for r in model.structure]
    tables = model.parameters
    counts = model.metadata["counting_numbers"]
    regions_of_var = model.metadata["regions_of_var"]
    n_vars = len(regions_of_var)
    reg_off, tab_off = [0], [0]
    reg_vars, reg_acc, log_tab = [], [], []
    for r, rv in enumerate(regions):
        reg_vars.append(rv)
        reg_acc.append(np.asarray(find_acc_card(len(rv), cardinality[rv]), dtype=np.int64))
        t = np.log(np.asarray(tables[r], dtype=float).ravel(order="F") + _TINY)
        log_tab.append(t)
        reg_off.append(reg_off[-1] + len(rv))
        tab_off.append(tab_off[-1] + len(t))
    vr_off, vr_region, vr_pos = [0], [], []
    for i in range(n_vars):
        for r in regions_of_var[i]:
            vr_region.append(int(r))
            vr_pos.append(int(np.where(regions[r] == i)[0][0]))
        vr_off.append(len(vr_region))
    cat = lambda xs, dt: np.ascontiguousarray(np.concatenate(xs) if xs else np.zeros(0), dtype=dt)
    return (np.ascontiguousarray(cardinality), np.asarray(reg_off, dtype=np.int64), cat(reg_vars, np.int64),
            cat(reg_acc, np.int64), np.asarray(tab_off, dtype=np.int64), cat(log_tab, np.float64),
            np.ascontiguousarray([float(c) for c in counts], dtype=np.float64),
            np.asarray(vr_off, dtype=np.int64), np.asarray(vr_region, dtype=np.int64),
            np.asarray(vr_pos, dtype=np.int64))


def _region_index_tables(model: MarkovNetworkModel, cardinality: np.ndarray):
    """Precompute, per variable ``i``, the list of regions containing ``i`` with the
    data needed to evaluate the Gibbs conditional: (region_vars, acc, table, c_R,
    position_of_i_in_region)."""
    cardinality = np.asarray(cardinality, dtype=int)
    regions = model.structure
    tables = model.parameters
    counts = model.metadata["counting_numbers"]
    regions_of_var = model.metadata["regions_of_var"]
    n_vars = len(regions_of_var)

    per_var = [[] for _ in range(n_vars)]
    acc_cache = [find_acc_card(len(np.asarray(regions[r])),
                               cardinality[np.asarray(regions[r], dtype=int)])
                 for r in range(len(regions))]
    for i in range(n_vars):
        for r in regions_of_var[i]:
            rv = np.asarray(regions[r], dtype=int)
            pos = int(np.where(rv == i)[0][0])
            per_var[i].append((rv, acc_cache[r], np.asarray(tables[r], float),
                               int(counts[r]), pos))
    return per_var


def kikuchi_logscore(model: MarkovNetworkModel, X: np.ndarray,
                     cardinality: Optional[np.ndarray] = None) -> np.ndarray:
    """Log of the (unnormalized) Kikuchi value ``log k(x) = sum_R c_R log p(x_R)``
    for each row of ``X`` (paper Eq. 3). Used as the component "likelihood" in the
    mixture-of-Kikuchi EM E-step (which, per the mixtures paper, uses the raw
    Kikuchi values)."""
    X = np.asarray(X, dtype=int)
    if cardinality is None:
        cardinality = np.asarray(model.metadata["cardinality"], dtype=int)
    regions = model.structure
    tables = model.parameters
    counts = model.metadata["counting_numbers"]
    out = np.zeros(X.shape[0], dtype=float)
    for r in range(len(regions)):
        rv = np.asarray(regions[r], dtype=int)
        acc = find_acc_card(len(rv), np.asarray(cardinality)[rv])
        idx = (X[:, rv] @ acc).astype(int)
        out += int(counts[r]) * np.log(np.asarray(tables[r], float)[idx] + _TINY)
    return out


class SampleKikuchi(SamplingMethod):
    """Gibbs sampler for a Kikuchi approximation (MN-EDA), vectorized over chains.

    Parameters
    ----------
    n_samples : int
        Number of individuals to generate.
    n_iterations : int, optional
        Total Gibbs sweeps per chain. If ``None`` use ``IT * n_vars * ln(n_vars)``
        (the MOA schedule; ``Cy`` cycles of ``n`` updates in the paper).
    IT : int
        Iteration factor for the auto schedule.
    random_order : bool
        Random (paper ``VS=0``) vs fixed (``VS=1``) visitation scheme.
    use_c : bool
        **Opt-in** (default ``False``).  Run the chains in the compiled kernel
        (``c_gibbs.c_kikuchi_gibbs``) when available: every chain is advanced independently, with
        its own visiting order and random stream, entirely in C (OpenMP over chains).  The NumPy
        path advances all chains together with one shared visiting order per sweep.  Both sample
        the same limiting distribution, but their random streams differ, so the compiled path is
        not the default: ``kikuchi_hybrid.gibbs_sweeps`` and the seeded Kikuchi algorithms
        (``MNEDA``, the mixtures) are documented to reproduce the NumPy stream exactly.
    """

    def __init__(self, n_samples: int, n_iterations: Optional[int] = None,
                 IT: int = 4, random_order: bool = True, use_c: bool = False):
        self.n_samples = int(n_samples)
        self.n_iterations = n_iterations
        self.IT = int(IT)
        self.random_order = bool(random_order)
        self.use_c = bool(use_c)

    @staticmethod
    def _vectorized_choice(probs, rng):
        cdf = np.cumsum(probs, axis=1)
        cdf[:, -1] = 1.0
        r = rng.random((probs.shape[0], 1))
        return (r < cdf).argmax(axis=1)

    def sample(self, n_vars: int, model: Model, cardinality: np.ndarray,
               aux_pop: Optional[np.ndarray] = None,
               aux_fitness: Optional[np.ndarray] = None,
               rng: Optional[np.random.Generator] = None, **params: Any) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()
        if not isinstance(model, MarkovNetworkModel):
            raise TypeError("SampleKikuchi requires a MarkovNetworkModel (MN-EDA).")
        cardinality = np.asarray(cardinality, dtype=int)
        m = int(params.get("n_samples", self.n_samples))
        if self.n_iterations is None:
            n_iters = max(1, int(self.IT * n_vars * np.log(max(2, n_vars))))
        else:
            n_iters = int(self.n_iterations)

        init_pop = params.get("init_pop")
        if init_pop is not None:
            # chains start from the given solutions (e.g. the current population) instead of random ones
            pop = np.array(init_pop, dtype=int, copy=True)
            if pop.ndim != 2 or pop.shape[1] != n_vars:
                raise ValueError(
                    f"init_pop must have shape (m, {n_vars}), got {pop.shape}"
                )
            if pop.size > 0 and (np.any(pop < 0) or np.any(pop >= cardinality[None, :])):
                raise ValueError("init_pop contains values outside [0, cardinality)")
            m = pop.shape[0]
        else:
            # Initial state (paper In=0: random).
            pop = np.empty((m, n_vars), dtype=int)
            for j in range(n_vars):
                pop[:, j] = rng.integers(0, int(cardinality[j]), size=m)

        if self.use_c and has_c_gibbs() and hasattr(c_gibbs, "c_kikuchi_gibbs"):
            pop = np.ascontiguousarray(pop, dtype=np.int64)
            c_gibbs.c_kikuchi_gibbs(pop, *_flatten_regions(model, cardinality), int(n_iters),
                                    bool(self.random_order), int(rng.integers(1, 2 ** 62)))
            return pop

        per_var = _region_index_tables(model, cardinality)

        for _ in range(n_iters):
            order = (rng.permutation(n_vars) if self.random_order
                     else np.arange(n_vars))
            for i in order:
                k_i = int(cardinality[i])
                # logits[:, v] = sum_{R ni i} c_R * log p(x_R with x_i = v)
                logits = np.zeros((m, k_i), dtype=float)
                for rv, acc, table, c_R, pos in per_var[i]:
                    cfg = pop[:, rv]                      # (m, |R|), current config
                    base = cfg @ acc - cfg[:, pos] * acc[pos]      # index with i=0
                    # index for each candidate value v of X_i (m, k_i)
                    idx_all = base[:, None] + np.arange(k_i)[None, :] * acc[pos]
                    logits += c_R * np.log(table[idx_all] + _TINY)
                logits -= logits.max(axis=1, keepdims=True)         # softmax (stable)
                probs = np.exp(logits)
                probs /= probs.sum(axis=1, keepdims=True)
                pop[:, i] = self._vectorized_choice(probs, rng)
        return pop
