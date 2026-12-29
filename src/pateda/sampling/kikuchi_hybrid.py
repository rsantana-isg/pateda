"""Hybrid sampler of the MN-EDA (Kikuchi) variant of the JTS family.

* ``SampleKikuchiPartial``: partial sampling on the *regions* of a Kikuchi approximation.  For every
  solution of the population one region is chosen (by normalised entropy of its marginal, as in the
  BN partial samplers) and its configuration is replaced by one drawn from the region marginal
  ``p(x_R)`` that is *different from the current configuration of the solution*.
* ``SampleKikuchiHybrid``: a fraction ``rho`` of the rows are *full* rows obtained with the MN-EDA
  Gibbs sampler (:class:`~pateda.sampling.kikuchi.SampleKikuchi`) started from the current solution
  of the slot (``n_sweeps`` sweeps of the ``n`` variables), the other rows are partial samples.
  Same slot rules as :class:`~pateda.sampling.hybrid_jt.SampleScheduledHybrid` (``full_at``).
"""
from typing import Any, List, Optional

import numpy as np

from pateda.core.components import SamplingMethod
from pateda.core.models import MarkovNetworkModel
from pateda.learning.utils.conversions import find_acc_card, index_convert_card
from pateda.sampling.kikuchi import SampleKikuchi
from pateda.sampling.jts_mpc import JTSBridge
from pateda.sampling.partial import SampleDifferentCliquePartial


_TINY = 1e-300


def gibbs_sweeps(model: MarkovNetworkModel, cardinality, start: np.ndarray, n_sweeps: int,
                 rng: np.random.Generator, random_order: bool = True) -> np.ndarray:
    """``n_sweeps`` Gibbs sweeps of the MN-EDA sampler over the rows of ``start`` (all chains in parallel).

    Same conditional and same random-number sequence as :class:`~pateda.sampling.kikuchi.SampleKikuchi`
    (so the two give identical results for the same ``rng``), but the log-tables ``c_R log p(x_R)`` are
    computed once per call instead of once per variable update."""
    card = np.asarray(cardinality, dtype=int)
    pop = np.array(start, dtype=int, copy=True)
    m, n_vars = pop.shape
    regs = [np.asarray(r, dtype=int) for r in model.structure]
    counts = model.metadata["counting_numbers"]
    regions_of_var = model.metadata["regions_of_var"]
    logt = [int(counts[r]) * np.log(np.asarray(model.parameters[r], dtype=float) + _TINY) for r in range(len(regs))]
    accs = [np.asarray(find_acc_card(len(r), card[r]), dtype=np.int64) for r in regs]
    per_var = []
    for i in range(n_vars):
        items = []
        for r in regions_of_var[i]:
            pos = int(np.where(regs[r] == i)[0][0])
            items.append((regs[r], accs[r], logt[r], accs[r][pos], pos))
        per_var.append(items)
    for _ in range(int(n_sweeps)):
        order = rng.permutation(n_vars) if random_order else np.arange(n_vars)
        for i in order:
            k_i = int(card[i])
            vals = np.arange(k_i)[None, :]
            logits = np.zeros((m, k_i), dtype=float)
            for rv, acc, lt, step, pos in per_var[i]:
                base = pop[:, rv] @ acc - pop[:, i] * step
                logits += lt[base[:, None] + vals * step]
            logits -= logits.max(axis=1, keepdims=True)
            pr = np.exp(logits)
            cdf = np.cumsum(pr / pr.sum(axis=1, keepdims=True), axis=1)
            cdf[:, -1] = 1.0
            pop[:, i] = (rng.random((m, 1)) < cdf).argmax(axis=1)
    return pop


class SampleKikuchiPartial(SamplingMethod):
    """Partial sampling of one Kikuchi region per solution (current configuration forbidden)."""

    def __init__(self, n_samples: int = 100, clique_selection: str = "inv", forbid_current: bool = True,
                 regions: str = "all"):
        if regions not in ("all", "max"):
            raise ValueError("regions must be 'all' or 'max'")
        self.n_samples = int(n_samples)
        # tag names (CS.inv / CS.entropy / CS.uniform) -> names understood by the entropy helper
        self.clique_selection = {"inv": "inv_entropy", "entropy": "entropy"}.get(str(clique_selection), str(clique_selection))
        self.forbid_current = bool(forbid_current)
        self.regions = regions
        self._decode_cache = {}

    def _decode(self, acc, n_cfg):
        """Values of every configuration index of a region; depends only on the accumulated cardinalities and the table size."""
        key = (tuple(int(a) for a in acc), int(n_cfg))
        t = self._decode_cache.get(key)
        if t is None:
            t = np.array([index_convert_card(i, len(acc), acc) for i in range(n_cfg)], dtype=int)
            self._decode_cache[key] = t
        return t

    def sample(self, n_vars, model, cardinality, aux_pop=None, aux_fitness=None, rng=None, **params):
        if rng is None:
            rng = np.random.default_rng()
        if not isinstance(model, MarkovNetworkModel):
            raise TypeError("SampleKikuchiPartial needs a MarkovNetworkModel (MN-EDA)")
        n = int(params.get("n_samples", self.n_samples))
        card = np.asarray(cardinality, dtype=int)
        if aux_pop is None:
            return SampleKikuchi(n_samples=n).sample(n_vars, model, card, rng=rng, n_samples=n)
        pool = np.atleast_2d(np.asarray(aux_pop, dtype=int))
        new_pop = pool[np.arange(n) % pool.shape[0]].copy()

        regs: List[np.ndarray] = [np.asarray(r, dtype=int) for r in model.structure]
        probs = []
        for t in model.parameters:
            t = np.asarray(t, dtype=float)
            probs.append(t / t.sum())
        accs = [find_acc_card(len(r), card[r]) for r in regs]
        sel = SampleDifferentCliquePartial._compute_clique_selection_probs(regs, probs, card, self.clique_selection)
        if sel is None:
            sel = np.ones(len(regs)) / len(regs)
        if self.regions == "max":
            mask = SampleDifferentCliquePartial._maximal_mask(regs)
            sel = sel * mask
            sel = sel / sel.sum()
        chosen = rng.choice(len(regs), size=n, p=sel)
        for r in np.unique(chosen):
            rows = np.flatnonzero(chosen == r)
            cv, acc, p = regs[r], np.asarray(accs[r], dtype=np.int64), probs[r]
            n_cfg = len(p)
            cur = (new_pop[rows][:, cv] @ acc).astype(int)
            if self.forbid_current and n_cfg > 1:
                P = np.tile(p, (len(rows), 1))
                P[np.arange(len(rows)), cur] = 0.0
                tot = P.sum(axis=1)
                dead = tot <= 1e-12                 # all mass on the current configuration (not expected: Laplace)
                if dead.any():
                    P[dead] = 1.0
                    P[np.flatnonzero(dead), cur[dead]] = 0.0
                    tot = P.sum(axis=1)
                cdf = np.cumsum(P / tot[:, None], axis=1)
                cdf[:, -1] = 1.0
                idx = (rng.random((len(rows), 1)) < cdf).argmax(axis=1)
            else:
                cdf = np.cumsum(p)
                cdf[-1] = 1.0
                idx = np.searchsorted(cdf, rng.random(len(rows)), side="right").clip(max=n_cfg - 1)
            vals = self._decode(acc, n_cfg)
            new_pop[np.ix_(rows, cv)] = vals[idx]
        return new_pop


class SampleKikuchiHybrid(SamplingMethod):
    """``rho`` full rows (Gibbs sweeps from the slot's current solution) + partial region rows."""

    def __init__(self, partial: SampleKikuchiPartial, n_samples: int, rho: float = 0.5, n_sweeps: int = 10,
                 full_at: str = "worst", bridge: Optional[JTSBridge] = None):
        if full_at not in ("rand", "worst"):
            raise ValueError("full_at must be 'rand' or 'worst'")
        self.partial = partial
        self.n_samples = int(n_samples)
        self.rho = float(rho)
        self.n_sweeps = int(n_sweeps)
        self.full_at = full_at
        self.bridge = bridge

    def sample(self, n_vars, model, cardinality, aux_pop=None, aux_fitness=None, rng=None, **params):
        if rng is None:
            rng = np.random.default_rng()
        n = int(params.get("n_samples", self.n_samples))
        card = np.asarray(cardinality, dtype=int)
        n_full = int(round(self.rho * n))
        if self.bridge is not None:
            self.bridge.k_used = 1
            self.bridge.rho_used = self.rho
        rows = np.asarray(self.partial.sample(n_vars, model, card, aux_pop=aux_pop, aux_fitness=aux_fitness,
                                              rng=rng, n_samples=n)).astype(int)
        idx = np.empty(0, dtype=int)
        if n_full > 0 and aux_pop is not None:
            if self.full_at == "worst" and aux_fitness is not None:
                f = np.asarray(aux_fitness, dtype=float)
                f = f.mean(axis=1) if f.ndim == 2 else f.reshape(-1)
                idx = np.sort(np.argsort(f[:n], kind="stable")[:n_full])
            else:
                idx = np.sort(rng.choice(n, size=n_full, replace=False))
            pool = np.atleast_2d(np.asarray(aux_pop, dtype=int))
            start = pool[idx % pool.shape[0]]
            rows[idx] = gibbs_sweeps(model, card, start, self.n_sweeps, rng)
        if self.bridge is not None:
            self.bridge.full_idx = idx
        return rows
