"""Sampling methods and shared bridge for the TriModel ensemble.

Implements three budget allocation rules:
1. 'uniform' (or 'uni'): equal split (N // 3, with remainder distributed evenly)
2. 'improvement' (aliases 'worst_improvement', 'worst', 'succ', 'imp'; tag SPLIT.improvement): proportional to the
   proportion of solutions sampled by each model in all previous generations that improved on the threshold fitness of the
   population of that generation (default threshold: the mean fitness of the best half of the previous population, tag TT.mean_best;
   TT.worst: its worst fitness, the original definition that gave the rule its former name 'worst_improvement').
3. 'correlation' (or 'corr'): proportional to the Spearman rank correlation
   between each model's predicted log-probability and solution fitness on the
   selected population.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from pateda.core.components import SamplingMethod
from pateda.sampling.bayesian_network import SampleBayesianNetwork
from pateda.learning.tri_model import TriModel


@dataclass
class TriModelBridge:
    """State bridge between TriModel learner, sampler, and replacement."""
    model_ref: Optional[TriModel] = None
    sel_pop: Optional[np.ndarray] = None
    corr_weights: Optional[np.ndarray] = None
    total_sampled: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=int))
    total_improved: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=int))
    last_alloc: Optional[List[int]] = None
    last_slices: Optional[List[Tuple[int, int]]] = None
    last_worst_fitness: Optional[float] = None
    last_threshold: Optional[float] = None
    last_alloc_full: Optional[List[int]] = None     # per model: rows drawn from the full model (hybrid mode)
    last_alloc_part: Optional[List[int]] = None     # per model: rows with one clique re-sampled (hybrid mode)
    last_mpc_added: List[int] = field(default_factory=lambda: [0, 0, 0])    # per model: 1 if its MPC was put among the offspring this generation
    last_mpc_inpop: List[int] = field(default_factory=lambda: [0, 0, 0])    # per model: 1 if its MPC was already in the population (not added)
    last_mpc_dup: List[int] = field(default_factory=lambda: [0, 0, 0])      # per model: 1 if its MPC equalled the MPC of an earlier model (not added)
    total_mpc_added: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=int))
    generation: int = 0
    best_so_far: Optional[float] = None
    trace: List[Dict[str, Any]] = field(default_factory=list)
    learn_trace: List[Dict[str, Any]] = field(default_factory=list)


def _allocate_proportional(n_samples: int, weights: np.ndarray, min_floor: int = 1) -> List[int]:
    """Largest remainder (Hare-Niemeyer) allocation with a minimum floor per model."""
    weights = np.asarray(weights, dtype=float)
    k = len(weights)
    if min_floor * k > n_samples:
        q, r = divmod(n_samples, k)
        return [q + (1 if i < r else 0) for i in range(k)]

    w_sum = weights.sum()
    if w_sum <= 0:
        w_norm = np.full(k, 1.0 / k)
    else:
        w_norm = weights / w_sum

    rem_samples = n_samples - k * min_floor
    exact = rem_samples * w_norm
    base = np.floor(exact).astype(int)
    rem = rem_samples - int(base.sum())
    frac = exact - base
    order = np.argsort(-frac)
    for i in order[:rem]:
        base[i] += 1
    return [int(x) for x in (base + min_floor)]


class SampleTriModel(SamplingMethod):
    """Sampler dividing the offspring budget among the (active) ensemble models.

    ``members``: indices of the active models (0 univariate, 1 connected tree, 2 JT scaffold); the split rules act on the active models
    only, inactive ones get no offspring.  ``mode='full'``: every offspring is a row of the model's full distribution.  ``mode='hyb'``
    (hybrid): a fraction ``rho`` of the rows are full rows and the others are *partial* rows -- a parent is copied and one family
    {Pa(v), v} of the model is re-sampled (inverse-entropy choice, current configuration forbidden); the split decides how many rows of
    each kind every model produces.  As in rtr+hyb50w the parents of the partial rows are the population members that are not in the
    worst ``n_full`` slots (the full rows take the place of the worst solutions), one parent per partial row."""

    def __init__(self, n_samples: int, bridge: TriModelBridge, split_rule: str = "uniform",
                 min_floor: int = 1, members=(0, 1, 2), mode: str = "full", rho: float = 0.5, mpc: bool = False,
                 model_rhos: Optional[Sequence[float]] = None):
        self.n_samples = int(n_samples)
        self.bridge = bridge
        self.members = tuple(sorted(int(m) for m in members))
        if not self.members or any(m not in (0, 1, 2) for m in self.members):
            raise ValueError("members must be a non-empty subset of {0, 1, 2}")
        if mode not in ("full", "hyb"):
            raise ValueError("mode must be 'full' or 'hyb'")
        self.mode = mode
        self.mpc = bool(mpc)
        self.rho = float(rho)
        self.model_rhos = [float(r) for r in model_rhos] if model_rhos is not None else None
        self._partial = None
        rule = str(split_rule).lower()
        if rule in ("uniform", "uni"):
            self.split_rule = "uniform"
        elif rule in ("improvement", "worst_improvement", "worst", "succ", "imp"):
            self.split_rule = "improvement"
        elif rule in ("correlation", "corr"):
            self.split_rule = "correlation"
        else:
            raise ValueError(f"Unknown split_rule: {split_rule!r}. Expected uniform, "
                             f"improvement, or correlation.")
        self.min_floor = int(min_floor)
        self.bn_sampler = SampleBayesianNetwork(n_samples=1)

    def determine_allocation(self, n_samples: int) -> List[int]:
        """Rows per model (length 3, zeros for the models that are not active)."""
        act = list(self.members)
        k = len(act)

        def uniform():
            q, r = divmod(n_samples, k)
            return [q + (1 if i < r else 0) for i in range(k)]

        if self.split_rule == "uniform" or k == 1:
            sub = uniform()
        elif self.split_rule == "improvement":
            tot_samp = self.bridge.total_sampled[act]
            tot_imp = self.bridge.total_improved[act]
            if tot_samp.sum() == 0:
                sub = uniform()                                    # generation 0: uniform
            else:
                rates = np.zeros(k, dtype=float)
                for i in range(k):
                    if tot_samp[i] > 0:
                        rates[i] = float(tot_imp[i]) / float(tot_samp[i])
                sub = uniform() if rates.sum() <= 0 else _allocate_proportional(n_samples, rates, min_floor=self.min_floor)
        elif self.split_rule == "correlation":
            corr = self.bridge.corr_weights
            w = None if corr is None else np.asarray(corr, dtype=float)[act]
            sub = uniform() if (w is None or w.sum() <= 0) else _allocate_proportional(n_samples, w, min_floor=self.min_floor)
        else:
            raise RuntimeError(f"Unhandled split rule: {self.split_rule}")
        alloc = [0, 0, 0]
        for i, m in enumerate(act):
            alloc[m] = int(sub[i])
        return alloc

    def _model_mpcs(self, n_vars, sub_models, cardinality, aux_pop, alloc):
        """Exact MPC of every active model that is new: ``{model index: configuration}``.

        A model's MPC is skipped when it is already a member of the current population or equals the MPC of an earlier model (order: univariate, tree,
        scaffold); the flags are published in the bridge.  The MPC comes from ``mpc_from_bn`` (exact junction-tree max-product; for the univariate model
        and the tree it is exact and takes milliseconds)."""
        from pateda.sampling.bounded_bn_mpc import mpc_from_bn
        b = self.bridge
        b.last_mpc_added, b.last_mpc_inpop, b.last_mpc_dup = [0, 0, 0], [0, 0, 0], [0, 0, 0]
        pop = None if aux_pop is None else np.asarray(aux_pop, dtype=int)
        out = {}
        for m in self.members:
            if alloc[m] < 1:
                continue
            x = np.asarray(mpc_from_bn(n_vars, sub_models[m], cardinality)).astype(int).reshape(-1)
            if pop is not None and bool((pop == x).all(axis=1).any()):
                b.last_mpc_inpop[m] = 1
            elif any(bool((x == y).all()) for y in out.values()):
                b.last_mpc_dup[m] = 1
            else:
                out[m] = x
                b.last_mpc_added[m] = 1
                b.total_mpc_added[m] += 1
        return out

    def _hybrid_counts(self, alloc: List[int]) -> Tuple[List[int], List[int]]:
        """Full / partial rows per model: ``round(rho * n)`` full rows in total, spread over the models in proportion to their share."""
        if getattr(self, "model_rhos", None) is not None:
            full = [int(round(float(self.model_rhos[i]) * alloc[i])) for i in range(3)]
            full = [min(alloc[i], max(0, full[i])) for i in range(3)]
            part = [alloc[i] - full[i] for i in range(3)]
            return full, part
        n = int(sum(alloc))
        f_tot = int(round(self.rho * n))
        if f_tot <= 0:
            full = [0, 0, 0]
        elif f_tot >= n:
            full = list(alloc)
        else:
            full = _allocate_proportional(f_tot, np.asarray(alloc, dtype=float), min_floor=0)
            over = 0
            for i in range(3):                                      # a model cannot produce more full rows than rows
                if full[i] > alloc[i]:
                    over += full[i] - alloc[i]
                    full[i] = alloc[i]
            for i in sorted(range(3), key=lambda j: -(alloc[j] - full[j])):
                take = min(over, alloc[i] - full[i])
                full[i] += take
                over -= take
        return full, [alloc[i] - full[i] for i in range(3)]

    def sample(self, n_vars: int, model: Any, cardinality: np.ndarray,
               aux_pop: Optional[np.ndarray] = None,
               aux_fitness: Optional[np.ndarray] = None,
               rng: Optional[np.random.Generator] = None,
               **params: Any) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()

        if not isinstance(model, TriModel):
            raise TypeError(f"SampleTriModel expects TriModel, got {type(model).__name__}")

        n_samples = params.get("n_samples", self.n_samples)
        alloc = self.determine_allocation(n_samples)

        s0 = (0, alloc[0])
        s1 = (alloc[0], alloc[0] + alloc[1])
        s2 = (alloc[0] + alloc[1], n_samples)
        self.bridge.last_alloc = list(alloc)
        self.bridge.last_slices = [s0, s1, s2]

        if aux_fitness is not None and len(aux_fitness) > 0:
            self.bridge.last_worst_fitness = float(np.min(np.ravel(aux_fitness)))

        chunks = []
        sub_models = [model.univariate, model.tree, model.scaffold]
        # MPC mode: the exact MPC of each model takes one of that model's offspring slots (so the number of evaluations per generation is unchanged and the
        # per-model slices stay valid); the other rows of the model are sampled as usual.
        mpcs = self._model_mpcs(n_vars, sub_models, cardinality, aux_pop, alloc) if self.mpc else {}
        if self.mode == "hyb" and aux_pop is not None:
            full, part = self._hybrid_counts(alloc)
            for m_idx in mpcs:                                     # the MPC replaces a full row (or a partial row if the model has no full row)
                if full[m_idx] > 0:
                    full[m_idx] -= 1
                else:
                    part[m_idx] -= 1
            self.bridge.last_alloc_full, self.bridge.last_alloc_part = list(full), list(part)
            pool = np.asarray(aux_pop, dtype=int)
            f = None if aux_fitness is None else np.asarray(aux_fitness, dtype=float)
            f = None if f is None else (f.mean(axis=1) if f.ndim == 2 else f.reshape(-1))
            n_part = int(sum(part))
            if f is not None and len(f) == pool.shape[0] and n_part <= pool.shape[0]:
                order = np.argsort(-f, kind="stable")                # best first: the full rows take the worst slots
                parents = pool[order[:n_part]]
            else:
                parents = pool[rng.integers(0, pool.shape[0], size=n_part)]
            parents = parents[rng.permutation(n_part)] if n_part > 0 else parents
            if self._partial is None:
                from pateda.sampling.partial import SampleInvEntropyCliquePartial
                self._partial = SampleInvEntropyCliquePartial(n_samples=1, k=1, forbid_current=True)
            used = 0
            for m_idx in range(3):
                parts = [mpcs[m_idx].reshape(1, n_vars)] if m_idx in mpcs else []
                if full[m_idx] > 0:
                    parts.append(self.bn_sampler.sample(n_vars, sub_models[m_idx], cardinality, n_samples=full[m_idx], rng=rng))
                if part[m_idx] > 0:
                    par = parents[used:used + part[m_idx]]
                    used += part[m_idx]
                    parts.append(np.asarray(self._partial.sample(n_vars, sub_models[m_idx], cardinality, aux_pop=par, rng=rng,
                                                                 n_samples=part[m_idx], k=1)).astype(int))
                chunks.append(np.vstack(parts) if parts else np.zeros((0, n_vars), dtype=int))
            return np.vstack(chunks)
        self.bridge.last_alloc_full, self.bridge.last_alloc_part = list(alloc), [0, 0, 0]
        for m_idx in range(3):
            count = alloc[m_idx] - (1 if m_idx in mpcs else 0)
            if m_idx in mpcs:
                chunks.append(mpcs[m_idx].reshape(1, n_vars))
            if count > 0:
                sub_pop = self.bn_sampler.sample(
                    n_vars, sub_models[m_idx], cardinality, n_samples=count, rng=rng
                )
                chunks.append(sub_pop)
            elif m_idx not in mpcs:
                chunks.append(np.zeros((0, n_vars), dtype=int))

        return np.vstack(chunks)
