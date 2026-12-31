"""Operator-coverage hybrid action space (change request R1).

Extends the hybrid space of :mod:`pateda.rl.hybrid` (9 categorical + 4 continuous heads, including
the restart head and the clique-size head ``K`` of the structured models) with the operators the
EDA-vs-P3 campaign shows to matter:

====================  ======  ===============================================================
head                  kind    meaning
====================  ======  ===============================================================
``guided_hc``         0 / 1   model-guided first-improvement hill climbing of the best
                              ``hc_fraction`` of the population after the generation
                              (:class:`pateda.local_optimization.GuidedHC`)
``dedupe``            0 / 1   replace sampled solutions that were already evaluated by an unseen
                              neighbour (:class:`pateda.mutation.NoveltyMutation` logic)
``partial``           0 / 1   partial sampling: every offspring keeps its parent's genes except
                              a ``partial_fraction`` of positions drawn from the model
``hc_fraction``       cont.   fraction of the population climbed, [0.02, 0.5] log-scale;
                              active only when ``guided_hc`` = 1
``partial_fraction``  cont.   fraction of positions resampled, [0.05, 0.5]; active only when
                              ``partial`` = 1
====================  ======  ===============================================================

Flat action: ``[12 discrete ints] + [6 floats in [-1, 1]]`` (or ``{"discrete", "continuous"}``).
**Validity masking** is kept: the continuous heads of a disabled operator are inactive (reported
in ``info["inactive"]``, excluded from the policy gradient by :data:`OPS_SPEC`), and the gated
heads of the base space are zeroed as before.  The operators spend evaluations through the
environment's counter, so an evaluation budget (``eval_budget``, ``unique_evals``) accounts for
them; ``dedupe`` is a no-op cost-wise in a unique-evaluation episode only when it removes
duplicates the memo would have answered for free, and saves nothing there -- it matters when the
episode counts every request (``unique_evals=False``).

The environment is binary-only (``GuidedHC`` and the novelty repair flip bits).  Train it with
:class:`pateda.rl.hybrid_agent.HybridPPO` passing ``spec=OPS_SPEC``.
"""
from typing import Dict, List

import numpy as np

import gymnasium  # noqa: F401  (the env needs it)
from gymnasium import spaces

from pateda.local_optimization import GuidedHC
from pateda.mutation import NoveltyMutation
from pateda.rl import hybrid as H
from pateda.rl.descriptors import N_DESCRIPTORS_EVALS, N_DESCRIPTORS_EXT
from pateda.selection.weighting import compute_selection_probabilities

OPS_HEAD_NAMES = H.HYB_HEAD_NAMES + ["guided_hc", "dedupe", "partial"]
OPS_HEAD_SIZES = list(H.HYB_HEAD_SIZES) + [2, 2, 2]
H_HC, H_DEDUPE, H_PARTIAL = H.N_DISCRETE, H.N_DISCRETE + 1, H.N_DISCRETE + 2
N_DISC = len(OPS_HEAD_SIZES)

OPS_CONT_NAMES = H.CONT_NAMES + ["hc_fraction", "partial_fraction"]
N_CONT_OPS = len(OPS_CONT_NAMES)
OPS_CONT_LOW = np.concatenate([H.CONT_LOW, [0.02, 0.05]])
OPS_CONT_HIGH = np.concatenate([H.CONT_HIGH, [0.5, 0.5]])
OPS_CONT_LOG = np.concatenate([H.CONT_LOG, [True, False]])

_OPS_SPEC_CACHE = None


def _ops_cont_mask(d):
    import torch
    m = torch.ones(d.shape[0], N_CONT_OPS, device=d.device)
    m[:, 2] = (d[:, H.H_WEIGHTING] == H.BOLTZMANN_IDX).float()
    m[:, 3] = (d[:, H.H_MODEL] == H.MNFDA_IDX).float()
    m[:, 4] = (d[:, H_HC] == 1).float()
    m[:, 5] = (d[:, H_PARTIAL] == 1).float()
    return m


def __getattr__(name: str):
    """Lazily expose ``OPS_SPEC`` so importing :mod:`pateda.rl.hybrid_ops` does not pull PyTorch."""
    global _OPS_SPEC_CACHE
    if name == "OPS_SPEC":
        if _OPS_SPEC_CACHE is None:
            from pateda.rl.hybrid_agent import HybridSpec, DEFAULT_SPEC
            _OPS_SPEC_CACHE = HybridSpec(
                head_sizes=OPS_HEAD_SIZES, n_cont=N_CONT_OPS,
                gates=DEFAULT_SPEC.gates, cont_mask=_ops_cont_mask)
        return _OPS_SPEC_CACHE
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def decode_ops_continuous(u) -> Dict[str, float]:
    """Map ``u in [-1, 1]^6`` (clipped) to the physical values of the six continuous heads."""
    u = np.clip(np.asarray(u, dtype=float).ravel(), -1.0, 1.0)
    if u.size != N_CONT_OPS:
        raise ValueError(f"expected {N_CONT_OPS} continuous values, got {u.size}")
    t = (u + 1.0) / 2.0
    lo, hi = OPS_CONT_LOW, OPS_CONT_HIGH
    return {n: float(np.exp(np.log(lo[i]) + t[i] * (np.log(hi[i]) - np.log(lo[i])))
                     if OPS_CONT_LOG[i] else lo[i] + t[i] * (hi[i] - lo[i]))
            for i, n in enumerate(OPS_CONT_NAMES)}


def split_ops_action(action):
    """``(discrete list of 12, continuous array of 6)`` from a flat vector or a dict; the gated
    heads of the base space are zeroed when inactive."""
    if isinstance(action, dict):
        d, c = action["discrete"], action["continuous"]
    else:
        arr = np.asarray(action, dtype=float).ravel()
        if arr.size != N_DISC + N_CONT_OPS:
            raise ValueError(f"flat action must have {N_DISC + N_CONT_OPS} entries, got {arr.size}")
        d, c = arr[:N_DISC], arr[N_DISC:]
    d = np.asarray(d).ravel()
    if not np.all(np.equal(np.mod(d, 1), 0)):
        raise ValueError("discrete heads must be integers")
    d = d.astype(int)
    if d.size != N_DISC:
        raise ValueError(f"expected {N_DISC} discrete heads, got {d.size}")
    for i in range(H.N_DISCRETE, N_DISC):
        if d[i] not in (0, 1):
            raise ValueError(f"discrete head {i} ({OPS_HEAD_NAMES[i]}) must be 0 or 1")
    base = H.sanitize_discrete(d[:H.N_DISCRETE])
    return base + [int(x) for x in d[H.N_DISCRETE:]], np.asarray(c, dtype=float).ravel()


def ops_active_mask(d) -> np.ndarray:
    """Boolean mask over the six continuous heads that influence the generation."""
    base = H.active_continuous(d[:H.N_DISCRETE])
    return np.concatenate([base, [d[H_HC] == 1, d[H_PARTIAL] == 1]])


def partial_resample(parents: np.ndarray, sampled: np.ndarray, frac: float,
                     rng: np.random.Generator) -> np.ndarray:
    """Partial sampling: each offspring is a random parent with a ``frac`` share of its
    positions replaced by the model-sampled values."""
    child = parents[rng.integers(0, len(parents), len(sampled))].copy()
    mask = rng.random(sampled.shape) < frac
    child[mask] = sampled[mask]
    return child


class _SeenView:
    """Adapter that lets :class:`NoveltyMutation` query the env's set of evaluated solutions."""
    archive = True

    def __init__(self, env):
        self.env = env

    def seen(self, x) -> bool:
        return np.ascontiguousarray(x, dtype=np.int64).tobytes() in self.env._seen


class OperatorHybridEnv(H.HybridFactoredEDAEnv):
    """:class:`HybridFactoredEDAEnv` with the guided-HC, de-duplication and partial-sampling
    operators (see the module docstring)."""

    track_seen = True

    def __init__(self, hc_trunc: float = 0.3, novelty_max_flips: int = 8, **kwargs):
        super().__init__(**kwargs)
        self.hc_trunc = float(hc_trunc)
        self._novelty = NoveltyMutation(max_flips=novelty_max_flips)
        self.action_space = spaces.Dict({
            "discrete": spaces.MultiDiscrete(OPS_HEAD_SIZES),
            "continuous": spaces.Box(-1.0, 1.0, shape=(N_CONT_OPS,), dtype=np.float32)})
        self._ops = {"hc": 0.0, "dedupe": False, "partial": 0.0}
        self.op_stats = {"hc_evals": 0, "repaired": 0}

    def reset(self, *, seed=None, options=None):
        self.op_stats = {"hc_evals": 0, "repaired": 0}
        self._novelty.reset()
        return super().reset(seed=seed, options=options)

    # -- one generation with the extra operators --------------------------------
    def _run_generation(self, recipe):
        ops = self._ops
        sel_pop, sel_f = recipe.selection.select(self.pop, self.fit, rng=self.rng,
                                                 **recipe.selection_params)
        p = compute_selection_probabilities(sel_f, mode=recipe.selection_weighting,
                                            beta=recipe.weighting_beta)
        lp = dict(recipe.learning_params)
        if p is not None:
            lp["p"] = p
        if getattr(recipe.learning, "accepts_rng", False) and "rng" not in lp:
            lp["rng"] = self.rng
        model = recipe.learning.learn(self.state.gen, self.n, self.card, sel_pop, sel_f, **lp)
        sp = dict(recipe.sampling_params)
        sp.setdefault("n_samples", self.pop_size)
        new_pop = np.asarray(recipe.sampling.sample(self.n, model, self.card, self.pop, self.fit,
                                                    rng=self.rng, **sp), dtype=int)
        if ops["partial"] > 0:
            new_pop = partial_resample(sel_pop, new_pop, ops["partial"], self.rng)
        if ops["dedupe"]:
            before = self._novelty.repaired
            new_pop = self._novelty.mutate(self.n, self.card, new_pop, rng=self.rng,
                                           archive=_SeenView(self))
            self.op_stats["repaired"] += self._novelty.repaired - before
        new_fit = self._evaluate(new_pop)
        if recipe.replacement is not None:
            self.pop, self.fit = recipe.replacement.replace(self.pop, self.fit, new_pop, new_fit,
                                                            rng=self.rng, **recipe.replacement_params)
        else:
            self.pop, self.fit = new_pop, new_fit
        if ops["hc"] > 0 and self.evals < self.evals_budget:
            rem = max(0, int(self.evals_budget) - self.evals)
            if rem > 0:
                n0 = self.evals
                n_climb = max(1, int(len(self.pop) * ops["hc"]))
                if rem < n_climb:
                    eff_frac = min(ops["hc"], rem / max(1, len(self.pop)))
                    cap = 1
                else:
                    eff_frac = ops["hc"]
                    cap = rem // n_climb
                hc = GuidedHC(frac=max(eff_frac, 1.0 / max(1, len(self.pop))),
                              trunc=self.hc_trunc, max_evals_per_sol=max(1, cap))
                self.pop, self.fit = hc.optimize(self.pop, self.fit, self._evaluate_one, self.card,
                                                 rng=self.rng)
                self.op_stats["hc_evals"] += self.evals - n0

    def step(self, action):
        d, u = split_ops_action(action)
        c = decode_ops_continuous(u)
        self._ops = {"hc": c["hc_fraction"] if d[H_HC] else 0.0,
                     "dedupe": bool(d[H_DEDUPE]),
                     "partial": c["partial_fraction"] if d[H_PARTIAL] else 0.0}
        base = {"discrete": d[:H.N_DISCRETE], "continuous": u[:H.N_CONT]}
        obs, reward, done, trunc, info = super().step(base)
        info["ops"] = {"guided_hc": int(d[H_HC]), "dedupe": int(d[H_DEDUPE]),
                       "partial": int(d[H_PARTIAL])}
        info["params"] = c
        info["inactive"] = [n for n, a in zip(OPS_CONT_NAMES, ops_active_mask(d)) if not a]
        info["op_stats"] = dict(self.op_stats)
        return obs, reward, done, trunc, info
