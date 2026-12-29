"""MN-EDA (Kikuchi) variant of the rtr+hyb50w pipeline of the JTS family.

``learner=kikuchi`` replaces the junction-tree scaffold Bayesian network by the Markov-network model of the
MN-EDA (Santana 2005; :class:`~pateda.learning.mnkikuchi.LearnKikuchi`), the *full* rows by the MN-EDA
Gibbs sampler started from the current solution of the slot (``KIG`` sweeps, default 10) and the *partial*
rows by re-sampling one Kikuchi region per solution (chosen with the entropy rule ``CS``, current configuration
forbidden).  Everything else (hybrid rho, worst-slot placement, truncation selection with proportional weights,
RTR, evaluation cap) is the baseline.  There is no MPC (``M.none``) and no learner-side evaluation.

Example tag::

    jts-L.kikuchi-A.0.01-S.hyb-K.1-M.none-R.rts-W.prop-RHO.0.5-AL.0-FA.worst
"""
import math
from itertools import combinations
from typing import Callable, Optional

import numpy as np

from pateda.algorithms.base import _BaseEDA
from pateda.core.components import EDAComponents
from pateda.core.eda import EDA
from pateda.learning.mnkikuchi import LearnKikuchi
from pateda.local_optimization.kikuchi_bhc import KikuchiBHC
from pateda.replacement.jts_replacement import BHCReplacement, BridgeReplacement
from pateda.sampling.jts_mpc import SampleSubsetParents
from pateda.replacement.niching import RestrictedTournamentReplacement
from pateda.sampling.jts_mpc import JTSBridge
from pateda.sampling.kikuchi_hybrid import SampleKikuchiHybrid, SampleKikuchiPartial
from pateda.seeding.random_init import RandomInit
from pateda.selection.truncation import TruncationSelection
from pateda.stop_conditions.composite import CompositeStop
from pateda.stop_conditions.max_evaluations import MaxEvaluations
from pateda.stop_conditions.max_generations import MaxGenerations


class LearnKikuchiJTS(LearnKikuchi):
    """:class:`LearnKikuchi` that records density statistics of every model in the bridge's learn trace."""

    def __init__(self, bridge: Optional[JTSBridge] = None, **kw):
        super().__init__(**kw)
        self.bridge = bridge

    def learn(self, generation, n_vars, cardinality, population, fitness, **params):
        model = super().learn(generation, n_vars, cardinality, population, fitness, **params)
        if self.bridge is not None:
            self.bridge.model_ref = model                              # same publication as LearnScaffoldJTS
            self.bridge.sel_pop = np.asarray(population).copy()
            regs = [tuple(int(v) for v in r) for r in model.structure]
            pairs = {p for r in regs for p in combinations(sorted(r), 2)}
            counts = np.asarray(model.metadata["counting_numbers"])
            sizes = np.array([len(r) for r in regs])
            ii = np.array([abs(a - b) for a, b in pairs]) if pairs else np.zeros(0)
            self.bridge.learn_trace.append({
                "gen": generation, "reused": False, "ascent_evals": 0, "n_edges": int(len(pairs)),
                "n_regions": len(regs), "n_neg_regions": int((counts < 0).sum()), "max_region": int(sizes.max()),
                "mean_region": float(sizes.mean()), "band2": float(np.mean(ii <= 2)) if len(ii) else None,
                "band8": float(np.mean(ii <= 8)) if len(ii) else None})
        return model


def build_kikuchi_jts(cfg, n_vars: int, fitness_func: Callable, pop_size: int, cap_evals: Optional[int] = None,
                      seed: Optional[int] = None, n_gen: Optional[int] = None, cardinality: int = 2):
    from pateda.algorithms.jts import JTSEDA
    card = np.full(n_vars, int(cardinality))
    bridge = JTSBridge()
    learner = LearnKikuchiJTS(bridge=bridge, alpha=cfg.kik_alpha, max_neighbors=cfg.kik_neigh, correction=cfg.kik_corr,
                              graph=cfg.kik_graph, k=cfg.tw_k, screen_alpha=cfg.g_alpha, screen_seed=seed,
                              prior=cfg.kik_prior)
    use_bhc = cfg.bhc != "none"
    # BHC variants (as in the BN study E16): only bfrac * pop solutions are sampled per generation (half Gibbs rows, half partial region
    # rows, parents drawn at random from the population); the other pop - n_off evaluations go to the blocked hill climber on the regions
    n_off = max(2, int(round(cfg.bfrac * pop_size))) if use_bhc else pop_size
    rho = (n_off // 2) / n_off if use_bhc else cfg.rho
    partial = SampleKikuchiPartial(n_samples=n_off, clique_selection=cfg.cs, forbid_current=bool(cfg.forbid),
                                   regions=cfg.kik_reg)
    sampler = SampleKikuchiHybrid(partial, n_off, rho=rho, n_sweeps=cfg.kik_gs, full_at=cfg.full_at, bridge=bridge)
    inner = RestrictedTournamentReplacement(window_size=max(2, pop_size // 20))
    bhc_stage = None
    if use_bhc:
        sampler = SampleSubsetParents(sampler, n_off, bridge=bridge, parents=cfg.bpar)
        bhc_stage = BHCReplacement(inner, bridge, card, method=cfg.bhc, share=cfg.bshare, allow_equal=bool(cfg.ties),
                                   clique_selection=cfg.cs,
                                   climber=KikuchiBHC(allow_equal=bool(cfg.ties), clique_selection=cfg.cs, regions=cfg.kik_reg))
        inner = bhc_stage
    replacement = BridgeReplacement(inner, bridge, row_aligned=False)
    if cap_evals is not None:
        stop = CompositeStop([MaxEvaluations(int(cap_evals)),
                              MaxGenerations(int(math.ceil(cap_evals / pop_size)))], "any")
    else:
        stop = MaxGenerations(int(n_gen))
    if cfg.init == "arch":
        from pateda.seeding.local_search_archive_init import LocalSearchArchiveInit
        seeding = LocalSearchArchiveInit()
    else:
        seeding = RandomInit()
    comps = EDAComponents(seeding=seeding, selection=TruncationSelection(ratio=cfg.sel), learning=learner,
                          sampling=sampler, stop_condition=stop, replacement=replacement)
    if cfg.weighting == "uniform":
        wmode, beta = "uniform", 1.0
    elif cfg.weighting == "prop":
        wmode, beta = "proportional", 1.0
    else:
        wmode, beta = "boltzmann", float(cfg.weighting[len("boltz"):])
    eda = EDA(pop_size, n_vars, fitness_func, card, comps, random_seed=seed,
              selection_weighting=wmode, weighting_beta=beta)
    if bhc_stage is not None:
        bhc_stage.bind_eval(lambda x: eda.fitness_func(x))
    return JTSEDA(eda, cfg, bridge, learner)
