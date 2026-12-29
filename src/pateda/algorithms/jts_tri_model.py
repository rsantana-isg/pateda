"""Factory for the TriModel ensemble variant of the JTS family.

Replaces the single JT scaffold with an ensemble of three models:
1. Univariate model (independent marginals)
2. Connected Tree model (maximum spanning tree on MI matrix, strictly connected)
3. JT Scaffold model with k=8 parents (bounded-treewidth Bayesian network)

The tree and scaffold share the exact same Mutual Information (MI) matrix.
Sampling is done with full sampling across the three models, divided according
to one of three splitting rules:
- 'uniform' (or 'uni')
- 'improvement' (or 'worst_improvement', 'worst', 'succ', 'imp')
- 'correlation' (or 'corr')

Selection, replacement (RTR), population size, and evaluation budget follow the
baseline pipeline in slurm/launch_pbo_v2.py.
"""
import math
from typing import Callable, Optional, Union

import numpy as np

from pateda.algorithms.base import _BaseEDA
from pateda.core.components import EDAComponents
from pateda.core.eda import EDA
from pateda.learning.tri_model import LearnTriModel
from pateda.replacement.niching import RestrictedTournamentReplacement
from pateda.replacement.tri_model import TriModelReplacement
from pateda.sampling.tri_model import SampleTriModel, TriModelBridge
from pateda.seeding.random_init import RandomInit
from pateda.selection.truncation import TruncationSelection
from pateda.stop_conditions.composite import CompositeStop
from pateda.stop_conditions.max_evaluations import MaxEvaluations
from pateda.stop_conditions.max_generations import MaxGenerations


def build_tri_model_jts(cfg, n_vars: int, fitness_func: Callable, pop_size: int,
                        cap_evals: Optional[int] = None, seed: Optional[int] = None,
                        n_gen: Optional[int] = None, cardinality: int = 2):
    """Assemble the TriModel ensemble EDA described by ``cfg``."""
    from pateda.algorithms.jts import JTSEDA

    card = np.full(n_vars, int(cardinality))
    bridge = TriModelBridge()

    split_rule = getattr(cfg, "tri_split", "uniform")
    k = getattr(cfg, "tw_k", 8)

    members = tuple({"u": 0, "t": 1, "s": 2}[c] for c in getattr(cfg, "tri_members", "uts"))
    bs = getattr(cfg, "tri_beta_struct", "same")
    if bs in ("same", "none", ""):
        struct_beta = None
    else:
        try:
            struct_beta = float(bs)            # a fixed beta_struct
        except ValueError:
            struct_beta = bs                   # a controller name, e.g. "ess_struct"
    learner = LearnTriModel(k=k, alpha=1.0, bridge=bridge, members=members,
                            struct_beta=struct_beta)
    sampler = SampleTriModel(pop_size, bridge=bridge, split_rule=split_rule, min_floor=1, members=members,
                             mode=getattr(cfg, "sampler", "full"), rho=getattr(cfg, "rho", 0.5), mpc=(getattr(cfg, "mpc", "none") == "tri"))

    inner_repl = RestrictedTournamentReplacement(window_size=max(2, pop_size // 20))
    thresh_mode = getattr(cfg, "tri_thresh", "mean_best")
    replacement = TriModelReplacement(inner_repl, bridge=bridge, threshold_mode=thresh_mode)

    if cap_evals is not None:
        stop = CompositeStop([
            MaxEvaluations(int(cap_evals)),
            MaxGenerations(int(math.ceil(cap_evals / pop_size)))
        ], "any")
    else:
        stop = MaxGenerations(int(n_gen))

    if getattr(cfg, "init", "rand") == "arch":
        from pateda.seeding.local_search_archive_init import LocalSearchArchiveInit
        seeding = LocalSearchArchiveInit()
    else:
        seeding = RandomInit()

    comps = EDAComponents(
        seeding=seeding,
        selection=TruncationSelection(ratio=cfg.sel),
        learning=learner,
        sampling=sampler,
        stop_condition=stop,
        replacement=replacement
    )

    if cfg.weighting == "uniform":
        wmode, beta = "uniform", 1.0
    elif cfg.weighting == "prop":
        wmode, beta = "proportional", 1.0
    elif cfg.weighting.startswith("boltz_"):
        from pateda.selection.adaptive_beta import build_adaptive_beta_controller
        ctrl_name = cfg.weighting[len("boltz_"):]
        wmode = "boltzmann"
        try:
            beta = build_adaptive_beta_controller(ctrl_name, k=k)
        except TypeError:
            beta = build_adaptive_beta_controller(ctrl_name)
    else:
        wmode, beta = "boltzmann", float(cfg.weighting[len("boltz"):])

    eda = EDA(pop_size, n_vars, fitness_func, card, comps, random_seed=seed,
              selection_weighting=wmode, weighting_beta=beta)

    learner.bind_eda(eda)
    return JTSEDA(eda, cfg, bridge, learner)
