"""Factory for the TriScaffold multi-temperature ensemble variant of the JTS family.

Replaces structural heterogeneity (Univariate, Tree, Scaffold) with thermal/selection
heterogeneity: three Junction-Tree (JT) Scaffold models with k=8 parents, each learned
with different dynamic Boltzmann weights (FPS, VFS, ESS).
"""
import math
from typing import Callable, Optional, Sequence, Union

import numpy as np

from pateda.algorithms.base import _BaseEDA
from pateda.core.components import EDAComponents
from pateda.core.eda import EDA
from pateda.learning.tri_scaffold import LearnTriScaffold
from pateda.replacement.niching import RestrictedTournamentReplacement
from pateda.replacement.tri_model import TriModelReplacement
from pateda.sampling.tri_model import SampleTriModel, TriModelBridge
from pateda.seeding.random_init import RandomInit
from pateda.selection.truncation import TruncationSelection
from pateda.stop_conditions.composite import CompositeStop
from pateda.stop_conditions.max_evaluations import MaxEvaluations
from pateda.stop_conditions.max_generations import MaxGenerations


def build_tri_scaffold_jts(
    cfg,
    n_vars: int,
    fitness_func: Callable,
    pop_size: int,
    cap_evals: Optional[int] = None,
    seed: Optional[int] = None,
    n_gen: Optional[int] = None,
    cardinality: int = 2,
    controllers: Sequence[str] = ("fps", "vfs", "ess"),
):
    """Assemble the TriScaffold ensemble EDA described by ``cfg``."""
    from pateda.algorithms.jts import JTSEDA

    card = np.full(n_vars, int(cardinality))
    bridge = TriModelBridge()
    split_rule = getattr(cfg, "tri_split", "improvement")
    k = getattr(cfg, "tw_k", 8)

    w_mode = getattr(cfg, "weighting", "multi_beta")
    triples_map = {
        "multi_beta": ("fps", "vfs", "ess"),
        "multi_t1": ("fps", "vfs", "ess"),
        "multi_t2": ("fps", "vfs", "dual"),
        "multi_t3": ("fps", "vfs", "rtr_local"),
        "multi_t4": ("fps", "ess", "dual"),
        "multi_t5": ("fps", "ess", "rtr_local"),
        "multi_t6": ("fps", "dual", "rtr_local"),
        "multi_t7": ("vfs", "ess", "dual"),
        "multi_t8": ("vfs", "ess", "rtr_local"),
        "multi_t9": ("vfs", "dual", "rtr_local"),
        "multi_t10": ("ess", "dual", "rtr_local"),
    }

    if w_mode == "multi_s4_spec":
        controllers = ("fps", "vfs", "dual")
        rho_mode = "specific"
        initial_rhos = [0.30, 0.50, 0.50]
    elif w_mode == "multi_s4_shared":
        controllers = ("fps", "vfs", "dual")
        rho_mode = "shared"
        initial_rhos = None
    elif w_mode == "multi_s5_local":
        controllers = ("fps", "vfs", "rtr_local")
        rho_mode = "shared"
        initial_rhos = None
    elif w_mode == "multi_s5_window":
        controllers = ("fps", "vfs", "rtr_global")
        rho_mode = "shared"
        initial_rhos = None
    elif w_mode in triples_map:
        controllers = triples_map[w_mode]
        rho_mode = getattr(cfg, "tri_rho_mode", "shared")
        initial_rhos = None
    else:
        controllers = getattr(cfg, "tri_ctrls", ("fps", "vfs", "ess"))
        rho_mode = getattr(cfg, "tri_rho_mode", "shared")
        initial_rhos = None

    learner = LearnTriScaffold(k=k, alpha=1.0, bridge=bridge, controllers=controllers, rho_mode=rho_mode)
    members = (0, 1, 2)
    sampler = SampleTriModel(
        pop_size,
        bridge=bridge,
        split_rule=split_rule,
        min_floor=1,
        members=members,
        mode=getattr(cfg, "sampler", "hyb"),
        rho=getattr(cfg, "rho", 0.5),
        mpc=(getattr(cfg, "mpc", "none") == "tri"),
        model_rhos=initial_rhos,
    )

    if w_mode == "multi_s5_window" and pop_size <= 15 * n_vars:
        w_size = max(2, pop_size // 40)
    else:
        w_size = max(2, pop_size // 20)
    inner_repl = RestrictedTournamentReplacement(window_size=w_size)
    thresh_mode = getattr(cfg, "tri_thresh", "mean_best")
    replacement = TriModelReplacement(inner_repl, bridge=bridge, threshold_mode=thresh_mode)

    if cap_evals is not None:
        stop = CompositeStop([
            MaxEvaluations(int(cap_evals)),
            MaxGenerations(int(math.ceil(cap_evals / pop_size))),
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
        replacement=replacement,
    )

    eda = EDA(
        pop_size,
        n_vars,
        fitness_func,
        card,
        comps,
        random_seed=seed,
        selection_weighting="uniform",
        weighting_beta=1.0,
    )

    learner.bind_eda(eda)
    return JTSEDA(eda, cfg, bridge, learner)
