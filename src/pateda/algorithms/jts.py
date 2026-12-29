"""Configurable factory for the JTS family of junction-tree scaffold EDAs.

One ``JTSConfig`` (or its tag string) fully determines an algorithm; every axis is
explicit, there are no bundles.  Tag grammar: segments ``KEY.value`` joined by ``-``
after the leading ``jts``; the first ``.`` splits key from value.  ``L, A, S, M, R, W``
are always printed, ``K`` whenever ``S != full``, the rest only when non-default::

    jts-L.sparse_gtest-A.0.01-S.part-K.1-M.single-R.por-W.prop

``parse_tag(format_tag(cfg)) == cfg`` for every valid config (unit-tested).
"""
import math
import re
from dataclasses import dataclass, fields, replace
from typing import Any, Callable, Optional, Union

import numpy as np

from pateda.algorithms.base import _BaseEDA
from pateda.algorithms.jts_registry import CANONICAL, resolve_learner
from pateda.core.components import EDAComponents
from pateda.core.eda import EDA
from pateda.learning.jts_learner import LearnScaffoldJTS
from pateda.replacement.elitist import ElitistReplacement
from pateda.replacement.jts_replacement import BHCReplacement, BridgeReplacement, HybridReplacement
from pateda.replacement.niching import (
    ParentOffspringReplacement, RestrictedTournamentReplacement)
from pateda.sampling.bayesian_network import SampleBayesianNetwork
from pateda.sampling.hybrid_jt import KSchedule, RhoSchedule, SampleScheduledHybrid
from pateda.sampling.jts_mpc import (JTSBridge, SampleJTSWithMPC, SampleMPCWorstSlot,
                                     SampleSubsetParents)
from pateda.sampling.partial import (
    SampleDifferentCliquePartial, SampleInvEntropyCliquePartial,
    SampleEntropyCliquePartial)
from pateda.seeding.random_init import RandomInit
from pateda.selection.truncation import TruncationSelection
from pateda.stop_conditions.composite import CompositeStop
from pateda.stop_conditions.max_evaluations import MaxEvaluations
from pateda.stop_conditions.max_generations import MaxGenerations

_SAMPLERS = ("full", "part", "hyb")
_REPLS = ("trunc", "por", "rts")
_RSCHED = ("fixed", "stagn", "linear")
_HREPL = ("por", "trunc")
_RESTART = ("none", "conv")
_CSEL = ("inv", "uniform", "entropy")
_MPC_RE = re.compile(r"^(none|single|worst|tri|m\d+(kmpc|clamp))$")      # "tri": learner=tri_model only, the exact MPC of every model joins the offspring
_W_RE = re.compile(r"^(uniform|prop|boltz\d+(\.\d+)?|boltz_(fps|vfs|ess|dual|rtr|rtr_local|rtr_global|rtr_window)|multi_beta|multi_s4_spec|multi_s4_shared|multi_s5_local|multi_s5_window|multi_t(1|2|3|4|5|6|7|8|9|10))$")
_K_RE = re.compile(r"^(\d+|auto16|adaptive)$")
_INITS = ("rand", "arch")
_KMODES = ("fixed", "pow", "geo", "poi", "rank", "slot")
_BHC = ("none", "A", "B")
_BSHARE = ("uni", "fit", "ifit", "prob", "iprob", "rd", "hd", "ihd")


@dataclass(frozen=True)
class JTSConfig:
    learner: str = "sparse_gtest"
    g_alpha: float = 0.01
    sampler: str = "part"
    k_blocks: str = "1"
    mpc: str = "single"
    replacement: str = "por"
    weighting: str = "prop"
    tw_k: int = 8
    rho: float = 0.0
    rho_sched: str = "fixed"
    rho_g: int = 3
    rho_min: float = 0.0
    rho_decay: float = 0.5
    hyb_repl: str = "por"
    align: int = 1
    ascent: float = 0.10
    restart: str = "none"
    order_prior: int = 0
    floor: int = 0
    sel: float = 0.5
    forbid: int = 1
    cs: str = "inv"
    k_g: int = 2
    n_part: int = 20
    # --- screened-scaffold pipeline axes (defaults reproduce the earlier behaviour) ---
    init: str = "rand"      # "arch": LocalSearchArchiveInit (1-flip HC archive + random solutions)
    kmode: str = "fixed"    # per-solution k draw (pow/geo/poi/rank/slot) over maximal cliques
    k_div: int = 10         # K_max = max(1, n_cliques // k_div)
    k_beta: float = 1.5     # power-law exponent (kmode=pow)
    k_gamma: float = 2.0    # rank exponent (kmode=rank/slot)
    k_mean: float = 2.0     # mean (kmode=geo/poi)
    ties: int = 0           # 1: an offspring equal to its parent replaces it
    full_at: str = "rand"   # hybrid sampler: full-sampled rows go to random ("rand") or worst slots
    acc: float = 0.0        # >0: accumulated bivariate probabilities Acc_t = acc*Acc_{t-1} + (1-acc)*Cur_t
    fix_at: int = 0         # >0: structure learned at generation fix_at is fixed afterwards (CPDs only)
    # --- model-informed blocked hill climbing (E16); needs S=hyb, R=rts ---
    bhc: str = "none"       # "A": BHC on the new solutions, then RTR; "B": RTR, then BHC on the entered solutions
    bshare: str = "uni"     # evaluation-budget sharing rule (model_bhc.BUDGET_RULES)
    bfrac: float = 0.2      # fraction of each generation's evaluations spent on sampled solutions (rest: BHC)
    bpar: str = "rand"      # parents of the partial rows: uniformly random distinct population members
    # --- adaptive split of the generation among full sampling, partial sampling and BHC (needs BHC and M.single) ---
    op_split: str = "none"  # "worst": shares proportional to the cumulative rate of offspring that beat the worst fitness of the previous
    #                          population (sampling/op_split.py); "none": fixed split (BF = fraction sampled)
    op_floor: float = 0.05  # minimum share of the evaluations of each operator under OSPLIT
    op_q: float = 0.0       # yardstick of an improving offspring: quantile of the fitness of P_{t-1} (0 = its worst, the scheme as specified)
    # --- MN-EDA (Kikuchi) variant: learner="kikuchi"; needs S=hyb, M=none, R=rts ---
    kik_alpha: float = 0.75  # chi-square independence-test level of the Kikuchi learner (paper: 0.75)
    kik_neigh: int = 9       # neighbourhood cap r-1 of the graph refinement (paper: 9)
    kik_gs: int = 10         # Gibbs sweeps of the full rows, started from the current solution of the slot
    kik_reg: str = "all"     # regions offered to the partial sampler: "all" or "max" (maximal cliques)
    kik_graph: str = "chi"   # independence-graph learner (mnkikuchi.GRAPH_LEARNERS); screeners use A (G-test level) and T (k)
    kik_prior: str = "unit"  # prior of the region marginals: "unit" (paper: +1 per cell) or "scaled" (1 pseudo-count per region)
    kik_corr: str = "none"   # multiple-testing correction of the chi-square graph: none / fdr_bh / bonferroni / holm
    # --- TriModel ensemble variant: learner="tri_model" ---
    tri_split: str = "uniform"  # "uniform" / "uni", "improvement" (aliases "worst_improvement" / "worst" / "succ" / "imp"), "correlation" / "corr";
    #                             aliases are normalised to uniform / improvement / correlation, so a tag has one spelling
    tri_thresh: str = "mean_best"  # "mean_best" (mean of top 50%) or "worst"
    tri_members: str = "uts"   # active models: u = univariate, t = connected tree, s = JT scaffold ("uts" all, "ts", "us", "s")
    tri_beta_struct: str = "same"  # structure temperature beta_struct of the TriModel MI matrix: "same" (= the parameter
    #                                weights), a number (fixed beta; 0 = unweighted) or a controller name ("ess_struct")

    def __post_init__(self):
        object.__setattr__(self, "k_blocks", str(self.k_blocks))
        if self.learner not in CANONICAL:
            raise ValueError(f"unknown learner {self.learner!r}")
        if self.sampler not in _SAMPLERS:
            raise ValueError(f"S must be one of {_SAMPLERS}")
        if not _K_RE.match(self.k_blocks):
            raise ValueError(f"bad K {self.k_blocks!r}")
        if not _MPC_RE.match(self.mpc):
            raise ValueError(f"bad M {self.mpc!r}")
        if self.replacement not in _REPLS:
            raise ValueError(f"R must be one of {_REPLS}")
        if not _W_RE.match(self.weighting):
            raise ValueError(f"bad W {self.weighting!r}")
        if self.rho_sched not in _RSCHED:
            raise ValueError(f"RS must be one of {_RSCHED}")
        if self.hyb_repl not in _HREPL:
            raise ValueError(f"HR must be one of {_HREPL}")
        if self.restart not in _RESTART:
            raise ValueError(f"RST must be one of {_RESTART}")
        if self.cs not in _CSEL:
            raise ValueError(f"CS must be one of {_CSEL}")
        if self.init not in _INITS:
            raise ValueError(f"INIT must be one of {_INITS}")
        if self.kmode not in _KMODES:
            raise ValueError(f"KM must be one of {_KMODES}")
        if not 0.0 <= self.acc < 1.0:
            raise ValueError("ACC must be in [0, 1)")
        if self.fix_at < 0:
            raise ValueError("FIX must be >= 0")
        if self.full_at not in ("rand", "worst"):
            raise ValueError("FA must be 'rand' or 'worst'")
        if self.bhc not in _BHC:
            raise ValueError(f"BHC must be one of {_BHC}")
        if self.bshare not in _BSHARE:
            raise ValueError(f"BS must be one of {_BSHARE}")
        if not 0.0 < self.bfrac < 1.0:
            raise ValueError("BF must be in (0, 1)")
        if self.op_split not in ("none", "worst"):
            raise ValueError("OSPLIT must be 'none' or 'worst'")
        if not 0.0 <= self.op_floor < 1.0 / 3.0:
            raise ValueError("OFL must be in [0, 1/3)")
        if not 0.0 <= self.op_q < 1.0:
            raise ValueError("OQ must be in [0, 1)")
        if self.op_split != "none" and (self.bhc == "none" or self.mpc != "single" or self.sampler != "hyb"):
            raise ValueError("OSPLIT needs a BHC method (BHC.A / BHC.B), S=hyb and M=single")
        if self.bpar != "rand":
            raise ValueError("BP must be 'rand'")
        if self.bhc != "none":
            if self.sampler != "hyb" or self.replacement != "rts":
                raise ValueError("BHC variants need S=hyb and R=rts")
            if self.mpc not in ("none", "single"):
                raise ValueError("BHC variants support M=single or M=none")
            if self.bshare in ("hd", "ihd") and self.mpc == "none":
                raise ValueError("BS=hd/ihd needs an MPC (M=single)")
        if self.learner == "kikuchi":
            if self.sampler != "hyb" or self.replacement != "rts" or self.mpc != "none":
                raise ValueError("learner=kikuchi needs S=hyb, R=rts and M=none")
            if self.acc > 0 or self.fix_at > 0 or self.kmode != "fixed" or self.k_blocks != "1":
                raise ValueError("learner=kikuchi does not support ACC, FIX, KM or K>1")
            # BHC on a Kikuchi model (BHC.A / BHC.B): needs no MPC, so the budget rules hd / ihd are rejected by the generic BHC check
        if self.mpc == "tri" and self.learner != "tri_model":
            raise ValueError("M.tri is only for learner=tri_model")
        bs = self.tri_beta_struct
        if bs not in ("same", "none"):
            try:
                val = float(bs)
            except ValueError:
                from pateda.selection.adaptive_beta import CONTROLLER_REGISTRY
                if bs not in CONTROLLER_REGISTRY:
                    raise ValueError(f"bad BSP {bs!r}: 'same', a non-negative finite number or one of {sorted(CONTROLLER_REGISTRY)}")
            else:
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(f"bad BSP {bs!r}: numeric beta_struct must be finite and >= 0")
            if self.learner != "tri_model":
                raise ValueError("BSP (beta_struct) is only supported by learner=tri_model")
        if self.learner in ("tri_model", "tri_scaffold"):
            canon = {"uni": "uniform", "worst_improvement": "improvement", "worst": "improvement", "succ": "improvement", "imp": "improvement",
                     "corr": "correlation"}.get(self.tri_split, self.tri_split)
            if canon not in ("uniform", "improvement", "correlation"):
                raise ValueError(f"bad SPLIT {self.tri_split!r}")
            object.__setattr__(self, "tri_split", canon)
            if self.tri_thresh not in ("mean_best", "worst"):
                raise ValueError(f"bad TT {self.tri_thresh!r}")
            if self.mpc not in ("none", "tri"):
                raise ValueError("learner in (tri_model, tri_scaffold) supports M.none and M.tri")
            if self.tri_members not in ("uts", "ts", "us", "s"):
                raise ValueError(f"bad MEM {self.tri_members!r}: choose from uts, ts, us, s")
            if self.sampler not in ("full", "hyb"):
                raise ValueError("learner in (tri_model, tri_scaffold) supports S=full and S=hyb")
            if self.sampler == "hyb" and not 0.0 < self.rho <= 1.0:
                raise ValueError("learner in (tri_model, tri_scaffold) with S=hyb needs RHO in (0, 1]")
        from pateda.learning.mnkikuchi import GRAPH_LEARNERS
        if self.kik_graph not in GRAPH_LEARNERS:
            raise ValueError(f"KIS must be one of {GRAPH_LEARNERS}")
        if self.kik_prior not in ("unit", "scaled"):
            raise ValueError("KIL must be 'unit' or 'scaled'")
        if self.kik_corr not in ("none", "fdr_bh", "bonferroni", "holm"):
            raise ValueError("KIC must be none / fdr_bh / bonferroni / holm")
        if self.kik_reg not in ("all", "max"):
            raise ValueError("KIR must be 'all' or 'max'")
        if self.kik_gs < 1 or self.kik_neigh < 1 or not 0.0 < self.kik_alpha <= 1.0:
            raise ValueError("bad Kikuchi parameters (KIG >= 1, KIN >= 1, 0 < KIA <= 1)")
        if self.k_div < 1:
            raise ValueError("KD must be >= 1")
        if not 0.0 < self.g_alpha <= 1.0:
            raise ValueError("g_alpha must be in (0, 1]")
        if not 0.0 <= self.rho <= 1.0:
            raise ValueError("rho must be in [0, 1]")

    @property
    def mpc_m(self) -> int:
        return 0 if self.mpc in ("none", "tri") else (1 if self.mpc in ("single", "worst")
                                              else int(re.match(r"m(\d+)", self.mpc).group(1)))

    @property
    def mpc_kind(self) -> str:
        if self.mpc in ("none", "single", "tri"):
            return "single"
        if self.mpc == "worst":
            return "worst"
        return "kmpc" if self.mpc.endswith("kmpc") else "clamp"


# key -> (field, caster, always_printed)
_KEYS = {
    "L": ("learner", str, True), "A": ("g_alpha", float, True),
    "S": ("sampler", str, True), "K": ("k_blocks", str, False),
    "M": ("mpc", str, True), "R": ("replacement", str, True),
    "W": ("weighting", str, True),
    "T": ("tw_k", int, False), "RHO": ("rho", float, False),
    "RS": ("rho_sched", str, False), "RG": ("rho_g", int, False),
    "RMIN": ("rho_min", float, False), "DEC": ("rho_decay", float, False),
    "HR": ("hyb_repl", str, False), "AL": ("align", int, False),
    "ASC": ("ascent", float, False), "RST": ("restart", str, False),
    "OP": ("order_prior", int, False), "FL": ("floor", int, False),
    "SEL": ("sel", float, False), "FC": ("forbid", int, False),
    "CS": ("cs", str, False), "KG": ("k_g", int, False),
    "NP": ("n_part", int, False),
    "INIT": ("init", str, False), "KM": ("kmode", str, False), "KD": ("k_div", int, False),
    "KB": ("k_beta", float, False), "KGM": ("k_gamma", float, False),
    "KMEAN": ("k_mean", float, False), "TIE": ("ties", int, False),
    "FA": ("full_at", str, False), "ACC": ("acc", float, False), "FIX": ("fix_at", int, False),
    "BHC": ("bhc", str, False), "BS": ("bshare", str, False), "BF": ("bfrac", float, False),
    "BP": ("bpar", str, False),
    "OSPLIT": ("op_split", str, False), "OFL": ("op_floor", float, False), "OQ": ("op_q", float, False),
    "KIA": ("kik_alpha", float, False), "KIN": ("kik_neigh", int, False),
    "KIG": ("kik_gs", int, False), "KIR": ("kik_reg", str, False),
    "KIS": ("kik_graph", str, False), "KIC": ("kik_corr", str, False),
    "KIL": ("kik_prior", str, False),
    "SPLIT": ("tri_split", str, False),
    "TT": ("tri_thresh", str, False), "MEM": ("tri_members", str, False),
    "BSP": ("tri_beta_struct", str, False),
}
_FIELD_TO_KEY = {v[0]: k for k, v in _KEYS.items()}
_DEFAULTS = JTSConfig()


def _fmt(v) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def format_tag(cfg: JTSConfig) -> str:
    parts = ["jts"]
    for key, (fld, _, always) in _KEYS.items():
        val = getattr(cfg, fld)
        show = always or val != getattr(_DEFAULTS, fld)
        if key == "K":
            show = cfg.sampler != "full" or val != _DEFAULTS.k_blocks
        if show:
            parts.append(f"{key}.{_fmt(val)}")
    return "-".join(parts)


def parse_tag(tag: str) -> JTSConfig:
    segs = tag.strip().split("-")
    if segs[0] != "jts":
        raise ValueError(f"tag must start with 'jts': {tag!r}")
    kw = {}
    for seg in segs[1:]:
        if "." not in seg:
            raise ValueError(f"bad tag segment {seg!r} in {tag!r}")
        key, val = seg.split(".", 1)
        if key not in _KEYS:
            raise ValueError(f"unknown tag key {key!r} in {tag!r}")
        fld, caster, _ = _KEYS[key]
        kw[fld] = caster(val)
    return JTSConfig(**kw)


class JTSEDA(_BaseEDA):
    """Wrapper returned by :func:`build_jts` (exposes ``cfg``, ``tag``, ``bridge``)."""

    def __init__(self, eda, cfg, bridge, learner):
        super().__init__(eda)
        self.cfg = cfg
        self.tag = format_tag(cfg)
        self.bridge = bridge
        self.learner = learner


def _partial_base(cfg: JTSConfig, pop_size: int):
    forbid = bool(cfg.forbid)
    mx = cfg.kmode != "fixed"           # per-solution k is defined over maximal cliques
    if cfg.cs == "inv":
        return SampleInvEntropyCliquePartial(n_samples=pop_size, k=1, forbid_current=forbid,
                                             maximal_only=mx)
    if cfg.cs == "entropy":
        return SampleEntropyCliquePartial(n_samples=pop_size, k=1, forbid_current=forbid,
                                          maximal_only=mx)
    return SampleDifferentCliquePartial(n_samples=pop_size, k=1, maximal_only=mx,
                                        clique_selection="uniform", forbid_current=forbid)


def build_jts(config: Union[str, JTSConfig], n_vars: int, fitness_func: Callable,
              pop_size: int, cap_evals: Optional[int] = None, seed: Optional[int] = None,
              n_gen: Optional[int] = None, cardinality: int = 2) -> JTSEDA:
    """Assemble the EDA described by ``config``.

    Stop rule: ``cap_evals`` -> ``MaxEvaluations(cap) | MaxGenerations(ceil(cap/pop))``
    (every learner-side evaluation is charged to the cap); ``n_gen`` alone ->
    ``MaxGenerations(n_gen)`` (legacy budgets, pop*(n_gen+1)).
    """
    cfg = parse_tag(config) if isinstance(config, str) else config
    if (cap_evals is None) == (n_gen is None):
        raise ValueError("give exactly one of cap_evals / n_gen")
    if cfg.learner == "kikuchi":
        from pateda.algorithms.jts_kikuchi import build_kikuchi_jts
        return build_kikuchi_jts(cfg, n_vars, fitness_func, pop_size, cap_evals=cap_evals, seed=seed,
                                 n_gen=n_gen, cardinality=cardinality)
    if cfg.learner == "tri_model":
        from pateda.algorithms.jts_tri_model import build_tri_model_jts
        return build_tri_model_jts(cfg, n_vars, fitness_func, pop_size, cap_evals=cap_evals, seed=seed,
                                   n_gen=n_gen, cardinality=cardinality)
    if cfg.learner == "tri_scaffold":
        from pateda.algorithms.jts_tri_scaffold import build_tri_scaffold_jts
        return build_tri_scaffold_jts(cfg, n_vars, fitness_func, pop_size, cap_evals=cap_evals, seed=seed,
                                      n_gen=n_gen, cardinality=cardinality)
    card = np.full(n_vars, int(cardinality))
    bridge = JTSBridge()

    mode, lkw = CANONICAL[cfg.learner]
    lkw = dict(lkw)
    probe_factor = lkw.pop("probe_factor", 0)
    if "screening" in lkw:
        lkw.setdefault("screen_seed", seed)
    learner = LearnScaffoldJTS(
        bridge=bridge, pop_size=pop_size, ascent_budget_frac=cfg.ascent,
        min_degree_floor=cfg.floor, order_prior=cfg.order_prior,
        scaffold_seed=seed, k=cfg.tw_k, alpha=1.0, mode=mode,
        g_test_alpha=cfg.g_alpha, active_probe_budget=int(probe_factor * n_vars),
        accum_alpha=cfg.acc, fix_after=cfg.fix_at,
        **lkw)

    # BHC variants: only n_off = bfrac * pop offspring are sampled per generation, the other
    # pop - n_off evaluations of the generation go to the blocked hill climber.
    use_bhc = cfg.bhc != "none"
    n_off = max(2, int(round(cfg.bfrac * pop_size))) if use_bhc else pop_size
    full = SampleBayesianNetwork(n_samples=n_off)
    if cfg.sampler == "full":
        base = full
    else:
        if cfg.kmode != "fixed":
            from pateda.sampling.kdraw import KDraw
            kspec = KDraw(mode=cfg.kmode, div=cfg.k_div, beta=cfg.k_beta,
                          gamma=cfg.k_gamma, kmean=cfg.k_mean, g=cfg.k_g)
        else:
            kspec = int(cfg.k_blocks) if cfg.k_blocks.isdigit() else cfg.k_blocks
        k_sched = KSchedule(kspec, n_vars=n_vars, g=cfg.k_g)
        if cfg.sampler == "part":
            rho_sched = RhoSchedule("fixed", 0.0)
        elif use_bhc:
            # exactly n_off // 2 full rows among the rows left once the MPC row is taken
            n_rows = n_off - (1 if cfg.mpc == "single" else 0)
            rho_sched = RhoSchedule("fixed", (n_off // 2) / max(1, n_rows))
        else:
            rho_sched = RhoSchedule(cfg.rho_sched, rho0=cfg.rho, rho_min=cfg.rho_min,
                                    decay=cfg.rho_decay, g=cfg.rho_g)
        base = SampleScheduledHybrid(_partial_base(cfg, n_off), full, n_off,
                                     k_schedule=k_sched, rho_schedule=rho_sched,
                                     bridge=bridge, full_at=cfg.full_at,
                                     skip_worst=1 if cfg.mpc == "worst" else 0)
    sampler = base
    if cfg.mpc == "worst":
        sampler = SampleMPCWorstSlot(base, pop_size, bridge=bridge)
    elif cfg.mpc != "none":
        sampler = SampleJTSWithMPC(
            base, n_off, m=cfg.mpc_m, kind=cfg.mpc_kind, align=bool(cfg.align),
            bridge=bridge, n_part=(cfg.n_part or None))
    split = None
    if use_bhc and cfg.op_split != "none":
        # adaptive split: the number of sampled rows and the fraction of full rows change every generation
        from pateda.sampling.op_split import OperatorSplit, SampleOperatorSplit
        split = OperatorSplit(floor_frac=cfg.op_floor)
        bridge.split = split
        sampler = SampleOperatorSplit(sampler, base, split, pop_size, bridge=bridge, mpc_rows=1)
    elif use_bhc:
        sampler = SampleSubsetParents(sampler, n_off, bridge=bridge, parents=cfg.bpar)

    if cfg.replacement == "trunc":
        inner, aligned = ElitistReplacement(n_elite=1), False
    elif cfg.replacement == "rts":
        inner, aligned = RestrictedTournamentReplacement(window_size=max(2, pop_size // 20)), False
    elif cfg.sampler == "hyb":
        inner, aligned = HybridReplacement(bridge, mode=cfg.hyb_repl, allow_equal=bool(cfg.ties)), True
    else:
        inner, aligned = ParentOffspringReplacement(window_size=1,
                                                    allow_equal=bool(cfg.ties)), True
    bhc_stage = None
    if use_bhc:
        bhc_stage = BHCReplacement(inner, bridge, card, method=cfg.bhc, share=cfg.bshare,
                                   allow_equal=bool(cfg.ties), clique_selection=cfg.cs, split=split, split_quantile=cfg.op_q)
        inner = bhc_stage
    replacement = BridgeReplacement(inner, bridge, row_aligned=aligned)

    if cap_evals is not None:
        stop = CompositeStop([MaxEvaluations(int(cap_evals)),
                              MaxGenerations(int(math.ceil(cap_evals / pop_size)))], "any")
    else:
        stop = MaxGenerations(int(n_gen))

    restart = None
    if cfg.restart == "conv":
        from pateda.restart import ConvergenceRestart
        restart = ConvergenceRestart()

    if cfg.init == "arch":
        from pateda.seeding.local_search_archive_init import LocalSearchArchiveInit
        seeding = LocalSearchArchiveInit()      # m = pop_size / (2 n) repetitions
    else:
        seeding = RandomInit()
    comps = EDAComponents(
        seeding=seeding,
        selection=TruncationSelection(ratio=cfg.sel),
        learning=learner, sampling=sampler, stop_condition=stop,
        replacement=replacement, restart=restart)

    if cfg.weighting == "uniform":
        wmode, beta = "uniform", 1.0
    elif cfg.weighting == "prop":
        wmode, beta = "proportional", 1.0
    elif cfg.weighting.startswith("boltz_"):
        from pateda.selection.adaptive_beta import build_adaptive_beta_controller
        ctrl_name = cfg.weighting[len("boltz_"):]
        wmode = "boltzmann"
        beta = build_adaptive_beta_controller(ctrl_name)
    else:
        wmode, beta = "boltzmann", float(cfg.weighting[len("boltz"):])
    eda = EDA(pop_size, n_vars, fitness_func, card, comps, random_seed=seed,
              selection_weighting=wmode, weighting_beta=beta)
    learner.bind_eval(lambda x: eda.fitness_func(x))
    if bhc_stage is not None:
        bhc_stage.bind_eval(lambda x: eda.fitness_func(x))
    return JTSEDA(eda, cfg, bridge, learner)
