"""Configuration and tag grammar of the POM family.

``format_tag(cfg)`` -> ``pom-ALG.p1-SD.star-BASE.init-...``; ``parse_tag`` is its inverse
(``parse_tag(format_tag(cfg)) == cfg``).  Controls only print ``ALG``.
"""
import math
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class POMConfig:
    alg: str = "p1"          # p1 | c0 | c1 | p9 | p10 | p11 | p11a | p11b | p11c
    seed_kind: str = "star"  # star | path           (SD)
    base: str = "init"       # init | inc | top      probe baseline            (BASE)
    pair: str = "rand"       # rand | sens | syn | loc                          (PAIR)
    ratio: str = "6x2x1"     # probe x sample x mpc share of evaluations        (RT)
    weight: str = "boltz"    # prop | boltz | uniform | trunc                   (W)
    beta: float = 3.0        # boltz inverse temperature                        (B)
    frac: float = 0.3        # trunc fraction                                   (F)
    alpha: float = 1.0       # Laplace pseudo-count                             (A)
    max_parents: int = 6     #                                                  (MP)
    maxctx: int = 3          # max squares per unconfirmed pair                 (CTX)
    mpc_trigger: str = "sched"  # sched | chg                                   (MC)
    sampler: str = "full"    # full | partial                                   (SAM)
    k_part: int = 2          # cliques resampled by the partial sampler         (KP)
    bandit_policy: str = "exp3"  # exp3 | ucb | softmax                         (BP)
    gamma: float = 0.15      # bandit exploration floor                         (GM)
    rho_thresh: float = 0.5  # prequential gauge threshold                      (RHO)
    wildcard: str = "all"    # all | sym | contrast | entropy                   (WC)
    bayes_mode: str = "thompson"  # thompson | ucb                              (BM)
    c_ucb: float = 1.0       # UCB exploration factor                           (CUCB)
    audit_freq: int = 16     # batch size for P5 audit                          (AF)
    surrogate_lambda: float = 0.5  # exploration weight for P6 surrogate acquisition (LAM)
    max_block_size: int = 4  # max subcube enumeration size for P7 blocks       (MBS)
    init_radius: int = 2     # initial Hamming trust region radius for P8        (TR)
    rand_mult: float = 4.0   # Q1/Q3: random-archive size in multiples of n       (RM)
    lam_cov: float = 0.5     # Q2/Q3: weight of the table-coverage (accuracy) bonus (LC)
    refresh: int = 10        # R*: evaluations between model refreshes            (RF)
    committee: int = 5       # R*: size of the committee of stored models         (MM)
    model_kind: str = "kt"   # R*: kt (full MI k-tree) | sp (k-tree pruned by chi2) (MK)
    ktree_k: int = 2         # R*: k of the k-tree                                (KK)
    lam_unc: float = 0.5     # R3: weight of the committee disagreement          (LU)
    mi_seed: int = 0         # R*: 1 -> MI of the antipodal seed rows enters the structure learner (MS)
    n_pool: int = 48         # R2/R3: candidate pool screened per evaluation     (NP)
    mk_kmax: int = 4         # M*: models of Markov order 0..mk_kmax              (KM)
    struct_every: int = 4    # M*: marginal refreshes between structure remakes   (SE)
    holdout_gain: float = 0.002  # Q7: minimum hold-out rank-correlation gain to accept an edge     (HG)
    route_share: float = 0.6   # router: share of the remaining budget given to the first specialist  (RS)
    route_min_mult: float = 4.0  # router: minimum budget (multiples of n) to spend on detection       (RMM)
    bx: int = 0              # 1 -> block engine (complement moves), 2 -> block engine (archive/enumerated group settings)   (BX)
    bx_share: float = 0.5    # fraction of the evaluations given to the block engine    (BXS)

    def __post_init__(self):
        for fld, ok in (("alg", ("p1", "c0", "c1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p11a", "p11b", "p11c", "p12", "p13", "p14", "p15", "q1", "q2", "q3", "q4", "q5", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8", "m9", "m10", "router", "p13p7", "q5b", "q7", "m11")),
                        ("seed_kind", ("star", "path", "both")), ("model_kind", ("kt", "sp")),
                        ("base", ("init", "inc", "top")), ("pair", ("rand", "sens", "syn", "loc")),
                        ("weight", ("prop", "boltz", "uniform", "trunc")),
                        ("mpc_trigger", ("sched", "chg")), ("sampler", ("full", "partial")),
                        ("bandit_policy", ("exp3", "ucb", "softmax")),
                        ("wildcard", ("all", "sym", "contrast", "entropy")),
                        ("bayes_mode", ("thompson", "ucb"))):
            if getattr(self, fld) not in ok:
                raise ValueError(f"{fld}={getattr(self, fld)!r} not in {ok}")
        if not re.fullmatch(r"\d+x\d+x\d+", self.ratio) or sum(self.ratio_tuple) == 0:
            raise ValueError(f"bad ratio {self.ratio!r} (want e.g. 6x2x1)")
        if self.max_parents < 1 or self.maxctx < 1 or self.k_part < 1 or self.audit_freq < 1 or self.max_block_size < 1 or self.init_radius < 1 or self.refresh < 1 or self.committee < 1 or self.n_pool < 1 or self.ktree_k < 0 or self.mk_kmax < 0 or self.struct_every < 1 or self.bx not in (0, 1, 2) or not (math.isfinite(self.bx_share) and 0.0 <= self.bx_share <= 1.0) or not (math.isfinite(self.holdout_gain) and 0.0 <= self.holdout_gain < 1.0) or not (math.isfinite(self.route_share) and 0.0 < self.route_share <= 1.0) or not (math.isfinite(self.route_min_mult) and self.route_min_mult >= 0.0):
            raise ValueError("invalid POMConfig parameter range")

    @property
    def ratio_tuple(self):
        return tuple(int(t) for t in self.ratio.split("x"))


# key -> (field, caster)
_KEYS = {"ALG": ("alg", str), "SD": ("seed_kind", str), "BASE": ("base", str),
         "PAIR": ("pair", str), "RT": ("ratio", str), "W": ("weight", str),
         "B": ("beta", float), "F": ("frac", float), "A": ("alpha", float),
         "MP": ("max_parents", int), "CTX": ("maxctx", int), "MC": ("mpc_trigger", str),
         "SAM": ("sampler", str), "KP": ("k_part", int),
         "BP": ("bandit_policy", str), "GM": ("gamma", float),
         "RHO": ("rho_thresh", float), "WC": ("wildcard", str),
         "BM": ("bayes_mode", str), "CUCB": ("c_ucb", float), "AF": ("audit_freq", int),
         "LAM": ("surrogate_lambda", float), "MBS": ("max_block_size", int), "TR": ("init_radius", int),
         "RM": ("rand_mult", float), "LC": ("lam_cov", float),
         "RF": ("refresh", int), "MM": ("committee", int), "MK": ("model_kind", str),
         "KK": ("ktree_k", int), "LU": ("lam_unc", float), "NP": ("n_pool", int), "MS": ("mi_seed", int),
         "KM": ("mk_kmax", int), "SE": ("struct_every", int),
         "BX": ("bx", int), "BXS": ("bx_share", float),
         "HG": ("holdout_gain", float), "RS": ("route_share", float), "RMM": ("route_min_mult", float)}
_P1_ALWAYS = ("ALG", "SD", "BASE", "PAIR", "RT", "W", "MC", "SAM")
_DEFAULTS = POMConfig()


def _fmt(v) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def format_tag(cfg: POMConfig) -> str:
    parts = ["pom", f"ALG.{cfg.alg}"]
    if cfg.alg not in ("c0", "c1"):
        for key, (fld, _) in _KEYS.items():
            if key == "ALG":
                continue
            val = getattr(cfg, fld)
            if key in _P1_ALWAYS or val != getattr(_DEFAULTS, fld):
                parts.append(f"{key}.{_fmt(val)}")
    return "-".join(parts)


def parse_tag(tag: str) -> POMConfig:
    segs = tag.strip().split("-")
    if segs[0] != "pom":
        raise ValueError(f"tag must start with 'pom': {tag!r}")
    kw = {}
    for seg in segs[1:]:
        if "." not in seg:
            raise ValueError(f"bad tag segment {seg!r} in {tag!r}")
        key, val = seg.split(".", 1)
        if key not in _KEYS:
            raise ValueError(f"unknown tag key {key!r} in {tag!r}")
        fld, caster = _KEYS[key]
        kw[fld] = caster(val)
    return POMConfig(**kw)
