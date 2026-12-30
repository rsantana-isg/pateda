"""``build_pom(tag_or_cfg, problem, cap_evals, seed)`` -> optimizer ready to ``run()``."""
from typing import Union

from .config import POMConfig, parse_tag
from .controls import C0, C1
from .p1 import P1
from .p2 import P2
from .p3 import P3
from .p4 import P4
from .p5 import P5
from .p6 import P6
from .p7 import P7
from .p8 import P8
from .p9 import P9
from .p10 import P10
from .p11 import P11, P11a, P11b, P11c
from .p12 import P12
from .p13 import P13, P13P7
from .p14 import P14
from .p15 import P15
from .q1 import Q1, Q2, Q3, Q4, Q5, Q5b, Q7
from .r1 import R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11
from .mk import M1, M2, M3, M4, M5, M6, M7, M8, M9, M10, M11
from .blocks import BXMixin
from .router import POMRouter
from .problems import Problem

_BX_CLASSES = {}

REGISTRY = {
    "p1": P1,
    "c0": C0,
    "c1": C1,
    "p2": P2,
    "p3": P3,
    "p4": P4,
    "p5": P5,
    "p6": P6,
    "p7": P7,
    "p8": P8,
    "p9": P9,
    "p10": P10,
    "p11": P11,
    "p11a": P11a,
    "p11b": P11b,
    "p11c": P11c,
    "p12": P12,
    "p13": P13,
    "p13p7": P13P7,
    "p14": P14,
    "p15": P15,
    "q1": Q1,
    "q2": Q2,
    "q3": Q3,
    "q4": Q4,
    "q5": Q5,
    "q5b": Q5b,
    "q7": Q7,
    "r1": R1,
    "r2": R2,
    "r3": R3,
    "r4": R4,
    "r5": R5,
    "r6": R6,
    "r7": R7,
    "r8": R8,
    "r9": R9,
    "r10": R10,
    "r11": R11,
    "m1": M1,
    "m2": M2,
    "m3": M3,
    "m4": M4,
    "m5": M5,
    "m6": M6,
    "m7": M7,
    "m8": M8,
    "m9": M9,
    "m10": M10,
    "m11": M11,
    "router": POMRouter,
}


def build_pom(config: Union[str, POMConfig], problem: Problem, cap_evals: int, seed: int):
    cfg = parse_tag(config) if isinstance(config, str) else config
    cls = REGISTRY[cfg.alg]
    if cfg.bx:
        if cls not in _BX_CLASSES:
            _BX_CLASSES[cls] = type(cls.__name__ + "BX", (BXMixin, cls), {})
        cls = _BX_CLASSES[cls]
    return cls(cfg, problem, cap_evals, seed)
