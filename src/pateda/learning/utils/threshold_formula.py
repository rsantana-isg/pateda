"""Swappable dependency-detection threshold formulas for MNFDA (Problem P16).

MNFDA detects an edge between two variables when the chi-square / G-test p-value of
their mutual information falls below a significance level. That level is normally the
fixed ``threshold`` (0.05) plus a multiple-testing correction. This module lets the
level be an explicit **formula in (n, N)** — the number of variables ``n`` and the
selected population size ``N`` — so a better-calibrated, scale-aware threshold can be
plugged in *without deleting the existing behaviour* (see
``LearnMNFDA(threshold_formula=...)`` and ``docs/mnfda_threshold_analysis.md``).

A :class:`ThresholdFormula` wraps a small arithmetic expression string in the free
variables ``n`` and ``N`` (with ``log``, ``log2``, ``sqrt``, ``exp``, ``min``,
``max`` available) and evaluates to a significance level, clamped to ``(0, 1)``.
"""

import math
from typing import Callable, Dict, Union

_ENV_FUNCS: Dict[str, object] = {
    "log": math.log, "log2": math.log2, "log10": math.log10,
    "sqrt": math.sqrt, "exp": math.exp, "min": min, "max": max,
    "abs": abs, "pi": math.pi, "e": math.e,
}

_EPS = 1e-15


class ThresholdFormula:
    """A dependency-detection significance level as a formula ``alpha = f(n, N)``.

    Parameters
    ----------
    expr : str
        A Python arithmetic expression in ``n`` and ``N`` (e.g. ``"0.05"``,
        ``"1.0 / (n*(n-1)/2)"``, ``"min(0.5, 2.0*N/n**2)"``). Only arithmetic and
        the whitelisted math functions are allowed.
    name : str, optional
        Human-readable label (defaults to ``expr``).

    The call ``formula(n, N)`` returns the significance level clamped to
    ``(1e-15, 1 - 1e-15)``; a formula that raises falls back to ``0.05``.
    """

    def __init__(self, expr: str, name: str = None):
        self.expr = str(expr)
        self.name = name or self.expr
        # Compile once; a malformed expression never crashes a run -- it falls back
        # to the default 0.05 at call time (robust for long cluster sweeps).
        try:
            self._code = compile(self.expr, "<threshold_formula>", "eval")
        except SyntaxError:
            self._code = None

    def __call__(self, n: Union[int, float], N: Union[int, float]) -> float:
        if self._code is None:
            return 0.05
        env = dict(_ENV_FUNCS)
        env["n"] = float(n)
        env["N"] = float(N)
        try:
            val = float(eval(self._code, {"__builtins__": {}}, env))
        except Exception:
            val = 0.05
        if not math.isfinite(val):
            val = 0.05
        return float(min(1.0 - _EPS, max(_EPS, val)))

    def __repr__(self) -> str:
        return f"ThresholdFormula({self.name!r})"


def as_threshold_formula(
    obj: Union[None, str, ThresholdFormula, Callable[[float, float], float]]
) -> Union[None, ThresholdFormula, Callable[[float, float], float]]:
    """Coerce ``obj`` into something callable as ``f(n, N) -> alpha``.

    ``None`` -> ``None`` (use the fixed threshold); a string -> a
    :class:`ThresholdFormula` (or preset lookup); a :class:`ThresholdFormula` or plain callable is
    returned unchanged.
    """
    if obj is None or isinstance(obj, ThresholdFormula):
        return obj
    if isinstance(obj, str):
        if obj in PRESETS:
            return PRESETS[obj]
        return ThresholdFormula(obj)
    if callable(obj):
        return obj
    raise TypeError(f"cannot use {obj!r} as a threshold formula")


# Named presets. ``current`` reproduces the fixed alpha=0.05 significance level
# (applied with MNFDA's default multiple-testing correction).
PRESETS: Dict[str, ThresholdFormula] = {
    "current": ThresholdFormula("0.05", "current (alpha=0.05)"),
    # Best formula from the P16 symbolic-regression study (used with correction
    # "none"). A safe, marginal improvement at small-medium n; it does NOT close the
    # n=625 gap (that is a higher-order-structure / sample-size limit, not a
    # threshold-calibration one). See docs/mnfda_threshold_analysis.md.
    "p16_inv_n": ThresholdFormula("0.0316/n", "p16 (alpha=0.0316/n, correction=none)"),
}
