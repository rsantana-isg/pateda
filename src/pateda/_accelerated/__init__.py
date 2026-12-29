"""
Hardware acceleration package for PATEDA routines.

Provides feature flags, dynamic module imports, and runtime fallback switches.
"""
import os
import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)

# Global runtime switch (can be disabled via environment variable for debugging)
ACCELERATION_ENABLED: bool = os.environ.get("PATEDA_DISABLE_C_EXT", "0") != "1"

try:
    from . import c_mutual_info
except (ImportError, AttributeError) as err:
    c_mutual_info = None
    logger.debug(f"c_mutual_info extension unavailable: {err}")

try:
    from . import c_marginal_prob
except (ImportError, AttributeError) as err:
    c_marginal_prob = None
    logger.debug(f"c_marginal_prob extension unavailable: {err}")

try:
    from . import c_gibbs
except (ImportError, AttributeError) as err:
    c_gibbs = None
    logger.debug(f"c_gibbs extension unavailable: {err}")

try:
    from . import c_fda_sampling
except (ImportError, AttributeError) as err:
    c_fda_sampling = None
    logger.debug(f"c_fda_sampling extension unavailable: {err}")

try:
    from . import c_pareto
except (ImportError, AttributeError) as err:
    c_pareto = None
    logger.debug(f"c_pareto extension unavailable: {err}")

try:
    from . import c_tournament
except (ImportError, AttributeError) as err:
    c_tournament = None
    logger.debug(f"c_tournament extension unavailable: {err}")

try:
    from . import c_local_search
except (ImportError, AttributeError) as err:
    c_local_search = None
    logger.debug(f"c_local_search extension unavailable: {err}")

try:
    from . import c_problems
except (ImportError, AttributeError) as err:
    c_problems = None
    logger.debug(f"c_problems extension unavailable: {err}")

try:
    from . import c_ktree
except (ImportError, AttributeError) as err:
    c_ktree = None
    logger.debug(f"c_ktree extension unavailable: {err}")

try:
    from . import c_variable_interaction
except (ImportError, AttributeError) as err:
    c_variable_interaction = None
    logger.debug(f"c_variable_interaction extension unavailable: {err}")

# Overall flag: True if at least one extension is successfully loaded
CYTHON_AVAILABLE: bool = any(
    m is not None
    for m in [
        c_mutual_info,
        c_marginal_prob,
        c_gibbs,
        c_fda_sampling,
        c_pareto,
        c_tournament,
        c_local_search,
        c_problems,
        c_ktree,
        c_variable_interaction,
    ]
)


_FALLBACK_WARNED: bool = False


def warn_python_fallback(name: str = "") -> None:
    """Emit a one-time ``UserWarning`` the first time a pure-Python fallback runs.

    Silence with ``PATEDA_SILENCE_C_EXT_WARNING=1``.  Not emitted when the
    extensions were disabled on purpose (``PATEDA_DISABLE_C_EXT=1`` or
    :func:`set_cython_acceleration`).
    """
    global _FALLBACK_WARNED
    if _FALLBACK_WARNED or not ACCELERATION_ENABLED:
        return
    if os.environ.get("PATEDA_SILENCE_C_EXT_WARNING", "0") == "1":
        return
    _FALLBACK_WARNED = True
    import warnings
    warnings.warn(
        "pateda compiled extensions are not available"
        + (f" ({name})" if name else "")
        + "; using slower pure-Python fallbacks (10-100x slower on large problems). "
        "Install a pateda wheel built for your platform or build from source. "
        "Silence with PATEDA_SILENCE_C_EXT_WARNING=1.",
        UserWarning,
        stacklevel=3,
    )


def _avail(module, name: str) -> bool:
    if not ACCELERATION_ENABLED:
        return False
    if module is None:
        warn_python_fallback(name)
        return False
    return True


def has_cython() -> bool:
    """Return True if Cython compiled extensions are available and enabled."""
    return CYTHON_AVAILABLE and ACCELERATION_ENABLED


def set_cython_acceleration(enabled: bool = True) -> None:
    """Dynamically enable or disable Cython acceleration at runtime."""
    global ACCELERATION_ENABLED
    ACCELERATION_ENABLED = bool(enabled)


def has_c_mutual_info() -> bool:
    """Return True if c_mutual_info is compiled, loaded, and enabled."""
    return _avail(c_mutual_info, "c_mutual_info")


def has_c_marginal_prob() -> bool:
    """Return True if c_marginal_prob is compiled, loaded, and enabled."""
    return _avail(c_marginal_prob, "c_marginal_prob")


def has_c_gibbs() -> bool:
    """Return True if c_gibbs is compiled, loaded, and enabled."""
    return _avail(c_gibbs, "c_gibbs")


def has_c_fda_sampling() -> bool:
    """Return True if c_fda_sampling is compiled, loaded, and enabled."""
    return _avail(c_fda_sampling, "c_fda_sampling")


def has_c_pareto() -> bool:
    """Return True if c_pareto is compiled, loaded, and enabled."""
    return _avail(c_pareto, "c_pareto")


def has_c_tournament() -> bool:
    """Return True if c_tournament is compiled, loaded, and enabled."""
    return _avail(c_tournament, "c_tournament")


def has_c_local_search() -> bool:
    """Return True if c_local_search is compiled, loaded, and enabled."""
    return _avail(c_local_search, "c_local_search")


def has_c_problems() -> bool:
    """Return True if c_problems is compiled, loaded, and enabled."""
    return _avail(c_problems, "c_problems")


def has_c_ktree() -> bool:
    """Return True if c_ktree is compiled, loaded, and enabled."""
    return _avail(c_ktree, "c_ktree")


def has_c_variable_interaction() -> bool:
    """Return True if c_variable_interaction is compiled, loaded, and enabled."""
    return _avail(c_variable_interaction, "c_variable_interaction")


def get_acceleration_status() -> Dict[str, Any]:
    """Return a dictionary describing current hardware acceleration state."""
    return {
        "enabled": ACCELERATION_ENABLED,
        "available": CYTHON_AVAILABLE,
        "modules": {
            "c_mutual_info": c_mutual_info is not None,
            "c_marginal_prob": c_marginal_prob is not None,
            "c_gibbs": c_gibbs is not None,
            "c_fda_sampling": c_fda_sampling is not None,
            "c_pareto": c_pareto is not None,
            "c_tournament": c_tournament is not None,
            "c_local_search": c_local_search is not None,
            "c_problems": c_problems is not None,
            "c_ktree": c_ktree is not None,
            "c_variable_interaction": c_variable_interaction is not None,
        },
    }


def acceleration_summary() -> str:
    """Human-readable one-block summary of the compiled-extension state."""
    st = get_acceleration_status()
    mods = st["modules"]
    n_ok = sum(mods.values())
    lines = [
        f"pateda acceleration: enabled={st['enabled']}  "
        f"modules loaded={n_ok}/{len(mods)}"
    ]
    for name, ok in mods.items():
        lines.append(f"  {name:<24s} {'compiled' if ok else 'pure-Python fallback'}")
    return "\n".join(lines)
