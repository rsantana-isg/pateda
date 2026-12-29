"""Registry of automatic-configuration methods (Problem P10).

A small name -> factory registry so that auto-configurators can be discovered and
created uniformly, and new approaches added without touching call sites. Factories
may be **lazy** (a callable that imports its dependencies only when invoked), which
is how the RL configurator is registered without making ``torch`` / ``gymnasium`` /
``rl_eda`` a hard dependency of ``pateda``.
"""

from dataclasses import dataclass, field
from importlib import import_module
from typing import Any, Callable, Dict, List, Tuple

from pateda.autoconfig.base import AutoConfigurator


@dataclass
class ConfiguratorInfo:
    """Registry entry describing one auto-configuration method."""
    name: str
    kind: str                                   # "static" | "dynamic"
    description: str
    factory: Callable[..., AutoConfigurator]
    requires: Tuple[str, ...] = field(default_factory=tuple)  # importable modules

    def available(self) -> bool:
        """Whether every required module can be imported in this environment."""
        return all(_importable(m) for m in self.requires)


_REGISTRY: Dict[str, ConfiguratorInfo] = {}


def _importable(module: str) -> bool:
    from importlib.util import find_spec
    try:
        return find_spec(module) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def register_configurator(
    name: str,
    factory: Callable[..., AutoConfigurator],
    *,
    kind: str,
    description: str = "",
    requires: Tuple[str, ...] = (),
) -> None:
    """Register an auto-configurator under ``name``.

    ``factory(*args, **kwargs)`` must return an :class:`AutoConfigurator`. It may be
    a lazy loader that imports optional dependencies only when called. ``requires``
    lists modules that must be importable to *use* the configurator (checked by
    :func:`create_configurator`).
    """
    if kind not in ("static", "dynamic"):
        raise ValueError("kind must be 'static' or 'dynamic'")
    _REGISTRY[name] = ConfiguratorInfo(name, kind, description, factory, tuple(requires))


def list_configurators(available_only: bool = False) -> List[str]:
    """Names of registered configurators (sorted). With ``available_only`` only
    those whose required modules are importable here."""
    names = sorted(_REGISTRY)
    if available_only:
        names = [n for n in names if _REGISTRY[n].available()]
    return names


def get_configurator_info(name: str) -> ConfiguratorInfo:
    """Registry entry for ``name`` (raises ``KeyError`` if unknown)."""
    if name not in _REGISTRY:
        raise KeyError(f"Unknown auto-configurator {name!r}. "
                       f"Known: {list_configurators()}")
    return _REGISTRY[name]


def create_configurator(name: str, *args, **kwargs) -> AutoConfigurator:
    """Instantiate the configurator registered under ``name``.

    Raises a clear ``ImportError`` (rather than a cryptic one) if the method's
    required optional dependencies are missing.
    """
    info = get_configurator_info(name)
    missing = [m for m in info.requires if not _importable(m)]
    if missing:
        hint = (
            " Install them and ensure the rl_eda package is importable."
            if "rl_eda" in missing
            else f" Install the missing dependencies ({', '.join(missing)})."
        )
        raise ImportError(
            f"Auto-configurator {name!r} requires missing module(s): "
            f"{', '.join(missing)}.{hint}")
    return info.factory(*args, **kwargs)


def _lazy_factory(dotted: str) -> Callable[..., AutoConfigurator]:
    """Return a factory that imports ``module:attr`` on first call, so registering
    an optional-dependency configurator never imports it at registration time."""
    module_name, _, attr = dotted.partition(":")

    def _factory(*args, **kwargs) -> AutoConfigurator:
        try:
            mod = import_module(module_name)
        except ImportError as err:
            top = module_name.split(".")[0]
            extra_hint = (
                f" '{top}' is not part of the PyPI 'pateda' distribution; it lives "
                "in the companion research tree and will ship as the optional "
                "extra 'pateda[rl]' in a later release."
                if top == "rl_eda"
                else ""
            )
            raise ImportError(
                f"This configurator needs the optional package '{top}', which is "
                f"not installed ({err}).{extra_hint}"
            ) from err
        cls = getattr(mod, attr)
        return cls(*args, **kwargs)

    return _factory
