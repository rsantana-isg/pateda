"""Common abstraction for automatic configuration of EDAs (Problem P10).

Two very different existing approaches both *automatically configure* an EDA:

* **Pipeline meta-search** (``pateda.pipelines``) — an offline, *static* search over
  combinations of EDA components (a grammar of learners / samplers / operators /
  selection / replacement) that returns the best pipeline(s).
* **RL operator control** (``pateda.rl``) — an online, *dynamic* policy that picks an
  operator recipe *each generation* from the current search state.

:class:`AutoConfigurator` is the thin, shared façade over both (and over future
methods — irace-style tuning, Bayesian optimisation of configs, bandits). It does
**not** reimplement either approach; the concrete subclasses wrap the existing code.
See ``docs/autoconfig_module.md`` for the design and ``docs/Expanding_RL_Approaches.md``
for how the RL side can grow.

The shared API is deliberately small — ``configure`` / ``step`` / ``report`` — and
covers both the static and dynamic cases:

* ``configure(**kwargs)`` runs / prepares the configuration process (a static method
  performs its offline search; a dynamic method builds, loads or trains its policy).
* ``step(observation)`` yields a configuration or action. A *static* configurator
  returns its single best configuration, ignoring ``observation``; a *dynamic* one
  returns the action chosen for the current search-state ``observation``.
* ``report()`` returns a structured summary of what was found / learned.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class AutoConfigurator(ABC):
    """Base class for automatic EDA configuration methods.

    Subclasses set the class attributes :attr:`name`, :attr:`kind`
    (``"static"`` or ``"dynamic"``) and :attr:`description`, and implement
    :meth:`configure`, :meth:`step` and :meth:`report`.
    """

    name: str = "auto-configurator"
    kind: str = "static"            # "static" (offline search) | "dynamic" (per-gen policy)
    description: str = ""

    @abstractmethod
    def configure(self, **kwargs) -> "AutoConfigurator":
        """Run or prepare the configuration process; return ``self``.

        Static configurators perform their offline search here; dynamic ones
        build/load/train the per-generation policy here.
        """

    @abstractmethod
    def step(self, observation: Optional[Any] = None, **kwargs) -> Any:
        """Return a configuration (static) or an action (dynamic).

        Static configurators ignore ``observation`` and return their fixed best
        configuration; dynamic configurators return the action selected for the
        current search-state ``observation``.
        """

    @abstractmethod
    def report(self) -> Dict[str, Any]:
        """Structured summary of the configuration process / result."""

    @property
    def is_dynamic(self) -> bool:
        """True for per-generation policies, False for offline searches."""
        return self.kind == "dynamic"

    def best_configuration(self) -> Any:
        """Convenience: the resulting configuration (static) or policy handle
        (dynamic). Defaults to :meth:`step` with no observation."""
        return self.step(None)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<{type(self).__name__} name={self.name!r} kind={self.kind!r}>"
