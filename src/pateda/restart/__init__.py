"""Restart strategies for EDAs (Problem P4).

A restart regenerates the population from scratch (keeping the incumbent best,
k=1 elitism) and *continues* the run — the discrete-EDA analogue of CMA-ES
automatic restarts. Plug a strategy into ``EDAComponents.restart``; the EDA checks
it each generation and restarts in place when it fires.

See ``docs/restart_strategies.md`` for the design and the schedule / RL-action
proposals.
"""

from pateda.core.components import RestartMethod
from pateda.restart.base import RestartStrategy
from pateda.restart.triggers import (
    StagnationRestart,
    ConvergenceRestart,
    ScheduledRestart,
    CompositeRestart,
    luby,
)
from pateda.restart.population_restarts import (
    IPOPRestart,
    BIPOPRestart,
    BasinRepulsionRestart,
)

__all__ = [
    "RestartMethod",
    "RestartStrategy",
    "StagnationRestart",
    "ConvergenceRestart",
    "ScheduledRestart",
    "CompositeRestart",
    "luby",
    "IPOPRestart",
    "BIPOPRestart",
    "BasinRepulsionRestart",
]
