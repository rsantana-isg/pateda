"""Reusable comparative-benchmarking infrastructure (population sizing, instance parity)."""
from pateda.benchmarks.population_sizing import (  # noqa: F401
    PopulationSizingResult,
    RunResult,
    config_run_fn,
    eda_run_fn,
    find_optimal_population_size,
)

__all__ = ["PopulationSizingResult", "RunResult", "config_run_fn", "eda_run_fn",
           "find_optimal_population_size"]
