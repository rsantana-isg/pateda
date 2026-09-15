"""Phase 3 -- curated discrete action menu.

An action is an index into a menu of *complete, valid operator recipes*.  Each
recipe is harvested from a fully-configured pateda EDA built by the existing,
tested PBO registries, so it bundles all four action dimensions the plan lists --
model to learn, sampler, selection strategy (FP/BZ/RTS: weighting + elitism vs
niching).  The menu therefore covers the univariate<->structured model spectrum,
MPC on/off, and elitist vs niching selection, while remaining size-invariant
(recipes name *methods and dimensionless parameters*, nothing indexed by n or N).
"""
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

_SCRIPTS = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, "scripts"))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import compare_weighted_edas_pbo as _W          # noqa: E402
import compare_bn_mnfda_pbo as _M               # noqa: E402

_REGISTRY = {"W": _W, "M": _M}

# (registry, algorithm, selection-scheme).  Curated so every entry is valid and
# cheap enough to run each generation across the PBO suite.
DEFAULT_MENU: List[Tuple[str, str, str]] = [
    ("W", "UMDA",             "BZ"),   # univariate, Boltzmann-weighted, elitist
    ("W", "UMDA",             "RTS"),  # univariate, restricted-tournament (niching)
    ("W", "UMDA",             "FP"),   # univariate, fitness-proportional, elitist
    ("W", "TreeEDA",          "BZ"),   # tree model
    ("W", "MNFDA",            "BZ"),   # Markov-network FDA (default clique size)
    ("M", "BND8_EBNA_BIC",    "BZ"),   # bounded BN (tabular BIC), treewidth<=8
    ("M", "BND8_A3_fast",     "BZ"),   # bounded BN (decision graph)
    ("M", "BND8_A3_fast_MPC", "BZ"),   # bounded BN + most-probable configuration
    ("M", "MNFDA_k8",         "BZ"),   # MN-FDA at treewidth 8
    ("M", "MNFDAP_k8",        "BZ"),   # MN-FDA-P (MPC) at treewidth 8
]


@dataclass
class Recipe:
    """The pateda components + weighting for one generation of one menu entry."""
    name: str
    learning: Any
    sampling: Any
    selection: Any
    replacement: Any
    learning_params: Dict[str, Any]
    sampling_params: Dict[str, Any]
    selection_params: Dict[str, Any]
    replacement_params: Dict[str, Any]
    selection_weighting: str
    weighting_beta: float
    mutation: Any = None                 # optional mutation component (factored space)


class ActionMenu:
    """Builds and caches the recipes for a given problem instance."""

    def __init__(self, entries: List[Tuple[str, str, str]] = None):
        self.entries = list(entries) if entries is not None else list(DEFAULT_MENU)

    def __len__(self):
        return len(self.entries)

    def names(self) -> List[str]:
        return [f"{alg}/{sel}" for _, alg, sel in self.entries]

    def build(self, problem, pop_size: int, n_gen: int, sel_ratio: float,
              seed: int) -> List[Recipe]:
        """Build one Recipe per menu entry for this problem instance."""
        recipes = []
        for reg, alg, sel in self.entries:
            eda = _REGISTRY[reg].build_configured_eda(
                alg, sel, problem, pop_size, n_gen, sel_ratio, seed)
            c = eda.components
            recipes.append(Recipe(
                name=f"{alg}/{sel}",
                learning=c.learning, sampling=c.sampling,
                selection=c.selection, replacement=c.replacement,
                learning_params=dict(c.learning_params),
                sampling_params=dict(c.sampling_params),
                selection_params=dict(c.selection_params),
                replacement_params=dict(c.replacement_params),
                selection_weighting=getattr(eda, "selection_weighting", "uniform"),
                weighting_beta=getattr(eda, "weighting_beta", 1.0),
            ))
        return recipes
