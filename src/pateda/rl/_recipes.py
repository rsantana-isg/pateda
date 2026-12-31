"""Self-contained builders of the fully configured EDAs behind the RL action menu.

``pateda.rl.actions.ActionMenu`` needs, for each menu entry ``(registry, algorithm,
selection)``, a complete pateda EDA whose components become one operator *recipe*.  The
research code obtained those from repository scripts
(``compare_weighted_edas_pbo.py`` -> registry ``"W"``, ``compare_bn_mnfda_pbo.py`` ->
registry ``"M"``); this module contains the subset of those builders the menu uses, so
the ``pateda.rl`` subpackage works from a plain wheel install.

Selection methods (weighting of the selected set + replacement/diversity mechanism):

* ``FP``  fitness-proportional weights, elitist replacement
* ``BZ``  Boltzmann weights (beta = 1), elitist replacement
* ``RTS`` Boltzmann weights, restricted-tournament replacement (niching)
"""
from types import SimpleNamespace

import numpy as np

from pateda.algorithms.discrete import (
    UMDA, TreeEDA, MNFDA, MNFDAP, EBNA_BIC, HBOA_Light_A3,
)
from pateda.replacement.elitist import ElitistReplacement
from pateda.replacement.niching import RestrictedTournamentReplacement

MAX_PARENTS = 6          # parent budget shared by every Bayesian-network recipe

SELECTION_METHODS = {
    "FP":  {"weighting": "proportional", "beta": 1.0, "replacement": "elitist"},
    "BZ":  {"weighting": "boltzmann",    "beta": 1.0, "replacement": "elitist"},
    "RTS": {"weighting": "boltzmann",    "beta": 1.0, "replacement": "rts"},
}


def rts_window_size(pop_size: int) -> int:
    """hBOA-style restricted-tournament window (~ pop/20, at least 2)."""
    return max(2, pop_size // 20)


def apply_selection_method(eda, sel: str, pop_size: int):
    """Set the weighting and swap in the replacement mechanism of selection method ``sel``."""
    if sel not in SELECTION_METHODS:
        raise ValueError(f"Unknown selection method {sel!r}; known: {sorted(SELECTION_METHODS)}")
    cfg = SELECTION_METHODS[sel]
    eda.selection_weighting = cfg["weighting"]
    eda.weighting_beta = cfg["beta"]
    if cfg["replacement"] == "elitist":
        eda.components.replacement = ElitistReplacement(n_elite=1)
    else:
        eda.components.replacement = RestrictedTournamentReplacement(
            window_size=rts_window_size(pop_size))
    return eda


def make_fitness(problem):
    """Wrap a problem as a pateda fitness function (one call == one evaluation)."""
    def fitness(solution):
        return float(problem(np.asarray(solution, dtype=int)))
    return fitness


def _n_vars(problem) -> int:
    return int(problem.meta_data.n_variables)


def _wrapped(cls, **extra):
    """Core EDA of a plug-and-play wrapper class."""
    def build(n_vars, fitness, pop_size, n_gen, sel_ratio, seed):
        alg = cls(n_vars=n_vars, cardinality=2, fitness_func=fitness, pop_size=pop_size,
                  n_gen=n_gen, selection_ratio=sel_ratio, random_seed=seed, **extra)
        return alg._eda
    return build


# ----- registry "W": base models ---------------------------------------------------
W_BUILDERS = {
    "UMDA":    _wrapped(UMDA),
    "TreeEDA": _wrapped(TreeEDA),
    "MNFDA":   _wrapped(MNFDA),
}

# ----- registry "M": bounded-treewidth BNs and MN-FDA at treewidth 8 --------------------
_BASE_BN = {
    "EBNA_BIC": (_wrapped(EBNA_BIC, max_parents=MAX_PARENTS), dict(method="bic")),
    "A3_fast":  (_wrapped(HBOA_Light_A3, max_parents=MAX_PARENTS),
                 dict(method="dg", local_structure="dg", fast_local_scoring=True)),
}
_BOUNDED_K = 8
M_BOUNDED = {f"BND{_BOUNDED_K}_{b}": b for b in _BASE_BN}
M_BOUNDED_MPC = {f"{n}_MPC": b for n, b in M_BOUNDED.items()}
M_MNFDA = {f"MNFDA_k{_BOUNDED_K}": (MNFDA, dict(max_clique_size=_BOUNDED_K + 1)),
           f"MNFDAP_k{_BOUNDED_K}": (MNFDAP, dict(max_clique_size=_BOUNDED_K + 1))}


def _build_bounded(base, sel, problem, pop_size, n_gen, sel_ratio, seed):
    from pateda.learning.bounded_bn import LearnBoundedBN
    builder, spec = _BASE_BN[base]
    eda = builder(_n_vars(problem), make_fitness(problem), pop_size, n_gen, sel_ratio, seed)
    eda = apply_selection_method(eda, sel, pop_size)
    eda.components.learning = LearnBoundedBN(k=_BOUNDED_K, max_parents=MAX_PARENTS, alpha=1.0, **spec)
    return eda


def build_W(alg, sel, problem, pop_size, n_gen, sel_ratio, seed):
    if alg not in W_BUILDERS:
        raise ValueError(f"Unknown algorithm {alg!r}; known: {sorted(W_BUILDERS)}")
    eda = W_BUILDERS[alg](_n_vars(problem), make_fitness(problem), pop_size, n_gen, sel_ratio, seed)
    return apply_selection_method(eda, sel, pop_size)


def build_M(alg, sel, problem, pop_size, n_gen, sel_ratio, seed):
    if alg in M_BOUNDED:
        return _build_bounded(M_BOUNDED[alg], sel, problem, pop_size, n_gen, sel_ratio, seed)
    if alg in M_BOUNDED_MPC:
        from pateda.sampling.bounded_bn_mpc import SampleBNWithMPC
        eda = _build_bounded(M_BOUNDED_MPC[alg], sel, problem, pop_size, n_gen, sel_ratio, seed)
        eda.components.sampling = SampleBNWithMPC(base_sampler=eda.components.sampling,
                                                  n_samples=pop_size)
        return eda
    if alg in M_MNFDA:
        cls, extra = M_MNFDA[alg]
        a = cls(n_vars=_n_vars(problem), cardinality=2, fitness_func=make_fitness(problem),
                pop_size=pop_size, n_gen=n_gen, selection_ratio=sel_ratio, random_seed=seed, **extra)
        return apply_selection_method(a._eda, sel, pop_size)
    known = sorted(list(M_BOUNDED) + list(M_BOUNDED_MPC) + list(M_MNFDA))
    raise ValueError(f"Unknown algorithm {alg!r}; known: {known}")


# what ActionMenu looks up by registry key
REGISTRIES = {
    "W": SimpleNamespace(build_configured_eda=build_W),
    "M": SimpleNamespace(build_configured_eda=build_M),
}
