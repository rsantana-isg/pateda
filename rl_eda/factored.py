r"""Phase 7 -- rich factored action space for per-generation EDA control (Reading A).

The action is a set of independent per-component decisions predicted by separate
heads of one shared network, assembled into a complete EDA generation and
validity-masked autoregressively (the RL analogue of the pipeline-grammar
typing).  Only discrete, data-driven EDAs; no continuous EDAs, no a-priori
information (e.g. Tree-EDA_r), no Gibbs samplers, no local search, no warm-start.

Heads (10; sizes [8,8,6,2,4,4,4,3,3,3]):
  0 model       UMDA, PBIL, TreeEDA, TreeEDAM(malign), MoT, MKEDA, BN, MNFDA
  1 bn_learner  bic,k2_pen,stable_pc,k2,sartre,dt,dg,dg_ndg   (active iff model=BN)
  2 K_level     complexity, decoded per model (active iff model in {MoT,MKEDA,BN,MNFDA}):
                BN->treewidth<=8; MNFDA->max clique size (tw<=8); MoT->#trees<=5;
                MKEDA->Markov order<=6
  3 mpc         off/on  (most-probable configuration; valid iff model in
                {UMDA,PBIL,TreeEDA,TreeEDAM,BN,MNFDA})
  4 sel_type    truncation, tournament, boltzmann, ranking
  5 sel_ratio   selected-set size {0.15,0.3,0.5,0.7}  (decoupled from strength)
  6 sel_strength selection pressure, decoded per sel_type
                (tournament size / Boltzmann temperature / ranking pressure);
                active iff sel_type != truncation
  7 weighting   uniform, proportional, boltzmann  (learning weighting of selected)
  8 elitism     none / 1-elite / best-elite (whole selected set carried forward)
  9 smoothing   probability-model Laplace smoothing alpha in {0.5,1.0,2.0}
"""
import os
import sys
import numpy as np

import gymnasium as gym
from gymnasium import spaces

_SCRIPTS = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, "scripts"))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from pateda import UMDA, PBIL, TreeEDA, MTED, MKEDA, MNFDA          # noqa: E402
from pateda.learning.tree_m import LearnTreeModelM                 # noqa: E402
from pateda.selection import (                                     # noqa: E402
    TruncationSelection, TournamentSelection, BoltzmannSelection, RankingSelection)
from pateda.replacement import ElitistReplacement                 # noqa: E402
from pateda.sampling.fda import SampleFDA                          # noqa: E402
from pateda.sampling.bayesian_network import (                     # noqa: E402
    SampleBayesianNetwork, SampleLocalStructureBN)
from pateda.sampling.fda_mpc import SampleFDAWithMPC               # noqa: E402
from hboa_bounded_tw import LearnBoundedBN, SampleBNWithMPC        # noqa: E402

from rl_eda.actions import Recipe                                  # noqa: E402
from rl_eda.env import EDAEnv                                      # noqa: E402
from rl_eda.problems import make_fitness                          # noqa: E402

# --- vocabularies ------------------------------------------------------------
MODELS = ["UMDA", "PBIL", "TreeEDA", "TreeEDAM", "MoT", "MKEDA", "BN", "MNFDA"]
BN_LEARNERS = ["bic", "k2_pen", "stable_pc", "k2", "sartre", "dt", "dg", "dg_ndg"]
SEL_TYPES = ["truncation", "tournament", "boltzmann", "ranking"]
WEIGHTING = ["uniform", "proportional", "boltzmann"]
ELITISM = ["none", "one", "best"]
ALPHA = [0.5, 1.0, 2.0]                    # smoothing levels

# complexity K decoded per model (6 levels; clamped to the requested maxima)
K_BN = [2, 3, 4, 6, 8, 8]                  # treewidth <= 8
K_MNFDA = [2, 3, 4, 5, 6, 8]               # max clique size (treewidth <= 8)
K_MOT = [2, 3, 4, 5, 5, 5]                 # number of trees <= 5
K_MKEDA = [1, 2, 3, 4, 5, 6]               # Markov order <= 6
# selection strength decoded per sel_type
S_TOURN = [2, 4, 8, 16]
S_BOLTZ = [0.5, 1.0, 2.0, 4.0]
S_RANK = [1.2, 1.5, 1.8, 2.0]
SEL_RATIO = [0.15, 0.3, 0.5, 0.7]

HEAD_NAMES = ["model", "bn_learner", "K", "mpc", "sel_type", "sel_ratio",
              "sel_strength", "weighting", "elitism", "smoothing"]
HEAD_SIZES = [len(MODELS), len(BN_LEARNERS), 6, 2, len(SEL_TYPES), len(SEL_RATIO),
              4, len(WEIGHTING), len(ELITISM), len(ALPHA)]

# --- masking (conditioned on model head 0 and sel_type head 4) ---------------
BN_IDX = MODELS.index("BN")
K_MODEL_IDX = frozenset(MODELS.index(m) for m in ("MoT", "MKEDA", "BN", "MNFDA"))
MPC_MODEL_IDX = frozenset(MODELS.index(m) for m in
                          ("UMDA", "PBIL", "TreeEDA", "TreeEDAM", "BN", "MNFDA"))
H_MODEL, H_SELTYPE = 0, 4
# (head index, set of conditioning values for which the head is ACTIVE); else -> 0.
MODEL_GATES = [(1, frozenset({BN_IDX})), (2, K_MODEL_IDX), (3, MPC_MODEL_IDX)]
SELTYPE_GATES = [(6, frozenset({1, 2, 3}))]      # sel_strength inactive for truncation(0)


def sanitize(action):
    a = [int(x) for x in action]
    for h, allowed in MODEL_GATES:
        if a[H_MODEL] not in allowed:
            a[h] = 0
    for h, allowed in SELTYPE_GATES:
        if a[H_SELTYPE] not in allowed:
            a[h] = 0
    return a


# --- component construction --------------------------------------------------
def _bn_sampler(method, pop):
    return (SampleLocalStructureBN(n_samples=pop)
            if method in ("dt", "dg", "dg_ndg") else SampleBayesianNetwork(n_samples=pop))


def _base_components(a, problem, pop, ngen, seed, cache):
    """(learner, base sampler) for the model family; cached per (model,learner,K,alpha)."""
    model = MODELS[a[0]]
    alpha = ALPHA[a[9]]
    key = (a[0], a[1] if model == "BN" else -1, a[2], a[9])
    if key in cache:
        return cache[key]
    n = problem.meta_data.n_variables
    fit = make_fitness(problem)
    if model == "BN":
        m = BN_LEARNERS[a[1]]
        ls = {"dt": "dt", "dg": "dg", "dg_ndg": "dg"}.get(m)
        learner = LearnBoundedBN(method=m, k=K_BN[a[2]], max_parents=6, alpha=alpha,
                                 **({"local_structure": ls} if ls else {}))
        sampler = _bn_sampler(m, pop)
    elif model == "TreeEDAM":
        learner = LearnTreeModelM(alpha=alpha)
        sampler = SampleFDA(n_samples=pop)
    else:
        common = dict(n_vars=n, cardinality=2, fitness_func=fit, pop_size=pop,
                      n_gen=ngen, selection_ratio=0.5, random_seed=seed)
        if model == "MoT":
            wrap = MTED(n_trees=K_MOT[a[2]], alpha=alpha, **common)
        elif model == "MKEDA":
            wrap = MKEDA(k=K_MKEDA[a[2]], alpha=alpha, **common)
        elif model == "MNFDA":
            wrap = MNFDA(max_clique_size=K_MNFDA[a[2]], alpha=alpha, **common)
        elif model == "UMDA":
            wrap = UMDA(alpha=alpha, **common)
        elif model == "PBIL":
            wrap = PBIL(alpha=alpha, **common)
        else:  # TreeEDA
            wrap = TreeEDA(alpha=alpha, **common)
        learner = wrap._eda.components.learning
        sampler = wrap._eda.components.sampling
    cache[key] = (learner, sampler)
    return learner, sampler


def _selection(a):
    ratio = SEL_RATIO[a[5]]
    st = SEL_TYPES[a[4]]
    if st == "truncation":
        return TruncationSelection(ratio=ratio)
    if st == "tournament":
        return TournamentSelection(tournament_size=S_TOURN[a[6]], ratio=ratio)
    if st == "boltzmann":
        return BoltzmannSelection(ratio=ratio, temperature=S_BOLTZ[a[6]])
    return RankingSelection(ratio=ratio, selection_pressure=S_RANK[a[6]])


def _replacement(a, pop):
    kind = ELITISM[a[8]]
    if kind == "one":
        return ElitistReplacement(n_elite=1)
    if kind == "best":
        return ElitistReplacement(n_elite=max(1, int(round(SEL_RATIO[a[5]] * pop))))
    return None                                       # none = generational


def build_expanded_recipe(action, problem, pop, ngen, seed, cache):
    a = sanitize(action)
    learner, sampler = _base_components(a, problem, pop, ngen, seed, cache)
    if a[3] == 1 and a[0] in MPC_MODEL_IDX:
        sampler = (SampleBNWithMPC(base_sampler=sampler, n_samples=pop)
                   if MODELS[a[0]] == "BN" else SampleFDAWithMPC(n_samples=pop))
    name = (f"{MODELS[a[0]]}"
            f"{'/' + BN_LEARNERS[a[1]] if a[0] == BN_IDX else ''}"
            f"{'/K' + str(a[2]) if a[0] in K_MODEL_IDX else ''}"
            f"{'+MPC' if a[3] and a[0] in MPC_MODEL_IDX else ''}"
            f"/{SEL_TYPES[a[4]]}(r{SEL_RATIO[a[5]]}"
            f"{',s' + str(a[6]) if a[4] != 0 else ''})"
            f"/{WEIGHTING[a[7]]}/{ELITISM[a[8]]}/a{ALPHA[a[9]]}")
    return Recipe(
        name=name, learning=learner, sampling=sampler, selection=_selection(a),
        replacement=_replacement(a, pop), learning_params={}, sampling_params={},
        selection_params={}, replacement_params={},
        selection_weighting=WEIGHTING[a[7]], weighting_beta=1.0)


class FactoredEDAEnv(EDAEnv):
    """EDAEnv over the expanded factored (MultiDiscrete) action space."""

    def __init__(self, **kwargs):
        kwargs.setdefault("menu", None)
        super().__init__(**kwargs)
        self.action_space = spaces.MultiDiscrete(HEAD_SIZES)

    def _on_reset_build(self):
        self._cache = {}

    def _resolve_recipe(self, action):
        return build_expanded_recipe(action, self.problem, self.pop_size,
                                     self.budget, self._iseed, self._cache)
