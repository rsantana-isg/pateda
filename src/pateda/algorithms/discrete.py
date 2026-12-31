"""
Plug-and-play discrete EDA wrappers.

Each class assembles the appropriate pateda components and exposes a clean
constructor + run() interface so users do not need to know the internal
component architecture.

Usage example::

    from pateda import UMDA
    import numpy as np

    def onemax(x):
        return np.sum(x)

    alg = UMDA(n_vars=20, cardinality=2, fitness_func=onemax,
               pop_size=200, n_gen=50, random_seed=42)
    stats, cache = alg.run()
    print("Best:", stats.best_fitness_overall)
"""

from typing import Callable, Optional, Union
import warnings
import numpy as np

from pateda.core.eda import EDA
from pateda.core.components import EDAComponents
from pateda.seeding.random_init import RandomInit
from pateda.seeding.seeding_unitation_constraint import SeedingUnitationConstraint
from pateda.selection.truncation import TruncationSelection
from pateda.replacement.elitist import ElitistReplacement
from pateda.replacement.niching import RestrictedTournamentReplacement, ParentOffspringReplacement
from pateda.stop_conditions.max_generations import MaxGenerations

from pateda.learning.umda import LearnUMDA
from pateda.learning.bmda import LearnBMDA
from pateda.learning.tree import LearnTreeModel
from pateda.learning.tree_r import LearnTreeModelR
from pateda.learning.mimic import LearnMIMIC
from pateda.learning.pbil import LearnPBIL
from pateda.learning.ebna import LearnEBNA
from pateda.learning.boa import LearnBOA
from pateda.learning.lfda import LearnLFDA
from pateda.learning.hboa import LearnHBOA, LearnHBOALight
from pateda.learning.bn_extra import (
    LearnSARTRE,
    LearnBINOTEARS,
    LearnPCBN,
    LearnHSARTRE,
    LearnHBINOTEARS,
)
from pateda.learning.bounded_bn import LearnBoundedBN
from pateda.learning.affinity import LearnAffinityFactorization, LearnAffinityFactorizationOpt
from pateda.learning.affinity_sparse import LearnAffinitySparse, LearnAffinitySparseNMI
from pateda.learning.markov import LearnMarkovChain
from pateda.learning.mixture_trees import LearnMixtureTrees
from pateda.learning.mnfda import LearnMNFDA
from pateda.learning.mnfda_r import LearnMNFDAR
from pateda.learning.mnfdag import LearnMNFDAG
from pateda.learning.mnfdag_r import LearnMNFDAGR
from pateda.learning.mnedag import LearnMNEDAG
from pateda.learning.moa import LearnMOA
from pateda.learning.mnkikuchi import LearnKikuchi
from pateda.learning.mnfda_scaling import (
    LearnMNFDAAccumBP,
    LearnMNFDAAccumMI,
    LearnMNFDAArchive,
    LearnMNFDAArchiveStruct,
)
from pateda.learning.mixture_kikuchi import LearnMixtureKikuchi
from pateda.learning.cumda import LearnCUMDA
from pateda.learning.cfda import LearnCFDA
from pateda.learning.fda import LearnFDA

from pateda.sampling.fda import SampleFDA
from pateda.sampling.fda_mpc import SampleFDAWithMPC
from pateda.sampling.bayesian_network import SampleBayesianNetwork, SampleLocalStructureBN
from pateda.sampling.bounded_bn_mpc import SampleBNWithMPC
from pateda.sampling.partial import (
    SamplePartialJT,
    SampleDifferentCliquePartial,
    SampleEntropyCliquePartial,
    SampleInvEntropyCliquePartial,
)
from pateda.sampling.gibbs import SampleGibbs
from pateda.sampling.kikuchi import SampleKikuchi
from pateda.sampling.mixture_kikuchi import SampleMixtureKikuchi
from pateda.sampling.markov import SampleMarkovChain
from pateda.sampling.mixture_trees import SampleMixtureTrees
from pateda.sampling.cumda import SampleCUMDA
from pateda.sampling.cfda import SampleCFDA

from pateda.algorithms.modelless import (
    ModelLessEDA,
    ModelLessLearning,
    ModelLessSampling,
    get_binary_local_optimizer,
)

from pateda.core.components import LearningMethod, ReplacementMethod
from pateda.algorithms.base import _BaseEDA


def _to_cardinality(cardinality, n_vars: int) -> np.ndarray:
    """Convert int or array-like cardinality to a 1-D numpy array."""
    if isinstance(cardinality, (int, float)):
        return np.full(n_vars, int(cardinality))
    return np.asarray(cardinality, dtype=int)


def _make_components(
    learner,
    sampler,
    pop_size: int,
    selection_ratio: float,
    n_gen: int,
    elitism: bool,
    local_opt=None,
    local_opt_params=None,
    seeding=None,
) -> EDAComponents:
    """Assemble standard EDA components."""
    components = EDAComponents(
        seeding=seeding or RandomInit(),
        selection=TruncationSelection(ratio=selection_ratio),
        learning=learner,
        sampling=sampler,
        stop_condition=MaxGenerations(n_gen),
        replacement=ElitistReplacement(n_elite=1) if elitism else None,
        local_opt=local_opt,
        local_opt_params=local_opt_params or {},
    )
    return components


# ---------------------------------------------------------------------------
# UMDA
# ---------------------------------------------------------------------------

class UMDA(_BaseEDA):
    """
    Univariate Marginal Distribution Algorithm (UMDA).

    Models variables as independent, learning marginal frequencies from the
    selected population.

    Parameters
    ----------
    n_vars : int
        Number of variables.
    cardinality : int or array-like
        Number of values per variable.  Pass an int for binary/same-cardinality
        problems, or a 1-D array for mixed cardinalities.
    fitness_func : callable
        Function mapping an individual (1-D array) to a scalar fitness value
        (higher is better).
    pop_size : int
        Population size.
    n_gen : int
        Number of generations.
    selection_ratio : float
        Fraction of the population used for learning.
    elitism : bool
        Whether to preserve the best individual across generations.
    alpha : float
        Laplace smoothing parameter (0 = no smoothing).
    random_seed : int or None
        Seed for the random number generator.
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        alpha: float = 1.0,
        random_seed: Optional[int] = None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnUMDA(alpha=alpha)
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# BMDA
# ---------------------------------------------------------------------------

class BMDA(_BaseEDA):
    """
    Bivariate Marginal Distribution Algorithm (BMDA).

    Learns pairwise dependencies using chi-square tests to build a forest of
    bivariate marginals.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see UMDA.
    alpha : float
        Laplace smoothing pseudo-count (0 = no smoothing).
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        alpha: float = 1.0,
        random_seed: Optional[int] = None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnBMDA(alpha=alpha)
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# TreeEDA
# ---------------------------------------------------------------------------

class TreeEDA(_BaseEDA):
    """
    Tree-structured EDA (Tree-EDA).

    Learns a maximum-weight spanning tree of pairwise mutual information to
    model variable dependencies.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see UMDA.
    alpha : float
        Laplace smoothing pseudo-count (0 = no smoothing).
    min_smooth : float
        Floor applied to the Dirichlet pseudo-count of the clique tables
        (``max(alpha, min_smooth)``); default 1.0 = historical behaviour.
        Use ``alpha=0.01, min_smooth=0.0`` for large-n problems.
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        alpha: float = 1.0,
        random_seed: Optional[int] = None,
        min_smooth: float = 1.0,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnTreeModel(alpha=alpha, min_smooth=min_smooth)
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# TreeEDAR (Tree-EDA with root selection)
# ---------------------------------------------------------------------------

class TreeEDAR(_BaseEDA):
    """
    Tree-EDA with root-based variable ordering (Tree-EDA_r).

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see UMDA.
    alpha : float
        Laplace smoothing pseudo-count (0 = no smoothing).
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        alpha: float = 1.0,
        interaction_matrix: Optional[np.ndarray] = None,
        random_seed: Optional[int] = None,
        min_smooth: float = 1.0,
    ):
        card = _to_cardinality(cardinality, n_vars)
        if interaction_matrix is None:
            # Default: full interaction matrix (all pairs allowed) —
            # equivalent to unrestricted Tree-EDA but using the restricted
            # learning code path.
            interaction_matrix = np.ones((n_vars, n_vars), dtype=int)
        learner = LearnTreeModelR(interaction_matrix=interaction_matrix, alpha=alpha,
                                  min_smooth=min_smooth)
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# MIMIC
# ---------------------------------------------------------------------------

class MIMIC(_BaseEDA):
    """
    Mutual Information Maximization for Input Clustering (MIMIC).

    Learns a chain-structured model that maximizes mutual information between
    consecutive variables.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see UMDA.
    alpha : float
        Laplace smoothing pseudo-count (0 = no smoothing).
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        alpha: float = 1.0,
        random_seed: Optional[int] = None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnMIMIC(alpha=alpha)
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# PBIL
# ---------------------------------------------------------------------------

class PBIL(_BaseEDA):
    """
    Population-Based Incremental Learning (PBIL).

    Maintains a probability vector updated incrementally from selected
    individuals using a learning rate:

        P_new = (1 - alpha) * P_old + alpha * freq(selected)

    With ``alpha = 1`` PBIL reduces exactly to UMDA; with smaller values it
    blends the new frequencies with the previous probability vector to
    smooth updates across generations.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see UMDA.
    learning_rate : float, optional
        Learning rate of the probability-vector update (default 0.5).  This is
        the preferred name: ``alpha`` elsewhere in pateda is a Laplace
        pseudo-count, which is a different quantity, and passing ``alpha=1.0``
        to PBIL (a pseudo-count habit) silently turns it into UMDA.
        Takes precedence over ``alpha``.
    alpha : float, optional
        Legacy alias of ``learning_rate``.  Supplying both emits a
        ``FutureWarning`` and ``learning_rate`` wins; ``alpha`` will be
        deprecated in a future release (see CHANGELOG.md).

        Note: the original Baluja (1994) paper recommends ``alpha = 0.05``-
        ``0.1`` for runs of *thousands* of generations.  For the typical EDA
        regime (``n_gen`` in the tens or low hundreds) such small values
        leave the probability vector close to uniform — i.e. PBIL barely
        explores beyond random search.  We therefore default to ``0.5``,
        which gives a fair speed/memory trade-off; pass a smaller value
        when running for many more generations.
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        alpha: Optional[float] = None,
        random_seed: Optional[int] = None,
        learning_rate: Optional[float] = None,
    ):
        if learning_rate is not None and alpha is not None:
            warnings.warn(
                "PBIL: both 'learning_rate' and 'alpha' were given; using "
                "learning_rate. 'alpha' is a legacy alias and will be deprecated.",
                FutureWarning, stacklevel=2)
        rate = (learning_rate if learning_rate is not None
                else alpha if alpha is not None else 0.5)
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnPBIL(alpha=rate)
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# EBNA
# ---------------------------------------------------------------------------

class EBNA(_BaseEDA):
    """
    Estimation of Bayesian Network Algorithm (EBNA).

    Learns a Bayesian network structure using a score-and-search approach.

    This class is the *flexible* EBNA of Larranaga et al. (2000, "Combinatorial
    Optimization by Learning and Simulation of Bayesian Networks", UAI): the
    ``score_metric`` argument selects one of the three structure-learning
    paradigms of the original proposal, exposed individually as the
    :class:`EBNA_BIC`, :class:`EBNA_K2` and :class:`EBNA_PC` convenience classes:

    * ``"bic"`` -- penalized maximum likelihood (Bayesian Information Criterion)
      with greedy add-only arc search (the classic ``EBNA_BIC``; default).
    * ``"k2"``  -- Bayesian marginal likelihood, the K2/Cooper-Herskovits metric
      (``EBNA_K2``; the paper's ``EBNA_K2+pen`` adds an explicit complexity
      penalty on top -- see :class:`EBNA_K2`).
    * ``"pc"`` / ``"stable_pc"`` -- constraint-based structure learning by
      detecting conditional independencies with the PC algorithm (``EBNA_PC``).

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see UMDA.
    alpha : float
        Laplace smoothing pseudo-count (0 = no smoothing).  For the
        constraint-based metrics ``"pc"``/``"stable_pc"`` it is also the source
        of the conditional-independence significance level in ``bayes_nets``
        (``alpha_ci = alpha`` when ``0 < alpha < 1``, else 0.05).
    max_parents : int
        Maximum number of parents per variable.
    score_metric : str
        Structure-learning method passed to ``bayes_nets`` (see above and
        :meth:`LearnEBNA`).  Default ``"bic"``.
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        alpha: float = 1.0,
        max_parents: Optional[int] = 2,
        score_metric: str = "bic",
        warm_start: bool = False,
        penalty: Optional[Union[str, float]] = None,
        random_seed: Optional[int] = None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnEBNA(max_parents=max_parents, score_metric=score_metric,
                            alpha=alpha, warm_start=warm_start, penalty=penalty)
        sampler = SampleBayesianNetwork(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# Flexible EBNA family (Larranaga et al., 2000): one class per score metric
# ---------------------------------------------------------------------------

class EBNA_BIC(EBNA):
    """
    EBNA with the **penalized maximum likelihood** (BIC) score -- the original
    ``EBNA_BIC`` of Etxeberria & Larranaga (1999), with the paper's
    **warm-started search** that makes it depart from ``LFDA``.

    Faithful to Larranaga et al. (2000): the first generation learns the network
    from an arc-less graph with **Algorithm B** (greedy add-only BIC search);
    every subsequent generation runs an **add/delete/reverse local search
    warm-started from the previous generation's DAG**.  ``LFDA``, by contrast,
    relearns add-only from scratch each generation with a tunable penalty weight
    -- so the two now differ genuinely in *search strategy*, not just defaults.
    Set ``warm_start=False`` to recover the plain from-scratch add-only search.

    Parameters
    ----------
    See :class:`EBNA`.  ``score_metric`` is fixed to ``"bic"``; ``warm_start``
    defaults to ``True``.
    """

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, elitism=True, alpha=1.0, max_parents=2,
                 warm_start=True, random_seed=None):
        super().__init__(n_vars, cardinality, fitness_func, pop_size, n_gen,
                         selection_ratio, elitism, alpha, max_parents,
                         score_metric="bic", warm_start=warm_start,
                         random_seed=random_seed)


class EBNA_K2(EBNA):
    """
    EBNA with the **penalized Bayesian marginal likelihood** -- the
    ``EBNA_K2+pen`` of Larranaga et al. (2000).

    The K2/Cooper-Herskovits marginal likelihood ``log p(D | S)`` (Dirichlet
    prior) already penalizes complexity *implicitly*; ``EBNA_K2+pen`` adds an
    **explicit penalty** ``- f(N) dim(S)`` on top and, via the Etxeberria et al.
    (1997) theorem, an **automatic per-variable parent bound** (used when
    ``max_parents=None``).  This maps to the ``bayes_nets`` ``method="k2_pen"``.

    Parameters
    ----------
    See :class:`EBNA`.  ``score_metric`` is fixed to ``"k2_pen"``.
    penalty : {"bic", "aic"} or float
        Explicit-penalty weight ``f(N)``: ``"bic"`` -> ``0.5 log N`` (default),
        ``"aic"`` -> 1, or a float constant.  ``penalty=0`` recovers plain K2.
    max_parents : int or None
        ``None`` (default) uses the automatic Etxeberria per-variable bound.
    """

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, elitism=True, alpha=1.0, max_parents=None,
                 penalty="bic", random_seed=None):
        super().__init__(n_vars, cardinality, fitness_func, pop_size, n_gen,
                         selection_ratio, elitism, alpha, max_parents,
                         score_metric="k2_pen", penalty=penalty,
                         random_seed=random_seed)


class EBNA_PC(EBNA):
    """
    EBNA with **constraint-based** structure learning -- the ``EBNA_PC`` of
    Larranaga et al. (2000), which recovers the network by *detecting
    conditional independencies* with the PC algorithm rather than by
    score-and-search.

    The original paper uses the PC algorithm with chi-square independence tests
    at significance ``alpha_ci = 0.01``.  Here the (order-independent) PC-Stable
    of ``bayes_nets`` is used by default; the CI significance level is taken from
    ``alpha`` when ``0 < alpha < 1`` (otherwise the ``bayes_nets`` default of
    0.05).  Set ``score_metric="pc"`` for the plain (order-dependent) PC.

    Parameters
    ----------
    See :class:`EBNA`.  ``score_metric`` is restricted to ``"pc"`` /
    ``"stable_pc"`` (default ``"stable_pc"``).
    """

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, elitism=True, alpha=1.0, max_parents=2,
                 score_metric="stable_pc", random_seed=None):
        if score_metric not in ("pc", "stable_pc"):
            raise ValueError("EBNA_PC requires score_metric in {'pc', 'stable_pc'}, "
                             f"got {score_metric!r}")
        super().__init__(n_vars, cardinality, fitness_func, pop_size, n_gen,
                         selection_ratio, elitism, alpha, max_parents,
                         score_metric=score_metric, random_seed=random_seed)


# ---------------------------------------------------------------------------
# BOA
# ---------------------------------------------------------------------------

class BOA(_BaseEDA):
    """
    Bayesian Optimization Algorithm (BOA).

    Learns a Bayesian network using a greedy structure learning approach with
    a BIC/MDL scoring criterion.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see UMDA.
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        max_parents: int = 3,
        random_seed: Optional[int] = None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnBOA(max_parents=max_parents)
        sampler = SampleBayesianNetwork(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


class LFDA(_BaseEDA):
    """
    Learning Factorized Distribution Algorithm (LFDA).

    A BN-based EDA that scores structures with the Bayesian Information
    Criterion and searches greedily, with an explicit bound on the number of
    parents and a weight on the BIC complexity penalty (``bic_weight``).  Like
    EBNA and BOA it is a score-and-search learner.

    ``bic_weight`` **is** the LFDA penalty weight ``alpha`` of Muehlenbein &
    Mahnig (1999): ``bic_weight=1`` is standard Schwarz BIC (the paper's
    ``alpha=0.5`` in bit form), ``>1`` yields sparser networks, ``<1`` denser
    ones -- the tunable complexity penalization that is LFDA's defining
    ingredient.  See ``docs/LFDA_departure_from_EBNA.md`` for how ``LFDA`` and
    ``EBNA``/``EBNA_BIC`` relate and how to make them depart further.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see :class:`UMDA`.
    max_parents : int
        Maximum parents per variable.
    bic_weight : float
        Multiplier on the BIC complexity penalty (>1 sparser, <1 denser).
    alpha : float
        Laplace smoothing pseudo-count.
    """

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, elitism=True, max_parents=4,
                 bic_weight=1.0, alpha=1.0, random_seed=None):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnLFDA(max_parents=max_parents, bic_weight=bic_weight, alpha=alpha)
        sampler = SampleBayesianNetwork(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# BN-based EDAs with alternative (non score-and-search) structure learners
# ---------------------------------------------------------------------------

def _make_niching_components(learner, sampler, pop_size, selection_ratio,
                             n_gen, window_size):
    """Standard components but with restricted-tournament (niching) replacement,
    the diversity-preserving replacement used by hBOA."""
    return EDAComponents(
        seeding=RandomInit(),
        selection=TruncationSelection(ratio=selection_ratio),
        learning=learner,
        sampling=sampler,
        stop_condition=MaxGenerations(n_gen),
        replacement=RestrictedTournamentReplacement(window_size=window_size),
    )


class SARTRE_EDA(_BaseEDA):
    """
    SARTRE-EDA: a BN-based EDA (structured like EBNA) that learns the network
    with SARTRE -- an order-based method that prunes spurious edges with a
    sparse additive / group-lasso model.  Different learning paradigm from
    EBNA/BOA/LFDA, fast, and scales to large ``n``.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see :class:`UMDA`.
    max_parents : int
        Maximum parents per variable.
    alpha : float
        Laplace smoothing pseudo-count.
    """

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, elitism=True, max_parents=4, alpha=1.0,
                 random_seed=None):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnSARTRE(max_parents=max_parents, alpha=alpha)
        sampler = SampleBayesianNetwork(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


class BINOTEARS_EDA(_BaseEDA):
    """
    BINOTEARS-EDA: a BN-based EDA (structured like EBNA) that learns the network
    with BINOTEARS, a differentiable continuous-optimization structure learner
    with an acyclicity constraint.

    .. note:: BINOTEARS supports **binary variables only**.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see :class:`UMDA`.
    max_parents, alpha : see :class:`SARTRE_EDA`.
    """

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, elitism=True, max_parents=4, alpha=1.0,
                 random_seed=None):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnBINOTEARS(max_parents=max_parents, alpha=alpha)
        sampler = SampleBayesianNetwork(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


class PCBN_EDA(_BaseEDA):
    """
    PCBN-EDA: a BN-based EDA (structured like EBNA) that learns the network with
    the constraint-based PC-Stable algorithm in a **bounded conditioning-order**
    form (a hard cap on the conditioning-set size), which is what lets the
    constraint-based paradigm scale to ``n >= 100``.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see :class:`UMDA`.
    max_cond_set_size : int
        Order limit of the PC independence tests (2--3 recommended).
    max_parents, alpha : see :class:`SARTRE_EDA`.
    """

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, elitism=True, max_cond_set_size=3,
                 max_parents=4, alpha=1.0, random_seed=None):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnPCBN(max_cond_set_size=max_cond_set_size,
                            max_parents=max_parents, alpha=alpha)
        sampler = SampleBayesianNetwork(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


class HSARTRE_EDA(_BaseEDA):
    """
    HSARTRE-EDA: the hBOA-style upgrade of :class:`SARTRE_EDA`.  SARTRE discovers
    the skeleton, a decision graph learns the local (context-specific) structure
    restricted to that skeleton, and **restricted-tournament (niching)
    replacement** preserves diversity -- the two ingredients hBOA adds to BOA.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    random_seed : see :class:`UMDA`.
    max_parents : int
        Maximum parents in the decision-graph refinement (larger than the plain
        variant, since local structure controls the parameter growth).
    window_size : int
        Window size of the restricted-tournament (niching) replacement.
    local_structure : str
        "dg" (decision graph, default) or "dt" (decision tree).
    alpha : float
        Laplace smoothing pseudo-count.
    """

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, max_parents=6, window_size=20,
                 local_structure="dg", alpha=1.0, random_seed=None):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnHSARTRE(max_parents=max_parents,
                               local_structure=local_structure, alpha=alpha)
        sampler = SampleLocalStructureBN(n_samples=pop_size)
        components = _make_niching_components(learner, sampler, pop_size,
                                              selection_ratio, n_gen, window_size)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


class HBINOTEARS_EDA(_BaseEDA):
    """
    HBINOTEARS-EDA: the hBOA-style upgrade of :class:`BINOTEARS_EDA` (decision
    graph over the BINOTEARS skeleton + restricted-tournament niching).

    .. note:: Binary variables only (inherited from BINOTEARS).

    Parameters
    ----------
    See :class:`HSARTRE_EDA`.
    """

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, max_parents=6, window_size=20,
                 local_structure="dg", alpha=1.0, random_seed=None):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnHBINOTEARS(max_parents=max_parents,
                                  local_structure=local_structure, alpha=alpha)
        sampler = SampleLocalStructureBN(n_samples=pop_size)
        components = _make_niching_components(learner, sampler, pop_size,
                                              selection_ratio, n_gen, window_size)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


class HBOA(_BaseEDA):
    """
    Hierarchical Bayesian Optimization Algorithm (hBOA) as a plug-and-play EDA.

    Learns a Bayesian network whose local conditional distributions are
    represented with decision trees/graphs (so many parents can be afforded),
    samples them directly through :class:`SampleLocalStructureBN` (the compact
    structure is exploited at sampling, never materialising the dense table),
    and preserves diversity with restricted-tournament (niching) replacement --
    the complete hBOA of Pelikan (2005).

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    random_seed : see :class:`UMDA`.
    max_parents : int
        Maximum parents per variable (larger than BOA, since the local
        structure controls the parameter growth).
    local_structure : str
        "dg" (decision graph, default) or "dt" (decision tree).
    window_size : int
        Window size of the restricted-tournament (niching) replacement.
    alpha : float
        Laplace/Dirichlet smoothing pseudo-count.
    """

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, max_parents=6, local_structure="dg",
                 window_size=20, alpha=1.0, random_seed=None):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnHBOA(max_parents=max_parents, local_structure=local_structure,
                            alpha=alpha)
        sampler = SampleLocalStructureBN(n_samples=pop_size)
        components = _make_niching_components(learner, sampler, pop_size,
                                              selection_ratio, n_gen, window_size)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# HBOA-Light family (A1-A5): faster decision-tree/graph local structure
# ---------------------------------------------------------------------------

def _make_hboa_light(n_vars, cardinality, fitness_func, pop_size, n_gen,
                     selection_ratio, window_size, max_parents, alpha,
                     random_seed, **learn_kwargs):
    """Assemble an HBOA-Light EDA (compact local-structure BN + niching)."""
    card = _to_cardinality(cardinality, n_vars)
    learner = LearnHBOALight(max_parents=max_parents, alpha=alpha, **learn_kwargs)
    sampler = SampleLocalStructureBN(n_samples=pop_size)
    components = _make_niching_components(learner, sampler, pop_size,
                                          selection_ratio, n_gen, window_size)
    return EDA(pop_size, n_vars, fitness_func, card, components,
               random_seed=random_seed)


class HBOA_Light_A1(_BaseEDA):
    """
    HBOA-Light **A1** -- decision-*tree* CPDs instead of decision graphs.

    Drops the (expensive, combinatorial) decision-graph leaf-merging step of
    hBOA and keeps context-specific decision-*tree* CPDs (Boutilier et al.,
    1996).  ~4-5x cheaper structure search than the ``dg`` build while retaining
    most of the context-specific-independence benefit.  See
    ``docs/Fast_DG_Learning.md`` (A1).
    """

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, max_parents=6, window_size=20, alpha=1.0,
                 random_seed=None):
        eda = _make_hboa_light(n_vars, cardinality, fitness_func, pop_size, n_gen,
                               selection_ratio, window_size, max_parents, alpha,
                               random_seed, method="dt", local_structure="dt",
                               fast_local_scoring=True)
        super().__init__(eda)


class HBOA_Light_A2(_BaseEDA):
    """
    HBOA-Light **A2** -- decision graphs with **top-k mutual-information
    candidate-parent pruning**.

    Restricts each variable's parent search to its ``top_k`` highest-MI
    neighbours (de Campos & Ji, 2011 style constraint), turning the O(n)
    candidate loop into O(k) while keeping the full ``dg`` local structure.  See
    ``docs/Fast_DG_Learning.md`` (A2).
    """

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, max_parents=6, window_size=20, alpha=1.0,
                 top_k=10, random_seed=None):
        eda = _make_hboa_light(n_vars, cardinality, fitness_func, pop_size, n_gen,
                               selection_ratio, window_size, max_parents, alpha,
                               random_seed, method="dg", local_structure="dg",
                               candidate_parents=f"mi:{int(top_k)}")
        super().__init__(eda)


class HBOA_Light_A3(_BaseEDA):
    """
    HBOA-Light **A3** -- decision graphs with **cached sufficient statistics**
    (naive-Bayes "independent information gain") split scoring.

    Scores candidate splits from precomputed statistics instead of rescanning
    the selected set (Su & Zhang, 2006), giving the same score at lower per-split
    cost.  See ``docs/Fast_DG_Learning.md`` (A3).
    """

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, max_parents=6, window_size=20, alpha=1.0,
                 random_seed=None):
        eda = _make_hboa_light(n_vars, cardinality, fitness_func, pop_size, n_gen,
                               selection_ratio, window_size, max_parents, alpha,
                               random_seed, method="dg", local_structure="dg",
                               fast_local_scoring=True)
        super().__init__(eda)


class HBOA_Light_A4(_BaseEDA):
    """
    HBOA-Light **A4** -- **bounded** decision graphs grown with the cheaper
    **MDL** split score.

    Caps the local structure at ``max_leaves`` and grows it with the MDL/BIC
    split gain instead of the more expensive (and denser) K2 gain (Muehlenbein &
    Mahnig).  See ``docs/Fast_DG_Learning.md`` (A4).
    """

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, max_parents=6, window_size=20, alpha=1.0,
                 max_leaves=32, split_score="mdl", random_seed=None):
        eda = _make_hboa_light(n_vars, cardinality, fitness_func, pop_size, n_gen,
                               selection_ratio, window_size, max_parents, alpha,
                               random_seed, method="dg", local_structure="dg",
                               max_leaves=max_leaves, split_score=split_score)
        super().__init__(eda)


class HBOA_Light_A5(_BaseEDA):
    """
    HBOA-Light **A5** -- **non-search** decision-graph construction (Tree-in-Tree
    / Naive Decision Graph).

    Builds the decision graph in a single constructive pass (grow a tree, then
    merge leaves; Zhu & Shoaran, 2021) instead of a combinatorial hill-climb,
    the decisive win that keeps decision-graph EDAs tractable at ``n = 64/100``.
    See ``docs/Fast_DG_Learning.md`` (A5).
    """

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, max_parents=6, window_size=20, alpha=1.0,
                 random_seed=None):
        eda = _make_hboa_light(n_vars, cardinality, fitness_func, pop_size, n_gen,
                               selection_ratio, window_size, max_parents, alpha,
                               random_seed, method="dg_ndg", local_structure="dg")
        super().__init__(eda)


# ---------------------------------------------------------------------------
# JT_* -- bounded-treewidth ("junction-tree") BN-EDAs
# ---------------------------------------------------------------------------
# These are the *bounded* counterparts of the original score-and-search BN-EDAs
# above.  Each learns a Bayesian network whose parents are confined to an
# MI-guided k-tree scaffold, so the moral graph's treewidth is <= k **by
# construction** (a junction tree of clique size <= k+1 -- hence "JT") and the
# model stays tractable where the unbounded originals freeze at large n.  The
# originals (EBNA/BOA/LFDA/HBOA/...) are unchanged; these are additive.
# See docs/BN_EDA_naming_analysis.md and docs/BN_treewidth_phase012_results.md.
#
# Naming: JT_<BASE>[_MPC].  <BASE> reuses the original learner's name; the k
# treewidth bound is the constructor argument ``k`` (default 8, matching the
# benchmarks).  ``_MPC`` (or ``mpc=True``) inserts the exact most-probable
# configuration each generation (the BN analogue of MN-FDA-P), tractable because
# the treewidth is bounded.  ``BND{k}_*`` remains the string alias used by the
# benchmark scripts.

# Base -> bayes_nets learner kwargs.  DG bases use the local-structure sampler +
# restricted-tournament niching (like HBOA); tabular bases use the plain BN
# sampler + elitism (like EBNA/BOA/LFDA).
_JT_DG_BASES = {
    "A1_dt":   dict(method="dt",     local_structure="dt"),
    "A2_dg":   dict(method="dg",     local_structure="dg"),
    "A3_fast": dict(method="dg",     local_structure="dg", fast_local_scoring=True),
    "A4_mdl":  dict(method="dg",     local_structure="dg", max_leaves=32,
                    split_score="mdl"),
    "A5_ndg":  dict(method="dg_ndg", local_structure="dg"),
}
_JT_TAB_BASES = {
    "EBNA_K2":  dict(method="k2_pen"),
    "EBNA_BIC": dict(method="bic"),
    "BOA":      dict(method="k2"),
    "LFDA":     dict(method="bic"),
    "SARTRE":   dict(method="sartre"),
}


# Post-selection screened scaffolds (docs/trap5_jt_screening_study.pdf, Sec. 5.2):
# base -> (screener, scaffold form).  "graph" = Direct Scaffold Graph, "ktree" = Screened k-Tree.
_SCREENED_BASES = {
    "screened_random_graph":  ("random",  "graph"),
    "screened_gtest_graph":   ("gtest",   "graph"),
    "screened_minlink_graph": ("minlink", "graph"),
    "screened_random_ktree":  ("random",  "ktree"),
    "screened_gtest_ktree":   ("gtest",   "ktree"),
    "screened_minlink_ktree": ("minlink", "ktree"),
    "screened_apsoft_graph":  ("ap_softmax", "graph"),
    "screened_apmargin_graph": ("ap_margin", "graph"),
    "screened_apknn_graph":   ("ap_knn", "graph"),
    "screened_apsoft_ktree":  ("ap_softmax", "ktree"),
    "screened_apmargin_ktree": ("ap_margin", "ktree"),
    "screened_apknn_ktree":   ("ap_knn", "ktree"),
}


def _make_bounded_bn_eda(base, n_vars, cardinality, fitness_func, pop_size, n_gen,
                         selection_ratio, k, max_parents, alpha, mpc, random_seed,
                         *, elitism=True, window_size=20, partial_sampling=False,
                         rtr=None, selection_weighting="uniform", weighting_beta=1.0,
                         replacement=None, different_cliques=False,
                         clique_selection="uniform", forbid_current=False,
                         allow_same_config=None, interaction_matrix=None,
                         seeding=None,
                         **extra_kwargs):
    """Assemble a bounded-treewidth ('junction-tree') BN-EDA for ``base``.

    The base fixes the correct sampler/replacement (decision-graph bases mirror
    HBOA; tabular bases mirror EBNA); only the learner is swapped for the k-tree
    :class:`~pateda.learning.bounded_bn.LearnBoundedBN` or
    :class:`~pateda.learning.scaffold_variants.LearnScaffoldAdaptive`.
    """
    card = _to_cardinality(cardinality, n_vars)
    _SCAFFOLD_MODES = {
        "scaffold_direct", "Scaffold", "scaffold",
        "scaffold_sparse_gtest", "scaffold_accumbp", "scaffold_accumbp_gtest",
        "scaffold_nmi", "scaffold_nmi_gtest", "scaffold_lt", "scaffold_flt",
        "scaffold_probe", "scaffold_probe_dyn", "scaffold_accumbp_probe",
        "scaffold_diag_clean", "scaffold_epoch", "scaffold_mpc_feedback",
        "scaffold_mpc_probe",
        "scaffold_accumnmi_gtest", "scaffold_mpc_clique_gom",
        "scaffold_mpc_diagnosed_accumbp", "scaffold_omnibus",
    }
    dynamic_cliques = extra_kwargs.get("dynamic_cliques", False)
    dynamic_threshold = extra_kwargs.get("dynamic_threshold", None)
    dynamic_linkage = extra_kwargs.get("dynamic_linkage", "average")
    dynamic_criterion = extra_kwargs.get("dynamic_criterion", "gtest")
    dynamic_alpha = extra_kwargs.get("dynamic_alpha", 0.01)

    if base in ("scaffold_direct", "Scaffold", "scaffold"):
        from pateda.learning.bounded_bn import LearnScaffoldDirect
        learner = LearnScaffoldDirect(
            k=k, alpha=alpha, interaction_matrix=interaction_matrix,
            dynamic_cliques=dynamic_cliques,
            dynamic_threshold=dynamic_threshold,
            dynamic_linkage=dynamic_linkage,
            dynamic_criterion=dynamic_criterion,
            dynamic_alpha=dynamic_alpha,
        )
        is_dg = False
    elif base in _SCREENED_BASES:
        from pateda.learning.scaffold_variants import LearnScaffoldAdaptive
        screening, form = _SCREENED_BASES[base]
        learner = LearnScaffoldAdaptive(
            k=k, alpha=alpha, mode="direct", interaction_matrix=interaction_matrix,
            screening=screening, screen_form=form,
            screen_rule=extra_kwargs.get("screen_rule", "and"),
            screen_r=extra_kwargs.get("screen_r", 4),
            g_test_alpha=extra_kwargs.get("g_test_alpha", 0.01),
            screen_seed=random_seed,
            fit_method=extra_kwargs.get("fit_method"),
            fit_max_parents=max_parents,
        )
        is_dg = False
    elif base.startswith("scaffold_") or base in _SCAFFOLD_MODES:
        from pateda.learning.scaffold_variants import LearnScaffoldAdaptive
        mode = base[len("scaffold_"):] if base.startswith("scaffold_") else base
        if mode == "mpc_clique_gom":
            mode = "sparse_gtest_mpc_feedback"
        probe_budget = extra_kwargs.get("active_probe_budget", 0)
        if "probe" in mode and probe_budget == 0:
            if "dyn" in mode:
                probe_budget = 2 * n_vars
            elif "accumbp" in mode:
                probe_budget = n_vars
            elif "mpc" in mode:
                probe_budget = 2 * n_vars
            else:
                probe_budget = 3 * n_vars

        learner = LearnScaffoldAdaptive(
            k=k,
            alpha=alpha,
            mode=mode,
            ema_alpha=extra_kwargs.get("ema_alpha", 0.5),
            g_test_alpha=extra_kwargs.get("g_test_alpha", 0.01),
            active_probe_budget=probe_budget,
            epoch_interval=extra_kwargs.get("epoch_interval", 5 if "epoch" in mode else 1),
            fitness_func=fitness_func,
            interaction_matrix=interaction_matrix,
            dynamic_cliques=dynamic_cliques,
            dynamic_threshold=dynamic_threshold,
            dynamic_linkage=dynamic_linkage,
            dynamic_criterion=dynamic_criterion,
            dynamic_alpha=dynamic_alpha,
        )
        is_dg = False
    else:
        is_dg = base in _JT_DG_BASES
        learn_kw = dict(_JT_DG_BASES[base] if is_dg else _JT_TAB_BASES[base])
        method = learn_kw.pop("method")
        local_structure = learn_kw.pop("local_structure", None)
        learner = LearnBoundedBN(method=method, k=k, max_parents=max_parents,
                                 alpha=alpha, local_structure=local_structure,
                                 interaction_matrix=interaction_matrix,
                                 **learn_kw)
    if allow_same_config is not None:
        forbid_current = not allow_same_config

    if partial_sampling:
        k_blocks = 1 if partial_sampling is True else partial_sampling
        c_sel = str(clique_selection).lower()
        if c_sel in ("entropy", "max_entropy", "prop_entropy") or str(partial_sampling).lower() == "entropy":
            sampler = SampleEntropyCliquePartial(n_samples=pop_size, k=k_blocks, forbid_current=forbid_current)
        elif c_sel in ("inv_entropy", "inverse_entropy", "min_entropy", "inverse") or str(partial_sampling).lower() in ("inv_entropy", "inverse_entropy"):
            sampler = SampleInvEntropyCliquePartial(n_samples=pop_size, k=k_blocks, forbid_current=forbid_current)
        elif different_cliques or str(partial_sampling).lower() in ("diff", "different") or c_sel != "uniform":
            sampler = SampleDifferentCliquePartial(n_samples=pop_size, k=k_blocks, clique_selection=c_sel, forbid_current=forbid_current)
        else:
            sampler = SamplePartialJT(n_samples=pop_size, k=k_blocks, selection_ratio=selection_ratio)
    elif is_dg:
        sampler = SampleLocalStructureBN(n_samples=pop_size)
    else:
        sampler = SampleBayesianNetwork(n_samples=pop_size)
    if mpc and not (base in ("scaffold_mpc_clique_gom", "scaffold_omnibus") or extra_kwargs.get("mpc_gom", False)):
        sampler = SampleBNWithMPC(base_sampler=sampler, n_samples=pop_size)
    use_rtr = is_dg if rtr is None else bool(rtr)
    seed_method = seeding if seeding is not None else RandomInit()
    if isinstance(replacement, ReplacementMethod):
        components = EDAComponents(
            seeding=seed_method,
            selection=TruncationSelection(ratio=selection_ratio),
            learning=learner,
            sampling=sampler,
            stop_condition=MaxGenerations(n_gen),
            replacement=replacement,
        )
    elif replacement in ("parent_offspring", "one_to_one", "clique_rtr"):
        components = EDAComponents(
            seeding=seed_method,
            selection=TruncationSelection(ratio=selection_ratio),
            learning=learner,
            sampling=sampler,
            stop_condition=MaxGenerations(n_gen),
            replacement=ParentOffspringReplacement(window_size=window_size if rtr else 1),
        )
    elif use_rtr:
        components = _make_niching_components(learner, sampler, pop_size,
                                              selection_ratio, n_gen, window_size)
    else:
        components = _make_components(learner, sampler, pop_size, selection_ratio,
                                      n_gen, elitism, seeding=seed_method)
    return EDA(pop_size, n_vars, fitness_func, card, components,
               random_seed=random_seed, selection_weighting=selection_weighting,
               weighting_beta=weighting_beta)


class _JTTabularEDA(_BaseEDA):
    """Base for tabular junction-tree BN-EDAs (EBNA/BOA/LFDA/SARTRE style)."""

    _BASE = None  # overridden per subclass

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, elitism=True, k=8, max_parents=6, alpha=1.0,
                 mpc=False, random_seed=None, partial_sampling=False,
                 rtr=None, window_size=20, selection_weighting="uniform",
                 weighting_beta=1.0, replacement=None, different_cliques=False,
                 clique_selection="uniform", forbid_current=False,
                 allow_same_config=None, interaction_matrix=None, seeding=None, **extra_kwargs):
        eda = _make_bounded_bn_eda(self._BASE, n_vars, cardinality, fitness_func,
                                   pop_size, n_gen, selection_ratio, k, max_parents,
                                   alpha, mpc, random_seed, elitism=elitism,
                                   window_size=window_size,
                                   partial_sampling=partial_sampling,
                                   rtr=rtr,
                                   selection_weighting=selection_weighting,
                                   weighting_beta=weighting_beta,
                                   replacement=replacement,
                                   different_cliques=different_cliques,
                                   clique_selection=clique_selection,
                                   forbid_current=forbid_current,
                                   allow_same_config=allow_same_config,
                                   interaction_matrix=interaction_matrix,
                                   seeding=seeding,
                                   **extra_kwargs)
        super().__init__(eda)

    @property
    def n_evaluations(self) -> int:
        base = self._eda.n_evaluations if self._eda is not None else 0
        probe = 0
        if self._eda is not None and hasattr(self._eda, "components"):
            learner = getattr(self._eda.components, "learning", None)
            if learner is not None and getattr(learner, "probe_tracker", None) is not None:
                probe = learner.probe_tracker.eval_count
        return base + probe


class _JTDecisionGraphEDA(_BaseEDA):
    """Base for decision-graph junction-tree BN-EDAs (HBOA-Light style)."""

    _BASE = None  # overridden per subclass

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, window_size=20, k=8, max_parents=6, alpha=1.0,
                 mpc=False, random_seed=None, partial_sampling=False,
                 rtr=None, selection_weighting="uniform", weighting_beta=1.0,
                 replacement=None, different_cliques=False,
                 clique_selection="uniform", forbid_current=False,
                 allow_same_config=None, interaction_matrix=None):
        eda = _make_bounded_bn_eda(self._BASE, n_vars, cardinality, fitness_func,
                                   pop_size, n_gen, selection_ratio, k, max_parents,
                                   alpha, mpc, random_seed, window_size=window_size,
                                   partial_sampling=partial_sampling,
                                   rtr=rtr,
                                   selection_weighting=selection_weighting,
                                   weighting_beta=weighting_beta,
                                   replacement=replacement,
                                   different_cliques=different_cliques,
                                   clique_selection=clique_selection,
                                   forbid_current=forbid_current,
                                   allow_same_config=allow_same_config,
                                   interaction_matrix=interaction_matrix)
        super().__init__(eda)


class JT_EBNA_K2(_JTTabularEDA):
    """Bounded-treewidth ('junction-tree') EBNA with the penalised-K2 score.

    The bounded counterpart of :class:`EBNA_K2`: the same ``k2_pen`` learner, but
    confined to an MI k-tree scaffold so the network's treewidth is <= ``k`` by
    construction.  Set ``mpc=True`` (or use :class:`JT_EBNA_K2_MPC`) to inject the
    exact most-probable configuration each generation.
    """
    _BASE = "EBNA_K2"


class JT_EBNA_BIC(_JTTabularEDA):
    """Bounded-treewidth ('junction-tree') EBNA with the BIC score (cf. :class:`EBNA_BIC`)."""
    _BASE = "EBNA_BIC"


class JT_BOA(_JTTabularEDA):
    """Bounded-treewidth ('junction-tree') BOA (K2/BDe learner; cf. :class:`BOA`)."""
    _BASE = "BOA"


class JT_LFDA(_JTTabularEDA):
    """Bounded-treewidth ('junction-tree') LFDA (BIC greedy; cf. :class:`LFDA`)."""
    _BASE = "LFDA"


class JT_SARTRE(_JTTabularEDA):
    """Bounded-treewidth ('junction-tree') SARTRE-EDA (cf. :class:`SARTRE_EDA`)."""
    _BASE = "SARTRE"


class JT_A1_dt(_JTDecisionGraphEDA):
    """Bounded-treewidth ('junction-tree') HBOA-Light A1 (decision-tree CPDs; cf. :class:`HBOA_Light_A1`)."""
    _BASE = "A1_dt"


class JT_A2_dg(_JTDecisionGraphEDA):
    """Bounded-treewidth ('junction-tree') HBOA-Light A2 (decision graphs; cf. :class:`HBOA_Light_A2`)."""
    _BASE = "A2_dg"


class JT_A3_fast(_JTDecisionGraphEDA):
    """Bounded-treewidth ('junction-tree') HBOA-Light A3 (cached-statistics dg; cf. :class:`HBOA_Light_A3`)."""
    _BASE = "A3_fast"


class JT_A4_mdl(_JTDecisionGraphEDA):
    """Bounded-treewidth ('junction-tree') HBOA-Light A4 (bounded MDL dg; cf. :class:`HBOA_Light_A4`)."""
    _BASE = "A4_mdl"


class JT_A5_ndg(_JTDecisionGraphEDA):
    """Bounded-treewidth ('junction-tree') HBOA-Light A5 (non-search dg; cf. :class:`HBOA_Light_A5`)."""
    _BASE = "A5_ndg"


class JT_Scaffold(_JTTabularEDA):
    """Bounded-treewidth ('junction-tree') EDA using the MI k-tree scaffold
    directly as BN structure — no K2/BIC scoring/pruning layer.

    All scaffold edges are kept; CPDs are estimated by MLE with Laplace
    smoothing.  The treewidth guarantee is the same as the other JT variants
    (<=k by construction).  Uses the same tabular BN sampler as EBNA/BOA/LFDA.
    """
    _BASE = "scaffold_direct"


JT_scaffold_direct = JT_Scaffold


class JT_Screened_Random_Graph(_JTTabularEDA):
    """JT scaffold = AND-screened graph, random null-model screening (Direct Scaffold Graph)."""
    _BASE = "screened_random_graph"


class JT_Screened_GTest_Graph(_JTTabularEDA):
    """JT scaffold = AND-screened graph, Bonferroni G-test screening (Direct Scaffold Graph)."""
    _BASE = "screened_gtest_graph"


class JT_Screened_MinLink_Graph(_JTTabularEDA):
    """JT scaffold = AND-screened graph, minimum-linkage screening (Direct Scaffold Graph)."""
    _BASE = "screened_minlink_graph"


class JT_Screened_Random_KTree(_JTTabularEDA):
    """Screened k-tree scaffolding with random null-model screening."""
    _BASE = "screened_random_ktree"


class JT_Screened_GTest_KTree(_JTTabularEDA):
    """Screened k-tree scaffolding with Bonferroni G-test screening."""
    _BASE = "screened_gtest_ktree"


class JT_Screened_MinLink_KTree(_JTTabularEDA):
    """Screened k-tree scaffolding with minimum-linkage screening."""
    _BASE = "screened_minlink_ktree"


class JT_Screened_APSoftmax_Graph(_JTTabularEDA):
    """JT scaffold from softmax-fuzzy overlapping AP (Alg. 1), screened graph scaffold."""
    _BASE = "screened_apsoft_graph"


class JT_Screened_APMargin_Graph(_JTTabularEDA):
    """JT scaffold from net-affinity margin overlapping AP (Alg. 2), screened graph scaffold."""
    _BASE = "screened_apmargin_graph"


class JT_Screened_APKnn_Graph(_JTTabularEDA):
    """JT scaffold from exemplar-kNN overlapping AP (Alg. 3), screened graph scaffold."""
    _BASE = "screened_apknn_graph"


class JT_Screened_APSoftmax_KTree(_JTTabularEDA):
    """JT scaffold from softmax-fuzzy overlapping AP (Alg. 1), screened k-tree scaffold."""
    _BASE = "screened_apsoft_ktree"


class JT_Screened_APMargin_KTree(_JTTabularEDA):
    """JT scaffold from net-affinity margin overlapping AP (Alg. 2), screened k-tree scaffold."""
    _BASE = "screened_apmargin_ktree"


class JT_Screened_APKnn_KTree(_JTTabularEDA):
    """JT scaffold from exemplar-kNN overlapping AP (Alg. 3), screened k-tree scaffold."""
    _BASE = "screened_apknn_ktree"
JT_Scaffold_Direct = JT_Scaffold


class JT_Scaffold_Sparse_GTest(_JTTabularEDA):
    """Bounded-treewidth EDA with G-test statistical independence pruning on scaffold."""
    _BASE = "scaffold_sparse_gtest"

JT_scaffold_sparse_gtest = JT_Scaffold_Sparse_GTest


class JT_Scaffold_AccumBP(_JTTabularEDA):
    """Bounded-treewidth EDA using accumulated bivariate probabilities (EMA alpha=0.5)."""
    _BASE = "scaffold_accumbp"

JT_scaffold_accumbp = JT_Scaffold_AccumBP


class JT_Scaffold_AccumBP_GTest(_JTTabularEDA):
    """Bounded-treewidth EDA combining AccumBP with G-test statistical pruning."""
    _BASE = "scaffold_accumbp_gtest"

JT_scaffold_accumbp_gtest = JT_Scaffold_AccumBP_GTest


class JT_Scaffold_NMI(_JTTabularEDA):
    """Bounded-treewidth EDA using Normalized Mutual Information scaffold."""
    _BASE = "scaffold_nmi"

JT_scaffold_nmi = JT_Scaffold_NMI


class JT_Scaffold_NMI_GTest(_JTTabularEDA):
    """Bounded-treewidth EDA with NMI scaffold and G-test statistical pruning."""
    _BASE = "scaffold_nmi_gtest"

JT_scaffold_nmi_gtest = JT_Scaffold_NMI_GTest


class JT_Scaffold_LT(_JTTabularEDA):
    """Bounded-treewidth EDA with Linkage Tree hierarchical agglomerative clustering."""
    _BASE = "scaffold_lt"

JT_scaffold_lt = JT_Scaffold_LT


class JT_Scaffold_FLT(_JTTabularEDA):
    """Bounded-treewidth EDA with Filtered Linkage Tree clustering."""
    _BASE = "scaffold_flt"

JT_scaffold_flt = JT_Scaffold_FLT


class JT_Scaffold_Active_Probe(_JTTabularEDA):
    """Bounded-treewidth EDA with targeted candidate-edge active perturbation probing."""
    _BASE = "scaffold_probe"

JT_scaffold_active_probe = JT_Scaffold_Active_Probe
JT_scaffold_probe = JT_Scaffold_Active_Probe


class JT_Scaffold_Active_Probe_Dyn(_JTTabularEDA):
    """Bounded-treewidth EDA with dynamic on-demand active probing with cache."""
    _BASE = "scaffold_probe_dyn"

JT_scaffold_active_probe_dyn = JT_Scaffold_Active_Probe_Dyn
JT_scaffold_probe_dyn = JT_Scaffold_Active_Probe_Dyn


class JT_Scaffold_AccumBP_Probe(_JTTabularEDA):
    """Bounded-treewidth EDA combining AccumBP with active probe confirmation."""
    _BASE = "scaffold_accumbp_probe"

JT_scaffold_accumbp_probe = JT_Scaffold_AccumBP_Probe


class JT_Scaffold_Diag_Clean(_JTTabularEDA):
    """Bounded-treewidth EDA with diagnostic local ascent signal boosting on clones."""
    _BASE = "scaffold_diag_clean"

JT_scaffold_diag_clean = JT_Scaffold_Diag_Clean


class JT_Scaffold_Epoch(_JTTabularEDA):
    """Bounded-treewidth EDA with epoch-based (E=5) structure stabilization."""
    _BASE = "scaffold_epoch"

JT_scaffold_epoch = JT_Scaffold_Epoch
JT_scaffold_epoch_refresh = JT_Scaffold_Epoch


class JT_Scaffold_MPC_Feedback(_JTTabularEDA):
    """Bounded-treewidth EDA with MPC quality-feedback adaptive refresh."""
    _BASE = "scaffold_mpc_feedback"

JT_scaffold_mpc_feedback = JT_Scaffold_MPC_Feedback


class JT_Scaffold_MPC_Probe(_JTTabularEDA):
    """Bounded-treewidth EDA with MPC-centered active perturbation probing."""
    _BASE = "scaffold_mpc_probe"

JT_scaffold_mpc_probe = JT_Scaffold_MPC_Probe


class JT_Scaffold_AccumNMI_GTest(_JTTabularEDA):
    """Bounded-treewidth EDA with Accumulated NMI and G-test pruning."""
    _BASE = "scaffold_accumnmi_gtest"

JT_scaffold_accumnmi_gtest = JT_Scaffold_AccumNMI_GTest


class JT_Scaffold_MPC_Clique_GOM(_JTTabularEDA):
    """Bounded-treewidth EDA with MPC Backbone + Clique Partial Sampling (GOM)."""
    _BASE = "scaffold_mpc_clique_gom"

JT_scaffold_mpc_clique_gom = JT_Scaffold_MPC_Clique_GOM


class JT_Scaffold_MPC_Diagnosed_AccumBP(_JTTabularEDA):
    """Bounded-treewidth EDA with MPC Discrepancy Attribution & Deception Shattering."""
    _BASE = "scaffold_mpc_diagnosed_accumbp"

JT_scaffold_mpc_diagnosed_accumbp = JT_Scaffold_MPC_Diagnosed_AccumBP


class JT_Scaffold_Omnibus(_JTTabularEDA):
    """Unified Bounded-treewidth EDA combining AccumNMI, G-test, MPC Diagnosis,
    Historical Dirichlet Smoothing, and MPC-Backbone Partial Sampling."""
    _BASE = "scaffold_omnibus"

JT_scaffold_omnibus = JT_Scaffold_Omnibus


class JT_EBNA_K2_MPC(JT_EBNA_K2):
    """:class:`JT_EBNA_K2` with the most-probable configuration inserted every
    generation (``mpc=True``; the BN analogue of MN-FDA-P)."""

    def __init__(self, *args, **kwargs):
        kwargs["mpc"] = True
        super().__init__(*args, **kwargs)


class JT_A1_dt_MPC(JT_A1_dt):
    """:class:`JT_A1_dt` with the most-probable configuration inserted every
    generation (``mpc=True``)."""

    def __init__(self, *args, **kwargs):
        kwargs["mpc"] = True
        super().__init__(*args, **kwargs)


# ---------------------------------------------------------------------------
# Structured variants (accepting a priori interaction matrix)
# ---------------------------------------------------------------------------
JT_EBNA_K2_R = JT_EBNA_K2
JT_EBNA_BIC_R = JT_EBNA_BIC
JT_BOA_R = JT_BOA
JT_LFDA_R = JT_LFDA
JT_SARTRE_R = JT_SARTRE
JT_A1_dt_R = JT_A1_dt
JT_A2_dg_R = JT_A2_dg
JT_A3_fast_R = JT_A3_fast
JT_A4_mdl_R = JT_A4_mdl
JT_A5_ndg_R = JT_A5_ndg
JT_scaffold_direct_r = JT_Scaffold
JT_Scaffold_Direct_R = JT_Scaffold
JT_scaffold_r = JT_Scaffold


# ---------------------------------------------------------------------------
# JT_VID — Variable Interaction Detection + fixed-scaffold JT EDA
# ---------------------------------------------------------------------------

class JT_VID(_BaseEDA):
    """Perturbation-based Variable Interaction Detection + fixed-scaffold JT EDA.

    **Phase 1 (VID probe):**  Evaluate 1 + n + C(n,2) perturbation solutions
    per baseline to discover pairwise variable interactions.  The interaction
    strength matrix R (continuous, not boolean) records |delta_ij| for every
    pair.  Multiple baselines (``n_baselines``) take the max |delta| across
    baselines for robustness.

    **Phase 2 (optimisation):**  Build a k-tree scaffold from R (using the same
    MI-guided k-tree algorithm, with R replacing MI).  The scaffold is **fixed**
    for the remainder of the run — only CPDs are re-estimated each generation.
    The initial population is the best ``pop_size`` solutions from the probe
    phase.  Uses ParentOffspringReplacement, inverse-entropy clique selection,
    forbid_current=True, and MPC.

    The VID probe evaluations count toward the overall evaluation budget.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen :
        Standard EDA parameters.
    k : int
        Treewidth bound for the k-tree scaffold (default 8).
    n_baselines : int
        Number of random baselines for the VID probe (default 1).
    alpha : float
        Laplace smoothing for CPD estimation (default 1.0).
    mpc : bool
        Insert most-probable configuration each generation (default True).
    partial_sampling : int or bool
        Number of cliques for partial-sampling (default 1).
    clique_selection : str
        Clique selection strategy (default ``"inverse_entropy"``).
    forbid_current : bool
        Forbid current configuration in partial sampling (default True).
    selection_weighting : str
        ``"proportional"`` (default), ``"uniform"``, or ``"boltzmann"``.
    random_seed : int or None
        Seed for reproducibility.

    Aliases: ``JT_DSMGA``, ``JT_Probe``, ``JT_DSM``.
    """

    def __init__(
        self,
        n_vars,
        cardinality,
        fitness_func,
        pop_size=100,
        n_gen=50,
        selection_ratio=0.5,
        k=8,
        alpha=1.0,
        n_baselines=1,
        mpc=True,
        random_seed=None,
        partial_sampling=1,
        clique_selection="inverse_entropy",
        forbid_current=True,
        selection_weighting="proportional",
        weighting_beta=1.0,
        eval_budget=None,
    ):
        self._vid_params = dict(
            n_vars=n_vars,
            cardinality=cardinality,
            fitness_func=fitness_func,
            pop_size=pop_size,
            n_gen=n_gen,
            selection_ratio=selection_ratio,
            k=k,
            alpha=alpha,
            n_baselines=n_baselines,
            mpc=mpc,
            random_seed=random_seed,
            partial_sampling=partial_sampling,
            clique_selection=clique_selection,
            forbid_current=forbid_current,
            selection_weighting=selection_weighting,
            weighting_beta=weighting_beta,
            eval_budget=eval_budget,
        )
        # _eda is built lazily during run(), after the VID probe
        self._eda = None
        self._vid_eval_count = 0
        self._vid_result = None

    def run(self, cache_config=None, verbose=False):
        from pateda.learning.variable_interaction import detect_variable_interactions
        from pateda.learning.bounded_bn import build_mi_ktree
        from pateda.learning.fixed_scaffold import LearnFixedScaffoldBN
        from pateda.seeding.seed_thispop import SeedThisPop
        from pateda.stop_conditions.composite import CompositeStop
        from pateda.stop_conditions.max_evaluations import MaxEvaluations

        p = self._vid_params
        n_vars = p["n_vars"]
        card = _to_cardinality(p["cardinality"], n_vars)
        k = p["k"]
        rng = np.random.default_rng(p["random_seed"])
        eval_budget = p["eval_budget"]

        # --- Phase 1: VID probe ---
        vid_result = detect_variable_interactions(
            p["fitness_func"],
            n_vars,
            rng=rng,
            n_baselines=p["n_baselines"],
            eval_budget=eval_budget,
        )
        self._vid_eval_count = vid_result["eval_count"]
        self._vid_result = vid_result
        R = vid_result["R"]

        if verbose:
            n_interact = int(np.sum(vid_result["adjacency"]) // 2)
            print(
                f"[JT_VID] Probe: {vid_result['eval_count']} evals, "
                f"{n_interact} interactions detected, "
                f"best_f={vid_result['best_fitness']:.6f}, "
                f"complete={vid_result['complete']}"
            )

        if not vid_result["complete"] or vid_result["eval_count"] == 0:
            # Budget exhausted during probe — return best found so far
            from pateda.core.eda import Statistics
            stats = Statistics()
            if vid_result["all_fitness"].size > 0:
                stats.best_fitness_overall = vid_result["best_fitness"]
                stats.best_individual = vid_result["best_solution"]
                stats.generation_found = 0
                stats.best_fitness.append(vid_result["best_fitness"])
                stats.mean_fitness.append(float(np.mean(vid_result["all_fitness"])))
                stats.std_fitness.append(float(np.std(vid_result["all_fitness"])))
            from pateda.core.eda import Cache
            return stats, Cache()

        # --- Build scaffold from R ---
        ktree, order, candidate_parents = build_mi_ktree(R, k)

        adj = np.zeros((n_vars, n_vars), dtype=int)
        for v in range(n_vars):
            for pa in candidate_parents[v]:
                if vid_result["adjacency"][pa, v] != 0:
                    adj[pa, v] = 1

        if verbose:
            n_edges = int(np.sum(adj))
            print(f"[JT_VID] Scaffold: {n_edges} directed edges, treewidth<={k}")

        # --- Phase 2: fixed-structure EDA ---
        learner = LearnFixedScaffoldBN(
            adjacency=adj, order=order, ktree=ktree, k=k, alpha=p["alpha"],
        )

        # Build initial population from probe solutions (best pop_size)
        pop_size = p["pop_size"]
        all_sol = vid_result["all_solutions"]
        all_fit = vid_result["all_fitness"]
        if len(all_fit) >= pop_size:
            top_idx = np.argsort(all_fit)[-pop_size:]
            init_pop = all_sol[top_idx]
        else:
            n_extra = pop_size - len(all_fit)
            extra_pop = rng.integers(0, 2, size=(n_extra, n_vars)).astype(int)
            init_pop = np.vstack([all_sol, extra_pop]) if len(all_sol) > 0 else extra_pop

        # Set up sampler
        k_blocks = 1 if p["partial_sampling"] is True else int(p["partial_sampling"])
        c_sel = str(p["clique_selection"]).lower()
        if c_sel in ("inv_entropy", "inverse_entropy", "min_entropy", "inverse"):
            sampler = SampleInvEntropyCliquePartial(
                n_samples=pop_size, k=k_blocks, forbid_current=p["forbid_current"],
            )
        elif c_sel in ("entropy", "max_entropy", "prop_entropy"):
            sampler = SampleEntropyCliquePartial(
                n_samples=pop_size, k=k_blocks, forbid_current=p["forbid_current"],
            )
        else:
            sampler = SamplePartialJT(
                n_samples=pop_size, k=k_blocks, selection_ratio=p["selection_ratio"],
            )
        if p["mpc"]:
            sampler = SampleBNWithMPC(base_sampler=sampler, n_samples=pop_size)

        remaining_budget = None
        if eval_budget is not None:
            remaining_budget = max(0, eval_budget - self._vid_eval_count)

        effective_n_gen = p["n_gen"]
        if remaining_budget is not None:
            effective_n_gen = min(
                p["n_gen"], max(5, int(remaining_budget // pop_size) + 1)
            )

        stop_conditions = [MaxGenerations(effective_n_gen)]
        if remaining_budget is not None:
            stop_conditions.append(MaxEvaluations(remaining_budget))
        stop = CompositeStop(stop_conditions, mode="any") if len(stop_conditions) > 1 else stop_conditions[0]

        seeder = SeedThisPop()
        components = EDAComponents(
            seeding=seeder,
            seeding_params={"initial_population": init_pop},
            selection=TruncationSelection(ratio=p["selection_ratio"]),
            learning=learner,
            sampling=sampler,
            stop_condition=stop,
            replacement=ParentOffspringReplacement(window_size=1),
        )

        eda = EDA(
            pop_size=pop_size,
            n_vars=n_vars,
            fitness_func=p["fitness_func"],
            cardinality=card,
            components=components,
            random_seed=p["random_seed"],
            selection_weighting=p["selection_weighting"],
            weighting_beta=p["weighting_beta"],
        )
        self._eda = eda

        stats, cache = eda.run(cache_config=cache_config, verbose=verbose)

        return stats, cache

    @property
    def n_evaluations(self):
        eda_evals = 0
        if self._eda is not None:
            eda_evals = self._eda.n_evaluations
        return self._vid_eval_count + eda_evals

    @property
    def generation(self):
        if self._eda is not None:
            return self._eda.generation
        return 0

    @property
    def vid_result(self):
        """Access the VID probe result dict (R matrix, adjacency, solutions, etc.)."""
        return self._vid_result


JT_DSMGA = JT_VID
JT_Probe = JT_VID
JT_DSM = JT_VID


# ---------------------------------------------------------------------------
# AffEDA
# ---------------------------------------------------------------------------

class AffEDA(_BaseEDA):
    """
    Affinity-based EDA (Aff-EDA).

    Uses affinity propagation on mutual information to discover variable
    cliques, then builds a factorized model over these cliques.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see UMDA.
    max_clique_size : int
        Maximum number of variables per clique.
    alpha : float
        Laplace smoothing pseudo-count (0 = no smoothing).
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        max_clique_size: int = 5,
        alpha: float = 1.0,
        random_seed: Optional[int] = None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnAffinityFactorization(max_clique_size=max_clique_size, alpha=alpha)
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# AffEDASparse (AffEDA on a significance-gated MI matrix)
# ---------------------------------------------------------------------------

class AffEDASparse(_BaseEDA):
    """
    AffEDA-sparse: affinity-propagation factorization on a significance-gated
    mutual-information matrix (approach C).

    Before affinity propagation, non-significant mutual-information entries (per a
    G-test with multiple-testing correction) are floored so those pairs are not
    clustered together, yielding a cleaner factorization and a better-conditioned
    similarity matrix.  Uses AffEDA's vectorized MI and clique-table kernels.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, max_clique_size, alpha, random_seed : see AffEDA.
    threshold : float
        Significance level for the G-test (default 0.05).
    correction : str
        Multiple-testing correction: ``"fdr_bh"`` (default), ``"holm"``,
        ``"bonferroni"`` or ``"none"``.
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        max_clique_size: int = 5,
        alpha: float = 1.0,
        threshold: float = 0.05,
        correction: str = "fdr_bh",
        random_seed: Optional[int] = None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnAffinitySparse(
            max_clique_size=max_clique_size, alpha=alpha,
            threshold=threshold, correction=correction,
        )
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# AffEDASparseNMI (AffEDA-Sparse using Normalised Mutual Information)
# ---------------------------------------------------------------------------

class AffEDASparseNMI(_BaseEDA):
    """
    AffEDA-sparse with Normalised Mutual Information as similarity.

    Identical to AffEDASparse except affinity propagation clusters on
    NMI(i,j) = MI(i,j) / sqrt(H(X_i)·H(X_j)) instead of raw MI.
    The G-test gating still uses raw MI (the statistic is absolute).

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, max_clique_size, alpha, random_seed : see AffEDA.
    threshold : float
        Significance level for the G-test (default 0.05).
    correction : str
        Multiple-testing correction (default ``"fdr_bh"``).
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        max_clique_size: int = 5,
        alpha: float = 1.0,
        threshold: float = 0.05,
        correction: str = "fdr_bh",
        random_seed: Optional[int] = None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnAffinitySparseNMI(
            max_clique_size=max_clique_size, alpha=alpha,
            threshold=threshold, correction=correction,
        )
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# AffEDAOpt (optimised AffEDA — all paper algorithms + performance)
# ---------------------------------------------------------------------------

class AffEDAOpt(_BaseEDA):
    """
    Optimised AffEDA with all paper algorithms and performance improvements.

    Adds connected-component pre-processing, partitioning improvement,
    adaptive delta, damping escalation, custom numpy AP, and MI caching.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see AffEDA.
    max_clique_size : int
        Maximum clique size.  0 = adaptive (paper formula).
    alpha : float
        Laplace smoothing pseudo-count.
    pi_max_iter : int
        Partitioning improvement iterations (paper Algorithm 3).
    use_numpy_ap : bool
        Use custom numpy AP instead of sklearn (faster).
    damping_escalation : bool
        Escalate damping on AP non-convergence (paper Algorithm 4).
    mi_cache_tol : float
        Skip MI recomputation when Frobenius change < tol (0 = disabled).
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        max_clique_size: int = 0,
        alpha: float = 1.0,
        pi_max_iter: int = 3,
        use_numpy_ap: bool = True,
        damping_escalation: bool = True,
        mi_cache_tol: float = 0.0,
        random_seed: Optional[int] = None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnAffinityFactorizationOpt(
            max_clique_size=max_clique_size, alpha=alpha,
            pi_max_iter=pi_max_iter, use_numpy_ap=use_numpy_ap,
            damping_escalation=damping_escalation,
            mi_cache_tol=mi_cache_tol,
        )
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# MKEDA (k-order Markov chain EDA)
# ---------------------------------------------------------------------------

class MKEDA(_BaseEDA):
    """
    k-order Markov Chain EDA (MK-EDA).

    Models variables as a k-order Markov chain, where each variable depends
    on the k preceding variables in a fixed ordering.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see UMDA.
    k : int
        Markov order (default 1).
    alpha : float
        Laplace smoothing pseudo-count (0 = no smoothing).
    sparse : bool or "auto"
        Store only observed parent contexts and fall back to the smoothed marginal
        for unseen contexts (high-cardinality variables).  See ``LearnMarkovChain``.
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        k: int = 1,
        alpha: float = 1.0,
        random_seed: Optional[int] = None,
        sparse=False,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnMarkovChain(k=k, alpha=alpha, sparse=sparse)
        sampler = SampleMarkovChain(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# MTED (Mixture of Trees EDA)
# ---------------------------------------------------------------------------

class MTED(_BaseEDA):
    """
    Mixture of Trees EDA (MT-EDA).

    Combines multiple tree-structured models in a mixture, enabling modelling
    of multimodal distributions.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see UMDA.
    n_trees : int
        Number of tree components in the mixture.
    alpha : float
        Laplace smoothing pseudo-count (0 = no smoothing).
    weight_learning : str
        Method for learning mixture weights: "uniform", "em", or
        "fitness_proportional".
    use_priors : bool
        If True, add priors to prevent premature convergence (mutation-like
        effect as described in RepMutMTFDA).
    use_adaptive : bool
        If True, stop learning early when the model probability of the data
        reaches ``adaptive_mu`` (avoids overfitting).
    adaptive_mu : float
        Threshold for adaptive learning (default 0.9).
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        n_trees: int = 5,
        alpha: float = 1.0,
        weight_learning: str = "uniform",
        use_priors: bool = False,
        use_adaptive: bool = False,
        adaptive_mu: float = 0.9,
        random_seed: Optional[int] = None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnMixtureTrees(
            n_components=n_trees,
            alpha=alpha,
            weight_learning=weight_learning,
            use_priors=use_priors,
            use_adaptive=use_adaptive,
            truncation_ratio=selection_ratio,
            adaptive_mu=adaptive_mu,
        )
        sampler = SampleMixtureTrees(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# MNFDA
# ---------------------------------------------------------------------------

class MNFDA(_BaseEDA):
    """
    Markov Network Factorized Distribution Algorithm (MN-FDA).

    Learns a running-intersection **forest** MN-FDA factorization that is
    scalable to large ``n``: a multiple-testing-corrected, degree-bounded
    **sparse** dependency graph (MN-FDA-sparse); **per-variable cliques** instead
    of maximal-clique enumeration (MN-FDA-S); and a running-intersection
    **forest** of bounded treewidth (MN-FDA-F).  New solutions are sampled with
    PLS (``SampleFDA``).  See :class:`~pateda.learning.mnfda.LearnMNFDA`.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see UMDA.
    max_clique_size : int
        Target clique size ``k`` (default 5); bounds the forest treewidth to
        ``k - 1``.
    correction : str
        Multiple-testing correction for the sparse graph: ``"fdr_bh"`` (default),
        ``"holm"``, ``"bonferroni"`` or ``"none"``.
    max_neighborhood : int or None
        Per-variable cap ``k`` on the strongest-MI significant neighbours
        (default 6).
    order : int
        Order of the interactions used to constrain the parent set (default 0).
        ``0`` keeps the ``k`` strongest-MI neighbours; ``1`` adds a PC-style
        order-1 conditional-independence pruning over the ``2k`` strongest-MI
        candidates (cached across variables).  See
        :class:`~pateda.learning.mnfda.LearnMNFDA`.
    edge_test : bool
        If True (default) filter edges by the significance test first; if False,
        skip the test and keep the ``k`` (order 0) or ``2k``-then-CI (order 1)
        highest-MI partners per variable regardless of MI magnitude.
    use_ess : bool
        If True, use the effective sample size of the (weighted) selection in the
        chi-square statistic, which prevents concentrated weights (e.g. Boltzmann
        selection) from densifying the graph.  Default False.
    local_opt : LocalOptMethod or None
        Optional local-search component applied to the whole population each
        generation (e.g. a bounded hill climber to concentrate the population and
        strengthen the dependency signal).  ``None`` (default) disables it.
    local_opt_params : dict or None
        Extra parameters forwarded to ``local_opt.optimize`` each generation.
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        max_clique_size: int = 5,
        correction: str = "fdr_bh",
        max_neighborhood: Optional[int] = 6,
        order: int = 0,
        edge_test: bool = True,
        use_ess: bool = False,
        alpha: float = 1.0,
        limit_table_size: bool = True,
        random_seed: Optional[int] = None,
        threshold_formula=None,
        use_permutation_null: bool = False,
        local_opt=None,
        local_opt_params=None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnMNFDA(
            max_clique_size=max_clique_size, correction=correction,
            max_neighborhood=max_neighborhood, order=order, edge_test=edge_test,
            use_ess=use_ess, alpha=alpha,
            limit_table_size=limit_table_size,
            return_factorized=True, random_state=random_seed,
            threshold_formula=threshold_formula,
            use_permutation_null=use_permutation_null)
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio,
                                     n_gen, elitism, local_opt=local_opt,
                                     local_opt_params=local_opt_params)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# MNFDAR (MN-FDA with random restarts)
# ---------------------------------------------------------------------------

class MNFDAR(_BaseEDA):
    """
    MN-FDA with random ordering (MN-FDA_r).

    Like MN-FDA but uses random variable orderings during sampling to
    improve exploration.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, max_clique_size, random_seed : see MNFDA.
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        max_clique_size: int = 3,
        interaction_matrix: Optional[np.ndarray] = None,
        random_seed: Optional[int] = None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        if interaction_matrix is None:
            # Default: full interaction matrix (all pairs allowed).
            interaction_matrix = np.ones((n_vars, n_vars), dtype=int)
        learner = LearnMNFDAR(
            interaction_matrix=interaction_matrix,
            max_clique_size=max_clique_size,
            return_factorized=True,
        )
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# MNEDAG (Markov-network EDA with G-test + Gibbs sampling)
# ---------------------------------------------------------------------------

class MNEDAG(_BaseEDA):
    """
    Markov-network EDA with the G-test and Gibbs sampling (MN-EDAG).

    Learns an undirected Markov network from a G-test of pairwise independence
    and samples new solutions with Gibbs sampling over per-variable conditional
    tables.  (Previously named MN-FDAG; renamed because a Markov-network model
    sampled with Gibbs sampling is an MN-EDA.  The old default ``alpha = 1.05``
    that produced complete graphs is fixed to ``alpha = 0.05`` in
    :class:`LearnMNEDAG`.)

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, max_clique_size, random_seed : see MNFDA.
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        max_clique_size: int = 3,
        random_seed: Optional[int] = None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        # return_factorized=False → returns MarkovNetworkModel required by SampleGibbs
        learner = LearnMNEDAG(max_clique_size=max_clique_size, return_factorized=False)
        sampler = SampleGibbs(n_samples=pop_size, IT=2)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# MNFDAP (MN-FDA + most-probable configuration inserted)
# ---------------------------------------------------------------------------

class MNFDAP(_BaseEDA):
    """
    MN-FDA-P: the :class:`MNFDA` model plus its exact most-probable configuration.

    Identical learner to :class:`MNFDA` (sparse graph -> per-variable cliques ->
    running-intersection forest), but each generation the exact most-probable
    configuration (MPC) of that forest is computed by junction-tree max-product
    and inserted into the new population; the remaining ``pop_size - 1``
    individuals are sampled with PLS (``SampleFDAWithMPC``).  The forest's bounded
    treewidth (``<= max_clique_size - 1``) keeps the MPC always tractable.

    Parameters
    ----------
    See :class:`MNFDA` (identical arguments).
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        max_clique_size: int = 5,
        correction: str = "fdr_bh",
        max_neighborhood: Optional[int] = 6,
        order: int = 0,
        edge_test: bool = True,
        use_ess: bool = False,
        alpha: float = 1.0,
        limit_table_size: bool = True,
        random_seed: Optional[int] = None,
        threshold_formula=None,
        local_opt=None,
        local_opt_params=None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnMNFDA(
            max_clique_size=max_clique_size, correction=correction,
            max_neighborhood=max_neighborhood, order=order, edge_test=edge_test,
            use_ess=use_ess, alpha=alpha,
            limit_table_size=limit_table_size,
            return_factorized=True, random_state=random_seed,
            threshold_formula=threshold_formula)
        sampler = SampleFDAWithMPC(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio,
                                     n_gen, elitism, local_opt=local_opt,
                                     local_opt_params=local_opt_params)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# MNFDAG (MN-FDA with the G-test, PLS sampling)
# ---------------------------------------------------------------------------

class MNFDAG(_BaseEDA):
    """
    MN-FDA with the G-test (MN-FDAG).

    Identical to MN-FDA — same maximal-clique factorization, clique splitting at
    ``max_clique_size``, clique ordering, probability tables and PLS sampling
    (``SampleFDA``) — but the pairwise dependencies are detected with the G-test
    (exact degrees of freedom) instead of the chi-square (df = 1) test.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, max_clique_size, random_seed : see MNFDA.
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        max_clique_size: int = 3,
        random_seed: Optional[int] = None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        # return_factorized=True → FactorizedModel sampled with PLS (SampleFDA),
        # exactly as MN-FDA.
        learner = LearnMNFDAG(max_clique_size=max_clique_size, return_factorized=True)
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# MNFDAGR (MN-FDAg with random restarts)
# ---------------------------------------------------------------------------

class MNFDAGR(_BaseEDA):
    """
    MN-FDAg with random ordering (MN-FDAg_r).

    Like MN-FDAg but uses random variable orderings during Gibbs sampling.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, max_clique_size, random_seed : see MNFDA.
    gibbs_IT : int
        Iteration factor; Gibbs runs ``IT * n * ln(n)`` sweeps (default 2).
    gibbs_iterations : int or None
        Fixed number of Gibbs sweeps, overriding the auto schedule.
    gibbs_max_iterations : int or None
        Hard cap on the auto ``IT * n * ln(n)`` schedule — bounds the
        per-generation Gibbs cost at large n without fixing a constant count.
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        max_clique_size: int = 3,
        interaction_matrix: Optional[np.ndarray] = None,
        gibbs_IT: int = 2,
        gibbs_iterations: Optional[int] = None,
        gibbs_max_iterations: Optional[int] = None,
        random_seed: Optional[int] = None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        if interaction_matrix is None:
            # Default: full interaction matrix (all pairs allowed).
            # return_factorized=False → returns MarkovNetworkModel required by
            # SampleGibbs.
            interaction_matrix = np.ones((n_vars, n_vars), dtype=int)
        learner = LearnMNFDAGR(
            interaction_matrix=interaction_matrix,
            max_clique_size=max_clique_size,
            return_factorized=False,
        )
        # Gibbs cost grows as IT*n*ln(n); ``gibbs_max_iterations`` caps that
        # schedule (or set ``gibbs_iterations`` for a fixed count) to bound the
        # per-generation sampling time at large n.
        sampler = SampleGibbs(
            n_samples=pop_size, IT=gibbs_IT,
            n_iterations=gibbs_iterations,
            max_iterations=gibbs_max_iterations,
        )
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# MOA (Markovianity-based Optimization Algorithm)
# ---------------------------------------------------------------------------

class MOA(_BaseEDA):
    """
    Markovianity-Based Optimization Algorithm (MOA).

    Learns local Markov neighborhoods for each variable and samples via
    Gibbs sampling.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see UMDA.
    k_neighbors : int
        Number of Markov neighbors per variable.
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        k_neighbors: int = 3,
        random_seed: Optional[int] = None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnMOA(k_neighbors=k_neighbors)
        sampler = SampleGibbs(n_samples=pop_size, IT=2)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


class MNEDA(_BaseEDA):
    """
    Markov Network EDA (MN-EDA) using **Kikuchi approximations**.

    Faithful to Santana (2005), *Estimation of Distribution Algorithms with
    Kikuchi Approximations*, Evolutionary Computation 13(1):67-97
    (docs/papers_for_PROBLEMS/Kikuchi/LastKikuchiLast.pdf). Each generation it
    learns a Kikuchi approximation ``k(x) = prod_R p(x_R)**c_R`` over a region-based
    decomposition of the independence graph (:class:`LearnKikuchi`) and generates
    new points by **Gibbs sampling** from the (approximate) normalized distribution
    (:class:`SampleKikuchi`). Captures the "messy" (overlapping, invalid)
    factorizations that ordinary FDAs cannot, at the cost of MCMC sampling.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see :class:`UMDA`.
    alpha : float
        Chi-square independence-test significance (paper uses 0.75).
    max_neighbors : int
        Neighbourhood cap ``r-1`` of the graph refinement (paper §6.2; default 9).
    max_clique_size : int, optional
        Hard cap on region size (drops weakest-MI members of oversized cliques).
    IT : int
        Gibbs iteration factor (sweeps = ``IT * n * ln n``).
    exact_if_chordal : bool
        When the learned region decomposition is chordal (a junction tree), sample
        exactly by ancestral junction-tree sampling instead of Gibbs (O(N*n)); falls
        back to Gibbs otherwise.
    use_c_gibbs : bool
        Opt in to the compiled Gibbs kernel (one independent chain per individual; same
        limiting distribution, different random stream; see ``SampleKikuchi``).
    """

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, elitism=True, alpha=0.75, max_neighbors=9,
                 max_clique_size=None, IT=4, random_seed=None, use_c_gibbs=False,
                 exact_if_chordal=False):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnKikuchi(alpha=alpha, max_neighbors=max_neighbors,
                               max_clique_size=max_clique_size)
        sampler = SampleKikuchi(n_samples=pop_size, IT=IT, use_c=use_c_gibbs,
                                exact_if_chordal=exact_if_chordal)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


class MixKikuchiEDA(_BaseEDA):
    """
    Mixture of Kikuchi Approximations EDA (MK-EDA / MIX-KIKUCHI).

    Faithful to Santana, Larranaga & Lozano (2006), *Mixtures of Kikuchi
    Approximations*, ECML 2006, LNAI 4212:365-376
    (docs/papers_for_PROBLEMS/Kikuchi/Mixtures of Kikuchi Approximations.pdf). Learns
    a mixture ``k^m(x) = sum_j lambda_j k_j(x)`` of ``m`` Kikuchi components with a
    Kikuchi-EM algorithm (:class:`LearnMixtureKikuchi`) and samples by drawing a
    component ``j`` with probability ``lambda_j`` and Gibbs-sampling from ``k_j``
    (:class:`SampleMixtureKikuchi`).

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see :class:`UMDA`.
    n_components : int
        Number ``m`` of Kikuchi components.
    em_iters : int
        Maximum Kikuchi-EM iterations.
    max_neighbors, IT : see :class:`MNEDA`.
    """

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, elitism=True, n_components=3, em_iters=5,
                 max_neighbors=9, IT=4, random_seed=None):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnMixtureKikuchi(n_components=n_components, em_iters=em_iters,
                                      max_neighbors=max_neighbors,
                                      random_state=random_seed)
        sampler = SampleMixtureKikuchi(n_samples=pop_size, IT=IT)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# MN-FDA scaling variants (Methods 1–4): accumulated statistics / archive
# ---------------------------------------------------------------------------

class MNFDAAccumBP(_BaseEDA):
    """MN-FDA with accumulated bivariate probability tables (Method 1).

    Smooths bivariate probability estimates across generations with an EMA,
    then computes MI from the accumulated table for structure learning. Clique
    tables are always learned from the current selected population.

    Parameters
    ----------
    ema_alpha : float
        EMA decay (0 < alpha < 1). Default 0.8.
    See :class:`MNFDA` for other parameters.
    """

    def __init__(
        self, n_vars, cardinality, fitness_func,
        pop_size=100, n_gen=50, selection_ratio=0.5, elitism=True,
        max_clique_size=5, correction="fdr_bh", max_neighborhood=6,
        use_ess=False, alpha=1.0, limit_table_size=True,
        ema_alpha=0.8, random_seed=None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnMNFDAAccumBP(
            ema_alpha=ema_alpha, max_clique_size=max_clique_size,
            correction=correction, max_neighborhood=max_neighborhood,
            use_ess=use_ess, alpha=alpha, limit_table_size=limit_table_size,
            return_factorized=True, random_state=random_seed)
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(
            learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components,
                  random_seed=random_seed)
        super().__init__(eda)


class MNFDAAccumMI(_BaseEDA):
    """MN-FDA with accumulated MI matrix (Method 2).

    Smooths the MI matrix across generations with an EMA. Clique tables are
    always learned from the current selected population.

    Parameters
    ----------
    ema_alpha : float
        EMA decay (0 < alpha < 1). Default 0.8.
    See :class:`MNFDA` for other parameters.
    """

    def __init__(
        self, n_vars, cardinality, fitness_func,
        pop_size=100, n_gen=50, selection_ratio=0.5, elitism=True,
        max_clique_size=5, correction="fdr_bh", max_neighborhood=6,
        use_ess=False, alpha=1.0, limit_table_size=True,
        ema_alpha=0.8, random_seed=None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnMNFDAAccumMI(
            ema_alpha=ema_alpha, max_clique_size=max_clique_size,
            correction=correction, max_neighborhood=max_neighborhood,
            use_ess=use_ess, alpha=alpha, limit_table_size=limit_table_size,
            return_factorized=True, random_state=random_seed)
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(
            learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components,
                  random_seed=random_seed)
        super().__init__(eda)


class MNFDAArchive(_BaseEDA):
    """MN-FDA with external archive — full model from archive (Method 3).

    Maintains an archive of ``5 * pop_size`` evaluated solutions. While the
    archive fills, learning proceeds from the selected population. Once full,
    the entire model (MI, structure, clique tables) is learned from the
    archive with fitness-based weighting.

    Parameters
    ----------
    archive_multiplier : int
        Archive size as a multiple of pop_size (default 5).
    See :class:`MNFDA` for other parameters.
    """

    def __init__(
        self, n_vars, cardinality, fitness_func,
        pop_size=100, n_gen=50, selection_ratio=0.5, elitism=True,
        max_clique_size=5, correction="fdr_bh", max_neighborhood=6,
        use_ess=False, alpha=1.0, limit_table_size=True,
        archive_multiplier=5, weighting_mode="proportional",
        weighting_beta=1.0, random_seed=None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnMNFDAArchive(
            archive_multiplier=archive_multiplier,
            weighting_mode=weighting_mode, weighting_beta=weighting_beta,
            max_clique_size=max_clique_size, correction=correction,
            max_neighborhood=max_neighborhood, use_ess=use_ess, alpha=alpha,
            limit_table_size=limit_table_size,
            return_factorized=True, random_state=random_seed)
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(
            learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components,
                  random_seed=random_seed)
        # Give learner access to the full EDA population for archive updates.
        learner.set_eda_ref(eda)
        super().__init__(eda)


class MNFDAArchiveStruct(_BaseEDA):
    """MN-FDA: structure from archive, clique tables from selected pop (Method 4).

    Like :class:`MNFDAArchive`, but once the archive is full the structure
    (MI, adjacency, cliques, forest) is learned from the archive while the
    clique probability tables are learned from the current selected population.
    Disentangles structural and parametric learning.

    Parameters
    ----------
    archive_multiplier : int
        Archive size as a multiple of pop_size (default 5).
    See :class:`MNFDA` for other parameters.
    """

    def __init__(
        self, n_vars, cardinality, fitness_func,
        pop_size=100, n_gen=50, selection_ratio=0.5, elitism=True,
        max_clique_size=5, correction="fdr_bh", max_neighborhood=6,
        use_ess=False, alpha=1.0, limit_table_size=True,
        archive_multiplier=5, weighting_mode="proportional",
        weighting_beta=1.0, random_seed=None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnMNFDAArchiveStruct(
            archive_multiplier=archive_multiplier,
            weighting_mode=weighting_mode, weighting_beta=weighting_beta,
            max_clique_size=max_clique_size, correction=correction,
            max_neighborhood=max_neighborhood, use_ess=use_ess, alpha=alpha,
            limit_table_size=limit_table_size,
            return_factorized=True, random_state=random_seed)
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(
            learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components,
                  random_seed=random_seed)
        learner.set_eda_ref(eda)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# CUMDA (Constrained UMDA)
# ---------------------------------------------------------------------------

class CUMDA(_BaseEDA):
    """
    Constrained UMDA (CUMDA).

    EDA that enforces a fixed number of ones in every solution via Stochastic
    Universal Sampling.  With multi-valued variables (some ``cardinality > 2``) value 0
    means "inactive" and the constraint fixes the number of **non-zero entries**; the
    non-zero value of an active variable is drawn from the learned marginal conditioned
    on being non-zero.

    Parameters
    ----------
    n_vars : int
        Number of variables.
    cardinality : int or array-like
        2 (binary, classic CUMDA) or per-variable cardinalities >= 2 (multi-valued).
    fitness_func : callable
        Fitness function (higher is better).
    n_ones : int
        Exact number of ones (non-zero entries, if multi-valued) required in each solution.
    pop_size, n_gen, selection_ratio, elitism, random_seed : see UMDA.
    alpha : float
        Laplace smoothing pseudo-count (0 = no smoothing).
    method : {"sus", "permuted_sus", "choice"}
        How the ``n_ones`` variables of each individual are drawn (see
        :class:`~pateda.sampling.cumda.SampleCUMDA`).  ``"permuted_sus"`` and
        ``"choice"`` do not depend on the variable order and keep diversity on
        large, sparse problems.
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        n_ones: int,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        alpha: float = 1.0,
        random_seed: Optional[int] = None,
        method: str = "sus",
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnCUMDA(alpha=alpha)
        sampler = SampleCUMDA(n_samples=pop_size, n_ones=n_ones, method=method)
        components = EDAComponents(
            seeding=SeedingUnitationConstraint(),
            seeding_params={'num_ones': n_ones},
            selection=TruncationSelection(ratio=selection_ratio),
            learning=learner,
            sampling=sampler,
            stop_condition=MaxGenerations(n_gen),
            replacement=ElitistReplacement(n_elite=1) if elitism else None,
        )
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# CFDA (Constrained FDA)
# ---------------------------------------------------------------------------

class CFDA(_BaseEDA):
    """
    Constrained Factorized Distribution Algorithm (CFDA).

    EDA that enforces a fixed unitation constraint (exactly ``n_ones``
    ones, sample-and-repair) on top of a factorized model.  With multi-valued
    variables (some ``cardinality > 2``) the constraint fixes the number of
    **non-zero entries** (0 = inactive); the repair activates random inactive entries
    with a uniform non-zero value, or deactivates random active ones.

    The factorization is selected with ``structure`` / ``cliques``:

    * ``structure="univariate"`` (default, historical behaviour): independent
      marginals, i.e. the model part is equivalent to CUMDA.  NOTE: earlier
      documentation described this class as "tree-structured"; it was not.
    * ``structure="tree"``: a Chow-Liu tree is learned every generation
      (:class:`LearnTreeModel`) and sampled with the unitation-constrained
      CFDA sampler.
    * ``cliques=<array>``: a fixed MATEDA clique structure (e.g. from
      :func:`create_overlapping_windows_cliques` for sequence-ordered
      variables).  It takes precedence over ``structure``.

    Parameters
    ----------
    n_vars : int
        Number of variables.
    cardinality : int or array-like
        2 (binary) or per-variable cardinalities >= 2 (multi-valued).
    fitness_func : callable
        Fitness function (higher is better).
    n_ones : int
        Exact number of ones (non-zero entries, if multi-valued) in each solution.
    structure : {"univariate", "tree"}, default "univariate"
    cliques : np.ndarray or None, default None
    pop_size, n_gen, selection_ratio, elitism, random_seed : see UMDA.
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        n_ones: int,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        random_seed: Optional[int] = None,
        structure: str = "univariate",
        cliques: Optional[np.ndarray] = None,
        alpha: float = 1.0,
    ):
        card = _to_cardinality(cardinality, n_vars)
        if structure not in ("univariate", "tree"):
            raise ValueError("structure must be 'univariate' or 'tree'")
        if cliques is None and structure == "tree":
            learner = LearnTreeModel(alpha=alpha)
        else:
            learner = LearnCFDA(cliques=cliques, alpha=alpha)
        sampler = SampleCFDA(n_samples=pop_size, n_ones=n_ones)
        components = EDAComponents(
            seeding=SeedingUnitationConstraint(),
            seeding_params={'num_ones': n_ones},
            selection=TruncationSelection(ratio=selection_ratio),
            learning=learner,
            sampling=sampler,
            stop_condition=MaxGenerations(n_gen),
            replacement=ElitistReplacement(n_elite=1) if elitism else None,
        )
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# FDA (Factorized Distribution Algorithm)
# ---------------------------------------------------------------------------

class FDA(_BaseEDA):
    """
    Factorized Distribution Algorithm (FDA).

    Mühlenbein, Mahnig & Rodriguez (1999).  FDA represents the joint
    probability distribution as a product of factors (cliques).  When no
    clique structure is provided, FDA defaults to a univariate (UMDA-like)
    factorization, but it can also accept an explicit clique decomposition
    coming from a known factorization of the problem (e.g. from a junction
    tree or a domain-specific factorization).

    The clique-structure matrix follows the MATEDA convention: each row is
    ``[n_overlap, n_new, overlap_indices..., new_indices...]``.

    Parameters
    ----------
    n_vars, cardinality, fitness_func, pop_size, n_gen, selection_ratio,
    elitism, random_seed : see UMDA.
    cliques : np.ndarray or None, default None
        Optional clique structure matrix.  If ``None``, a univariate
        decomposition is used.
    alpha : float, default 1.0
        Laplace smoothing pseudo-count for the probability tables.  The
        default of 1.0 matches the original MATEDA-2.0 implementation; pass
        0.0 to disable smoothing.
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        cliques: Optional[np.ndarray] = None,
        alpha: float = 1.0,
        random_seed: Optional[int] = None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnFDA(cliques=cliques, alpha=alpha)
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# TreeEDAM (Tree-EDA keeping only malign interactions)
# ---------------------------------------------------------------------------

class TreeEDAM(_BaseEDA):
    """
    Tree-EDA-M: Tree-EDA retaining only malign (deceptive) pairwise interactions
    (Santana et al., CEC 2005).
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        alpha: float = 1.0,
        mi_threshold: float = 0.0001,
        random_seed: Optional[int] = None,
    ):
        from pateda.learning.tree_m import LearnTreeModelM

        card = _to_cardinality(cardinality, n_vars)
        learner = LearnTreeModelM(alpha=alpha, mi_threshold=mi_threshold)
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# IntFDA (Tree-based FDA for high-cardinality integer variables)
# ---------------------------------------------------------------------------

class IntFDA(_BaseEDA):
    """
    Int_FDA: Tree-based FDA for high-cardinality discrete/integer problems
    (Santana, Ochoa & Soto, 2002).
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        mi_threshold: float = 0.0001,
        random_seed: Optional[int] = None,
    ):
        from pateda.learning.int_fda import LearnIntFDA
        from pateda.sampling.int_fda import SampleIntFDA

        card = _to_cardinality(cardinality, n_vars)
        learner = LearnIntFDA(mi_threshold=mi_threshold)
        sampler = SampleIntFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# MkRgEDA (Regularized k-order Markov EDA)
# ---------------------------------------------------------------------------

class MkRgEDA(_BaseEDA):
    """
    MkRg-EDA: Regularized k-order Markov EDA using elastic-net multinomial
    logistic regression (Santana et al., GECCO 2011).
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        k: int = 3,
        variant: str = "rgk",
        l1_ratio: float = 0.5,
        C: float = 1.0,
        max_iter: int = 100,
        standardize: bool = True,
        random_seed: Optional[int] = None,
    ):
        from pateda.learning.regularized_markov import LearnRegularizedMarkov
        from pateda.sampling.regularized_markov import SampleRegularizedMarkov

        card = _to_cardinality(cardinality, n_vars)
        learner = LearnRegularizedMarkov(
            k=k, variant=variant, l1_ratio=l1_ratio, C=C,
            max_iter=max_iter, standardize=standardize,
        )
        sampler = SampleRegularizedMarkov(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# PADA (Polytree Approximation of Distribution Algorithm)
# ---------------------------------------------------------------------------

class PADA(_BaseEDA):
    """
    PADA: Polytree Approximation of Distribution Algorithm
    (Soto, Ochoa, Acid & Campos, 1999).
    """

    def __init__(
        self,
        n_vars: int,
        cardinality: Union[int, np.ndarray],
        fitness_func: Callable,
        pop_size: int = 100,
        n_gen: int = 50,
        selection_ratio: float = 0.5,
        elitism: bool = True,
        alpha_ci: float = 0.05,
        e0: Optional[float] = None,
        e1: Optional[float] = None,
        dep_mode: str = "global",
        n_cond_candidates: Optional[int] = 5,
        max_parents: Optional[int] = None,
        alpha: float = 1.0,
        random_seed: Optional[int] = None,
    ):
        from pateda.learning.pada import LearnPADA

        card = _to_cardinality(cardinality, n_vars)
        learner = LearnPADA(
            alpha_ci=alpha_ci, e0=e0, e1=e1, dep_mode=dep_mode,
            n_cond_candidates=n_cond_candidates, max_parents=max_parents,
            alpha=alpha,
        )
        sampler = SampleBayesianNetwork(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# User-guide aliases for unified MNFDA (sparse + per-var cliques + RI forest)
MNFDASparse = MNFDA
MNFDAS = MNFDA
MNFDASSparse = MNFDA
MNFDAF = MNFDA


# ---------------------------------------------------------------------------
# RBMEDA (pure NumPy)
# ---------------------------------------------------------------------------

class RBMEDA(_BaseEDA):
    """
    EDA based on a binary Restricted Boltzmann Machine (pure NumPy, PyTorch-free).

    The RBM is trained by contrastive divergence on the selected individuals and
    new solutions are drawn by block Gibbs sampling.  Weights are warm-started
    between generations.  Binary problems only.

    Parameters
    ----------
    n_hidden : int or None
        Number of hidden units (default ``max(4, n_vars // 2)``).
    epochs, lr, k : CD training epochs per generation, learning rate, CD-k steps.
    n_gibbs : int
        Gibbs sweeps used when sampling.
    Other parameters : see UMDA (``cardinality`` is fixed to 2).
    """

    def __init__(self, n_vars: int, fitness_func: Callable, pop_size: int = 200,
                 n_gen: int = 50, selection_ratio: float = 0.5, elitism: bool = True,
                 n_hidden: Optional[int] = None, epochs: int = 20, lr: float = 0.1,
                 k: int = 1, n_gibbs: int = 25, random_seed: Optional[int] = None):
        from pateda.learning.rbm import LearnRBM
        from pateda.sampling.rbm import SampleRBM
        card = _to_cardinality(2, n_vars)
        learner = LearnRBM(n_hidden=n_hidden, epochs=epochs, lr=lr, k=k, seed=random_seed)
        sampler = SampleRBM(n_samples=pop_size, n_gibbs=n_gibbs)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# CGA — Compact Genetic Algorithm
# ---------------------------------------------------------------------------

class CGA:
    """
    Compact Genetic Algorithm (Harik, Lobo & Goldberg, 1999).

    Keeps only a probability vector, simulating a population of ``virtual_pop``
    individuals: each iteration two individuals are sampled, the better one is
    the winner and every probability where the two differ moves by
    ``1 / virtual_pop`` towards the winner.  Binary problems, maximisation.

    Parameters
    ----------
    n_vars : int
    fitness_func : callable
    virtual_pop : int
        Simulated population size n (the step is 1/n).
    n_gen : int
        Maximum number of iterations (each costs 2 evaluations).
    random_seed : int or None

    The run stops early when every probability has converged to 0 or 1.

    References
    ----------
    Harik, G. R., Lobo, F. G., & Goldberg, D. E. (1999). The compact genetic
    algorithm. IEEE Transactions on Evolutionary Computation, 3(4), 287-297.
    """

    def __init__(self, n_vars: int, fitness_func: Callable, virtual_pop: int = 100,
                 n_gen: int = 1000, random_seed: Optional[int] = None):
        if virtual_pop < 2:
            raise ValueError("virtual_pop must be >= 2")
        self.n_vars = n_vars
        self.fitness_func = fitness_func
        self.virtual_pop = virtual_pop
        self.n_gen = n_gen
        self.rng = np.random.default_rng(random_seed)
        self.n_evaluations = 0
        self.prob_vector = np.full(n_vars, 0.5)

    def run(self, verbose: bool = False, cache_models: bool = False, cache_config=None):
        from pateda.core.eda import Statistics, Cache
        self.n_evaluations = 0
        n, step = self.n_vars, 1.0 / self.virtual_pop
        p = np.full(n, 0.5)
        stats, cache = Statistics(), Cache()
        keep_models = bool(cache_models or (cache_config is not None and cache_config.cache_models))
        for gen in range(self.n_gen):
            pair = (self.rng.random((2, n)) < p).astype(int)
            fit = np.array([self.fitness_func(pair[0]), self.fitness_func(pair[1])], dtype=float)
            self.n_evaluations += 2
            stats.update(gen, pair, fit.reshape(-1, 1))
            if keep_models:
                cache.models.append({"p": p.copy(), "type": "cga"})
            if fit[0] != fit[1]:
                win, lose = (0, 1) if fit[0] > fit[1] else (1, 0)
                diff = pair[win] != pair[lose]
                p = np.clip(p + np.where(diff, np.where(pair[win] == 1, step, -step), 0.0), 0.0, 1.0)
            if verbose and gen % 100 == 0:
                print(f"Iter {gen}: best={stats.best_fitness_overall:.4f}")
            if np.all((p <= 0.0) | (p >= 1.0)):
                break
        self.prob_vector = p
        return stats, cache


# ---------------------------------------------------------------------------
# DTSLEDA
# ---------------------------------------------------------------------------

class DTSLEDA(_BaseEDA):
    """
    EDA whose Markov structure is learned by decision-tree structure learning (DTSL).

    A decision tree is fitted per variable; its split variables define the
    variable's Markov blanket.  The resulting graph is turned into a
    bounded-treewidth running-intersection forest sampled by PLS.  Targets
    problems whose interactions are invisible to pairwise MI tests (e.g. large
    Trap-5).  Requires ``bayes_nets >= 0.2.2``.

    Parameters
    ----------
    max_clique_size : int
        Target clique size (default 5).
    max_parents, max_depth : int or None
        Bounds of the per-variable decision trees.
    max_neighborhood : int or None
        Per-variable cap on DTSL neighbours (default 6).
    Other parameters : see UMDA / MNFDA.

    Reference
    ---------
    Lowd & Davis (2014). Improving Markov network structure learning using
    decision trees. JMLR 15, 501-532.
    """

    def __init__(self, n_vars: int, cardinality: Union[int, np.ndarray], fitness_func: Callable,
                 pop_size: int = 100, n_gen: int = 50, selection_ratio: float = 0.5,
                 elitism: bool = True, max_clique_size: int = 5,
                 max_parents: Optional[int] = None, max_depth: Optional[int] = None,
                 max_neighborhood: Optional[int] = 6, alpha: float = 1.0,
                 random_seed: Optional[int] = None):
        from pateda.learning.dtsl import LearnDTSL
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnDTSL(max_clique_size=max_clique_size, max_parents=max_parents,
                            max_depth=max_depth, max_neighborhood=max_neighborhood,
                            alpha=alpha, random_state=random_seed)
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)


# ---------------------------------------------------------------------------
# AffEDAOverlapping
# ---------------------------------------------------------------------------

class AffEDAOverlapping(_BaseEDA):
    """
    Affinity-propagation EDA with OVERLAPPING clusters linked into a junction forest.

    Unlike :class:`AffEDA` (disjoint clusters = marginal product model), overlapping
    clusters keep the dependencies of boundary variables on overlapping epistatic
    landscapes (e.g. overlapping Trap-5).  The clusters are joined by a maximum-weight
    spanning forest with the running-intersection property enforced, so PLS sampling
    is exact.

    Parameters
    ----------
    max_clique_size : int
        Maximum clique size (bounds the treewidth by ``max_clique_size - 1``).
    method : str
        ``"softmax"`` or ``"margin"`` overlapping AP.
    n_init : int
        AP restarts with different preferences (best within-cluster MI kept).
    sparse : bool
        Run AP per connected component of a corrected sparse dependency graph.
    Other parameters : see UMDA.
    """

    def __init__(self, n_vars: int, cardinality: Union[int, np.ndarray], fitness_func: Callable,
                 pop_size: int = 100, n_gen: int = 50, selection_ratio: float = 0.5,
                 elitism: bool = True, max_clique_size: int = 5, method: str = "softmax",
                 n_init: int = 1, sparse: bool = False, alpha: float = 1.0,
                 random_seed: Optional[int] = None):
        from pateda.learning.affinity_overlapping import LearnAffinityOverlapping
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnAffinityOverlapping(max_clique_size=max_clique_size, method=method,
                                           n_init=n_init, sparse=sparse, alpha=alpha,
                                           random_state=random_seed)
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
        eda = EDA(pop_size, n_vars, fitness_func, card, components, random_seed=random_seed)
        super().__init__(eda)
