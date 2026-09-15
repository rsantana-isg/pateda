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
import numpy as np

from pateda.core.eda import EDA
from pateda.core.components import EDAComponents
from pateda.seeding.random_init import RandomInit
from pateda.seeding.seeding_unitation_constraint import SeedingUnitationConstraint
from pateda.selection.truncation import TruncationSelection
from pateda.replacement.elitist import ElitistReplacement
from pateda.replacement.niching import RestrictedTournamentReplacement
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
from pateda.learning.affinity import LearnAffinityFactorization
from pateda.learning.affinity_sparse import LearnAffinitySparse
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

from pateda.core.components import LearningMethod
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
) -> EDAComponents:
    """Assemble standard EDA components."""
    components = EDAComponents(
        seeding=RandomInit(),
        selection=TruncationSelection(ratio=selection_ratio),
        learning=learner,
        sampling=sampler,
        stop_condition=MaxGenerations(n_gen),
        replacement=ElitistReplacement(n_elite=1) if elitism else None,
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
        learner = LearnTreeModel(alpha=alpha)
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
    ):
        card = _to_cardinality(cardinality, n_vars)
        if interaction_matrix is None:
            # Default: full interaction matrix (all pairs allowed) —
            # equivalent to unrestricted Tree-EDA but using the restricted
            # learning code path.
            interaction_matrix = np.ones((n_vars, n_vars), dtype=int)
        learner = LearnTreeModelR(interaction_matrix=interaction_matrix, alpha=alpha)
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
    alpha : float
        Learning rate for probability update (default 0.5).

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
        alpha: float = 0.5,
        random_seed: Optional[int] = None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnPBIL(alpha=alpha)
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
                               random_seed, method="dt", local_structure="dt")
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


def _make_bounded_bn_eda(base, n_vars, cardinality, fitness_func, pop_size, n_gen,
                         selection_ratio, k, max_parents, alpha, mpc, random_seed,
                         *, elitism=True, window_size=20):
    """Assemble a bounded-treewidth ('junction-tree') BN-EDA for ``base``.

    The base fixes the correct sampler/replacement (decision-graph bases mirror
    HBOA; tabular bases mirror EBNA); only the learner is swapped for the k-tree
    :class:`~pateda.learning.bounded_bn.LearnBoundedBN`.
    """
    card = _to_cardinality(cardinality, n_vars)
    is_dg = base in _JT_DG_BASES
    learn_kw = dict(_JT_DG_BASES[base] if is_dg else _JT_TAB_BASES[base])
    method = learn_kw.pop("method")
    local_structure = learn_kw.pop("local_structure", None)
    learner = LearnBoundedBN(method=method, k=k, max_parents=max_parents,
                             alpha=alpha, local_structure=local_structure,
                             **learn_kw)
    if is_dg:
        sampler = SampleLocalStructureBN(n_samples=pop_size)
    else:
        sampler = SampleBayesianNetwork(n_samples=pop_size)
    if mpc:
        sampler = SampleBNWithMPC(base_sampler=sampler, n_samples=pop_size)
    if is_dg:
        components = _make_niching_components(learner, sampler, pop_size,
                                              selection_ratio, n_gen, window_size)
    else:
        components = _make_components(learner, sampler, pop_size, selection_ratio,
                                      n_gen, elitism)
    return EDA(pop_size, n_vars, fitness_func, card, components,
               random_seed=random_seed)


class _JTTabularEDA(_BaseEDA):
    """Base for tabular junction-tree BN-EDAs (EBNA/BOA/LFDA/SARTRE style)."""

    _BASE = None  # overridden per subclass

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, elitism=True, k=8, max_parents=6, alpha=1.0,
                 mpc=False, random_seed=None):
        eda = _make_bounded_bn_eda(self._BASE, n_vars, cardinality, fitness_func,
                                   pop_size, n_gen, selection_ratio, k, max_parents,
                                   alpha, mpc, random_seed, elitism=elitism)
        super().__init__(eda)


class _JTDecisionGraphEDA(_BaseEDA):
    """Base for decision-graph junction-tree BN-EDAs (HBOA-Light style)."""

    _BASE = None  # overridden per subclass

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, window_size=20, k=8, max_parents=6, alpha=1.0,
                 mpc=False, random_seed=None):
        eda = _make_bounded_bn_eda(self._BASE, n_vars, cardinality, fitness_func,
                                   pop_size, n_gen, selection_ratio, k, max_parents,
                                   alpha, mpc, random_seed, window_size=window_size)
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
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnMarkovChain(k=k, alpha=alpha)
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
        Per-variable cap on the strongest-MI significant neighbours (default 6).
    use_ess : bool
        If True, use the effective sample size of the (weighted) selection in the
        chi-square statistic, which prevents concentrated weights (e.g. Boltzmann
        selection) from densifying the graph.  Default False.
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
        use_ess: bool = False,
        alpha: float = 1.0,
        limit_table_size: bool = True,
        random_seed: Optional[int] = None,
        threshold_formula=None,
        use_permutation_null: bool = False,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnMNFDA(
            max_clique_size=max_clique_size, correction=correction,
            max_neighborhood=max_neighborhood, use_ess=use_ess, alpha=alpha,
            limit_table_size=limit_table_size,
            return_factorized=True, random_state=random_seed,
            threshold_formula=threshold_formula,
            use_permutation_null=use_permutation_null)
        sampler = SampleFDA(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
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
        use_ess: bool = False,
        alpha: float = 1.0,
        limit_table_size: bool = True,
        random_seed: Optional[int] = None,
        threshold_formula=None,
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnMNFDA(
            max_clique_size=max_clique_size, correction=correction,
            max_neighborhood=max_neighborhood, use_ess=use_ess, alpha=alpha,
            limit_table_size=limit_table_size,
            return_factorized=True, random_state=random_seed,
            threshold_formula=threshold_formula)
        sampler = SampleFDAWithMPC(n_samples=pop_size)
        components = _make_components(learner, sampler, pop_size, selection_ratio, n_gen, elitism)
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
            # return_factorized=False → returns MarkovNetworkModel required by
            # SampleGibbs.
            interaction_matrix = np.ones((n_vars, n_vars), dtype=int)
        learner = LearnMNFDAGR(
            interaction_matrix=interaction_matrix,
            max_clique_size=max_clique_size,
            return_factorized=False,
        )
        sampler = SampleGibbs(n_samples=pop_size, IT=2)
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
    """

    def __init__(self, n_vars, cardinality, fitness_func, pop_size=100, n_gen=50,
                 selection_ratio=0.5, elitism=True, alpha=0.75, max_neighbors=9,
                 max_clique_size=None, IT=4, random_seed=None):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnKikuchi(alpha=alpha, max_neighbors=max_neighbors,
                               max_clique_size=max_clique_size)
        sampler = SampleKikuchi(n_samples=pop_size, IT=IT)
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

    Binary EDA that enforces a fixed number of ones in every solution via
    Stochastic Universal Sampling.

    Parameters
    ----------
    n_vars : int
        Number of binary variables.
    cardinality : int or array-like
        Must be 2 (binary).
    fitness_func : callable
        Fitness function (higher is better).
    n_ones : int
        Exact number of ones required in each solution.
    pop_size, n_gen, selection_ratio, elitism, random_seed : see UMDA.
    alpha : float
        Laplace smoothing pseudo-count (0 = no smoothing).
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
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnCUMDA(alpha=alpha)
        sampler = SampleCUMDA(n_samples=pop_size, n_ones=n_ones)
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

    Binary EDA that enforces a fixed unitation constraint while using a
    tree-structured factorized model.

    Parameters
    ----------
    n_vars : int
        Number of binary variables.
    cardinality : int or array-like
        Must be 2 (binary).
    fitness_func : callable
        Fitness function (higher is better).
    n_ones : int
        Exact number of ones required in each solution.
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
    ):
        card = _to_cardinality(cardinality, n_vars)
        learner = LearnCFDA()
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
