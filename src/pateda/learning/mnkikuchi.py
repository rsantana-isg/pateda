"""Markov Network EDA (MN-EDA) learning via Kikuchi approximations.

Faithful implementation of the learning step of the Markov Network EDA of

    R. Santana, "Estimation of Distribution Algorithms with Kikuchi
    Approximations", Evolutionary Computation 13(1):67-97, 2005.
    (docs/papers_for_PROBLEMS/Kikuchi/LastKikuchiLast.pdf)

The **Kikuchi approximation** of a distribution over a region-based decomposition
``R`` of the independence graph is (paper Eq. 3)

    k(x) = prod_{R in R} p(x_R) ** c_R ,

where each ``c_R`` is an integer *counting number*. A valid region-based
decomposition satisfies, for every variable ``X_i`` (paper Eq. 2),

    sum_{R : X_i in R} c_R = 1 .

Learning (paper Algorithm 2):
  1. learn an independence graph from the selected set (chi-square tests);
  2. refine it (cap the neighbourhood so the maximum clique size stays <= r);
  3. find the maximal cliques (Bron-Kerbosch);
  4. build a *clique-based decomposition*: start from the maximal cliques
     (``R0``, all ``c_R = 1``), close under intersection, order by inclusion
     (supersets first) and compute the counting numbers with paper Eq. 4
     ``c_R = 1 - sum_{S in R1, S superset of R} c_S`` (Algorithm 1), keeping only
     regions with ``c_R != 0``;
  5. estimate the region marginals ``p(x_R)`` (Laplace-smoothed).

Steps 1-3 reuse pateda's MN-FDA machinery (``learning/utils/mnfda_fast.py``); the
region decomposition (step 4) and marginals (step 5) are implemented here. The
learned object is returned as a :class:`~pateda.core.models.MarkovNetworkModel`
whose ``structure`` holds the regions, ``parameters`` the region marginal tables,
and ``metadata`` the counting numbers and the per-variable region membership used
by the Gibbs sampler (:class:`pateda.sampling.kikuchi.SampleKikuchi`). See
``docs/kikuchi_implementation_notes.md`` for the block-by-block map to the paper.
"""

from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import networkx as nx

from pateda.core.components import LearningMethod
from pateda.core.models import MarkovNetworkModel
from pateda.learning.utils.conversions import find_acc_card
from pateda.learning.utils.weights import count_weights_from_p
from pateda.learning.utils.mnfda_fast import (
    compute_mi_matrix_fast,
    corrected_adjacency,
    bound_neighborhood,
)


# --------------------------------------------------------------------------- #
# Region-based decomposition + counting numbers (paper Algorithm 1, Eq. 4)
# --------------------------------------------------------------------------- #
def build_region_decomposition(
    maximal_cliques: List[Tuple[int, ...]]
) -> Tuple[List[Tuple[int, ...]], List[int]]:
    """Build a valid clique-based decomposition from the maximal cliques.

    Implements Algorithm 1 of LastKikuchiLast.pdf: close the region set under
    intersection, order by inclusion (supersets first), and assign counting
    numbers with Eq. 4 ``c_R = 1 - sum_{S superset of R} c_S``, keeping regions
    with ``c_R != 0``. Returns ``(regions, counting_numbers)`` as parallel lists
    (each region a sorted tuple of variable indices).
    """
    # R0 = maximal cliques; close under intersection (the function Phi of Alg. 1).
    regions = {frozenset(c) for c in maximal_cliques if len(c) > 0}
    frontier = list(regions)
    while frontier:
        new = set()
        allregs = list(regions)
        for a, b in combinations(allregs, 2):
            inter = a & b
            if inter and inter not in regions:
                new.add(inter)
        if not new:
            break
        regions |= new
        frontier = list(new)

    # Order by inclusion: a superset must precede its subsets. Descending size
    # gives a valid order (a strict superset is strictly larger).
    ordered = sorted(regions, key=lambda r: (-len(r), tuple(sorted(r))))

    kept: List[frozenset] = []
    cnum: Dict[frozenset, int] = {}
    for R in ordered:
        c = 1 - sum(cnum[S] for S in kept if S > R)     # Eq. 4 (S proper superset)
        if c != 0:
            cnum[R] = c
            kept.append(R)

    region_list = [tuple(sorted(R)) for R in kept]
    counts = [int(cnum[R]) for R in kept]
    return region_list, counts


def counting_numbers_valid(regions, counts, n_vars) -> bool:
    """Check the validity condition (Eq. 2): every variable's counting numbers
    sum to 1."""
    s = np.zeros(n_vars, dtype=int)
    for R, c in zip(regions, counts):
        for v in R:
            s[v] += c
    present = np.array([any(v in R for R in regions) for v in range(n_vars)])
    return bool(np.all(s[present] == 1))


# --------------------------------------------------------------------------- #
# Region marginals p(x_R)  (Laplace-smoothed, weighted)
# --------------------------------------------------------------------------- #
def _region_marginal(population, region, cardinality, weights, laplace):
    """Weighted, Laplace-smoothed marginal ``p(x_R)`` as a flat table over the
    region's joint configurations (mixed-radix, first-variable-fastest)."""
    region = np.asarray(region, dtype=int)
    card = np.asarray(cardinality, dtype=int)[region]
    acc = find_acc_card(len(region), card)
    size = int(np.prod(card)) if len(region) else 1
    idx = (population[:, region].astype(int) @ acc).astype(int)
    counts = np.bincount(idx, weights=weights, minlength=size).astype(float)
    counts += laplace                                    # Laplace estimator
    total = counts.sum()
    return counts / total if total > 0 else np.full(size, 1.0 / size)


# --------------------------------------------------------------------------- #
# Learner
# --------------------------------------------------------------------------- #
class LearnKikuchi(LearningMethod):
    """Learn a Kikuchi approximation (MN-EDA model) from the selected set.

    Parameters
    ----------
    alpha : float
        Significance level of the chi-square independence tests (paper uses
        ``0.75`` to capture as many dependencies as possible). Passed as the
        rejection threshold: a pair is joined by an edge when its independence
        p-value is below ``alpha``.
    max_neighbors : int
        Refinement cap ``r - 1`` on the number of incident edges per vertex
        (paper §6.2; default 9 as in the paper), keeping the maximum clique size
        <= ``r``.
    max_clique_size : int, optional
        Hard cap on the size of a maximal clique kept (drops the weakest edges of
        oversized cliques). ``None`` relies on ``max_neighbors`` alone.
    laplace : float
        Laplace pseudo-count for the region marginals (positive -> strictly
        positive conditionals, needed for the Gibbs sampler's ergodicity, §5).
    correction : str
        Multiple-testing correction for the independence tests ("none" reproduces
        the paper's per-pair test; "fdr_bh" is the pateda default for robustness).
    """

    def __init__(self, alpha: float = 0.75, max_neighbors: int = 9,
                 max_clique_size: Optional[int] = None, laplace: float = 1.0,
                 correction: str = "none"):
        self.alpha = float(alpha)
        self.max_neighbors = int(max_neighbors)
        self.max_clique_size = max_clique_size
        self.laplace = float(laplace)
        self.correction = correction

    def learn(self, generation, n_vars, cardinality, population, fitness,
              **params) -> MarkovNetworkModel:
        cardinality = np.asarray(cardinality, dtype=int)
        data = np.asarray(population, dtype=int)
        n_samples = data.shape[0]
        weights = params.get("weights")
        if weights is None:
            weights = count_weights_from_p(params.get("p"), n_samples)
        # weights is either None (uniform -> raw counts) or a length-N array.

        # Alg. 2 step 1: independence graph via chi-square tests.
        mi = compute_mi_matrix_fast(data, cardinality, weights)
        adjacency = corrected_adjacency(mi, n_samples, self.alpha, self.correction,
                                        cardinality=cardinality)
        # Alg. 2 step 2: refine (cap the neighbourhood -> bounded clique size).
        adjacency = bound_neighborhood(adjacency, mi, self.max_neighbors)

        # Alg. 2 step 3: maximal cliques (Bron-Kerbosch, via networkx).
        G = nx.from_numpy_array(np.asarray(adjacency))
        cliques = [tuple(sorted(c)) for c in nx.find_cliques(G)]
        cliques = self._bound_clique_sizes(cliques, mi)
        # every isolated variable is its own (size-1) region
        covered = set().union(*[set(c) for c in cliques]) if cliques else set()
        cliques += [(v,) for v in range(n_vars) if v not in covered]

        # Alg. 2 step 4: region-based decomposition + counting numbers (Alg. 1).
        regions, counts = build_region_decomposition(cliques)

        # Alg. 2 step 5: region marginals p(x_R).
        tables = [_region_marginal(data, R, cardinality, weights, self.laplace)
                  for R in regions]

        regions_of_var = {i: [] for i in range(n_vars)}
        for r_idx, R in enumerate(regions):
            for v in R:
                regions_of_var[v].append(r_idx)

        structure = np.empty(len(regions), dtype=object)
        for i, R in enumerate(regions):
            structure[i] = np.asarray(R, dtype=int)

        return MarkovNetworkModel(
            structure=structure,
            parameters=tables,
            metadata={
                "model_type": "MN-EDA",
                "counting_numbers": np.asarray(counts, dtype=int),
                "regions_of_var": regions_of_var,
                "cardinality": cardinality,
                "n_regions": len(regions),
                "generation": generation,
            },
        )

    def _bound_clique_sizes(self, cliques, mi):
        """Drop the weakest-MI members of any clique larger than ``max_clique_size``
        so that no region exceeds the size cap (paper §6.2/§6.3 alternative)."""
        r = self.max_clique_size
        if r is None:
            return cliques
        out = []
        for c in cliques:
            c = list(c)
            if len(c) > r:
                # keep the r vertices with the highest total MI within the clique.
                strength = {v: sum(mi[v, u] for u in c if u != v) for v in c}
                c = sorted(c, key=lambda v: -strength[v])[:r]
            out.append(tuple(sorted(c)))
        # de-duplicate
        return list({tuple(c) for c in out})
