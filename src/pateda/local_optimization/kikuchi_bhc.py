"""Blocked hill climbing on the regions of a Kikuchi approximation (MN-EDA model).

:class:`KikuchiBHC` is :class:`~pateda.local_optimization.model_bhc.ModelBHC` with the blocks taken from a
:class:`~pateda.core.models.MarkovNetworkModel`: a move picks one region ``R`` (all regions of the decomposition, including the
intersection regions with negative counting numbers, chosen with the inverse-entropy rule of the Kikuchi partial sampler; ``regions="max"``
restricts the choice to the maximal cliques), draws a configuration of ``R`` from its marginal ``p(x_R)`` that is *different from the current
configuration of the solution*, evaluates the changed copy (one evaluation) and keeps it only if the fitness improved (``allow_equal``: or is
equal).  ``climb``, the budget sharing and the evaluation accounting are those of the BN version.

The model probability used by the budget rules ``prob`` / ``iprob`` / ``rd`` is the (unnormalised) Kikuchi value
``log k(x) = sum_R c_R log p(x_R)`` (:func:`kikuchi_log_prob`).
"""
from typing import Optional

import numpy as np

from pateda.core.models import MarkovNetworkModel
from pateda.learning.utils.conversions import find_acc_card
from pateda.local_optimization.model_bhc import ModelBHC
from pateda.sampling.kikuchi import kikuchi_logscore
from pateda.sampling.partial import SampleDifferentCliquePartial

# CS tag values -> names understood by SampleDifferentCliquePartial._compute_clique_selection_probs
_SELECTION = {"inv": "inv_entropy", "entropy": "entropy", "uniform": "uniform"}


def kikuchi_log_prob(model: MarkovNetworkModel, X, cardinality) -> np.ndarray:
    """log k(x) of every row of ``X`` (paper Eq. 3, unnormalised)."""
    return kikuchi_logscore(model, np.atleast_2d(np.asarray(X, dtype=int)), np.asarray(cardinality, dtype=int))


class KikuchiBHC(ModelBHC):
    def __init__(self, allow_equal: bool = False, clique_selection: str = "inv", regions: str = "all"):
        if regions not in ("all", "max"):
            raise ValueError("regions must be 'all' or 'max'")
        super().__init__(maximal_only=(regions == "max"), allow_equal=allow_equal,
                         clique_selection=_SELECTION.get(str(clique_selection), str(clique_selection)))
        self.regions = regions

    def prepare(self, pop: Optional[np.ndarray], model: MarkovNetworkModel, cardinality) -> "KikuchiBHC":
        if not isinstance(model, MarkovNetworkModel):
            raise TypeError(f"KikuchiBHC needs a MarkovNetworkModel, got {type(model)}")
        card = np.asarray(cardinality, dtype=int)
        regs = [np.asarray(r, dtype=int) for r in model.structure]
        probs = []
        for t in model.parameters:
            t = np.asarray(t, dtype=float)
            probs.append(t / t.sum())
        self.cliques = [list(map(int, r)) for r in regs]
        self._cv = regs
        self._acc = [np.asarray(find_acc_card(len(r), card[r]), dtype=np.int64) for r in regs]
        self._p = probs
        self._cdf = [np.cumsum(p) for p in probs]
        self._vals = {}
        self.pool = (np.flatnonzero(SampleDifferentCliquePartial._maximal_mask(regs)) if self.maximal_only
                     else np.arange(len(regs)))
        self._clique_weights = None
        if self.clique_selection not in ("uniform", "none", ""):
            w = SampleDifferentCliquePartial._compute_clique_selection_probs(regs, probs, card, self.clique_selection)
            if w is not None:
                w = w[self.pool]
                self._clique_weights = w / w.sum() if w.sum() > 0 else None
        return self
