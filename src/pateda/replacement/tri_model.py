"""Replacement wrapper for the TriModel ensemble.

Tracks solutions improving the threshold fitness in the population of each generation
(default: mean fitness of the top 50% selected individuals of the previous generation,
or optionally the worst fitness of the previous generation),
updates the cumulative success statistics in TriModelBridge across generations,
and records execution statistics in bridge.trace.
"""
from typing import Any, Optional, Tuple
import numpy as np

from pateda.core.components import ReplacementMethod
from pateda.sampling.tri_model import TriModelBridge


class TriModelReplacement(ReplacementMethod):
    """Wrapper around replacement (e.g. RTR) that tracks per-model success rates."""

    def __init__(self, inner: ReplacementMethod, bridge: TriModelBridge,
                 threshold_mode: str = "mean_best"):
        self.inner = inner
        self.bridge = bridge
        self.threshold_mode = threshold_mode

    @property
    def last_acceptance_rate(self) -> Optional[float]:
        """True acceptance rate of the wrapped replacement (None if it does not report one)."""
        return getattr(self.inner, "last_acceptance_rate", None)

    def _compute_threshold(self, s_old: np.ndarray) -> float:
        """Compute the fitness threshold that offspring must exceed to count as an improvement."""
        if len(s_old) == 0:
            if self.bridge.last_threshold is not None:
                return self.bridge.last_threshold
            return 0.0

        if self.threshold_mode in ("mean_best", "mean_top_half", "top_half", "mean_selected"):
            # Mean fitness of the best half of the population (the top 50% selected individuals)
            k = max(1, len(s_old) // 2)
            return float(np.mean(np.sort(s_old)[-k:]))
        elif self.threshold_mode == "worst":
            return float(np.min(s_old))
        else:
            raise ValueError(f"Unknown threshold_mode: {self.threshold_mode!r}. Expected 'mean_best' or 'worst'.")

    def replace(self, old_pop: np.ndarray, old_fitness: np.ndarray,
                new_pop: np.ndarray, new_fitness: np.ndarray,
                rng: Optional[np.random.Generator] = None,
                **params: Any) -> Tuple[np.ndarray, np.ndarray]:
        b = self.bridge
        s_old = np.ravel(old_fitness)
        s_new = np.ravel(new_fitness)

        threshold = self._compute_threshold(s_old)
        b.last_threshold = threshold
        if len(s_old) > 0:
            b.last_worst_fitness = float(np.min(s_old))

        n_samp_gen = [0, 0, 0]
        n_imp_gen = [0, 0, 0]

        if b.last_slices is not None:
            for m_idx in range(3):
                start, end = b.last_slices[m_idx]
                if end > start and len(s_new) >= end:
                    sub_f = s_new[start:end]
                    n_samp = end - start
                    n_imp = int(np.sum(sub_f > threshold))
                    n_samp_gen[m_idx] = n_samp
                    n_imp_gen[m_idx] = n_imp
                    b.total_sampled[m_idx] += n_samp
                    b.total_improved[m_idx] += n_imp

        mpc_fit = [None, None, None]
        if b.last_slices is not None and any(b.last_mpc_added):
            for m_idx in range(3):
                start, end = b.last_slices[m_idx]
                if b.last_mpc_added[m_idx] and end > start and len(s_new) > start:
                    mpc_fit[m_idx] = float(s_new[start])          # the MPC is the first row of its model's slice

        pop, fit = self.inner.replace(old_pop, old_fitness, new_pop, new_fitness,
                                      rng=rng, **params)

        s_out = np.ravel(fit)
        best = float(np.max(s_out)) if len(s_out) > 0 else 0.0
        mean = float(np.mean(s_out)) if len(s_out) > 0 else 0.0

        if b.best_so_far is None or best > b.best_so_far:
            b.best_so_far = best

        f_worst_old = float(np.min(s_old)) if len(s_old) > 0 else (
            b.last_worst_fitness if b.last_worst_fitness is not None else 0.0
        )
        mean_best_old = float(np.mean(np.sort(s_old)[-max(1, len(s_old) // 2):])) if len(s_old) > 0 else 0.0

        rec = {
            "gen": b.generation,
            "best": best,
            "mean": mean,
            "threshold": threshold,
            "threshold_mode": self.threshold_mode,
            "f_worst_old": f_worst_old,
            "mean_best_old": mean_best_old,
            "alloc": [int(x) for x in b.last_alloc] if b.last_alloc is not None else None,
            "alloc_full": [int(x) for x in b.last_alloc_full] if b.last_alloc_full is not None else None,
            "alloc_part": [int(x) for x in b.last_alloc_part] if b.last_alloc_part is not None else None,
            "n_sampled_gen": n_samp_gen,
            "n_improved_gen": n_imp_gen,
            "cum_sampled": [int(x) for x in b.total_sampled],
            "cum_improved": [int(x) for x in b.total_improved],
            "corr_weights": [float(x) for x in b.corr_weights] if b.corr_weights is not None else None,
            "mpc_added": list(b.last_mpc_added), "mpc_in_pop": list(b.last_mpc_inpop), "mpc_dup": list(b.last_mpc_dup),
            "mpc_fitness": mpc_fit, "mpc_above_threshold": [None if f is None else bool(f > threshold) for f in mpc_fit],
        }
        b.trace.append(rec)
        b.generation += 1

        return pop, fit
