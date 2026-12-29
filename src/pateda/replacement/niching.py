"""
Diversity-preserving (niching) replacement methods.

These replacement strategies keep the population spread over several basins of
attraction instead of collapsing onto a single optimum, which is important on
multimodal problems and reduces the spurious dependencies a converged EDA
population induces in the learned model. See ``docs/Niching/`` for background.

Three schemes are provided:

* :class:`DeterministicCrowdingReplacement` -- each offspring competes with the
  most similar current individual and wins only if it is at least as fit.
* :class:`RestrictedTournamentReplacement` -- each offspring competes with the
  most similar member of a random window (a robust, ``rng``-aware version of
  :class:`~pateda.replacement.elitist.RTRReplacement`).
* :class:`ClusteringReplacement` -- the merged population is clustered and
  elitism is applied within each cluster, preserving one niche per cluster.

All keep the population size fixed and handle both single-objective ``(N, 1)``
and multi-objective ``(N, m)`` fitness (multi-objective comparisons use the mean
over objectives as a scalar proxy).
"""

from typing import Any, Optional, Tuple
import numpy as np

from pateda.core.components import ReplacementMethod

try:
    from pateda._accelerated import has_c_tournament, c_tournament
except ImportError:
    has_c_tournament = lambda: False
    c_tournament = None


def _scalar(fitness: np.ndarray) -> np.ndarray:
    """Return a 1-D scalar fitness (mean over objectives if multi-objective)."""
    fitness = np.asarray(fitness, dtype=float)
    if fitness.ndim == 2 and fitness.shape[1] > 1:
        return np.mean(fitness, axis=1)
    return fitness.reshape(-1)


def _distances(x: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """Distance from row vector ``x`` to every row of ``pool``.

    Hamming distance for integer representations, Euclidean otherwise.
    """
    if np.issubdtype(pool.dtype, np.integer) and np.issubdtype(x.dtype, np.integer):
        return np.sum(pool != x, axis=1)
    return np.linalg.norm(pool.astype(float) - x.astype(float), axis=1)


class DeterministicCrowdingReplacement(ReplacementMethod):
    """
    Deterministic crowding.

    Each newly sampled individual competes with the most similar individual in
    the current population and replaces it only if it is at least as fit. Because
    competition is local (nearest neighbour), distinct niches survive even when a
    globally strong solution appears elsewhere.
    """

    def replace(
        self,
        old_pop: np.ndarray,
        old_fitness: np.ndarray,
        new_pop: np.ndarray,
        new_fitness: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        pop = old_pop.copy()
        fit = old_fitness.copy()
        s_old = _scalar(fit)
        s_new = _scalar(new_fitness)

        for i in range(new_pop.shape[0]):
            d = _distances(new_pop[i], pop)
            j = int(np.argmin(d))
            if s_new[i] >= s_old[j]:
                pop[j] = new_pop[i]
                fit[j] = new_fitness[i]
                s_old[j] = s_new[i]
        return pop, fit


class RestrictedTournamentReplacement(ReplacementMethod):
    """
    Restricted tournament replacement (RTR).

    For each new individual a random window of ``window_size`` current
    individuals is drawn; the new individual competes with the most similar one
    in the window and replaces it if strictly fitter. A robust, ``rng``-aware
    version of :class:`~pateda.replacement.elitist.RTRReplacement` that supports
    ``(N, 1)`` and multi-objective fitness.

    After every call ``last_acceptance_rate`` is the exact fraction of the offspring that
    replaced a population member and ``last_n_accepted`` / ``last_n_offspring`` the counts
    (read by the adaptive-beta RTR controller; ``None`` before the first call).
    """

    def __init__(self, window_size: int = 20):
        self.window_size = int(window_size)
        self.last_acceptance_rate: Optional[float] = None
        self.last_n_accepted: Optional[int] = None
        self.last_n_offspring: Optional[int] = None

    def _record_acceptance(self, n_accepted: int, n_offspring: int) -> None:
        self.last_n_accepted = int(n_accepted)
        self.last_n_offspring = int(n_offspring)
        self.last_acceptance_rate = float(n_accepted) / max(1, int(n_offspring))

    def replace(
        self,
        old_pop: np.ndarray,
        old_fitness: np.ndarray,
        new_pop: np.ndarray,
        new_fitness: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if rng is None:
            rng = np.random.default_rng()
        window = int(params.get("window_size", self.window_size))
        pop = old_pop.copy()
        fit = old_fitness.copy()
        s_old = _scalar(fit)
        s_new = _scalar(new_fitness)
        n = pop.shape[0]
        w = min(window, n)

        if (
            has_c_tournament()
            and fit.ndim == 1
            and new_fitness.ndim == 1
            and np.issubdtype(old_pop.dtype, np.integer)
            and np.issubdtype(new_pop.dtype, np.integer)
        ):
            pop_c = np.ascontiguousarray(pop, dtype=np.int64)
            fit_c = np.ascontiguousarray(fit, dtype=np.float64)
            new_pop_c = np.ascontiguousarray(new_pop, dtype=np.int64)
            new_fit_c = np.ascontiguousarray(new_fitness, dtype=np.float64)
            seed = int(rng.integers(1, 2**62))
            n_acc = c_tournament.c_restricted_tournament_replace(
                pop_c, fit_c, new_pop_c, new_fit_c, w, seed
            )
            if n_acc is not None:          # older builds of the extension return nothing
                self._record_acceptance(n_acc, new_pop.shape[0])
            else:
                self.last_acceptance_rate = None
                self.last_n_accepted = None
                self.last_n_offspring = None
            return pop_c.astype(old_pop.dtype, copy=False), fit_c.astype(old_fitness.dtype, copy=False)

        n_acc = 0
        for i in range(new_pop.shape[0]):
            idx = rng.choice(n, size=w, replace=False)
            d = _distances(new_pop[i], pop[idx])
            j = int(idx[int(np.argmin(d))])
            if s_new[i] > s_old[j]:
                pop[j] = new_pop[i]
                fit[j] = new_fitness[i]
                s_old[j] = s_new[i]
                n_acc += 1
        self._record_acceptance(n_acc, new_pop.shape[0])
        return pop, fit


class ClusteringReplacement(ReplacementMethod):
    """
    Clustering-based replacement.

    The merged (old + new) population is partitioned into ``n_clusters`` clusters;
    within each cluster the best individuals are kept, with a per-cluster quota
    proportional to the cluster's size. This preserves at least one representative
    per cluster (niche) while remaining elitist inside each niche.

    Clustering uses k-means (``scikit-learn``) on the population cast to float;
    for discrete representations this is an approximate but effective grouping.
    """

    def __init__(self, n_clusters: int = 5):
        self.n_clusters = int(n_clusters)

    def replace(
        self,
        old_pop: np.ndarray,
        old_fitness: np.ndarray,
        new_pop: np.ndarray,
        new_fitness: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        target = old_pop.shape[0]
        pool = np.vstack([old_pop, new_pop])
        pool_fit = np.vstack([
            np.asarray(old_fitness).reshape(old_pop.shape[0], -1),
            np.asarray(new_fitness).reshape(new_pop.shape[0], -1),
        ])
        s_pool = _scalar(pool_fit)

        n_clusters = int(params.get("n_clusters", self.n_clusters))
        n_clusters = max(1, min(n_clusters, pool.shape[0]))

        labels = self._cluster(pool, n_clusters, rng)

        # per-cluster quota proportional to cluster size, keeping best within
        keep_idx = []
        cluster_ids = np.unique(labels)
        quotas = {}
        for c in cluster_ids:
            members = np.where(labels == c)[0]
            quotas[c] = max(1, int(round(target * len(members) / pool.shape[0])))
        # adjust quotas so they sum to exactly `target`
        self._fix_quotas(quotas, cluster_ids, labels, target)

        for c in cluster_ids:
            members = np.where(labels == c)[0]
            order = members[np.argsort(-s_pool[members])]
            keep_idx.extend(order[: quotas[c]].tolist())

        keep_idx = np.array(keep_idx[:target], dtype=int)
        # if rounding left us short, top up with the globally best remaining
        if keep_idx.shape[0] < target:
            remaining = np.setdiff1d(np.arange(pool.shape[0]), keep_idx)
            extra = remaining[np.argsort(-s_pool[remaining])][: target - keep_idx.shape[0]]
            keep_idx = np.concatenate([keep_idx, extra])

        out_pop = pool[keep_idx]
        out_fit = pool_fit[keep_idx]
        # restore original single-objective 1-column shape if applicable
        if np.asarray(old_fitness).ndim == 1:
            out_fit = out_fit.reshape(-1)
        return out_pop, out_fit

    @staticmethod
    def _cluster(pool: np.ndarray, n_clusters: int,
                 rng: Optional[np.random.Generator]) -> np.ndarray:
        try:
            from sklearn.cluster import KMeans
            seed = int(rng.integers(0, 2**31 - 1)) if rng is not None else None
            km = KMeans(n_clusters=n_clusters, n_init=4, random_state=seed)
            return km.fit_predict(pool.astype(float))
        except Exception:
            # fallback: single cluster (pure elitism)
            return np.zeros(pool.shape[0], dtype=int)

    @staticmethod
    def _fix_quotas(quotas, cluster_ids, labels, target):
        total = sum(quotas.values())
        # reduce/increase quotas (largest clusters first) until they sum to target
        order = sorted(cluster_ids, key=lambda c: -np.sum(labels == c))
        i = 0
        while total > target:
            c = order[i % len(order)]
            if quotas[c] > 1:
                quotas[c] -= 1
                total -= 1
            i += 1
            if i > 10 * len(order) and total > target:
                # hard stop safety
                break
        i = 0
        while total < target:
            c = order[i % len(order)]
            quotas[c] += 1
            total += 1
            i += 1


class ParentOffspringReplacement(ReplacementMethod):
    """
    Direct parent-offspring (1-to-1) tournament replacement.

    Designed to work with partial sampling / clique-perturbation schemes.
    Each candidate individual new_pop[i] was generated from parent individual
    old_pop[i]. Candidate i competes directly against parent i and replaces it
    if and only if its fitness is strictly better (or >= if allow_equal=True).

    Also supports an optional tournament window size (window_size >= 1):
    - When window_size <= 1 (default): strict 1-to-1 competition against parent i.
    - When window_size > 1: restricted tournament replacement (RTR) where
      each candidate competes against the most similar individual in a window
      of size window_size.

    Aliases:
        OneToOneReplacement, CliqueRTRReplacement
    """

    def __init__(self, allow_equal: bool = False, window_size: int = 1):
        self.allow_equal = bool(allow_equal)
        self.window_size = int(window_size)

    def replace(
        self,
        old_pop: np.ndarray,
        old_fitness: np.ndarray,
        new_pop: np.ndarray,
        new_fitness: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if rng is None:
            rng = np.random.default_rng()
        allow_equal = params.get("allow_equal", self.allow_equal)
        window = int(params.get("window_size", self.window_size))

        pop = old_pop.copy()
        fit = old_fitness.copy()
        s_old = _scalar(fit)
        s_new = _scalar(new_fitness)
        n = pop.shape[0]

        if window <= 1:
            # Strict 1-to-1 parent-offspring tournament
            for i in range(min(n, new_pop.shape[0])):
                is_better = (s_new[i] >= s_old[i]) if allow_equal else (s_new[i] > s_old[i])
                if is_better:
                    pop[i] = new_pop[i]
                    fit[i] = new_fitness[i]
                    s_old[i] = s_new[i]
        else:
            # Restricted tournament including parent and window-1 random individuals
            w = min(window, n)
            for i in range(min(n, new_pop.shape[0])):
                other_idx = rng.choice(n, size=w - 1, replace=False)
                window_idx = np.concatenate([[i], other_idx])
                d = _distances(new_pop[i], pop[window_idx])
                j = int(window_idx[int(np.argmin(d))])
                is_better = (s_new[i] >= s_old[j]) if allow_equal else (s_new[i] > s_old[j])
                if is_better:
                    pop[j] = new_pop[i]
                    fit[j] = new_fitness[i]
                    s_old[j] = s_new[i]

        return pop, fit


OneToOneReplacement = ParentOffspringReplacement
CliqueRTRReplacement = ParentOffspringReplacement
