"""Advanced Structure Learning Variants for Bounded-Treewidth Scaffold BNs.

This module implements 15 innovative variants of the ``jt_scaffold_direct`` algorithm
designed to learn accurate problem structures with minimal evaluations (without
assuming a known a priori interaction matrix).

Theoretical Background & Motivation:
------------------------------------
In standard ``jt_scaffold_direct``, an MI-guided k-tree scaffold is learned each
generation. However, without prior structure, three severe failure modes occur:
1. Finite-Sample MI Noise: At small population sizes (N=50..200), spurious correlations
   exceed true signals, causing erroneous attachments.
2. Maximal Clique Density: build_mi_ktree forces every variable to connect to k parents.
   When k >= 4, this forces spurious cross-block edges, blowing up CPD tables and causing
   destructive macromutations during partial sampling.
3. Wasteful Exhaustive Probing: Exhaustive VID probing requires 1 + n + C(n, 2) evaluations
   (e.g., 5,051 for n=100), exhausting budgets on independent pairs.

The variants implemented here address these issues across 6 key directions:
- Accumulation: EMA over bivariate probability tables (AccumBP) drives spurious deviations to zero.
- Statistical Pruning: G-test / Chi-square independence filtering eliminates non-significant edges.
- Information Metrics: Normalized Mutual Information (NMI) neutralizes variable entropy disparities.
- Linkage Learning: Hierarchical agglomerative clustering (Linkage Tree / FLT) discovers modular blocks.
- Active Targeted Probing: Evaluates perturbations only on top candidate edges (O(k*n) evals vs O(n^2)).
- Diagnostic Local Boosting: Brief local search on diagnostic clones provides clean epistatic signal.
- MPC & Epoch Feedback: Stabilizes scaffold updates and leverages the most probable configuration.
"""

from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
from scipy import stats

from pateda.core.components import LearningMethod
from pateda.core.models import BayesianNetworkModel
from pateda.learning.bounded_bn import build_mi_ktree
from pateda.learning.mnfda_scaling import compute_bivariate_probs, mi_from_bivariate_probs
from pateda.learning.utils.mutual_information import compute_mutual_information_matrix
from pateda.learning.utils.weights import normalize_probabilities


# ===================================================================
# Helper Functions: Metrics, Tests, and Hierarchical Clustering
# ===================================================================

def compute_entropy_vector(population: np.ndarray, cardinality: np.ndarray,
                           weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute univariate Shannon entropy H(X_i) for each variable (in bits)."""
    N, n = population.shape
    w = np.ones(N) if weights is None else np.asarray(weights, dtype=float)
    total_w = w.sum()
    if total_w <= 0:
        total_w = 1.0
    w_norm = w / total_w

    H = np.zeros(n, dtype=float)
    for i in range(n):
        c = int(cardinality[i])
        counts = np.bincount(population[:, i].astype(int), weights=w_norm, minlength=c)
        p = counts[counts > 0]
        H[i] = -float(np.sum(p * np.log2(p)))
    return H


def compute_nmi_matrix(population: np.ndarray, cardinality: np.ndarray,
                       weights: Optional[np.ndarray] = None,
                       mi_matrix: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Compute symmetric Normalized Mutual Information:
    NMI(i, j) = 2 * I(X_i; X_j) / (H(X_i) + H(X_j) + eps).
    
    Returns (nmi_matrix, mi_matrix).
    """
    n = population.shape[1]
    if mi_matrix is None:
        mi_matrix = compute_mutual_information_matrix(population, cardinality, weights)
    
    H = compute_entropy_vector(population, cardinality, weights)
    nmi = np.zeros((n, n), dtype=float)
    eps = 1e-12

    for i in range(n):
        for j in range(i + 1, n):
            denom = H[i] + H[j]
            if denom > eps:
                val = 2.0 * mi_matrix[i, j] / denom
                nmi[i, j] = nmi[j, i] = max(0.0, min(1.0, float(val)))
    np.fill_diagonal(nmi, 0.0)
    return nmi, mi_matrix


def compute_nmi_from_bivariate_probs(bp: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute symmetric NMI matrix and MI matrix from a (n, c, n, c) bivariate probability tensor.

    NMI(i, j) = 2 * I(X_i; X_j) / (H(X_i) + H(X_j) + eps).
    """
    mi = mi_from_bivariate_probs(bp)
    pmarg = np.einsum("iaib->ia", bp)
    terms = np.where(pmarg > 0, pmarg * np.log2(pmarg), 0.0)
    H = -terms.sum(axis=1)
    denom = H[:, None] + H[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        nmi = np.where(denom > 1e-12, 2.0 * mi / denom, 0.0)
    np.fill_diagonal(nmi, 0.0)
    nmi = 0.5 * (nmi + nmi.T)
    np.fill_diagonal(nmi, 0.0)
    return nmi, mi


def g_test_independence(mi: float, n_eff: float, card_i: int = 2, card_j: int = 2) -> Tuple[float, float]:
    """Compute G-test statistic and p-value for independence of Xi, Xj.
    G = 2 * n_eff * MI(Xi; Xj) * ln(2) ~ Chi2(df=(card_i - 1)*(card_j - 1)).
    """
    g_stat = 2.0 * float(n_eff) * float(mi) * np.log(2.0)
    df = (int(card_i) - 1) * (int(card_j) - 1)
    df = max(1, df)
    p_val = 1.0 - stats.chi2.cdf(max(0.0, g_stat), df)
    return g_stat, float(p_val)


def build_linkage_tree_ktree(similarity_matrix: np.ndarray, k: int,
                             min_similarity: float = 0.0) -> Tuple[np.ndarray, np.ndarray, Dict[int, List[int]]]:
    """Hierarchical agglomerative clustering (UPGMA) to build a k-tree scaffold.
    
    Groups tightly linked variables into modular clusters of size <= k+1 first,
    then connects cluster hubs.
    
    Returns (ktree adjacency, introduction order, candidate_parents dict).
    """
    sim = np.asarray(similarity_matrix, dtype=float).copy()
    np.fill_diagonal(sim, 0.0)
    n = sim.shape[0]
    k = max(1, min(int(k), n - 1))

    # UPGMA Agglomerative Clustering
    clusters = {i: [i] for i in range(n)}
    active = set(range(n))
    merge_tree = []  # records (c1, c2, avg_sim, merged_cluster)

    # Maintain pairwise average similarity between active clusters
    c_sim = {(i, j): float(sim[i, j]) for i in range(n) for j in range(i + 1, n)}

    next_cluster_id = n
    while len(active) > 1:
        # Find best pair
        best_pair = None
        best_val = -1.0
        for pair, val in c_sim.items():
            if val > best_val:
                best_val = val
                best_pair = pair
        
        if best_pair is None or best_val < min_similarity:
            break

        c1, c2 = best_pair
        new_members = clusters[c1] + clusters[c2]
        new_cid = next_cluster_id
        next_cluster_id += 1
        clusters[new_cid] = new_members
        active.remove(c1)
        active.remove(c2)

        # Remove old pair entries
        keys_to_del = [p for p in c_sim if c1 in p or c2 in p]
        for p in keys_to_del:
            del c_sim[p]

        # Compute average similarity to remaining active clusters
        for other in active:
            m1 = new_members
            m2 = clusters[other]
            sub_sim = sim[np.ix_(m1, m2)]
            avg_s = float(np.mean(sub_sim))
            pair = (min(new_cid, other), max(new_cid, other))
            c_sim[pair] = avg_s

        active.add(new_cid)
        merge_tree.append((c1, c2, best_val, new_members))

    # Introduction order: variables clustered earliest appear first
    order_list = []
    seen = set()
    for _, _, _, members in merge_tree:
        for m in members:
            if m not in seen:
                seen.add(m)
                order_list.append(m)
    for i in range(n):
        if i not in seen:
            seen.add(i)
            order_list.append(i)

    # Now build the k-tree scaffold using the linkage order
    ktree = np.zeros((n, n), dtype=int)
    candidate_parents = {int(v): [] for v in range(n)}
    n_init = min(k + 1, n)
    init = [int(order_list[j]) for j in range(n_init)]
    for a in range(n_init):
        for b in range(a):
            ktree[init[a], init[b]] = ktree[init[b], init[a]] = 1
        candidate_parents[init[a]] = init[:a]

    from itertools import combinations
    k_cliques = ([tuple(sorted(c)) for c in combinations(init, k)]
                 if n_init >= k and k > 0 else [])

    for j in range(n_init, n):
        u = int(order_list[j])
        if k_cliques:
            best_c, best_w = k_cliques[0], -np.inf
            for c in k_cliques:
                w = float(sim[u, list(c)].sum())
                if w > best_w:
                    best_w, best_c = w, c
            parents = list(best_c)
        else:
            parents = init[:k]
        candidate_parents[u] = parents
        for x in parents:
            ktree[u, x] = ktree[x, u] = 1
        for x in parents:
            nc = tuple(sorted(set(parents) - {x} | {u}))
            if len(nc) == k:
                k_cliques.append(nc)

    return ktree, np.asarray(order_list, dtype=int), candidate_parents


# ===================================================================
# Active Probe Tracker (Shared Cache for Targeted Perturbation Probing)
# ===================================================================

class ActiveProbeTracker:
    """Manages budget-capped targeted perturbation probes:
    delta_ij = f(x ^ {i, j}) + f(x) - f(x ^ {i}) - f(x ^ {j}).
    
    Caches all evaluated baseline, 1-flip, and 2-flip solutions to prevent
    redundant evaluations. All evaluations count toward the search budget.
    """

    def __init__(self, fitness_func, n_vars: int, eval_budget: int = 500,
                 epsilon: float = 1e-10):
        self.fitness_func = fitness_func
        self.n_vars = n_vars
        self.eval_budget = eval_budget
        self.epsilon = epsilon
        self.eval_count = 0
        self.best_fitness = -np.inf
        self.best_solution: Optional[np.ndarray] = None
        self.evaluated_solutions: List[np.ndarray] = []
        self.evaluated_fitness: List[float] = []

        # Baseline info
        self.baseline: Optional[np.ndarray] = None
        self.f_baseline: Optional[float] = None
        self.one_flips_fit: Dict[int, float] = {}

        # Pair interaction cache: (min(i, j), max(i, j)) -> |delta_ij|
        self.pair_cache: Dict[Tuple[int, int], float] = {}

    def _eval(self, sol: np.ndarray) -> float:
        sol_arr = np.asarray(sol, dtype=int).copy()
        fit = float(self.fitness_func(sol_arr))
        self.eval_count += 1
        self.evaluated_solutions.append(sol_arr)
        self.evaluated_fitness.append(fit)
        if fit > self.best_fitness:
            self.best_fitness = fit
            self.best_solution = sol_arr.copy()
        return fit

    def set_baseline(self, baseline: np.ndarray, f_baseline: Optional[float] = None):
        """Set a new baseline solution. If f_baseline is None, evaluate it."""
        self.baseline = np.asarray(baseline, dtype=int).copy()
        if f_baseline is not None:
            self.f_baseline = float(f_baseline)
        else:
            if self.eval_count < self.eval_budget:
                self.f_baseline = self._eval(self.baseline)
            else:
                self.f_baseline = float(self.fitness_func(self.baseline))
        self.one_flips_fit.clear()

    def ensure_one_flips(self, vars_needed: Optional[Set[int]] = None):
        """Evaluate 1-flips from the current baseline for specified variables."""
        if self.baseline is None:
            return
        if vars_needed is None:
            vars_needed = set(range(self.n_vars))

        for v in vars_needed:
            if v not in self.one_flips_fit:
                if self.eval_count >= self.eval_budget:
                    break
                flipped = self.baseline.copy()
                flipped[v] = 1 - flipped[v]
                self.one_flips_fit[v] = self._eval(flipped)

    def probe_pair(self, i: int, j: int) -> float:
        """Probe pair (i, j). Returns |delta_ij|."""
        if i == j:
            return 0.0
        pair = (min(i, j), max(i, j))
        if pair in self.pair_cache:
            return self.pair_cache[pair]

        if self.eval_count >= self.eval_budget:
            # Budget exhausted; return 0.0
            return 0.0

        if self.baseline is None:
            self.set_baseline(np.zeros(self.n_vars, dtype=int))

        # Ensure 1-flips are evaluated
        if i not in self.one_flips_fit:
            flipped_i = self.baseline.copy()
            flipped_i[i] = 1 - flipped_i[i]
            self.one_flips_fit[i] = self._eval(flipped_i)

        if j not in self.one_flips_fit:
            flipped_j = self.baseline.copy()
            flipped_j[j] = 1 - flipped_j[j]
            self.one_flips_fit[j] = self._eval(flipped_j)

        if self.eval_count >= self.eval_budget:
            return 0.0

        # Evaluate 2-flip
        flipped_ij = self.baseline.copy()
        flipped_ij[i] = 1 - flipped_ij[i]
        flipped_ij[j] = 1 - flipped_ij[j]
        f_ij = self._eval(flipped_ij)

        delta = f_ij + self.f_baseline - self.one_flips_fit[i] - self.one_flips_fit[j]
        abs_delta = abs(float(delta))
        self.pair_cache[pair] = abs_delta
        return abs_delta


# ===================================================================
# Unified Modular Scaffold Learner (Powers all 15 Variants)
# ===================================================================

class LearnScaffoldAdaptive(LearningMethod):
    """Unified, highly configurable scaffold Bayesian Network learner.
    
    Supports:
    - AccumBP: Exponential moving average of bivariate probabilities.
    - Statistical Pruning: G-test / Chi-square / thresholding.
    - Normalized MI (NMI).
    - Linkage Tree (LT / FLT) clustering.
    - Active Targeted Probing (sparse VID).
    - Diagnostic Local Search signal boosting.
    - Epoch-based scaffold refresh.
    - MPC quality feedback.
    """

    def __init__(
        self,
        k: int = 4,
        alpha: float = 1.0,
        mode: str = "direct",
        ema_alpha: float = 0.5,
        g_test_alpha: float = 0.01,
        active_probe_budget: int = 0,
        epoch_interval: int = 1,
        fitness_func = None,
        dynamic_cliques: bool = False,
        dynamic_threshold = None,
        dynamic_linkage: str = "average",
        dynamic_criterion: str = "gtest",
        dynamic_alpha: float = 0.01,
        interaction_matrix = None,
        screening: Optional[str] = None,
        screen_form: str = "graph",
        screen_rule: str = "and",
        screen_r: int = 4,
        screen_seed: Optional[int] = None,
        fit_method: Optional[str] = None,
        fit_max_parents: int = 6,
        accum_alpha: float = 0.0,
        fix_after: int = 0,
    ):
        self.k = int(k)
        self.alpha = float(alpha)
        self.mode = mode.lower()
        # Post-selection candidate screening (docs/trap5_jt_screening_study.pdf, Sec. 5.2):
        # screening in {None, "random", "gtest", "minlink"}; screen_form in {"graph", "ktree"}.
        self.screening = screening.lower() if screening else None
        self.screen_form = str(screen_form).lower()
        self.screen_rule = str(screen_rule).lower()
        self.screen_r = int(screen_r)
        self._screen_rng = np.random.default_rng(screen_seed)
        self.last_screen_info: Dict[str, Any] = {}
        # Restricted greedy fit: instead of taking the screened parents as the structure,
        # run a bayes_nets DAG learner ("bic", "k2", "k2_pen", ...) whose parent search is
        # restricted to the screened scaffold (interaction_matrix) and ordered by `order`.
        self.fit_method = fit_method
        self.fit_max_parents = int(fit_max_parents)
        # Accumulate-then-freeze schedule (any mode):
        #   accum_alpha > 0: the bivariate probabilities used for the MI are
        #     Acc_t = a * Acc_{t-1} + (1 - a) * Cur_t  (Acc_1 = Cur_1), a = accum_alpha.
        #   fix_after = F > 0: the structure learned by the F-th structure-learning call is kept for every
        #     later call; those calls only re-estimate the CPDs (no bivariate probabilities / MI / scaffold).
        self.accum_alpha = float(accum_alpha)
        self.fix_after = int(fix_after)
        if not 0.0 <= self.accum_alpha < 1.0:
            raise ValueError("accum_alpha must be in [0, 1)")
        self._n_struct = 0
        if self.screening is not None:
            from pateda.learning.jt_screening import SCREEN_METHODS, SCREEN_FORMS
            if self.screening not in SCREEN_METHODS:
                raise ValueError(f"screening must be one of {SCREEN_METHODS}")
            if self.screen_form not in SCREEN_FORMS:
                raise ValueError(f"screen_form must be one of {SCREEN_FORMS}")
        self.ema_alpha = float(ema_alpha)
        self.g_test_alpha = float(g_test_alpha)
        self.active_probe_budget = int(active_probe_budget)
        self.epoch_interval = max(1, int(epoch_interval))
        self.fitness_func = fitness_func
        self.dynamic_cliques = bool(dynamic_cliques)
        self.dynamic_threshold = float(dynamic_threshold) if dynamic_threshold is not None else None
        self.dynamic_linkage = str(dynamic_linkage)
        self.dynamic_criterion = str(dynamic_criterion).lower()
        self.dynamic_alpha = float(dynamic_alpha)
        self.interaction_matrix = (
            np.asarray(interaction_matrix, dtype=int)
            if interaction_matrix is not None
            else None
        )

        # Internal state
        self._bp_global: Optional[np.ndarray] = None
        self._sum_sq_w: Optional[float] = None
        self._last_structure: Optional[np.ndarray] = None
        self._active_structure: Optional[np.ndarray] = None
        self._last_order: Optional[np.ndarray] = None
        self._last_ktree: Optional[np.ndarray] = None
        self._last_mpc_fit: float = -np.inf
        self._mpc_stagnation_count: int = 0
        self._eval_cache: Dict[Tuple[int, ...], float] = {}
        self._last_model: Optional[Any] = None
        self._hist_cpds: Optional[Dict[int, Any]] = None
        self.dirichlet_lambda: float = 0.15
        self.deception_penalty: float = 0.5
        self.probe_tracker: Optional[ActiveProbeTracker] = None

        if self.active_probe_budget > 0 and self.fitness_func is not None:
            self.probe_tracker = ActiveProbeTracker(
                self.fitness_func, n_vars=1, eval_budget=self.active_probe_budget
            )

    def _diagnostic_local_search(self, population: np.ndarray, n_clones: int = 5) -> np.ndarray:
        """Apply 1-bit steepest ascent to a small diagnostic sample for clean MI."""
        if self.fitness_func is None:
            return population
        N, n = population.shape
        n_samples = min(n_clones, N)
        clones = population[:n_samples].copy()

        for c_idx in range(n_samples):
            sol = clones[c_idx].copy()
            cur_fit = float(self.fitness_func(sol))
            # Test each single flip
            for bit in range(n):
                sol[bit] = 1 - sol[bit]
                new_fit = float(self.fitness_func(sol))
                if new_fit > cur_fit:
                    cur_fit = new_fit  # keep improving bit
                else:
                    sol[bit] = 1 - sol[bit]  # revert
            clones[c_idx] = sol
        return clones

    # Extension hooks (no-ops here; overridden by pateda.learning.jts_learner).
    def _prepare_params(self, generation, params):
        return params

    def _adjust_association(self, mi, sim_matrix, n_samples):
        return mi, sim_matrix

    def _post_prune(self, adj, mi, candidate_parents, n_eff):
        return adj

    def _restricted_fit(self, data, card, sw, scaffold, order):
        """Greedy BN structure search restricted to the screened scaffold.

        The scaffold (symmetric screened graph / screened k-tree edges) is the
        ``interaction_matrix`` and ``order`` the permutation, so every family lies in a
        scaffold clique and the treewidth bound of the scaffold is preserved.
        """
        from bayes_nets.bayesian_network import BayesianNetwork
        n = data.shape[1]
        sym = ((np.asarray(scaffold) != 0) | (np.asarray(scaffold).T != 0)).astype(int)
        if self.interaction_matrix is not None:
            sym &= (self.interaction_matrix != 0).astype(int)
        bn = BayesianNetwork(n_vars=n, cardinality=card)
        bn.fit(data, method=self.fit_method,
               max_parents=min(self.fit_max_parents, self.k), alpha=self.alpha,
               limit_table_size=False, sample_weights=sw,
               interaction_matrix=sym, permutation=np.asarray(order, dtype=int))
        if not bn.is_dag():
            from pateda.learning.ebna import _acyclic_orientation
            bn.set_structure(_acyclic_orientation(bn.to_adjacency_matrix()))
        return bn.to_adjacency_matrix().astype(int)

    def learn(self, generation, n_vars, cardinality, population, fitness, **params):
        from bayes_nets.bayesian_network import BayesianNetwork

        params = self._prepare_params(generation, params)
        data = np.asarray(population, dtype=int)
        card = np.asarray(cardinality, dtype=int)
        sw = normalize_probabilities(params.get("p"), data.shape[0])
        N, n = data.shape

        fit_arr = np.ravel(fitness)
        for i in range(min(N, len(fit_arr))):
            self._eval_cache[tuple(data[i])] = float(fit_arr[i])

        # Initialize probe tracker dimension if needed
        if self.probe_tracker is not None and self.probe_tracker.n_vars != n:
            self.probe_tracker.n_vars = n

        # Check MPC discrepancy attribution (for mpc_diagnosed_accumbp or omnibus)
        if ("mpc_diagnosed" in self.mode or "omnibus" in self.mode) and generation >= 2 and self._bp_global is not None and self._last_model is not None and self._last_structure is not None:
            from pateda.sampling.bounded_bn_mpc import mpc_from_bn
            try:
                mpc_sol = mpc_from_bn(n, self._last_model, card)
                mpc_key = tuple(mpc_sol)
                if mpc_key in self._eval_cache:
                    mpc_fit = self._eval_cache[mpc_key]
                elif self.fitness_func is not None:
                    mpc_fit = float(self.fitness_func(mpc_sol))
                    self._eval_cache[mpc_key] = mpc_fit
                else:
                    mpc_fit = None

                best_idx = int(np.argmax(fit_arr))
                f_best = float(fit_arr[best_idx])
                best_sol = data[best_idx]

                if mpc_fit is not None and mpc_fit < f_best - 0.05:
                    # Deceptive attractor detected: model mode is significantly inferior to observed best
                    discordant = np.where(mpc_sol != best_sol)[0]
                    if len(discordant) >= 2:
                        for i_d in discordant:
                            for j_d in discordant:
                                if i_d != j_d and (self._last_structure[i_d, j_d] or self._last_structure[j_d, i_d]):
                                    self._bp_global[i_d, :, j_d, :] = (
                                        (1.0 - self.deception_penalty) * self._bp_global[i_d, :, j_d, :]
                                        + self.deception_penalty * 0.25
                                    )
            except Exception:
                pass

        # Check if we should reuse previous scaffold (Epoch-based update)
        reuse_scaffold = (
            self.epoch_interval > 1
            and (generation % self.epoch_interval != 0)
            and self._last_structure is not None
        )

        # Check MPC feedback if mode uses it
        if "mpc_feedback" in self.mode and self._last_structure is not None:
            # Check MPC fitness from previous generation if available
            mpc_fit = params.get("mpc_fitness")
            if mpc_fit is not None:
                if mpc_fit > self._last_mpc_fit + 1e-6:
                    self._last_mpc_fit = mpc_fit
                    self._mpc_stagnation_count = 0
                    reuse_scaffold = True  # Scaffold is doing great, keep it!
                else:
                    self._mpc_stagnation_count += 1
                    if self._mpc_stagnation_count < 2:
                        reuse_scaffold = True  # Keep scaffold during initial stagnation
                    else:
                        reuse_scaffold = False  # Stagnated for >= 2 generations, force structure refresh
                        self._mpc_stagnation_count = 0
                        self._last_mpc_fit = mpc_fit

        if self.fix_after > 0 and self._last_structure is not None and self._n_struct >= self.fix_after:
            reuse_scaffold = True              # structure fixed: only the CPDs are re-learned

        if reuse_scaffold:
            adj = self._last_structure
            order = self._last_order
            ktree = self._last_ktree
        else:
            # Step 1: Compute pairwise association matrix according to mode
            n_eff = float(N)
            mi = None
            sim_matrix = None

            neff_set = False
            # Accumulated bivariate probabilities for any mode (accum_alpha > 0), binary/equal-cardinality only
            if self.accum_alpha > 0 and "diag_clean" not in self.mode and card.min() == card.max():
                from pateda.learning.jt_screening import kish_neff
                bp_curr = compute_bivariate_probs(data, card, sw)
                if self._bp_global is None:
                    self._bp_global = bp_curr
                    self._sum_sq_w = 1.0
                else:
                    a = self.accum_alpha
                    self._bp_global = a * self._bp_global + (1.0 - a) * bp_curr
                    self._sum_sq_w = (a ** 2) * self._sum_sq_w + ((1.0 - a) ** 2)
                # effective sample size: weighted Kish size of this generation x effective number of pooled generations
                n_eff = kish_neff(sw, N) / max(1e-12, self._sum_sq_w)
                neff_set = True
                mi = mi_from_bivariate_probs(self._bp_global)

            # Mode: Diagnostic Clean Probe (brief local search on clones)
            elif "diag_clean" in self.mode:
                clean_pop = self._diagnostic_local_search(data, n_clones=5)
                # Compute MI from cleaned clones
                mi = compute_mutual_information_matrix(clean_pop, card)

            # Mode: AccumNMI or Omnibus (Accumulated NMI + G-test)
            elif "accumnmi" in self.mode or "omnibus" in self.mode:
                c = int(card[0])
                if card.min() == card.max():
                    bp_curr = compute_bivariate_probs(data, card, sw)
                    if self._bp_global is None:
                        self._bp_global = bp_curr
                        self._sum_sq_w = 1.0
                    else:
                        a = self.ema_alpha
                        self._bp_global = a * self._bp_global + (1.0 - a) * bp_curr
                        self._sum_sq_w = (a ** 2) * self._sum_sq_w + ((1.0 - a) ** 2)

                    gen_ess = 1.0 / max(1e-12, self._sum_sq_w)
                    n_eff = N * gen_ess
                    sim_matrix, mi = compute_nmi_from_bivariate_probs(self._bp_global)
                else:
                    sim_matrix, mi = compute_nmi_matrix(data, card, sw)
            
            # Mode: AccumBP (Accumulated Bivariate Probabilities)
            elif "accumbp" in self.mode or "mpc_diagnosed" in self.mode:
                c = int(card[0])
                if card.min() == card.max():
                    bp_curr = compute_bivariate_probs(data, card, sw)
                    if self._bp_global is None:
                        self._bp_global = bp_curr
                        self._sum_sq_w = 1.0
                    else:
                        a = self.ema_alpha
                        self._bp_global = a * self._bp_global + (1.0 - a) * bp_curr
                        self._sum_sq_w = (a ** 2) * self._sum_sq_w + ((1.0 - a) ** 2)
                    
                    gen_ess = 1.0 / max(1e-12, self._sum_sq_w)
                    n_eff = N * gen_ess
                    mi = mi_from_bivariate_probs(self._bp_global)
                else:
                    mi = compute_mutual_information_matrix(data, card, sw)
            else:
                mi = compute_mutual_information_matrix(data, card, sw)

            mi, sim_matrix = self._adjust_association(mi, sim_matrix, N)

            # Step 2: Form candidate scaffold
            if self.screening is not None:
                from pateda.learning.jt_screening import (
                    build_screened_scaffold_form, kish_neff)
                screen_neff = n_eff if neff_set else (kish_neff(sw, N) if n_eff == float(N) else n_eff)
                ktree, order, candidate_parents, self.last_screen_info = (
                    build_screened_scaffold_form(
                        mi, self.k, method=self.screening, form=self.screen_form,
                        rule=self.screen_rule, r=self.screen_r, neff=screen_neff,
                        alpha=self.g_test_alpha, rng=self._screen_rng))
            elif self.dynamic_cliques:
                from pateda.learning.bounded_bn import build_dynamic_coupling_scaffold
                if self.dynamic_criterion == "gtest":
                    ktree, order, candidate_parents = build_dynamic_coupling_scaffold(
                        mi, self.k, threshold=self.dynamic_threshold, linkage=self.dynamic_linkage,
                        criterion="gtest", n_eff=n_eff, alpha=self.dynamic_alpha
                    )
                else:
                    if "accumnmi" in self.mode or "omnibus" in self.mode:
                        dyn_sim = sim_matrix
                    elif "nmi" in self.mode or "flt" in self.mode or "lt" in self.mode:
                        dyn_sim, _ = compute_nmi_matrix(data, card, sw, mi_matrix=mi)
                    else:
                        dyn_sim, _ = compute_nmi_matrix(data, card, sw, mi_matrix=mi)
                    ktree, order, candidate_parents = build_dynamic_coupling_scaffold(
                        dyn_sim, self.k, threshold=self.dynamic_threshold, linkage=self.dynamic_linkage,
                        criterion="nmi"
                    )
            elif "accumnmi" in self.mode or "omnibus" in self.mode:
                ktree, order, candidate_parents = build_mi_ktree(sim_matrix, self.k)
            elif "nmi" in self.mode:
                sim_matrix, _ = compute_nmi_matrix(data, card, sw, mi_matrix=mi)
                ktree, order, candidate_parents = build_mi_ktree(sim_matrix, self.k)
            elif "flt" in self.mode:
                sim_matrix, _ = compute_nmi_matrix(data, card, sw, mi_matrix=mi)
                # Filtered Linkage Tree: sever low-similarity merges
                ktree, order, candidate_parents = build_linkage_tree_ktree(
                    sim_matrix, self.k, min_similarity=0.05
                )
            elif "lt" in self.mode:
                sim_matrix, _ = compute_nmi_matrix(data, card, sw, mi_matrix=mi)
                ktree, order, candidate_parents = build_linkage_tree_ktree(
                    sim_matrix, self.k, min_similarity=0.0
                )
            else:
                ktree, order, candidate_parents = build_mi_ktree(mi, self.k)

            # Step 3: Edge Pruning and Verification
            adj = np.zeros((n, n), dtype=int)

            # Check if active probing applies
            use_active_probe = (
                "probe" in self.mode
                and self.probe_tracker is not None
                and self.probe_tracker.eval_count < self.probe_tracker.eval_budget
            )

            if use_active_probe:
                # Set baseline: use best individual in population or MPC
                if "mpc_probe" in self.mode and params.get("mpc_solution") is not None:
                    mpc_f = params.get("mpc_fitness")
                    mpc_f_val = float(np.ravel(mpc_f)[0]) if mpc_f is not None else None
                    self.probe_tracker.set_baseline(params["mpc_solution"], mpc_f_val)
                else:
                    fit_arr = np.ravel(fitness)
                    best_idx = int(np.argmax(fit_arr))
                    self.probe_tracker.set_baseline(data[best_idx], float(fit_arr[best_idx]))

            # Critical threshold for G-test / Chi2(1)
            # alpha=0.01 -> critical value 6.635; alpha=0.05 -> 3.841
            crit_val = stats.chi2.ppf(1.0 - self.g_test_alpha, df=1)

            for v in range(n):
                for p in candidate_parents[v]:
                    # Check known interaction matrix if present
                    if self.interaction_matrix is not None and self.interaction_matrix[p, v] == 0:
                        continue

                    # Condition A: Statistical G-test pruning
                    if "gtest" in self.mode or "sparse" in self.mode or "gom" in self.mode or "diagnosed" in self.mode or "omnibus" in self.mode:
                        pair_mi = mi[p, v]
                        g_stat = 2.0 * n_eff * pair_mi * np.log(2.0)
                        if g_stat < crit_val:
                            continue  # Prune non-significant edge!

                    # Condition B: Active Probing confirmation
                    if use_active_probe:
                        # Probe candidate edge if budget allows
                        delta = self.probe_tracker.probe_pair(p, v)
                        if delta <= self.probe_tracker.epsilon:
                            continue  # Confirmed non-interacting, prune!

                    adj[p, v] = 1

            adj = self._post_prune(adj, mi, candidate_parents, n_eff)

            if self.screening is not None and self.fit_method:
                adj = self._restricted_fit(data, card, sw, ktree, order)

            self._last_structure = adj
            self._last_order = order
            self._last_ktree = ktree
            self._n_struct += 1
            if adj.sum() > 0:
                self._active_structure = adj.copy()

        # Step 4: Parameter estimation on the final pruned structure
        bn = BayesianNetwork(n_vars=n, cardinality=card)
        bn.set_structure(adj)
        bn.learn_parameters(data, alpha=self.alpha, sample_weights=sw)

        # Historical Dirichlet smoothing for omnibus mode
        if "omnibus" in self.mode and self._hist_cpds is not None:
            for v in range(n):
                if v in self._hist_cpds and self._hist_cpds[v]["cpd"].shape == bn.cpds[v]["cpd"].shape:
                    bn.cpds[v]["cpd"] = (
                        (1.0 - self.dirichlet_lambda) * bn.cpds[v]["cpd"]
                        + self.dirichlet_lambda * self._hist_cpds[v]["cpd"]
                    )
        if "omnibus" in self.mode:
            self._hist_cpds = {
                v: {"parents": bn.cpds[v]["parents"], "cpd": bn.cpds[v]["cpd"].copy()}
                for v in range(n)
            }

        model = BayesianNetworkModel(
            structure=adj,
            parameters=bn.cpds,
            metadata={
                "generation": generation,
                "model_type": f"ScaffoldAdaptive_{self.mode}",
                "treewidth_bound": self.k,
                "order": order,
                "ktree": ktree,
                "topological_order": list(order),
            },
        )
        self._last_model = model
        return model
