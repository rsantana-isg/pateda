"""Phase 2 -- size- and population-invariant search-state descriptors.

Design principle: every descriptor is *intensive* (a per-variable / per-individual
average, a ratio, a rank statistic, or a dimensionless quantity), so the SAME
fixed-width vector describes a search at n=16 and at n=625, with N individuals for
any N.  Fitness never enters on its raw scale -- only coefficients of variation,
selection differentials in sigma-units, and improvements relative to the initial
fitness range.  **All descriptors are optimum-free**, so they are identical at
train and test time (the optimum enters only the reward).
"""
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

EPS = 1e-9
_MI_PAIRS = 256          # fixed # of random variable pairs for the epistasis estimate

DESCRIPTOR_NAMES = [
    "budget",             # gen / T
    "fit_cov_pop",        # std/|mean| of population fitness
    "fit_cov_sel",        # std/|mean| of reference-selected fitness
    "div_pop",            # mean per-locus entropy of population        (genotype diversity)
    "div_sel",            # mean per-locus entropy of selected set      (genotype diversity)
    "sel_differential",   # (mean_sel - mean_pop)/std_pop               (dimensionless)
    "response",           # (mean_pop - prev_mean_pop)/prev_std_pop     (response to selection)
    "uni_loglik_sel",     # mean per-locus univariate log-lik of selected (= -div_sel)
    "epistasis_mi",       # mean pairwise mutual information (selected), normalised
    "best_improve",       # (best_so_far - prev_best)/range0
    "stagnation",         # gens since last improvement / T
    "div_change",         # div_pop - prev_div_pop
    "clone_rate",         # 1 - unique(pop)/N
    "mean_improve",       # (mean_pop - prev_mean_pop)/range0
]
N_DESCRIPTORS = len(DESCRIPTOR_NAMES)

# Budget- and history-aware extension (opt-in: ``compute_descriptors(..., extended=True)``).
# The base 14 descriptors and N_DESCRIPTORS are unchanged so already-trained policies keep their
# observation size; the extended vector is the base one followed by these 5 intensive features.
EXT_DESCRIPTOR_NAMES = [
    "evals_left",          # fraction of the evaluation budget still unspent (restarts cost evals)
    "gens_since_restart",  # generations since the last restart / T
    "restarts",            # restarts performed so far (saturating: n / (n + 3))
    "improve_ema",         # exponential moving average of best_improve (history of progress)
    "best_age",            # generations since the best solution was found / T
]
ALL_DESCRIPTOR_NAMES = DESCRIPTOR_NAMES + EXT_DESCRIPTOR_NAMES
N_DESCRIPTORS_EXT = len(ALL_DESCRIPTOR_NAMES)

# Evaluation-accounting extension (opt-in: ``extended="evals"``): the extended vector followed by
# the share of evaluation requests that were duplicates (answered from the env's memo).  The
# remaining budget is ``evals_left`` of the extended set (counted in unique evaluations when the
# env runs with ``unique_evals=True``).
EVAL_DESCRIPTOR_NAMES = ["dup_rate"]
EVALS_DESCRIPTOR_NAMES = ALL_DESCRIPTOR_NAMES + EVAL_DESCRIPTOR_NAMES
N_DESCRIPTORS_EVALS = len(EVALS_DESCRIPTOR_NAMES)
IMPROVE_EMA_DECAY = 0.7


@dataclass
class SearchState:
    """Rolling summary the env maintains to make descriptors Markov-ish."""
    budget: int
    gen: int = 0
    range0: float = 1.0
    best_so_far: float = -np.inf
    prev_best: float = -np.inf
    prev_mean: float = 0.0
    prev_std: float = 1.0
    prev_div_pop: float = 0.0
    gens_since_improve: int = 0
    # history features used by the extended descriptors
    evals_budget: float = 0.0       # total evaluations allowed (0 = unknown -> evals_left = 1 - gen/T)
    evals_used: float = 0.0
    n_restarts: int = 0
    gens_since_restart: int = 0
    improve_ema: float = 0.0
    dup_rate: float = 0.0           # duplicate share of the evaluation requests (unique-eval envs)

    def update(self, mean_f: float, std_f: float, best_f: float, div_pop: float):
        improved = best_f > self.best_so_far + EPS
        gain = (best_f - self.best_so_far) / max(self.range0, EPS) if improved and \
            np.isfinite(self.best_so_far) else 0.0
        self.improve_ema = IMPROVE_EMA_DECAY * self.improve_ema + (1 - IMPROVE_EMA_DECAY) * gain
        self.gens_since_restart += 1
        self.gens_since_improve = 0 if improved else self.gens_since_improve + 1
        self.prev_best = self.best_so_far if self.best_so_far > -np.inf else best_f
        self.best_so_far = max(self.best_so_far, best_f)
        self.prev_mean = mean_f
        self.prev_std = std_f
        self.prev_div_pop = div_pop
        self.gen += 1


def _per_locus_entropy(pop: np.ndarray, cardinality: np.ndarray) -> float:
    """Mean over variables of the normalised (in [0,1]) empirical entropy."""
    n = pop.shape[1]
    ent = 0.0
    for v in range(n):
        k = int(cardinality[v])
        counts = np.bincount(pop[:, v], minlength=k).astype(float)
        p = counts / max(counts.sum(), 1.0)
        nz = p > 0
        h = -np.sum(p[nz] * np.log(p[nz]))
        ent += h / np.log(k) if k > 1 else 0.0
    return float(ent / max(n, 1))


def _mean_pairwise_mi(pop: np.ndarray, cardinality: np.ndarray, rng) -> float:
    """Mean normalised MI over a fixed random sample of variable pairs (cost is
    independent of n, so the estimate is itself size-invariant)."""
    N, n = pop.shape
    if n < 2 or N < 2:
        return 0.0
    npairs = min(_MI_PAIRS, n * (n - 1) // 2)
    a = rng.integers(0, n, size=npairs)
    b = rng.integers(0, n, size=npairs)
    tot = 0.0
    cnt = 0
    for i, j in zip(a, b):
        if i == j:
            continue
        ki, kj = int(cardinality[i]), int(cardinality[j])
        joint = np.zeros((ki, kj))
        idx = pop[:, i] * kj + pop[:, j]
        jc = np.bincount(idx, minlength=ki * kj).astype(float).reshape(ki, kj)
        joint = jc / N
        pi = joint.sum(axis=1, keepdims=True)
        pj = joint.sum(axis=0, keepdims=True)
        denom = pi * pj
        mask = (joint > 0) & (denom > 0)
        mi = np.sum(joint[mask] * np.log(joint[mask] / denom[mask]))
        norm = np.log(min(ki, kj)) if min(ki, kj) > 1 else 1.0
        tot += mi / norm
        cnt += 1
    return float(tot / max(cnt, 1))


def compute_descriptors(pop: np.ndarray, fitness: np.ndarray,
                        cardinality: np.ndarray, state: SearchState,
                        rng: Optional[np.random.Generator] = None,
                        sel_ratio: float = 0.5, extended: bool = False) -> np.ndarray:
    """Return the fixed-width, optimum-free descriptor vector for the state
    ``(pop, fitness)`` given the rolling ``state``.  Does not mutate ``state``.

    ``extended=True`` appends the budget/history descriptors of ``EXT_DESCRIPTOR_NAMES``
    (width ``N_DESCRIPTORS_EXT``); ``extended="evals"`` also appends the duplicate rate
    (width ``N_DESCRIPTORS_EVALS``)."""
    if rng is None:
        rng = np.random.default_rng()
    pop = np.asarray(pop, dtype=int)
    f = np.asarray(fitness, dtype=float)
    cardinality = np.asarray(cardinality, dtype=int)
    N = len(f)

    mean_f, std_f, best_f = float(f.mean()), float(f.std()), float(f.max())
    # reference selection (top sel_ratio by fitness) -- fixed, action-independent.
    m = max(1, int(round(sel_ratio * N)))
    sel_idx = np.argsort(f)[::-1][:m]
    sel_pop, sel_f = pop[sel_idx], f[sel_idx]
    mean_sel, std_sel = float(sel_f.mean()), float(sel_f.std())

    div_pop = _per_locus_entropy(pop, cardinality)
    div_sel = _per_locus_entropy(sel_pop, cardinality)
    r0 = max(state.range0, EPS)

    d = {
        "budget": state.gen / max(state.budget, 1),
        "fit_cov_pop": float(np.clip(std_f / max(abs(mean_f), 1e-3 * r0, EPS), 0.0, 100.0)),
        "fit_cov_sel": float(np.clip(std_sel / max(abs(mean_sel), 1e-3 * r0, EPS), 0.0, 100.0)),
        "div_pop": div_pop,
        "div_sel": div_sel,
        "sel_differential": (0.0 if std_f <= EPS
                             else float(np.clip((mean_sel - mean_f) / (std_f + EPS), -100.0, 100.0))),
        "response": (0.0 if state.prev_std <= EPS
                     else float(np.clip((mean_f - state.prev_mean) / (state.prev_std + EPS), -100.0, 100.0))),
        "uni_loglik_sel": -div_sel,
        "epistasis_mi": _mean_pairwise_mi(sel_pop, cardinality, rng),
        "best_improve": (max(state.best_so_far, best_f) - state.best_so_far) / r0
        if np.isfinite(state.best_so_far) else 0.0,
        "stagnation": state.gens_since_improve / max(state.budget, 1),
        "div_change": div_pop - state.prev_div_pop,
        "clone_rate": 1.0 - (len(np.unique(pop, axis=0)) / max(N, 1)),
        "mean_improve": (mean_f - state.prev_mean) / r0,
    }
    names = DESCRIPTOR_NAMES
    if extended:
        T = max(state.budget, 1)
        if state.evals_budget > 0:
            evals_left = max(0.0, 1.0 - state.evals_used / state.evals_budget)
        else:
            evals_left = max(0.0, 1.0 - state.gen / T)
        d["evals_left"] = evals_left
        d["gens_since_restart"] = state.gens_since_restart / T
        d["restarts"] = state.n_restarts / (state.n_restarts + 3.0)
        d["improve_ema"] = state.improve_ema
        d["best_age"] = state.gens_since_improve / max(state.gen, 1)
        names = ALL_DESCRIPTOR_NAMES
        if extended == "evals":
            d["dup_rate"] = state.dup_rate
            names = EVALS_DESCRIPTOR_NAMES
    return np.array([d[name] for name in names], dtype=np.float32)
