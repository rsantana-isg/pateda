"""
Adaptive Beta Controllers for Dynamic Boltzmann Selection in EDAs.

Refined specifically to maximize success rate and efficiency under small/limited
population scales (N=10n) while remaining fully general for large populations:

1. FitnessProgressBetaController ('fps'):
   Momentum/progress-driven schedule adapting beta based on normalized generation
   fitness improvement (Delta f_mean / sigma_f). Features population-adaptive
   ceiling beta_max(N) to prevent over-selection in small N, and thermal annealing
   kicks on stagnation.

2. VarianceFeedbackBetaController ('vfs'):
   Adaptive standard deviation schedule monitoring relative hybrid variance and bit
   entropy Omega_t = sqrt((sigma_t / sigma_0) * (H_t / H_0)). Uses a refined critical
   threshold (v_crit = 0.05) and floor (beta_floor = 1.0) to prevent premature slowing.

3. EffectiveSampleSizeBetaController ('ess'):
   Information-theoretic controller that inverts the Boltzmann ESS curve to maintain
   an absolute sample size floor (ESS >= 100) and target operating band, with
   stagnation-expanding ESS to escape local attractors.

4. DualCoAdaptationBetaController ('dual'):
   Co-adapts Boltzmann selection pressure beta and hybrid partial sampling rate rho
   with multi-clique scrambling during stagnation.

5. RTREnsembleBetaController ('rtr'):
   Feedback controller monitoring offspring acceptance rate in Restricted Tournament
   Replacement (RTR). Uses population-scaled window size w = max(2, N / 40) for N=10n
   to protect fragile niches on deceptive problems.
"""

from typing import Any, Dict, List, Optional
import numpy as np


class BaseAdaptiveBetaController:
    """Base class for dynamic Boltzmann beta adaptation."""

    def __init__(self, beta_min: float = 0.5, beta_max: float = 4.0, beta_init: float = 1.5):
        self.beta_min = float(beta_min)
        self.beta_max = float(beta_max)
        self.beta_init = float(beta_init)
        self.beta = float(beta_init)
        self.history: List[float] = []

    def update(
        self,
        generation: int,
        population: np.ndarray,
        fitness: np.ndarray,
        selected_pop: np.ndarray,
        selected_fitness: np.ndarray,
        statistics: Any = None,
        eda: Any = None,
    ) -> float:
        """Update and return the adapted beta for the current generation."""
        raise NotImplementedError

    def _record(self, statistics: Any = None):
        self.history.append(float(self.beta))
        if statistics is not None and hasattr(statistics, "custom"):
            if "beta_history" not in statistics.custom:
                statistics.custom["beta_history"] = []
            statistics.custom["beta_history"].append(float(self.beta))


class FitnessProgressBetaController(BaseAdaptiveBetaController):
    """
    Strategy 1: Normalized Fitness Progress Schedule (FPS) - Refined for Small N.
    
    Adapts selection pressure based on the normalized generation-to-generation
    mean fitness progress:
        Delta bar{f}_t = (bar{f}_t - bar{f}_{t-1}) / sigma_t
    Refinements for N=10n:
    - Population-adaptive ceiling beta_max(N) prevents over-concentration.
    - Thermal kick (beta -> 0.8) upon 2 consecutive stagnant generations.
    """

    def __init__(
        self,
        beta_init: float = 1.4,
        beta_min: float = 0.8,
        beta_max: float = 3.0,
        delta_target: float = 0.05,
        gamma_inc: float = 1.10,
        gamma_dec: float = 0.88,
        alpha: float = 0.3,
    ):
        super().__init__(beta_min=beta_min, beta_max=beta_max, beta_init=beta_init)
        self.delta_target = float(delta_target)
        self.gamma_inc = float(gamma_inc)
        self.gamma_dec = float(gamma_dec)
        self.alpha = float(alpha)
        self.smooth_progress = 1.0
        self.stag_count = 0
        self._fitness_means: List[float] = []
        self._fitness_stds: List[float] = []

    def update(
        self,
        generation: int,
        population: np.ndarray,
        fitness: np.ndarray,
        selected_pop: np.ndarray,
        selected_fitness: np.ndarray,
        statistics: Any = None,
        eda: Any = None,
    ) -> float:
        pop_size, n_vars = population.shape
        ratio = pop_size / max(1, n_vars)

        # Scale beta_max with population size: tighter for N=10n (1.8), wider for N=50n (2.3)
        effective_beta_max = min(self.beta_max, 1.2 + 0.6 * np.log10(max(1.0, ratio)))

        # Track internal fitness history for autonomy when statistics is not supplied
        f_arr = np.ravel(fitness)
        m_curr = float(np.mean(f_arr)) if len(f_arr) > 0 else 0.0
        s_curr = float(np.std(f_arr)) if len(f_arr) > 0 else 0.0
        self._fitness_means.append(m_curr)
        self._fitness_stds.append(s_curr)

        has_stats = statistics is not None and hasattr(statistics, "mean_fitness") and len(statistics.mean_fitness) >= 2
        has_internal = len(self._fitness_means) >= 2

        if has_stats or has_internal:
            if has_stats:
                f_curr = float(statistics.mean_fitness[-1])
                f_prev = float(statistics.mean_fitness[-2])
                std_curr = float(statistics.std_fitness[-1]) if len(statistics.std_fitness) > 0 else s_curr
            else:
                f_curr = self._fitness_means[-1]
                f_prev = self._fitness_means[-2]
                std_curr = self._fitness_stds[-1]

            denom = max(std_curr, 1e-6)
            delta_t = (f_curr - f_prev) / denom
            self.smooth_progress = (1.0 - self.alpha) * self.smooth_progress + self.alpha * delta_t

            if f_curr <= f_prev + 1e-6:
                self.stag_count += 1
            else:
                self.stag_count = 0

            # Thermal Kick: if stuck for 2 consecutive generations at small N, cool beta to inject entropy
            if self.stag_count >= 2:
                self.beta = max(self.beta_min, 0.8)
                self.smooth_progress = 0.0
            elif self.smooth_progress >= self.delta_target:
                self.beta = min(effective_beta_max, self.beta * self.gamma_inc)
            else:
                self.beta = max(self.beta_min, self.beta * self.gamma_dec)
        else:
            self.beta = min(effective_beta_max, self.beta)

        self._record(statistics)
        return float(self.beta)


class VarianceFeedbackBetaController(BaseAdaptiveBetaController):
    """
    Strategy 2: Variance-Feedback Schedule (VFS / Extended SDS) - Refined.
    
    Monitors relative hybrid diversity:
        Omega_t = sqrt((sigma_t / sigma_0) * (H_t / H_0))
    Refinements for N=10n:
    - Lower critical brake threshold (v_crit = 0.05 instead of 0.15) to prevent premature slowing.
    - Diversity floor beta_floor = 1.0 (never drop into random drift).
    """

    def __init__(
        self,
        beta_init: float = 1.3,
        beta_min: float = 1.0,
        beta_max: float = 3.0,
        v_crit: float = 0.05,
        c1: float = 1.4,
        tau: float = 0.04,
    ):
        super().__init__(beta_min=beta_min, beta_max=beta_max, beta_init=beta_init)
        self.v_crit = float(v_crit)
        self.c1 = float(c1)
        self.tau = float(tau)
        self.sigma_0: Optional[float] = None
        self.h_0: Optional[float] = None

    def update(
        self,
        generation: int,
        population: np.ndarray,
        fitness: np.ndarray,
        selected_pop: np.ndarray,
        selected_fitness: np.ndarray,
        statistics: Any = None,
        eda: Any = None,
    ) -> float:
        std_curr = float(np.std(fitness))
        if statistics is not None and hasattr(statistics, "std_fitness") and len(statistics.std_fitness) > 0:
            std_curr = float(statistics.std_fitness[-1])

        # Bitwise population entropy
        p1 = np.clip(np.mean(population, axis=0), 1e-12, 1.0 - 1e-12)
        p0 = 1.0 - p1
        h_curr = float(np.mean(-(p1 * np.log2(p1) + p0 * np.log2(p0))))

        if self.sigma_0 is None or self.sigma_0 <= 1e-6:
            self.sigma_0 = max(std_curr, 1e-6)
            self.h_0 = max(h_curr, 1e-6)
            self.beta = self.beta_init
        else:
            v_sig = std_curr / self.sigma_0
            v_ent = h_curr / (self.h_0 if self.h_0 > 0 else 1.0)
            # Normalize omega_t to [0, 1]
            omega_t = float(np.clip(np.sqrt(max(0.0, v_sig * v_ent)), 0.0, 1.0))

            if omega_t >= self.v_crit:
                # Active healthy descent: scale beta smoothly from beta_init to beta_max as diversity drops
                self.beta = self.beta_init + (self.beta_max - self.beta_init) * (1.0 - omega_t)
            else:
                # Critical brake: softly decay back to beta_min
                self.beta = self.beta_min + (self.beta - self.beta_min) * np.exp(-(self.v_crit - omega_t) / self.tau)

            self.beta = float(np.clip(self.beta, self.beta_min, self.beta_max))

        self._record(statistics)
        return float(self.beta)


class EffectiveSampleSizeBetaController(BaseAdaptiveBetaController):
    """
    Strategy 3: Effective Sample Size Targeter (ESS-PID) - Refined for Small N.
    
    Controls model estimation sample size by inverting the Boltzmann ESS curve.
    Refinements for N=10n:
    - Absolute sample floor ESS >= 100 (prevents finite-sample trap noise at small N).
    - Adaptive target: expands target ESS when best fitness stalls.
    """

    def __init__(
        self,
        decay_gen: float = 18.0,
        beta_min: float = 0.2,
        beta_max: float = 4.5,
    ):
        super().__init__(beta_min=beta_min, beta_max=beta_max, beta_init=1.4)
        self.decay_gen = float(decay_gen)
        self.best_so_far: Optional[float] = None
        self.stag_count = 0

    def update(
        self,
        generation: int,
        population: np.ndarray,
        fitness: np.ndarray,
        selected_pop: np.ndarray,
        selected_fitness: np.ndarray,
        statistics: Any = None,
        eda: Any = None,
    ) -> float:
        f = np.asarray(selected_fitness, dtype=float).ravel()
        n = len(f)
        if n == 0:
            self._record(statistics)
            return float(self.beta)

        pop_size, n_vars = population.shape
        ratio = pop_size / max(1, n_vars)

        cur_best = float(np.max(fitness)) if len(fitness) > 0 else 0.0
        if self.best_so_far is None or cur_best > self.best_so_far + 1e-6:
            self.best_so_far = cur_best
            self.stag_count = 0
        else:
            self.stag_count += 1

        # Operating band: for N=10n, keep ESS higher [0.35, 0.60] to prevent model drift
        if ratio <= 15:
            eta_early, eta_late = 0.60, 0.35
            min_absolute_ess = min(float(n), max(60.0, 0.35 * n))
        else:
            eta_early, eta_late = 0.45, 0.15
            min_absolute_ess = min(float(n), max(100.0, 0.15 * n))

        eta_t = eta_late + (eta_early - eta_late) * np.exp(-float(generation) / self.decay_gen)
        target_ess = float(np.clip(eta_t, 1e-3, 1.0)) * n

        # If stagnant, expand ESS target to broaden sampling
        if self.stag_count >= 2:
            target_ess = min(float(n), target_ess * (1.0 + 0.12 * min(5, self.stag_count)))

        target_ess = max(min_absolute_ess, target_ess)

        std = float(np.std(f))
        if std <= 1e-12:
            self.beta = self.beta_min
            self._record(statistics)
            return float(self.beta)

        z = (f - np.mean(f)) / std

        def ess_at(b: float) -> float:
            lp = b * z
            lp -= np.max(lp)
            w = np.exp(lp)
            s = np.sum(w)
            if s <= 0:
                return float(n)
            w /= s
            s2 = float(np.sum(w * w))
            return (1.0 / s2) if s2 > 0 else float(n)

        if ess_at(self.beta_max) >= target_ess:
            self.beta = self.beta_max
        else:
            lo, hi = 0.0, self.beta_max
            for _ in range(25):
                mid = 0.5 * (lo + hi)
                if ess_at(mid) > target_ess:
                    lo = mid
                else:
                    hi = mid
            self.beta = float(0.5 * (lo + hi))

        self.beta = float(np.clip(self.beta, self.beta_min, self.beta_max))
        self._record(statistics)
        return float(self.beta)


class DualCoAdaptationBetaController(BaseAdaptiveBetaController):
    """
    Strategy 4: Dual Co-Adaptation of Selection Pressure and Hybrid Partial Sampling (beta-rho).
    
    Refinements for N=10n:
    - Conservative beta range [1.0, 1.8] to prevent finite-sample drift.
    - Aggressive hybrid perturbation boost (rho -> 0.75) upon stagnation to scramble trap attractors.
    """

    def __init__(
        self,
        beta_init: float = 1.4,
        beta_min: float = 1.0,
        beta_max: float = 2.0,
        rho_init: float = 0.5,
        rho_min: float = 0.30,
        rho_max: float = 0.75,
        delta_beta: float = 0.12,
        delta_rho: float = 0.05,
        h_min: float = 0.20,
        stag_patience: int = 2,
    ):
        super().__init__(beta_min=beta_min, beta_max=beta_max, beta_init=beta_init)
        self.rho_min = float(rho_min)
        self.rho_max = float(rho_max)
        self.rho = float(rho_init)
        self.delta_beta = float(delta_beta)
        self.delta_rho = float(delta_rho)
        self.h_min = float(h_min)
        self.stag_patience = int(stag_patience)
        self.best_so_far: Optional[float] = None
        self.stag_count = 0

    def update(
        self,
        generation: int,
        population: np.ndarray,
        fitness: np.ndarray,
        selected_pop: np.ndarray,
        selected_fitness: np.ndarray,
        statistics: Any = None,
        eda: Any = None,
    ) -> float:
        pop_size, n_vars = population.shape
        ratio = pop_size / max(1, n_vars)

        cur_best = float(np.max(fitness)) if len(fitness) > 0 else 0.0
        if self.best_so_far is None or cur_best > self.best_so_far + 1e-6:
            self.best_so_far = cur_best
            self.stag_count = 0
        else:
            self.stag_count += 1

        # Population bit entropy in [0, 1]
        p1 = np.clip(np.mean(population, axis=0), 1e-12, 1.0 - 1e-12)
        p0 = 1.0 - p1
        h_mean = float(np.mean(-(p1 * np.log2(p1) + p0 * np.log2(p0))))

        effective_beta_max = 1.8 if ratio <= 15 else self.beta_max

        if self.stag_count == 0 and h_mean > self.h_min:
            # Steady progress: sharpen exploitation (increase full-model sampling fraction rho)
            self.beta = min(effective_beta_max, self.beta + self.delta_beta)
            self.rho = min(self.rho_max, self.rho + self.delta_rho)
        elif self.stag_count >= self.stag_patience or h_mean <= self.h_min:
            # Stagnation: relax pressure and expand partial clique scrambling (decrease rho -> more hybrid recombination)
            self.beta = max(self.beta_min, self.beta - 1.5 * self.delta_beta)
            self.rho = max(self.rho_min, self.rho - 2.0 * self.delta_rho)

        if eda is not None and hasattr(eda, "components") and hasattr(eda.components, "sampling"):
            sampler = eda.components.sampling
            if hasattr(sampler, "rho"):
                sampler.rho = float(self.rho)

        self._record(statistics)
        if statistics is not None and hasattr(statistics, "custom"):
            if "rho_history" not in statistics.custom:
                statistics.custom["rho_history"] = []
            statistics.custom["rho_history"].append(float(self.rho))

        return float(self.beta)


class RTREnsembleBetaController(BaseAdaptiveBetaController):
    """
    Strategy 5: Niched RTR Acceptance Feedback Controller - Refined for Small N.
    
    Variants:
    - "local" (Variant A): Scaffold-specific RTR acceptance feedback (n_imp_i / n_samp_i)
      controls beta_i. RTR window remains standard w = max(2, pop_size // 20).
    - "global" (Variant B): Ensemble-wide RTR acceptance feedback (population replacement rate)
      controls beta, with active small-population niche protection (w = max(2, pop_size // 40)
      when N <= 15n).
    """

    def __init__(
        self,
        beta_init: float = 1.4,
        beta_min: float = 0.8,
        beta_max: float = 3.0,
        acc_low: float = 0.08,
        acc_high: float = 0.22,
        gamma_inc: float = 1.10,
        gamma_dec: float = 0.85,
        mode: str = "global",
        model_idx: int = 2,
        scale_window: bool = False,
    ):
        super().__init__(beta_min=beta_min, beta_max=beta_max, beta_init=beta_init)
        self.acc_low = float(acc_low)
        self.acc_high = float(acc_high)
        self.gamma_inc = float(gamma_inc)
        self.gamma_dec = float(gamma_dec)
        self.mode = str(mode).lower()
        self.model_idx = int(model_idx)
        self.scale_window = bool(scale_window)
        self.last_pop: Optional[np.ndarray] = None
        self.window_adjusted = False

    def update(
        self,
        generation: int,
        population: np.ndarray,
        fitness: np.ndarray,
        selected_pop: np.ndarray,
        selected_fitness: np.ndarray,
        statistics: Any = None,
        eda: Any = None,
    ) -> float:
        pop_size, n_vars = population.shape
        ratio = pop_size / max(1, n_vars)

        # Scale RTR window to protect fragile niches at small N (Variant B)
        if self.scale_window and not self.window_adjusted and ratio <= 15:
            if eda is not None and hasattr(eda, "components") and hasattr(eda.components, "replacement"):
                repl = eda.components.replacement
                inner = getattr(repl, "inner", repl)
                if hasattr(inner, "window_size"):
                    inner.window_size = max(2, pop_size // 40)
                    self.window_adjusted = True

        effective_beta_max = 1.9 if ratio <= 15 else self.beta_max
        acc_rate: Optional[float] = None

        if self.mode == "local":
            bridge = None
            if eda is not None and hasattr(eda, "components"):
                repl = getattr(eda.components, "replacement", None)
                if repl is not None:
                    bridge = getattr(repl, "bridge", None)
                if bridge is None:
                    lrn = getattr(eda.components, "learning", None)
                    if lrn is not None:
                        bridge = getattr(lrn, "bridge", None)

            if bridge is not None and hasattr(bridge, "trace") and len(bridge.trace) > 0:
                rec = bridge.trace[-1]
                n_samp = rec.get("n_sampled_gen", [0, 0, 0])
                n_imp = rec.get("n_improved_gen", [0, 0, 0])
                if self.model_idx < len(n_samp) and n_samp[self.model_idx] > 0:
                    acc_rate = float(n_imp[self.model_idx] / n_samp[self.model_idx])

        # If mode == "global" or local bridge unavailable, use population replacement rate
        if acc_rate is None and self.last_pop is not None and len(self.last_pop) == len(population):
            n_changed = int(np.sum(np.any(population != self.last_pop, axis=1)))
            acc_rate = float(n_changed / max(1, len(population)))

        if acc_rate is not None:
            if acc_rate < self.acc_low:
                self.beta = max(self.beta_min, self.beta * self.gamma_dec)
            elif acc_rate > self.acc_high:
                self.beta = min(effective_beta_max, self.beta * self.gamma_inc)

            if statistics is not None and hasattr(statistics, "custom"):
                key = f"rtr_acc_{self.mode}"
                if key not in statistics.custom:
                    statistics.custom[key] = []
                statistics.custom[key].append(acc_rate)
                if "rtr_acc_history" not in statistics.custom:
                    statistics.custom["rtr_acc_history"] = []
                statistics.custom["rtr_acc_history"].append(acc_rate)

        self.last_pop = population.copy()
        self._record(statistics)
        return float(self.beta)


CONTROLLER_REGISTRY = {
    "fps": FitnessProgressBetaController,
    "vfs": VarianceFeedbackBetaController,
    "ess": EffectiveSampleSizeBetaController,
    "dual": DualCoAdaptationBetaController,
    "rtr": lambda **kw: RTREnsembleBetaController(mode="global", scale_window=False, **kw),
    "rtr_global": lambda **kw: RTREnsembleBetaController(mode="global", scale_window=False, **kw),
    "rtr_window": lambda **kw: RTREnsembleBetaController(mode="global", scale_window=True, **kw),
    "rtr_local": lambda **kw: RTREnsembleBetaController(mode="local", scale_window=False, **kw),
}


def build_adaptive_beta_controller(name: str, **kwargs) -> BaseAdaptiveBetaController:
    """Factory creating an adaptive beta controller instance by name."""
    key = str(name).lower()
    if key not in CONTROLLER_REGISTRY:
        raise ValueError(f"Unknown adaptive beta controller '{name}'. Choose from: {list(CONTROLLER_REGISTRY.keys())}")
    return CONTROLLER_REGISTRY[key](**kwargs)
