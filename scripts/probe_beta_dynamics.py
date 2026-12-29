#!/usr/bin/env python3
"""
Preliminary experiment to evaluate the relationship between the current population
state (mean fitness, variance, entropy) and the effect of different beta values
on the newly sampled population.

Evaluates isolated single-generation transitions across:
- Functions: f2 (LeadingOnes) and f24 (ConcatenatedTrap)
- Stages: Early (g=0 random), Intermediate (g=10), Late (g=30)
- Dimensions: n=64 with N=640 (10n) and N=3200 (50n)
- Betas: [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
- Samplers: Full sampling and Hybrid sampling (rho=0.5)
"""
import json
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import ioh

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from pateda.algorithms.jts import build_jts
from pateda.selection.weighting import compute_selection_probabilities, effective_sample_size_from_p
from pateda.learning.tri_model import LearnTriModel
from pateda.sampling.tri_model import SampleTriModel, TriModelBridge
from pateda.replacement.niching import RestrictedTournamentReplacement

ARTIFACT_DIR = "/home/roberto/.gemini/antigravity-cli/brain/2e7509cf-352b-45db-a24b-6b3432c81eeb"
OUT_DIR = os.path.join(_ROOT, "results", "beta_control_study")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)


def compute_population_entropy(pop: np.ndarray) -> float:
    """Mean bitwise Shannon entropy across all n variables in [0, 1]."""
    p1 = np.clip(np.mean(pop, axis=0), 1e-12, 1.0 - 1e-12)
    p0 = 1.0 - p1
    h = - (p1 * np.log2(p1) + p0 * np.log2(p0))
    return float(np.mean(h))


def obtain_population_at_stage(fid: int, dim: int, pop_size: int, target_gen: int, seed: int = 42):
    """Run an EDA up to target_gen to obtain a realistic population snapshot."""
    problem = ioh.get_problem(fid, dimension=dim, instance=1, problem_class=ioh.ProblemClass.PBO)
    fn = lambda x: float(problem(np.asarray(x, dtype=int)))

    if target_gen == 0:
        rng = np.random.default_rng(seed)
        pop = rng.integers(0, 2, size=(pop_size, dim))
        fit = np.array([fn(ind) for ind in pop])
        return pop, fit, problem

    # Run for target_gen generations
    tag = "jts-L.tri_model-A.0.01-S.full-M.none-R.rts-W.boltz1.5-SEL.1"
    cap_evals = (target_gen + 1) * pop_size
    eda = build_jts(tag, n_vars=dim, fitness_func=fn, pop_size=pop_size,
                    cap_evals=cap_evals, seed=seed)
    eda.run(verbose=False)
    pop = eda._eda.population.copy()
    fit = np.ravel(eda._eda.fitness).copy()
    return pop, fit, problem


def evaluate_betas_on_population(pop: np.ndarray, fit: np.ndarray, problem,
                                 betas: list[float], sampler_mode: str = "full",
                                 n_reps: int = 5, seed: int = 123):
    """
    Given a fixed population (pop, fit), evaluate the effect of learning with
    different beta values on the newly generated offspring.
    """
    fn = lambda x: float(problem(np.asarray(x, dtype=int)))
    pop_size, n_vars = pop.shape
    card = np.full(n_vars, 2)
    s_old = np.ravel(fit)
    f_mean_old = float(np.mean(s_old))
    f_std_old = float(np.std(s_old))
    f_max_old = float(np.max(s_old))
    h_old = compute_population_entropy(pop)
    k_half = max(1, pop_size // 2)
    thresh_old = float(np.mean(np.sort(s_old)[-k_half:]))

    rtr = RestrictedTournamentReplacement(window_size=max(2, pop_size // 20))

    results_by_beta = []

    for beta in betas:
        # 1. Compute Boltzmann weights on full population (SEL.1)
        w = compute_selection_probabilities(s_old, mode="boltzmann", beta=beta)
        ess = effective_sample_size_from_p(w)
        ess_frac = ess / pop_size if pop_size > 0 else 1.0

        # Run multiple sampling repetitions to get robust statistics
        rep_f_mean = []
        rep_f_max = []
        rep_f_std = []
        rep_entropy = []
        rep_p_beat_mean = []
        rep_p_beat_thresh = []
        rep_rtr_accepted = []

        for r in range(n_reps):
            rng = np.random.default_rng(seed + int(beta * 100) + r * 1000)
            bridge = TriModelBridge()
            learner = LearnTriModel(k=8, alpha=1.0, bridge=bridge)

            # Fit TriModel with weights w
            lp_dict = {"p": w} if w is not None else {}
            tri_m = learner.learn(0, n_vars, card, pop, s_old, **lp_dict)

            # Sample new population
            sampler = SampleTriModel(pop_size, bridge=bridge, split_rule="uniform",
                                     mode=sampler_mode, rho=0.5 if sampler_mode == "hyb" else 0.0)
            new_pop = sampler.sample(n_vars, tri_m, card, aux_pop=pop, aux_fitness=s_old, rng=rng)

            # Evaluate new population
            new_fit = np.array([fn(ind) for ind in new_pop])
            f_mean_new = float(np.mean(new_fit))
            f_max_new = float(np.max(new_fit))
            f_std_new = float(np.std(new_fit))
            h_new = compute_population_entropy(new_pop)

            p_beat_mean = float(np.mean(new_fit > f_mean_old))
            p_beat_thresh = float(np.mean(new_fit > thresh_old))

            # RTR acceptance
            next_pop, next_fit = rtr.replace(pop, s_old, new_pop, new_fit, rng=rng)
            n_acc = int(np.sum((next_pop != pop).any(axis=1)))
            rtr_acc_rate = float(n_acc / pop_size)

            rep_f_mean.append(f_mean_new)
            rep_f_max.append(f_max_new)
            rep_f_std.append(f_std_new)
            rep_entropy.append(h_new)
            rep_p_beat_mean.append(p_beat_mean)
            rep_p_beat_thresh.append(p_beat_thresh)
            rep_rtr_accepted.append(rtr_acc_rate)

        results_by_beta.append({
            "beta": beta,
            "ess_frac": ess_frac,
            "f_mean_new": float(np.mean(rep_f_mean)),
            "f_max_new": float(np.mean(rep_f_max)),
            "f_std_new": float(np.mean(rep_f_std)),
            "response": float(np.mean(rep_f_mean)) - f_mean_old,
            "entropy_new": float(np.mean(rep_entropy)),
            "entropy_loss": h_old - float(np.mean(rep_entropy)),
            "p_beat_mean": float(np.mean(rep_p_beat_mean)),
            "p_beat_thresh": float(np.mean(rep_p_beat_thresh)),
            "rtr_acc_rate": float(np.mean(rep_rtr_accepted)),
        })

    return {
        "f_mean_old": f_mean_old,
        "f_std_old": f_std_old,
        "f_max_old": f_max_old,
        "h_old": h_old,
        "thresh_old": thresh_old,
        "betas_data": results_by_beta
    }


def run_full_probe():
    betas = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    stages = [
        ("Early (g=0)", 0),
        ("Intermediate (g=10)", 10),
        ("Late (g=30)", 30),
    ]
    fids = [
        (2, "LeadingOnes (f2)"),
        (24, "ConcatenatedTrap (f24)")
    ]
    pop_configs = [
        (64, 640, "n64_N10n"),
        (64, 3200, "n64_N50n"),
    ]

    all_data = {}

    for dim, pop_size, p_label in pop_configs:
        all_data[p_label] = {}
        for fid, f_name in fids:
            all_data[p_label][fid] = {}
            for stage_name, target_gen in stages:
                print(f"\n--> Probing {f_name}, {p_label}, {stage_name}...", flush=True)
                pop, fit, problem = obtain_population_at_stage(fid, dim, pop_size, target_gen, seed=42)

                # Test Full and Hybrid
                res_full = evaluate_betas_on_population(pop, fit, problem, betas, sampler_mode="full")
                res_hyb = evaluate_betas_on_population(pop, fit, problem, betas, sampler_mode="hyb")

                all_data[p_label][fid][stage_name] = {
                    "full": res_full,
                    "hyb": res_hyb
                }
                print(f"    Done. Pop mean={res_full['f_mean_old']:.2f}, std={res_full['f_std_old']:.2f}, "
                      f"entropy={res_full['h_old']:.3f}")

    # Save raw json
    with open(os.path.join(OUT_DIR, "probe_beta_dynamics.json"), "w") as fh:
        json.dump(all_data, fh, indent=2)

    return all_data, betas


def plot_probe_results(all_data, betas):
    """Generate diagnostic multi-panel figures for the report and user."""
    # Plot 1: Response to Selection vs Beta for f2 and f24 across stages
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)

    fids = [(2, "LeadingOnes (f2)"), (24, "ConcatenatedTrap (f24)")]
    p_labels = [("n64_N10n", "N=10n (640)"), ("n64_N50n", "N=50n (3200)")]

    colors = {"Early (g=0)": "#1f77b4", "Intermediate (g=10)": "#2ca02c", "Late (g=30)": "#d62728"}

    for row_idx, (fid, f_name) in enumerate(fids):
        for col_idx, (p_key, p_name) in enumerate(p_labels):
            ax = axes[row_idx, col_idx]
            d_stages = all_data[p_key][fid]

            for s_name, res_s in d_stages.items():
                c = colors[s_name]
                # Full sampling solid, Hybrid dashed
                b_full = [x["beta"] for x in res_s["full"]["betas_data"]]
                resp_full = [x["response"] for x in res_s["full"]["betas_data"]]
                resp_hyb = [x["response"] for x in res_s["hyb"]["betas_data"]]

                ax.plot(b_full, resp_full, marker="o", color=c, label=f"{s_name} (Full)", linewidth=2.0)
                ax.plot(b_full, resp_hyb, marker="s", linestyle="--", color=c, alpha=0.7,
                        label=f"{s_name} (Hyb)", linewidth=1.8)

            ax.axhline(0, color="gray", linestyle=":", alpha=0.5)
            ax.set_title(f"{f_name} - {p_name}", fontsize=12, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel("Response to Selection: R = Mean(f_new) - Mean(f_old)", fontsize=10)
            if row_idx == 1:
                ax.set_xlabel("Inverse Temperature Beta", fontsize=11)
            ax.grid(True, alpha=0.3)
            if row_idx == 0 and col_idx == 0:
                ax.legend(fontsize=8, loc="best")

    plt.suptitle("Single-Generation Response to Selection R(Beta) Across Search Stages",
                 fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    plot_path = os.path.join(ARTIFACT_DIR, "beta_probe_response.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {plot_path}")

    # Plot 2: Diversity (Bit Entropy) and RTR Acceptance Rate vs Beta
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)

    for col_idx, (p_key, p_name) in enumerate(p_labels):
        # Top row: Entropy on f24
        ax_top = axes[0, col_idx]
        d_stages = all_data[p_key][24]
        for s_name, res_s in d_stages.items():
            c = colors[s_name]
            b_full = [x["beta"] for x in res_s["full"]["betas_data"]]
            ent_full = [x["entropy_new"] for x in res_s["full"]["betas_data"]]
            ent_hyb = [x["entropy_new"] for x in res_s["hyb"]["betas_data"]]
            ax_top.plot(b_full, ent_full, marker="o", color=c, label=f"{s_name} (Full)", linewidth=2.0)
            ax_top.plot(b_full, ent_hyb, marker="s", linestyle="--", color=c, alpha=0.7,
                        label=f"{s_name} (Hyb)", linewidth=1.8)
        ax_top.set_title(f"ConcatenatedTrap (f24) Entropy - {p_name}", fontsize=12, fontweight="bold")
        if col_idx == 0:
            ax_top.set_ylabel("Offspring Bit Entropy H(Beta)", fontsize=10)
        ax_top.grid(True, alpha=0.3)
        if col_idx == 0:
            ax_top.legend(fontsize=8)

        # Bottom row: RTR Acceptance on f24
        ax_bot = axes[1, col_idx]
        for s_name, res_s in d_stages.items():
            c = colors[s_name]
            b_full = [x["beta"] for x in res_s["full"]["betas_data"]]
            acc_full = [x["rtr_acc_rate"] * 100.0 for x in res_s["full"]["betas_data"]]
            acc_hyb = [x["rtr_acc_rate"] * 100.0 for x in res_s["hyb"]["betas_data"]]
            ax_bot.plot(b_full, acc_full, marker="o", color=c, label=f"{s_name} (Full)", linewidth=2.0)
            ax_bot.plot(b_full, acc_hyb, marker="s", linestyle="--", color=c, alpha=0.7,
                        label=f"{s_name} (Hyb)", linewidth=1.8)
        ax_bot.set_title(f"ConcatenatedTrap (f24) RTR Acceptance - {p_name}", fontsize=12, fontweight="bold")
        if col_idx == 0:
            ax_bot.set_ylabel("RTR Offspring Accepted (%)", fontsize=10)
        ax_bot.set_xlabel("Inverse Temperature Beta", fontsize=11)
        ax_bot.grid(True, alpha=0.3)

    plt.suptitle("Offspring Diversity and RTR Acceptance Rate vs Beta on f24",
                 fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    plot_path_div = os.path.join(ARTIFACT_DIR, "beta_probe_diversity_rtr.png")
    plt.savefig(plot_path_div, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {plot_path_div}")


def main():
    print("=== Launching Isolated Single-Generation Beta Probe ===")
    t0 = time.time()
    all_data, betas = run_full_probe()
    plot_probe_results(all_data, betas)
    print(f"=== Beta Probe Complete in {time.time()-t0:.2f}s ===")


if __name__ == "__main__":
    main()
