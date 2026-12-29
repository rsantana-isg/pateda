#!/usr/bin/env python3
"""
Run local experiments on f2 (LeadingOnes) and f24 (ConcatenatedTrap) with TriModel
for n=64 across 5 runs, recording allocation proportions across generations.
Supports parallel execution across seeds and configurable population multiplier (10n or 50n).
"""
import concurrent.futures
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

ARTIFACT_DIR = "/home/roberto/.gemini/antigravity-cli/brain/2e7509cf-352b-45db-a24b-6b3432c81eeb"
OUT_DIR = os.path.join(_ROOT, "results", "local_tri_study")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)


def make_fitness(problem):
    def fitness(x):
        return float(problem(np.asarray(x, dtype=int)))
    return fitness


def _run_single_job(args):
    fid, split, seed, dim, pop_size, cap_evals = args
    problem_name = "LeadingOnes" if fid == 2 else "ConcatenatedTrap"
    problem = ioh.get_problem(fid, dimension=dim, instance=1, problem_class=ioh.ProblemClass.PBO)
    fn = make_fitness(problem)
    tag = f"jts-L.tri_model-A.0.01-S.full-M.none-R.rts-W.prop-SPLIT.{split}"
    t0 = time.time()
    eda = build_jts(tag, n_vars=dim, fitness_func=fn, pop_size=pop_size,
                    cap_evals=cap_evals, seed=seed)
    stats, _ = eda.run(verbose=False)
    elapsed = time.time() - t0

    gens = []
    prop_u, prop_t, prop_s = [], [], []
    best_f, mean_f = [], []
    thresholds = []
    n_imp_list = []

    for rec in eda.bridge.trace:
        g = rec["gen"]
        n_samp = rec["n_sampled_gen"]
        tot = sum(n_samp)
        if tot > 0:
            gens.append(g)
            prop_u.append(n_samp[0] / tot)
            prop_t.append(n_samp[1] / tot)
            prop_s.append(n_samp[2] / tot)
            best_f.append(rec["best"])
            mean_f.append(rec["mean"])
            thresholds.append(rec.get("threshold", 0.0))
            n_imp_list.append(rec.get("n_improved_gen", [0, 0, 0]))

    res = {
        "fid": fid,
        "split": split,
        "seed": seed,
        "elapsed": elapsed,
        "evals": problem.state.evaluations,
        "best_final": problem.state.current_best.y,
        "gens": gens,
        "prop_u": prop_u,
        "prop_t": prop_t,
        "prop_s": prop_s,
        "best_f": best_f,
        "mean_f": mean_f,
        "thresholds": thresholds,
        "n_imp": n_imp_list,
    }
    print(f"  [{problem_name} | {split:17s} | seed {seed:2d}] best={res['best_final']:10.4f}, "
          f"gens={len(gens):3d}, time={elapsed:6.2f}s", flush=True)
    return res


def run_all_experiments_parallel(fids=(2, 24), dim=64, pop_mult=50, n_runs=5,
                                splits=("worst_improvement", "correlation", "uniform"),
                                max_workers=10):
    pop_size = pop_mult * dim
    cap_evals = 101 * pop_size

    print(f"=== Starting Experiments: n={dim}, pop={pop_size} ({pop_mult}n), "
          f"evals={cap_evals}, {n_runs} runs, workers={max_workers} ===")

    jobs = []
    for fid in fids:
        for split in splits:
            for seed in range(1, n_runs + 1):
                jobs.append((fid, split, seed, dim, pop_size, cap_evals))

    results = {fid: {split: [] for split in splits} for fid in fids}

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_run_single_job, job) for job in jobs]
        for fut in concurrent.futures.as_completed(futures):
            res = fut.result()
            results[res["fid"]][res["split"]].append(res)

    # Sort runs by seed
    for fid in fids:
        for split in splits:
            results[fid][split].sort(key=lambda r: r["seed"])

    return results, pop_size, pop_mult


def analyze_and_plot(all_results, pop_size, pop_mult):
    fids = [2, 24]
    names = {2: "LeadingOnes (f2)", 24: "ConcatenatedTrap (f24)"}

    tables = {}

    for fid in fids:
        res = all_results[fid]
        tables[fid] = {}

        for split in ("worst_improvement", "correlation"):
            runs = res[split]
            max_g = max(len(r["gens"]) for r in runs)
            p_u_mat = np.full((len(runs), max_g), np.nan)
            p_t_mat = np.full((len(runs), max_g), np.nan)
            p_s_mat = np.full((len(runs), max_g), np.nan)
            best_mat = np.full((len(runs), max_g), np.nan)

            for i, r in enumerate(runs):
                L = len(r["gens"])
                p_u_mat[i, :L] = r["prop_u"]
                p_t_mat[i, :L] = r["prop_t"]
                p_s_mat[i, :L] = r["prop_s"]
                best_mat[i, :L] = r["best_f"]

            mean_pu = np.nanmean(p_u_mat, axis=0)
            mean_pt = np.nanmean(p_t_mat, axis=0)
            mean_ps = np.nanmean(p_s_mat, axis=0)
            mean_best = np.nanmean(best_mat, axis=0)

            tables[fid][split] = {
                "gens": list(range(max_g)),
                "p_u": mean_pu.tolist(),
                "p_t": mean_pt.tolist(),
                "p_s": mean_ps.tolist(),
                "best": mean_best.tolist(),
            }

        # Plot proportions for this fid
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)

        for ax_idx, split in enumerate(["worst_improvement", "correlation"]):
            ax = axes[ax_idx]
            d = tables[fid][split]
            gens = np.array(d["gens"])
            pu = np.array(d["p_u"]) * 100.0
            pt = np.array(d["p_t"]) * 100.0
            ps = np.array(d["p_s"]) * 100.0

            ax.plot(gens, pu, label="Univariate", color="#1f77b4", linewidth=2.5)
            ax.plot(gens, pt, label="Connected Tree", color="#2ca02c", linewidth=2.5, linestyle="--")
            ax.plot(gens, ps, label="JT Scaffold (k=8)", color="#d62728", linewidth=2.5, linestyle="-.")
            ax.axhline(33.33, color="gray", linestyle=":", alpha=0.7, label="Equal Split (33.3%)")

            title_split = "Mean-Best Improvement Rate (Top 50%)" if split == "worst_improvement" else "Fitness-Probability Correlation"
            ax.set_title(f"{names[fid]} - {title_split}", fontsize=13, fontweight="bold")
            ax.set_xlabel("Generation", fontsize=11)
            if ax_idx == 0:
                ax.set_ylabel("Sampling Allocation (%)", fontsize=11)
            ax.set_ylim(-2, 102)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", framealpha=0.9)

        plt.suptitle(f"Tri-Model Ensemble: Model Allocation Dynamics on {names[fid]} (n=64, N={pop_size}={pop_mult}n, 5 runs)",
                     fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()

        # Save both versioned and primary
        plot_path_ver = os.path.join(ARTIFACT_DIR, f"tri_model_proportions_f{fid}_N{pop_mult}n.png")
        plot_path_main = os.path.join(ARTIFACT_DIR, f"tri_model_proportions_f{fid}.png")
        plt.savefig(plot_path_ver, dpi=300, bbox_inches="tight")
        plt.savefig(plot_path_main, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved plots: {plot_path_ver} and {plot_path_main}")

    # Plot Best Fitness Trajectories comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax_idx, fid in enumerate([2, 24]):
        ax = axes[ax_idx]
        res = all_results[fid]
        for split, color, ls in [("worst_improvement", "#d62728", "-"),
                                 ("correlation", "#1f77b4", "--"),
                                 ("uniform", "#2ca02c", ":")]:
            runs = res[split]
            max_g = max(len(r["gens"]) for r in runs)
            best_mat = np.full((len(runs), max_g), np.nan)
            for i, r in enumerate(runs):
                L = len(r["gens"])
                best_mat[i, :L] = r["best_f"]
            mean_b = np.nanmean(best_mat, axis=0)
            ax.plot(range(max_g), mean_b, label=f"SPLIT.{split}", color=color, linestyle=ls, linewidth=2.2)

        ax.set_title(f"{names[fid]} - Best Fitness Trajectory (N={pop_size}={pop_mult}n)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Generation", fontsize=11)
        ax.set_ylabel("Best Fitness", fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right" if fid == 2 else "upper left")

    plt.tight_layout()
    fitness_plot_ver = os.path.join(ARTIFACT_DIR, f"tri_model_fitness_comparison_N{pop_mult}n.png")
    fitness_plot_main = os.path.join(ARTIFACT_DIR, "tri_model_fitness_comparison.png")
    plt.savefig(fitness_plot_ver, dpi=300, bbox_inches="tight")
    plt.savefig(fitness_plot_main, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved fitness plots: {fitness_plot_ver} and {fitness_plot_main}")

    # Save data summaries
    json_path_ver = os.path.join(OUT_DIR, f"tri_model_study_summary_N{pop_mult}n.json")
    json_path_main = os.path.join(OUT_DIR, "tri_model_study_summary.json")
    with open(json_path_ver, "w") as fh:
        json.dump(tables, fh, indent=2)
    with open(json_path_main, "w") as fh:
        json.dump(tables, fh, indent=2)

    return tables


def main():
    pop_mult = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("POP_MULT", "50"))
    workers = int(os.environ.get("WORKERS", min(10, os.cpu_count() or 4)))
    all_results, pop_size, pop_mult = run_all_experiments_parallel(
        fids=(2, 24), dim=64, pop_mult=pop_mult, n_runs=5, max_workers=workers
    )
    tables = analyze_and_plot(all_results, pop_size, pop_mult)
    print("\n================ EXPERIMENT COMPLETE ================\n")


if __name__ == "__main__":
    main()
