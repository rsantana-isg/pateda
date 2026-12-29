"""
Diagnostic script to analyze the dynamics of block probabilities (0,0,0,0,0) vs (1,1,1,1,1)
on Trap5 (n=80) across 200 generations for jt_scaffold_direct and jt_lfda.
"""

import sys
import os
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts.p3_benchmark_problems import get_p3_problem
from pateda.algorithms.discrete import JT_scaffold_direct, JT_LFDA
from pateda.core.components import StatisticsMethod


class Trap5BlockTracker(StatisticsMethod):
    def __init__(self, n_vars=80, block_size=5):
        self.n_vars = n_vars
        self.block_size = block_size
        self.n_blocks = n_vars // block_size
        self.records = []

    def collect(self, generation, population, fitness, model=None, **params):
        pop = np.asarray(population, dtype=int)
        fit = np.asarray(fitness, dtype=float).ravel()

        f_1s = []
        f_0s = []
        mean_ones = []
        for b in range(self.n_blocks):
            blk = pop[:, b * self.block_size : (b + 1) * self.block_size]
            sum_b = np.sum(blk, axis=1)
            f_1s.append(float(np.mean(sum_b == self.block_size)))
            f_0s.append(float(np.mean(sum_b == 0)))
            mean_ones.append(float(np.mean(sum_b)))

        # Structure analysis if model is present
        struct_info = {}
        if model is not None and hasattr(model, "parameters") and model.parameters is not None:
            cpds = model.parameters
            clique_sizes = []
            cross_block_cliques = 0
            full_block_cliques = 0
            block_vars_in_same_clique = 0

            for v in range(self.n_vars):
                info = cpds.get(v, {}) if isinstance(cpds, dict) else cpds[v]
                parents = list(info.get("parents", [])) if isinstance(info, dict) else []
                cv = parents + [v]
                clique_sizes.append(len(cv))

                # Blocks touched by cv
                blocks = set(var // self.block_size for var in cv)
                if len(blocks) > 1:
                    cross_block_cliques += 1

                # Check if this clique contains all 5 vars of any block
                for b in range(self.n_blocks):
                    b_vars = set(range(b * self.block_size, (b + 1) * self.block_size))
                    if b_vars.issubset(set(cv)):
                        full_block_cliques += 1
                        break

            struct_info = {
                "avg_clique_size": float(np.mean(clique_sizes)),
                "max_clique_size": int(np.max(clique_sizes)),
                "cross_block_cliques": cross_block_cliques,
                "full_block_cliques": full_block_cliques,
            }

        rec = {
            "gen": generation,
            "best_fit": float(np.max(fit)),
            "mean_fit": float(np.mean(fit)),
            "opt_blocks": int(np.sum(np.array(f_1s) > 0.8)),
            "decep_blocks": int(np.sum(np.array(f_0s) > 0.8)),
            "f_1s": f_1s,
            "f_0s": f_0s,
            "mean_ones": mean_ones,
            "struct": struct_info,
        }
        self.records.append(rec)

        if generation in (0, 1, 5, 10, 20, 50, 100, 150, 200):
            s_msg = ""
            if struct_info:
                s_msg = (f" | AvgClique: {struct_info['avg_clique_size']:.1f} "
                         f"| CrossBlk: {struct_info['cross_block_cliques']}/{self.n_vars} "
                         f"| FullBlk: {struct_info['full_block_cliques']}/{self.n_vars}")
            print(f"Gen {generation:3d} | Best: {rec['best_fit']:.4f} | Mean: {rec['mean_fit']:.4f} | "
                  f"OptBlk: {rec['opt_blocks']:2d}/16 | DecepBlk: {rec['decep_blocks']:2d}/16{s_msg}")

        return rec


def run_experiment(algo_name, algo_cls, seed=101):
    n_vars = 80
    pop_size = 500
    n_gen = 200
    k = 8

    prob = get_p3_problem("Trap5", n_vars, seed=seed)
    evaluator = prob.eval_fn

    print(f"\n==================================================")
    print(f"Starting {algo_name} on Trap5 (n={n_vars}, N={pop_size}, seed={seed})")
    print(f"==================================================")

    eda = algo_cls(
        n_vars=n_vars,
        cardinality=2,
        fitness_func=evaluator,
        pop_size=pop_size,
        n_gen=n_gen,
        k=k,
        max_parents=k,
        random_seed=seed,
        replacement="parent_offspring",
        selection_weighting="proportional",
        partial_sampling=1,
        clique_selection="inverse_entropy",
        forbid_current=True,
        mpc=True,
    )

    tracker = Trap5BlockTracker(n_vars=n_vars, block_size=5)
    eda._eda.components.statistics = tracker

    stats, best = eda.run(verbose=False)
    best_fit_val = best[1] if isinstance(best, tuple) else getattr(eda._eda, "best_fitness", 0.0)
    print(f"--> Finished {algo_name}: Best Fitness = {best_fit_val} (Evaluations = {eda._eda.n_evaluations})")
    return tracker.records


if __name__ == "__main__":
    rec_scaffold = run_experiment("jt_scaffold_direct", JT_scaffold_direct, seed=101)
    rec_lfda = run_experiment("jt_lfda", JT_LFDA, seed=101)
