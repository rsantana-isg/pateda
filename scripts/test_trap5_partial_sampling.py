#!/usr/bin/env python3
import sys
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
for p in (_SRC, _ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from pateda.seeding.random_init import RandomInit
from pateda.seeding.online_univariate_init import OnlineUnivariateInit
from pateda.functions.discrete_binary.toy_functions.trap import trap_n
from pateda.algorithms.discrete import (
    JT_Scaffold_MPC_Diagnosed_AccumBP,
    JT_Scaffold_AccumNMI_GTest,
    JT_Scaffold_NMI_GTest,
)

def trap5(x):
    return float(trap_n(x, 5))

class Tracker:
    def __init__(self):
        self.evals = 0
        self.first_hit = None
    def __call__(self, x):
        self.evals += 1
        v = trap5(x)
        if self.first_hit is None and v >= 20.0 - 1e-6:
            self.first_hit = self.evals
        return v

def run_task(args):
    algo_name, s_name, seed, pop_size = args
    tracker = Tracker()
    seeder = RandomInit() if s_name == 'Baseline' else OnlineUnivariateInit(
        alpha=0.5 if '0.5' in s_name else 0.8, fitness_func=tracker
    )
    algo_cls = {
        'MPC-DiagBP': JT_Scaffold_MPC_Diagnosed_AccumBP,
        'AccNMI-G': JT_Scaffold_AccumNMI_GTest,
        'NMI-G': JT_Scaffold_NMI_GTest,
    }[algo_name]

    eda = algo_cls(
        n_vars=20,
        cardinality=2,
        fitness_func=tracker,
        pop_size=pop_size,
        n_gen=50,
        selection_ratio=0.5,
        partial_sampling=True,
        clique_selection='inv_entropy',
        forbid_current=True,
        seeding=seeder,
        random_seed=seed,
    )
    stats, _ = eda.run(verbose=False)
    return algo_name, s_name, seed, tracker.first_hit, tracker.evals

def main():
    pop_size = 1000  # 50n
    tasks = []
    for algo in ['MPC-DiagBP', 'AccNMI-G', 'NMI-G']:
        for s_name in ['Baseline', 'Online_UV_0.5', 'Online_UV_0.8']:
            for s in range(1, 11):
                tasks.append((algo, s_name, s, pop_size))

    with ProcessPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(run_task, tasks))

    from collections import defaultdict
    grouped = defaultdict(list)
    for algo, s_name, s, hit, evals in results:
        grouped[(algo, s_name)].append(hit)

    print(f'=== Trap5 n=20, Pop=50n ({pop_size}), Partial Sampling (inv_entropy), 10 Seeds ===')
    for (algo, s_name), hits in sorted(grouped.items()):
        succ = [h for h in hits if h is not None]
        rate = len(succ) / len(hits) * 100
        mean_h = f"{np.mean(succ):.1f}" if succ else "None"
        std_h = f"{np.std(succ):.1f}" if len(succ) > 1 else "0.0"
        print(f'{algo:11s} | {s_name:13s} | Success: {len(succ):2d}/10 ({rate:5.1f}%) | Mean Evals to Opt: {mean_h} (+/- {std_h})')

if __name__ == '__main__':
    main()
