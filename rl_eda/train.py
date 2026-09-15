"""Train + evaluate the PPO operator-control agent, using multiple CPUs.

Rollouts are collected from K parallel EDA environments (rl_eda.vecenv), and
evaluation is parallelised across instances (rl_eda.baselines.evaluate_parallel).

Phase 5 (single): train on one (function, dimension) with seed-randomised
episodes; the agent must beat random / UCB1 and match/beat the best fixed recipe.
Phase 6 (multi): domain-randomised training over the training function set;
evaluate generalisation on held-out (transfer) functions.

Usage:
  python3 rl_eda/train.py single FID DIM [steps] [budget] [pop] [reward] [K]
  python3 rl_eda/train.py multi  [steps] [budget] [pop] [reward] [K]
"""
import os
# One BLAS/OMP thread per process: with K parallel workers, multi-threaded numpy/
# torch would oversubscribe the cores and thrash (near-idle CPUs).  Must be set
# before numpy/torch are imported (below, via the rl_eda imports).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))

from rl_eda.actions import ActionMenu
from rl_eda.agent import PPO
from rl_eda.vecenv import VecEDAEnv
from rl_eda.env import EDAEnv
from rl_eda.baselines import evaluate_many, ppo_spec
from rl_eda.problems import DEFAULT_TRAIN_FIDS, DEFAULT_TEST_FIDS, valid_instances

N_ACT = len(ActionMenu())
WORKERS = int(os.environ.get("RL_WORKERS", "12"))


def _env_kwargs(fids, dims, pop, budget, reward, fixed_instance=None):
    return dict(menu=None, fids=list(fids), dims=list(dims), pop_size=pop,
                budget=budget, reward=reward, fixed_instance=fixed_instance)


def train_agent(fids, dims, steps, budget, pop, reward, k_workers, hidden, seed=0):
    ekw = _env_kwargs(fids, dims, pop, budget, reward)
    vec = VecEDAEnv(k_workers, ekw, seed=seed)
    # a throwaway env only to expose spaces to PPO
    probe = EDAEnv(**ekw)
    ppo = PPO(probe, hidden=hidden, lr=3e-4, ent_coef=0.02, seed=seed)
    try:
        ppo.train_vec(vec, total_steps=steps, iters_per_batch=max(budget, 32))
    finally:
        vec.close()
    return ppo


def eval_agent(ppo, fids, dims, budget, pop, reward, tag, seeds=6, workers=WORKERS):
    ekw = _env_kwargs(fids, dims, pop, budget, reward, fixed_instance=None)
    instances = valid_instances(fids, dims, range(seeds))   # skip invalid (fid,dim)
    menu_names = ActionMenu().names()
    # All policies (random, ucb1, every fixed recipe, PPO) in ONE pool.
    named = {"random": ("random", 0), "ucb1": ("ucb1", 1.0),
             "PPO(greedy)": ppo_spec(ppo)}
    for i in range(N_ACT):
        named[f"fixed:{menu_names[i]}"] = ("fixed", i)
    res = evaluate_many(ekw, named, instances, N_ACT, workers)

    fixed = {k: v for k, v in res.items() if k.startswith("fixed:")}
    best_k = max(fixed, key=lambda k: fixed[k]["norm_best"])
    rows = {"random": res["random"], "ucb1": res["ucb1"],
            "PPO(greedy)": res["PPO(greedy)"],
            f"best_fixed[{best_k[6:]}]": fixed[best_k]}
    print(f"\n--- {tag}: mean normalised best over {len(instances)} instances ---")
    for k, v in sorted(rows.items(), key=lambda kv: -kv[1]["norm_best"]):
        print(f"  {k:34s} norm_best={v['norm_best']:.3f}  aocc={v['aocc']:.3f}", flush=True)
    return rows


def run_single(fid, dim, steps, budget, pop, reward, k):
    print(f"=== Phase 5: PPO on f{fid} n={dim} (K={k} envs, budget={budget}, "
          f"pop={pop}, reward={reward}, steps={steps}) ===", flush=True)
    ppo = train_agent([fid], [dim], steps, budget, pop, reward, k, hidden=(64, 64))
    eval_agent(ppo, [fid], [dim], budget, pop, reward, f"f{fid} n={dim}", seeds=10)
    return ppo


def run_multi(steps, budget, pop, reward, k, dims=(16, 64, 100)):
    print(f"=== Phase 6: multi-instance PPO (train fids={DEFAULT_TRAIN_FIDS}, "
          f"dims={list(dims)}, K={k}, budget={budget}, pop={pop}, steps={steps}) ===",
          flush=True)
    ppo = train_agent(DEFAULT_TRAIN_FIDS, list(dims), steps, budget, pop, reward,
                      k, hidden=(128, 128))
    os.makedirs("results/rl_eda", exist_ok=True)
    ppo.save("results/rl_eda/phase6_ppo.pt")
    eval_agent(ppo, DEFAULT_TRAIN_FIDS[:6], list(dims), budget, pop, reward,
               "TRAIN subset", seeds=3)
    eval_agent(ppo, DEFAULT_TEST_FIDS, list(dims), budget, pop, reward,
               "HELD-OUT (transfer)", seeds=3)
    return ppo


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "single"
    if mode == "single":
        fid, dim = int(sys.argv[2]), int(sys.argv[3])
        steps = int(sys.argv[4]) if len(sys.argv) > 4 else 12000
        budget = int(sys.argv[5]) if len(sys.argv) > 5 else 18
        pop = int(sys.argv[6]) if len(sys.argv) > 6 else 120
        reward = sys.argv[7] if len(sys.argv) > 7 else "closeness"
        k = int(sys.argv[8]) if len(sys.argv) > 8 else 10
        run_single(fid, dim, steps, budget, pop, reward, k)
    else:
        steps = int(sys.argv[2]) if len(sys.argv) > 2 else 24000
        budget = int(sys.argv[3]) if len(sys.argv) > 3 else 18
        pop = int(sys.argv[4]) if len(sys.argv) > 4 else 120
        reward = sys.argv[5] if len(sys.argv) > 5 else "closeness"
        k = int(sys.argv[6]) if len(sys.argv) > 6 else 12
        run_multi(steps, budget, pop, reward, k)
