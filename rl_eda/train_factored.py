"""Phase 7 -- train + evaluate the factored (multi-head) PPO controller.

Same protocol as rl_eda/train.py but over the factored action space
(FactoredEDAEnv + FactoredPPO).  Parallel rollouts (K CPUs) and parallel
evaluation; compares the learned policy to a random factored policy and to a
strong fixed factored recipe (MNFDA+MPC / boltzmann / elitist).

Usage:
  python3 rl_eda/train_factored.py single FID DIM [steps] [budget] [pop] [K]
  python3 rl_eda/train_factored.py multi  [steps] [budget] [pop] [K]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))

from rl_eda.factored import FactoredEDAEnv, HEAD_SIZES, MODELS, WEIGHTING
from rl_eda.factored_agent import FactoredPPO, FactoredPolicy, MultiHeadActorCritic
from rl_eda.agent import RunningMeanStd
from rl_eda.vecenv import VecEDAEnv
from rl_eda.baselines import rollout
from rl_eda.problems import DEFAULT_TRAIN_FIDS, DEFAULT_TEST_FIDS, valid_instances

WORKERS = int(os.environ.get("RL_WORKERS", "12"))
_MODEL_PATH = "results/rl_eda/phase7_ppo.pt"
# A strong reference config over the 10 heads:
# MNFDA (clique K-level 2) + MPC / truncation(ratio 0.5) / boltzmann weighting /
# 1-elitism / alpha=1.0.  Heads: [model,bn_learner,K,mpc,sel_type,sel_ratio,
# sel_strength,weighting,elitism,smoothing].
STRONG_FIXED = [MODELS.index("MNFDA"), 0, 2, 1, 0, 2, 0,
                WEIGHTING.index("boltzmann"), 1, 1]


TIME_LIMIT = 1.0          # seconds/generation above which the time penalty fires
TIME_PENALTY = -0.02      # modest, so quality (closeness in [0,1]) still dominates


def _ekw(fids, dims, pop, budget, reward, fixed=None, time_limit=None):
    return dict(menu=None, fids=list(fids), dims=list(dims), pop_size=pop,
                budget=budget, reward=reward, fixed_instance=fixed,
                time_limit=time_limit, time_penalty=TIME_PENALTY)


class _RandomFactored:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def act(self, obs, last_reward=None):
        return np.array([self.rng.integers(s) for s in HEAD_SIZES])


class _FixedFactored:
    def __init__(self, action):
        self.a = np.array(action)

    def reset(self):
        pass

    def act(self, obs, last_reward=None):
        return self.a


def _load_ppo_policy(path):
    ck = __import__("torch").load(path, map_location="cpu", weights_only=False)
    net = MultiHeadActorCritic(ck["obs_dim"], HEAD_SIZES, ck["hidden"])
    net.load_state_dict(ck["net"]); net.eval()
    rms = RunningMeanStd(ck["obs_dim"])
    rms.mean, rms.var, rms.count = ck["rms"]
    import torch
    from rl_eda.factored_agent import _apply_gates
    from rl_eda.factored import H_MODEL, H_SELTYPE
    nh = len(HEAD_SIZES)

    class _Pol:
        def reset(self):
            pass

        def act(self, obs, last_reward=None):
            x = torch.as_tensor(rms.norm(np.asarray(obs)[None, :]), dtype=torch.float32)
            with torch.no_grad():
                logits, _ = net(x)
                a_model = logits[H_MODEL].argmax(-1)
                a_sel = logits[H_SELTYPE].argmax(-1)
                logits = _apply_gates(logits, a_model, a_sel)   # greedy under masking
                acts = [logits[i].argmax(-1) for i in range(nh)]
            return np.array([int(t.item()) for t in acts])
    return _Pol()


def _eval_task(args):
    ekw, kind, inst = args
    env = FactoredEDAEnv(**ekw)
    if kind == "random":
        pol = _RandomFactored(seed=inst[2])
    elif kind == "fixed":
        pol = _FixedFactored(STRONG_FIXED)
    else:
        pol = _load_ppo_policy(_MODEL_PATH)
    return kind, rollout(env, pol, inst)


def evaluate(ekw, instances, workers=WORKERS):
    tasks = [(ekw, kind, inst) for kind in ("random", "fixed", "ppo") for inst in instances]
    agg = {k: ([], []) for k in ("random", "fixed", "ppo")}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for kind, (f, a) in ex.map(_eval_task, tasks):
            agg[kind][0].append(f); agg[kind][1].append(a)
    return {k: {"norm_best": float(np.nanmean(fs)), "aocc": float(np.nanmean(ac))}
            for k, (fs, ac) in agg.items()}


def train(fids, dims, steps, budget, pop, k, hidden, time_limit=None,
          steps_per_round=3000):
    """Homogeneous-dimension batches: each round all K envs use ONE dimension
    (so a synchronous vector step never straggles on a slow large-n env), and
    the dimension round-robins across rounds.  Observation normalisation and
    policy weights persist across rounds; only the env rolling state resets."""
    import torch
    dims = list(dims)
    probe = FactoredEDAEnv(**_ekw(fids, [dims[0]], pop, budget, "closeness"))
    ppo = FactoredPPO(probe, hidden=hidden, seed=0)
    done, ri = 0, 0
    while done < steps:
        d = dims[ri % len(dims)]
        ri += 1
        ekw = _ekw(fids, [d], pop, budget, "closeness", time_limit=time_limit)
        vec = VecEDAEnv(k, ekw, seed=ri, env_cls=FactoredEDAEnv)
        ppo._vobs = None                      # fresh env rolling state for this round
        want = min(steps_per_round, steps - done)
        print(f"[round {ri}: dim={d}] training {want} steps ...", flush=True)
        try:
            ppo.train_vec(vec, total_steps=want, iters_per_batch=max(budget, 24))
        finally:
            vec.close()
        done += want
    os.makedirs("results/rl_eda", exist_ok=True)
    torch.save({"net": ppo.net.state_dict(), "obs_dim": ppo.obs_dim,
                "hidden": ppo.hidden,
                "rms": (ppo.rms.mean, ppo.rms.var, ppo.rms.count)}, _MODEL_PATH)
    return ppo


def report(tag, ekw, instances):
    res = evaluate(ekw, instances)
    print(f"\n--- {tag}: mean over {len(instances)} instances ---")
    names = {"fixed": "fixed[MNFDA+MPC/bz/elit]", "ppo": "FactoredPPO", "random": "random"}
    for k in sorted(res, key=lambda k: -res[k]["norm_best"]):
        print(f"  {names[k]:26s} norm_best={res[k]['norm_best']:.3f}  aocc={res[k]['aocc']:.3f}",
              flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "single"
    if mode == "single":
        fid, dim = int(sys.argv[2]), int(sys.argv[3])
        steps = int(sys.argv[4]) if len(sys.argv) > 4 else 6000
        budget = int(sys.argv[5]) if len(sys.argv) > 5 else 18
        pop = int(sys.argv[6]) if len(sys.argv) > 6 else 120
        k = int(sys.argv[7]) if len(sys.argv) > 7 else 10
        print(f"=== Phase 7 factored PPO on f{fid} n={dim} (K={k}, steps={steps}) ===", flush=True)
        train([fid], [dim], steps, budget, pop, k, hidden=(64, 64))
        report(f"f{fid} n={dim}", _ekw([fid], [dim], pop, budget, "closeness"),
               [(fid, dim, 1000 + s) for s in range(10)])
    else:
        steps = int(sys.argv[2]) if len(sys.argv) > 2 else 24000
        budget = int(sys.argv[3]) if len(sys.argv) > 3 else 18
        pop = int(sys.argv[4]) if len(sys.argv) > 4 else 120
        k = int(sys.argv[5]) if len(sys.argv) > 5 else 14
        dims = (16, 64, 100)
        print(f"=== Phase 7 factored PPO multi (dims={dims}, K={k}, steps={steps}, "
              f"256x256, homogeneous batches, time_limit={TIME_LIMIT}s) ===", flush=True)
        train(DEFAULT_TRAIN_FIDS, list(dims), steps, budget, pop, k,
              hidden=(256, 256), time_limit=TIME_LIMIT)
        report("TRAIN subset", _ekw(DEFAULT_TRAIN_FIDS[:6], dims, pop, budget, "closeness"),
               valid_instances(DEFAULT_TRAIN_FIDS[:6], dims, range(3)))
        report("HELD-OUT (transfer)", _ekw(DEFAULT_TEST_FIDS, dims, pop, budget, "closeness"),
               valid_instances(DEFAULT_TEST_FIDS, dims, range(3)))
