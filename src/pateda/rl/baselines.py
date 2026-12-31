"""Phase 0 -- baselines and the evaluation harness.

Baselines the learned policy must beat:
  * FixedPolicy(i)   -- always recipe i (a static single EDA); the best fixed i
                        is the "best static EDA" bar.
  * RandomPolicy     -- uniform random recipe each generation.
  * UCB1Bandit       -- classical adaptive operator selection: a per-episode
                        multi-armed bandit (no state/context, no long-term credit)
                        that adapts arm choice from per-step reward feedback.

Metrics (both optimum-normalised, comparable across functions):
  * norm_best  -- final normalised best-so-far in [0,1] (1 == optimum reached).
  * aocc       -- area over the convergence curve of norm_best in [0,1] (speed).
"""
from typing import List, Tuple
from concurrent.futures import ProcessPoolExecutor
import numpy as np


class RandomPolicy:
    def __init__(self, n_actions, seed=0):
        self.n = n_actions
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def act(self, obs, last_reward=None):
        return int(self.rng.integers(self.n))


class FixedPolicy:
    def __init__(self, action):
        self.action = int(action)

    def reset(self):
        pass

    def act(self, obs, last_reward=None):
        return self.action


class UCB1Bandit:
    """Per-episode UCB1 over recipes (contextless adaptive operator selection)."""
    def __init__(self, n_actions, c=1.0):
        self.n = n_actions
        self.c = c
        self.reset()

    def reset(self):
        self.counts = np.zeros(self.n)
        self.means = np.zeros(self.n)
        self.t = 0
        self._last = None

    def act(self, obs, last_reward=None):
        if self._last is not None and last_reward is not None:
            a = self._last
            self.counts[a] += 1
            self.means[a] += (last_reward - self.means[a]) / self.counts[a]
        self.t += 1
        untried = np.where(self.counts == 0)[0]
        if len(untried):
            a = int(untried[0])
        else:
            ucb = self.means + self.c * np.sqrt(np.log(self.t) / self.counts)
            a = int(np.argmax(ucb))
        self._last = a
        return a


def rollout(env, policy, instance) -> Tuple[float, float]:
    """Run one episode on a fixed instance; return (final norm_best, aocc)."""
    policy.reset()
    obs, info = env.reset(options={"instance": instance})
    curve = []
    done = False
    last_r = None
    while not done:
        a = policy.act(obs, last_r)
        obs, r, done, trunc, info = env.step(a)
        last_r = r
        if np.isfinite(info.get("norm_best", np.nan)):
            curve.append(info["norm_best"])
    final = curve[-1] if curve else float("nan")
    aocc = float(np.mean(curve)) if curve else float("nan")
    return final, aocc


def evaluate(env, policy, instances: List[Tuple[int, int, int]]) -> dict:
    finals, aoccs = [], []
    for inst in instances:
        f, a = rollout(env, policy, inst)
        finals.append(f)
        aoccs.append(a)
    return {"norm_best": float(np.nanmean(finals)),
            "aocc": float(np.nanmean(aoccs)),
            "norm_best_std": float(np.nanstd(finals))}


# --------------------------------------------------------------------------
# Parallel evaluation across instances (uses multiple CPUs).
# --------------------------------------------------------------------------
def _build_policy(spec, n_actions):
    kind = spec[0]
    if kind == "random":
        return RandomPolicy(n_actions, seed=spec[1])
    if kind == "fixed":
        return FixedPolicy(spec[1])
    if kind == "ucb1":
        return UCB1Bandit(n_actions, c=spec[1])
    if kind == "ppo":
        import torch
        from pateda.rl.agent import ActorCritic
        _, state_dict, rms, hidden, obs_dim, n_act = spec
        net = ActorCritic(obs_dim, n_act, hidden)
        net.load_state_dict(state_dict)
        net.eval()
        mean, var, _ = rms

        class _P:
            def reset(self):
                pass

            def act(self, obs, last_reward=None):
                x = (np.asarray(obs, np.float64) - mean) / np.sqrt(var + 1e-8)
                with torch.no_grad():
                    logits, _ = net(torch.as_tensor(x, dtype=torch.float32).unsqueeze(0))
                return int(logits.argmax(-1).item())
        return _P()
    raise ValueError(f"unknown policy spec {kind}")


def ppo_spec(ppo):
    return ("ppo", ppo.net.state_dict(),
            (ppo.rms.mean, ppo.rms.var, ppo.rms.count),
            ppo.hidden, ppo.obs_dim, ppo.n_act)


def _eval_task(args):
    env_kwargs, spec, inst, n_actions = args
    from pateda.rl.env import EDAEnv
    env = EDAEnv(**env_kwargs)
    pol = _build_policy(spec, n_actions)
    return rollout(env, pol, inst)


def evaluate_parallel(env_kwargs, spec, instances, n_actions, workers=8):
    tasks = [(env_kwargs, spec, inst, n_actions) for inst in instances]
    finals, aoccs = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f, a in ex.map(_eval_task, tasks):
            finals.append(f)
            aoccs.append(a)
    return {"norm_best": float(np.nanmean(finals)),
            "aocc": float(np.nanmean(aoccs)),
            "norm_best_std": float(np.nanstd(finals))}


def _eval_task_keyed(args):
    key, env_kwargs, spec, inst, n_actions = args
    from pateda.rl.env import EDAEnv
    env = EDAEnv(**env_kwargs)
    pol = _build_policy(spec, n_actions)
    f, a = rollout(env, pol, inst)
    return key, f, a


def evaluate_many(env_kwargs, named_specs, instances, n_actions, workers=12):
    """Evaluate several named policies over the same instances in ONE process
    pool (all policy x instance rollouts are submitted together, so every CPU
    stays busy for the whole evaluation instead of one pool per policy)."""
    tasks = [(name, env_kwargs, spec, inst, n_actions)
             for name, spec in named_specs.items() for inst in instances]
    agg = {name: ([], []) for name in named_specs}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for key, f, a in ex.map(_eval_task_keyed, tasks):
            agg[key][0].append(f)
            agg[key][1].append(a)
    return {name: {"norm_best": float(np.nanmean(fs)),
                   "aocc": float(np.nanmean(ac)),
                   "norm_best_std": float(np.nanstd(fs))}
            for name, (fs, ac) in agg.items()}


def compare_baselines(env, instances, menu_names=None, ucb_c=1.0):
    """Evaluate random, UCB1, and every fixed recipe; return a results dict."""
    n = env.action_space.n
    results = {}
    results["random"] = evaluate(env, RandomPolicy(n), instances)
    results["ucb1"] = evaluate(env, UCB1Bandit(n, c=ucb_c), instances)
    for i in range(n):
        name = menu_names[i] if menu_names else f"fixed_{i}"
        results[f"fixed:{name}"] = evaluate(env, FixedPolicy(i), instances)
    return results
