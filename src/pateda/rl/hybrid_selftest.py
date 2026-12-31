"""Self-test of the hybrid action space and agent (roadmap §5.3 / §5.4): run with
``python -m pateda.rl.hybrid_selftest``."""
import numpy as np

from pateda.rl import grammar_align as GA


def main():
    gates = {}
    rng = np.random.default_rng(0)
    from pateda.rl.hybrid import HybridFactoredEDAEnv, HYB_HEAD_SIZES, N_CONT
    from pateda.rl.hybrid_agent import HybridPPO
    from pateda.rl.vecenv import VecEDAEnv

    kw = dict(fids=[1, 19], dims=(16,), pop_size=40, budget=10)
    env = HybridFactoredEDAEnv(**kw)
    obs, _ = env.reset()
    gates["8a extended observation (19)"] = obs.shape == (19,)
    d = [0] * len(HYB_HEAD_SIZES); d[8] = 2
    o2, r, done, _, info = env.step(np.concatenate([d, np.zeros(N_CONT)]))
    gates["8b restart head applied and counted"] = info["n_restarts"] == 1 and info["restart"] == "full"
    gates["8c restart costs evaluations"] = info["evals"] >= 3 * env.pop_size
    gates["8d grammar space always derivable"] = all(
        GA.is_derivable(GA.GrammarActionSpace.to_terminals(GA.GrammarActionSpace.random_action(rng)))
        for _ in range(200))

    vec = VecEDAEnv(2, kw, seed=3, env_cls=HybridFactoredEDAEnv)
    try:
        ppo = HybridPPO(env, hidden=(64, 64), seed=0)
        ppo.train_vec(vec, total_steps=2 * 8 * 16, iters_per_batch=8, verbose=False)
    finally:
        vec.close()
    pol = ppo.policy(greedy=True)
    a = pol.act(obs)
    gates["8e PPO trains and acts"] = a.shape == (len(HYB_HEAD_SIZES) + N_CONT,)
    print("\n==== HYBRID GATES ====")
    for k, v in gates.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    return all(gates.values())


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
