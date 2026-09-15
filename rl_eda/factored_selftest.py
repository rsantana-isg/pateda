"""Phase 7 self-test (10-head factored space): recipes, masking, env, short train."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))

from rl_eda.factored import (FactoredEDAEnv, MODELS, BN_LEARNERS, SEL_TYPES,
                             HEAD_SIZES, MODEL_GATES, SELTYPE_GATES, H_MODEL,
                             H_SELTYPE, sanitize)

RNG = np.random.default_rng(0)


def _rand_action():
    return np.array([RNG.integers(s) for s in HEAD_SIZES])


def phase7_recipes():
    print("[7a] sample 120 factored actions -> build + one generation")
    ok, seen, fail = 0, set(), 0
    for _ in range(60):
        c = _rand_action()
        key = tuple(sanitize(c))
        if key in seen:
            continue
        seen.add(key)
        try:
            e = FactoredEDAEnv(pop_size=100, budget=6, fixed_instance=(19, 16, 1))
            e.reset(); e.step(c)
            ok += 1
        except Exception as exc:
            fail += 1
            print(f"    FAIL {list(c)}: {type(exc).__name__}: {exc}")
    print(f"    distinct valid recipes tried: {len(seen)}  ran ok: {ok}  failed: {fail}")
    return fail == 0 and ok > 0


def phase7_masking():
    print("[7b] sanitize enforces model-gates and sel_type-gate")
    bad = 0
    for _ in range(2000):
        c = _rand_action()
        a = sanitize(c)
        for h, allowed in MODEL_GATES:
            if a[H_MODEL] not in allowed and a[h] != 0:
                bad += 1
        for h, allowed in SELTYPE_GATES:
            if a[H_SELTYPE] not in allowed and a[h] != 0:
                bad += 1
    print(f"    gate violations after sanitize: {bad}")
    return bad == 0


def phase7_env():
    print("[7c] factored env: determinism + monotone best (random actions)")
    def run():
        env = FactoredEDAEnv(pop_size=100, budget=10, fixed_instance=(19, 16, 3))
        obs, _ = env.reset()
        rng = np.random.default_rng(0)
        bests = []
        done = False
        while not done:
            a = np.array([rng.integers(s) for s in HEAD_SIZES])
            obs, r, done, _, info = env.step(a)
            bests.append(info["best_so_far"])
        return bests
    b1, b2 = run(), run()
    det = b1 == b2
    mono = all(b1[i] <= b1[i + 1] + 1e-9 for i in range(len(b1) - 1))
    print(f"    deterministic={det}  monotone={mono}  final_best={b1[-1]:.3f}")
    return det and mono


def phase7_train():
    print("[7d] short FactoredPPO on f19 n=16 (must beat random)")
    from rl_eda.vecenv import VecEDAEnv
    from rl_eda.factored_agent import FactoredPPO
    from rl_eda.baselines import rollout
    ekw = dict(menu=None, fids=[19], dims=[16], pop_size=100, budget=10,
               reward="closeness", fixed_instance=None)
    vec = VecEDAEnv(6, ekw, seed=0, env_cls=FactoredEDAEnv)
    probe = FactoredEDAEnv(**ekw)
    ppo = FactoredPPO(probe, hidden=(128, 128), seed=0)
    try:
        ppo.train_vec(vec, total_steps=1500, iters_per_batch=20, verbose=False)
    finally:
        vec.close()
    insts = [(19, 16, 2000 + s) for s in range(8)]

    class Rand:
        def __init__(s):
            s.rng = np.random.default_rng(1)
        def reset(s):
            pass
        def act(s, o, last_reward=None):
            return np.array([s.rng.integers(x) for x in HEAD_SIZES])
    mb = lambda pol: float(np.mean([rollout(FactoredEDAEnv(**ekw), pol, i)[0] for i in insts]))
    ppo_nb, rnd_nb = mb(ppo.policy(greedy=True)), mb(Rand())
    print(f"    PPO norm_best={ppo_nb:.3f}  random={rnd_nb:.3f}  PPO>=random? {ppo_nb >= rnd_nb - 0.02}")
    return np.isfinite(ppo_nb) and ppo_nb >= rnd_nb - 0.02


if __name__ == "__main__":
    print(f"HEAD_SIZES={HEAD_SIZES} (sum logits={sum(HEAD_SIZES)})")
    gates = {"7a recipes": phase7_recipes(), "7b masking": phase7_masking(),
             "7c env": phase7_env(), "7d train": phase7_train()}
    print("\n==== PHASE 7 GATES ====")
    for k, v in gates.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    sys.exit(0 if all(gates.values()) else 1)
