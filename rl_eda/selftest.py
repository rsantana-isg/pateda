"""Self-test for Phases 0-4 of the RL-EDA implementation (gate checks)."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))

from rl_eda.env import EDAEnv
from rl_eda.actions import ActionMenu
from rl_eda.descriptors import DESCRIPTOR_NAMES, compute_descriptors, SearchState, _per_locus_entropy
from rl_eda.problems import make_problem, make_fitness
from rl_eda.baselines import compare_baselines, RandomPolicy, FixedPolicy, evaluate

POP, BUDGET = 100, 12


def phase3_menu():
    print("\n[Phase 3] curated menu: build + one-generation smoke on every recipe")
    menu = ActionMenu()
    env = EDAEnv(menu=menu, pop_size=POP, budget=BUDGET, fixed_instance=(1, 16, 1))
    obs, info = env.reset()
    ok = 0
    for i, name in enumerate(menu.names()):
        try:
            e = EDAEnv(menu=menu, pop_size=POP, budget=BUDGET, fixed_instance=(1, 16, 1))
            e.reset()
            e.step(i)
            ok += 1
            print(f"    ok  {i:2d} {name}")
        except Exception as exc:
            print(f"    FAIL {i:2d} {name}: {type(exc).__name__}: {exc}")
    print(f"  -> {ok}/{len(menu)} recipes ran one generation")
    return ok == len(menu)


def phase1_env():
    print("\n[Phase 1] env: determinism + valid monotone trajectory (fixed action)")
    def run():
        env = EDAEnv(pop_size=POP, budget=BUDGET, fixed_instance=(1, 16, 7))
        obs, info = env.reset()
        bests, obss = [], [obs]
        done = False
        while not done:
            obs, r, done, _, info = env.step(0)   # fixed action 0 (UMDA/BZ)
            bests.append(info["best_so_far"]); obss.append(obs)
        return bests, np.array(obss)
    b1, o1 = run(); b2, o2 = run()
    determ = np.allclose(o1, o2) and b1 == b2
    monotone = all(b1[i] <= b1[i + 1] + 1e-9 for i in range(len(b1) - 1))
    print(f"    deterministic across repeats: {determ}")
    print(f"    best-so-far monotone non-decreasing: {monotone}")
    print(f"    final best={b1[-1]:.3f} (OneMax n=16 opt=16)")
    return determ and monotone


def phase2_invariance():
    print("\n[Phase 2] descriptor invariance across n (distributions should overlap)")
    def collect(dim, seeds=(1, 2, 3)):
        rows = []
        for s in seeds:
            env = EDAEnv(pop_size=POP, budget=BUDGET, fixed_instance=(1, dim, s))
            obs, _ = env.reset(); rows.append(obs)
            done = False
            while not done:
                obs, r, done, _, i = env.step(0); rows.append(obs)
        return np.array(rows)
    A, B = collect(16), collect(64)
    print(f"    {'descriptor':18s} {'mean@16':>9} {'mean@64':>9} {'|Δ|':>7}")
    maxrel = 0.0
    for j, nm in enumerate(DESCRIPTOR_NAMES):
        m16, m64 = A[:, j].mean(), B[:, j].mean()
        d = abs(m16 - m64)
        scale = max(abs(m16), abs(m64), 1e-6)
        maxrel = max(maxrel, d / scale if scale > 1e-3 else 0.0)
        print(f"    {nm:18s} {m16:9.3f} {m64:9.3f} {d:7.3f}")
    # invariance heuristic: no descriptor should differ wildly (e.g. >3x) between sizes
    print(f"    -> max relative mean shift across sizes: {maxrel:.2f}")
    return maxrel < 3.0


def phase4_rewards():
    print("\n[Phase 4] reward sanity")
    okall = True
    for kind in ("closeness", "response", "aocc"):
        env = EDAEnv(pop_size=POP, budget=BUDGET, reward=kind, fixed_instance=(1, 16, 5))
        obs, info = env.reset(); best0 = info["best_so_far"]; opt = info["opt"]
        R = 0.0; done = False; last_best = best0
        while not done:
            obs, r, done, _, i = env.step(0); R += r; last_best = i["best_so_far"]
        msg = ""
        if kind == "closeness":
            ok = -1e-9 <= R <= 1.0 + 1e-6           # closeness gain in [0,1]
            msg = f"closeness return={R:.3f} in [0,1]? {ok}"
        elif kind == "aocc":
            ok = 0.0 <= R <= 1.0
            msg = f"terminal AOCC={R:.3f} in [0,1]? {ok}"
        else:
            ok = np.isfinite(R)
            msg = f"accumulated response={R:.3f} finite? {ok}"
        okall &= ok
        print(f"    {kind:10s} {msg}")
    return okall


def phase0_baselines():
    print("\n[Phase 0] baselines: random vs UCB1 vs best fixed recipe")
    menu = ActionMenu()
    env = EDAEnv(menu=menu, pop_size=POP, budget=BUDGET, reward="closeness")
    instances = [(1, 16, s) for s in (1, 2, 3)] + [(2, 16, s) for s in (1, 2)]
    res = compare_baselines(env, instances, menu_names=menu.names())
    fixed = {k: v for k, v in res.items() if k.startswith("fixed:")}
    best_fixed = max(fixed.items(), key=lambda kv: kv[1]["norm_best"])
    print(f"    random : norm_best={res['random']['norm_best']:.3f} aocc={res['random']['aocc']:.3f}")
    print(f"    ucb1   : norm_best={res['ucb1']['norm_best']:.3f} aocc={res['ucb1']['aocc']:.3f}")
    print(f"    best fixed = {best_fixed[0]}: norm_best={best_fixed[1]['norm_best']:.3f}")
    return np.isfinite(res["random"]["norm_best"]) and np.isfinite(res["ucb1"]["norm_best"])


if __name__ == "__main__":
    gates = {
        "Phase 3 (menu)": phase3_menu(),
        "Phase 1 (env)": phase1_env(),
        "Phase 2 (invariance)": phase2_invariance(),
        "Phase 4 (rewards)": phase4_rewards(),
        "Phase 0 (baselines)": phase0_baselines(),
    }
    print("\n==== GATE SUMMARY ====")
    for k, v in gates.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    sys.exit(0 if all(gates.values()) else 1)
