"""Test the three policies (random / best-fixed / learned-PPO) on pateda-native
deceptive/structured functions: Deceptive3, Trap5, Ising, UBQP.

pop=500, budget=30, 10 seeds per (function, dimension).  For Deceptive3/Trap5 the
true optimum is known (n/3 and n at all-ones); for Ising/UBQP the optimum is
treated as unknown and the best value found across all runs of that cell is used
as the reference ("best found").
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))

from rl_eda.factored import FactoredEDAEnv
from rl_eda.bench_functions import BENCH, KNOWN_OPT, build_bench_problem
from rl_eda.train_factored import (_RandomFactored, _FixedFactored,
                                   _load_ppo_policy, STRONG_FIXED, _MODEL_PATH)

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir,
                                   "results", "rl_eda"))
POP, BUDGET, SEEDS = 500, 30, 10
POLICIES = ["random", "best_fixed", "PPO"]
_KMAP = {"random": "random", "best_fixed": "best_fixed", "ppo": "PPO"}


def _env():
    return FactoredEDAEnv(menu=None, dims=[16], pop_size=POP, budget=BUDGET,
                          reward="closeness", fixed_instance=None,
                          problem_factory=build_bench_problem)


def _rollout(env, policy, inst):
    policy.reset()
    obs, info = env.reset(options={"instance": inst})
    best, gen_best = info["best_so_far"], 0
    done = False
    while not done:
        obs, r, done, t, info = env.step(policy.act(obs))
        if info["best_so_far"] > best + 1e-9:
            best, gen_best = info["best_so_far"], info["gen"]
    return best, gen_best / max(env.budget, 1), float(env.problem.optimum.y)


def _task(args):
    kind, name, dim, seed = args
    env = _env()
    pol = (_RandomFactored(seed=seed) if kind == "random"
           else _FixedFactored(STRONG_FIXED) if kind == "best_fixed"
           else _load_ppo_policy(_MODEL_PATH))
    best, gb, opt = _rollout(env, pol, (name, dim, 1000 + seed))
    return (name, dim, _KMAP[kind], best, gb, opt)


def main():
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = [(name, d) for name in BENCH for d in BENCH[name]]
    tasks = [(k, name, d, s) for k in ("random", "best_fixed", "ppo")
             for (name, d) in cells for s in range(SEEDS)]
    print(f"{len(tasks)} rollouts (pop={POP}, budget={BUDGET}, {SEEDS} seeds) ...", flush=True)

    raw = {}
    with ProcessPoolExecutor(max_workers=14) as ex:
        for name, dim, pol, best, gb, opt in ex.map(_task, tasks):
            raw.setdefault((name, dim), {}).setdefault(pol, []).append((best, gb, opt))

    rows = []
    for (name, dim), byp in raw.items():
        allbest = [b for p in byp.values() for (b, g, o) in p]
        opt_known = byp[POLICIES[0]][0][2]
        opt_ref = opt_known if np.isfinite(opt_known) else max(allbest)
        worst = min(allbest)
        span = max(opt_ref - worst, 1e-9)
        for pol in POLICIES:
            arr = np.array(byp[pol])           # (seeds, 3): best, gen, opt
            reached = (arr[:, 0] >= opt_ref - 1e-6).sum()
            qual = np.clip((arr[:, 0] - worst) / span, 0, 1)
            rows.append(dict(func=name, dim=dim, known_opt=np.isfinite(opt_known),
                             opt_ref=round(opt_ref, 3), policy=pol, seeds=len(arr),
                             opt_found=int(reached), quality=qual.mean(),
                             gen_best=arr[:, 1].mean()))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "bench_policy_quality.csv"), index=False)

    A = {(r['func'], r['dim'], r['policy']): r for r in rows}
    print("\nPer-(function,dimension): opt_found/10 (opt=known or best-found), "
          "quality, gen@best/T")
    for name in BENCH:
        for dim in BENCH[name]:
            tag = "" if name in KNOWN_OPT else " (best-found ref)"
            cells_txt = []
            for p in POLICIES:
                r = A[(name, dim, p)]
                cells_txt.append(f"{r['opt_found']:>2}/{SEEDS} q{r['quality']:.2f} g{r['gen_best']:.2f}")
            print(f"  {name:11s} n={dim:<4}{tag:18s} " +
                  " | ".join(f"{p} {c}" for p, c in zip(POLICIES, cells_txt)))

    # --- figure: optimum-found, one subplot per function ---
    colors = {"random": "#8891A0", "best_fixed": "#DD8452", "PPO": "#4C72B0"}
    funcs = list(BENCH)
    fig, axes = plt.subplots(1, len(funcs), figsize=(3.4 * len(funcs), 3.4))
    for ax, name in zip(axes, funcs):
        dims = BENCH[name]
        x = np.arange(len(dims)); w = 0.26
        for pi, p in enumerate(POLICIES):
            vals = [A[(name, d, p)]["opt_found"] for d in dims]
            ax.bar(x + (pi - 1) * w, vals, w, color=colors[p], edgecolor="black",
                   linewidth=0.4, label=p if name == funcs[0] else None)
        ax.set_xticks(x); ax.set_xticklabels(dims)
        ax.set_title(name + ("" if name in KNOWN_OPT else "\n(best-found ref)"), fontsize=10)
        ax.set_ylim(0, SEEDS + 0.5); ax.set_xlabel("dimension")
    axes[0].set_ylabel(f"optimum found (/{SEEDS})")
    fig.legend(POLICIES, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(f"pateda benchmarks: optimum found (pop={POP}, budget={BUDGET}, {SEEDS} seeds)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    p = os.path.join(OUT, "bench_policy_optfound.pdf")
    fig.savefig(p, bbox_inches="tight")
    print(f"\nfigure: {p}\ncsv:    {os.path.join(OUT, 'bench_policy_quality.csv')}")


if __name__ == "__main__":
    main()
