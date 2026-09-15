"""Per-(function, dimension) quality summary of random / best-fixed / learned-PPO,
with >=10 seeds per cell.

Metrics (aggregated over seeds, per (function, dimension, policy)):
  * opt_found   -- number of seeds (out of n) where the global optimum was reached
  * quality     -- mean normalised best-so-far in [0,1] (1 == optimum)
  * gen@best    -- mean generation at which the final best was first found
                   (fraction of budget; lower = found faster)

Outputs: results/rl_eda/policy_quality_perfn.csv (all cells), a printed table,
and per-function small-multiple figures for quality and optimum-found.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import ioh

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))

from rl_eda.factored import FactoredEDAEnv
from rl_eda.problems import DEFAULT_TRAIN_FIDS, DEFAULT_TEST_FIDS, is_valid
from rl_eda.train_factored import (_ekw, _RandomFactored, _FixedFactored,
                                   _load_ppo_policy, STRONG_FIXED, _MODEL_PATH)

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir,
                                   "results", "rl_eda"))
# population size and generation budget (override on the CLI):
#   python3 rl_eda/eval_policies.py [pop] [budget]
POP = int(sys.argv[1]) if len(sys.argv) > 1 else 120
BUDGET = int(sys.argv[2]) if len(sys.argv) > 2 else 18
DIMS, SEEDS = (16, 64, 100), 10
SUFFIX = f"_p{POP}g{BUDGET}"
POLICIES = ["random", "best_fixed", "PPO"]
_KMAP = {"random": "random", "best_fixed": "best_fixed", "ppo": "PPO"}


def _fname(fid):
    try:
        return ioh.get_problem(fid, instance=1, dimension=16,
                               problem_class=ioh.ProblemClass.PBO).meta_data.name
    except Exception:
        return f"f{fid}"


def _rollout(env, policy, inst):
    policy.reset()
    obs, info = env.reset(options={"instance": inst})
    opt = info["opt"]
    best, gen_best, nb = info["best_so_far"], 0, 0.0
    done = False
    while not done:
        obs, r, done, t, info = env.step(policy.act(obs))
        if info["best_so_far"] > best + 1e-9:
            best, gen_best = info["best_so_far"], info["gen"]
        nb = info["norm_best"]
    return int(np.isfinite(opt) and best >= opt - 1e-9), float(nb), gen_best / max(env.budget, 1)


def _task(args):
    kind, fid, dim, seed = args
    env = FactoredEDAEnv(**_ekw([fid], [dim], POP, BUDGET, "closeness"))
    pol = (_RandomFactored(seed=seed) if kind == "random"
           else _FixedFactored(STRONG_FIXED) if kind == "best_fixed"
           else _load_ppo_policy(_MODEL_PATH))
    reached, nb, gb = _rollout(env, pol, (fid, dim, 1000 + seed))
    return (fid, dim, _KMAP[kind], reached, nb, gb)


def main():
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fids = [f for f in (DEFAULT_TRAIN_FIDS + DEFAULT_TEST_FIDS)]
    setof = {f: ("train" if f in DEFAULT_TRAIN_FIDS else "test") for f in fids}
    tasks = [(k, f, d, s) for k in ("random", "best_fixed", "ppo")
             for f in fids for d in DIMS if is_valid(f, d) for s in range(SEEDS)]
    print(f"{len(tasks)} rollouts ({len(fids)} fids x {len(DIMS)} dims x {SEEDS} "
          f"seeds x 3 policies) ...", flush=True)

    raw = {}
    with ProcessPoolExecutor(max_workers=14) as ex:
        for fid, dim, pol, reached, nb, gb in ex.map(_task, tasks):
            raw.setdefault((fid, dim, pol), []).append((reached, nb, gb))

    rows = []
    for (fid, dim, pol), lst in sorted(raw.items()):
        a = np.array(lst, dtype=float)
        rows.append(dict(fid=fid, name=_fname(fid), set=setof[fid], dim=dim, policy=pol,
                         seeds=len(a), opt_found=int(a[:, 0].sum()),
                         quality=a[:, 1].mean(), quality_std=a[:, 1].std(),
                         gen_best=a[:, 2].mean(), gen_best_std=a[:, 2].std()))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, f"policy_quality_perfn{SUFFIX}.csv"), index=False)
    print(f"(pop={POP}, budget={BUDGET})")

    # --- printed per-(fn,dim) table ---
    print("\nPer-(function,dimension) results (opt/{}, quality, gen@best/T):".format(SEEDS))
    print(f"{'fid':>3} {'function':16s} {'set':5s} {'dim':>4} | " +
          " | ".join(f"{p:^24}" for p in POLICIES))
    A = {(r['fid'], r['dim'], r['policy']): r for r in rows}
    for fid in fids:
        for dim in DIMS:
            if not is_valid(fid, dim):
                continue
            cells = []
            for p in POLICIES:
                r = A.get((fid, dim, p))
                cells.append(f"{r['opt_found']:>2}/{SEEDS} q{r['quality']:.2f} g{r['gen_best']:.2f}"
                             if r else " " * 24)
            print(f"{fid:>3} {_fname(fid)[:16]:16s} {setof[fid]:5s} {dim:>4} | " +
                  " | ".join(cells))

    # --- per-function small-multiple figures ---
    colors = {"random": "#8891A0", "best_fixed": "#DD8452", "PPO": "#4C72B0"}
    for metric, ylab, fname in [("quality", "final quality (norm_best)", "quality"),
                                ("opt_found", f"optimum found (/{SEEDS})", "optfound")]:
        nfn = len(fids)
        ncol = 5
        nrow = int(np.ceil(nfn / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.3 * nrow),
                                 squeeze=False)
        x = np.arange(len(DIMS))
        w = 0.26
        for idx, fid in enumerate(fids):
            ax = axes[idx // ncol][idx % ncol]
            for pi, p in enumerate(POLICIES):
                vals = [A[(fid, d, p)][metric] if (fid, d, p) in A else np.nan for d in DIMS]
                ax.bar(x + (pi - 1) * w, vals, w, color=colors[p],
                       edgecolor="black", linewidth=0.3, label=p if idx == 0 else None)
            ax.set_xticks(x); ax.set_xticklabels(DIMS, fontsize=7)
            ax.set_title(f"f{fid} {_fname(fid)[:12]}" + (" *" if setof[fid] == "test" else ""),
                         fontsize=8)
            ax.tick_params(labelsize=7)
            if metric == "quality":
                ax.set_ylim(0, 1.05)
        for idx in range(nfn, nrow * ncol):
            axes[idx // ncol][idx % ncol].axis("off")
        fig.legend(POLICIES, loc="lower center", ncol=3, fontsize=10,
                   bbox_to_anchor=(0.5, -0.01))
        fig.suptitle(f"{ylab}   (pop={POP}, budget={BUDGET}; * = held-out)", fontsize=11)
        fig.tight_layout(rect=[0, 0.02, 1, 0.98])
        p = os.path.join(OUT, f"policy_perfn_{fname}{SUFFIX}.pdf")
        fig.savefig(p, bbox_inches="tight"); plt.close(fig)
        print(f"figure: {p}")
    print(f"csv:    {os.path.join(OUT, f'policy_quality_perfn{SUFFIX}.csv')}")


if __name__ == "__main__":
    main()
