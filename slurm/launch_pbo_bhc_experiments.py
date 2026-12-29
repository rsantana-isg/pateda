#!/usr/bin/env python3
"""
Generate sbatch commands for the model-informed blocked hill climbing (BHC) study built on the best S1 configuration
(rtr+hyb50w, learner probe_mpc), experiment E16.

Fixed (the components of rtr+hyb50w, identical to the anchor of E13/E14/E15):
  - learner       probe_mpc: plain MI k-tree (k=8) with active probing (2n evaluations) shaping the first model
  - replacement   restricted tournament (window max(2, pop/20))
  - selection     top half with proportional weights (model learning only)
  - MPC           the exact MPC is one of the sampled solutions every generation (legacy pairing, tag AL.0)
  - budget        101 x population evaluations (the earlier PBO grid)

What changes: every generation only 20% of the population is *sampled* and the other 80% of the evaluations are spent by the BHC
(pop 10n: 2n sampled solutions + 8n BHC evaluations; pop 50n: 10n + 40n).  The sampled solutions are the MPC, n full-model rows and
n-1 partial rows (one clique re-sampled, inverse-entropy choice, current configuration forbidden) whose parents are uniformly random
distinct members of the population.  The BHC picks a maximal clique of the model at random, samples a configuration of it different
from the current one according to the clique probabilities, evaluates the changed solution and keeps the change only if the fitness
strictly improved.

Factors:
  method          A  BHC on the newly sampled solutions, then RTR       (BHC.A)
                  B  RTR first, then BHC on the solutions that entered the population (BHC.B)
  budget sharing  how the (pop - sampled) BHC evaluations are shared among those solutions                 (BS.<rule>)
                    uni    uniform
                    fit    proportional to fitness           ifit   inversely proportional to fitness
                    prob   proportional to the model log-probability    iprob  inversely proportional
                    rd     proportional to |rank by fitness - rank by model probability|
                    hd     proportional to the Hamming distance to the MPC   ihd    inversely proportional

Grid: 2 methods x 8 sharing rules = 16 configurations x 25 functions x n in {16, 64, 100} x populations {10n, 50n}, one job of 5 seeds
(seeds 1-5, as in E13-E15, so every comparison with the S1 baseline rtr+hyb50w -- already run in results/pbo_jts_s1_variants -- is
paired) per cell = 2 400 jobs, 12 000 runs.  The baseline is NOT re-run.

It reuses the grid machinery of launch_pbo_jts_experiments.py (same options, defaults and skipping of finished/queued jobs); results go to
results/pbo_jts_bhc.

Usage:
    python3 slurm/launch_pbo_bhc_experiments.py --summary
    python3 slurm/launch_pbo_bhc_experiments.py | bash
    BHC_METHODS=A python3 slurm/launch_pbo_bhc_experiments.py --summary                 # method A only (1 200 jobs)
    BHC_SHARES=uni,fit,ifit python3 slurm/launch_pbo_bhc_experiments.py --summary       # a subset of the sharing rules
    BHC_BLOCKS=1,6 python3 slurm/launch_pbo_bhc_experiments.py                          # 10 runs per cell (seeds 1-10)
    python3 slurm/launch_pbo_bhc_experiments.py --dims 64 --fids 24                     # subsets as in the base launcher
"""
import importlib.util
import itertools
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_jts_base", os.path.join(_HERE, "launch_pbo_jts_experiments.py"))
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)

OUT_ROOT = os.path.join("results", "pbo_jts_bhc")

METHODS = ("A", "B")
SHARES = ("uni", "fit", "ifit", "prob", "iprob", "rd", "hd", "ihd")
LEARNER = "probe_mpc"
FIXED = dict(learner=LEARNER, sampler="hyb", k_blocks="1", mpc="single", replacement="rts", weighting="prop", sel=0.5, align=0, rho=0.5, full_at="worst")


def _levels(env, allowed):
    vals = [v.strip() for v in os.environ.get(env, ",".join(allowed)).split(",") if v.strip()]
    bad = [v for v in vals if v not in allowed]
    if bad:
        raise SystemExit(f"{env}: unknown levels {bad}; choose from {list(allowed)}")
    return vals


def config_tag(method: str, share: str) -> str:
    return L.T(**{**FIXED, "bhc": method, "bshare": share})


def all_tags():
    return [config_tag(m, s) for m, s in itertools.product(_levels("BHC_METHODS", METHODS), _levels("BHC_SHARES", SHARES))]


def exp_E16(a):
    blocks = tuple(int(b) for b in os.environ.get("BHC_BLOCKS", "1").split(","))
    return L.ALL25, [L.cell(t, d, pm, blocks=blocks) for t in all_tags() for d in a.dims_or((16, 64, 100)) for pm in (10, 50)]


L.EXPERIMENTS = {"E16": exp_E16}
L.OUT_BASE = "results"

if __name__ == "__main__":
    if "--out-root" not in sys.argv:
        sys.argv += ["--out-root", OUT_ROOT]
    L.main()
