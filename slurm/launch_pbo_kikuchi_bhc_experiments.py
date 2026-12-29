#!/usr/bin/env python3
"""
Generate sbatch commands for blocked hill climbing (BHC) on top of the MN-EDA (Kikuchi) variant of rtr+hyb50w, experiment E18
(the Kikuchi counterpart of the BN study E16).  Results go to results/pbo_jts_kikuchi_bhc_v2.

Fixed: the E17 pipeline (learner kikuchi, M.none, R.rts, W.prop, FA.worst, random initialisation, 101 x population evaluations) with the
E16 generation design: every generation samples 20% of the population (half rows by 10 Gibbs sweeps from the current solution of the
slot, half by partial sampling of one Kikuchi region, parents drawn at random from the population; no MPC) and the other 80% of the
evaluations are spent by the BHC.  The BHC picks a region of the Kikuchi decomposition (ALL regions, including the intersection regions with
negative counting numbers, by the inverse-entropy rule of the partial sampler), draws a configuration of it from its marginal p(x_R) different
from the current one, evaluates the changed solution and keeps it only if the fitness improved (TIE.1: or is equal).

Factors:
  graph        independence-graph learner of the Kikuchi model; anchors chi75 (paper), gtest (sparse, Bonferroni G-test screener), ktree8sc (MI
               k-tree k=8 with the scaled prior KIL.scaled)                                                         (KBHC_GRAPHS)
  method       A  BHC on the newly sampled solutions, then RTR       B  RTR first, then BHC on the solutions that entered   (BHC.A / BHC.B)
  budget rule  uni, fit, ifit, prob, iprob, rd as in E16 (hd/ihd need an MPC, which the Kikuchi variant does not have); the model probability
               is the unnormalised Kikuchi value log k(x) = sum_R c_R log p(x_R)                                             (KBHC_SHARES)
  ties         TIE.1 plateau moves accepted (DEFAULT); TIE.0 strict improvement; KBHC_TIES=0 or KBHC_TIES=0,1 select the others (KBHC_TIES)
  baseline     the three Kikuchi configurations without BHC (same tags as in E17 v2, so the experiment is self-contained)      (KBHC_BASELINE=1)

Default grid (plateau moves only): 3 graphs x 2 methods x 6 rules x 1 tie level = 36 configurations + 3 baselines = 39 configurations x 150 cells
= 5 850 jobs (5 seeds each).  Other selections:
    KBHC_TIES=0,1                     python3 slurm/launch_pbo_kikuchi_bhc_experiments.py --summary    # both tie levels: 75 configs, 11 250 jobs
    KBHC_TIES=0                       python3 slurm/launch_pbo_kikuchi_bhc_experiments.py --summary    # strict improvement only: 39 configs, 5 850 jobs
    KBHC_GRAPHS=chi75                 python3 slurm/launch_pbo_kikuchi_bhc_experiments.py --summary    # one graph: 12 + 1 configs, 1 950 jobs
    KBHC_SHARES=uni,fit,ifit KBHC_METHODS=B ...                                                      # subsets of the rules / methods
    KBHC_BLOCKS=1,6 ...                                                                              # 10 runs per cell (seeds 1-10)
Analysis: PBO_LAUNCHER=launch_pbo_kikuchi_bhc_experiments.py python3 scripts/analyze_pbo_jts.py results/pbo_jts_kikuchi_bhc_v2 <report dir>
"""
import importlib.util
import itertools
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_kik_e17", os.path.join(_HERE, "launch_pbo_kikuchi_experiments.py"))
K = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(K)
L = K.L                                    # base launcher module

OUT_ROOT = os.path.join("results", "pbo_jts_kikuchi_bhc_v2")
FIXED = {**K.FIXED, "full_at": "worst"}
assert FIXED["learner"] == "kikuchi" and FIXED["mpc"] == "none"

GRAPHS = {"chi75": dict(K.GRAPHS["chi75"]), "gtest": dict(K.GRAPHS["gtest"]), "ktree8sc": {**K.GRAPHS["ktree8"], "kik_prior": "scaled"}}
METHODS = ("A", "B")
SHARES = ("uni", "fit", "ifit", "prob", "iprob", "rd")
TIES = ("0", "1")                          # allowed levels
DEFAULT_TIES = "1"                         # default: plateau moves only


def _levels(env, allowed, default=None):
    vals = [v.strip() for v in os.environ.get(env, default if default is not None else ",".join(allowed)).split(",") if v.strip()]
    bad = [v for v in vals if v not in allowed]
    if bad:
        raise SystemExit(f"{env}: unknown levels {bad}; choose from {list(allowed)}")
    return vals


def config_tag(graph: str, method: str, share: str, ties: str) -> str:
    return L.T(**{**FIXED, **GRAPHS[graph], "bhc": method, "bshare": share, "ties": int(ties)})


def baseline_tag(graph: str) -> str:
    return L.T(**{**FIXED, **GRAPHS[graph]})


def all_tags():
    graphs = _levels("KBHC_GRAPHS", tuple(GRAPHS))
    tags = [config_tag(g, m, s, t) for g, t, m, s in itertools.product(graphs, _levels("KBHC_TIES", TIES, DEFAULT_TIES), _levels("KBHC_METHODS", METHODS),
                                                                      _levels("KBHC_SHARES", SHARES))]
    if os.environ.get("KBHC_BASELINE", "1") == "1":
        tags += [baseline_tag(g) for g in graphs]
    return tags


def exp_E18(a):
    blocks = tuple(int(b) for b in os.environ.get("KBHC_BLOCKS", "1").split(","))
    return L.ALL25, [L.cell(t, d, pm, blocks=blocks) for t in all_tags() for d in a.dims_or((16, 64, 100)) for pm in (10, 50)]


L.EXPERIMENTS = {"E18": exp_E18}
L.OUT_BASE = "results"

if __name__ == "__main__":
    if "--out-root" not in sys.argv:
        sys.argv += ["--out-root", OUT_ROOT]
    L.main()
