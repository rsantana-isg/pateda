#!/usr/bin/env python3
"""
Generate sbatch commands for experiment E19: BHC with an ADAPTIVE split of every generation among full sampling, partial sampling and BHC,
built on the best settings of the second round of E16 (results/pbo_jts_bhc_v2): method B (RTR first, then BHC on the solutions that entered
the population), plateau moves (TIE.1), budget sharing in proportion to fitness (BS.fit) or inversely proportional to the Hamming distance
to the MPC (BS.ihd), full rows in the worst slots, random parents for the partial rows, one exact MPC row per generation.
Results go to results/pbo_jts_bhc_split.

Adaptive split (tag OSPLIT.worst; src/pateda/sampling/op_split.py): the evaluations N of generation t are shared among the three operators in
proportion to  p_m = total_improved_m / total_sampled_m,  the cumulative fraction of the offspring of operator m (full sampling, partial
sampling, BHC candidates) that beat the worst fitness of the population P_{t-1} before replacement.  Generation 0 and total stagnation use
the uniform split (N // 3 each); every operator keeps at least 5% of N (OFL).  This is the SPLIT.improvement rule of the TriModel study (called
worst_improvement originally; the TriModel default threshold is now the mean of the best half, TT.worst is the worst-fitness threshold used here)
applied to operators instead of models.

Variants (VARIANTS below; env BSPLIT_VARIANTS):
  split     OSPLIT.worst as specified (yardstick: the worst fitness of the previous population)
  splitq5   OSPLIT.worst with the median of the previous population as yardstick (OQ.0.5) -- an extension: preliminary runs showed that almost
            every offspring of every operator beats the previous worst (rates 0.97-1.0), so the split stays near uniform
  f20       fixed split, 20% of N sampled, 80% BHC (BF.0.2): the best setting of E16
  f50       fixed split, 50% sampled
  f67       fixed split, two thirds sampled: the static counterpart of a uniform 1/3-1/3-1/3 split
Baseline: rtr+hyb50w without BHC (BHC_BASELINE=1, default; same tag as the PROBE R- cell of the E15 v2 launcher).

Grid: 5 variants x 2 sharing rules + the baseline = 11 configurations x 150 cells = 1 650 jobs (5 seeds each, seeds 1-5).
    BSPLIT_VARIANTS=split BSPLIT_SHARES=fit  python3 slurm/launch_pbo_bhc_split_experiments.py --summary     # the specified scheme alone: 150 jobs + baseline
    BSPLIT_BASELINE=0 ...                                                                                    # without the baseline cell
    BSPLIT_BLOCKS=1,6 ...                                                                                    # 10 runs per cell
Analysis: PBO_LAUNCHER=launch_pbo_bhc_split_experiments.py python3 scripts/analyze_pbo_jts.py results/pbo_jts_bhc_split <report dir>
"""
import importlib.util
import itertools
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_bhc_v2", os.path.join(_HERE, "launch_pbo_bhc_v2_experiments.py"))
V2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V2)
L = V2.L

OUT_ROOT = os.path.join("results", "pbo_jts_bhc_split")
FIXED = {**V2.V1.FIXED, "full_at": "worst", "bhc": "B", "ties": 1}
assert FIXED["learner"] == "probe_mpc" and FIXED["mpc"] == "single" and FIXED["full_at"] == "worst"

SHARES = ("fit", "ihd")
VARIANTS = {
    "split": dict(op_split="worst"),
    "splitq5": dict(op_split="worst", op_q=0.5),
    "f20": dict(bfrac=0.2),
    "f50": dict(bfrac=0.5),
    "f67": dict(bfrac=0.666667),
}


def _levels(env, allowed):
    vals = [v.strip() for v in os.environ.get(env, ",".join(allowed)).split(",") if v.strip()]
    bad = [v for v in vals if v not in allowed]
    if bad:
        raise SystemExit(f"{env}: unknown levels {bad}; choose from {list(allowed)}")
    return vals


def config_tag(variant: str, share: str) -> str:
    return L.T(**{**FIXED, **VARIANTS[variant], "bshare": share})


def baseline_tag() -> str:
    return L.T(**{**FIXED, "bhc": "none", "ties": 0})


def all_tags():
    tags = [config_tag(v, s) for v, s in itertools.product(_levels("BSPLIT_VARIANTS", tuple(VARIANTS)), _levels("BSPLIT_SHARES", SHARES))]
    if os.environ.get("BSPLIT_BASELINE", "1") == "1":
        tags.append(baseline_tag())
    return tags


def exp_E19(a):
    blocks = tuple(int(b) for b in os.environ.get("BSPLIT_BLOCKS", "1").split(","))
    return L.ALL25, [L.cell(t, d, pm, blocks=blocks) for t in all_tags() for d in a.dims_or((16, 64, 100)) for pm in (10, 50)]


L.EXPERIMENTS = {"E19": exp_E19}
L.OUT_BASE = "results"

if __name__ == "__main__":
    if "--out-root" not in sys.argv:
        sys.argv += ["--out-root", OUT_ROOT]
    L.main()
