#!/usr/bin/env python3
"""
E16 (model-informed blocked hill climbing) re-run with the current code -- results go to results/pbo_jts_bhc_v2; the first E16 results
(results/pbo_jts_bhc) are NOT touched.

Changes since the first round that this run includes: neutral moves in the climber (tag TIE.1), entropy-based clique choice (tag CS), the scaled
parent-marginal prior of the BN clique tables, the full rows placed in the worst slots (FA.worst, as in the rtr+hyb50w baseline), and the model /
selected population published by the learner.

Grid: 2 methods (A, B) x 8 budget-sharing rules x TIE in {0, 1} (BHC_TIES; 0 = strict improvement as in the first round, 1 = plateau moves
accepted) = 32 configurations, plus the baseline rtr+hyb50w (no BHC: same tag as the PROBE R- anchor of the E15 v2 launcher; BHC_BASELINE=1, default)
= 33 configurations x 150 cells = 4 950 jobs, 5 seeds each (seeds 1-5).
    BHC_TIES=0 BHC_BASELINE=0 python3 slurm/launch_pbo_bhc_v2_experiments.py --summary      # the first-round grid under the new code: 2 400 jobs
    BHC_TIES=1                python3 slurm/launch_pbo_bhc_v2_experiments.py --summary      # neutral moves + baseline
    BHC_METHODS=B BHC_SHARES=uni,fit,ifit  ...                                              # subsets, as in the first launcher
Analysis: PBO_LAUNCHER=launch_pbo_bhc_v2_experiments.py python3 scripts/analyze_pbo_jts.py results/pbo_jts_bhc_v2 <report dir>
(scripts/analyze_pbo_bhc.py reads the baseline from the S1 report; point it at the baseline cell of this root for the v2 report.)
Not included (need new code): a no-BHC control with only 20% sampled solutions and an uninformed (random-block) climber.
"""
import importlib.util
import itertools
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_bhc_v1", os.path.join(_HERE, "launch_pbo_bhc_experiments.py"))
V1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V1)
L = V1.L

OUT_ROOT = os.path.join("results", "pbo_jts_bhc_v2")
assert OUT_ROOT != V1.OUT_ROOT
# rtr+hyb50w places the full rows in the worst slots; set here so that a stale launch_pbo_bhc_experiments.py cannot change the tags silently
V1.FIXED = {**V1.FIXED, "full_at": "worst"}
TIES = ("0", "1")


def config_tag(method: str, share: str, ties: str) -> str:
    return L.T(**{**V1.FIXED, "bhc": method, "bshare": share, "ties": int(ties)})  # FIXED includes full_at="worst"


def baseline_tag() -> str:
    return L.T(**V1.FIXED)                 # rtr+hyb50w: bhc="none" (default)


def all_tags():
    tags = [config_tag(m, s, t) for t, m, s in itertools.product(V1._levels("BHC_TIES", TIES), V1._levels("BHC_METHODS", V1.METHODS),
                                                                  V1._levels("BHC_SHARES", V1.SHARES))]
    if os.environ.get("BHC_BASELINE", "1") == "1":
        tags.append(baseline_tag())
    return tags


def exp_E16(a):
    blocks = tuple(int(b) for b in os.environ.get("BHC_BLOCKS", "1").split(","))
    return L.ALL25, [L.cell(t, d, pm, blocks=blocks) for t in all_tags() for d in a.dims_or((16, 64, 100)) for pm in (10, 50)]


L.EXPERIMENTS = {"E16": exp_E16}

if __name__ == "__main__":
    if "--out-root" not in sys.argv:
        sys.argv += ["--out-root", OUT_ROOT]
    L.main()
