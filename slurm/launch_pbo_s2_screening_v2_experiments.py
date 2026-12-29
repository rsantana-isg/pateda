#!/usr/bin/env python3
"""
E15 (screening / model-learning factorial) re-run with the current code -- results go to results/pbo_jts_s2_screening_v2,
so the first E15 results (results/pbo_jts_s2_screening, results/pbo_jts_s2_ap_screening) are NOT touched.

Why: the parent-marginal prior of the Bayesian-network partial sampler changed (partial.py, scaled Dirichlet prior), which also changes the
baseline rtr+hyb50w and every E15 configuration; the S1/E15 results of the first round were produced with the old prior.  The v2 runs are
self-contained: they include the baseline cells (learner probe_mpc = PROBE, the S1 anchor) next to the E15 learners.

Defaults (same grid as the first round, plus the anchor): S2_LEARNERS=comprehensive (6 classical screened + DIR + SG + 6 AP = 14 learners) and the
anchor learner PROBE = 15 learners x {rand, arch} x {current, accumulated} x 150 cells = 9 000 jobs, 5 seeds each.
Smaller selections (all of the launch_pbo_s2_screening_experiments.py options work, plus the set "anchor"):
    S2_LEARNERS=anchor S2_INIT=rand S2_ACC=none python3 slurm/launch_pbo_s2_screening_v2_experiments.py --summary    # the baseline alone: 150 jobs
    S2_LEARNERS=anchor                         python3 slurm/launch_pbo_s2_screening_v2_experiments.py --summary    # the four S1 anchor cells: 600 jobs
    S2_LEARNERS=core_controls                  python3 slurm/launch_pbo_s2_screening_v2_experiments.py --summary    # 6 classical + DIR + SG + PROBE: 4 800+600 jobs
    S2_LEARNERS=ap                             python3 slurm/launch_pbo_s2_screening_v2_experiments.py --summary    # 6 AP learners (+ PROBE)
Analysis: PBO_LAUNCHER=launch_pbo_s2_screening_v2_experiments.py python3 scripts/analyze_pbo_jts.py results/pbo_jts_s2_screening_v2 <report dir>
"""
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_s2_v1", os.path.join(_HERE, "launch_pbo_s2_screening_experiments.py"))
V1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V1)
L = V1.L                                   # base launcher module (EXPERIMENTS = {"E15": ...} already registered)

OUT_ROOT = os.path.join("results", "pbo_jts_s2_screening_v2")
assert OUT_ROOT != V1.OUT_ROOT
assert V1.FIXED.get("full_at") == "worst", "launch_pbo_s2_screening_experiments.py must be the version with FA.worst (rtr+hyb50w)"

V1.LEARNER_SETS["anchor"] = []             # only the anchor learner (needs S2_INCLUDE_ANCHOR, set below)
os.environ.setdefault("S2_LEARNERS", "comprehensive")
os.environ.setdefault("S2_INCLUDE_ANCHOR", "1")
V1.OUT_ROOT = OUT_ROOT

if __name__ == "__main__":
    if "--out-root" not in sys.argv:
        sys.argv += ["--out-root", OUT_ROOT]
    L.main()
