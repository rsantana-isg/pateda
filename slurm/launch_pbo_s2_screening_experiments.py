#!/usr/bin/env python3
"""
Generate sbatch commands for the screening / model-learning factorial built on the best configuration of the S1 study (rtr+hyb50w),
experiment E15.

Fixed (the components of rtr+hyb50w, identical to the best configuration of E13/E14):
  - replacement   restricted tournament (window max(2, pop/20))
  - sampling      hybrid: 50% full-model rows placed in the worst-fitness half, each replacing its own parent only if better, and 50%
                  partial rows with k=1 clique per solution (inverse-entropy choice, current configuration forbidden)
  - selection     top half with proportional weights
  - MPC           injected as an offspring every generation (legacy pairing, tag AL.0)
  - budget        101 x population evaluations; no MPC-feedback freeze (the learners below are the non-"_fb" ones)

Factors:
  learner         the model/screening component (levels below)
  init            random  |  archive (LocalSearchArchiveInit)                                   (INIT.arch)
  probabilities   current-generation bivariate probabilities  |  accumulated Acc_t = 0.8 Acc_{t-1} + 0.2 Cur_t in all generations,
                  structure relearned every generation, no freezing                             (ACC.0.8)

Learner sets (environment variable S2_LEARNERS):
  core              6   Random null-model, Bonferroni G-test and MinLink screening, each in graph and k-tree form
                        (scr_rand_graph/ktree, scr_gtest_graph/ktree, scr_minlink_graph/ktree)
  core_controls     8   core + the unscreened controls direct (plain MI k-tree) and sparse_gtest (k-tree with per-edge G-test)   [default]
  comprehensive    14   core_controls + the three overlapping-AP extractors in both forms
                        (scr_apsoft_*, scr_apmargin_*, scr_apknn_*)
Optional S2_INCLUDE_ANCHOR=1 adds the probing k-tree learner probe_mpc used by rtr+hyb50w in E13/E14.  Its four init x probabilities
cells already exist in results/pbo_jts_s1_variants (same tags, seeds 1-5, same caps), so the anchor is NOT needed to reuse them; the option
is only for re-running them under this experiment's output root.

Grid (default core_controls): 8 learners x 2 init x 2 probabilities = 32 configurations x 25 functions x n in {16, 64, 100} x populations
{10n, 50n}, one job of 5 seeds (seeds 1-5, as in E13/E14, so comparisons with the S1 study are paired) per cell = 4 800 jobs, 24 000 runs.
  core: 24 configurations = 3 600 jobs;  comprehensive: 56 configurations = 8 400 jobs;  anchor: +4 configurations = +600 jobs.

It reuses the grid machinery of launch_pbo_jts_experiments.py (same options, defaults and skipping of finished/queued jobs); results go to
results/pbo_jts_s2_screening.

Usage:
    python3 slurm/launch_pbo_s2_screening_experiments.py --summary
    python3 slurm/launch_pbo_s2_screening_experiments.py | bash
    S2_LEARNERS=core python3 slurm/launch_pbo_s2_screening_experiments.py --summary          # 3 600 jobs
    S2_LEARNERS=ap python3 slurm/launch_pbo_s2_screening_experiments.py --summary            # AP learners only
    S2_LEARNERS=comprehensive python3 slurm/launch_pbo_s2_screening_experiments.py --summary # 8 400 jobs
    S2_INIT=rand S2_ACC=none python3 slurm/launch_pbo_s2_screening_experiments.py            # a single init x probabilities cell
    S2_BLOCKS=1,6 python3 slurm/launch_pbo_s2_screening_experiments.py                       # 10 runs per cell (seeds 1-10)
    python3 slurm/launch_pbo_s2_screening_experiments.py --dims 64 --fids 24                 # subsets as in the base launcher
"""
import importlib.util
import itertools
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_jts_base", os.path.join(_HERE, "launch_pbo_jts_experiments.py"))
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)

OUT_ROOT = os.path.join("results", "pbo_jts_s2_screening")

SCREENERS = ("rand", "gtest", "minlink")
AP = ("apsoft", "apmargin", "apknn")
FORMS = ("graph", "ktree")
CORE = [f"scr_{s}_{f}" for s in SCREENERS for f in FORMS]
CONTROLS = ["direct", "sparse_gtest"]
LEARNER_SETS = {
    "core": CORE,
    "core_controls": CORE + CONTROLS,
    "ap": [f"scr_{s}_{f}" for s in AP for f in FORMS],
    "comprehensive": CORE + CONTROLS + [f"scr_{s}_{f}" for s in AP for f in FORMS],
}
ANCHOR = "probe_mpc"

# the fixed components of the best S1 configuration (rtr+hyb50w)
FIXED = dict(sampler="hyb", k_blocks="1", mpc="single", replacement="rts", weighting="prop", sel=0.5, align=0, rho=0.5, full_at="worst")
INIT = {"rand": dict(init="rand"), "arch": dict(init="arch")}
PROB = {"none": dict(acc=0.0), "acc": dict(acc=0.8)}


def learner_set():
    name = os.environ.get("S2_LEARNERS", "core_controls")
    if name not in LEARNER_SETS:
        raise SystemExit(f"S2_LEARNERS must be one of {sorted(LEARNER_SETS)}, got {name!r}")
    learners = list(LEARNER_SETS[name])
    if os.environ.get("S2_INCLUDE_ANCHOR") == "1":
        learners.append(ANCHOR)
    return learners


def _levels(env, allowed, default):
    vals = [v.strip() for v in os.environ.get(env, ",".join(default)).split(",") if v.strip()]
    bad = [v for v in vals if v not in allowed]
    if bad:
        raise SystemExit(f"{env}: unknown levels {bad}; choose from {sorted(allowed)}")
    return vals


def config_tag(learner: str, init: str, prob: str) -> str:
    return L.T(**{**FIXED, "learner": learner, **INIT[init], **PROB[prob]})


def all_tags():
    inits = _levels("S2_INIT", INIT, list(INIT))
    probs = _levels("S2_ACC", PROB, list(PROB))
    return [config_tag(l, i, p) for l, i, p in itertools.product(learner_set(), inits, probs)]


def exp_E15(a):
    blocks = tuple(int(b) for b in os.environ.get("S2_BLOCKS", "1").split(","))
    return L.ALL25, [L.cell(t, d, pm, blocks=blocks) for t in all_tags() for d in a.dims_or((16, 64, 100)) for pm in (10, 50)]


L.EXPERIMENTS = {"E15": exp_E15}
L.OUT_BASE = "results"

if __name__ == "__main__":
    if "--out-root" not in sys.argv:
        sys.argv += ["--out-root", OUT_ROOT]
    L.main()
