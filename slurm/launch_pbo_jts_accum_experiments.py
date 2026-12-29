#!/usr/bin/env python3
"""
Generate sbatch commands for the accumulate-then-freeze experiments (E11, E12).

These are the E9 / E10 experiments of slurm/launch_pbo_jts_experiments.py (same functions, dimensions, populations,
caps, seeds, selection variants and ablation structure) with three changes:

 1. Generation 1 learns the mutual information from the bivariate probabilities of the selected population; in generations
    2-5 the probabilities used for the MI are  Acc_t = 0.8 * Acc_{t-1} + 0.2 * Cur_t  (tag axis ACC.0.8).
 2. From generation 6 on no bivariate probabilities, MI or scaffold are computed: the structure learned in generation 5 is
    fixed and only its marginal / conditional probabilities are re-estimated (tag axis FIX.5).  The MPC-feedback freeze is
    not used (it would conflict with this schedule): learners are the non-"_fb" ones.
 3. Hybrid sampling with 50% full-model rows (placed in the worst slots, replacing the parent only if better; the very worst
    slot still takes the MPC) and 50% partial rows with the previous strategy (RHO.0.5).

E11 = E9 analogue: 14 learners (3 screeners + 3 overlapping-AP extractors, each in graph / k-tree form, plus the unscreened
direct / sparse_gtest controls) x selection variants A (whole population) / B (top half) x populations 10n, 50n x n in
{16, 64, 100} x 25 functions, seeds 11-15 (the same seeds as E9, so paired comparisons are possible).
E12 = E10 analogue: the same one-factor ablations around the new base (Null-K A), at n = 64, 15 functions, seeds 1-5.  The
"no MPC feedback" ablation of E10 is dropped (the new base has no feedback); everything else is unchanged, so the
full-sampling-fraction ablations (0, 5, 20%) are now variants below the 50% base.

It reuses the grid machinery of launch_pbo_jts_experiments.py, so options and behaviour are identical: by default every
experiment is listed, jobs already complete or queued are skipped, results go to results/pbo_jts_accum.

Usage:
    python3 slurm/launch_pbo_jts_accum_experiments.py --summary
    python3 slurm/launch_pbo_jts_accum_experiments.py | bash
    python3 slurm/launch_pbo_jts_accum_experiments.py --exp E11 --dims 64 --fids 24
"""
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_jts_base", os.path.join(_HERE, "launch_pbo_jts_experiments.py"))
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)

OUT_ROOT = os.path.join("results", "pbo_jts_accum")
SCR = [f"scr_{s}_{f}" for s in L.SCREENERS for f in ("graph", "ktree")]     # no "_fb": the freeze is a schedule here
CONTROLS = ["direct", "sparse_gtest"]


def PIPE2(learner, sel=1.0, **kw):
    """Pipeline of E9/E10 with the three changes: 50% full rows, accumulated probabilities (0.8), structure fixed from generation 5."""
    base = dict(sampler="hyb", rho=0.5, full_at="worst", acc=0.8, fix_at=5)
    base.update(kw)
    return L.PIPE(learner, sel, **base)


def exp_E11(a):
    tags = [PIPE2(l, sel) for l in SCR + CONTROLS for sel in (1.0, 0.5)]
    return L.ALL25, [L.cell(t, d, pm, blocks=(11,)) for t in tags
                     for d in a.dims_or((16, 64, 100)) for pm in (10, 50)]


def exp_E12(a):
    base_l = "scr_rand_ktree"
    var = [PIPE2(base_l), PIPE2(base_l, kmode="fixed"), PIPE2(base_l, kmode="geo"), PIPE2(base_l, kmode="poi"),
           PIPE2(base_l, kmode="rank"), PIPE2(base_l, kmode="slot"), PIPE2(base_l, init="rand"),
           PIPE2(base_l, ties=1), PIPE2(base_l, cs="uniform"), PIPE2(base_l, cs="entropy"),
           PIPE2(base_l, mpc="single"), PIPE2(base_l, mpc="none"),
           PIPE2(base_l + "_bic"),                                                 # restricted greedy fit
           PIPE2(base_l, sampler="part", rho=0.0),                                 # no full-sampling fraction
           PIPE2(base_l, rho=0.05), PIPE2(base_l, rho=0.2), PIPE2(base_l, full_at="rand")]
    return L.D15, [L.cell(t, d, pm, blocks=(1,)) for t in var
                   for d in a.dims_or((64,)) for pm in (10, 50)]


L.EXPERIMENTS = {"E11": exp_E11, "E12": exp_E12}
L.OUT_BASE = "results"

if __name__ == "__main__":
    if "--out-root" not in sys.argv:
        sys.argv += ["--out-root", OUT_ROOT]
    L.main()
