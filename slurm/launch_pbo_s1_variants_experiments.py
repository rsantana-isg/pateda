#!/usr/bin/env python3
"""
Generate sbatch commands for the one-factor-at-a-time variants of the earlier S1 JT-scaffold configuration (experiment E13).

Baseline (reproduces, evaluation for evaluation, the earlier S1 runs of jt_scaffold_active_probe_dyn / jt_scaffold_mpc_probe,
checked in tests/test_s1_variants.py):
  - scaffold:    plain mutual-information k-tree (k=8) learned each generation from the selected population (top half,
                 proportional weights); no screening, no accumulation; active probing with a budget of 2n evaluations
                 (in practice it only shapes the first model; the later models are the full k-tree)
  - init:        uniform random population
  - sampling:    partial sampling, k=1 clique per solution chosen by inverse entropy (current configuration forbidden)
  - MPC:         injected as an offspring every generation (legacy pairing, tag AL.0)
  - replacement: strict parent-offspring
  - no full-sampling rows
  - budget:      101 x population evaluations (the 2n probe evaluations are charged inside the cap here; in the earlier runs they
                 came on top, about 0.1% more)

Each variant changes exactly one component of the baseline and keeps everything else fixed:
  rtr    restricted tournament replacement (random window of max(2, pop/20) individuals; an offspring replaces the most similar
         one of the window if strictly fitter) instead of strict parent-offspring replacement          (R.rts)
  hyb50  hybrid sampling: 50% full-model rows (random slots, each replacing its own parent only if better) and 50% partial rows
         with k=1 clique per solution, instead of partial sampling only                                  (S.hyb, RHO.0.5)
  boltz  Boltzmann weights (beta=1.5) over the whole population (no truncation) instead of truncation 0.5 with proportional
         weights                                                                                        (W.boltz1.5, SEL.1)
  arch   LocalSearchArchiveInit (first-improvement 1-flip hill climbing archive + random solutions) instead of random
         initialisation                                                                                  (INIT.arch)
  hyb50w hybrid sampling as hyb50 but the full-model rows go to the worst-fitness half of the population (the slots with
         the worst parents), each replacing its own parent only if better                                (S.hyb, RHO.0.5, FA.worst)
  acc    accumulated bivariate probabilities in ALL generations: the probabilities used for the mutual information are
         Acc_t = 0.8 Acc_{t-1} + 0.2 Cur_t (Acc_1 = Cur_1), the structure is relearned every generation
         (no freezing), instead of the current-generation probabilities alone                           (ACC.0.8)

Experiments:
  E13  the baseline and the six single changes: 7 configurations x 25 functions x n in {16, 64, 100} x populations {10n, 50n},
       one job of 5 seeds (seeds 1-5, the seeds of the earlier S1 runs) per cell = 1 050 jobs, 5 250 runs.
  E14  the rest of the full factorial: every combination of two or more of the changes.  The changes belong to five factors
       (replacement: rtr; sampling: hyb50 or hyb50w, mutually exclusive; selection: boltz; initialisation: arch; probabilities: acc),
       so the full factorial has 2 x 3 x 2 x 2 x 2 = 48 configurations; 1 is the baseline and 6 are the single changes (E13),
       the other 41 are E14: 14 with two changes, 16 with three, 9 with four and 2 with five = 6 150 jobs, 30 750 runs.
       S1_MAX_CHANGES=2 restricts E14 to the 14 pairwise combinations (2 100 jobs).
       Combination names join the names of their changes, e.g. rtr+arch, hyb50w+boltz+acc.
By default (no --exp) both experiments are listed: 7 200 jobs, 36 000 runs.  The baseline is re-run in the same framework and
with the same cap convention so that every comparison is paired and consistent; the earlier S1 results of jt_scaffold_active_probe_dyn
(results/pbo_scaffold_partial_cluster) are a cross-check, not a substitute (leave the baseline out with S1_VARIANTS to save 150 jobs).

It reuses the grid machinery of launch_pbo_jts_experiments.py (same options, defaults and skipping of finished/queued jobs); results
go to results/pbo_jts_s1_variants.

Usage:
    python3 slurm/launch_pbo_s1_variants_experiments.py --summary
    python3 slurm/launch_pbo_s1_variants_experiments.py | bash
    python3 slurm/launch_pbo_s1_variants_experiments.py --dims 64 --fids 24        # subsets as in the base launcher
    S1_LEARNER=direct python3 slurm/launch_pbo_s1_variants_experiments.py          # plain k-tree baseline without probing
    python3 slurm/launch_pbo_s1_variants_experiments.py --exp E13 --summary        # only the one-factor experiment (1 050 jobs)
    python3 slurm/launch_pbo_s1_variants_experiments.py --exp E14 --summary        # only the 41 combinations (6 150 jobs)
    S1_MAX_CHANGES=2 python3 slurm/launch_pbo_s1_variants_experiments.py --exp E14 # only the 14 pairwise combinations
    S1_VARIANTS=base,arch python3 slurm/launch_pbo_s1_variants_experiments.py --exp E13   # subset of the E13 configurations
    S1_BLOCKS=1,6 python3 slurm/launch_pbo_s1_variants_experiments.py              # 10 runs per cell (seeds 1-10)
"""
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_jts_base", os.path.join(_HERE, "launch_pbo_jts_experiments.py"))
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)

OUT_ROOT = os.path.join("results", "pbo_jts_s1_variants")

# the learner: probe_mpc is the JTS learner that reproduces the earlier active_probe_dyn / mpc_probe (2n-evaluation probe budget);
# "direct" is the same k-tree without probing.
LEARNER = os.environ.get("S1_LEARNER", "probe_mpc")
BASELINE = dict(learner=LEARNER, sampler="part", k_blocks="1", mpc="single", replacement="por", weighting="prop",
                sel=0.5, init="rand", align=0)
# the five factors of the design; each change is a set of tag overrides of the baseline
FACTORS = {
    "replacement": {"rtr": dict(replacement="rts")},
    "sampling": {"hyb50": dict(sampler="hyb", rho=0.5), "hyb50w": dict(sampler="hyb", rho=0.5, full_at="worst")},
    "selection": {"boltz": dict(weighting="boltz1.5", sel=1.0)},
    "init": {"arch": dict(init="arch")},
    "probabilities": {"acc": dict(acc=0.8)},
}
VARIANTS = {"base": {}}                       # E13: the baseline and the single changes
for _levels in FACTORS.values():
    VARIANTS.update(_levels)


def _combinations():
    """E14: every combination of two or more changes, at most one change per factor (hyb50 and hyb50w exclude each other)."""
    import itertools
    out = {}
    for choice in itertools.product(*[[None] + list(levels) for levels in FACTORS.values()]):
        names = [c for c in choice if c is not None]
        if len(names) < 2:
            continue
        ov = {}
        for fac, c in zip(FACTORS.values(), choice):
            if c is not None:
                ov.update(fac[c])
        out["+".join(names)] = ov
    return out


COMBINATIONS = _combinations()


def variant_tag(name: str) -> str:
    allv = {**VARIANTS, **COMBINATIONS}
    return L.T(**{**BASELINE, **allv[name]})


def selected_variants():
    names = [v.strip() for v in os.environ.get("S1_VARIANTS", ",".join(VARIANTS)).split(",") if v.strip()]
    bad = [v for v in names if v not in VARIANTS]
    if bad:
        raise SystemExit(f"unknown variants {bad}; choose from {sorted(VARIANTS)}")
    return names


def exp_E13(a):
    blocks = tuple(int(b) for b in os.environ.get("S1_BLOCKS", "1").split(","))
    tags = [variant_tag(v) for v in selected_variants()]
    return L.ALL25, [L.cell(t, d, pm, blocks=blocks) for t in tags for d in a.dims_or((16, 64, 100)) for pm in (10, 50)]


def exp_E14(a):
    blocks = tuple(int(b) for b in os.environ.get("S1_BLOCKS", "1").split(","))
    max_changes = int(os.environ.get("S1_MAX_CHANGES", "5"))
    names = [n for n in COMBINATIONS if n.count("+") + 1 <= max_changes]
    tags = [variant_tag(n) for n in names]
    return L.ALL25, [L.cell(t, d, pm, blocks=blocks) for t in tags for d in a.dims_or((16, 64, 100)) for pm in (10, 50)]


L.EXPERIMENTS = {"E13": exp_E13, "E14": exp_E14}
L.OUT_BASE = "results"

if __name__ == "__main__":
    if "--out-root" not in sys.argv:
        sys.argv += ["--out-root", OUT_ROOT]
    L.main()
