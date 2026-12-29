#!/usr/bin/env python3
"""Local evaluation of POM P1 against controls C0/C1 (resumable, multiprocessing).
Usage: pom_cycle1.py STAGE [N_WORKERS] [N_SEEDS]
  STAGE screen : n=30 cells, P1 variants + controls   (results/pom_cycle1/screen)
  STAGE main   : all cells, selected configs            (results/pom_cycle1/main)
"""
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(__file__))
from run_pom import run_one  # noqa: E402

CAP = 100
SCREEN_CELLS = [("onemax", 30), ("trap3", 30), ("trap5", 30), ("nk3", 30), ("nk5", 30), ("ising", 25)]
MAIN_CELLS = [("onemax", 50), ("trap3", 30), ("trap3", 60), ("trap5", 30), ("trap5", 60),
              ("nk3", 30), ("nk3", 60), ("nk5", 30), ("nk5", 60),
              ("ising", 16), ("ising", 36), ("ising", 64)]
P1 = "pom-ALG.p1"
SCREEN_TAGS = [
    "pom-ALG.c0", "pom-ALG.c1",
    f"{P1}-SD.star-BASE.init-PAIR.rand-RT.6x2x1-W.prop-MC.sched-SAM.full",
    f"{P1}-SD.star-BASE.init-PAIR.rand-RT.6x2x1-W.boltz-MC.sched-SAM.full",
    f"{P1}-SD.star-BASE.init-PAIR.rand-RT.6x2x1-W.boltz-MC.sched-SAM.partial",
    f"{P1}-SD.star-BASE.init-PAIR.rand-RT.6x2x1-W.trunc-MC.sched-SAM.partial",
    f"{P1}-SD.star-BASE.init-PAIR.rand-RT.2x2x1-W.boltz-MC.sched-SAM.partial",
    f"{P1}-SD.star-BASE.init-PAIR.rand-RT.1x2x1-W.boltz-MC.sched-SAM.partial",
    f"{P1}-SD.star-BASE.inc-PAIR.rand-RT.6x2x1-W.boltz-MC.sched-SAM.partial",
    f"{P1}-SD.star-BASE.top-PAIR.rand-RT.6x2x1-W.boltz-MC.sched-SAM.partial",
    f"{P1}-SD.star-BASE.init-PAIR.sens-RT.6x2x1-W.boltz-MC.sched-SAM.partial",
    f"{P1}-SD.star-BASE.init-PAIR.syn-RT.6x2x1-W.boltz-MC.sched-SAM.partial",
    f"{P1}-SD.star-BASE.init-PAIR.loc-RT.6x2x1-W.boltz-MC.sched-SAM.partial",
    f"{P1}-SD.star-BASE.init-PAIR.rand-RT.6x2x1-W.boltz-MC.chg-SAM.partial",
    f"{P1}-SD.path-BASE.init-PAIR.rand-RT.6x2x1-W.boltz-MC.sched-SAM.partial",
]


def _job(a):
    return run_one(*a, verbose=False)


def main():
    stage = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    n_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else (10 if stage == "screen" else 20)
    cells = SCREEN_CELLS if stage == "screen" else MAIN_CELLS
    tags = SCREEN_TAGS if stage == "screen" else [t for t in open(os.path.join(
        os.path.dirname(__file__), "..", "results", "pom_cycle1", "main_tags.txt")).read().split()]
    out = os.path.join(os.path.dirname(__file__), "..", "results", "pom_cycle1", stage)
    jobs = [(s, t, p, n, CAP, out) for (p, n) in cells for t in tags for s in range(1, n_seeds + 1)]
    # longest first so the pool stays busy
    jobs.sort(key=lambda j: -j[3])
    print(f"{len(jobs)} jobs, {workers} workers -> {out}", flush=True)
    done = 0
    with ProcessPoolExecutor(workers) as ex:
        for _ in ex.map(_job, jobs, chunksize=1):
            done += 1
            if done % 100 == 0:
                print(f"{done}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
