#!/usr/bin/env python3
"""
Generate sbatch commands for the MN-EDA (Kikuchi) variant of the best S1 configuration (rtr+hyb50w), experiment E17.

Fixed (the rtr+hyb50w pipeline with the model replaced by the Markov-network model of the MN-EDA, Santana 2005):
  - model         Kikuchi approximation k(x) = prod_R p(x_R)^c_R on the cliques of an independence graph (learner "kikuchi");
                  no learner-side evaluations, no MPC (M.none)
  - full rows     50% of the population (worst slots, FA.worst): KIG = 10 Gibbs sweeps of the n variables started from the current
                  solution of the slot
  - partial rows  the other 50%: one Kikuchi region per solution, inverse-entropy choice, current configuration forbidden
  - replacement   restricted tournament (window max(2, pop/20)), selection top half with proportional weights
  - budget        101 x population evaluations, random initialisation

Factor 1 -- independence-graph learner (the structure learner of the MN-EDA; GRAPHS below, tag KIS/KIA/KIN/KIC/A/T):
  chi75   paper: chi-square test at level 0.75, 9 highest-MI neighbours per variable       (KIS.chi, defaults)
  chi05, chi01, chi001   stricter test levels (0.75 and 0.25 give the same graph: the neighbourhood cap dominates)
  fdr05   chi-square test with Benjamini-Hochberg FDR control at 0.05
  mi3, mi6   no test: the 3 / 6 highest-MI neighbours of every variable
  gtest   Bonferroni G-test screener (Kish N_eff, alpha 0.01), top-8 MI candidates, AND-rule graph
  rand    random null-model screener (r=4);  minlink  clique-cohesion screener
  apsoft, apknn   overlapping-affinity-propagation screeners (soft-max memberships / exemplar-weighted MI)
  ktree8, ktree4  MI-guided k-tree (the scaffold skeleton of the JT pipeline): regions = (k+1)-cliques, i.e. a junction-tree Kikuchi
  sk_gtest, sk_rand   screened k-tree (k-tree grown on the G-test / null-model screened graph)

Factor 2 -- sampling (SAMPLER study, on three anchor graphs chi75, gtest, ktree8):
  KIG = 3 or 30 Gibbs sweeps (default 10), KIR = max (only maximal cliques offered to the partial sampler; default: all regions),
  KIL = scaled (Dirichlet prior with one pseudo-count per region instead of +1 per cell: the paper's prior weighs more as the
  region table grows, ~half of the mass of a 9-variable region at N=320; "sc" below).

Sets (env KIK_SET): graph (16 configs, default sweeps/regions)  |  sampler (3 anchors x 4 variants = 12 configs)  |  base (chi75 only)  |  all (graph + sampler, default)
Each configuration: 25 functions x n in {16, 64, 100} x populations {10n, 50n}, one job of 5 seeds (seeds 1-5, as in E13-E16) per cell = 150 jobs.
The baseline rtr+hyb50w is NOT re-run (results/pbo_jts_s1_variants, PROBE R-).  Results go to results/pbo_jts_kikuchi_v2 (current code; the baseline cell is the PROBE R- cell of results/pbo_jts_s2_screening_v2).

Usage:
    python3 slurm/launch_pbo_kikuchi_experiments.py --summary
    python3 slurm/launch_pbo_kikuchi_experiments.py | bash
    KIK_SET=graph python3 slurm/launch_pbo_kikuchi_experiments.py --summary
    KIK_GRAPHS=chi75,gtest,ktree8 KIK_SET=graph python3 slurm/launch_pbo_kikuchi_experiments.py      # a subset of the graph learners
    KIK_BLOCKS=1,6 python3 slurm/launch_pbo_kikuchi_experiments.py                                    # 10 runs per cell (seeds 1-10)
    python3 slurm/launch_pbo_kikuchi_experiments.py --dims 64 --fids 24                               # subsets as in the base launcher
"""
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_jts_base", os.path.join(_HERE, "launch_pbo_jts_experiments.py"))
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)

OUT_ROOT = os.path.join("results", "pbo_jts_kikuchi_v2")

FIXED = dict(learner="kikuchi", sampler="hyb", k_blocks="1", mpc="none", replacement="rts", weighting="prop", sel=0.5, align=0, rho=0.5,
             full_at="worst")

GRAPHS = {
    "chi75": dict(),                                              # paper defaults
    "chi05": dict(kik_alpha=0.05),
    "chi01": dict(kik_alpha=0.01),
    "chi001": dict(kik_alpha=0.001),
    "fdr05": dict(kik_alpha=0.05, kik_corr="fdr_bh"),
    "mi3": dict(kik_graph="mi", kik_neigh=3),
    "mi6": dict(kik_graph="mi", kik_neigh=6),
    "gtest": dict(kik_graph="gtest"),
    "rand": dict(kik_graph="rand"),
    "minlink": dict(kik_graph="minlink"),
    "apsoft": dict(kik_graph="apsoft"),
    "apknn": dict(kik_graph="apknn"),
    "ktree8": dict(kik_graph="ktree"),
    "ktree4": dict(kik_graph="ktree", tw_k=4),
    "sk_gtest": dict(kik_graph="sk_gtest"),
    "sk_rand": dict(kik_graph="sk_rand"),
}
ANCHORS = ("chi75", "gtest", "ktree8")
SAMPLER_VARIANTS = {"gs3": dict(kik_gs=3), "gs30": dict(kik_gs=30), "max": dict(kik_reg="max"), "sc": dict(kik_prior="scaled")}
SETS = ("graph", "sampler", "base", "all")


def configs():
    """name -> JTSConfig fields, in a fixed order."""
    sel = os.environ.get("KIK_GRAPHS")
    names = [g.strip() for g in sel.split(",") if g.strip()] if sel else list(GRAPHS)
    bad = [g for g in names if g not in GRAPHS]
    if bad:
        raise SystemExit(f"KIK_GRAPHS: unknown graphs {bad}; choose from {list(GRAPHS)}")
    which = os.environ.get("KIK_SET", "all")
    if which not in SETS:
        raise SystemExit(f"KIK_SET must be one of {SETS}")
    out = {}
    if which == "base":
        out["chi75"] = GRAPHS["chi75"]
    if which in ("graph", "all"):
        out.update({g: GRAPHS[g] for g in names})
    if which in ("sampler", "all"):
        for g in [a for a in ANCHORS if a in names or which == "sampler"]:
            for v, kw in SAMPLER_VARIANTS.items():
                out[f"{g}+{v}"] = {**GRAPHS[g], **kw}
    return out


def config_tag(kw: dict) -> str:
    return L.T(**{**FIXED, **kw})


def all_tags():
    return [config_tag(kw) for kw in configs().values()]


def exp_E17(a):
    blocks = tuple(int(b) for b in os.environ.get("KIK_BLOCKS", "1").split(","))
    return L.ALL25, [L.cell(t, d, pm, blocks=blocks) for t in all_tags() for d in a.dims_or((16, 64, 100)) for pm in (10, 50)]


L.EXPERIMENTS = {"E17": exp_E17}
L.OUT_BASE = "results"

if __name__ == "__main__":
    if "--out-root" not in sys.argv:
        sys.argv += ["--out-root", OUT_ROOT]
    L.main()
